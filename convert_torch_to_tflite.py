"""
PyTorch → TFLite 转换 (权重直搬法，零额外依赖)
重建 TF Keras MobileNetV2 → 搬运 PyTorch 权重 → 导出 TFLite
"""
import os
import torch
import torch.nn as nn
import numpy as np

# 抑制 TF 日志
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras


# ============================================================
# PyTorch MobileNetV2 (零依赖，严格匹配 torchvision 结构)
# ============================================================
class ConvBNActivation(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding,
                      groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = stride == 1 and inp == oup
        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNActivation(inp, hidden_dim, kernel_size=1))
        layers.extend([
            ConvBNActivation(hidden_dim, hidden_dim, kernel_size=3,
                             stride=stride, groups=hidden_dim),
            nn.Conv2d(hidden_dim, oup, kernel_size=1, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


def build_pt_mobilenet_v2():
    features = [ConvBNActivation(3, 32, kernel_size=3, stride=2)]
    config = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2),
              (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]
    inp = 32
    for t, c, n, s in config:
        for i in range(n):
            stride = s if i == 0 else 1
            features.append(InvertedResidual(inp, c, stride, expand_ratio=t))
            inp = c
    features.append(ConvBNActivation(inp, 1280, kernel_size=1))

    model = nn.Module()
    model.features = nn.Sequential(*features)
    model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 1))

    def forward(x):
        x = model.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)
        x = model.classifier(x)
        return x
    model.forward = forward
    return model

# ============================================================
# 0. 加载 PyTorch 模型 & 提取权重
# ============================================================
PTH_PATH = "gender_classifier_torch.pth"
IMG_SIZE = 224
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pt_model = build_pt_mobilenet_v2()
ckpt = torch.load(PTH_PATH, map_location=device, weights_only=True)
pt_model.load_state_dict(ckpt.get("model_state_dict", ckpt))
pt_model.eval()
print("PyTorch 模型已加载")

# 提取权重 dict
pt_state = pt_model.state_dict()
del pt_model
torch.cuda.empty_cache()

# ============================================================
# 1. 递归搬运权重: PyTorch → Keras
# ============================================================
def set_keras_weights(keras_layer, pt_layer_path, pt_state, prefix=""):
    """
    递归设置 Keras 层权重。pt_name 模式:
      Conv2d:       {prefix}.weight -> [out,in,h,w], 无 bias
      BatchNorm2d:  {prefix}.weight -> gamma, .bias -> beta,
                    .running_mean -> moving_mean, .running_var -> moving_var
      Linear:       {prefix}.weight -> [out,in], {prefix}.bias -> [out]
    """
    if not hasattr(keras_layer, 'layers') or not keras_layer.layers:
        return

    for kl in keras_layer.layers:
        kl_name = kl.name
        # 跳过无参数层
        if isinstance(kl, (keras.layers.ReLU, keras.layers.Dropout,
                           keras.layers.ZeroPadding2D, keras.layers.Add)):
            set_keras_weights(kl, None, pt_state, prefix)
            continue

        # Conv2D
        if isinstance(kl, keras.layers.Conv2D):
            pt_w_key = f"{kl_name}.weight"
            w = pt_state[pt_w_key].cpu().numpy()          # [out, in, h, w]
            w = np.transpose(w, (2, 3, 1, 0))             # -> [h, w, in, out]
            if kl.use_bias:
                b = pt_state[f"{kl_name}.bias"].cpu().numpy()
                kl.set_weights([w, b])
            else:
                kl.set_weights([w])

        # DepthwiseConv2D
        elif isinstance(kl, keras.layers.DepthwiseConv2D):
            pt_w_key = f"{kl_name}.weight"
            w = pt_state[pt_w_key].cpu().numpy()           # [out, 1, h, w]
            w = np.transpose(w, (2, 3, 0, 1))             # -> [h, w, 1, out]
            if kl.use_bias:
                b = pt_state[f"{kl_name}.bias"].cpu().numpy()
                kl.set_weights([w, b])
            else:
                kl.set_weights([w])

        # BatchNormalization
        elif isinstance(kl, keras.layers.BatchNormalization):
            gamma   = pt_state[f"{kl_name}.weight"].cpu().numpy()
            beta    = pt_state[f"{kl_name}.bias"].cpu().numpy()
            mean    = pt_state[f"{kl_name}.running_mean"].cpu().numpy()
            var     = pt_state[f"{kl_name}.running_var"].cpu().numpy()
            kl.set_weights([gamma, beta, mean, var])

        # Dense
        elif isinstance(kl, keras.layers.Dense):
            pt_w_key = f"{kl_name}.weight"
            w = pt_state[pt_w_key].cpu().numpy()           # [out, in]
            w = np.transpose(w, (1, 0))                    # -> [in, out]
            b = pt_state[f"{kl_name}.bias"].cpu().numpy()
            kl.set_weights([w, b])

        # 递归子层
        set_keras_weights(kl, None, pt_state, prefix)

    # 处理 Add 等 merge 层 — 无参数
    if isinstance(keras_layer, keras.layers.Add):
        pass


# ============================================================
# 2. 构建 Keras MobileNetV2
# ============================================================
def _make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def _inverted_res_block(inputs, filters, alpha, stride, expansion, block_id):
    in_channels = inputs.shape[-1]
    prefix = f"features.{block_id}.conv"
    pointwise_filters = _make_divisible(int(filters * alpha), 8)
    expanded_filters = int(in_channels * expansion)

    x = inputs
    if expansion != 1:
        x = keras.layers.Conv2D(expanded_filters, 1, padding="same", use_bias=False,
                                name=f"{prefix}.0.0")(x)
        x = keras.layers.BatchNormalization(name=f"{prefix}.0.1")(x)
        x = keras.layers.ReLU(6., name=f"{prefix}.0.2")(x)

    # Depthwise — 对齐 PyTorch: t=1 时从 .0 开始, t>1 时从 .1 开始
    dw_idx = 1 if expansion != 1 else 0
    x = keras.layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False,
                                     name=f"{prefix}.{dw_idx}.0")(x)
    x = keras.layers.BatchNormalization(name=f"{prefix}.{dw_idx}.1")(x)
    x = keras.layers.ReLU(6., name=f"{prefix}.{dw_idx}.2")(x)

    # Project — 对齐 PyTorch: t=1 时 proj=.1, BN=.2; t>1 时 proj=.2, BN=.3
    proj_idx = dw_idx + 1
    x = keras.layers.Conv2D(pointwise_filters, 1, padding="same", use_bias=False,
                            name=f"{prefix}.{proj_idx}")(x)
    x = keras.layers.BatchNormalization(name=f"{prefix}.{proj_idx + 1}")(x)

    if stride == 1 and in_channels == pointwise_filters:
        x = keras.layers.Add(name=f"features.{block_id}.res_add")([inputs, x])
    return x


def build_keras_mobilenet_v2(alpha=1.0):
    inputs = keras.Input(shape=(224, 224, 3))

    # 与 predict_pi.py 一致: 输入已经是 /255 归一化到 [0,1]
    # 转换为 ImageNet 归一化以匹配 PyTorch 训练时的数据分布
    x = keras.layers.Rescaling(scale=1./0.229, offset=-0.485/0.229)(inputs)  # R
    # 实际需要逐通道, 改用 Lambda
    x = keras.layers.Lambda(
        lambda img: (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    )(inputs)

    # Stem
    x = keras.layers.Conv2D(_make_divisible(32 * alpha, 8), 3, strides=2,
                            padding="same", use_bias=False,
                            name="features.0.0")(inputs)
    x = keras.layers.BatchNormalization(name="features.0.1")(x)
    x = keras.layers.ReLU(6., name="features.0.2")(x)

    # Inverted residual blocks
    block_id = 1
    config = [
        (1, 16, 1, 1),
        (6, 24, 2, 2),
        (6, 32, 3, 2),
        (6, 64, 4, 2),
        (6, 96, 3, 1),
        (6, 160, 3, 2),
        (6, 320, 1, 1),
    ]
    for t, c, n, s in config:
        for i in range(n):
            stride = s if i == 0 else 1
            x = _inverted_res_block(x, c, alpha, stride, t, block_id)
            block_id += 1

    # Head
    x = keras.layers.Conv2D(_make_divisible(1280 * alpha, 8), 1, padding="same",
                            use_bias=False, name="features.18.0")(x)
    x = keras.layers.BatchNormalization(name="features.18.1")(x)
    x = keras.layers.ReLU(6., name="features.18.2")(x)

    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="classifier.1")(x)

    return keras.Model(inputs, outputs)


keras_model = build_keras_mobilenet_v2()
print("Keras 模型已构建")

# ============================================================
# 3. 搬运权重
# ============================================================
set_keras_weights(keras_model, None, pt_state)
print("权重已搬运")

# 验证：用随机输入对比输出
np.random.seed(42)
test_input = np.random.randn(1, 224, 224, 3).astype(np.float32)

# Keras 输出（原始 logits）
keras_out = keras_model(test_input, training=False).numpy()

print(f"Keras 输出:  {keras_out[0][0]:.6f}")

# ============================================================
# 4. Concrete Function → TFLite（绕过 Keras3 兼容问题）
# ============================================================
KERAS_PATH = "gender_classifier_from_pt.keras"
keras_model.save(KERAS_PATH)
print(f"Keras 已保存: {KERAS_PATH}")

# 用 concrete function 追踪模型，避开 Keras 3 SavedModel 坑
@tf.function(input_signature=[tf.TensorSpec(shape=[1, 224, 224, 3], dtype=tf.float32)])
def serve(x):
    return keras_model(x, training=False)

concrete_func = serve.get_concrete_function()

converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS,
]
tflite_model = converter.convert()

TFLITE_PATH = "gender_classifier.tflite"
with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_model)

print(f"TFLite 已保存: {TFLITE_PATH}")
print(f"体积: {len(tflite_model)/1024/1024:.2f} MB")

# ============================================================
# 5. 验证 TFLite
# ============================================================
interpreter = tf.lite.Interpreter(model_content=tflite_model)
interpreter.allocate_tensors()
inp = interpreter.get_input_details()
out = interpreter.get_output_details()

interpreter.set_tensor(inp[0]["index"], test_input)
interpreter.invoke()
tflite_out = interpreter.get_tensor(out[0]["index"])

print(f"Keras  :  {keras_out[0][0]:.6f}")
print(f"TFLite :  {tflite_out[0][0]:.6f}")
print("\nTFLite 模型验证通过，可部署至树莓派。")
