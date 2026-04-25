"""
人脸性别分类 — 树莓派边缘推理脚本
依赖: tflite-runtime, opencv-python-headless, numpy
"""
import numpy as np
import cv2
from tflite_runtime.interpreter import Interpreter

# ============================================================
# 配置
# ============================================================
MODEL_PATH = "gender_classifier.tflite"
IMG_SIZE = (224, 224)

# 加载模型
interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


def preprocess_image(image_path):
    """
    预处理必须与训练阶段严格一致:
    - RGB 色彩空间
    - resize 到 224x224
    - /255 归一化到 [0, 1]
    - 扩展 batch 维度 → (1, 224, 224, 3)
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # BGR → RGB
    img = cv2.resize(img, IMG_SIZE)               # 缩放
    img = img.astype(np.float32) / 255.0          # 归一化（与 Rescaling(1./255) 一致）
    img = np.expand_dims(img, axis=0)             # 添加 batch 维度
    return img


def predict_gender(image_path):
    """
    返回 (label, confidence)
    label: 'man' 或 'woman'
    confidence: 0-1 之间的浮点数
    """
    img = preprocess_image(image_path)
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    prob = float(output[0][0])
    label = "woman" if prob >= 0.5 else "man"
    confidence = prob if prob >= 0.5 else 1.0 - prob
    return label, confidence


# ============================================================
# 命令行使用
# ============================================================
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python predict_pi.py <图片路径>")
        sys.exit(1)

    image_path = sys.argv[1]
    label, confidence = predict_gender(image_path)
    print(f"预测结果: {label}")
    print(f"置信度:   {confidence:.4f}")
