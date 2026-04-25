# 人脸性别分类

基于 MobileNetV2 迁移学习的人脸性别二分类（man / woman），训练于 PC（RTX 5060 Ti），部署至树莓派 4B。

## 快速开始

```bash
# PC 端：训练
python separate_by_gender.py    # ① 数据准备（需 UTKFace 数据集）
python shuffle_files.py         # ② 打乱文件名
python train_torch.py           # ③ 训练（GPU）

# PC 端：转换 TFLite
python convert_torch_to_tflite.py  # ④ 导出 .tflite

# 树莓派端：推理
python predict_pi.py <图片路径>    # ⑤ 边缘推理
```

## 环境要求

### PC 训练端
| 组件 | 版本 |
|------|------|
| Python | ≥ 3.11 |
| PyTorch | 2.10+ (CUDA 13) |
| torchvision | ≥ 0.20 |
| TensorFlow | 2.21 (仅用于 TFLite 转换) |
| GPU | NVIDIA RTX 5060 Ti 16GB |

### 树莓派端
```bash
pip install tflite-runtime opencv-python-headless numpy
```

## 项目结构

```
├── separate_by_gender.py         # ① 数据准备：UTKFace → man/ + woman/
├── shuffle_files.py              # ② 打乱文件名
├── train_torch.py                # ③ PyTorch 训练脚本
├── convert_torch_to_tflite.py    # ④ PyTorch → TFLite 转换
├── predict_pi.py                 # ⑤ 树莓派推理脚本
├── check_gpu_torch.py            # GPU 诊断工具
├── gender_classifier.tflite      # 最终部署模型 (2.40 MB)
├── gender_classifier_torch.pth   # PyTorch 训练权重
├── checkpoint_finetune_torch.pth # 微调阶段最佳 checkpoint
├── ERRORS.md                     # 踩坑记录
└── 脚本运行顺序.md               # 详细流程说明
```

## 训练结果

| 指标 | 值 |
|------|------|
| 训练集 | 14,600 张 |
| 验证集 | 3,649 张 |
| 模型 | MobileNetV2 (ImageNet 预训练) |
| 阶段一（冻结）最佳准确率 | 83.27% |
| 阶段二（微调）最佳准确率 | **93.37%** |
| 混合精度 | float16 (AMP) |
| 输入尺寸 | 224×224 RGB |

## 模型规格

| 属性 | 值 |
|------|------|
| 格式 | TFLite (FlatBuffers) |
| 量化 | 动态范围 (float32 → int8) |
| 体积 | 2.40 MB |
| 输入 | `[1, 224, 224, 3]` float32, [0, 1] (除以255) |
| 输出 | `[1, 1]` float32, [0, 1] 概率 (≥0.5 = woman) |
| 预处理 | 模型内部含 ImageNet 归一化 (mean/std) + sigmoid |

## 注意事项

- **TensorFlow 2.11+ 不支持 Windows GPU 原生加速**，因此训练改用 PyTorch
- TFLite 模型已在树莓派 4B 上验证通过，推理速度约 100-300ms/张
- 输入图片需先除以 255 归一化到 [0, 1]（与 `predict_pi.py` 中一致）
- 模型内部自动处理 ImageNet 归一化和 sigmoid，调用方无需额外处理

## Acknowledgements

- 数据集：[UTKFace](https://susanqq.github.io/UTKFace/)
- 骨干网络：MobileNetV2 (Google, 2018)
# 面部性别识别模型
