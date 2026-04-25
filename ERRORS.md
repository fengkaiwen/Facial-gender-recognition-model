# 搭建过程中遇到的所有错误与解决方案

> 环境：Windows 11 + RTX 5060 Ti + Python 3.11 (conda)

---

## 1. TensorFlow 在 Windows 不支持 GPU

**报错信息：**
```
TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11.
Even if CUDA/cuDNN are installed, GPU will not be used.
All physical devices: ['CPU:/physical_device:CPU:0']
GPU 数量: 0
```

**原因：** TensorFlow 从 2.11 开始移除了 Windows 原生 CUDA GPU 支持。

**解决：** 放弃 TensorFlow，改用 PyTorch。PyTorch 在 Windows 上原生支持 CUDA。本项目最终使用 `torch 2.10.0+cu130`。

---

## 2. ModuleNotFoundError: No module named 'tensorflow'

**原因：** conda 环境中未安装 TensorFlow。后改用 PyTorch，此问题不再相关。

---

## 3. DATA_ROOT 路径含有空格导致目录找不到

**报错信息：**
```
FileNotFoundError: data_root=e:/backgs/projets/Gender judgment does not exist
```

**原因：** `train.py` 中 `DATA_ROOT = "e:/backgs/projets/Gender judgment"` 用了空格，实际目录是 `Gender_judgment`（下划线）。

**修复：** 将路径改为 `"e:/backgs/projets/Gender_judgment"`。

---

## 4. numpy 2.4.2 导入卡死

**现象：** `import numpy` 后程序无输出、不报错、不退出。

**原因：** numpy 2.4.2 的 C 扩展 DLL 在 conda 环境中与 MSVC 运行时冲突。

**解决：** 重装 numpy 到稳定版本：
```bash
pip install "numpy<2.4" --force-reinstall --no-cache-dir
```
后续发现在 PyTorch 环境下 numpy 2.4.2 正常，应与 TensorFlow 的某些依赖冲突有关。用 PyTorch 生态完全规避了此问题。

---

## 5. Pillow DLL 加载失败

**报错信息：**
```
ImportError: DLL load failed while importing _imaging: 操作系统无法运行 %1。
```

**原因：** Pillow 的 `_imaging.pyd` 依赖缺失的 MSVC 运行时 DLL，或 conda 环境与 pip 安装的版本冲突。

**解决：** 
```bash
pip uninstall Pillow -y
pip install Pillow==11.0.0 --no-cache-dir
```
如果仍然失败，则在脚本中直接避免 `torchvision` 的导入（torchvision 会触发 Pillow），改用纯 PyTorch 重建模型结构。

---

## 6. torchvision 导入链触发 PIL 错误

**现象：** 即使 Pillow 已修复，`from torchvision import models` 有时仍失败。`torchvision/__init__.py` 会导入 `datasets` → `PIL.Image`，一旦 PIL 损坏整个链条崩溃。

**解决：** 在 `convert_torch_to_tflite.py` 中不依赖 torchvision，用纯 PyTorch 重建 MobileNetV2 结构（严格的 `ConvBNActivation` + `InvertedResidual`），保证 state_dict key 与 torchvision 版本完全一致。

---

## 7. onnx2tf 依赖链灾难

**现象：** 安装 `onnx2tf` 后，import 时报缺失模块，逐个安装后发现依赖链极深：

```
ModuleNotFoundError: No module named 'tf_keras'
ModuleNotFoundError: No module named 'onnx_graphsurgeon'
ModuleNotFoundError: No module named 'psutil'
ModuleNotFoundError: No module named 'ai_edge_litert'
```

**解决：** 放弃 ONNX 中转路径，改用**权重直搬法**：在 TF Keras 中重建模型 → 从 PyTorch state_dict 逐层搬运权重 → 直接导出 TFLite。零外部依赖。

---

## 8. state_dict key 不匹配

**报错信息：**
```
Missing key(s) in state_dict: "features.1.conv.0.weight"...
Unexpected key(s) in state_dict: "features.1.conv.0.0.weight"...
size mismatch for features.1.conv.1.weight: copying a param with shape
    torch.Size([16, 32, 1, 1]) from checkpoint, the shape in current model is torch.Size([32]).
```

**原因：** 手写版 MobileNetV2 与 torchvision 内部结构不同：
- torchvision 用 `Conv2dNormActivation`（嵌套 `Sequential(Conv, BN, ReLU)`）
- 手写版把 Conv + BN + ReLU 展平放在同一层级

**解决：** 重写 `ConvBNActivation` 和 `InvertedResidual`，严格模拟 torchvision 的每一层命名和嵌套层级。

---

## 9. Keras 3 + TF 2.21 TFLite 转换兼容性

**报错信息：**
```
TypeError: 'NoneType' object is not callable
  in tflite_keras_util.py: with keras_deps.get_call_context_function()().enter(...)
```

**原因：** TF 2.21 自带的 Keras 3 与 TFLite 转换器的 `from_keras_model` API 不兼容。

**解决：** 改为 `tf.function` + `from_concrete_functions` 路径：
```python
@tf.function(input_signature=[tf.TensorSpec(shape=[1, 224, 224, 3], dtype=tf.float32)])
def serve(x):
    return model(x, training=False)

converter = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()])
```

---

## 10. TFLite 量化输出 NaN

**现象：** TFLite 输出 `nan`，体积仅 0.18 MB。

**原因：** `tf.saved_model.save()` 导出 Keras 3 模型到 SavedModel 时权重丢失。

**解决：** 使用 concrete function 路径（见上一条），权重正确保留。2.40 MB 体积正常。

---

## 11. 训练时 oneDNN 警告刷屏

**现象：**
```
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:xxx port.cc:153] oneDNN custom operations are on...
```

**原因：** TensorFlow 被某个 sitecustomize.py 或 .pth 文件自动导入（即使脚本只用 PyTorch），oneDNN 日志干扰输出。

**解决：** 无害，可忽略。如需静音：`$env:TF_CPP_MIN_LOG_LEVEL="3"`。

---

## 12. Windows DataLoader 多进程递归

**风险：** PyTorch `DataLoader` 在 Windows 上需 `if __name__ == "__main__":` 保护，否则子进程会重新执行脚本。

**修复：** `train_torch.py` 中所有执行代码包裹在 `main()` 函数内，底部加 `if __name__ == "__main__": main()`。

---

## 13. ImageFolder 将隐藏目录认作类别

**报错：**
```
FileNotFoundError: Found no valid file for the classes .claude, .idea, .vscode.
```

**原因：** `torchvision.datasets.ImageFolder` 将所有子目录视为类别，包括 IDE 生成的点开头隐藏目录。

**修复：** 创建 `FilteredImageFolder` 子类，重写 `find_classes` 过滤 `.` 开头的目录。

---

## 14. torch 属性名差异

**报错：** `AttributeError: 'torch._C._CudaDeviceProperties' object has no attribute 'total_mem'`

**原因：** PyTorch 2.10 的属性名是 `total_memory` 而非 `total_mem`。

**修复：** 使用 `torch.cuda.get_device_properties(i).total_memory`。

---

## 总结：最终可用技术栈

| 组件 | 版本 | 备注 |
|------|------|------|
| Python | 3.11.14 | conda |
| PyTorch | 2.10.0+cu130 | CUDA 13 原生支持 RTX 5060 Ti |
| TensorFlow | 2.21.0 | 仅用于 TF→TFLite 转换（CPU） |
| ONNX | — | 未使用（权重直搬代替） |
| TFLite | schema v3 | 2.40 MB，含 ImageNet 归一化 + sigmoid |
