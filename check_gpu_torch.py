"""PyTorch GPU 验证 - 确认 CUDA 和 RTX 5060 Ti 是否正常"""
import sys

print("=" * 60)
print("PyTorch GPU 诊断")
print("=" * 60)

print(f"\nPython:  {sys.executable}")

print("\n[1] PyTorch 导入...")
try:
    import torch
    print(f"    PyTorch 版本: {torch.__version__}")
    print(f"    CUDA 编译版本: {torch.version.cuda}")
except ImportError as e:
    print(f"    PyTorch 未安装: {e}")
    sys.exit(1)

print("\n[2] CUDA 状态...")
print(f"    CUDA 可用:       {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("    >>> CUDA 不可用，将只能用 CPU 训练")
    sys.exit(1)

print(f"    GPU 数量:        {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"    GPU[{i}]:         {torch.cuda.get_device_name(i)}")
    print(f"    计算能力:        {torch.cuda.get_device_capability(i)}")
    mem_gb = torch.cuda.get_device_properties(i).total_memory / (1024**3)
    print(f"    显存:            {mem_gb:.1f} GB")

print("\n[3] cuDNN 状态...")
print(f"    cuDNN 可用:      {torch.backends.cudnn.is_available()}")
print(f"    cuDNN 版本:      {torch.backends.cudnn.version()}")

print("\n[4] 混合精度支持...")
print(f"    float16 支持:    {torch.cuda.get_device_capability()[0] >= 7}")
print(f"    bfloat16 支持:   {torch.cuda.is_bf16_supported()}")

print("\n[5] 小型张量测试...")
x = torch.randn(64, 3, 224, 224, device='cuda')
model = torch.nn.Conv2d(3, 32, 3, padding=1).cuda()
y = model(x)
print(f"    输入 shape: {tuple(x.shape)}, 输出 shape: {tuple(y.shape)}")
print(f"    数据类型:   {y.dtype}")
print("    前向传播 OK")

print("\n[6] 混合精度测试...")
with torch.cuda.amp.autocast(dtype=torch.float16):
    y_fp16 = model(x)
print(f"    fp16 输出 shape: {tuple(y_fp16.shape)}")
print(f"    fp16 数据类型:   {y_fp16.dtype}")
print("    混合精度 OK")

print("\n" + "=" * 60)
print("GPU 验证全部通过，可以开始训练！")
print("=" * 60)
