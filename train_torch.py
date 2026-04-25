"""
人脸性别分类 — MobileNetV2 迁移学习 (PyTorch 版)
支持 RTX 5060 Ti + CUDA 13，混合精度 (AMP) 训练
"""
import os
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, models, transforms
from torchvision.models import MobileNet_V2_Weights


# ============================================================
# 数据类 & 辅助类
# ============================================================
class FilteredImageFolder(datasets.ImageFolder):
    """排除隐藏目录（.claude, .idea 等）"""
    def find_classes(self, directory):
        classes = sorted(
            entry.name for entry in os.scandir(directory)
            if entry.is_dir() and not entry.name.startswith(".")
        )
        class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        return classes, class_to_idx


class EarlyStopping:
    def __init__(self, patience, mode="max", restore_best=True):
        self.patience = patience
        self.mode = mode
        self.restore_best = restore_best
        self.counter = 0
        self.best_score = -float("inf") if mode == "max" else float("inf")
        self.best_weights = None
        self.stopped = False

    def __call__(self, model, score):
        improved = (self.mode == "max" and score > self.best_score) or \
                   (self.mode == "min" and score < self.best_score)
        if improved:
            self.best_score = score
            self.counter = 0
            if self.restore_best:
                self.best_weights = copy.deepcopy(model.state_dict())
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.stopped = True
            if self.restore_best and self.best_weights is not None:
                model.load_state_dict(self.best_weights)
        return False


# ============================================================
# 训练 / 验证
# ============================================================
def train_epoch(model, loader, criterion, optimizer, scaler, device, use_amp):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device, dtype=torch.float32).unsqueeze(1)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(outputs) > 0.5).float()
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return running_loss / total, correct / total


def validate(model, loader, criterion, device, use_amp):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device, dtype=torch.float32).unsqueeze(1)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return running_loss / total, correct / total


def train_phase(model, train_loader, val_loader, optimizer, scheduler,
                epochs, patience, checkpoint_path, writer, phase_name,
                criterion, scaler, device, use_amp):
    early_stop = EarlyStopping(patience=patience, mode="max", restore_best=True)
    best_acc = 0.0

    for epoch in range(epochs):
        start = time.time()
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp)
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, use_amp)

        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - start

        print(f"Epoch {epoch+1:3d}/{epochs} | "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f} | "
              f"lr={current_lr:.2e}  {elapsed:.0f}s")

        step = epoch + 1
        writer.add_scalars(f"{phase_name}/loss",
                           {"train": train_loss, "val": val_loss}, step)
        writer.add_scalars(f"{phase_name}/acc",
                           {"train": train_acc, "val": val_acc}, step)
        writer.add_scalar(f"{phase_name}/lr", current_lr, step)

        improved = early_stop(model, val_acc)
        if improved:
            torch.save(model.state_dict(), checkpoint_path)
            best_acc = val_acc
            print(f"  -> 保存最佳模型 (val_acc={val_acc:.4f})")

        if early_stop.stopped:
            print(f"早停触发 (patience={patience})，最佳 val_acc={best_acc:.4f}")
            break

    return best_acc


# ============================================================
# 主函数
# ============================================================
def main():
    # 0. 环境检测与 GPU 配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {gpu_name}  ({mem_gb:.1f} GB)")
        print(f"CUDA: {torch.version.cuda},  cuDNN: {torch.backends.cudnn.version()}")
        use_amp = True
    else:
        print("警告: 未检测到 GPU，将使用 CPU 训练（速度会很慢）")
        use_amp = False

    print(f"PyTorch: {torch.__version__},  设备: {device}")

    # 1. 数据预处理
    DATA_ROOT = Path("e:/backgs/projets/Gender_judgment")
    IMG_SIZE = 224
    BATCH_SIZE = 64
    VALIDATION_SPLIT = 0.2
    SEED = 123
    NUM_WORKERS = min(4, os.cpu_count() or 1)

    torch.manual_seed(SEED)

    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    full_dataset = FilteredImageFolder(root=str(DATA_ROOT), transform=train_transform)
    val_dataset = FilteredImageFolder(root=str(DATA_ROOT), transform=val_transform)

    print(f"类别: {full_dataset.classes}")
    assert full_dataset.classes == ["man", "woman"], \
        f"标签顺序异常: {full_dataset.classes}"

    total = len(full_dataset)
    val_size = int(total * VALIDATION_SPLIT)
    train_size = total - val_size

    generator = torch.Generator().manual_seed(SEED)
    train_subset, val_subset = random_split(
        full_dataset, [train_size, val_size], generator=generator)
    val_subset.dataset = val_dataset

    print(f"训练集: {train_size} 张,  验证集: {val_size} 张")

    train_loader = DataLoader(
        train_subset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0),
    )
    val_loader = DataLoader(
        val_subset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0),
    )

    # 2. 构建模型
    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.last_channel, 1),
    )
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"参数: {total_params:,} (可训练: {trainable:,})")

    # 3. 阶段一：冻结训练
    print("\n" + "=" * 60)
    print("阶段一：冻结骨干网络，仅训练分类头")
    print("=" * 60)

    for param in model.features.parameters():
        param.requires_grad = False

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-7)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数: {trainable:,}")

    writer = SummaryWriter(log_dir="./logs_torch")
    phase1_acc = train_phase(
        model, train_loader, val_loader, optimizer, scheduler,
        epochs=15, patience=5,
        checkpoint_path="checkpoint_best_torch.pth",
        writer=writer, phase_name="frozen",
        criterion=criterion, scaler=scaler, device=device, use_amp=use_amp,
    )
    writer.close()

    # 4. 阶段二：微调
    print("\n" + "=" * 60)
    print("阶段二：微调骨干网络后半部分层")
    print("=" * 60)

    for param in model.features.parameters():
        param.requires_grad = True

    n_layers = len(list(model.features.children()))
    fine_tune_at = int(n_layers * 2 / 3)
    for i, child in enumerate(model.features.children()):
        if i < fine_tune_at:
            for param in child.parameters():
                param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数: {trainable:,}")

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=0.00001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-7)

    writer = SummaryWriter(log_dir="./logs_finetune_torch")
    phase2_acc = train_phase(
        model, train_loader, val_loader, optimizer, scheduler,
        epochs=15, patience=3,
        checkpoint_path="checkpoint_finetune_torch.pth",
        writer=writer, phase_name="finetune",
        criterion=criterion, scaler=scaler, device=device, use_amp=use_amp,
    )
    writer.close()

    # 5. 保存模型
    final_path = "gender_classifier_torch.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": ["man", "woman"],
        "img_size": IMG_SIZE,
    }, final_path)
    print(f"\n模型已保存: {final_path}")

    val_loss, val_acc = validate(model, val_loader, criterion, device, use_amp)
    print("=" * 60)
    print(f"验证集准确率: {val_acc:.4f}  |  验证集损失: {val_loss:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
