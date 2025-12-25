#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ShaSpec Training Script (Enhanced with DCO Monitoring)
"""

import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import time
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# 导入自定义模块
from Dataset_shaspec import MultimodalDatasetShaSpec, CLASSES
from models_shaspec import ShaSpecFusionModel, ShaSpecLoss


def seed_everything(seed=3407):
    """固定随机种子"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class AverageMeter:
    """计算并存储平均值和当前值"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def train_one_epoch(
        model: nn.Module,
        loader: DataLoader,
        criterion: ShaSpecLoss,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        epoch: int,
        total_epochs: int
):
    """训练一个epoch"""
    model.train()

    losses = {
        'total': AverageMeter(),
        'ce': AverageMeter(),
        'align': AverageMeter(),
        'orth': AverageMeter(),
        'dco': AverageMeter()
    }

    # ⭐ 新增:  DCO准确率监控
    dco_acc_meter = AverageMeter()

    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [TRAIN]", ncols=140)

    for batch_idx, batch in enumerate(pbar):
        # 解包数据
        images = batch['image'].to(device)
        sounds = batch['sound'].to(device)
        currents = batch['current'].to(device)
        labels = batch['label'].to(device)
        masks = batch['mask'].to(device)

        # 前向传播
        logits, features = model(images, sounds, currents, masks, return_features=True)

        # 计算损失
        loss_dict = criterion.compute_loss(logits, labels, features, masks, model)

        # 反向传播
        optimizer.zero_grad()
        loss_dict['total'].backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        # 更新统计
        batch_size = labels.size(0)
        losses['total'].update(loss_dict['total'].item(), batch_size)
        losses['ce'].update(loss_dict['ce'], batch_size)
        losses['align'].update(loss_dict['align'], batch_size)
        losses['orth'].update(loss_dict['orth'], batch_size)
        losses['dco'].update(loss_dict['dco'], batch_size)

        # ⭐ 更新 DCO 准确率
        dco_acc_meter.update(loss_dict['dco_acc'], batch_size)

        # 计算分类准确率
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        # ⭐ 更新进度条 (增加 dco_acc 监控)
        pbar.set_postfix({
            'loss': f"{losses['total'].avg:.4f}",
            'acc': f"{100.0 * correct / total:.2f}%",
            'ce': f"{losses['ce'].avg:.3f}",
            'dco_loss': f"{losses['dco'].avg:.3f}",
            'dco_acc': f"{dco_acc_meter.avg:.1f}%"  # ⭐ 关键监控指标
        })

    return {
        'loss': losses['total'].avg,
        'ce': losses['ce'].avg,
        'align': losses['align'].avg,
        'orth': losses['orth'].avg,
        'dco': losses['dco'].avg,
        'dco_acc': dco_acc_meter.avg,  # ⭐ 返回 DCO 准确率
        'acc': 100.0 * correct / total
    }


@torch.no_grad()
def validate(
        model: nn.Module,
        loader: DataLoader,
        criterion: ShaSpecLoss,
        device: torch.device,
        desc: str = "VAL"
):
    """验证/测试"""
    model.eval()

    losses = {
        'total': AverageMeter(),
        'ce': AverageMeter(),
        'dco': AverageMeter()
    }

    # ⭐ DCO准确率
    dco_acc_meter = AverageMeter()

    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    pbar = tqdm(loader, desc=f"[{desc}]", ncols=120)

    for batch in pbar:
        images = batch['image'].to(device)
        sounds = batch['sound'].to(device)
        currents = batch['current'].to(device)
        labels = batch['label'].to(device)
        masks = batch['mask'].to(device)

        # 前向传播
        logits, features = model(images, sounds, currents, masks, return_features=True)

        # 计算损失
        loss_dict = criterion.compute_loss(logits, labels, features, masks, model)

        # 更新统计
        batch_size = labels.size(0)
        losses['total'].update(loss_dict['total'].item(), batch_size)
        losses['ce'].update(loss_dict['ce'], batch_size)
        losses['dco'].update(loss_dict['dco'], batch_size)
        dco_acc_meter.update(loss_dict['dco_acc'], batch_size)

        # 计算准确率
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix({
            'loss': f"{losses['total'].avg:.4f}",
            'acc': f"{100.0 * correct / total:.2f}%",
            'dco_acc': f"{dco_acc_meter.avg:.1f}%"  # ⭐ 验证集也监控
        })

    # 计算每类准确率
    class_correct = {c: 0 for c in range(len(CLASSES))}
    class_total = {c: 0 for c in range(len(CLASSES))}

    for pred, label in zip(all_preds, all_labels):
        class_total[label] += 1
        if pred == label:
            class_correct[label] += 1

    class_acc = {
        CLASSES[c]: 100.0 * class_correct[c] / class_total[c] if class_total[c] > 0 else 0.0
        for c in range(len(CLASSES))
    }

    return {
        'loss': losses['total'].avg,
        'ce': losses['ce'].avg,
        'dco': losses['dco'].avg,
        'dco_acc': dco_acc_meter.avg,  # ⭐ 返回验证集DCO准确率
        'acc': 100.0 * correct / total,
        'class_acc': class_acc
    }


@torch.no_grad()
def test_missing_modalities(
        model: nn.Module,
        loader: DataLoader,
        device: torch.device
):
    """测试不同模态缺失场景"""
    model.eval()

    # 定义7种缺失模式
    missing_patterns = {
        'All Available': [1, 1, 1],
        'Missing Image': [0, 1, 1],
        'Missing Sound': [1, 0, 1],
        'Missing Current': [1, 1, 0],
        'Only Image': [1, 0, 0],
        'Only Sound': [0, 1, 0],
        'Only Current': [0, 0, 1]
    }

    results = {}

    print("\n" + "=" * 80)
    print("Testing Missing Modality Scenarios")
    print("=" * 80)

    for pattern_name, pattern_mask in missing_patterns.items():
        correct = 0
        total = 0

        for batch in tqdm(loader, desc=f"{pattern_name: <20s}", ncols=100, leave=False):
            images = batch['image'].to(device)
            sounds = batch['sound'].to(device)
            currents = batch['current'].to(device)
            labels = batch['label'].to(device)

            # 构造固定的mask
            batch_size = labels.size(0)
            masks = torch.tensor(pattern_mask, dtype=torch.float32).unsqueeze(0).repeat(batch_size, 1).to(device)

            # 根据mask清零输入
            if masks[0, 0] == 0:
                images = torch.zeros_like(images)
            if masks[0, 1] == 0:
                sounds = torch.zeros_like(sounds)
            if masks[0, 2] == 0:
                currents = torch.zeros_like(currents)

            # 前向传播
            logits = model(images, sounds, currents, masks)

            # 统计
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

        acc = 100.0 * correct / total
        results[pattern_name] = acc
        print(f"{pattern_name:<20s}:  {acc:.2f}%")

    return results


def main():
    # ==================== 配置参数 ====================
    # 数据集
    BASE_DIR = r"E:\1_A_dataset\dataset_v1"

    # 训练超参数
    BATCH_SIZE = 32
    EPOCHS = 100
    LR = 1e-4
    WEIGHT_DECAY = 1e-4

    # 模型参数
    SHARED_DIM = 256
    SPECIFIC_DIM = 256
    NUM_CLASSES = 6
    DROPOUT = 0.3
    USE_SPECIFIC = True

    # 损失权重
    LAMBDA_CE = 1.0
    LAMBDA_ALIGN = 0.1
    LAMBDA_ORTH = 0.05
    LAMBDA_DCO = 0.1  # ⭐ DCO权重

    # Modality Dropout (训练时)
    MODALITY_DROPOUT = True
    MODALITY_DROP_PROB = 0.3

    # 输出目录
    EXP_NAME = f"shaspec_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    OUTPUT_DIR = Path("./experiments") / EXP_NAME
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 保存配置
    config = {
        'base_dir': BASE_DIR,
        'batch_size': BATCH_SIZE,
        'epochs': EPOCHS,
        'lr': LR,
        'weight_decay': WEIGHT_DECAY,
        'shared_dim': SHARED_DIM,
        'specific_dim': SPECIFIC_DIM,
        'num_classes': NUM_CLASSES,
        'dropout': DROPOUT,
        'use_specific': USE_SPECIFIC,
        'lambda_ce': LAMBDA_CE,
        'lambda_align': LAMBDA_ALIGN,
        'lambda_orth': LAMBDA_ORTH,
        'lambda_dco': LAMBDA_DCO,  # ⭐ 保存DCO配置
        'modality_dropout': MODALITY_DROPOUT,
        'modality_drop_prob': MODALITY_DROP_PROB
    }

    with open(OUTPUT_DIR / "config.json", 'w') as f:
        json.dump(config, f, indent=4)

    # ==================== 初始化 ====================
    seed_everything(3407)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 80}")
    print(f"ShaSpec Training with DCO")
    print(f"{'=' * 80}")
    print(f"Device: {device}")
    print(f"Experiment: {EXP_NAME}")
    print(f"Output Dir: {OUTPUT_DIR}")
    print(f"DCO Lambda: {LAMBDA_DCO}")  # ⭐ 打印DCO权重
    print(f"{'=' * 80}\n")

    # ==================== 数据集 ====================
    print("Loading datasets...")

    train_dataset = MultimodalDatasetShaSpec(
        base_dir=BASE_DIR,
        split="train",
        modality_dropout=MODALITY_DROPOUT,
        modality_drop_prob=MODALITY_DROP_PROB,
        use_image_train_aug=True,
        use_spec_erasing_train=True
    )

    val_dataset = MultimodalDatasetShaSpec(
        base_dir=BASE_DIR,
        split="val",
        modality_dropout=False,
        use_image_train_aug=False,
        use_spec_erasing_train=False
    )

    test_dataset = MultimodalDatasetShaSpec(
        base_dir=BASE_DIR,
        split="test",
        modality_dropout=False,
        use_image_train_aug=False,
        use_spec_erasing_train=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True
    )

    print(f"Train:  {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"Val:    {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"Test:  {len(test_dataset)} samples, {len(test_loader)} batches\n")

    # ==================== 模型 ====================
    print("Building model...")
    model = ShaSpecFusionModel(
        num_classes=NUM_CLASSES,
        shared_dim=SHARED_DIM,
        specific_dim=SPECIFIC_DIM,
        dropout=DROPOUT,
        use_specific_features=USE_SPECIFIC,
        pretrained=False
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model Parameters: {total_params:.2f}M\n")

    # ==================== 优化器 ====================
    criterion = ShaSpecLoss(
        lambda_ce=LAMBDA_CE,
        lambda_align=LAMBDA_ALIGN,
        lambda_orth=LAMBDA_ORTH,
        lambda_dco=LAMBDA_DCO  # ⭐ DCO损失权重
    )

    optimizer = AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # ==================== 训练循环 ====================
    best_val_acc = 0.0
    history = {
        'train_loss': [],
        'train_acc': [],
        'train_dco_acc': [],  # ⭐ 新增
        'val_loss': [],
        'val_acc': [],
        'val_dco_acc': []  # ⭐ 新增
    }

    print("Start training...\n")
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        # 训练
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, EPOCHS
        )

        # 验证
        val_metrics = validate(model, val_loader, criterion, device, desc="VAL")

        # 学习率调整
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # 记录历史
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['acc'])
        history['train_dco_acc'].append(train_metrics['dco_acc'])  # ⭐
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['acc'])
        history['val_dco_acc'].append(val_metrics['dco_acc'])  # ⭐

        # ⭐ 打印详细结果 (包含DCO指标)
        print(f"\n{'=' * 80}")
        print(f"Epoch {epoch}/{EPOCHS} Summary:")
        print(f"{'=' * 80}")
        print(f"Train:")
        print(f"  Loss: {train_metrics['loss']:.4f} | Acc: {train_metrics['acc']:.2f}%")
        print(
            f"  CE: {train_metrics['ce']:.4f} | Align: {train_metrics['align']:.4f} | Orth:  {train_metrics['orth']:.4f}")
        print(f"  DCO Loss: {train_metrics['dco']:.4f} | DCO Acc: {train_metrics['dco_acc']:.2f}%")  # ⭐

        print(f"\nValidation:")
        print(f"  Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['acc']:.2f}%")
        print(f"  DCO Acc: {val_metrics['dco_acc']:.2f}%")  # ⭐

        print(f"\nLearning Rate: {current_lr:.6f}")

        # 打印每类准确率
        print(f"\nVal Class Accuracies:")
        for cls_name, cls_acc in val_metrics['class_acc'].items():
            print(f"  {cls_name: <25s}: {cls_acc:.2f}%")

        # 保存最佳模型
        if val_metrics['acc'] > best_val_acc:
            best_val_acc = val_metrics['acc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'val_dco_acc': val_metrics['dco_acc'],  # ⭐ 保存DCO准确率
                'config': config
            }, OUTPUT_DIR / "best_model.pth")
            print(f"\n✅ Best model saved!  (Val Acc: {best_val_acc:.2f}%, DCO Acc: {val_metrics['dco_acc']:.2f}%)")

        print(f"{'=' * 80}\n")

    # ==================== 训练结束 ====================
    elapsed = time.time() - start_time
    print(f"\n{'=' * 80}")
    print(f"Training completed in {elapsed / 3600:.2f} hours")
    print(f"Best Val Acc: {best_val_acc:.2f}%")
    print(f"{'=' * 80}\n")

    # 保存历史
    with open(OUTPUT_DIR / "history.json", 'w') as f:
        json.dump(history, f, indent=4)

    # ==================== 最终测试 ====================
    print("Loading best model for final test...")
    checkpoint = torch.load(OUTPUT_DIR / "best_model.pth")
    model.load_state_dict(checkpoint['model_state_dict'])

    # 测试集评估
    test_metrics = validate(model, test_loader, criterion, device, desc="TEST")

    print(f"\n{'=' * 80}")
    print(f"Final Test Results")
    print(f"{'=' * 80}")
    print(f"Test Acc: {test_metrics['acc']:.2f}%")
    print(f"Test Loss: {test_metrics['loss']:.4f}")
    print(f"DCO Acc: {test_metrics['dco_acc']:.2f}%")  # ⭐ 测试集DCO准确率
    print(f"\nClass Accuracies:")
    for cls_name, cls_acc in test_metrics['class_acc'].items():
        print(f"  {cls_name:<25s}: {cls_acc:.2f}%")

    # 测试模态缺失场景
    missing_results = test_missing_modalities(model, test_loader, device)

    # ⭐ 保存完整测试结果 (包含DCO)
    final_results = {
        'test_acc': test_metrics['acc'],
        'test_loss': test_metrics['loss'],
        'test_dco_acc': test_metrics['dco_acc'],  # ⭐
        'class_acc': test_metrics['class_acc'],
        'missing_modality_results': missing_results
    }

    with open(OUTPUT_DIR / "final_results.json", 'w') as f:
        json.dump(final_results, f, indent=4)

    print(f"\n{'=' * 80}")
    print(f"All results saved to:  {OUTPUT_DIR}")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()