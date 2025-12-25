#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速诊断Encoder输出范围
"""

import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import numpy as np
from tqdm import tqdm

from Dataset_shaspec import MultimodalDatasetShaSpec, CLASSES
from models_shaspec import ShaSpecFusionModel

# ==================== 配置 ====================
BASE_DIR = r'E:\1_A_dataset\dataset_v1'
CHECKPOINT_PATH = r'E:\1_A_dataset\a_methods\ShaSpec\experiments\shaspec_20251225_001857\best_model.pth'  # 修改为您的路径
NUM_SAMPLES = 200  # 采样数量
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ==================== 加载模型 ====================
print("\n" + "=" * 80)
print(" " * 25 + "Encoder Output Range Diagnosis")
print("=" * 80)

print(f"\n🖥️  Device: {DEVICE}")

# 加载数据集
print(f"\n📁 Loading dataset from: {BASE_DIR}")
dataset = MultimodalDatasetShaSpec(
    base_dir=BASE_DIR,
    split='train',
    modality_dropout=False,
    use_image_train_aug=False,
    use_spec_erasing_train=False
)
print(f"   Total samples: {len(dataset)}")

# 加载模型
print(f"\n🏗️  Loading model...")
model = ShaSpecFusionModel(
    num_classes=6,
    shared_dim=256,
    specific_dim=256,
    use_specific_features=True
).to(DEVICE).eval()

if os.path.exists(CHECKPOINT_PATH):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    val_acc = checkpoint.get('val_acc', 0)
    print(f"   ✅ Loaded checkpoint (Val Acc: {val_acc:.2f}%)")
else:
    print(f"   ⚠️  Checkpoint not found:  {CHECKPOINT_PATH}")
    print(f"   Using randomly initialized model")

# ==================== 收集数据 ====================
print(f"\n📊 Collecting statistics from {NUM_SAMPLES} samples...")

# 存储统计
stats = {
    'image': {'shared': [], 'specific': []},
    'sound': {'shared': [], 'specific': []},
    'current': {'shared': [], 'specific': []}
}

with torch.no_grad():
    for i in tqdm(range(min(NUM_SAMPLES, len(dataset))), desc="Sampling"):
        sample = dataset[i]

        # 准备输入
        images = sample['image'].unsqueeze(0).to(DEVICE)
        sounds = sample['sound'].unsqueeze(0).to(DEVICE)
        currents = sample['current'].unsqueeze(0).to(DEVICE)
        masks = sample['mask'].unsqueeze(0).to(DEVICE)

        # 前向传播
        _, features = model(images, sounds, currents, masks, return_features=True)

        # 提取特征（转到CPU）
        shared_img, shared_snd, shared_cur = features['shared']
        specific_img, specific_snd, specific_cur = features['specific']

        # 存储
        stats['image']['shared'].append(shared_img.cpu().numpy())
        stats['image']['specific'].append(specific_img.cpu().numpy())

        stats['sound']['shared'].append(shared_snd.cpu().numpy())
        stats['sound']['specific'].append(specific_snd.cpu().numpy())

        stats['current']['shared'].append(shared_cur.cpu().numpy())
        stats['current']['specific'].append(specific_cur.cpu().numpy())

# 合并所有样本
for modality in ['image', 'sound', 'current']:
    for feat_type in ['shared', 'specific']:
        stats[modality][feat_type] = np.concatenate(stats[modality][feat_type], axis=0)

print(f"✅ Collected {NUM_SAMPLES} samples")

# ==================== 分析结果 ====================
print("\n" + "=" * 80)
print("📈 Encoder Output Analysis")
print("=" * 80)

# 1. 数值范围统计
print("\n1️⃣  Value Range Statistics:")
print("-" * 80)

for modality in ['image', 'sound', 'current']:
    print(f"\n🎯 {modality.upper()} Encoder:")

    for feat_type in ['shared', 'specific']:
        data = stats[modality][feat_type]

        min_val = data.min()
        max_val = data.max()
        mean_val = data.mean()
        std_val = data.std()
        median_val = np.median(data)

        print(f"   {feat_type.capitalize(): <10s}:  "
              f"range=[{min_val: >8.3f}, {max_val:>8.3f}], "
              f"mean={mean_val:>7.3f}±{std_val:.3f}, "
              f"median={median_val:>7.3f}")

# 2. L2范数统计（最重要）
print("\n" + "=" * 80)
print("2️⃣  L2 Norm Statistics (Feature Vector Length):")
print("-" * 80)

norm_summary = {}

for modality in ['image', 'sound', 'current']:
    norm_summary[modality] = {}

    print(f"\n🎯 {modality.upper()} Encoder:")

    for feat_type in ['shared', 'specific']:
        data = stats[modality][feat_type]
        norms = np.linalg.norm(data, axis=1)

        mean_norm = norms.mean()
        std_norm = norms.std()
        min_norm = norms.min()
        max_norm = norms.max()

        norm_summary[modality][feat_type] = mean_norm

        print(f"   {feat_type.capitalize():<10s}: "
              f"mean={mean_norm:>7.3f}±{std_norm:.3f}, "
              f"range=[{min_norm:>7.3f}, {max_norm:>7.3f}]")

# 3. 跨模态对比
print("\n" + "=" * 80)
print("3️⃣  Cross-Modality Comparison:")
print("-" * 80)

print(f"\n{'Modality':<15s} {'Shared L2':<15s} {'Specific L2':<15s} {'Ratio (S/Sp)':<15s}")
print("-" * 60)

for modality in ['image', 'sound', 'current']:
    shared_norm = norm_summary[modality]['shared']
    specific_norm = norm_summary[modality]['specific']
    ratio = shared_norm / specific_norm if specific_norm > 0 else 0

    print(f"{modality.capitalize():<15s} "
          f"{shared_norm:<15.3f} "
          f"{specific_norm: <15.3f} "
          f"{ratio: <15.3f}")

# 计算模态间差异
shared_norms = [norm_summary[m]['shared'] for m in ['image', 'sound', 'current']]
specific_norms = [norm_summary[m]['specific'] for m in ['image', 'sound', 'current']]

shared_std = np.std(shared_norms)
specific_std = np.std(specific_norms)

print(f"\nVariation across modalities:")
print(f"   Shared features:    std={shared_std:.3f} (cv={shared_std / np.mean(shared_norms) * 100:.1f}%)")
print(f"   Specific features: std={specific_std:.3f} (cv={specific_std / np.mean(specific_norms) * 100:.1f}%)")

# 4. 前10个样本详细信息
print("\n" + "=" * 80)
print("4️⃣  Per-Sample Analysis (First 10):")
print("-" * 80)

print(f"\n{'#':<4s} {'Img-Sha':<10s} {'Img-Spe':<10s} "
      f"{'Snd-Sha':<10s} {'Snd-Spe':<10s} "
      f"{'Cur-Sha':<10s} {'Cur-Spe': <10s}")
print("-" * 64)

for i in range(min(10, NUM_SAMPLES)):
    img_s = np.linalg.norm(stats['image']['shared'][i])
    img_sp = np.linalg.norm(stats['image']['specific'][i])
    snd_s = np.linalg.norm(stats['sound']['shared'][i])
    snd_sp = np.linalg.norm(stats['sound']['specific'][i])
    cur_s = np.linalg.norm(stats['current']['shared'][i])
    cur_sp = np.linalg.norm(stats['current']['specific'][i])

    print(f"{i: <4d} "
          f"{img_s:<10.3f} {img_sp:<10.3f} "
          f"{snd_s:<10.3f} {snd_sp:<10.3f} "
          f"{cur_s:<10.3f} {cur_sp:<10.3f}")

# 5. 健康检查
print("\n" + "=" * 80)
print("5️⃣  Health Check:")
print("-" * 80)

issues = []

# 检查范数平衡
max_shared = max(shared_norms)
min_shared = min(shared_norms)
if max_shared / min_shared > 1.5:
    issues.append(f"⚠️  Shared feature norms are imbalanced (ratio:  {max_shared / min_shared:.2f})")
else:
    print("✅ Shared feature norms are balanced")

# 检查Shared vs Specific比例
for modality in ['image', 'sound', 'current']:
    ratio = norm_summary[modality]['shared'] / norm_summary[modality]['specific']
    if ratio < 0.5 or ratio > 2.0:
        issues.append(f"⚠️  {modality.capitalize()}:  Shared/Specific ratio is extreme ({ratio:.2f})")

if not issues:
    print("✅ Shared/Specific ratios are healthy (0.5 < ratio < 2.0)")

# 检查稀疏性
for modality in ['image', 'sound', 'current']:
    for feat_type in ['shared', 'specific']:
        data = stats[modality][feat_type]
        sparsity = np.mean(np.abs(data) < 0.01) * 100
        if sparsity > 50:
            issues.append(f"⚠️  {modality.capitalize()} {feat_type} features are too sparse ({sparsity:.1f}%)")

if len([i for i in issues if 'sparse' in i]) == 0:
    print("✅ Feature sparsity is reasonable")

# 打印问题
if issues:
    print("\n⚠️  Potential Issues:")
    for issue in issues:
        print(f"   {issue}")
else:
    print("\n✅ All checks passed!  Model outputs are healthy.")

# 6. 建议
print("\n" + "=" * 80)
print("6️⃣  Recommendations:")
print("-" * 80)

if max_shared / min_shared > 1.5:
    print("\n💡 Shared feature imbalance detected:")
    print("   Consider adding BatchNorm layers after each encoder:")
    print("   ```python")
    print("   self.shared_bn = nn.BatchNorm1d(256)")
    print("   shared_img = self.shared_bn(shared_img)")
    print("   ```")

for modality in ['image', 'sound', 'current']:
    ratio = norm_summary[modality]['shared'] / norm_summary[modality]['specific']
    if ratio > 2.0:
        print(f"\n💡 {modality.capitalize()}: Shared features dominate Specific:")
        print(f"   Consider increasing orthogonal loss weight:")
        print(f"   LAMBDA_ORTH = 0.2  # from 0.1")
    elif ratio < 0.5:
        print(f"\n💡 {modality.capitalize()}: Specific features dominate Shared:")
        print(f"   Consider increasing alignment loss weight:")
        print(f"   LAMBDA_ALIGN = 0.8  # from 0.5")

if not issues:
    print("\n✅ Model is well-balanced, no adjustments needed!")

print("\n" + "=" * 80)
print("✅ Diagnosis Complete!")
print("=" * 80)