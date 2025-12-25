#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ShaSpec Encoders - 不强制L2归一化版本
与单模态baseline保持一致，保留特征幅值信息
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _build_mnv3_small(weights=None, pretrained=False):
    try:
        if weights is not None:
            return models.mobilenet_v3_small(weights=weights)
        return models.mobilenet_v3_small(
            weights=None if not pretrained else models.MobileNet_V3_Small_Weights.DEFAULT
        )
    except:
        return models.mobilenet_v3_small(pretrained=pretrained)


def _replace_first_conv_to_in_ch(features: nn.Module, in_ch: int):
    """修改MobileNet第一层卷积以接受不同通道数"""
    for name, m in features.named_modules():
        if isinstance(m, nn.Conv2d):
            parent = features
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            leaf = parts[-1]
            old = getattr(parent, leaf)
            new = nn.Conv2d(
                in_ch, old.out_channels, old.kernel_size,
                old.stride, old.padding, bias=(old.bias is not None)
            )
            if in_ch == 1 and old.in_channels == 3:
                with torch.no_grad():
                    new.weight.data = old.weight.data.mean(dim=1, keepdim=True)
            setattr(parent, leaf, new)
            return


class GAP2d(nn.Module):
    """Global Average Pooling 2D"""

    def forward(self, x):
        return F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)


# ============================================================================
# Shared-Specific Decomposition Head (不归一化版本)
# ============================================================================
class SharedSpecificHead(nn.Module):
    """
    将特征分解为 Shared (跨模态共享) 和 Specific (模态独有) 两部分

    ⭐ 关键设计：
    1. 不强制L2归一化，保留幅值信息
    2. 使用协方差矩阵计算正交损失
    3. 与单模态baseline一致

    Args:
        in_dim: 输入特征维度 (通常512)
        shared_dim: 共享特征维度 (默认256)
        specific_dim: 特有特征维度 (默认256)
        dropout: Dropout比例
    """

    def __init__(self, in_dim=512, shared_dim=256, specific_dim=256, dropout=0.3):
        super().__init__()
        self.in_dim = in_dim
        self.shared_dim = shared_dim
        self.specific_dim = specific_dim

        # Shared branch:  学习跨模态一致性特征 (如焊接物理过程)
        self.shared_head = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, shared_dim)
        )

        # Specific branch: 保留模态独特性特征 (如传感器特性)
        self.specific_head = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, specific_dim)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Args:
            x:  [B, in_dim] 输入特征

        Returns:
            shared:  [B, shared_dim] 共享特征 (不归一化)
            specific:  [B, specific_dim] 特有特征 (不归一化)
        """
        shared = self.shared_head(x)
        specific = self.specific_head(x)
        # ⭐ 不做L2归一化，保留幅值信息
        return shared, specific

    def compute_orthogonal_loss(self, shared, specific):
        """
        计算shared和specific的正交损失 (不依赖L2归一化)

        使用协方差矩阵的Frobenius范数：
        Cov(S_shared, S_specific) = E[(S_shared - μ)(S_specific - μ)^T]
        Loss = ||Cov||_F^2

        Args:
            shared: [B, shared_dim]
            specific: [B, specific_dim]

        Returns:
            orth_loss: 标量
        """
        # 中心化 (减去均值)
        shared_centered = shared - shared.mean(dim=0, keepdim=True)
        specific_centered = specific - specific.mean(dim=0, keepdim=True)

        # 计算协方差矩阵 [shared_dim, specific_dim]
        batch_size = shared.size(0)
        cov_matrix = torch.matmul(shared_centered.t(), specific_centered) / batch_size

        # Frobenius范数平方
        orth_loss = torch.norm(cov_matrix, p='fro') ** 2

        return orth_loss


# ============================================================================
# Image Encoder with Shared-Specific Decomposition
# ============================================================================
class ImageEncoderShaSpec(nn.Module):
    """
    图像编码器 (MobileNetV3-Small) + Shared-Specific分解
    输入:  [B, 3, 224, 224]
    输出: shared [B, 256], specific [B, 256]
    """

    def __init__(self, shared_dim=256, specific_dim=256, pretrained=False, dropout=0.3):
        super().__init__()
        self.backbone = _build_mnv3_small(pretrained=pretrained)
        self.backbone.classifier = nn.Identity()
        self.pool = GAP2d()

        # MobileNetV3-Small输出576维
        self.proj = nn.Linear(576, 512)

        # Shared-Specific分解头
        self.shaspec_head = SharedSpecificHead(
            in_dim=512,
            shared_dim=shared_dim,
            specific_dim=specific_dim,
            dropout=dropout
        )

    def forward(self, x, return_backbone=False):
        """
        Args:
            x: [B, 3, H, W] 图像输入
            return_backbone: 是否返回backbone特征 (用于可视化)

        Returns:
            shared: [B, shared_dim]
            specific: [B, specific_dim]
            (可选) backbone_feat: [B, 512]
        """
        feat = self.backbone.features(x)  # [B, 576, H', W']
        feat = self.pool(feat)  # [B, 576]
        z = self.proj(feat)  # [B, 512]

        shared, specific = self.shaspec_head(z)

        if return_backbone:
            return shared, specific, z
        return shared, specific


# ============================================================================
# Sound Encoder with Shared-Specific Decomposition
# ============================================================================
class SoundEncoderShaSpec(nn.Module):
    """
    声音编码器 (MobileNetV3-Small + 单通道) + Shared-Specific分解
    输入: [B, 1, 64, 64] Mel频谱图
    输出: shared [B, 256], specific [B, 256]
    """

    def __init__(self, shared_dim=256, specific_dim=256, pretrained=False, dropout=0.3):
        super().__init__()
        self.backbone = _build_mnv3_small(pretrained=pretrained)
        _replace_first_conv_to_in_ch(self.backbone.features, in_ch=1)
        self.backbone.classifier = nn.Identity()
        self.pool = GAP2d()

        self.proj = nn.Linear(576, 512)

        self.shaspec_head = SharedSpecificHead(
            in_dim=512,
            shared_dim=shared_dim,
            specific_dim=specific_dim,
            dropout=dropout
        )

    def forward(self, x, return_backbone=False):
        """
        Args:
            x: [B, 1, H, W] Mel频谱图输入
        """
        feat = self.backbone.features(x)
        feat = self.pool(feat)
        z = self.proj(feat)

        shared, specific = self.shaspec_head(z)

        if return_backbone:
            return shared, specific, z
        return shared, specific


# ============================================================================
# Current Encoder (ResNet-18 1D) with Shared-Specific Decomposition
# ============================================================================
class ResidualBlock1D(nn.Module):
    """1D残差块 (用于时序信号)"""

    def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride, padding=kernel_size // 2, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            1, padding=kernel_size // 2, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        residual = self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)


class CurrentEncoderShaSpec(nn.Module):
    """
    电流编码器 (ResNet-18 1D) + Shared-Specific分解
    输入: [B, 1, 3800] 或 [B, 3800]
    输出: shared [B, 256], specific [B, 256]
    """

    def __init__(self, shared_dim=256, specific_dim=256, dropout=0.3):
        super().__init__()
        self.inplanes = 64

        # Stem:  大卷积核捕捉长距离依赖
        self.conv1 = nn.Conv1d(1, 64, kernel_size=15, stride=2, padding=7, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # ResNet-18 Layers (2, 2, 2, 2 blocks)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.gap = nn.AdaptiveAvgPool1d(1)

        # 投影到512维 (与Image/Sound统一)
        self.fc = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Shared-Specific分解头
        self.shaspec_head = SharedSpecificHead(
            in_dim=512,
            shared_dim=shared_dim,
            specific_dim=specific_dim,
            dropout=dropout
        )

        self._init_weights()

    def _make_layer(self, planes, blocks, stride=1):
        layers = [ResidualBlock1D(self.inplanes, planes, stride)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(ResidualBlock1D(self.inplanes, planes))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, return_backbone=False):
        """
        Args:
            x: [B, 1, T] 或 [B, T] 电流时序输入
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)

        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # [B, 512, L/32]

        x = self.gap(x).flatten(1)  # [B, 512]
        z = self.fc(x)  # [B, 512]

        shared, specific = self.shaspec_head(z)

        if return_backbone:
            return shared, specific, z
        return shared, specific


# ============================================================================
# 测试代码
# ============================================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 测试图像编码器
    print("\n" + "=" * 60)
    print("Testing ImageEncoderShaSpec...")
    img_encoder = ImageEncoderShaSpec(shared_dim=256, specific_dim=256).to(device)
    x_img = torch.randn(4, 3, 224, 224).to(device)
    shared_img, specific_img = img_encoder(x_img)
    print(f"Input:  {x_img.shape}")
    print(f"Shared:  {shared_img.shape}, mean={shared_img.mean().item():.4f}, std={shared_img.std().item():.4f}")
    print(f"Specific: {specific_img.shape}, mean={specific_img.mean().item():.4f}, std={specific_img.std().item():.4f}")

    # 测试声音编码器
    print("\n" + "=" * 60)
    print("Testing SoundEncoderShaSpec...")
    snd_encoder = SoundEncoderShaSpec(shared_dim=256, specific_dim=256).to(device)
    x_snd = torch.randn(4, 1, 64, 64).to(device)
    shared_snd, specific_snd = snd_encoder(x_snd)
    print(f"Input: {x_snd.shape}")
    print(f"Shared: {shared_snd.shape}, mean={shared_snd.mean().item():.4f}, std={shared_snd.std().item():.4f}")
    print(f"Specific: {specific_snd.shape}, mean={specific_snd.mean().item():.4f}, std={specific_snd.std().item():.4f}")

    # 测试电流编码器
    print("\n" + "=" * 60)
    print("Testing CurrentEncoderShaSpec...")
    cur_encoder = CurrentEncoderShaSpec(shared_dim=256, specific_dim=256).to(device)
    x_cur = torch.randn(4, 3800).to(device)
    shared_cur, specific_cur = cur_encoder(x_cur)
    print(f"Input: {x_cur.shape}")
    print(f"Shared: {shared_cur.shape}, mean={shared_cur.mean().item():.4f}, std={shared_cur.std().item():.4f}")
    print(f"Specific: {specific_cur.shape}, mean={specific_cur.mean().item():.4f}, std={specific_cur.std().item():.4f}")

    # 测试正交损失
    print("\n" + "=" * 60)
    print("Testing Orthogonal Loss...")
    orth_loss_img = img_encoder.shaspec_head.compute_orthogonal_loss(shared_img, specific_img)
    orth_loss_snd = snd_encoder.shaspec_head.compute_orthogonal_loss(shared_snd, specific_snd)
    orth_loss_cur = cur_encoder.shaspec_head.compute_orthogonal_loss(shared_cur, specific_cur)
    print(f"Image Orthogonal Loss: {orth_loss_img.item():.6f}")
    print(f"Sound Orthogonal Loss: {orth_loss_snd.item():.6f}")
    print(f"Current Orthogonal Loss: {orth_loss_cur.item():.6f}")

    # 验证不归一化 (范数应该不为1)
    print("\n" + "=" * 60)
    print("Verifying NO L2 Normalization...")
    shared_norm = torch.norm(shared_img, p=2, dim=1)
    specific_norm = torch.norm(specific_img, p=2, dim=1)
    print(f"Shared L2 Norm: {shared_norm.mean().item():.4f} (应该≠1)")
    print(f"Specific L2 Norm:  {specific_norm.mean().item():.4f} (应该≠1)")

    # 测试参数量
    print("\n" + "=" * 60)
    print("Model Parameters:")
    print(f"ImageEncoder: {sum(p.numel() for p in img_encoder.parameters()) / 1e6:.2f}M")
    print(f"SoundEncoder: {sum(p.numel() for p in snd_encoder.parameters()) / 1e6:.2f}M")
    print(f"CurrentEncoder: {sum(p.numel() for p in cur_encoder.parameters()) / 1e6:.2f}M")

    print("\n" + "=" * 60)
    print("✅ All encoders working correctly!")