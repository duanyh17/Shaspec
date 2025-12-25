#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ShaSpec Fusion Model (Enhanced with DCO)
"""

import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional

from Encoder_shaspec import (
    ImageEncoderShaSpec,
    SoundEncoderShaSpec,
    CurrentEncoderShaSpec
)


class AdaptiveFusion(nn.Module):
    """自适应融合模块"""

    def __init__(self, feature_dim=256):
        super().__init__()
        self.feature_dim = feature_dim

        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.Tanh(),
            nn.Linear(feature_dim // 2, 1)
        )

    def forward(self, features: List[torch.Tensor], mask: torch.Tensor):
        stacked_features = torch.stack(features, dim=1)  # [B, 3, Dim]

        scores = []
        for feat in features:
            scores.append(self.attention(feat))
        scores = torch.stack(scores, dim=1)  # [B, 3, 1]

        mask_expanded = mask.unsqueeze(-1)
        scores = scores.masked_fill(mask_expanded == 0, -1e9)
        attn_weights = F.softmax(scores, dim=1)

        fused = (attn_weights * stacked_features).sum(dim=1)
        return fused


class ShaSpecFusionModel(nn.Module):
    def __init__(
            self,
            num_classes: int = 6,
            shared_dim: int = 256,
            specific_dim: int = 256,
            dropout: float = 0.3,
            use_specific_features: bool = True,
            pretrained: bool = False
    ):
        super().__init__()
        self.num_classes = num_classes
        self.shared_dim = shared_dim
        self.specific_dim = specific_dim
        self.use_specific_features = use_specific_features

        # Encoders
        self.image_encoder = ImageEncoderShaSpec(shared_dim, specific_dim, pretrained, dropout)
        self.sound_encoder = SoundEncoderShaSpec(shared_dim, specific_dim, pretrained, dropout)
        self.current_encoder = CurrentEncoderShaSpec(shared_dim, specific_dim, dropout)

        # Fusion
        self.fusion = AdaptiveFusion(feature_dim=shared_dim)

        # ⭐ Domain Classifier (DCO)
        self.domain_classifier = nn.Sequential(
            nn.Linear(specific_dim, specific_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),  # 防止过拟合
            nn.Linear(specific_dim // 2, 3)
        )

        # Main Classifier
        if use_specific_features:
            classifier_input_dim = shared_dim + specific_dim * 3
        else:
            classifier_input_dim = shared_dim

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, image, sound, current, mask, return_features=False):
        # Encoders
        r_img, s_img = self.image_encoder(image)
        r_snd, s_snd = self.sound_encoder(sound)
        r_cur, s_cur = self.current_encoder(current)

        # Fusion
        shared_list = [r_img, r_snd, r_cur]
        fused_shared = self.fusion(shared_list, mask)

        # ⭐ Mask Specific features (缺失模态置零)
        s_img = s_img * mask[:, 0:1]
        s_snd = s_snd * mask[:, 1:2]
        s_cur = s_cur * mask[:, 2:3]

        # Classification
        if self.use_specific_features:
            clf_in = torch.cat([fused_shared, s_img, s_snd, s_cur], dim=1)
        else:
            clf_in = fused_shared

        logits = self.classifier(clf_in)

        # Domain Classification (DCO)
        d_img = self.domain_classifier(s_img)
        d_snd = self.domain_classifier(s_snd)
        d_cur = self.domain_classifier(s_cur)

        if return_features:
            return logits, {
                'shared': shared_list,
                'specific': [s_img, s_snd, s_cur],
                'domain_logits': [d_img, d_snd, d_cur],
                'fused': fused_shared
            }
        return logits


class ShaSpecLoss:
    """
    ShaSpec Loss with DCO
    """

    def __init__(
            self,
            lambda_ce: float = 1.0,
            lambda_align: float = 0.5,
            lambda_orth: float = 0.1,
            lambda_dco: float = 0.1,
            use_mse_align: bool = True
    ):
        self.lambda_ce = lambda_ce
        self.lambda_align = lambda_align
        self.lambda_orth = lambda_orth
        self.lambda_dco = lambda_dco
        self.use_mse_align = use_mse_align

    def shared_alignment_loss(self, shared_features, mask):
        """Shared特征对齐"""
        device = shared_features[0].device
        total_loss = torch.tensor(0.0, device=device)
        pair_count = 0

        for i in range(len(shared_features)):
            for j in range(i + 1, len(shared_features)):
                valid_mask = (mask[:, i] > 0) & (mask[:, j] > 0)
                if valid_mask.sum() > 0:
                    feat_i = shared_features[i][valid_mask]
                    feat_j = shared_features[j][valid_mask]

                    if self.use_mse_align:
                        total_loss += F.mse_loss(feat_i, feat_j)
                    else:
                        loss = (1 - F.cosine_similarity(feat_i, feat_j, dim=-1)).mean()
                        total_loss += loss
                    pair_count += 1

        return total_loss / pair_count if pair_count > 0 else torch.tensor(0.0, device=device)

    def orthogonal_loss(self, shared_features, specific_features):
        """Shared-Specific正交约束"""
        device = shared_features[0].device
        total_loss = torch.tensor(0.0, device=device)

        for shared, specific in zip(shared_features, specific_features):
            shared_centered = shared - shared.mean(dim=0, keepdim=True)
            specific_centered = specific - specific.mean(dim=0, keepdim=True)
            batch_size = shared.size(0)
            cov = torch.matmul(shared_centered.t(), specific_centered) / batch_size
            total_loss += torch.norm(cov, p='fro') ** 2

        return total_loss / len(shared_features)

    def domain_classification_loss(self, domain_logits, mask):
        """
        DCO Loss (改进版)
        强制Specific特征保留模态身份
        """
        device = domain_logits[0].device
        total_loss = torch.tensor(0.0, device=device)
        correct = 0
        total = 0

        for modal_idx, logits in enumerate(domain_logits):
            valid_mask = mask[:, modal_idx] > 0
            num_valid = valid_mask.sum().item()

            if num_valid > 0:
                targets = torch.full((num_valid,), modal_idx, dtype=torch.long, device=device)
                valid_logits = logits[valid_mask]

                loss = F.cross_entropy(valid_logits, targets)
                total_loss += loss

                # 统计准确率
                preds = valid_logits.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += num_valid

        dco_acc = 100.0 * correct / total if total > 0 else 0.0
        num_valid_modalities = (mask.sum(dim=0) > 0).sum().item()

        if num_valid_modalities == 0:
            return torch.tensor(0.0, device=device, requires_grad=True), 0.0

        return total_loss / num_valid_modalities, dco_acc

    def compute_loss(self, logits, labels, features, mask, model):
        """计算总损失"""
        # 1. Task Loss
        loss_ce = F.cross_entropy(logits, labels)

        # 2. Alignment Loss
        loss_align = self.shared_alignment_loss(features['shared'], mask)

        # 3. Orthogonal Loss
        loss_orth = self.orthogonal_loss(features['shared'], features['specific'])

        # 4. Domain Classification Loss (DCO)
        loss_dco, dco_acc = self.domain_classification_loss(features['domain_logits'], mask)

        # Total
        total_loss = (
                self.lambda_ce * loss_ce +
                self.lambda_align * loss_align +
                self.lambda_orth * loss_orth +
                self.lambda_dco * loss_dco
        )

        return {
            'total': total_loss,
            'ce': loss_ce.item(),
            'align': loss_align.item() if isinstance(loss_align, torch.Tensor) else 0.0,
            'orth': loss_orth.item() if isinstance(loss_orth, torch.Tensor) else 0.0,
            'dco': loss_dco.item() if isinstance(loss_dco, torch.Tensor) else 0.0,
            'dco_acc': dco_acc
        }


# ============================================================================
# 测试代码
# ============================================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    model = ShaSpecFusionModel(
        num_classes=6,
        shared_dim=256,
        specific_dim=256,
        use_specific_features=True
    ).to(device)

    # 模拟输入
    batch_size = 4
    x_img = torch.randn(batch_size, 3, 224, 224).to(device)
    x_snd = torch.randn(batch_size, 1, 64, 64).to(device)
    x_cur = torch.randn(batch_size, 3800).to(device)
    mask = torch.tensor([[1, 1, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=torch.float32).to(device)
    labels = torch.randint(0, 6, (batch_size,)).to(device)

    # Forward
    logits, features = model(x_img, x_snd, x_cur, mask, return_features=True)

    # Loss
    criterion = ShaSpecLoss(lambda_dco=0.1)
    loss_dict = criterion.compute_loss(logits, labels, features, mask, model)

    print("=" * 60)
    print(f"Total Loss: {loss_dict['total']:.4f}")
    print(f"  CE:     {loss_dict['ce']:.4f}")
    print(f"  Align: {loss_dict['align']:.4f}")
    print(f"  Orth:   {loss_dict['orth']:.4f}")
    print(f"  DCO:   {loss_dict['dco']:.4f} (Acc: {loss_dict['dco_acc']:.2f}%)")
    print("=" * 60)

    print("\n✅ Model with DCO working correctly!")