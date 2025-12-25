#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ShaSpec Model Analysis
分析模型的参数量、计算量、推理速度和内存占用
"""

import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import time
import torch
import torch.nn as nn
from typing import Dict
import numpy as np

# 导入模型
from models_shaspec import ShaSpecFusionModel
from Encoder_shaspec import ImageEncoderShaSpec, SoundEncoderShaSpec, CurrentEncoderShaSpec

# 尝试导入 thop (用于计算FLOPs)
try:
    from thop import profile, clever_format

    HAS_THOP = True
except ImportError:
    HAS_THOP = False
    print("⚠️  thop not installed.  Install with: pip install thop")

# 尝试导入 torchprofile (备选方案)
try:
    from torchprofile import profile_macs

    HAS_TORCHPROFILE = True
except ImportError:
    HAS_TORCHPROFILE = False


class ModelAnalyzer:
    """模型分析器"""

    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    def count_parameters(self) -> Dict:
        """统计参数量"""
        total_params = 0
        trainable_params = 0

        param_dict = {}

        for name, module in self.model.named_children():
            module_params = sum(p.numel() for p in module.parameters())
            module_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)

            param_dict[name] = {
                'total': module_params,
                'trainable': module_trainable
            }

            total_params += module_params
            trainable_params += module_trainable

        return {
            'total': total_params,
            'trainable': trainable_params,
            'non_trainable': total_params - trainable_params,
            'breakdown': param_dict
        }

    def measure_flops(self, input_shapes: Dict) -> Dict:
        """测量FLOPs（浮点运算次数）"""
        results = {}

        # 准备输入
        image = torch.randn(input_shapes['image']).to(self.device)
        sound = torch.randn(input_shapes['sound']).to(self.device)
        current = torch.randn(input_shapes['current']).to(self.device)
        mask = torch.ones(input_shapes['mask']).to(self.device)

        if HAS_THOP:
            # 方法1: 使用 thop
            try:
                macs, params = profile(
                    self.model,
                    inputs=(image, sound, current, mask),
                    verbose=False
                )
                results['thop_macs'] = macs
                results['thop_flops'] = macs * 2  # MACs to FLOPs
                results['thop_params'] = params
            except Exception as e:
                print(f"⚠️  thop profiling failed: {e}")

        if HAS_TORCHPROFILE:
            # 方法2: 使用 torchprofile
            try:
                macs = profile_macs(self.model, args=(image, sound, current, mask))
                results['torchprofile_macs'] = macs
                results['torchprofile_flops'] = macs * 2
            except Exception as e:
                print(f"⚠️  torchprofile profiling failed:  {e}")

        return results

    def measure_inference_time(
            self,
            input_shapes: Dict,
            num_warmup: int = 50,
            num_iterations: int = 200
    ) -> Dict:
        """测量推理时间"""

        # 准备输入
        image = torch.randn(input_shapes['image']).to(self.device)
        sound = torch.randn(input_shapes['sound']).to(self.device)
        current = torch.randn(input_shapes['current']).to(self.device)
        mask = torch.ones(input_shapes['mask']).to(self.device)

        # Warmup
        with torch.no_grad():
            for _ in range(num_warmup):
                _ = self.model(image, sound, current, mask)

        # 同步GPU
        if self.device == 'cuda':
            torch.cuda.synchronize()

        # 测量时间
        times = []
        with torch.no_grad():
            for _ in range(num_iterations):
                start = time.time()
                _ = self.model(image, sound, current, mask)

                if self.device == 'cuda':
                    torch.cuda.synchronize()

                end = time.time()
                times.append((end - start) * 1000)  # 转换为ms

        times = np.array(times)

        return {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'median_ms': float(np.median(times)),
            'fps': 1000.0 / np.mean(times),
            'batch_size': input_shapes['image'][0]
        }

    def measure_memory(self, input_shapes: Dict) -> Dict:
        """测量显存占用"""
        if self.device != 'cuda':
            return {'error': 'Memory measurement only available on CUDA'}

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # 准备输入
        image = torch.randn(input_shapes['image']).to(self.device)
        sound = torch.randn(input_shapes['sound']).to(self.device)
        current = torch.randn(input_shapes['current']).to(self.device)
        mask = torch.ones(input_shapes['mask']).to(self.device)

        # 测量显存
        mem_before = torch.cuda.memory_allocated() / 1024 ** 2  # MB

        with torch.no_grad():
            output = self.model(image, sound, current, mask)

        mem_after = torch.cuda.memory_allocated() / 1024 ** 2  # MB
        mem_peak = torch.cuda.max_memory_allocated() / 1024 ** 2  # MB

        return {
            'model_memory_mb': mem_before,
            'peak_memory_mb': mem_peak,
            'inference_memory_mb': mem_after - mem_before,
            'total_allocated_mb': mem_after
        }

    def analyze_encoder_breakdown(self) -> Dict:
        """分析各Encoder的参数和计算量"""
        results = {}

        # Image Encoder
        img_params = sum(p.numel() for p in self.model.image_encoder.parameters())
        results['image_encoder'] = {'params': img_params}

        # Sound Encoder
        snd_params = sum(p.numel() for p in self.model.sound_encoder.parameters())
        results['sound_encoder'] = {'params': snd_params}

        # Current Encoder
        cur_params = sum(p.numel() for p in self.model.current_encoder.parameters())
        results['current_encoder'] = {'params': cur_params}

        # Fusion
        fusion_params = sum(p.numel() for p in self.model.fusion.parameters())
        results['fusion'] = {'params': fusion_params}

        # Domain Classifier
        dco_params = sum(p.numel() for p in self.model.domain_classifier.parameters())
        results['domain_classifier'] = {'params': dco_params}

        # Main Classifier
        clf_params = sum(p.numel() for p in self.model.classifier.parameters())
        results['classifier'] = {'params': clf_params}

        return results


def format_number(num):
    """格式化大数字"""
    if num >= 1e9:
        return f"{num / 1e9:.2f}G"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return f"{num:.2f}"


def print_analysis_report(analyzer: ModelAnalyzer, input_shapes: Dict):
    """打印完整的分析报告"""

    print("\n" + "=" * 80)
    print(" " * 25 + "ShaSpec Model Analysis")
    print("=" * 80)

    # 1. 参数量统计
    print("\n📊 1. Parameter Statistics")
    print("-" * 80)
    param_stats = analyzer.count_parameters()

    print(f"Total Parameters:       {format_number(param_stats['total']):>12s} ({param_stats['total']: ,})")
    print(f"Trainable Parameters:   {format_number(param_stats['trainable']):>12s} ({param_stats['trainable']:,})")
    print(
        f"Non-trainable:          {format_number(param_stats['non_trainable']):>12s} ({param_stats['non_trainable']:,})")

    print("\n  Module Breakdown:")
    encoder_breakdown = analyzer.analyze_encoder_breakdown()
    for name, stats in encoder_breakdown.items():
        params = stats['params']
        percentage = 100.0 * params / param_stats['total']
        print(f"    {name: <20s}:  {format_number(params):>10s} ({percentage: >5.2f}%)")

    # 2. 计算量统计
    print("\n⚡ 2. Computational Complexity (FLOPs)")
    print("-" * 80)
    flops_stats = analyzer.measure_flops(input_shapes)

    if flops_stats:
        if 'thop_flops' in flops_stats:
            flops = flops_stats['thop_flops']
            macs = flops_stats['thop_macs']
            print(f"FLOPs (thop):          {format_number(flops):>12s} ({flops:,})")
            print(f"MACs (thop):           {format_number(macs):>12s} ({macs:,})")

        if 'torchprofile_flops' in flops_stats:
            flops = flops_stats['torchprofile_flops']
            macs = flops_stats['torchprofile_macs']
            print(f"FLOPs (torchprofile): {format_number(flops):>12s} ({flops:,})")
            print(f"MACs (torchprofile):  {format_number(macs):>12s} ({macs: ,})")
    else:
        print("  ⚠️  No FLOPs measurement available")
        print("  Install thop:  pip install thop")

    # 3. 推理速度
    print("\n⏱️  3. Inference Speed")
    print("-" * 80)
    time_stats = analyzer.measure_inference_time(input_shapes)

    print(f"Batch Size:            {time_stats['batch_size']:>12d}")
    print(f"Mean Time:             {time_stats['mean_ms']:>12.2f} ms")
    print(f"Std Time:              {time_stats['std_ms']:>12.2f} ms")
    print(f"Min Time:              {time_stats['min_ms']:>12.2f} ms")
    print(f"Max Time:               {time_stats['max_ms']:>12.2f} ms")
    print(f"Median Time:           {time_stats['median_ms']:>12.2f} ms")
    print(f"Throughput (FPS):      {time_stats['fps']:>12.2f}")
    print(f"Per-sample Time:       {time_stats['mean_ms'] / time_stats['batch_size']:>12.2f} ms")

    # 4. 显存占用
    print("\n💾 4. Memory Usage")
    print("-" * 80)
    mem_stats = analyzer.measure_memory(input_shapes)

    if 'error' not in mem_stats:
        print(f"Model Memory:          {mem_stats['model_memory_mb']:>12.2f} MB")
        print(f"Peak Memory:           {mem_stats['peak_memory_mb']:>12.2f} MB")
        print(f"Inference Memory:       {mem_stats['inference_memory_mb']:>12.2f} MB")
        print(f"Total Allocated:        {mem_stats['total_allocated_mb']:>12.2f} MB")
    else:
        print(f"  ⚠️  {mem_stats['error']}")

    # 5. 输入尺寸
    print("\n📐 5. Input Shapes")
    print("-" * 80)
    for name, shape in input_shapes.items():
        print(f"  {name: <12s}: {str(shape)}")

    print("\n" + "=" * 80)


def compare_with_single_modality():
    """对比单模态编码器的开销"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("\n" + "=" * 80)
    print(" " * 20 + "Single Modality Encoder Comparison")
    print("=" * 80)

    # 单独测试各Encoder
    encoders = {
        'Image Encoder': (ImageEncoderShaSpec(256, 256), (1, 3, 224, 224)),
        'Sound Encoder': (SoundEncoderShaSpec(256, 256), (1, 1, 64, 64)),
        'Current Encoder': (CurrentEncoderShaSpec(256, 256), (1, 3800))
    }

    print(f"\n{'Encoder':<20s} {'Params':<15s} {'Time (ms)':<15s}")
    print("-" * 50)

    for name, (encoder, input_shape) in encoders.items():
        encoder = encoder.to(device).eval()

        # 参数量
        params = sum(p.numel() for p in encoder.parameters())

        # 推理时间
        x = torch.randn(input_shape).to(device)

        # Warmup
        with torch.no_grad():
            for _ in range(20):
                _ = encoder(x)

        # 测量
        times = []
        with torch.no_grad():
            for _ in range(100):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                start = time.time()
                _ = encoder(x)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                end = time.time()
                times.append((end - start) * 1000)

        mean_time = np.mean(times)

        print(f"{name:<20s} {format_number(params):<15s} {mean_time:<15.2f}")


def main():
    """主函数"""

    # 设备选择
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")

    if device.type == 'cuda':
        print(f"   GPU:  {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")

    # 创建模型
    print("\n🏗️  Building ShaSpec Model...")
    model = ShaSpecFusionModel(
        num_classes=6,
        shared_dim=256,
        specific_dim=256,
        dropout=0.3,
        use_specific_features=True,
        pretrained=False
    )

    # 定义输入尺寸
    batch_size = 1  # 单样本推理
    input_shapes = {
        'image': (batch_size, 3, 224, 224),
        'sound': (batch_size, 1, 64, 64),
        'current': (batch_size, 3800),
        'mask': (batch_size, 3)
    }

    # 创建分析器
    analyzer = ModelAnalyzer(model, device.type)

    # 打印完整报告
    print_analysis_report(analyzer, input_shapes)

    # 对比单模态编码器
    compare_with_single_modality()

    # 批量推理测试
    print("\n" + "=" * 80)
    print(" " * 25 + "Batch Size Comparison")
    print("=" * 80)
    print(f"\n{'Batch Size':<15s} {'Time (ms)':<15s} {'Throughput (FPS)':<20s} {'Per-sample (ms)':<20s}")
    print("-" * 70)

    for bs in [1, 4, 8, 16, 32]:
        test_shapes = {
            'image': (bs, 3, 224, 224),
            'sound': (bs, 1, 64, 64),
            'current': (bs, 3800),
            'mask': (bs, 3)
        }

        try:
            time_stats = analyzer.measure_inference_time(test_shapes, num_warmup=20, num_iterations=100)
            print(
                f"{bs:<15d} {time_stats['mean_ms']:<15.2f} {time_stats['fps']:<20.2f} {time_stats['mean_ms'] / bs:<20.2f}")
        except RuntimeError as e:
            print(f"{bs:<15d} {'OOM': ^15s} {'-':^20s} {'-':^20s}")
            break

    print("\n" + "=" * 80)
    print("✅ Analysis Complete!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()