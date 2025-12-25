#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ShaSpec Dataset - 修复Mel频谱保存问题
"""

# ⭐ 必须在最开头
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from typing import List, Tuple, Dict, Optional
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF

import librosa
import soundfile as sf
import random
import io

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# 固定类别顺序
CLASSES = [
    "burn_through",
    "lack_of_penetration",
    "misalignment",
    "normal",
    "over_penetration",
    "stomata"
]


def wav_to_melspec_image(
        wav_path: str,
        sr: int = 51200,
        n_mels: int = 64,
        n_fft: int = 1024,
        hop_length: int = 256,
        fmin: float = 0.0,
        fmax: Optional[float] = 20000,
) -> Image.Image:
    """
    WAV转Mel频谱图

    Returns:
        PIL Image (mode='L', 灰度图)
    """
    try:
        y, file_sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if file_sr != sr:
            y = librosa.resample(y=y, orig_sr=file_sr, target_sr=sr, res_type="polyphase")

        S = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels,
            fmin=fmin, fmax=fmax, power=2.0
        )
        S_db = librosa.power_to_db(S, ref=np.max)

        # 归一化到 0-255
        smin, smax = float(S_db.min()), float(S_db.max())
        rng = (smax - smin) if smax > smin else 1e-6
        img_array = ((S_db - smin) / rng * 255.0).clip(0, 255).astype(np.uint8)

        # ⭐ 确保使用 'L' 模式创建图像
        img = Image.fromarray(img_array, mode="L")
        return img

    except Exception as e:
        raise RuntimeError(f"Failed to convert {wav_path} to mel spectrogram: {e}")


def _list_basenames(root: str, exts: Tuple[str, ...]) -> Dict[str, Dict[str, str]]:
    """扫描目录，按类别和basename组织文件路径"""
    out: Dict[str, Dict[str, str]] = {}

    if not os.path.exists(root):
        return out

    try:
        all_items = os.listdir(root)
    except Exception as e:
        print(f"[ERROR] Cannot list directory {root}: {e}")
        return out

    classes = sorted([d for d in all_items if os.path.isdir(os.path.join(root, d))])

    for cls in classes:
        cls_path = os.path.join(root, cls)
        out[cls] = {}

        try:
            files = os.listdir(cls_path)
        except Exception as e:
            print(f"[ERROR] Cannot list class folder {cls_path}: {e}")
            continue

        for filename in files:
            if any(filename.lower().endswith(ext) for ext in exts):
                basename = os.path.splitext(filename)[0]
                full_path = os.path.join(cls_path, filename)
                out[cls][basename] = full_path

    return out


class RandomJPEGCompression:
    """JPEG压缩降质"""

    def __init__(self, quality_range=(30, 70), p=0.3):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomLowResResize:
    """低分辨率降质"""

    def __init__(self, target_size: int, low_size_range=(160, 192), p=0.5):
        self.target_size = target_size
        self.low_size_range = low_size_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        low = random.randint(self.low_size_range[0], self.low_size_range[1])
        img_small = img.resize((low, low), Image.BILINEAR)
        return img_small.resize((self.target_size, self.target_size), Image.BILINEAR)


class MultimodalDatasetShaSpec(Dataset):
    """多模态焊接数据集 (ShaSpec版本)"""

    def __init__(
            self,
            base_dir: str,
            split: str,
            class_names: Optional[List[str]] = None,
            image_size: int = 224,
            mel_size: int = 64,
            sr: int = 51200,
            n_fft: int = 1024,
            hop_length: int = 256,
            n_mels: int = 64,
            fmax: Optional[int] = 20000,
            mel_cache_name: str = "_mel_cache",
            current_len: int = 3800,
            current_variant: str = "current",
            use_image_train_aug: bool = True,
            use_spec_erasing_train: bool = False,
            # 声音增强参数
            spec_erasing_p: float = 0.25,
            spec_erasing_scale: Tuple[float, float] = (0.02, 0.2),
            spec_erasing_ratio: Tuple[float, float] = (0.3, 3.3),
            use_mel_blur_train: bool = False,
            mel_blur_kernel: int = 5,
            mel_blur_sigma: Optional[Tuple[float, float]] = (0.1, 2.0),
            # 图像降质增强
            img_use_degrade: bool = False,
            img_lowres_p: float = 0.0,
            img_jpeg_p: float = 0.0,
            img_gray_p: float = 0.0,
            img_blur_p: float = 0.0,
            img_blur_kernel: int = 3,
            img_posterize_bits: int = 8,
            img_posterize_p: float = 0.0,
            img_solarize_p: float = 0.0,
            img_erasing_p: float = 0.0,
            img_erasing_scale: Tuple[float, float] = (0.02, 0.06),
            # Modality Dropout
            modality_dropout: bool = False,
            modality_drop_prob: float = 0.3,
            fixed_missing_modalities: Optional[List[str]] = None,
    ):
        super().__init__()
        self.split = split
        self.base_dir = base_dir
        self.image_size = image_size
        self.mel_size = mel_size
        self.sr, self.n_fft, self.hop, self.n_mels = sr, n_fft, hop_length, n_mels
        self.fmax = None if (fmax is not None and int(fmax) == 0) else fmax
        self.current_len = current_len

        # Modality Dropout配置
        self.modality_dropout = modality_dropout
        self.modality_drop_prob = modality_drop_prob
        self.fixed_missing_modalities = fixed_missing_modalities or []

        # 构建路径
        img_root = os.path.join(base_dir, split, "image")
        snd_root = os.path.join(base_dir, split, "sound")
        cur_root = os.path.join(base_dir, split, current_variant)

        # 扫描文件
        map_img = _list_basenames(img_root, IMG_EXTS)
        map_snd = _list_basenames(snd_root, (".wav",))
        map_cur = _list_basenames(cur_root, (".npy",))

        # 使用固定类别顺序
        if class_names is None:
            self.classes = [c for c in CLASSES if c in map_img and c in map_snd and c in map_cur]
        else:
            self.classes = class_names
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        # 收集样本 (三模态对齐)
        self.samples: List[Tuple[str, str, str, int, str]] = []
        for c in self.classes:
            bases_img = set(map_img.get(c, {}).keys())
            bases_snd = set(map_snd.get(c, {}).keys())
            bases_cur = set(map_cur.get(c, {}).keys())

            bases = bases_img & bases_snd & bases_cur

            for b in sorted(bases):
                self.samples.append((
                    map_img[c][b],
                    map_snd[c][b],
                    map_cur[c][b],
                    self.class_to_idx[c],
                    c
                ))

        # Mel缓存目录
        self.mel_cache = os.path.join(base_dir, mel_cache_name, split, "sound")
        os.makedirs(self.mel_cache, exist_ok=True)
        for c in self.classes:
            os.makedirs(os.path.join(self.mel_cache, c), exist_ok=True)

        print(f"[{split.upper()}] Samples:  {len(self.samples)} | Classes: {self.classes}")
        print(f"[{split.upper()}] Modality Dropout: {modality_dropout}, Prob: {modality_drop_prob}")
        if self.fixed_missing_modalities:
            print(f"[{split.upper()}] Fixed Missing:  {self.fixed_missing_modalities}")

        # 预计算Mel频谱
        if len(self.samples) > 0:
            self._precompute_mel()

        # 图像变换
        if split == "train" and use_image_train_aug:
            base_aug = [
                transforms.RandomResizedCrop(self.image_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            ]
            degrade_aug = []
            if img_use_degrade:
                if img_lowres_p > 0:
                    degrade_aug.append(RandomLowResResize(self.image_size, p=img_lowres_p))
                if img_jpeg_p > 0:
                    degrade_aug.append(RandomJPEGCompression(p=img_jpeg_p))
                if img_gray_p > 0:
                    degrade_aug.append(transforms.RandomGrayscale(p=img_gray_p))
                if img_blur_p > 0:
                    degrade_aug.append(transforms.GaussianBlur(kernel_size=img_blur_kernel))
                if img_posterize_p > 0 and img_posterize_bits < 8:
                    degrade_aug.append(transforms.RandomPosterize(bits=img_posterize_bits, p=img_posterize_p))
                if img_solarize_p > 0:
                    degrade_aug.append(transforms.RandomSolarize(threshold=128, p=img_solarize_p))

            self.tf_img = transforms.Compose(
                base_aug + degrade_aug + [
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            self.img_erasing_p = img_erasing_p
            self.img_erasing_scale = img_erasing_scale
        else:
            self.tf_img = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            self.img_erasing_p = 0.0

        # 声音Mel变换
        tf_mel_list = [
            transforms.Resize((self.mel_size, self.mel_size), interpolation=Image.BILINEAR),
        ]
        if split == "train" and use_mel_blur_train:
            tf_mel_list.append(transforms.GaussianBlur(kernel_size=mel_blur_kernel, sigma=mel_blur_sigma))
        tf_mel_list += [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229]),
        ]
        if split == "train" and use_spec_erasing_train:
            tf_mel_list.append(transforms.RandomErasing(
                p=spec_erasing_p, scale=spec_erasing_scale, ratio=spec_erasing_ratio, value=0.0
            ))
        self.tf_mel = transforms.Compose(tf_mel_list)

    def _precompute_mel(self):
        """
        预计算所有Mel频谱图 (改进错误处理)
        """
        gen, skip, fail = 0, 0, 0
        print(f"[{self.split.upper()}] Precomputing Mel spectrograms...")

        for _, wav, _, _, cls in self.samples:
            base = os.path.splitext(os.path.basename(wav))[0] + ".png"
            outp = os.path.join(self.mel_cache, cls, base)

            # 跳过已存在的文件
            if os.path.exists(outp):
                skip += 1
                continue

            try:
                # 生成Mel频谱图
                img = wav_to_melspec_image(
                    wav, sr=self.sr, n_mels=self.n_mels, n_fft=self.n_fft,
                    hop_length=self.hop, fmax=self.fmax
                )

                # 调整尺寸
                if img.size != (self.mel_size, self.mel_size):
                    img = img.resize((self.mel_size, self.mel_size), resample=Image.BILINEAR)

                # ⭐ 关键修复：显式指定格式保存
                img.save(outp, format='PNG')
                gen += 1

                # 每100个显示进度
                if gen % 100 == 0:
                    print(f"  Generated {gen} mel spectrograms...")

            except Exception as e:
                fail += 1
                print(f"[ERROR] Failed to process {wav}")
                print(f"        Reason: {e}")
                # 继续处理下一个文件，不中断整个流程
                continue

        print(f"[{self.split.upper()}] Mel cache:  +{gen} generated, {skip} skipped, {fail} failed")

    def _load_current(self, path: str) -> np.ndarray:
        """加载电流数据 (强制Z-Score归一化)"""
        x = np.load(path).astype(np.float32).squeeze()

        # 强制Z-Score归一化
        mean = np.mean(x)
        std = np.std(x) + 1e-6
        x = (x - mean) / std

        # 长度对齐
        T = x.shape[0]
        if T == self.current_len:
            return x
        if T > self.current_len:
            return x[:self.current_len]

        out = np.zeros((self.current_len,), dtype=np.float32)
        out[: T] = x
        return out

    def _generate_modality_mask(self) -> torch.Tensor:
        """生成模态mask"""
        if self.fixed_missing_modalities:
            mask = torch.ones(3, dtype=torch.float32)
            if 'image' in self.fixed_missing_modalities:
                mask[0] = 0.0
            if 'sound' in self.fixed_missing_modalities:
                mask[1] = 0.0
            if 'current' in self.fixed_missing_modalities:
                mask[2] = 0.0
            return mask

        if not self.modality_dropout:
            return torch.ones(3, dtype=torch.float32)

        if random.random() > self.modality_drop_prob:
            return torch.ones(3, dtype=torch.float32)

        # 二进制模式 (1-7)
        drop_mode = random.randint(1, 7)

        mask = torch.zeros(3, dtype=torch.float32)
        mask[0] = 1.0 if (drop_mode & 4) else 0.0
        mask[1] = 1.0 if (drop_mode & 2) else 0.0
        mask[2] = 1.0 if (drop_mode & 1) else 0.0

        return mask

    def set_modality_dropout(self, enable: bool, drop_prob: float = None):
        """动态调整modality dropout"""
        self.modality_dropout = enable
        if drop_prob is not None:
            self.modality_drop_prob = drop_prob
        print(f"[{self.split.upper()}] Modality Dropout: {enable}, Prob:  {self.modality_drop_prob}")

    def set_fixed_missing_modalities(self, missing_mods: Optional[List[str]]):
        """设置固定缺失模态"""
        self.fixed_missing_modalities = missing_mods or []
        print(f"[{self.split.upper()}] Fixed Missing: {self.fixed_missing_modalities}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, wav_path, cur_path, y, cls = self.samples[idx]

        mask = self._generate_modality_mask()

        # 加载图像
        img = Image.open(img_path).convert("RGB")
        x_img = self.tf_img(img)
        if self.split == "train" and self.img_erasing_p > 0:
            if random.random() < self.img_erasing_p:
                h, w = x_img.shape[1], x_img.shape[2]
                i = random.randint(0, max(0, h - int(self.img_erasing_scale[0] * h)))
                j = random.randint(0, max(0, w - int(self.img_erasing_scale[0] * w)))
                x_img = TF.erase(x_img, i, j,
                                 int(self.img_erasing_scale[0] * h),
                                 int(self.img_erasing_scale[0] * w), v=0.0)

        if mask[0] == 0.0:
            x_img = torch.zeros_like(x_img)

        # 加载声音Mel频谱
        mel_png = os.path.join(self.mel_cache, cls, os.path.splitext(os.path.basename(wav_path))[0] + ".png")

        # 如果缓存不存在，实时生成
        if not os.path.exists(mel_png):
            try:
                mimg = wav_to_melspec_image(
                    wav_path, sr=self.sr, n_mels=self.n_mels,
                    n_fft=self.n_fft, hop_length=self.hop, fmax=self.fmax
                )
                mimg = mimg.resize((self.mel_size, self.mel_size), resample=Image.BILINEAR)
                mimg.save(mel_png, format='PNG')
            except Exception as e:
                # 如果实时生成也失败，使用零张量
                print(f"[ERROR] Runtime mel gen failed for {wav_path}: {e}")
                x_mel = torch.zeros(1, self.mel_size, self.mel_size)
                if mask[1] == 0.0:
                    x_mel = torch.zeros_like(x_mel)
                # 跳过后续加载，直接返回
                cur = self._load_current(cur_path)
                x_cur = torch.from_numpy(cur).unsqueeze(0)
                if mask[2] == 0.0:
                    x_cur = torch.zeros_like(x_cur)

                return {
                    'image': x_img,
                    'sound': x_mel,
                    'current': x_cur,
                    'label': torch.tensor(y, dtype=torch.long),
                    'mask': mask,
                    'meta': {
                        'image_path': img_path,
                        'sound_png': mel_png,
                        'current_path': cur_path,
                        'class': cls,
                        'mask_dict': {
                            'image': bool(mask[0]),
                            'sound': bool(mask[1]),
                            'current': bool(mask[2])
                        }
                    }
                }

        # 加载已缓存的Mel频谱
        mimg = Image.open(mel_png).convert("L")
        x_mel = self.tf_mel(mimg)

        if mask[1] == 0.0:
            x_mel = torch.zeros_like(x_mel)

        # 加载电流
        cur = self._load_current(cur_path)
        x_cur = torch.from_numpy(cur).unsqueeze(0)

        if mask[2] == 0.0:
            x_cur = torch.zeros_like(x_cur)

        return {
            'image': x_img,
            'sound': x_mel,
            'current': x_cur,
            'label': torch.tensor(y, dtype=torch.long),
            'mask': mask,
            'meta': {
                'image_path': img_path,
                'sound_png': mel_png,
                'current_path': cur_path,
                'class': cls,
                'mask_dict': {
                    'image': bool(mask[0]),
                    'sound': bool(mask[1]),
                    'current': bool(mask[2])
                }
            }
        }


# ============================================================================
# 测试代码
# ============================================================================
if __name__ == "__main__":
    print("Testing MultimodalDatasetShaSpec.. .\n")

    train_ds = MultimodalDatasetShaSpec(
        base_dir=r"E:\1_A_dataset\dataset_v1",
        split="train",
        modality_dropout=True,
        modality_drop_prob=0.3
    )

    if len(train_ds) == 0:
        print("\n❌ Dataset loading failed!")
        exit(1)

    print(f"\n✅ Dataset loaded:  {len(train_ds)} samples")

    # 采样测试
    print("\n" + "=" * 60)
    print("Sampling 5 examples:\n")

    for i in range(min(5, len(train_ds))):
        sample = train_ds[i]
        mask = sample['mask']

        print(f"Sample {i}:  {sample['meta']['class']} (label={sample['label'].item()})")
        print(f"  Mask:  img={int(mask[0])}, snd={int(mask[1])}, cur={int(mask[2])}")
        print(f"  Shapes: img={sample['image'].shape}, snd={sample['sound'].shape}, cur={sample['current'].shape}")

    print("\n✅ All tests passed!")