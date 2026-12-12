"""Unified segmentation-revision runner: one ACPM per ACPM-containing model.

Seed 1024 is the default. Use one seed per server and keep the same image/mask
folders, test split seed, fold split seed, software versions, and arguments
across servers.

Core models (10):
  deeplabv3, unet, unet_ffe, unet_mamba, unet_acpm, unet_acpm_ffe,
  unet_acpm_mamba, unet_ffe_mamba, full, attention.
Strong baselines (4): pretrained U-Net/ResNet34, DeepLabV3+/ResNet50,
  SegFormer-B4/MiT-B4, and native nnU-Net v2 2D.

ACPM rule:
  exactly one ACPM at the bottleneck (after down4) in:
  unet_acpm, unet_acpm_ffe, unet_acpm_mamba, full, attention.
  The other core models have zero ACPM.
  The full and attention-control models retain FreqEM blocks after down3/down4;
  the single ACPM is after down4 and before the second FreqEM block.

The 15% test split and 5-fold CV split are fixed (split seeds default to 42)
and shared across models and training seeds. The training seed controls
initialization, data-loader shuffling, and stochastic augmentation.

Example:
  python revision_segmentation_runner_seed1024_allmodels.py --list-models
  python revision_segmentation_runner_seed1024_allmodels.py --models full --seeds 1024 --smoke-test
  python revision_segmentation_runner_seed1024_allmodels.py --models torch_all --seeds 1024
  python revision_segmentation_runner_seed1024_allmodels.py --models nnunet_2d --seeds 1024
  python revision_segmentation_runner_seed1024_allmodels.py --models all --seeds 1024

The script does not calculate %PP or genetic values. Those analyses are deferred
until the best segmentation model has been selected.
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import copy
import csv
import json
import math
import random
import time
import warnings
import shutil
import subprocess
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.cuda import amp

from sklearn.model_selection import KFold
from scipy import ndimage as ndi
from scipy.stats import wilcoxon

try:
    from torchvision.models.segmentation import deeplabv3_resnet50
    TORCHVISION_OK = True
except Exception as exc:
    TORCHVISION_OK = False
    _TORCHVISION_ERROR = repr(exc)

try:
    from mamba_ssm import Mamba2
    MAMBA_OK = True
except Exception as exc:
    MAMBA_OK = False
    _MAMBA_ERROR = repr(exc)

CORE_MODELS = [
    "deeplabv3", "unet", "unet_ffe", "unet_mamba", "unet_acpm",
    "unet_acpm_ffe", "unet_acpm_mamba", "unet_ffe_mamba", "full", "attention"
]
# Three PyTorch-native strong baselines plus nnU-Net v2 (a separate native CLI workflow).
STRONG_MODELS = ["smp_unet_resnet34", "smp_deeplabv3plus_resnet50", "segformer_b4"]
EXTERNAL_MODELS = ["nnunet_2d"]
ALL_MODELS = CORE_MODELS + STRONG_MODELS + EXTERNAL_MODELS
MODEL_LABELS = {
    "deeplabv3": "DeepLabV3",
    "unet": "U-Net",
    "unet_ffe": "U-Net + FFE",
    "unet_mamba": "U-Net + Mamba",
    "unet_acpm": "U-Net + ACPM",
    "unet_acpm_ffe": "U-Net + ACPM + FFE",
    "unet_acpm_mamba": "U-Net + ACPM + Mamba",
    "unet_ffe_mamba": "U-Net + FFE + Mamba",
    "full": "U-Net + ACPM + FFE + Mamba",
    "attention": "U-Net + ACPM + FFE + parameter-matched Attention",
    "smp_unet_resnet34": "Pretrained U-Net (ResNet34 encoder)",
    "smp_deeplabv3plus_resnet50": "Pretrained DeepLabV3+ (ResNet50 encoder)",
    "segformer_b4": "Pretrained SegFormer-B4 (MiT-B4)",
    "nnunet_2d": "nnU-Net v2 (2D, self-configuring)",
}


# --------------------------- reproducibility ---------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------- data pipeline ---------------------------
class ShellROIDataset(Dataset):
    """Mask = pearl-layer-bearing inner-shell ROI; nacre-free growth area excluded."""
    IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    MASK_EXTS = {".png", ".tif", ".tiff", ".bmp"}

    def __init__(self, image_dir, mask_dir, image_size=(512, 688), augment=False):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = tuple(image_size)
        self.augment = augment
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        if not self.mask_dir.is_dir():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        images = sorted([p for p in self.image_dir.iterdir() if p.is_file() and p.suffix.lower() in self.IMG_EXTS])
        masks = sorted([p for p in self.mask_dir.iterdir() if p.is_file() and p.suffix.lower() in self.MASK_EXTS])
        mask_map = {}
        for p in masks:
            mask_map.setdefault(p.stem, p)
        self.pairs = [(img, mask_map[img.stem]) for img in images if img.stem in mask_map]
        if not self.pairs:
            raise RuntimeError(
                f"No image-mask pairs found. Check matching filename stems:\n"
                f"images={self.image_dir}\nmasks={self.mask_dir}"
            )
        unmatched = len(images) - len(self.pairs)
        if unmatched:
            warnings.warn(f"{unmatched} images have no mask with the same filename stem.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = Image.open(img_path).convert("RGB")
        raw_mask = Image.open(mask_path)
        if raw_mask.mode == "RGBA":
            mask = raw_mask.getchannel("A")
        else:
            mask = raw_mask.convert("L")

        h, w = self.image_size
        image = image.resize((w, h), Image.Resampling.BILINEAR)
        mask = mask.resize((w, h), Image.Resampling.NEAREST)

        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            angle = random.uniform(-5.0, 5.0)
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR)
            mask = mask.rotate(angle, resample=Image.Resampling.NEAREST)
            if random.random() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.95, 1.05))

        image_np = np.asarray(image, dtype=np.float32) / 255.0
        image_np = (image_np - 0.5) / 0.5
        image_t = torch.from_numpy(image_np).permute(2, 0, 1).contiguous()
        mask_np = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0)
        return image_t, mask_t, img_path.name


# --------------------------- model building blocks ---------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.mp = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x):
        return self.conv(self.mp(x))


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        dy = x2.size(2) - x1.size(2)
        dx = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class ACPM(nn.Module):
    """Attention-guided contextual pyramid module."""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        hidden = max(1, in_channels // reduction)
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_channels, hidden, 1),
            nn.ReLU(inplace=True), nn.Conv2d(hidden, in_channels, 1), nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(nn.Conv2d(in_channels, 1, 3, padding=1), nn.Sigmoid())
        self.context_conv1 = nn.Conv2d(in_channels, in_channels, 3, padding=1, dilation=1)
        self.context_conv2 = nn.Conv2d(in_channels, in_channels, 3, padding=2, dilation=2)
        self.context_conv3 = nn.Conv2d(in_channels, in_channels, 3, padding=4, dilation=4)
        self.fusion = nn.Conv2d(in_channels * 3, in_channels, 1)
    def forward(self, x):
        xa = x * self.channel_attention(x) * self.spatial_attention(x)
        y = self.fusion(torch.cat([
            self.context_conv1(xa), self.context_conv2(xa), self.context_conv3(xa)
        ], dim=1))
        return x + y


class FrequencyEnhancementModule(nn.Module):
    """Frequency module copied from the supplied original model implementation."""
    def __init__(self, channels):
        super().__init__()
        self.conv1x1 = nn.Conv2d(channels * 2, channels * 2, 1)
        self.freq_norm = nn.InstanceNorm2d(channels * 2, affine=True)
        self.bn = nn.BatchNorm2d(channels * 2)
        self.relu = nn.ReLU(inplace=True)
        self.filter = nn.Parameter(torch.randn(1, channels, 1, 1, 2) * 0.02)

    def forward(self, x):
        b, c, h, w = x.shape
        # cuFFT FP16 requires power-of-two spatial dimensions. Keep FFT in FP32.
        with amp.autocast(enabled=False):
            x_fft = torch.fft.rfft2(x.float(), norm="ortho")
        real, imag = x_fft.real, x_fft.imag
        x_freq = torch.cat([real, imag], dim=1)
        x_freq = self.conv1x1(x_freq)
        x_freq = self.freq_norm(x_freq)
        x_freq = self.bn(x_freq)
        x_freq = self.relu(x_freq)
        real_out, imag_out = torch.chunk(x_freq, 2, dim=1)
        # Use complex64 for the filter and inverse FFT; keep convolution under AMP.
        with amp.autocast(enabled=False):
            x_freq_complex = torch.complex(real_out.float(), imag_out.float())
            filter_complex = torch.complex(self.filter[..., 0].float(), self.filter[..., 1].float())
            x_freq_complex = x_freq_complex * filter_complex
            return torch.fft.irfft2(x_freq_complex, s=(h, w), norm="ortho")


class SS2D_Radial(nn.Module):
    """Radial-order Mamba2 with a numerically conservative FP32 SSM path.

    The surrounding U-Net may use FP16 autocast, but the Mamba2 SSD branch is
    evaluated in FP32. Sequences are right-padded to the Mamba2 chunk size and
    cropped back afterwards. Because Mamba2 is causal, appending tokens cannot
    change outputs at preceding real tokens; this also avoids a partial final
    SSD chunk for the 512x688 input geometry (e.g. 32x43 = 1376 tokens).
    """
    def __init__(self, dim, d_state=64, d_conv=4, expand=2):
        super().__init__()
        if not MAMBA_OK:
            raise ImportError(f"mamba_ssm import failed: {_MAMBA_ERROR}")
        self.mamba = Mamba2(
            d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand,
            headdim=64, chunk_size=256
        )
        self.mamba_chunk_size = int(getattr(self.mamba, "chunk_size", 256))
        if self.mamba_chunk_size <= 0:
            raise ValueError(f"Invalid Mamba2 chunk_size: {self.mamba_chunk_size}")
        # These are deterministic index caches, not learned state. Keep them out
        # of checkpoints and create them as ordinary tensors (not inference tensors).
        self.register_buffer("sorted_indices", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("inverse_indices", torch.empty(0, dtype=torch.long), persistent=False)
        self.cached_hw = None

    def _indices(self, h, w, device):
        if (self.cached_hw == (h, w) and self.sorted_indices.numel() == h * w
                and self.sorted_indices.device == device and self.inverse_indices.device == device):
            return self.sorted_indices, self.inverse_indices
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        cy, cx = h // 2, w // 2
        order = np.argsort(((yy - cy) ** 2 + (xx - cx) ** 2).ravel())
        inv = np.argsort(order)
        # A model may first be called during a profiling/evaluation pass. If that
        # pass uses inference_mode, cached indices become inference tensors and
        # autograd later cannot save them for backward. Explicitly disable it here.
        with torch.inference_mode(False):
            sorted_tensor = torch.as_tensor(order.copy(), dtype=torch.long, device=device).clone()
            inverse_tensor = torch.as_tensor(inv.copy(), dtype=torch.long, device=device).clone()
        self.sorted_indices = sorted_tensor
        self.inverse_indices = inverse_tensor
        self.cached_hw = (h, w)
        return self.sorted_indices, self.inverse_indices

    def forward(self, x):
        b, c, h, w = x.shape
        order, inv = self._indices(h, w, x.device)
        seq = x.flatten(2)[:, :, order].transpose(1, 2).contiguous()
        original_len = int(seq.shape[1])
        original_dtype = seq.dtype

        # Pad only on the right so all genuine image tokens retain their order.
        # For the current input, 1376 -> 1536 and 5504 -> 5632.
        pad_len = (-original_len) % self.mamba_chunk_size
        if pad_len:
            seq = F.pad(seq, (0, 0, 0, pad_len), mode="constant", value=0.0)

        # Do not let the outer FP16 autocast context downcast Mamba2's internal
        # projections/SSD scan. Mamba2 parameters remain FP32 in this model.
        with amp.autocast(enabled=False):
            seq_out = self.mamba(seq.float().contiguous())

        # Keep only real tokens; padded tail outputs are deliberately discarded.
        seq_out = seq_out[:, :original_len, :].to(dtype=original_dtype)
        out = seq_out.transpose(1, 2)[:, :, inv].reshape(b, c, h, w)
        return x + out


class VisualMambaBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.ss2d = SS2D_Radial(dim)
        self.norm = nn.LayerNorm(dim)
        self.silu = nn.SiLU()
        self.out_linear = nn.Linear(dim, dim)
    def forward(self, x):
        b, c, h, w = x.shape
        a = self.silu(self.linear1(x.permute(0, 2, 3, 1).reshape(b, h*w, c)))
        z = self.linear2(x.permute(0, 2, 3, 1).reshape(b, h*w, c))
        z = z.permute(0, 2, 1).reshape(b, c, h, w)
        z = self.silu(self.dwconv(z))
        z = self.ss2d(z)
        z = self.norm(z.permute(0, 2, 3, 1).reshape(b, h*w, c))
        y = self.out_linear(a * z).permute(0, 2, 1).reshape(b, c, h, w)
        return x + y


def _attention_hidden_for_mamba(dim):
    if not MAMBA_OK:
        raise ImportError("Mamba2 is needed once to parameter-match the attention control.")
    reference = Mamba2(d_model=dim, d_state=64, d_conv=4, expand=2, headdim=64)
    target = count_parameters(reference)
    del reference
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    # qkv: 3*dim*hidden weights + 3*hidden biases;
    # output: hidden*dim weights + dim bias.
    candidates = range(8, max(16, int(target / max(4*dim, 1)) + 256), 8)
    best_h, best_diff = 8, float("inf")
    for hidden in candidates:
        params = 4 * dim * hidden + 3 * hidden + dim
        diff = abs(params - target)
        if diff < best_diff:
            best_h, best_diff = hidden, diff
    return best_h, target, (4 * dim * best_h + 3 * best_h + dim)


class SelfAttention2D(nn.Module):
    """SDPA attention with a hidden width chosen to match the Mamba2 branch size."""
    def __init__(self, dim, hidden_dim, n_heads=8):
        super().__init__()
        if hidden_dim % n_heads:
            hidden_dim = int(math.ceil(hidden_dim / n_heads) * n_heads)
        self.n_heads = n_heads
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // n_heads
        self.qkv = nn.Linear(dim, hidden_dim * 3)
        self.proj = nn.Linear(hidden_dim, dim)
    def forward(self, x):
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)
        qkv = self.qkv(seq).reshape(b, h*w, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, h*w, self.hidden_dim)
        out = self.proj(out).transpose(1, 2).reshape(b, c, h, w)
        return x + out


class VisualAttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        hidden, self.mamba_reference_params, self.attention_params = _attention_hidden_for_mamba(dim)
        self.attn = SelfAttention2D(dim, hidden, n_heads=8)
        self.norm = nn.LayerNorm(dim)
        self.silu = nn.SiLU()
        self.out_linear = nn.Linear(dim, dim)
    def forward(self, x):
        b, c, h, w = x.shape
        a = self.silu(self.linear1(x.permute(0, 2, 3, 1).reshape(b, h*w, c)))
        z = self.linear2(x.permute(0, 2, 3, 1).reshape(b, h*w, c))
        z = z.permute(0, 2, 1).reshape(b, c, h, w)
        z = self.silu(self.dwconv(z))
        z = self.attn(z)
        z = self.norm(z.permute(0, 2, 3, 1).reshape(b, h*w, c))
        y = self.out_linear(a * z).permute(0, 2, 1).reshape(b, c, h, w)
        return x + y


class HybridFreqSequenceBlock(nn.Module):
    """Original dual-branch FFE + sequence block; either branch can be ablated."""
    def __init__(self, channels, use_ffe, sequence_type):
        super().__init__()
        self.use_ffe = use_ffe
        self.sequence_type = sequence_type  # none | mamba | attention
        self.norm = nn.LayerNorm(channels)
        half = channels // 2
        if sequence_type == "mamba":
            self.sequence = VisualMambaBlock(half)
        elif sequence_type == "attention":
            self.sequence = VisualAttentionBlock(half)
        else:
            self.sequence = nn.Identity()
        self.ffe = FrequencyEnhancementModule(half) if use_ffe else nn.Identity()
        self.gate_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dwconv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.center_predictor = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.Sigmoid())
        self.sigma_predictor = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, 1), nn.Sigmoid())
    def forward(self, x):
        identity = x
        b, c, h, w = x.shape
        weight_map = self.center_predictor(x)
        weight_sum = weight_map.sum(dim=(2, 3), keepdim=True) + 1e-6
        # Match the original FreqEMBlock: coordinate grids use the default float32 dtype.
        yy = torch.linspace(0, 1, h, device=x.device).view(1, 1, h, 1)
        xx = torch.linspace(0, 1, w, device=x.device).view(1, 1, 1, w)
        cy = (weight_map * yy).sum(dim=(2, 3), keepdim=True) / weight_sum
        cx = (weight_map * xx).sum(dim=(2, 3), keepdim=True) / weight_sum
        sigma = self.sigma_predictor(x).view(b, 1, 1, 1).clamp(0.05, 0.5)
        dynamic_mask = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
        z = x * dynamic_mask
        z = self.norm(z.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        z1, z2 = torch.chunk(z, 2, dim=1)
        z1 = self.sequence(z1)
        z2 = self.ffe(z2)
        z = identity + torch.cat([z1, z2], dim=1)
        z = z * (1 + torch.sigmoid(self.gate_conv(z)))
        z = self.norm(z.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        z = self.relu(self.bn(self.dwconv(z)))
        return z + identity


class RevisionUNet(nn.Module):
    """Shared U-Net scaffold with one ACPM at the bottleneck when enabled.

    ACPM placement is standardized:
      - exactly one ACPM after down4 (bottleneck, base*16 channels)
      - no ACPM after down3
    The full Mamba and attention-control models retain FreqEM blocks after
    down3 and down4; the single ACPM is inserted between down4 and freqem4.
    """
    ACPM_VARIANTS = {
        "unet_acpm", "unet_acpm_ffe", "unet_acpm_mamba", "full", "attention"
    }

    def __init__(self, variant, base=64):
        super().__init__()
        self.variant = variant
        self.inc = DoubleConv(3, base)
        self.down1 = Down(base, base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.down3 = Down(base * 4, base * 8)
        self.down4 = Down(base * 8, base * 16)

        # Exactly one ACPM per ACPM-containing model, at the bottleneck.
        if variant in self.ACPM_VARIANTS:
            self.acpm = ACPM(base * 16)

        if variant == "unet_mamba":
            self.mamba3 = VisualMambaBlock(base * 8)
            self.mamba4 = VisualMambaBlock(base * 16)
        elif variant == "unet_acpm_mamba":
            self.mamba4 = VisualMambaBlock(base * 16)
        elif variant == "unet_ffe":
            self.ffe4 = FrequencyEnhancementModule(base * 16)
        elif variant == "unet_acpm_ffe":
            self.ffe4 = FrequencyEnhancementModule(base * 16)
        elif variant == "unet_ffe_mamba":
            self.freqem3 = HybridFreqSequenceBlock(base * 8, True, "mamba")
            self.freqem4 = HybridFreqSequenceBlock(base * 16, True, "mamba")
        elif variant == "full":
            self.freqem3 = HybridFreqSequenceBlock(base * 8, True, "mamba")
            self.freqem4 = HybridFreqSequenceBlock(base * 16, True, "mamba")
        elif variant == "attention":
            self.freqem3 = HybridFreqSequenceBlock(base * 8, True, "attention")
            self.freqem4 = HybridFreqSequenceBlock(base * 16, True, "attention")
        elif variant not in {
            "unet", "unet_acpm", "unet_ffe", "unet_acpm_ffe",
            "unet_mamba", "unet_acpm_mamba", "unet_ffe_mamba",
            "full", "attention"
        }:
            raise ValueError(f"Unknown U-Net variant: {variant}")

        self.up1 = Up(base * 16 + base * 8, base * 8)
        self.up2 = Up(base * 8 + base * 4, base * 4)
        self.up3 = Up(base * 4 + base * 2, base * 2)
        self.up4 = Up(base * 2 + base, base)
        self.outc = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Variants without ACPM may still use the down3 Mamba/FreqEM block.
        if self.variant == "unet_mamba":
            x4 = self.mamba3(x4)
        elif self.variant in {"unet_ffe_mamba", "full", "attention"}:
            x4 = self.freqem3(x4)

        x5 = self.down4(x4)

        # Single ACPM: always after down4, before the bottleneck sequence/frequency block.
        if hasattr(self, "acpm"):
            x5 = self.acpm(x5)

        if self.variant in {"unet_ffe", "unet_acpm_ffe"}:
            x5 = self.ffe4(x5)
        elif self.variant in {"unet_mamba", "unet_acpm_mamba"}:
            x5 = self.mamba4(x5)
        elif self.variant in {"unet_ffe_mamba", "full", "attention"}:
            x5 = self.freqem4(x5)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


class DeepLabV3Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        if not TORCHVISION_OK:
            raise ImportError(f"torchvision segmentation model unavailable: {_TORCHVISION_ERROR}")
        self.model = deeplabv3_resnet50(weights=None, weights_backbone=None)
        # Match the supplied deeplabv3.py implementation: replace the classifier
        # with Conv2d(2048->256, 3x3) + BN + ReLU + Conv2d(256->1, 1x1).
        self.model.classifier = nn.Sequential(
            nn.Conv2d(2048, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1),
        )
        self.model.aux_classifier = None
    def forward(self, x):
        return self.model(x)["out"]


class SafeBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d that safely uses running statistics for a singleton 1x1 input.

    DeepLabV3+ has an ASPP global-pooling branch. With an incomplete final
    training batch of size 1, that branch produces [1, C, 1, 1], for which
    ordinary training-mode BatchNorm is undefined. All ordinary batches use
    the standard BatchNorm implementation; only this singleton case falls
    back to the layer's running statistics, retaining the sample in training.
    """
    def forward(self, input):
        values_per_channel = input.numel() // input.shape[1]
        if (self.training and values_per_channel <= 1
                and self.track_running_stats
                and self.running_mean is not None
                and self.running_var is not None):
            return F.batch_norm(
                input, self.running_mean, self.running_var,
                self.weight, self.bias, training=False,
                momentum=0.0, eps=self.eps
            )
        return super().forward(input)


def _replace_singleton_unsafe_bn(module):
    """Recursively replace BatchNorm2d with singleton-safe equivalent."""
    for child_name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d) and not isinstance(child, SafeBatchNorm2d):
            safe = SafeBatchNorm2d(
                child.num_features, eps=child.eps, momentum=child.momentum,
                affine=child.affine, track_running_stats=child.track_running_stats
            )
            safe.load_state_dict(child.state_dict())
            safe.train(child.training)
            if child.affine:
                safe.weight.requires_grad_(child.weight.requires_grad)
                safe.bias.requires_grad_(child.bias.requires_grad)
            setattr(module, child_name, safe)
        else:
            _replace_singleton_unsafe_bn(child)


class SMPWrapper(nn.Module):
    """SMP baselines with model-specific padding and original-size logits.

    The dataset supplies images normalized to [-1, 1]. Pretrained encoders
    expect ImageNet normalization, so inputs are first mapped back to [0, 1]
    and then normalized with ImageNet mean/std.

    SMP U-Net with a ResNet34 encoder requires spatial dimensions divisible
    by 32. We therefore pad only the bottom/right edges (replicate padding),
    run the network, and crop logits back to the original image size. This
    keeps masks, losses, metrics, and saved predictions at the original
    512 x 688 resolution. Other models are not resized or otherwise changed.
    """
    def __init__(self, architecture):
        super().__init__()
        try:
            import segmentation_models_pytorch as smp
        except Exception as exc:
            raise ImportError(
                "Strong baselines require segmentation-models-pytorch. Install with:\n"
                "pip install segmentation-models-pytorch==0.3.4\n"
                f"Original error: {exc}"
            )

        self.architecture = architecture
        if architecture == "unet_resnet34":
            self.model = smp.Unet(
                encoder_name="resnet34", encoder_weights="imagenet",
                in_channels=3, classes=1, activation=None
            )
            # ResNet34 U-Net has five encoder stages (total stride 32).
            self.required_divisor = 32
        elif architecture == "deeplabv3plus_resnet50":
            self.model = smp.DeepLabV3Plus(
                encoder_name="resnet50", encoder_weights="imagenet",
                in_channels=3, classes=1, activation=None
            )
            # The ASPP global-pooling branch can produce [1, C, 1, 1] when
            # the final training batch contains one image. Make BN safe for
            # that singleton only; all other BN behavior remains unchanged.
            _replace_singleton_unsafe_bn(self.model)
            # SMP DeepLabV3+ with ResNet50 uses output stride 16.
            self.required_divisor = 16
        else:
            raise ValueError(architecture)

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("imagenet_mean", mean)
        self.register_buffer("imagenet_std", std)

    def forward(self, x):
        # Keep the original spatial dimensions for a final crop.
        h, w = x.shape[-2:]

        # Dataset normalization is [-1, 1]; restore [0, 1], then ImageNet stats.
        x = (x + 1.0) / 2.0
        x = (x - self.imagenet_mean) / self.imagenet_std

        # Pad only the bottom and right sides. For 512 x 688, ResNet34 U-Net
        # receives 512 x 704; no interpolation or aspect-ratio change occurs.
        divisor = self.required_divisor
        pad_h = (divisor - h % divisor) % divisor
        pad_w = (divisor - w % divisor) % divisor
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        logits = self.model(x)

        # Return exactly the original H x W so the existing masks/losses and
        # all downstream metrics remain unchanged.
        if logits.shape[-2:] != (h, w):
            logits = logits[..., :h, :w]
        if logits.shape[-2:] != (h, w):
            raise RuntimeError(
                f"SMP model returned spatial shape {tuple(logits.shape[-2:])}, "
                f"expected {(h, w)} after padding/cropping."
            )
        return logits



class SegFormerWrapper(nn.Module):
    """Pretrained SegFormer-B4 encoder/decoder; classifier is adapted to binary ROI."""
    def __init__(self):
        super().__init__()
        try:
            from transformers import SegformerForSemanticSegmentation
        except Exception as exc:
            raise ImportError(f"SegFormer baseline requires transformers: {exc}")
        # Prefer an explicitly supplied local snapshot directory. Otherwise,
        # resolve the already-downloaded Hugging Face cache in offline mode.
        # Set SEGFORMER_MODEL_DIR to the folder containing config.json and
        # model.safetensors (or pytorch_model.bin) if the snapshot is stored
        # outside the current user's default Hugging Face cache.
        repo_id = "nvidia/segformer-b4-finetuned-ade-512-512"
        configured_source = os.environ.get("SEGFORMER_MODEL_DIR", "").strip()
        if configured_source:
            source = str(Path(configured_source).expanduser())
            if not Path(source).is_dir():
                raise FileNotFoundError(
                    "SEGFORMER_MODEL_DIR is set but is not a directory: " + source
                )
        else:
            source = repo_id
        try:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                source,
                num_labels=1,
                ignore_mismatched_sizes=True,
                local_files_only=True,
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not load the already-downloaded SegFormer-B4 checkpoint "
                f"from {source!r} in offline mode. If you downloaded it to a "
                "non-default folder, set SEGFORMER_MODEL_DIR to the directory "
                "that directly contains config.json and model.safetensors "
                "(or pytorch_model.bin). This code does not attempt a network download. "
                f"Original error: {exc}"
            ) from exc
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("imagenet_mean", mean)
        self.register_buffer("imagenet_std", std)
    def forward(self, x):
        h, w = x.shape[-2:]
        x = (x + 1.0) / 2.0
        x = (x - self.imagenet_mean) / self.imagenet_std
        logits = self.model(pixel_values=x).logits
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)


def expected_acpm_count(model_name):
    return 1 if model_name in {
        "unet_acpm", "unet_acpm_ffe", "unet_acpm_mamba", "full", "attention"
    } else 0


def validate_acpm_count(model, model_name):
    actual = count_module_type(model, ACPM)
    expected = expected_acpm_count(model_name)
    if actual != expected:
        raise RuntimeError(
            f"ACPM architecture check failed for {model_name}: "
            f"expected {expected}, found {actual}."
        )
    return actual

def build_model(name, base=64):
    if name == "deeplabv3":
        return DeepLabV3Wrapper()
    if name in {"unet", "unet_ffe", "unet_mamba", "unet_acpm", "unet_acpm_ffe",
                "unet_acpm_mamba", "unet_ffe_mamba", "full", "attention"}:
        if name in {"unet_mamba", "unet_acpm_mamba", "unet_ffe_mamba", "full", "attention"} and not MAMBA_OK:
            raise ImportError(f"mamba_ssm unavailable: {_MAMBA_ERROR}")
        return RevisionUNet(variant=name, base=base)
    if name == "smp_unet_resnet34":
        return SMPWrapper("unet_resnet34")
    if name == "smp_deeplabv3plus_resnet50":
        return SMPWrapper("deeplabv3plus_resnet50")
    if name == "segformer_b4":
        return SegFormerWrapper()
    raise KeyError(f"Unknown model: {name}")


# --------------------------- loss, postprocess, metrics ---------------------------
class DiceBCELoss(nn.Module):
    """Dice + BCE loss with FP32 reductions under mixed-precision training.

    The network forward pass may run under FP16 autocast, but Dice reductions
    over hundreds of thousands of pixels must not be accumulated/stored in
    FP16.  Casting logits/targets to FP32 here preserves the same mathematical
    objective while preventing half-precision sum overflow.
    """
    def __init__(self, alpha=0.5, eps=1e-7):
        super().__init__()
        self.alpha = alpha
        self.eps = eps

    def forward(self, logits, target):
        logits32 = logits.float()
        target32 = target.float()
        bce = F.binary_cross_entropy_with_logits(logits32, target32)
        pred32 = torch.sigmoid(logits32)
        inter = torch.sum(pred32 * target32, dtype=torch.float32)
        pred_sum = torch.sum(pred32, dtype=torch.float32)
        target_sum = torch.sum(target32, dtype=torch.float32)
        dice = 1.0 - (2.0 * inter + self.eps) / (pred_sum + target_sum + self.eps)
        return self.alpha * bce + (1.0 - self.alpha) * dice


def _iter_nested_tensors(value):
    """Yield tensors from nested model outputs (tensor/tuple/list/dict)."""
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_nested_tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_nested_tensors(item)


def _tensor_finite_summary(name, tensor):
    """Print compact finite/NaN/Inf diagnostics for one tensor."""
    if not torch.is_tensor(tensor):
        print(f"{name}: not a tensor ({type(tensor).__name__})")
        return
    print(f"\n[{name}] shape={tuple(tensor.shape)} dtype={tensor.dtype} device={tensor.device}")
    if not (tensor.is_floating_point() or tensor.is_complex()):
        print("  integer/bool tensor; finite check not applicable")
        return
    finite = torch.isfinite(tensor)
    finite_count = int(finite.sum().item())
    nan_count = int(torch.isnan(tensor).sum().item())
    inf_count = int(torch.isinf(tensor).sum().item())
    print(f"  finite={finite_count}/{tensor.numel()} NaN={nan_count} Inf={inf_count}")
    if finite_count:
        vals = tensor[finite].detach()
        if vals.is_complex():
            vals = vals.abs()
        vals = vals.float()
        print(f"  finite min={vals.min().item():.6g} max={vals.max().item():.6g} mean={vals.mean().item():.6g}")


def _diagnose_nonfinite_forward(model, images, use_amp=True):
    """On failure only, rerun one batch with hooks to locate the first bad module."""
    reports = []
    handles = []
    training_flags = [(module, module.training) for module in model.modules()]
    bn_snapshots = []
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            saved = {}
            for attr in ("running_mean", "running_var", "num_batches_tracked"):
                value = getattr(module, attr, None)
                if torch.is_tensor(value):
                    saved[attr] = value.detach().clone()
            if saved:
                bn_snapshots.append((module, saved))

    def make_hook(module_name):
        def _hook(_module, _inputs, output):
            if len(reports) >= 20:
                return
            first_input = None
            for candidate in _iter_nested_tensors(_inputs):
                if candidate.is_floating_point() or candidate.is_complex():
                    first_input = candidate.detach()
                    break
            for tensor in _iter_nested_tensors(output):
                if tensor.is_floating_point() or tensor.is_complex():
                    if not bool(torch.isfinite(tensor).all().item()):
                        reports.append((module_name, type(_module).__name__,
                                        tensor.detach(), first_input, _module))
                        break
        return _hook

    try:
        for name, module in model.named_modules():
            if name:
                handles.append(module.register_forward_hook(make_hook(name)))
        # Keep the model's train/eval state unchanged. BN buffers are restored
        # afterward because this diagnostic forward is not a training update.
        with torch.no_grad():
            with amp.autocast(enabled=(images.device.type == "cuda" and use_amp), dtype=torch.float16):
                _ = model(images)
    except Exception as exc:
        print("[DIAGNOSTIC] Repeated forward raised:", repr(exc))
    finally:
        for handle in handles:
            handle.remove()
        with torch.no_grad():
            for module, saved in bn_snapshots:
                for attr, value in saved.items():
                    current = getattr(module, attr, None)
                    if torch.is_tensor(current):
                        current.copy_(value)
            for module, flag in training_flags:
                module.training = flag

    if reports:
        print("\n[DIAGNOSTIC] Non-finite intermediate module outputs (first observed):")
        for name, cls_name, tensor, input_tensor, module in reports[:20]:
            print(f"  module={name} ({cls_name}) shape={tuple(tensor.shape)} dtype={tensor.dtype} "
                  f"NaN={int(torch.isnan(tensor).sum().item())} "
                  f"Inf={int(torch.isinf(tensor).sum().item())}")
            if cls_name == "Mamba2" and input_tensor is not None:
                _tensor_finite_summary(f"INPUT TO {name}", input_tensor)
                for param_name, param in module.named_parameters():
                    if not bool(torch.isfinite(param).all().item()):
                        print(f"  [NON-FINITE MAMBA PARAM] {param_name}: "
                              f"NaN={int(torch.isnan(param).sum().item())} "
                              f"Inf={int(torch.isinf(param).sum().item())}")
    else:
        print("\n[DIAGNOSTIC] No non-finite intermediate module output was captured on repeat forward.")


def _report_nonfinite_batch(model_name, epoch, batch_idx, sample_ids,
                            images, masks, logits, loss, model=None, use_amp=True):
    print("\n" + "=" * 76)
    print("[NON-FINITE TRAINING BATCH DIAGNOSTIC]")
    print("Model:", model_name, "Epoch:", epoch, "Batch:", batch_idx)
    print("Sample IDs:", list(sample_ids) if isinstance(sample_ids, (tuple, list)) else sample_ids)
    _tensor_finite_summary("INPUT IMAGES", images)
    _tensor_finite_summary("GROUND-TRUTH MASKS", masks)
    if logits is not None:
        _tensor_finite_summary("MODEL LOGITS", logits)
    if loss is not None:
        _tensor_finite_summary("LOSS", loss)
    if model is not None and logits is not None and not bool(torch.isfinite(logits).all().item()):
        _diagnose_nonfinite_forward(model, images, use_amp=use_amp)
    if images.device.type == "cuda":
        print("GradScaler scale (reported by caller): see preceding training log")
        print("CUDA allocated MB:", round(torch.cuda.memory_allocated(images.device) / 1024**2, 2))
    print("=" * 76)


def postprocess_np(mask):
    mask = np.asarray(mask, dtype=bool)
    mask = ndi.binary_closing(mask, structure=np.ones((5, 5), dtype=bool))
    labels, n = ndi.label(mask)
    if n > 1:
        sizes = ndi.sum(mask, labels, index=np.arange(1, n + 1))
        mask = labels == (int(np.argmax(sizes)) + 1)
    return mask


def _surface(mask):
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    return mask ^ ndi.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)


def segmentation_metrics(pred, target, boundary_tolerance=3):
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    inter = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    iou = float(inter / union) if union else 1.0
    denom = pred.sum() + target.sum()
    dice = float(2 * inter / denom) if denom else 1.0
    area_error = float(abs(pred.sum() - target.sum()) / max(target.sum(), 1) * 100.0)

    sp, st = _surface(pred), _surface(target)
    if not sp.any() and not st.any():
        hd95, asd = 0.0, 0.0
    elif not sp.any() or not st.any():
        diag = float(math.hypot(pred.shape[0], pred.shape[1]))
        hd95, asd = diag, diag
    else:
        dt_t = ndi.distance_transform_edt(~st)
        dt_p = ndi.distance_transform_edt(~sp)
        d = np.concatenate([dt_t[sp], dt_p[st]])
        hd95 = float(np.percentile(d, 95))
        asd = float(np.mean(d))

    if sp.any() and st.any():
        st_dil = ndi.binary_dilation(st, iterations=boundary_tolerance)
        sp_dil = ndi.binary_dilation(sp, iterations=boundary_tolerance)
        precision = float((sp & st_dil).sum() / max(sp.sum(), 1))
        recall = float((st & sp_dil).sum() / max(st.sum(), 1))
        bf1 = 2 * precision * recall / max(precision + recall, 1e-12)
    elif not sp.any() and not st.any():
        bf1 = 1.0
    else:
        bf1 = 0.0
    return {
        "iou": iou, "dice": dice, "hd95_px": hd95, "asd_px": asd,
        "area_error_percent": area_error, "boundary_f1": float(bf1),
        "pred_area_px": int(pred.sum()), "target_area_px": int(target.sum()),
    }


def evaluate_loader(model, loader, device, out_dir=None, save_masks=False, use_amp=True):
    model.eval()
    rows = []
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for images, masks, names in loader:
            images = images.to(device, non_blocking=True)
            with amp.autocast(enabled=(device.type == "cuda" and use_amp), dtype=torch.float16):
                logits = model(images)
            probs = torch.sigmoid(logits).float().cpu().numpy()[:, 0]
            target_np = masks.numpy()[:, 0] > 0.5
            for i, name in enumerate(names):
                pred = postprocess_np(probs[i] > 0.5)
                target = target_np[i]
                row = {"image": name, **segmentation_metrics(pred, target)}
                rows.append(row)
                if save_masks and out_dir:
                    Image.fromarray((pred.astype(np.uint8) * 255)).save(Path(out_dir) / f"{Path(name).stem}_pred.png")
    return pd.DataFrame(rows)


def _scale_tensor_pair(images, masks, scale):
    """Apply the same centered scale transform to image and GT mask.

    Images use bilinear interpolation; binary masks use nearest-neighbour
    interpolation. Both are padded/cropped to the original network input size.
    This avoids comparing a scaled prediction against an unscaled GT mask.
    """
    b, c, h, w = images.shape
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))

    image_resized = F.interpolate(
        images, size=(nh, nw), mode="bilinear", align_corners=False
    )
    mask_resized = F.interpolate(masks.float(), size=(nh, nw), mode="nearest")

    image_canvas = torch.zeros((b, c, h, w), dtype=images.dtype, device=images.device)
    mask_canvas = torch.zeros((b, masks.shape[1], h, w), dtype=mask_resized.dtype, device=masks.device)

    src_y0 = max(0, (nh - h) // 2)
    src_x0 = max(0, (nw - w) // 2)
    dst_y0 = max(0, (h - nh) // 2)
    dst_x0 = max(0, (w - nw) // 2)
    copy_h, copy_w = min(h, nh), min(w, nw)

    image_canvas[:, :, dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = (
        image_resized[:, :, src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]
    )
    mask_canvas[:, :, dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = (
        mask_resized[:, :, src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]
    )
    return image_canvas, mask_canvas


def evaluate_scale_robustness(model, loader, device, scales=(0.8, 0.9, 1.0, 1.1, 1.2), use_amp=True):
    model.eval()
    rows = []
    with torch.no_grad():
        for scale in scales:
            all_metrics = []
            for images, masks, _ in loader:
                images = images.to(device)
                masks = masks.to(device)
                scaled_images, scaled_masks = _scale_tensor_pair(images, masks, scale)
                with amp.autocast(enabled=(device.type == "cuda" and use_amp), dtype=torch.float16):
                    logits = model(scaled_images)
                probs = torch.sigmoid(logits).float().cpu().numpy()[:, 0]
                targets = scaled_masks.float().cpu().numpy()[:, 0] > 0.5
                for p, t in zip(probs, targets):
                    all_metrics.append(
                        segmentation_metrics(postprocess_np(p > 0.5), t)
                    )
            df = pd.DataFrame(all_metrics)
            rows.append({
                "scale": scale,
                **{
                    k: float(df[k].mean())
                    for k in ["iou", "dice", "hd95_px", "asd_px", "boundary_f1"]
                },
            })
    return pd.DataFrame(rows)


def attention_match_report(model):
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, VisualAttentionBlock):
            rows.append({
                "module": name,
                "mamba_branch_params_target": int(module.mamba_reference_params),
                "attention_branch_params_actual": int(count_parameters(module.attn)),
                "attention_hidden_dim": int(module.attn.hidden_dim),
                "relative_param_difference_percent": float(
                    abs(count_parameters(module.attn) - module.mamba_reference_params)
                    / max(module.mamba_reference_params, 1) * 100
                ),
            })
    return rows


def count_module_type(model, module_type):
    return sum(1 for module in model.modules() if isinstance(module, module_type))


def measure_cost(model, device, image_size, runs=50, use_amp=True):
    params_m = count_parameters(model) / 1e6
    acpm_count = count_module_type(model, ACPM)
    mamba_count = count_module_type(model, SS2D_Radial)
    mamba_block_count = count_module_type(model, VisualMambaBlock)
    ffe_count = count_module_type(model, FrequencyEnhancementModule)
    freqem_count = count_module_type(model, HybridFreqSequenceBlock)
    attention_count = count_module_type(model, VisualAttentionBlock)
    h, w = image_size
    x = torch.randn(1, 3, h, w, device=device)
    model.eval()
    fps = latency = peak_mb = flops_g = float("nan")
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            for _ in range(10):
                with amp.autocast(enabled=(device.type == "cuda" and use_amp), dtype=torch.float16):
                    _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(runs):
                with amp.autocast(enabled=(device.type == "cuda" and use_amp), dtype=torch.float16):
                    _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
        latency = elapsed / runs * 1000
        fps = runs / elapsed
        if device.type == "cuda":
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    except torch.cuda.OutOfMemoryError:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        warnings.warn("OOM during cost profiling; training can still be attempted with a smaller batch size.")
    except Exception as exc:
        warnings.warn(f"Cost profiling failed: {exc}")
    # Optional FLOPs estimate. Unsupported custom Mamba/FFT operators are left blank, not guessed.
    try:
        from thop import profile
        flops, _ = profile(model, inputs=(x,), verbose=False)
        flops_g = float(flops) / 1e9
    except Exception:
        pass
    return {"params_M": params_m, "ACPM_modules": acpm_count,
            "FFE_modules": ffe_count, "Mamba2_modules": mamba_count,
            "Mamba_visual_blocks": mamba_block_count, "Attention_blocks": attention_count,
            "FreqEM_blocks": freqem_count,
            "flops_G_optional": flops_g, "fps_batch1": fps,
            "latency_ms": latency, "peak_memory_MB": peak_mb,
            "attention_match": attention_match_report(model)}


# --------------------------- training and CV ---------------------------
def make_loader(dataset, indices, batch_size, shuffle, num_workers, seed):
    subset = Subset(dataset, list(map(int, indices)))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        subset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(), worker_init_fn=worker_init_fn,
        generator=generator if shuffle else None, persistent_workers=(num_workers > 0)
    )


def validate_loss_iou(model, loader, criterion, device, use_amp=True):
    """Validation loss plus mean per-image IoU using the final post-processing rule."""
    model.eval()
    total_loss, n = 0.0, 0
    image_ious = []
    with torch.no_grad():
        for images, masks, sample_ids in loader:
            images, masks = images.to(device), masks.to(device)
            with amp.autocast(enabled=(device.type == "cuda" and use_amp), dtype=torch.float16):
                logits = model(images)
            if not bool(torch.isfinite(logits).all().item()):
                _report_nonfinite_batch("validation", -1, n, sample_ids,
                                        images, masks, logits, None, model, use_amp)
                raise FloatingPointError(f"Non-finite validation logits for samples {list(sample_ids)}")
            # Loss and all pixel-wise reductions are deliberately FP32.
            with amp.autocast(enabled=False):
                loss = criterion(logits.float(), masks.float())
            if not bool(torch.isfinite(loss).all().item()):
                _report_nonfinite_batch("validation", -1, n, sample_ids,
                                        images, masks, logits, loss, model, use_amp)
                raise FloatingPointError(f"Non-finite validation loss for samples {list(sample_ids)}")
            total_loss += float(loss.item()) * images.size(0)
            n += images.size(0)
            probs = torch.sigmoid(logits.float()).cpu().numpy()[:, 0]
            targets = masks.detach().float().cpu().numpy()[:, 0] > 0.5
            for prob, target in zip(probs, targets):
                pred = postprocess_np(prob > 0.5)
                union = np.logical_or(pred, target).sum()
                inter = np.logical_and(pred, target).sum()
                image_ious.append(float(inter / union) if union else 1.0)
    return total_loss / max(n, 1), float(np.mean(image_ious)) if image_ious else 0.0


def train_fold(model_name, model, train_loader, val_loader, device, args, fold_dir, seed):
    fold_dir = Path(fold_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)
    best_path = fold_dir / "best_iou.pth"
    done_path = fold_dir / "fold_done.json"
    last_path = fold_dir / "last_checkpoint.pth"
    if done_path.exists() and best_path.exists() and args.resume:
        done = json.loads(done_path.read_text())
        print(f"[RESUME-SKIP] {model_name} seed={seed} fold={done['fold']}: already completed")
        return done

    criterion = DiceBCELoss(alpha=0.5)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    scaler = amp.GradScaler(enabled=(device.type == "cuda" and args.amp))
    start_epoch, best_iou, best_loss, bad_epochs = 0, -1.0, float("inf"), 0
    history = []

    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_iou = float(ckpt["best_iou"])
        best_loss = float(ckpt["best_loss"])
        bad_epochs = int(ckpt["bad_epochs"])
        history = ckpt.get("history", [])
        print(f"[RESUME] continue at epoch {start_epoch + 1}")

    start_time = time.time()
    for epoch in range(start_epoch, args.epochs):
        # With num_workers=0, PIL augmentations use Python's global RNG.
        # Reset it per epoch so all architectures see the same augmentation
        # sequence for the same seed/fold, independent of model-init RNG use.
        epoch_aug_seed = (int(seed) + int(epoch) + 1) % (2**32)
        random.seed(epoch_aug_seed)
        np.random.seed(epoch_aug_seed)
        model.train()
        train_loss, n = 0.0, 0
        for batch_idx, (images, masks, sample_ids) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            # Check the batch before it enters the network.
            if not bool(torch.isfinite(images).all().item()) or not bool(torch.isfinite(masks).all().item()):
                _report_nonfinite_batch(model_name, epoch + 1, batch_idx, sample_ids,
                                        images, masks, None, None, model, args.amp)
                raise FloatingPointError(
                    f"Non-finite input data at {model_name}, epoch={epoch+1}, batch={batch_idx}"
                )

            # Keep the model forward under the original FP16 AMP protocol.
            with amp.autocast(enabled=(device.type == "cuda" and args.amp), dtype=torch.float16):
                logits = model(images)

            if not bool(torch.isfinite(logits).all().item()):
                _report_nonfinite_batch(model_name, epoch + 1, batch_idx, sample_ids,
                                        images, masks, logits, None, model, args.amp)
                raise FloatingPointError(
                    f"Non-finite model logits at {model_name}, epoch={epoch+1}, batch={batch_idx}"
                )

            # Disable autocast for Dice/BCE calculations. In particular, Dice
            # sums span the full 512x688 images and must accumulate in FP32.
            with amp.autocast(enabled=False):
                loss = criterion(logits.float(), masks.float())

            if not bool(torch.isfinite(loss).all().item()):
                _report_nonfinite_batch(model_name, epoch + 1, batch_idx, sample_ids,
                                        images, masks, logits, loss, model, args.amp)
                print("GradScaler scale:", scaler.get_scale())
                raise FloatingPointError(
                    f"Non-finite loss at {model_name}, epoch={epoch+1}, batch={batch_idx}"
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item()) * images.size(0)
            n += images.size(0)

        train_loss /= max(n, 1)
        val_loss, val_iou = validate_loss_iou(model, val_loader, criterion, device, use_amp=args.amp)
        scheduler.step(val_loss)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
                        "val_iou": val_iou, "lr": optimizer.param_groups[0]["lr"]})

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), best_path)
        if val_loss < best_loss - 1e-8:
            best_loss = val_loss
            bad_epochs = 0
        else:
            bad_epochs += 1

        torch.save({
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "best_iou": best_iou, "best_loss": best_loss, "bad_epochs": bad_epochs,
            "history": history,
        }, last_path)
        print(f"[{model_name} | seed {seed} | epoch {epoch+1:03d}/{args.epochs}] "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_IoU={val_iou:.4f}")
        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if not best_path.exists():
        raise RuntimeError(f"No best checkpoint was written: {best_path}")
    model.load_state_dict(torch.load(best_path, map_location=device))
    val_df = evaluate_loader(model, val_loader, device, use_amp=args.amp)
    val_summary = {k: float(val_df[k].mean()) for k in ["iou", "dice", "hd95_px", "asd_px", "area_error_percent", "boundary_f1"]}
    result = {
        "model": model_name, "model_label": MODEL_LABELS.get(model_name, model_name),
        "seed": seed, "fold": int(fold_dir.name.split("_")[-1]),
        "best_val_iou": float(best_iou), "best_val_loss": float(best_loss),
        "best_epoch": int(max([x["epoch"] for x in history if x["val_iou"] == best_iou], default=0)),
        "train_time_min": (time.time() - start_time) / 60.0,
        **{f"val_{k}": v for k, v in val_summary.items()},
    }
    pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
    val_df.to_csv(fold_dir / "val_per_image_metrics.csv", index=False)
    done_path.write_text(json.dumps(result, indent=2))
    return result



def derive_final_lr_schedule(seed_dir, final_epochs, default_lr):
    """Replay the median LR trajectory observed across CV folds for final refitting."""
    histories = []
    for fold_dir in sorted(Path(seed_dir).glob("fold_*")):
        history_path = fold_dir / "history.csv"
        if history_path.exists():
            try:
                hist = pd.read_csv(history_path)
                if {"epoch", "lr"}.issubset(hist.columns):
                    histories.append(hist.set_index("epoch")["lr"].to_dict())
            except Exception as exc:
                warnings.warn(f"Could not read CV LR history {history_path}: {exc}")
    schedule = []
    for epoch in range(1, final_epochs + 1):
        values = [float(h[epoch]) for h in histories if epoch in h and np.isfinite(h[epoch])]
        schedule.append(float(np.median(values)) if values else float(default_lr))
    return schedule


def train_final_model(model_name, model, train_loader, device, args, final_dir, seed,
                      final_epochs, lr_schedule):
    """Refit from scratch on the complete development set; the test set is not used here."""
    final_dir = Path(final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    model_path = final_dir / "final_model.pth"
    done_path = final_dir / "final_fit_done.json"
    history_path = final_dir / "final_train_history.csv"
    last_path = final_dir / "final_last_checkpoint.pth"

    if args.resume and done_path.exists() and model_path.exists():
        info = json.loads(done_path.read_text())
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"[RESUME-SKIP] final development-set fit already completed for {model_name}, seed={seed}")
        return model, info

    criterion = DiceBCELoss(alpha=0.5)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = amp.GradScaler(enabled=(device.type == "cuda" and args.amp))
    history = []
    start_epoch = 0
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        history = ckpt.get("history", [])
        print(f"[RESUME] continue final refit at epoch {start_epoch + 1}")
    start_time = time.time()

    for epoch in range(start_epoch, final_epochs):
        epoch_aug_seed = (int(seed) + 99991 + int(epoch) + 1) % (2**32)
        random.seed(epoch_aug_seed)
        np.random.seed(epoch_aug_seed)
        lr_now = float(lr_schedule[epoch]) if epoch < len(lr_schedule) else float(args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        model.train()
        total_loss, n = 0.0, 0
        for batch_idx, (images, masks, sample_ids) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if not bool(torch.isfinite(images).all().item()) or not bool(torch.isfinite(masks).all().item()):
                _report_nonfinite_batch(model_name, epoch + 1, batch_idx, sample_ids,
                                        images, masks, None, None, model, args.amp)
                raise FloatingPointError(
                    f"Non-finite final-fit input: {model_name}, seed={seed}, epoch={epoch+1}, batch={batch_idx}"
                )
            with amp.autocast(enabled=(device.type == "cuda" and args.amp), dtype=torch.float16):
                logits = model(images)
            if not bool(torch.isfinite(logits).all().item()):
                _report_nonfinite_batch(model_name, epoch + 1, batch_idx, sample_ids,
                                        images, masks, logits, None, model, args.amp)
                raise FloatingPointError(
                    f"Non-finite final-fit logits: {model_name}, seed={seed}, epoch={epoch+1}, batch={batch_idx}"
                )
            with amp.autocast(enabled=False):
                loss = criterion(logits.float(), masks.float())
            if not bool(torch.isfinite(loss).all().item()):
                _report_nonfinite_batch(model_name, epoch + 1, batch_idx, sample_ids,
                                        images, masks, logits, loss, model, args.amp)
                print("GradScaler scale:", scaler.get_scale())
                raise FloatingPointError(
                    f"Non-finite final-fit loss: {model_name}, seed={seed}, epoch={epoch+1}, batch={batch_idx}"
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * images.size(0)
            n += images.size(0)
        mean_loss = total_loss / max(n, 1)
        history.append({"epoch": epoch + 1, "train_loss": mean_loss, "learning_rate": lr_now})
        torch.save({
            "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "history": history,
        }, last_path)
        print(f"[{model_name} | seed {seed} | FINAL {epoch+1:03d}/{final_epochs}] "
              f"train_loss={mean_loss:.4f} lr={lr_now:.2e}")

    torch.save(model.state_dict(), model_path)
    pd.DataFrame(history).to_csv(history_path, index=False)
    info = {
        "model": model_name, "seed": int(seed), "final_epochs": int(final_epochs),
        "development_images": len(train_loader.dataset),
        "train_time_min": (time.time() - start_time) / 60.0,
        "checkpoint": str(model_path),
        "lr_schedule_source": "median learning-rate trajectory across the five CV folds",
    }
    done_path.write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return model, info


def bootstrap_mean_ci(values, n_boot=2000, seed=2026, confidence=0.95):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(values, size=values.size, replace=True)
        boot[i] = np.mean(sample)
    alpha = (1.0 - confidence) / 2.0
    return float(np.mean(values)), float(np.quantile(boot, alpha)), float(np.quantile(boot, 1.0 - alpha))


def holm_adjust(p_values):
    """Holm-Bonferroni step-down adjustment for family-wise error control."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adjusted = np.empty(n, dtype=float)
    running = 0.0
    for rank0, idx in enumerate(order):
        candidate = (n - rank0) * p[idx]
        running = max(running, candidate)
        adjusted[idx] = min(running, 1.0)
    return adjusted


def paired_test_vs_full(test_per_image):
    rows = []
    if test_per_image.empty or "full" not in set(test_per_image["model"]):
        return pd.DataFrame(rows)
    metrics = ["iou", "dice", "hd95_px", "asd_px", "boundary_f1"]
    averaged = test_per_image.groupby(["model", "image"], as_index=False)[metrics].mean()
    for model_name in sorted(set(averaged.model)):
        if model_name == "full":
            continue
        a = averaged[averaged.model == "full"].set_index("image")
        b = averaged[averaged.model == model_name].set_index("image")
        common = a.index.intersection(b.index)
        for metric in metrics:
            x, y = a.loc[common, metric].to_numpy(), b.loc[common, metric].to_numpy()
            if len(x) < 10 or np.allclose(x, y):
                stat, p = np.nan, 1.0
            else:
                try:
                    stat, p = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
                except Exception:
                    stat, p = np.nan, 1.0
            rows.append({"reference_model": "full", "comparison_model": model_name,
                         "metric": metric, "n_images": len(common), "wilcoxon_stat": stat, "p_raw": p})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = holm_adjust(df["p_raw"].fillna(1).values)
    return df


def save_test_eval(model, model_name, seed, test_loader, device, out_root, image_size, use_amp=True):
    model.eval()
    pred_dir = Path(out_root) / "test_predictions" / model_name / f"seed_{seed}"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.no_grad():
        for images, masks, names in test_loader:
            images = images.to(device)
            with amp.autocast(enabled=(device.type == "cuda" and use_amp), dtype=torch.float16):
                logits = model(images)
            probs = torch.sigmoid(logits).float().cpu().numpy()[:, 0]
            targets = masks.numpy()[:, 0] > 0.5
            for i, name in enumerate(names):
                pred = postprocess_np(probs[i] > 0.5)
                row = {"model": model_name, "seed": seed, "image": name, **segmentation_metrics(pred, targets[i])}
                rows.append(row)
                Image.fromarray((pred.astype(np.uint8) * 255)).save(pred_dir / f"{Path(name).stem}_pred.png")
    return pd.DataFrame(rows)



# --------------------------- nnU-Net v2 external baseline ---------------------------
def _nnunet_mask_array(mask_path, image_size):
    raw_mask = Image.open(mask_path)
    if raw_mask.mode == "RGBA":
        mask = raw_mask.getchannel("A")
    else:
        mask = raw_mask.convert("L")
    h, w = image_size
    mask = mask.resize((w, h), Image.Resampling.NEAREST)
    return (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.uint8)


def _nnunet_image_pil(image_path, image_size):
    h, w = image_size
    return Image.open(image_path).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)


def _write_nnunet_seed_bootstrap(folder, seed):
    """Set Python/NumPy/PyTorch RNGs in each nnU-Net CLI subprocess."""
    folder.mkdir(parents=True, exist_ok=True)
    code = """import os, random\nseed = int(os.environ.get('SEGMENTATION_SEED', '1024'))\nrandom.seed(seed)\ntry:\n import numpy as np\n np.random.seed(seed)\nexcept Exception:\n pass\ntry:\n import torch\n torch.manual_seed(seed)\n if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)\n torch.backends.cudnn.deterministic = True\n torch.backends.cudnn.benchmark = False\n print('[nnU-Net seed bootstrap] seed=', seed)\nexcept Exception as exc:\n print('[nnU-Net seed bootstrap] torch seeding unavailable:', repr(exc))\n"""
    (folder / "sitecustomize.py").write_text(code, encoding="utf-8")


def _nnunet_run_command(command, env, log_path):
    """Run a CLI command while teeing its combined output to a persistent log."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("\n[nnU-Net command]", " ".join(map(str, command)))
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(map(str, command)) + "\n")
        proc = subprocess.Popen(
            list(map(str, command)), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        return_code = proc.wait()
    if return_code != 0:
        raise RuntimeError(
            f"nnU-Net command failed (exit={return_code}): {' '.join(map(str, command))}. "
            f"See log: {log_path}"
        )


def _nnunet_prediction_metrics(prediction_dir, cases, gt_lookup, dataset, model_name, seed, fold=None):
    rows = []
    for case_id, original_idx in cases:
        pred_path = Path(prediction_dir) / f"{case_id}.png"
        if not pred_path.exists():
            raise FileNotFoundError(f"nnU-Net prediction missing: {pred_path}")
        pred = np.asarray(Image.open(pred_path).convert("L"), dtype=np.uint8) > 0
        gt_path = Path(gt_lookup[case_id])
        gt = np.asarray(Image.open(gt_path).convert("L"), dtype=np.uint8) > 0
        if pred.shape != gt.shape:
            pred_img = Image.fromarray(pred.astype(np.uint8) * 255)
            pred = np.asarray(pred_img.resize((gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST)) > 0
        pred = postprocess_np(pred)
        image_name = dataset.pairs[original_idx][0].name
        row = {
            "model": model_name, "model_label": MODEL_LABELS[model_name],
            "seed": int(seed), "image": image_name,
            **segmentation_metrics(pred, gt)
        }
        if fold is not None:
            row["fold"] = int(fold)
        rows.append(row)
    return pd.DataFrame(rows)


def run_nnunet_baseline(dataset, dev_idx, test_idx, fold_splits, output_root, args, seed):
    """Prepare and train nnU-Net v2 using the same held-out test set and exact CV folds.

    nnU-Net is deliberately run through its official CLI instead of being wrapped as a
    conventional PyTorch model. It keeps the native auto-planning/preprocessing/training
    pipeline, trains five folds on the 85% development set, and predicts the 15% test set
    with the five-fold ensemble.
    """
    model_name = "nnunet_2d"
    cli_names = ["nnUNetv2_plan_and_preprocess", "nnUNetv2_train", "nnUNetv2_predict"]
    missing = [name for name in cli_names if shutil.which(name) is None]
    if missing:
        raise RuntimeError(
            "nnU-Net v2 is selected but these commands are not installed: " + ", ".join(missing) +
            ". Activate the torch environment and install nnunetv2, then reopen the terminal."
        )

    workspace = Path(output_root) / "nnunet_workspace"
    raw_root = workspace / "nnUNet_raw"
    preprocessed_root = workspace / "nnUNet_preprocessed"
    results_root = workspace / "nnUNet_results" / f"seed_{seed}"
    dataset_id = int(args.nnunet_dataset_id)
    dataset_name = f"Dataset{dataset_id:03d}_PearlShellROI"
    raw_dataset = raw_root / dataset_name
    images_tr = raw_dataset / "imagesTr"
    labels_tr = raw_dataset / "labelsTr"
    images_ts = raw_dataset / "imagesTs"
    test_gt_dir = workspace / "test_ground_truth"
    manifest_path = workspace / "nnunet_case_manifest.csv"
    bootstrap_dir = workspace / f"seed_bootstrap_{seed}"
    log_path = workspace / f"nnunet_seed_{seed}.log"

    env = os.environ.copy()
    env["nnUNet_raw"] = str(raw_root.resolve())
    env["nnUNet_preprocessed"] = str(preprocessed_root.resolve())
    env["nnUNet_results"] = str(results_root.resolve())
    env["SEGMENTATION_SEED"] = str(seed)
    env["PYTHONHASHSEED"] = str(seed)
    # Single-process augmentation avoids nondeterministic augmentation-worker RNG streams.
    env["nnUNet_n_proc_DA"] = "0"
    env["nnUNet_compile"] = "0"
    _write_nnunet_seed_bootstrap(bootstrap_dir, seed)
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(bootstrap_dir.resolve()) + (os.pathsep + existing_pythonpath if existing_pythonpath else "")

    if not raw_dataset.exists():
        images_tr.mkdir(parents=True, exist_ok=True)
        labels_tr.mkdir(parents=True, exist_ok=True)
        images_ts.mkdir(parents=True, exist_ok=True)
        test_gt_dir.mkdir(parents=True, exist_ok=True)
        manifest_rows = []
        h, w = args.image_size
        for idx in dev_idx:
            image_path, mask_path = dataset.pairs[idx]
            case_id = f"shell_{idx:05d}"
            _nnunet_image_pil(image_path, args.image_size).save(images_tr / f"{case_id}_0000.png")
            Image.fromarray(_nnunet_mask_array(mask_path, args.image_size), mode="L").save(labels_tr / f"{case_id}.png")
            manifest_rows.append({"case_id": case_id, "original_index": int(idx), "image": image_path.name,
                                  "mask": mask_path.name, "subset": "development"})
        for idx in test_idx:
            image_path, mask_path = dataset.pairs[idx]
            case_id = f"shell_{idx:05d}"
            _nnunet_image_pil(image_path, args.image_size).save(images_ts / f"{case_id}_0000.png")
            Image.fromarray(_nnunet_mask_array(mask_path, args.image_size), mode="L").save(test_gt_dir / f"{case_id}.png")
            manifest_rows.append({"case_id": case_id, "original_index": int(idx), "image": image_path.name,
                                  "mask": mask_path.name, "subset": "test"})
        pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
        dataset_json = {
            "channel_names": {"0": "R", "1": "G", "2": "B"},
            "labels": {"background": 0, "pearl_layer_ROI": 1},
            "numTraining": int(len(dev_idx)),
            "file_ending": ".png",
            "overwrite_image_reader_writer": "NaturalImage2DIO",
            "name": "PearlShellROI",
            "description": "RGB shell images; binary pearl-layer-bearing inner-shell ROI segmentation"
        }
        (raw_dataset / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")
    else:
        if not manifest_path.exists():
            raise RuntimeError(
                f"nnU-Net raw dataset already exists but its manifest is missing: {manifest_path}. "
                "Use a new --output-dir rather than overwriting an unknown dataset."
            )
        saved_manifest = pd.read_csv(manifest_path)
        if len(saved_manifest) != len(dev_idx) + len(test_idx):
            raise RuntimeError("Existing nnU-Net dataset manifest does not match the current data split.")

    preprocessed_dataset = preprocessed_root / dataset_name
    plans_file = preprocessed_dataset / "plans.json"
    if not plans_file.exists():
        _nnunet_run_command(
            ["nnUNetv2_plan_and_preprocess", "-d", str(dataset_id), "--verify_dataset_integrity", "-c", "2d"],
            env, log_path
        )
    if not preprocessed_dataset.exists():
        raise RuntimeError(f"nnU-Net preprocessing did not create {preprocessed_dataset}")

    # nnU-Net supports user-defined splits_final.json; map the exact shared CV folds to case IDs.
    case_by_index = {idx: f"shell_{idx:05d}" for idx in dev_idx}
    nn_splits = []
    for train_indices, val_indices in fold_splits:
        nn_splits.append({
            "train": [case_by_index[i] for i in train_indices],
            "val": [case_by_index[i] for i in val_indices]
        })
    (preprocessed_dataset / "splits_final.json").write_text(json.dumps(nn_splits, indent=2), encoding="utf-8")

    trainer_dir = results_root / dataset_name / "nnUNetTrainer__nnUNetPlans__2d"
    training_start = time.time()
    for fold in range(len(fold_splits)):
        final_ckpt = trainer_dir / f"fold_{fold}" / "checkpoint_final.pth"
        latest_ckpt = trainer_dir / f"fold_{fold}" / "checkpoint_latest.pth"
        if final_ckpt.exists():
            print(f"[nnU-Net] fold {fold}: final checkpoint exists, skipping training.")
            continue
        command = ["nnUNetv2_train", str(dataset_id), "2d", str(fold), "-device", "cuda"]
        if latest_ckpt.exists():
            command.append("--c")
        _nnunet_run_command(command, env, log_path)
    training_minutes = (time.time() - training_start) / 60.0

    if not trainer_dir.exists():
        candidates = list((results_root / dataset_name).glob("*__2d"))
        if not candidates:
            raise FileNotFoundError(f"Cannot locate nnU-Net trainer output under {results_root / dataset_name}")
        trainer_dir = candidates[0]

    # Generate out-of-fold predictions, one held-out fold at a time, for CV metrics.
    manifest = pd.read_csv(manifest_path)
    cv_metric_frames = []
    for fold, (_, val_indices) in enumerate(fold_splits):
        fold_input = workspace / "cv_validation_inputs" / f"fold_{fold}"
        fold_output = workspace / "cv_validation_predictions" / f"fold_{fold}"
        fold_input.mkdir(parents=True, exist_ok=True)
        if fold_output.exists():
            shutil.rmtree(fold_output)
        fold_output.mkdir(parents=True, exist_ok=True)
        fold_cases = []
        gt_lookup = {}
        for idx in val_indices:
            case_id = case_by_index[idx]
            src = images_tr / f"{case_id}_0000.png"
            dst = fold_input / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
            fold_cases.append((case_id, idx))
            gt_lookup[case_id] = labels_tr / f"{case_id}.png"
        _nnunet_run_command(
            ["nnUNetv2_predict", "-i", str(fold_input), "-o", str(fold_output), "-d", str(dataset_id),
             "-c", "2d", "-f", str(fold), "-device", "cuda"], env, log_path
        )
        cv_metric_frames.append(_nnunet_prediction_metrics(
            fold_output, fold_cases, gt_lookup, dataset, model_name, seed, fold=fold + 1
        ))
    cv_per_image = pd.concat(cv_metric_frames, ignore_index=True) if cv_metric_frames else pd.DataFrame()
    seed_dir = Path(output_root) / model_name / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    cv_per_image.to_csv(seed_dir / "cv_per_image_metrics.csv", index=False)
    cv_metric_cols = ["iou", "dice", "hd95_px", "asd_px", "boundary_f1", "area_error_percent"]
    cv_fold_summary = cv_per_image.groupby("fold")[cv_metric_cols].mean().reset_index()
    cv_fold_summary = cv_fold_summary.rename(columns={c: f"val_{c}" for c in cv_metric_cols})
    cv_fold_summary.insert(0, "seed", int(seed))
    cv_fold_summary.insert(0, "model_label", MODEL_LABELS[model_name])
    cv_fold_summary.insert(0, "model", model_name)
    cv_fold_summary.to_csv(seed_dir / "cv_fold_summary.csv", index=False)

    # Final independent test evaluation uses nnU-Net's native five-fold ensemble.
    test_output = workspace / "test_predictions" / f"seed_{seed}"
    if test_output.exists():
        shutil.rmtree(test_output)
    test_output.mkdir(parents=True, exist_ok=True)
    test_cases = []
    test_gt_lookup = {}
    for idx in test_idx:
        case_id = f"shell_{idx:05d}"
        test_cases.append((case_id, idx))
        test_gt_lookup[case_id] = test_gt_dir / f"{case_id}.png"
    inference_start = time.time()
    _nnunet_run_command(
        ["nnUNetv2_predict", "-i", str(images_ts), "-o", str(test_output), "-d", str(dataset_id),
         "-c", "2d", "-f", "0", "1", "2", "3", "4", "-device", "cuda"], env, log_path
    )
    inference_seconds = time.time() - inference_start
    test_metrics = _nnunet_prediction_metrics(
        test_output, test_cases, test_gt_lookup, dataset, model_name, seed
    )
    test_metrics.to_csv(seed_dir / "test_per_image_metrics.csv", index=False)

    # Copy predictions to the common layout used by the rest of the comparison pipeline.
    common_pred_dir = Path(output_root) / "test_predictions" / model_name / f"seed_{seed}"
    common_pred_dir.mkdir(parents=True, exist_ok=True)
    for case_id, idx in test_cases:
        original_stem = Path(dataset.pairs[idx][0].name).stem
        shutil.copy2(test_output / f"{case_id}.png", common_pred_dir / f"{original_stem}_pred.png")

    # Parameter count is read from the actual trained network if the predictor API is available.
    params = float("nan")
    try:
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        predictor = nnUNetPredictor(
            tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
            perform_everything_on_device=True, device=torch.device("cuda"),
            verbose=False, verbose_preprocessing=False, allow_tqdm=False
        )
        predictor.initialize_from_trained_model_folder(
            str(trainer_dir), use_folds=(0,), checkpoint_name="checkpoint_final.pth"
        )
        params = sum(p.numel() for p in predictor.network.parameters()) / 1e6
        del predictor
        torch.cuda.empty_cache()
    except Exception as exc:
        warnings.warn(f"Could not extract nnU-Net parameter count automatically: {exc}")

    test_summary = test_metrics[cv_metric_cols].mean(numeric_only=True).to_dict()
    (seed_dir / "test_summary.json").write_text(json.dumps(test_summary, indent=2), encoding="utf-8")
    nn_cost = {
        "model": model_name, "model_label": MODEL_LABELS[model_name],
        "params_M": params, "flops_G": float("nan"),
        "end_to_end_test_inference_seconds": inference_seconds,
        "end_to_end_test_images_per_second": len(test_idx) / max(inference_seconds, 1e-9),
        "note": "Native nnU-Net 2D five-fold ensemble; throughput includes preprocessing/export; FLOPs not calculated."
    }
    nn_arch = {"model": model_name, "model_label": MODEL_LABELS[model_name],
               "ACPM_modules": 0, "params_M": params}
    nn_fit = {"model": model_name, "model_label": MODEL_LABELS[model_name], "seed": int(seed),
              "training_scheme": "nnU-Net native 5-fold CV; 5-fold ensemble for test inference",
              "training_time_min": training_minutes, "development_images": len(dev_idx),
              "test_images": len(test_idx), "trainer": "nnUNetTrainer", "configuration": "2d"}
    (seed_dir / "nnunet_run_summary.json").write_text(
        json.dumps({"seed": seed, "dataset_id": dataset_id, "trainer_dir": str(trainer_dir),
                    "training_time_min": training_minutes, "test_inference_seconds": inference_seconds,
                    "params_M": params, "test_metrics": test_summary}, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    print(f"[nnU-Net TEST] seed={seed}: IoU={test_summary.get('iou', float('nan')):.4f}, "
          f"Dice={test_summary.get('dice', float('nan')):.4f}")
    return cv_fold_summary.to_dict("records"), test_metrics, nn_cost, nn_arch, nn_fit

def parse_args():
    p = argparse.ArgumentParser(description="Unified ADEPT segmentation revision experiments")
    p.add_argument("--image-dir", default="/data/lxf/old")
    p.add_argument("--mask-dir", default="/data/lxf/new")
    p.add_argument("--output-dir", default="./revision_seed1024_results")
    p.add_argument("--image-size", nargs=2, type=int, default=[512, 688], metavar=("H", "W"))
    p.add_argument("--batch-size", type=int, default=2, help="training batch size; matches the original code")
    p.add_argument("--eval-batch-size", type=int, default=1, help="validation/test batch size to reduce inference memory")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--expected-pairs", type=int, default=1033,
                   help="expected number of matched image-mask pairs; set 0 to disable this check")
    p.add_argument("--split-seed", type=int, default=42, help="fixed seed for the held-out test split")
    p.add_argument("--fold-split-seed", type=int, default=42, help="fixed seed for the five CV folds, shared across training seeds")
    p.add_argument("--seeds", default="1024", help="training seed(s); use one seed per server, e.g. 1024")
    p.add_argument("--models", default="torch_all", help="core (10), torch_all (13 PyTorch models), baselines (4 strong baselines), all (14 models), or comma-separated keys")
    p.add_argument("--include-strong-baselines", action="store_true", help="compatibility flag: append pretrained U-Net, DeepLabV3+, and SegFormer-B4")
    p.add_argument("--include-nnunet", action="store_true", help="append the separate nnU-Net v2 2D baseline")
    p.add_argument("--nnunet-dataset-id", type=int, default=951, help="isolated nnU-Net dataset ID in this run workspace")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--base-width", type=int, default=64)
    p.add_argument("--amp", dest="amp", action="store_true", default=True, help="enable CUDA mixed precision (default)")
    p.add_argument("--no-amp", dest="amp", action="store_false", help="disable mixed precision")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--cost-runs", type=int, default=50)
    return p.parse_args()


def resolve_model_names(args):
    if args.models == "core":
        names = CORE_MODELS.copy()
    elif args.models == "torch_all":
        names = CORE_MODELS + STRONG_MODELS
    elif args.models == "baselines":
        names = STRONG_MODELS + EXTERNAL_MODELS
    elif args.models == "all":
        names = ALL_MODELS.copy()
    else:
        names = [x.strip() for x in args.models.split(",") if x.strip()]
    if args.include_strong_baselines:
        names += [x for x in STRONG_MODELS if x not in names]
    if args.include_nnunet and "nnunet_2d" not in names:
        names.append("nnunet_2d")
    unknown = set(names) - set(ALL_MODELS)
    if unknown:
        raise ValueError(f"Unknown model keys: {sorted(unknown)}. Use --list-models.")
    return names


def smoke_test(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. The Mamba2 smoke test must run on the target GPU.")
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), "Capability:", torch.cuda.get_device_capability(0))
    # By default --models full checks the full Mamba model only; request core/all to test more.
    smoke_names = resolve_model_names(args)
    if "nnunet_2d" in smoke_names:
        for cli in ["nnUNetv2_plan_and_preprocess", "nnUNetv2_train", "nnUNetv2_predict"]:
            if shutil.which(cli) is None:
                raise RuntimeError(f"nnU-Net baseline selected, but CLI command is missing: {cli}")
        print("[SMOKE] nnU-Net v2 CLI commands found. Its full plan/preprocess/train smoke test is a separate native workflow.")
    smoke_names = [name for name in smoke_names if name != "nnunet_2d"]
    # Match the actual input resolution and configured training batch size so this
    # check catches full-resolution Mamba/CUDA and memory issues before long runs.
    h, w = args.image_size
    x = torch.randn(args.batch_size, 3, h, w, device=device)
    for name in smoke_names:
        print(f"\n[SMOKE] {name} | input={tuple(x.shape)} | AMP={args.amp}")
        model = build_model(name, base=args.base_width).to(device)
        acpm_n = validate_acpm_count(model, name)
        print(f"ACPM modules: {acpm_n}")
        model.eval()
        with torch.no_grad(), amp.autocast(enabled=(device.type == "cuda" and args.amp), dtype=torch.float16):
            _ = model(x)  # exercise inference path at the real input resolution
        model.train()
        with amp.autocast(enabled=(device.type == "cuda" and args.amp), dtype=torch.float16):
            y = model(x)
        # Exercise the exact FP32 Dice+BCE loss used during training.
        dummy_masks = (torch.rand(args.batch_size, 1, h, w, device=device) > 0.5).float()
        criterion = DiceBCELoss(alpha=0.5)
        with amp.autocast(enabled=False):
            loss = criterion(y.float(), dummy_masks)
        if not bool(torch.isfinite(loss).all().item()):
            raise FloatingPointError(f"Non-finite smoke-test loss for {name}: {loss.detach().cpu()}")
        loss.backward()
        torch.cuda.synchronize()
        expected = (args.batch_size, 1, h, w)
        if tuple(y.shape) != expected:
            raise RuntimeError(f"Unexpected output shape for {name}: {tuple(y.shape)}; expected {expected}")
        print("Forward:", tuple(y.shape), "Loss:", round(float(loss.item()), 6),
              "Backward: OK", "Params(M):", round(count_parameters(model)/1e6, 3))
        del model, x, y, loss, dummy_masks, criterion
        torch.cuda.empty_cache()
        x = torch.randn(args.batch_size, 3, h, w, device=device)
    print("\nALL REQUESTED SMOKE TESTS PASSED")


def main():
    args = parse_args()
    if args.list_models:
        for k in ALL_MODELS:
            print(f"{k:30s} {MODEL_LABELS[k]}")
        return
    if args.smoke_test:
        smoke_test(args)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Activate the server's torch environment and check nvidia-smi.")
    device = torch.device("cuda")
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")
    model_names = resolve_model_names(args)

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    cfg = vars(args).copy()
    cfg["models_to_run"] = model_names
    cfg["seeds_parsed"] = seeds
    cfg["gpu"] = torch.cuda.get_device_name(0)
    cfg["gpu_capability"] = torch.cuda.get_device_capability(0)
    cfg["torch"] = torch.__version__
    cfg["cuda_runtime"] = torch.version.cuda
    cfg["model_forward_precision"] = "FP16 autocast for the U-Net; Mamba2 SSD branch forced to FP32"
    cfg["mamba_sequence_handling"] = "right-pad each sequence to a multiple of Mamba2 chunk_size=256, then crop to original length"
    cfg["loss_precision"] = "FP32 (BCE and Dice reductions)"
    cfg["mask_definition"] = "pearl-layer-bearing inner-shell ROI; nacre-free shell-growth region excluded"
    (output_root / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False, default=str))

    print("GPU:", cfg["gpu"], "Capability:", cfg["gpu_capability"])
    print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
    print("Models:", model_names)
    print("Seeds:", seeds, "Folds:", args.folds)
    print("NOTE: test split and CV fold split are fixed and reused across every model/training seed.")

    dataset_aug = ShellROIDataset(args.image_dir, args.mask_dir, args.image_size, augment=True)
    dataset_eval = ShellROIDataset(args.image_dir, args.mask_dir, args.image_size, augment=False)
    if len(dataset_aug) != len(dataset_eval):
        raise RuntimeError("Augmented and evaluation datasets differ in length.")
    n_total = len(dataset_eval)
    if args.expected_pairs > 0 and n_total != args.expected_pairs:
        raise RuntimeError(
            f"Expected {args.expected_pairs} matched image-mask pairs, but found {n_total}. "
            "Check --image-dir/--mask-dir and do not start training until the count is correct."
        )
    if n_total < args.folds + 2:
        raise RuntimeError(f"Too few image-mask pairs ({n_total}) for {args.folds}-fold CV.")
    print(f"Paired images: {n_total}")
    pd.DataFrame([
        {"image": img.name, "mask": mask.name}
        for img, mask in dataset_eval.pairs
    ]).to_csv(output_root / "paired_dataset_manifest.csv", index=False)

    # Fixed, independent 15% test set, shared by every model and every training seed.
    split_generator = torch.Generator().manual_seed(args.split_seed)
    permutation = torch.randperm(n_total, generator=split_generator).tolist()
    n_test = max(1, int(n_total * args.test_ratio))
    # Match the original protocol: development indices first, fixed test indices last.
    dev_idx = permutation[:-n_test]
    test_idx = permutation[-n_test:]
    (output_root / "data_split.json").write_text(json.dumps({
        "split_seed": args.split_seed, "test_indices": test_idx, "development_indices": dev_idx,
        "test_filenames": [dataset_eval.pairs[i][0].name for i in test_idx],
        "development_filenames": [dataset_eval.pairs[i][0].name for i in dev_idx],
    }, indent=2, ensure_ascii=False))
    test_loader = DataLoader(Subset(dataset_eval, test_idx), batch_size=args.eval_batch_size,
                             shuffle=False, num_workers=args.num_workers,
                             pin_memory=True, worker_init_fn=worker_init_fn,
                             persistent_workers=(args.num_workers > 0))

    all_fold_rows, all_test_rows, all_cost_rows, all_scale_rows, final_fit_rows = [], [], [], [], []
    architecture_rows = []

    # Use one fixed set of CV folds for every model and every training seed.
    # Training seeds then vary initialization/shuffling/augmentation randomness,
    # not the identities of the training and validation images.
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.fold_split_seed)
    fold_splits = []
    for fold_num, (train_rel, val_rel) in enumerate(kf.split(np.arange(len(dev_idx))), start=1):
        train_indices = [dev_idx[i] for i in train_rel]
        val_indices = [dev_idx[i] for i in val_rel]
        fold_splits.append((train_indices, val_indices))
    (output_root / "cv_splits_fixed.json").write_text(json.dumps([
        {"fold": i + 1,
         "train_indices": tr,
         "validation_indices": va,
         "train_filenames": [dataset_eval.pairs[j][0].name for j in tr],
         "validation_filenames": [dataset_eval.pairs[j][0].name for j in va]}
        for i, (tr, va) in enumerate(fold_splits)
    ], indent=2, ensure_ascii=False))

    pytorch_model_names = [name for name in model_names if name != "nnunet_2d"]
    for model_name in pytorch_model_names:
        print("\n" + "=" * 90 + f"\nMODEL: {MODEL_LABELS.get(model_name, model_name)}\n" + "=" * 90)
        # Cost profile once per model architecture, batch size 1 as required for latency/FPS.
        set_seed(args.split_seed)
        model_for_cost = build_model(model_name, base=args.base_width).to(device)
        validate_acpm_count(model_for_cost, model_name)
        cost = measure_cost(model_for_cost, device, args.image_size, runs=args.cost_runs, use_amp=args.amp)
        architecture_rows.append({
            "model": model_name,
            "model_label": MODEL_LABELS.get(model_name, model_name),
            "ACPM_modules": validate_acpm_count(model_for_cost, model_name),
            "params_M": count_parameters(model_for_cost) / 1e6,
        })
        all_cost_rows.append({"model": model_name, "model_label": MODEL_LABELS.get(model_name, model_name), **cost})
        print("Cost:", cost)
        del model_for_cost
        torch.cuda.empty_cache()

        for seed in seeds:
            seed_dir = output_root / model_name / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            fold_results = []

            # Five-fold CV: same fold indices are used for every model at this seed.
            for fold_num, (train_indices, val_indices) in enumerate(fold_splits, start=1):
                train_loader = make_loader(dataset_aug, train_indices, args.batch_size, True,
                                           args.num_workers, seed + fold_num * 1009)
                val_loader = make_loader(dataset_eval, val_indices, args.eval_batch_size, False,
                                         args.num_workers, seed)
                fold_dir = seed_dir / f"fold_{fold_num}"
                set_seed(seed + fold_num * 1009)
                model = build_model(model_name, base=args.base_width).to(device)
                print(f"\n--- {model_name} | seed={seed} | fold={fold_num}/{args.folds} | "
                      f"params={count_parameters(model)/1e6:.2f}M ---")
                result = train_fold(model_name, model, train_loader, val_loader, device, args,
                                    fold_dir, seed)
                result["fold"] = fold_num
                fold_results.append(result)
                all_fold_rows.append(result)
                del model, train_loader, val_loader
                torch.cuda.empty_cache()

            fold_df = pd.DataFrame(fold_results)
            fold_df.to_csv(seed_dir / "cv_fold_summary.csv", index=False)

            # Final epoch count is fixed from CV only (median best epoch across folds).
            best_epochs = [int(r.get("best_epoch", 0)) for r in fold_results if int(r.get("best_epoch", 0)) > 0]
            final_epochs = max(1, int(round(np.median(best_epochs)))) if best_epochs else args.epochs
            lr_schedule = derive_final_lr_schedule(seed_dir, final_epochs, args.lr)

            # Refit from scratch on all 85% development images. No test image is used
            # for checkpoint selection, early stopping, or hyperparameter tuning.
            set_seed(seed)
            final_train_loader = make_loader(dataset_aug, dev_idx, args.batch_size, True,
                                             args.num_workers, seed + 99991)
            final_model = build_model(model_name, base=args.base_width).to(device)
            print(f"\n[FINAL REFIT] {model_name} seed={seed}: all {len(dev_idx)} development images, "
                  f"{final_epochs} epochs (median best epoch from CV)")
            final_dir = seed_dir / "final_dev_fit"
            final_model, final_info = train_final_model(
                model_name, final_model, final_train_loader, device, args, final_dir,
                seed, final_epochs, lr_schedule
            )
            final_fit_rows.append({"model": model_name, "model_label": MODEL_LABELS.get(model_name, model_name), **final_info})
            del final_train_loader

            # The independent test set is evaluated only after the final refit is complete.
            per_image = save_test_eval(final_model, model_name, seed, test_loader, device,
                                       output_root, args.image_size, use_amp=args.amp)
            all_test_rows.append(per_image)
            per_image.to_csv(final_dir / "test_per_image_metrics.csv", index=False)
            scale_df_one = evaluate_scale_robustness(final_model, test_loader, device, use_amp=args.amp)
            scale_df_one.insert(0, "seed", seed)
            scale_df_one.insert(0, "model", model_name)
            all_scale_rows.append(scale_df_one)
            scale_df_one.to_csv(final_dir / "scale_robustness.csv", index=False)
            test_summary_one = per_image.drop(columns=["model", "seed", "image"]).mean(numeric_only=True).to_dict()
            (final_dir / "test_summary.json").write_text(json.dumps(test_summary_one, indent=2))
            print(f"[TEST] {model_name} seed={seed}: IoU={test_summary_one.get('iou', float('nan')):.4f}, "
                  f"Dice={test_summary_one.get('dice', float('nan')):.4f}")
            del final_model
            torch.cuda.empty_cache()

    # nnU-Net v2 is trained through its official CLI and shares the exact same
    # development/test indices and five custom CV folds as the PyTorch models.
    if "nnunet_2d" in model_names:
        for seed in seeds:
            nn_fold_rows, nn_test_df, nn_cost_row, nn_arch_row, nn_fit_row = run_nnunet_baseline(
                dataset_eval, dev_idx, test_idx, fold_splits, output_root, args, seed
            )
            all_fold_rows.extend(nn_fold_rows)
            all_test_rows.append(nn_test_df)
            all_cost_rows.append(nn_cost_row)
            architecture_rows.append(nn_arch_row)
            final_fit_rows.append(nn_fit_row)

    # Consolidated outputs.
    fold_df = pd.DataFrame(all_fold_rows)
    test_df = pd.concat(all_test_rows, ignore_index=True) if all_test_rows else pd.DataFrame()
    cost_df = pd.DataFrame(all_cost_rows)
    scale_df = pd.concat(all_scale_rows, ignore_index=True) if all_scale_rows else pd.DataFrame()
    final_fit_df = pd.DataFrame(final_fit_rows)
    fold_df.to_csv(output_root / "cv_fold_results_all_models.csv", index=False)
    test_df.to_csv(output_root / "test_per_image_all_models.csv", index=False)
    cost_df.to_csv(output_root / "model_cost_params_fps.csv", index=False)
    pd.DataFrame(architecture_rows).to_csv(output_root / "model_architecture_inventory.csv", index=False)
    scale_df.to_csv(output_root / "scale_robustness_all_models.csv", index=False)
    final_fit_df.to_csv(output_root / "final_development_fit_summary.csv", index=False)
    match_rows = []
    for _, cost_row in cost_df.iterrows():
        match_info = cost_row.get("attention_match", [])
        if isinstance(match_info, list):
            for entry in match_info:
                match_rows.append({"model": cost_row["model"], **entry})
    pd.DataFrame(match_rows).to_csv(output_root / "attention_parameter_match.csv", index=False)

    if not fold_df.empty:
        metric_cols = [c for c in fold_df.columns if c.startswith("val_")]
        # First average the five folds within each seed; then report mean +/- SD across available seeds.
        cv_seed = fold_df.groupby(["model", "model_label", "seed"], as_index=False)[metric_cols].mean()
        cv_seed.to_csv(output_root / "cv_seed_level_summary.csv", index=False)
        summary = cv_seed.groupby(["model", "model_label"])[metric_cols].agg(["mean", "std"]).reset_index()
        summary.to_csv(output_root / "cv_summary_mean_sd.csv", index=False)
    if not test_df.empty:
        test_summary = test_df.groupby(["model", "image"], as_index=False).mean(numeric_only=True)
        test_summary.to_csv(output_root / "test_per_image_mean_across_seeds.csv", index=False)
        metric_cols = ["iou", "dice", "hd95_px", "asd_px", "boundary_f1", "area_error_percent"]
        test_mean_sd = test_df.groupby(["model", "image"])[metric_cols].agg(["mean", "std"]).reset_index()
        test_mean_sd.to_csv(output_root / "test_per_image_mean_sd_across_seeds.csv", index=False)
        # Report test-set mean +/- SD across the three independently trained seeds.
        seed_test_summary = test_df.groupby(["model", "seed"])[metric_cols].mean().reset_index()
        seed_test_summary.to_csv(output_root / "test_seed_level_summary.csv", index=False)
        test_model_mean_sd = seed_test_summary.groupby("model")[metric_cols].agg(["mean", "std"]).reset_index()
        test_model_mean_sd.to_csv(output_root / "test_model_mean_sd_across_seeds.csv", index=False)
        # Bootstrap CI resamples test images after averaging predictions/metrics across seeds.
        ci_rows = []
        for model_name, group in test_summary.groupby("model"):
            for metric in metric_cols:
                mean_v, low_v, high_v = bootstrap_mean_ci(group[metric].to_numpy(), seed=2026)
                ci_rows.append({"model": model_name, "metric": metric, "mean": mean_v,
                                "bootstrap_95CI_low": low_v, "bootstrap_95CI_high": high_v,
                                "n_test_images": len(group)})
        pd.DataFrame(ci_rows).to_csv(output_root / "test_bootstrap_95ci.csv", index=False)
        paired = paired_test_vs_full(test_df)
        paired.to_csv(output_root / "paired_wilcoxon_vs_full_holm.csv", index=False)

        # Export a reproducible worst-case panel index for reviewer-requested failure cases.
        import shutil
        failure_root = output_root / "failure_cases"
        for model_name in sorted(test_df["model"].unique()):
            model_rows = test_df[test_df["model"] == model_name]
            worst = model_rows.groupby("image")["iou"].mean().sort_values().head(10)
            out_model = failure_root / model_name
            out_model.mkdir(parents=True, exist_ok=True)
            manifest = []
            for image_name in worst.index:
                candidate = model_rows[model_rows["image"] == image_name].sort_values("iou").iloc[0]
                stem = Path(image_name).stem
                seed = int(candidate["seed"])
                img_path = dataset_eval.image_dir / image_name
                mask_path = next((m for im, m in dataset_eval.pairs if im.name == image_name), None)
                pred_path = output_root / "test_predictions" / model_name / f"seed_{seed}" / f"{stem}_pred.png"
                if img_path.exists(): shutil.copy2(img_path, out_model / f"{stem}_image{img_path.suffix}")
                if mask_path and mask_path.exists(): shutil.copy2(mask_path, out_model / f"{stem}_manual_roi{mask_path.suffix}")
                if pred_path.exists(): shutil.copy2(pred_path, out_model / f"{stem}_predicted_roi.png")
                manifest.append({"image": image_name, "seed_with_lowest_iou": seed, "iou": float(candidate["iou"])})
            pd.DataFrame(manifest).to_csv(out_model / "failure_cases_manifest.csv", index=False)

    (output_root / "PP_ANALYSIS_DEFERRED.txt").write_text(
        "%PP analysis intentionally deferred until the best segmentation model is selected.\n"
    )
    print("\n" + "=" * 90)
    print("REVISION SEGMENTATION EXPERIMENTS FINISHED")
    print("Results directory:", output_root.resolve())
    print("Core outputs:")
    for f in ["cv_fold_results_all_models.csv", "cv_seed_level_summary.csv", "cv_summary_mean_sd.csv",
              "final_development_fit_summary.csv", "test_per_image_all_models.csv",
              "test_per_image_mean_across_seeds.csv", "test_per_image_mean_sd_across_seeds.csv",
              "test_seed_level_summary.csv", "test_model_mean_sd_across_seeds.csv", "test_bootstrap_95ci.csv",
              "paired_wilcoxon_vs_full_holm.csv", "model_cost_params_fps.csv",
              "attention_parameter_match.csv", "scale_robustness_all_models.csv",
              "model_architecture_inventory.csv"]:
        if (output_root / f).exists():
            print(" -", f)
    print(" - PP_ANALYSIS_DEFERRED.txt (deferred until the best model is selected)")
    print("Model matrix includes 10 core models + pretrained U-Net + DeepLabV3+ + SegFormer-B4 + nnU-Net v2 2D.")
    print("nnU-Net uses its native 2D auto-planning and five-fold ensemble; its epochs/patch size are framework-configured, not forced to the PyTorch settings.")
    print("Do not overwrite the original run directory; preserve run_config.json and data_split.json.")


if __name__ == "__main__":
    main()
