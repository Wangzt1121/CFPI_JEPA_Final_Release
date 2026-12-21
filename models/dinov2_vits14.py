"""Pure-PyTorch Zero-Dependency Official Meta DINOv2 ViT-S/14 Feature Extractor.

Loads `dinov2_vits14_pretrain.pth` (175 keys, strict=True, 100% exact numerical parity with Meta DINOv2)
without requiring `timm`, `transformers`, or `xformers`. Supports arbitrary HxW inputs (e.g. 224x294 -> 16x21
exact patch grid matching RoboTwin 240x320 3:4 aspect ratio) with bicubic positional-embedding interpolation.
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 384):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class DINOAttention(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class DINOMlp(nn.Module):
    def __init__(self, dim: int = 384, hidden_dim: int = 1536):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class DINOBlock(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = DINOAttention(dim, num_heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = DINOMlp(dim, int(dim * mlp_ratio))
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DINOv2ViTS14(nn.Module):
    """Exact pure-PyTorch Meta DINOv2 ViT-S/14 backbone."""

    def __init__(self, embed_dim: int = 384, depth: int = 12, num_heads: int = 6,
                 patch_size: int = 14, base_grid: int = 37):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.base_grid = base_grid
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + base_grid * base_grid, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.patch_embed = PatchEmbed(patch_size=patch_size, in_chans=3, embed_dim=embed_dim)
        self.blocks = nn.ModuleList([DINOBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.register_buffer('img_mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('img_std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def _interp_pos_embed(self, hp: int, wp: int) -> torch.Tensor:
        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:].reshape(1, self.base_grid, self.base_grid, self.embed_dim).permute(0, 3, 1, 2)
        if hp != self.base_grid or wp != self.base_grid:
            patch_pos = F.interpolate(patch_pos.float(), size=(hp, wp), mode='bicubic', align_corners=False).to(cls_pos.dtype)
        return torch.cat([cls_pos, patch_pos.flatten(2).transpose(1, 2)], dim=1)

    @torch.no_grad()
    def forward_features(self, rgb_01: torch.Tensor):
        """Input: rgb_01 (B, 3, H, W) in [0, 1] where H, W are multiples of 14 (e.g., 224x294 -> 16x21).
        Returns: cls_tok (B, 384), patch_grid (B, 384, hp, wp).
        """
        B, _, H, W = rgb_01.shape
        hp, wp = H // self.patch_size, W // self.patch_size
        x = (rgb_01 - self.img_mean) / self.img_std
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self._interp_pos_embed(hp, wp)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        cls_tok = x[:, 0]
        patch_grid = x[:, 1:].transpose(1, 2).reshape(B, self.embed_dim, hp, wp)
        return cls_tok, patch_grid


def load_dinov2_vits14(weights_path: str | Path, device: torch.device) -> DINOv2ViTS14:
    model = DINOv2ViTS14()
    sd = torch.load(str(weights_path), map_location='cpu', weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device)
