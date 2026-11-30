"""
Vision Transformer (Dosovitskiy et al., 2020) — from-scratch PyTorch implementation.

구성: PatchEmbed(Conv stride=P) -> [cls] + 학습형 위치 임베딩 -> Pre-LN Transformer 인코더 x L -> LN -> 분류 헤드.
nn.MultiheadAttention 을 쓰지 않고 self-attention 을 직접 구현했다.

원 논문과의 차이점 / 단순화:
  - 기본 하이퍼파라미터는 데모용으로 작게 설정(ViT-Tiny 유사). 논문 구성은 vit_base/large/huge 헬퍼 참고.
  - 논문의 pre-logits(MLP + tanh) 층은 생략하고 LN 후 단일 Linear 헤드만 사용 (현대 구현 관례).
  - 헤드는 0 초기화 대신 작은 분산의 truncated normal 로 초기화 (파인튜닝 시 0 초기화 가능: zero_init_head=True).
  - 해상도 변경 시 위치 임베딩 2D bicubic 보간을 `resize_pos_embed` 로 제공.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """(B,C,H,W) -> (B,N,D). 패치 평탄화+선형투영 == kernel=stride=P 인 Conv2d."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, dim=768):
        super().__init__()
        assert img_size % patch_size == 0
        self.grid = img_size // patch_size
        self.num_patches = self.grid ** 2
        self.proj = nn.Conv2d(in_chans, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.h, self.d = num_heads, dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * self.d ** -0.5  # (B,h,N,N)
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj_drop(self.proj(out))


class MLP(nn.Module):
    def __init__(self, dim, hidden, drop=0.0):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(F.gelu(self.fc1(x)))))


class Block(nn.Module):
    """z' = z + MSA(LN(z)); z'' = z' + MLP(LN(z'))"""

    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads, drop, drop)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, dim=192,
                 depth=12, num_heads=3, mlp_ratio=4.0, drop=0.0, zero_init_head=False):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, dim)
        n = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.pos_drop = nn.Dropout(drop)
        self.blocks = nn.Sequential(*[Block(dim, num_heads, mlp_ratio, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)
        if zero_init_head:
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward_features(self, x):
        x = self.patch_embed(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = self.pos_drop(torch.cat([cls, x], dim=1) + self.pos_embed)
        return self.norm(self.blocks(x))

    def forward(self, x):
        """x: (B,C,H,W) -> logits (B,num_classes); cls 토큰의 최종 출력을 분류에 사용"""
        return self.head(self.forward_features(x)[:, 0])

    def resize_pos_embed(self, new_img_size):
        """해상도 변경(파인튜닝) 시 위치 임베딩을 2D bicubic 보간. 패치 크기는 유지."""
        p = self.patch_embed.proj.kernel_size[0]
        new_g, old_g = new_img_size // p, self.patch_embed.grid
        cls_pe, grid_pe = self.pos_embed[:, :1], self.pos_embed[:, 1:]
        grid_pe = grid_pe.reshape(1, old_g, old_g, -1).permute(0, 3, 1, 2)
        grid_pe = F.interpolate(grid_pe, size=(new_g, new_g), mode="bicubic", align_corners=False)
        grid_pe = grid_pe.permute(0, 2, 3, 1).reshape(1, new_g * new_g, -1)
        self.pos_embed = nn.Parameter(torch.cat([cls_pe, grid_pe], dim=1))
        self.patch_embed.grid, self.patch_embed.num_patches = new_g, new_g * new_g


def vit_base_16(**kw):  return ViT(patch_size=16, dim=768, depth=12, num_heads=12, **kw)
def vit_large_16(**kw): return ViT(patch_size=16, dim=1024, depth=24, num_heads=16, **kw)
def vit_huge_14(**kw):  return ViT(patch_size=14, dim=1280, depth=32, num_heads=16, **kw)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = ViT(img_size=224, patch_size=16, num_classes=1000).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    print(f"ViT-Tiny-like: input {tuple(x.shape)} -> logits {tuple(out.shape)}")
    assert out.shape == (2, 1000)

    # 해상도 변경: 224 -> 384 (토큰 196 -> 576)
    model.resize_pos_embed(384)
    with torch.no_grad():
        out = model(torch.randn(1, 3, 384, 384))
    print(f"resized to 384: logits {tuple(out.shape)}, pos_embed {tuple(model.pos_embed.shape)}")
    assert model.pos_embed.shape == (1, 577, 192)

    b = vit_base_16()
    print(f"ViT-B/16 params: {sum(p.numel() for p in b.parameters())/1e6:.1f}M (논문 약 86M)")
