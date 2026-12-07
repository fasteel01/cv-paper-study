"""
Swin Transformer (Liu et al., ICCV 2021) — from-scratch PyTorch implementation.

구성: Patch Partition(4x4) + Linear Embedding -> [Swin Block x N -> Patch Merging] x 4 stage -> LN -> GAP -> Linear.
Swin Block = (S)W-MSA + MLP, Pre-LN, residual. 짝수 블록은 W-MSA, 홀수 블록은 SW-MSA(shift = window/2).
Window attention 에는 relative position bias 를 더하고, shifted window 에는 attention mask 를 적용한다.

원 논문과의 차이점 / 단순화:
  - 기본값은 데모용 작은 구성(swin_tiny 헬퍼는 논문의 Swin-T: C=96, depths=(2,2,6,2), heads=(3,6,12,24), window=7).
  - 입력 해상도가 window*32 의 배수가 아닐 때의 패딩 처리는 생략 (assert 로 검사).
  - Stochastic depth 는 선형 증가 스케줄로 간단히 구현. 사전학습 가중치 호환용 세부 사항은 고려하지 않음.
  - 분류 전용(dense prediction 용 multi-scale feature 출력은 forward_features(return_stages=True)로만 제공).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x, ws):
    """(B,H,W,C) -> (B*nW, ws, ws, C)"""
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws, ws, C)


def window_reverse(w, ws, H, W):
    """(B*nW, ws, ws, C) -> (B,H,W,C)"""
    B = w.shape[0] // ((H // ws) * (W // ws))
    x = w.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, -1)


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty(x.shape[0], *([1] * (x.dim() - 1))).bernoulli_(keep)
        return x * mask / keep


class WindowAttention(nn.Module):
    """윈도우 내부 multi-head self-attention + relative position bias.
    Attention(Q,K,V) = softmax(QK^T/sqrt(d) + B) V"""

    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.ws, self.h = window_size, num_heads
        self.scale = (dim // num_heads) ** -0.5
        # 상대 좌표 범위 (-(ws-1) ~ ws-1) 각 축 -> (2ws-1)^2 개의 학습 가능한 bias (head 별)
        self.rel_bias_table = nn.Parameter(torch.zeros((2 * window_size - 1) ** 2, num_heads))
        nn.init.trunc_normal_(self.rel_bias_table, std=0.02)

        coords = torch.stack(torch.meshgrid(torch.arange(window_size), torch.arange(window_size), indexing="ij"))
        coords = coords.flatten(1)                                   # (2, ws*ws)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0)  # (N,N,2)
        rel = rel + (window_size - 1)                                # 0 이상으로 shift
        index = rel[..., 0] * (2 * window_size - 1) + rel[..., 1]    # (N,N)
        self.register_buffer("rel_index", index, persistent=False)

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        # x: (B*nW, N, C), mask: (nW, N, N) 또는 None
        Bw, N, C = x.shape
        q, k, v = self.qkv(x).reshape(Bw, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        attn = (q * self.scale) @ k.transpose(-2, -1)                # (Bw,h,N,N)
        bias = self.rel_bias_table[self.rel_index.view(-1)].view(N, N, -1).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(Bw // nW, nW, self.h, N, N) + mask[None, :, None]
            attn = attn.view(Bw, self.h, N, N)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(Bw, N, C)
        return self.proj(out)


class SwinBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, shift=False, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        self.ws = window_size
        self.shift = window_size // 2 if shift else 0
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))

    def _build_mask(self, H, W, shift, device):
        """cyclic shift 후 서로 다른 원래 영역이 섞인 윈도우에서, 다른 영역 간 attention 을 -100 으로 차단."""
        img = torch.zeros(1, H, W, 1, device=device)
        slices = (slice(0, -self.ws), slice(-self.ws, -shift), slice(-shift, None))
        cnt = 0
        for hs in slices:
            for wsl in slices:
                img[:, hs, wsl, :] = cnt
                cnt += 1
        mw = window_partition(img, self.ws).view(-1, self.ws * self.ws)   # (nW, N)
        diff = mw[:, None, :] - mw[:, :, None]
        return diff.masked_fill(diff != 0, -100.0).masked_fill(diff == 0, 0.0)

    def forward(self, x, H, W):
        # x: (B, H*W, C)
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)
        mask = None
        # 윈도우가 해상도 전체와 같으면(마지막 stage 등) shift 가 무의미하므로 비활성화
        shift = 0 if min(H, W) <= self.ws else self.shift
        if shift > 0:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
            mask = self._build_mask(H, W, shift, x.device)
        win = window_partition(x, self.ws).view(-1, self.ws * self.ws, C)
        win = self.attn(win, mask).view(-1, self.ws, self.ws, C)
        x = window_reverse(win, self.ws, H, W)
        if shift > 0:
            x = torch.roll(x, shifts=(shift, shift), dims=(1, 2))
        x = shortcut + self.drop_path(x.reshape(B, L, C))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchMerging(nn.Module):
    """2x2 인접 패치를 concat(4C) -> LN -> Linear(4C -> 2C). 해상도 1/2, 채널 2배."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x, H, W):
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], dim=-1)
        x = self.reduction(self.norm(x.view(B, -1, 4 * C)))
        return x, H // 2, W // 2


class SwinTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000, embed_dim=96,
                 depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24), window_size=7,
                 mlp_ratio=4.0, drop_path_rate=0.1):
        super().__init__()
        n = len(depths)
        res = img_size // patch_size
        assert res % (2 ** (n - 1)) == 0 and (res // 2 ** (n - 1)) % window_size == 0, \
            "마지막 stage 해상도가 window_size 의 배수여야 함 (패딩 미구현)"
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, patch_size, patch_size)  # 4x4 패치 분할 + 선형 임베딩
        self.embed_norm = nn.LayerNorm(embed_dim)
        dpr = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.stages, self.merges = nn.ModuleList(), nn.ModuleList()
        k, dim = 0, embed_dim
        for i, (d, h) in enumerate(zip(depths, num_heads)):
            self.stages.append(nn.ModuleList([
                SwinBlock(dim, h, window_size, shift=(j % 2 == 1), mlp_ratio=mlp_ratio, drop_path=dpr[k + j])
                for j in range(d)]))
            k += d
            if i < n - 1:
                self.merges.append(PatchMerging(dim))
                dim *= 2
        self.num_features = dim
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward_features(self, x, return_stages=False):
        x = self.patch_embed(x)
        B, C, H, W = x.shape
        x = self.embed_norm(x.flatten(2).transpose(1, 2))
        outs = []
        for i, blocks in enumerate(self.stages):
            for blk in blocks:
                x = blk(x, H, W)
            outs.append(x.transpose(1, 2).reshape(B, -1, H, W))
            if i < len(self.merges):
                x, H, W = self.merges[i](x, H, W)
        return outs if return_stages else self.norm(x)

    def forward(self, x):
        x = self.forward_features(x)
        return self.head(x.mean(dim=1))


def swin_tiny(**kw):
    return SwinTransformer(embed_dim=96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24), **kw)


def swin_small(**kw):
    return SwinTransformer(embed_dim=96, depths=(2, 2, 18, 2), num_heads=(3, 6, 12, 24), **kw)


def swin_base(**kw):
    return SwinTransformer(embed_dim=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32), **kw)


if __name__ == "__main__":
    model = swin_tiny(num_classes=1000)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print("output shape:", out.shape)  # torch.Size([2, 1000])
    print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6)
    for i, f in enumerate(model.forward_features(x, return_stages=True)):
        print(f"stage{i + 1} feature:", tuple(f.shape))
    # 작은 구성 (CIFAR 32x32 용): patch 2 -> 16x16 -> 8 -> 4 -> 2, window 2
    small = SwinTransformer(img_size=32, patch_size=2, num_classes=10, embed_dim=48, depths=(2, 2, 2),
                            num_heads=(3, 6, 12), window_size=4)
    print("small output:", small(torch.randn(2, 3, 32, 32)).shape)
