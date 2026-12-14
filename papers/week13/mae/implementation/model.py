"""
MAE (He et al., 2021) — from-scratch PyTorch implementation.

구성: 패치 임베딩 -> 랜덤 마스킹(셔플 트릭) -> ViT 인코더(보이는 패치만)
      -> 마스크 토큰 삽입 + 역셔플 -> 경량 디코더 -> 패치 픽셀 예측 -> 마스크된 패치에서만 MSE.

원 논문과의 차이점(현대적 단순화):
  - 기본 하이퍼파라미터는 CIFAR-10(32x32, patch 4)용 소형 설정 (논문: 224x224, patch 16, ViT-B/L/H)
  - 인코더/디코더 모두 고정 2D sin-cos 위치 임베딩 사용 (논문과 동일 방식)
  - Attention/MLP/Block은 pre-norm 구조를 직접 구현 (nn.MultiheadAttention 미사용)
  - 가중치 초기화는 trunc_normal(0.02) 중심의 간단한 버전
"""

import numpy as np
import torch
import torch.nn as nn


def get_1d_sincos(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    omega = np.arange(embed_dim // 2, dtype=np.float64) / (embed_dim / 2.0)
    omega = 1.0 / 10000**omega
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool = True) -> torch.Tensor:
    """(grid*grid (+1), embed_dim) 고정 2D sin-cos 위치 임베딩. 절반은 h, 절반은 w."""
    assert embed_dim % 4 == 0
    gh = np.arange(grid_size, dtype=np.float64)
    gw = np.arange(grid_size, dtype=np.float64)
    grid = np.meshgrid(gw, gh)  # w 먼저
    emb_w = get_1d_sincos(embed_dim // 2, grid[0])
    emb_h = get_1d_sincos(embed_dim // 2, grid[1])
    pos = np.concatenate([emb_h, emb_w], axis=1)
    if cls_token:
        pos = np.concatenate([np.zeros([1, embed_dim]), pos], axis=0)
    return torch.from_numpy(pos).float().unsqueeze(0)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.h = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MAE(nn.Module):
    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        decoder_embed_dim: int = 128,
        decoder_depth: int = 2,
        decoder_num_heads: int = 4,
        mlp_ratio: float = 4.0,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.grid = img_size // patch_size
        self.num_patches = self.grid**2
        self.norm_pix_loss = norm_pix_loss

        # ---- Encoder ----
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_buffer("pos_embed", get_2d_sincos_pos_embed(embed_dim, self.grid, True))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        # ---- Decoder ----
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.register_buffer("decoder_pos_embed", get_2d_sincos_pos_embed(decoder_embed_dim, self.grid, True))
        self.decoder_blocks = nn.ModuleList(
            [Block(decoder_embed_dim, decoder_num_heads, mlp_ratio) for _ in range(decoder_depth)]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim, eps=1e-6)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * in_chans)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        w = self.patch_embed.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))

    # ---- 패치 유틸 ----
    def patchify(self, imgs):
        """(N,C,H,W) -> (N, L, p*p*C)"""
        p, g = self.patch_size, self.grid
        N, C = imgs.shape[0], imgs.shape[1]
        x = imgs.reshape(N, C, g, p, g, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(N, g * g, p * p * C)

    def unpatchify(self, x):
        p, g = self.patch_size, self.grid
        N = x.shape[0]
        x = x.reshape(N, g, g, p, p, self.in_chans)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(N, self.in_chans, g * p, g * p)

    # ---- 마스킹 ----
    def random_masking(self, x, mask_ratio: float):
        """x: (N, L, D). 패치별 랜덤 노이즈로 셔플 후 앞 len_keep개만 유지."""
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
        mask = torch.ones(N, L, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, 1, ids_restore)  # 1 = 마스크됨, 0 = 유지(원래 순서)
        return x_masked, mask, ids_restore

    def forward_encoder(self, imgs, mask_ratio: float = 0.75):
        x = self.patch_embed(imgs).flatten(2).transpose(1, 2)  # (N, L, D)
        x = x + self.pos_embed[:, 1:, :]
        if mask_ratio > 0:
            x, mask, ids_restore = self.random_masking(x, mask_ratio)
        else:
            mask = torch.zeros(x.shape[:2], device=x.device)
            ids_restore = torch.arange(x.shape[1], device=x.device).unsqueeze(0).expand(x.shape[0], -1)
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x), mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        x = self.decoder_embed(x)
        N, _, D = x.shape
        n_mask = ids_restore.shape[1] + 1 - x.shape[1]
        mask_tokens = self.mask_token.expand(N, n_mask, -1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # cls 제외 후 마스크 토큰 추가
        x_ = torch.gather(x_, 1, ids_restore.unsqueeze(-1).expand(-1, -1, D))  # 역셔플
        x = torch.cat([x[:, :1, :], x_], dim=1)
        x = x + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_pred(self.decoder_norm(x))
        return x[:, 1:, :]  # cls 제거

    def forward_loss(self, imgs, pred, mask):
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1e-6) ** 0.5
        loss = ((pred - target) ** 2).mean(dim=-1)  # (N, L) 패치별 MSE
        return (loss * mask).sum() / mask.sum()  # 마스크된 패치에서만 평균

    def forward(self, imgs, mask_ratio: float = 0.75):
        latent, mask, ids_restore = self.forward_encoder(imgs, mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)
        loss = self.forward_loss(imgs, pred, mask)
        return loss, pred, mask

    @torch.no_grad()
    def extract_features(self, imgs):
        """다운스트림용: 마스킹 없이 전체 패치 인코딩 후 평균 풀링."""
        latent, _, _ = self.forward_encoder(imgs, mask_ratio=0.0)
        return latent[:, 1:].mean(dim=1)


if __name__ == "__main__":
    model = MAE()
    x = torch.randn(4, 3, 32, 32)
    loss, pred, mask = model(x, mask_ratio=0.75)
    print("input      :", tuple(x.shape))
    print("pred       :", tuple(pred.shape), "(N, num_patches, p*p*3)")
    print("mask       :", tuple(mask.shape), "masked ratio =", mask.mean().item())
    print("loss       :", loss.item())
    print("recon img  :", tuple(model.unpatchify(pred).shape))
    print("features   :", tuple(model.extract_features(x).shape))
    print("params(M)  :", sum(p.numel() for p in model.parameters()) / 1e6)
