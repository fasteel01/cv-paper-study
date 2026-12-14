"""
DINO (Caron et al., 2021) — from-scratch PyTorch implementation.

구성:
  - ViT 백본([CLS] 출력, 위치 임베딩 보간으로 글로벌/로컬 크롭의 서로 다른 해상도 지원)
  - DINOHead: 3층 MLP -> 병목 -> L2 정규화 -> weight-norm 선형층(K 프로토타입)
  - DINO: 학생/교사 (교사는 학생의 EMA, gradient 없음)
  - DINOLoss: 교사 centering + sharpening, 교사 글로벌 뷰 vs 학생의 다른 모든 뷰의 cross-entropy

원 논문과의 차이점(현대적 단순화):
  - 기본값은 CIFAR-10용 소형 ViT(patch 4)와 출력 차원 K=4096 (논문: ViT-S/B, K=65536)
  - weight-norm 마지막 층은 F.normalize로 직접 구현(g=1 고정, 논문의 norm_last_layer=True와 동일)
  - 위치 임베딩은 학습형 + bicubic 보간 (논문과 동일 방식), 드롭패스/마지막 층 freeze 등은 생략
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.h = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=192, depth=6, num_heads=6):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.grid = img_size // patch_size
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.grid**2, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def interpolate_pos_encoding(self, h, w):
        """입력 크기가 학습 해상도와 다를 때 위치 임베딩을 bicubic 보간."""
        gh, gw = h // self.patch_size, w // self.patch_size
        if gh == self.grid and gw == self.grid:
            return self.pos_embed
        cls_pos, patch_pos = self.pos_embed[:, :1], self.pos_embed[:, 1:]
        patch_pos = patch_pos.reshape(1, self.grid, self.grid, -1).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(gh, gw), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, gh * gw, -1)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, x):
        B, _, H, W = x.shape
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        x = x + self.interpolate_pos_encoding(H, W)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 0]  # [CLS]


class DINOHead(nn.Module):
    def __init__(self, in_dim, out_dim=4096, hidden_dim=1024, bottleneck_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        # weight-norm 마지막 층: 프로토타입 벡터 V (g = 1 고정)
        self.last_weight = nn.Parameter(torch.empty(out_dim, bottleneck_dim))
        nn.init.trunc_normal_(self.last_weight, std=0.02)

    def forward(self, x):
        x = F.normalize(self.mlp(x), dim=-1)  # L2 정규화
        return x @ F.normalize(self.last_weight, dim=-1).t()  # (B, K) 코사인 유사도 (logit)


class DINOBranch(nn.Module):
    def __init__(self, backbone_kwargs, out_dim):
        super().__init__()
        self.backbone = ViT(**backbone_kwargs)
        self.head = DINOHead(self.backbone.embed_dim, out_dim)

    def forward(self, crops):
        """crops: 해상도별 텐서 리스트. 같은 해상도끼리 묶어 한 번에 forward."""
        outs = [self.backbone(c) for c in crops]
        return self.head(torch.cat(outs, dim=0))


class DINO(nn.Module):
    def __init__(self, out_dim=4096, **backbone_kwargs):
        super().__init__()
        self.student = DINOBranch(backbone_kwargs, out_dim)
        self.teacher = DINOBranch(backbone_kwargs, out_dim)
        self.teacher.load_state_dict(self.student.state_dict())
        for p in self.teacher.parameters():
            p.requires_grad = False  # stop-gradient

    @torch.no_grad()
    def update_teacher(self, momentum: float):
        for ps, pt in zip(self.student.parameters(), self.teacher.parameters()):
            pt.mul_(momentum).add_(ps.detach(), alpha=1 - momentum)

    def forward(self, global_crops, local_crops):
        """global_crops: 텐서 (2B,...) 순서=[view1 배치, view2 배치]; local_crops: 텐서 리스트."""
        with torch.no_grad():
            t_out = self.teacher([global_crops])
        s_in = [global_crops] + list(local_crops)
        s_out = self.student(s_in)
        return s_out, t_out


class DINOLoss(nn.Module):
    def __init__(self, out_dim, n_global=2, n_crops=10, student_temp=0.1, center_momentum=0.9):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.n_global = n_global
        self.n_crops = n_crops
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, student_out, teacher_out, teacher_temp: float):
        # student_out: (n_crops*B, K), 순서 [global1, global2, local...]; teacher_out: (2B, K)
        s = (student_out / self.student_temp).chunk(self.n_crops)
        t = F.softmax((teacher_out - self.center) / teacher_temp, dim=-1).detach().chunk(self.n_global)
        total, n_terms = 0.0, 0
        for iq, q in enumerate(t):
            for v in range(self.n_crops):
                if v == iq:
                    continue  # 같은 뷰끼리는 제외
                total = total + torch.sum(-q * F.log_softmax(s[v], dim=-1), dim=-1).mean()
                n_terms += 1
        self.update_center(teacher_out)
        return total / n_terms

    @torch.no_grad()
    def update_center(self, teacher_out):
        batch_center = teacher_out.mean(dim=0, keepdim=True)
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)


def cosine_schedule(base, final, step, total_steps):
    return final + 0.5 * (base - final) * (1 + math.cos(math.pi * step / total_steps))


if __name__ == "__main__":
    K, B, n_local = 4096, 4, 6
    model = DINO(out_dim=K, img_size=32, patch_size=4)
    criterion = DINOLoss(K, n_global=2, n_crops=2 + n_local)

    global_crops = torch.randn(2 * B, 3, 32, 32)  # [view1(B), view2(B)]
    local_crops = [torch.randn(n_local * B, 3, 16, 16)]  # 16x16 로컬 크롭들
    s_out, t_out = model(global_crops, local_crops)
    print("student out:", tuple(s_out.shape), "(2B + n_local*B, K)")
    print("teacher out:", tuple(t_out.shape), "(2B, K)")

    loss = criterion(s_out, t_out, teacher_temp=0.04)
    loss.backward()
    model.update_teacher(0.996)
    print("loss        :", loss.item())
    print("center shape:", tuple(criterion.center.shape))
    print("params(M)   :", sum(p.numel() for p in model.student.parameters()) / 1e6)
