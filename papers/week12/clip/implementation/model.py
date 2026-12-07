"""
CLIP (Radford et al., ICML 2021) — from-scratch PyTorch implementation.

구성:
  - 이미지 인코더: ViT (패치 임베딩 + [CLS] + 위치 임베딩 + ln_pre + Transformer + ln_post + 선형 투영)
  - 텍스트 인코더: causal-mask Transformer. [EOT] 토큰 위치의 출력을 ln_final + 선형 투영
  - 두 임베딩을 L2 정규화 후 코사인 유사도 x 학습 가능한 temperature(logit_scale) -> 대칭 InfoNCE 손실

원 논문과의 차이점 / 단순화:
  - 기본 하이퍼파라미터는 데모용으로 작게 설정 (논문의 ViT-B/32 구성은 clip_vit_b32 헬퍼 참고).
  - 이미지 인코더로 ResNet 변형(ModifiedResNet)은 구현하지 않고 ViT 만 구현.
  - BPE 토크나이저(49,152 vocab)는 구현하지 않음. 입력은 이미 토큰화된 정수 id 텐서이며,
    EOT 토큰은 "시퀀스에서 가장 큰 id"라는 원 구현 관례를 따라 argmax 로 찾는다.
  - 활성화는 논문 구현의 QuickGELU(x*sigmoid(1.702x)) 대신 옵션(quick_gelu=True)으로 제공, 기본은 nn.GELU.
  - 분산 학습 시 전 GPU 에서 임베딩을 gather 하여 거대한 배치를 만드는 부분은 생략(단일 프로세스 배치 내 대조).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class ResidualBlock(nn.Module):
    """Pre-LN Transformer 블록. attn_mask 가 주어지면 (텍스트용) causal attention."""

    def __init__(self, dim, heads, quick_gelu=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        act = QuickGELU() if quick_gelu else nn.GELU()
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), act, nn.Linear(dim * 4, dim))

    def forward(self, x, attn_mask=None):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False, attn_mask=attn_mask)[0]
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    def __init__(self, dim, layers, heads, quick_gelu=False):
        super().__init__()
        self.blocks = nn.ModuleList([ResidualBlock(dim, heads, quick_gelu) for _ in range(layers)])

    def forward(self, x, attn_mask=None):
        for b in self.blocks:
            x = b(x, attn_mask)
        return x


class VisionEncoder(nn.Module):
    def __init__(self, img_size=224, patch_size=32, width=768, layers=12, heads=12, embed_dim=512, quick_gelu=False):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, patch_size, patch_size, bias=False)  # 패치 임베딩
        n = (img_size // patch_size) ** 2
        scale = width ** -0.5
        self.cls = nn.Parameter(scale * torch.randn(width))
        self.pos = nn.Parameter(scale * torch.randn(n + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = Transformer(width, layers, heads, quick_gelu)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, embed_dim))

    def forward(self, x):
        x = self.conv1(x).flatten(2).transpose(1, 2)                     # (B,N,W)
        cls = self.cls.expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos
        x = self.transformer(self.ln_pre(x))
        return self.ln_post(x[:, 0]) @ self.proj                          # (B,embed_dim)


class TextEncoder(nn.Module):
    def __init__(self, vocab_size=49408, context_length=77, width=512, layers=12, heads=8, embed_dim=512,
                 quick_gelu=False):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, width)
        self.pos = nn.Parameter(0.01 * torch.randn(context_length, width))
        self.transformer = Transformer(width, layers, heads, quick_gelu)
        self.ln_final = nn.LayerNorm(width)
        self.proj = nn.Parameter(width ** -0.5 * torch.randn(width, embed_dim))
        # causal mask: 상삼각(미래 토큰)을 -inf
        mask = torch.full((context_length, context_length), float("-inf")).triu(1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, tokens):
        L = tokens.shape[1]
        x = self.token_emb(tokens) + self.pos[:L]
        x = self.transformer(x, self.mask[:L, :L])
        x = self.ln_final(x)
        eot = tokens.argmax(dim=-1)                                       # EOT = 가장 큰 id
        return x[torch.arange(x.shape[0]), eot] @ self.proj               # (B,embed_dim)


class CLIP(nn.Module):
    def __init__(self, embed_dim=512, img_size=224, patch_size=32, vision_width=768, vision_layers=12,
                 vision_heads=12, vocab_size=49408, context_length=77, text_width=512, text_layers=12,
                 text_heads=8, quick_gelu=False):
        super().__init__()
        self.visual = VisionEncoder(img_size, patch_size, vision_width, vision_layers, vision_heads, embed_dim,
                                    quick_gelu)
        self.text = TextEncoder(vocab_size, context_length, text_width, text_layers, text_heads, embed_dim,
                                quick_gelu)
        # temperature τ 의 역수를 log 공간에서 학습. 초기값 τ=0.07 -> logit_scale = log(1/0.07)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def encode_image(self, images):
        return F.normalize(self.visual(images), dim=-1)

    def encode_text(self, tokens):
        return F.normalize(self.text(tokens), dim=-1)

    def forward(self, images, tokens):
        """returns logits_per_image (B,B), logits_per_text (B,B)"""
        img = self.encode_image(images)
        txt = self.encode_text(tokens)
        scale = self.logit_scale.exp().clamp(max=100.0)                   # 논문: τ 하한 0.01
        logits_per_image = scale * img @ txt.t()
        return logits_per_image, logits_per_image.t()


def clip_loss(logits_per_image, logits_per_text):
    """대칭 InfoNCE: 대각선(i,i)이 positive, 나머지는 배치 내 negative."""
    labels = torch.arange(logits_per_image.shape[0], device=logits_per_image.device)
    return (F.cross_entropy(logits_per_image, labels) + F.cross_entropy(logits_per_text, labels)) / 2


@torch.no_grad()
def zero_shot_classify(model, images, class_token_ids):
    """class_token_ids: (K, L) — 'a photo of a {class}.' 를 토큰화한 것. 반환: (B,K) 확률."""
    img = model.encode_image(images)
    txt = model.encode_text(class_token_ids)
    return (model.logit_scale.exp() * img @ txt.t()).softmax(dim=-1)


def clip_vit_b32():
    return CLIP(embed_dim=512, img_size=224, patch_size=32, vision_width=768, vision_layers=12, vision_heads=12,
                text_width=512, text_layers=12, text_heads=8, quick_gelu=True)


if __name__ == "__main__":
    # 작은 구성으로 shape 확인
    model = CLIP(embed_dim=64, img_size=64, patch_size=16, vision_width=128, vision_layers=2, vision_heads=4,
                 vocab_size=1000, context_length=16, text_width=96, text_layers=2, text_heads=4)
    B = 4
    images = torch.randn(B, 3, 64, 64)
    tokens = torch.randint(1, 998, (B, 16))
    tokens[torch.arange(B), torch.randint(5, 15, (B,))] = 999        # EOT(최대 id)
    li, lt = model(images, tokens)
    print("logits_per_image:", li.shape)   # torch.Size([4, 4])
    print("logits_per_text:", lt.shape)    # torch.Size([4, 4])
    print("loss:", clip_loss(li, lt).item(), "(초기 기대값 약 ln(4)=%.3f 이상)" % math.log(B))
    print("image emb:", model.encode_image(images).shape, " text emb:", model.encode_text(tokens).shape)
    print("zero-shot probs:", zero_shot_classify(model, images, tokens).shape)
    big = clip_vit_b32()
    print("ViT-B/32 params (M):", round(sum(p.numel() for p in big.parameters()) / 1e6, 1))
