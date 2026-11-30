"""
DETR (Carion et al., 2020) — from-scratch PyTorch implementation.

구성: CNN backbone -> 1x1 conv(input_proj) -> 2D sine 위치 인코딩 -> Transformer encoder/decoder
      -> object queries(N=100) 각각에 class head(FFN) + box head(3층 MLP, sigmoid cxcywh).
손실: Hungarian matching(이분 매칭) + CE(no-object 가중치 eos_coef) + L1 + GIoU, 디코더 중간층 auxiliary loss 포함.
Transformer attention 은 nn.MultiheadAttention 없이 직접 구현했다.

원 논문과의 차이점 / 단순화:
  - backbone 은 torchvision ResNet(weights=None, 사전학습 없음)을 사용하며 BN 은 일반 BatchNorm(논문은 FrozenBN + 사전학습).
    논문처럼 학습하려면 ImageNet 사전학습 가중치와 FrozenBatchNorm 이 필요하다.
  - 기본 하이퍼파라미터는 데모용으로 축소(d_model=128, 인코더/디코더 각 2층, queries=20).
    논문: d_model=256, h=8, d_ff=2048, 6+6층, N=100, ResNet-50.
  - Hungarian 알고리즘은 scipy 없이 numpy 로 직접 구현(scipy 가 있으면 그쪽 사용).
  - 패딩 마스크(배치 내 서로 다른 이미지 크기)는 지원하지 않고 동일 크기 입력을 가정.
  - 박스 형식: 정규화된 (cx, cy, w, h), 클래스 인덱스 num_classes 가 "no object".
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# ----------------------------------------------------------------------------- box utils
def box_cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def generalized_box_iou(a, b):
    """a: (N,4), b: (M,4) xyxy -> (N,M) GIoU."""
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = area_a[:, None] + area_b[None] - inter
    iou = inter / union.clamp(min=1e-7)
    lt_c = torch.min(a[:, None, :2], b[None, :, :2])
    rb_c = torch.max(a[:, None, 2:], b[None, :, 2:])
    area_c = (rb_c - lt_c).clamp(min=0).prod(-1)
    return iou - (area_c - union) / area_c.clamp(min=1e-7)


# ----------------------------------------------------------------------------- positional encoding
class PositionEmbeddingSine2D(nn.Module):
    """x,y 각각 d_model/2 차원의 sin/cos 인코딩을 이어붙임. 출력 (B, d_model, H, W)."""

    def __init__(self, d_model=256, temperature=10000.0):
        super().__init__()
        assert d_model % 2 == 0
        self.npf, self.t = d_model // 2, temperature
        self.scale = 2 * math.pi

    def forward(self, x):
        B, _, H, W = x.shape
        y_embed = torch.arange(1, H + 1, device=x.device, dtype=torch.float32).view(1, H, 1).expand(B, H, W)
        x_embed = torch.arange(1, W + 1, device=x.device, dtype=torch.float32).view(1, 1, W).expand(B, H, W)
        y_embed = y_embed / (H + 1e-6) * self.scale
        x_embed = x_embed / (W + 1e-6) * self.scale
        dim_t = torch.arange(self.npf, device=x.device, dtype=torch.float32)
        dim_t = self.t ** (2 * (dim_t // 2) / self.npf)
        px, py = x_embed[..., None] / dim_t, y_embed[..., None] / dim_t
        px = torch.stack([px[..., 0::2].sin(), px[..., 1::2].cos()], dim=4).flatten(3)
        py = torch.stack([py[..., 0::2].sin(), py[..., 1::2].cos()], dim=4).flatten(3)
        return torch.cat([py, px], dim=3).permute(0, 3, 1, 2)


# ----------------------------------------------------------------------------- transformer
class MHA(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.h, self.dk = num_heads, d_model // num_heads
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d_model, d_model) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v):  # (B, T, D)
        B = q.size(0)
        sp = lambda x, w: w(x).view(B, -1, self.h, self.dk).transpose(1, 2)
        q, k, v = sp(q, self.wq), sp(k, self.wk), sp(v, self.wv)
        attn = self.drop(((q @ k.transpose(-2, -1)) / math.sqrt(self.dk)).softmax(-1))
        return self.wo((attn @ v).transpose(1, 2).reshape(B, -1, self.h * self.dk))


class EncoderLayer(nn.Module):
    """Post-LN. 위치 인코딩은 매 층 attention 의 q,k 에만 더한다(value 에는 더하지 않음)."""

    def __init__(self, d, h, ff, dropout):
        super().__init__()
        self.attn = MHA(d, h, dropout)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.n1, self.n2, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(dropout)

    def forward(self, x, pos):
        qk = x + pos
        x = self.n1(x + self.drop(self.attn(qk, qk, x)))
        return self.n2(x + self.drop(self.ffn(x)))


class DecoderLayer(nn.Module):
    """self-attn(queries 끼리, causal mask 없음 = 병렬 디코딩) -> cross-attn(memory) -> FFN."""

    def __init__(self, d, h, ff, dropout):
        super().__init__()
        self.self_attn, self.cross_attn = MHA(d, h, dropout), MHA(d, h, dropout)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.n1, self.n2, self.n3, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(dropout)

    def forward(self, tgt, memory, pos, query_pos):
        q = tgt + query_pos
        tgt = self.n1(tgt + self.drop(self.self_attn(q, q, tgt)))
        tgt = self.n2(tgt + self.drop(self.cross_attn(tgt + query_pos, memory + pos, memory)))
        return self.n3(tgt + self.drop(self.ffn(tgt)))


class Transformer(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_enc=6, num_dec=6, dim_ff=2048, dropout=0.1):
        super().__init__()
        self.enc = nn.ModuleList(EncoderLayer(d_model, nhead, dim_ff, dropout) for _ in range(num_enc))
        self.dec = nn.ModuleList(DecoderLayer(d_model, nhead, dim_ff, dropout) for _ in range(num_dec))
        self.dec_norm = nn.LayerNorm(d_model)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, pos, query_embed):
        """src,pos: (B,D,H,W); query_embed: (Nq,D) -> hs: (L,B,Nq,D) (모든 디코더 층 출력, aux loss 용)"""
        B = src.size(0)
        src, pos = src.flatten(2).transpose(1, 2), pos.flatten(2).transpose(1, 2)  # (B,HW,D)
        query_pos = query_embed.unsqueeze(0).expand(B, -1, -1)
        for layer in self.enc:
            src = layer(src, pos)
        tgt, outs = torch.zeros_like(query_pos), []  # 디코더 입력은 0, query_pos 가 매 층 q,k 에 더해짐
        for layer in self.dec:
            tgt = layer(tgt, src, pos, query_pos)
            outs.append(self.dec_norm(tgt))
        return torch.stack(outs)


# ----------------------------------------------------------------------------- DETR
class MLP(nn.Module):
    def __init__(self, i, h, o, n):
        super().__init__()
        dims = [i] + [h] * (n - 1)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:] + [o]))

    def forward(self, x):
        for j, l in enumerate(self.layers):
            x = F.relu(l(x)) if j < len(self.layers) - 1 else l(x)
        return x


class DETR(nn.Module):
    def __init__(self, num_classes=91, num_queries=100, d_model=256, nhead=8, num_enc=6, num_dec=6,
                 dim_ff=2048, dropout=0.1, backbone="resnet50"):
        super().__init__()
        resnet = getattr(torchvision.models, backbone)(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # stride 32 feature map
        c = resnet.fc.in_features
        self.input_proj = nn.Conv2d(c, d_model, 1)
        self.pos_enc = PositionEmbeddingSine2D(d_model)
        self.transformer = Transformer(d_model, nhead, num_enc, num_dec, dim_ff, dropout)
        self.query_embed = nn.Embedding(num_queries, d_model)  # 학습되는 object queries(위치 인코딩 역할)
        self.class_embed = nn.Linear(d_model, num_classes + 1)  # +1: no object
        self.bbox_embed = MLP(d_model, d_model, 4, 3)

    def forward(self, images):
        """images: (B,3,H,W) -> dict(pred_logits (B,Nq,C+1), pred_boxes (B,Nq,4), aux_outputs list)"""
        feat = self.input_proj(self.backbone(images))
        hs = self.transformer(feat, self.pos_enc(feat), self.query_embed.weight)  # (L,B,Nq,D)
        logits, boxes = self.class_embed(hs), self.bbox_embed(hs).sigmoid()
        return {"pred_logits": logits[-1], "pred_boxes": boxes[-1],
                "aux_outputs": [{"pred_logits": a, "pred_boxes": b} for a, b in zip(logits[:-1], boxes[:-1])]}


# ----------------------------------------------------------------------------- matching & loss
def linear_sum_assignment(cost):
    """(n,m) 비용행렬(n<=m)의 최소비용 할당. scipy 가 있으면 사용, 없으면 O(n^2 m) Hungarian(최단 증가경로)."""
    try:
        from scipy.optimize import linear_sum_assignment as lsa
        return lsa(cost)
    except ImportError:
        pass
    cost = np.asarray(cost, dtype=np.float64)
    transposed = cost.shape[0] > cost.shape[1]
    if transposed:
        cost = cost.T
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, dtype=int), np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = np.full(m + 1, np.inf), np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], np.inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
    rows, cols = [], []
    for j in range(1, m + 1):
        if p[j]:
            rows.append(p[j] - 1); cols.append(j - 1)
    rows, cols = np.array(rows), np.array(cols)
    if transposed:
        rows, cols = cols, rows
    order = np.argsort(rows)
    return rows[order], cols[order]


@torch.no_grad()
def hungarian_match(outputs, targets, w_class=1.0, w_bbox=5.0, w_giou=2.0):
    """이미지별 (pred_idx, tgt_idx) 리스트. 비용 = -w_c·p(class) + w_b·L1 + w_g·(-GIoU)."""
    B, Nq = outputs["pred_logits"].shape[:2]
    prob = outputs["pred_logits"].flatten(0, 1).softmax(-1)
    boxes = outputs["pred_boxes"].flatten(0, 1)
    ids = torch.cat([t["labels"] for t in targets])
    tb = torch.cat([t["boxes"] for t in targets])
    if len(ids) == 0:
        return [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)) for _ in targets]
    cost = (-w_class * prob[:, ids] + w_bbox * torch.cdist(boxes, tb, p=1)
            - w_giou * generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(tb)))
    cost = cost.view(B, Nq, -1).cpu()
    sizes = [len(t["boxes"]) for t in targets]
    out = []
    for i, c in enumerate(cost.split(sizes, -1)):
        r, col = linear_sum_assignment(c[i].numpy().T)  # 행=타깃, 열=예측 (n<=m)
        out.append((torch.as_tensor(col, dtype=torch.long), torch.as_tensor(r, dtype=torch.long)))
    return out


class SetCriterion(nn.Module):
    """L_total = λ_cls·CE + λ_L1·L1 + λ_giou·GIoU (매칭된 쌍) + 모든 디코더 중간층 aux loss. 박스 손실은 타깃 수로 정규화."""

    def __init__(self, num_classes, eos_coef=0.1, w_class=1.0, w_bbox=5.0, w_giou=2.0):
        super().__init__()
        self.nc, self.w = num_classes, (w_class, w_bbox, w_giou)
        weight = torch.ones(num_classes + 1)
        weight[-1] = eos_coef  # no-object 클래스 가중치 낮춤(클래스 불균형 보정)
        self.register_buffer("empty_weight", weight)

    def single(self, out, targets):
        idx = hungarian_match(out, targets, *self.w)
        logits = out["pred_logits"]
        target_cls = torch.full(logits.shape[:2], self.nc, dtype=torch.long, device=logits.device)
        src_b, tgt_b = [], []
        for i, (pi, ti) in enumerate(idx):
            target_cls[i, pi] = targets[i]["labels"][ti]
            src_b.append(out["pred_boxes"][i, pi]); tgt_b.append(targets[i]["boxes"][ti])
        src_b, tgt_b = torch.cat(src_b), torch.cat(tgt_b)
        n = max(len(tgt_b), 1)
        l_cls = F.cross_entropy(logits.transpose(1, 2), target_cls, self.empty_weight)
        l_l1 = F.l1_loss(src_b, tgt_b, reduction="sum") / n
        l_giou = (1 - torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src_b), box_cxcywh_to_xyxy(tgt_b)))).sum() / n \
            if len(tgt_b) else src_b.sum() * 0
        return {"loss_ce": l_cls, "loss_bbox": l_l1, "loss_giou": l_giou}

    def forward(self, outputs, targets):
        losses = self.single(outputs, targets)
        for i, aux in enumerate(outputs.get("aux_outputs", [])):
            losses.update({f"{k}_{i}": v for k, v in self.single(aux, targets).items()})
        total = sum(v * (self.w[0] if "ce" in k else self.w[1] if "bbox" in k else self.w[2]) for k, v in losses.items())
        return total, losses


if __name__ == "__main__":
    torch.manual_seed(0)
    model = DETR(num_classes=5, num_queries=20, d_model=128, nhead=4, num_enc=2, num_dec=2, dim_ff=256,
                 backbone="resnet18").eval()
    x = torch.randn(2, 3, 256, 320)
    with torch.no_grad():
        out = model(x)
    print(f"input {tuple(x.shape)} -> pred_logits {tuple(out['pred_logits'].shape)}, "
          f"pred_boxes {tuple(out['pred_boxes'].shape)}, aux layers {len(out['aux_outputs'])}")
    assert out["pred_logits"].shape == (2, 20, 6) and out["pred_boxes"].shape == (2, 20, 4)

    # Hungarian 검증: 직접 구현이 brute force 최적해와 같은 비용을 내는지
    import itertools
    c = np.random.RandomState(0).rand(3, 6)
    r, col = linear_sum_assignment(c)
    best = min(sum(c[i, p[i]] for i in range(3)) for p in itertools.permutations(range(6), 3))
    print(f"hungarian cost {c[r, col].sum():.4f} vs brute-force {best:.4f}")
    assert abs(c[r, col].sum() - best) < 1e-9

    # 손실 계산 (더미 타깃)
    targets = [{"labels": torch.tensor([1, 3]), "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.4], [0.2, 0.7, 0.1, 0.2]])},
               {"labels": torch.tensor([2]), "boxes": torch.tensor([[0.6, 0.4, 0.5, 0.5]])}]
    total, parts = SetCriterion(num_classes=5)(out, targets)
    print(f"total loss {total.item():.4f}", {k: round(v.item(), 3) for k, v in parts.items() if "_" not in k[-2:]})

    full = DETR()
    print(f"DETR-R50 params: {sum(p.numel() for p in full.parameters())/1e6:.1f}M (논문 약 41M)")
