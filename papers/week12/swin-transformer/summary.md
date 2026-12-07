# Week 12-1. Swin Transformer

**Swin Transformer: Hierarchical Vision Transformer using Shifted Windows**
Ze Liu, Yutong Lin, Yue Cao, et al. (Microsoft Research Asia) — *ICCV*, 2021 (Marr Prize)
원문: [`paper_link.md`](./paper_link.md) 참고

## 1. 배경 및 문제의식

ViT(Week 11)는 이미지를 16×16 패치로 쪼개 Transformer에 넣어 분류에서 CNN에 필적하는 성능을 냈지만, 범용 비전 백본으로 쓰기에는 한계가 있었다.

- **단일 스케일, 낮은 해상도**: ViT는 patch 크기 16 고정, 모든 층에서 같은 해상도의 토큰을 유지한다. 탐지·분할 같은 dense prediction은 FPN(Week 7)처럼 **다중 스케일 feature map**이 필요하다.
- **전역 self-attention의 2차 복잡도**: 토큰 수 N에 대해 O(N²). 고해상도 입력(탐지·분할은 800×1333 등)에서는 비현실적이다.
- **시각 신호의 특성**: 같은 개체라도 이미지 속 스케일이 크게 다르고, 픽셀 해상도는 텍스트 토큰보다 훨씬 높다. CNN의 계층 구조·지역성(locality) 같은 귀납적 편향이 여전히 유용하다.

→ 목표: **CNN처럼 계층적(hierarchical)이고 선형 복잡도를 가지면서 Transformer의 표현력을 가진 범용 백본**.

## 2. 핵심 아이디어

1. **계층적 구조**: 작은 패치(4×4)에서 시작해 층이 깊어질수록 인접 패치를 병합(Patch Merging)하여 해상도 1/4 → 1/8 → 1/16 → 1/32 의 feature map을 만든다. ResNet 등과 동일한 해상도 피라미드라 FPN, Mask R-CNN, UPerNet 등에 그대로 꽂을 수 있다.
2. **Window-based Self-Attention (W-MSA)**: feature map을 겹치지 않는 M×M 윈도우(기본 M=7)로 나누고 **윈도우 내부에서만** attention을 계산. 이미지 크기에 대해 선형 복잡도.
3. **Shifted Window (SW-MSA)**: 연속된 두 블록에서 윈도우 분할 위치를 (⌊M/2⌋, ⌊M/2⌋)만큼 이동시켜, 윈도우 간 연결(cross-window connection)을 만든다. 윈도우 attention의 한계(윈도우 간 정보 단절)를 추가 비용 거의 없이 해소.
4. **효율적 배치 계산**: 이동 후 생기는 불규칙한 윈도우는 **cyclic shift + attention mask**로 윈도우 수를 늘리지 않고 처리.
5. **Relative Position Bias**: 절대 위치 임베딩 대신 attention logit에 상대 위치 bias B를 더한다(ablation에서 더 좋음).

## 3. 아키텍처/방법

### 3.1 전체 구조 (Swin-T 기준, 입력 224×224×3)

| Stage | 해상도 | 연산 | 출력 채널 | Swin-T 블록 수 |
|---|---|---|---|---|
| Patch Partition + Linear Embedding | 56×56 (H/4) | 4×4 패치 → C 차원 | C = 96 | - |
| Stage 1 | 56×56 | Swin Block × 2 | 96 | 2 |
| Stage 2 | 28×28 | Patch Merging + Swin Block | 192 | 2 |
| Stage 3 | 14×14 | Patch Merging + Swin Block | 384 | 6 |
| Stage 4 | 7×7 | Patch Merging + Swin Block | 768 | 2 |
| Head | - | LN → Global Avg Pool → Linear | 1000 | - |

변형(논문 Table): 

| 모델 | C | 블록 수 (stage별) | 헤드 수 | 파라미터(약) |
|---|---|---|---|---|
| Swin-T | 96 | 2, 2, 6, 2 | 3, 6, 12, 24 | 29M |
| Swin-S | 96 | 2, 2, 18, 2 | 3, 6, 12, 24 | 50M |
| Swin-B | 128 | 2, 2, 18, 2 | 4, 8, 16, 32 | 88M |
| Swin-L | 192 | 2, 2, 18, 2 | 6, 12, 24, 48 | 197M |

Swin-T는 ResNet-50, Swin-S는 ResNet-101 정도의 복잡도를 겨냥했다. head당 차원은 32, MLP ratio는 4.

### 3.2 Patch Merging
2×2 인접 패치의 feature를 채널 방향으로 concat(4C) 한 뒤 Linear(4C → 2C). 해상도는 1/2, 채널은 2배가 되어 CNN의 pooling+채널 증가와 같은 역할을 한다.

### 3.3 Swin Transformer Block
연속된 두 블록이 한 쌍이다(Pre-LN):

```
ẑˡ   = W-MSA(LN(zˡ⁻¹)) + zˡ⁻¹
zˡ   = MLP(LN(ẑˡ)) + ẑˡ
ẑˡ⁺¹ = SW-MSA(LN(zˡ)) + zˡ
zˡ⁺¹ = MLP(LN(ẑˡ⁺¹)) + ẑˡ⁺¹
```

### 3.4 복잡도
h×w 패치, 채널 C, 윈도우 크기 M일 때:

- 전역 MSA: Ω(MSA) = 4hwC² + 2(hw)²C
- 윈도우 W-MSA: Ω(W-MSA) = 4hwC² + 2M²hwC

전역은 hw에 2차, 윈도우는 M이 고정이면 **선형**.

### 3.5 Shifted Window와 효율적 계산
- 이동된 구성은 윈도우 수가 ⌈h/M⌉×⌈w/M⌉ 에서 (⌈h/M⌉+1)×(⌈w/M⌉+1)로 늘고 일부는 M×M보다 작아진다.
- 해법: feature map을 좌상단 방향으로 **cyclic shift**(`torch.roll`) → 일반 윈도우 분할 → 한 윈도우 안에 원래 인접하지 않던 영역이 섞이면 **mask**(다른 영역 쌍에 −100을 더해 softmax에서 제거) → 계산 후 역 shift. 윈도우 수가 그대로라 W-MSA와 같은 비용.

### 3.6 Relative Position Bias

Attention(Q, K, V) = SoftMax(QKᵀ/√d + B) V

- Q, K, V ∈ ℝ^{M²×d}, B ∈ ℝ^{M²×M²}.
- 각 축의 상대 좌표 범위가 [−M+1, M−1]이므로 학습 파라미터는 작은 테이블 B̂ ∈ ℝ^{(2M−1)×(2M−1)} (head별) 이며, B는 여기서 인덱싱으로 구성한다.
- 사전학습 후 윈도우 크기를 바꾸어 파인튜닝할 때는 bicubic 보간으로 테이블을 확장 가능.

## 4. 실험 결과 요약

수치는 논문 보고값 기준 "약"이다.

| 태스크 | 설정 | 결과 |
|---|---|---|
| ImageNet-1K 분류 | Swin-T (224², 29M) | top-1 약 81.3% (DeiT-S 79.8%, ResNet-50 계열 대비 우세) |
| ImageNet-1K 분류 | Swin-B (224²) | 약 83.5% |
| ImageNet-1K (22K 사전학습 후) | Swin-L (384²) | 약 87.3% |
| COCO 탐지 | Cascade Mask R-CNN + Swin-L (test-dev) | box AP 약 58.7, mask AP 약 51.1 (당시 SOTA, 이전 대비 +2.7 box AP) |
| ADE20K 분할 | UperNet + Swin-L | val mIoU 약 53.5 (이전 SOTA 대비 +3.2) |

Ablation(요지):
- Shifted window는 non-shifted 대비 ImageNet top-1, COCO AP, ADE20K mIoU 모두 향상.
- Relative position bias가 절대 위치 임베딩, 위치 정보 없음보다 우수(특히 dense prediction).
- Cyclic shift는 padding 방식 대비 동등한 정확도에 더 빠른 처리.
- Swin의 shifted window는 슬라이딩 윈도우 방식 대비 훨씬 낮은 지연시간(latency)으로 비슷한 정확도.

## 5. 의의(앞뒤 논문과의 연결)

- **ViT(Week 11)의 한계 보완**: 전역 attention + 단일 스케일 → 지역 윈도우 + 계층 구조. "Transformer 도 CNN 처럼 피라미드를 가질 수 있다"를 보여 ViT를 범용 백본으로 격상.
- **FPN / Mask R-CNN / U-Net 계열과의 호환**: 다중 스케일 feature를 제공하므로 기존 탐지·분할 프레임워크의 ResNet 자리를 그대로 대체. 이후 Swin은 거의 모든 dense prediction 벤치마크의 표준 백본이 되었다.
- **CNN 귀납 편향의 재도입**: locality, 계층성, 번역 등변성을 구조적으로 다시 가져온 점에서 ConvNeXt(2022) 같은 "현대화된 CNN"과의 논쟁으로 이어짐.
- **다음 논문(CLIP)**: Swin 같은 강력한 이미지 인코더는 CLIP 계열의 이미지 타워로도, MAE/DINO 같은 자기지도학습 사전학습의 대상으로도 쓰인다. Swin V2, SimMIM 등 후속 연구도 풍부.

## 6. 구현 노트

`implementation/model.py` 에서 다음을 직접 구현했다.

- `window_partition` / `window_reverse`: (B,H,W,C) ↔ (B·nW, M, M, C) reshape/permute.
- `WindowAttention`: qkv 선형 투영, relative position bias 테이블 `(2M−1)² × heads` 와 정수 인덱스 buffer, 선택적 mask 합산.
- `SwinBlock`: shift 블록에서는 `torch.roll` + 영역 번호 기반 attention mask 생성(−100) → 윈도우 attention → 역 roll. Pre-LN과 stochastic depth(DropPath) 적용.
- `PatchMerging`: 2×2 concat → LN → Linear(4C→2C, bias 없음).
- `SwinTransformer`: 4×4 Conv 패치 임베딩, stage별 블록 스택, GAP 분류 헤드. `swin_tiny/small/base` 제공(Swin-T 약 28M 파라미터 확인).
- 단순화: 해상도가 윈도우의 배수가 아닐 때의 패딩 미구현(assert), 윈도우가 feature map 전체와 같아지면(Swin-T의 stage 4, 7×7) shift를 자동으로 끈다(공식 구현과 동일한 관례).
- `train.py`는 CIFAR-10(32×32)용 작은 Swin(patch 2, window 4)을 AdamW + OneCycle + label smoothing으로 학습한다. 정확도 재현이 아닌 파이프라인 확인용.
