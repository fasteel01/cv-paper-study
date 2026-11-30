# Week 11. ViT (Vision Transformer)

**An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale**
Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, 외 — *ICLR*, 2021 (arXiv 2020)
원문: [`paper_link.md`](./paper_link.md) 참고

## 1. 배경 및 문제의식

NLP에서는 Transformer(지난주 논문)가 대규모 사전학습 + 파인튜닝 패러다임으로 표준이 되었다. 반면 비전에서는
여전히 CNN(ResNet 계열)이 지배적이었다. 이전 시도들은 다음과 같았다.

- CNN에 self-attention을 **섞는** 방식(Non-local, DETR 등) 또는 CNN을 **대체**하되 픽셀 단위 attention의 O(N²) 비용 때문에
  국소 영역 attention·sparse attention 등 특수한 구조를 쓰는 방식 — 이론상 효율적이나 하드웨어에서 확장이 어려움.
- 표준 Transformer를 이미지에 **거의 수정 없이** 적용해 대규모로 확장한 사례는 없었다.

ViT의 질문: *"이미지를 패치 시퀀스로 바꿔 순수 Transformer 인코더에 넣으면, 충분히 큰 데이터에서 CNN과 겨룰 수 있는가?"*

## 2. 핵심 아이디어

1. **이미지 → 패치 토큰**: 이미지를 P×P 패치로 자르고 평탄화 후 선형 투영하여 "단어"처럼 취급. (16×16 패치 → 제목의 "16x16 words")
2. **표준 Transformer 인코더 그대로 사용**: 비전 특화 귀납 편향(지역성, 병진 등변성)을 거의 넣지 않음.
3. **[class] 토큰**: BERT처럼 학습 가능한 토큰을 앞에 붙이고, 그 최종 출력을 분류에 사용.
4. **학습형 1D 위치 임베딩**: 2D 구조를 명시하지 않고 학습으로 위치 관계를 터득(논문 실험에서 2D-aware 변형은 큰 이득 없음).
5. **규모가 귀납 편향을 이긴다**: ImageNet-1k 같은 중간 규모에서는 ResNet보다 못하지만, ImageNet-21k / JFT-300M 같은 대규모 사전학습에서는 능가하며 학습 계산량도 더 적다.

## 3. 아키텍처/방법

### 입력 처리

이미지 $x\in\mathbb{R}^{H\times W\times C}$ → 패치 $x_p\in\mathbb{R}^{N\times(P^2\cdot C)}$, $N=HW/P^2$.

$$z_0=[x_{\text{class}};\,x_p^1E;\,x_p^2E;\dots;x_p^NE]+E_{pos},\quad E\in\mathbb{R}^{(P^2C)\times D},\ E_{pos}\in\mathbb{R}^{(N+1)\times D}$$

### 인코더 (L개 블록, Pre-LN)

$$z'_\ell=\mathrm{MSA}(\mathrm{LN}(z_{\ell-1}))+z_{\ell-1},\qquad z_\ell=\mathrm{MLP}(\mathrm{LN}(z'_\ell))+z'_\ell$$

$$y=\mathrm{LN}(z_L^0)$$

- MLP: Linear(D→4D) – GELU – Linear(4D→D) (두 층).
- 패치 임베딩은 사실상 `kernel=stride=P`인 Conv2d와 동일.

### 모델 변형

| 모델 | 레이어 L | hidden D | MLP 크기 | 헤드 | 파라미터 |
|---|---|---|---|---|---|
| ViT-Base | 12 | 768 | 3072 | 12 | 약 86M |
| ViT-Large | 24 | 1024 | 4096 | 16 | 약 307M |
| ViT-Huge | 32 | 1280 | 5120 | 16 | 약 632M |

표기: ViT-B/16 = Base 모델, 패치 16. 패치가 작을수록 토큰 수(224 입력 시 16→196, 14→256)가 늘어 계산량 증가.

### 파인튜닝과 해상도

사전학습 헤드를 제거하고 0으로 초기화한 D×K 선형층을 붙임. 더 높은 해상도(예: 384)로 파인튜닝하면 시퀀스 길이가 달라지므로
사전학습된 위치 임베딩을 **2D 보간**하여 사용(패치 크기는 유지).

## 4. 실험 결과 요약

- **사전학습 데이터 규모 효과**: ImageNet-1k(약 130만) 만으로 학습하면 ViT-Large가 ViT-Base보다 나쁘고 ResNet(BiT)에 뒤짐 → 데이터가 적으면 귀납 편향 부족이 치명적.
  ImageNet-21k(약 1400만), JFT-300M(약 3억)으로 갈수록 ViT가 BiT를 따라잡고 능가.
- **JFT-300M 사전학습 ViT-H/14**: ImageNet 약 88%대 top-1, CIFAR-100·VTAB 등 다수 벤치마크에서 당시 SOTA급, 이때 사전학습 계산량은 BiT-L보다 몇 배 적게 사용(논문 보고).
- **분석**: 초기 층에서 일부 헤드는 이미 전역 attention을 수행(CNN과 달리 처음부터 큰 수용영역). 학습된 패치 임베딩 필터는 저차원 기저처럼 보이고, 위치 임베딩은 거리가 가까운 패치끼리 유사하며 행/열 구조를 스스로 학습.
- 자기지도(마스크 패치 예측) 사전학습 예비 실험이 있었고 지도 학습보다는 뒤처졌음 → 후속 MAE/DINO(13주차)의 동기.

## 5. 의의 (앞뒤 논문과의 연결)

- **← Transformer(10주차)**: 인코더 블록을 거의 그대로 가져옴. "토큰이 단어냐 패치냐"만 다름.
- **← CNN 계열(1~4주차)**: 지역성·계층 구조 같은 귀납 편향 없이도 데이터와 규모로 극복 가능함을 보임. 단, 소규모 데이터에서는 CNN이 여전히 유리 → DeiT 등 증강/증류 기반 후속 연구.
- **→ DETR(11주차 2번째)**: CNN 백본 + Transformer. **→ Swin(12주차)**: 계층적 구조·윈도우 attention으로 ViT의 O(N²)와 단일 해상도 한계를 보완. **→ CLIP/MAE/DINO**: ViT를 백본으로 한 대규모/자기지도 학습.

## 6. 구현 노트

`implementation/model.py`: `PatchEmbed`(Conv2d stride=P), 직접 구현한 multi-head self-attention, Pre-LN 블록, cls 토큰, 학습형 위치 임베딩,
위치 임베딩 보간(해상도 변경)을 구현. `nn.MultiheadAttention`은 사용하지 않음.
`implementation/train.py`: CIFAR-10(32×32, 패치 4)에서 작은 ViT를 학습. 데이터가 작아 CNN보다 정확도가 낮은 것이 정상이며(논문의 핵심 관찰),
RandomCrop/Flip 증강과 AdamW + warmup/cosine 스케줄로 안정화.
