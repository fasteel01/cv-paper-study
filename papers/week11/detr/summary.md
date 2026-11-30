# Week 11. DETR (DEtection TRansformer)

**End-to-End Object Detection with Transformers**
Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov, Sergey Zagoruyko — *ECCV*, 2020
원문: [`paper_link.md`](./paper_link.md) 참고

## 1. 배경 및 문제의식

Faster R-CNN, SSD, RetinaNet 같은 기존 탐지기는 사실상 **집합(set) 예측 문제를 간접적으로** 푼다.

- 수많은 앵커/제안(proposal)을 만들어 클래스·박스를 회귀하고, 중복 예측은 **NMS(Non-Maximum Suppression)** 같은 후처리로 제거.
- 앵커 크기·비율, positive/negative 할당 규칙(IoU 임계값), NMS 임계값 등 **사람이 설계한 사전지식(hand-crafted component)** 이 많고 성능이 이에 민감.
- 파이프라인이 end-to-end 가 아님.

DETR의 관점: 탐지는 "이미지 → 객체 집합" 이므로, **집합 예측을 직접** 하자. 중복 없이 고유한 예측을 내도록
이분 매칭 기반 손실로 학습하면 앵커도 NMS도 필요 없다.

## 2. 핵심 아이디어

1. **Set prediction + 이분 매칭 손실**: 고정 개수 N(=100)의 예측 집합과 정답 집합 사이를 Hungarian 알고리즘으로 1:1 매칭 후 손실 계산. 예측 순서에 불변이며, 1:1 매칭이므로 중복 예측이 불이익을 받아 NMS 불필요.
2. **Transformer encoder-decoder**: 인코더가 CNN 특징 맵 위치들 간 전역 self-attention 으로 객체를 분리하고, 디코더가 N개의 **object query** 로 객체를 병렬(비자기회귀)로 디코딩.
3. **Object queries**: 디코더 입력으로 쓰이는 N개의 학습된 위치 임베딩. 각 query 는 "이미지에서 어떤 객체 하나를 찾는 슬롯" 처럼 동작(학습 후 슬롯마다 선호하는 영역/크기가 생김).
4. **Auxiliary decoding loss**: 모든 디코더 층 뒤에 같은 헤드(FFN)와 매칭 손실을 붙여 학습 안정화.
5. 단순한 구조: 몇십 줄의 추론 코드로 구현 가능(논문 부록), 파놉틱 분할로 쉽게 확장.

## 3. 아키텍처/방법

### 전체 파이프라인

| 단계 | 내용 |
|---|---|
| Backbone | CNN(ResNet-50/101), 입력 3×H₀×W₀ → C=2048, H=H₀/32, W=W₀/32 특징 맵 |
| Input projection | 1×1 conv 로 C→d (d=256) |
| Positional encoding | 2D 사인/코사인 (x,y 각각 d/2 차원), 인코더 **각 층 attention 의 q,k 에 더함** |
| Encoder | 6층, 특징 맵을 HW×d 시퀀스로 펼쳐 self-attention (multi-head h=8, FFN 2048) |
| Decoder | 6층, N=100 object queries. self-attn(queries 간) + cross-attn(인코더 출력). 병렬 디코딩(마스크 없음) |
| Prediction heads | 각 query → 클래스 FFN(선형, C+1 = "no object" ∅ 포함), 박스 FFN(3층 MLP, 정규화된 (cx,cy,w,h), sigmoid) |

주의: 박스를 **직접(상대좌표로) 회귀**하며, 앵커 offset 이 아님. 객체 수보다 N을 크게 잡고 남는 query 는 ∅ 로 예측.

### 이분 매칭

예측 $\hat{y}=\{\hat{y}_i\}_{i=1}^N$, 정답 $y$(∅ 로 N 까지 패딩)에 대해 최적 순열:

$$\hat{\sigma}=\arg\min_{\sigma\in\mathfrak{S}_N}\sum_{i=1}^N \mathcal{L}_{match}(y_i,\hat{y}_{\sigma(i)}),\quad
\mathcal{L}_{match}=-\mathbb{1}_{\{c_i\neq\varnothing\}}\hat{p}_{\sigma(i)}(c_i)+\mathbb{1}_{\{c_i\neq\varnothing\}}\mathcal{L}_{box}(b_i,\hat{b}_{\sigma(i)})$$

Hungarian 알고리즘으로 효율적으로 계산. (매칭에서는 log-prob 대신 확률 $\hat p$ 를 사용 — 박스 항과 스케일을 맞추기 위함.)

### Hungarian 손실

$$\mathcal{L}_{Hungarian}=\sum_{i=1}^N\Big[-\log\hat{p}_{\hat\sigma(i)}(c_i)+\mathbb{1}_{\{c_i\neq\varnothing\}}\mathcal{L}_{box}(b_i,\hat{b}_{\hat\sigma(i)})\Big]$$

$$\mathcal{L}_{box}=\lambda_{iou}\,\mathcal{L}_{giou}(b_i,\hat b_{\sigma(i)})+\lambda_{L1}\|b_i-\hat b_{\sigma(i)}\|_1$$

- GIoU 는 스케일 불변이라, L1 만 쓸 때 큰 박스와 작은 박스의 손실 스케일 차이를 보완.
- 계수: λ_L1=5, λ_giou=2, 클래스 CE 는 1. **no-object 클래스의 CE 가중치를 0.1 로 낮춤**(클래스 불균형 보정, 매칭 비용에는 영향 없음).
- 손실은 배치 내 객체 수로 정규화.

### 학습 설정 (논문)

AdamW, transformer lr 1e-4 / backbone lr 1e-5, weight decay 1e-4, gradient clipping 0.1, dropout 0.1, 스케일 증강 + 랜덤 크롭,
COCO 에서 기본 **300 epoch**(긴 스케줄 500 epoch). 백본은 ImageNet 사전학습, BatchNorm 은 고정(Frozen BN).

## 4. 실험 결과 요약

- **COCO val**: DETR-R50 은 AP 약 42, DETR-R101 은 약 43.5 로 비슷한 크기·FLOPs 의 **Faster R-CNN(강화된 학습 스케줄 버전)과 대등**.
- **큰 객체에서 우세, 작은 객체에서 열세**: AP_L 은 Faster R-CNN 을 상회하나 AP_S 는 낮음(전역 attention 의 이점 vs 저해상도 단일 스케일 특징 맵의 한계). 이후 Deformable DETR 이 다중 스케일 + 희소 attention 으로 보완.
- **학습이 매우 느림**: 수렴에 수백 epoch 필요(Faster R-CNN 의 약 10배 이상). 이분 매칭의 불안정성 + attention 이 균일한 분포에서 희소한 위치로 수렴하기 어려움이 원인으로 지적됨(후속: Deformable DETR, DN-DETR, DINO 등).
- **Ablation**: 인코더 층 수가 많을수록 AP 상승(인코더가 객체 분리 담당). 디코더 층마다 AP 가 오르고 마지막 층에서 중복이 줄어 NMS 필요성이 사라짐(첫 층 출력에서는 NMS 가 도움).
- **분석**: 디코더 attention 은 객체의 끝부분(extremities, 팔다리 등)에 집중하는 경향. 각 object query 는 특정 영역·박스 크기에 특화.
- **확장**: 마스크 헤드를 붙여 파놉틱 분할에서 좋은 성능을 보임.

## 5. 의의 (앞뒤 논문과의 연결)

- **← R-CNN 계열 / SSD / RetinaNet(5~8주차)**: 앵커·NMS·할당 규칙 등 수작업 구성 요소를 없애고 탐지를 집합 예측으로 재정의. 기존 계열의 정리 + 대안 제시.
- **← Transformer(10주차)**: 인코더-디코더 구조 그대로 사용하되 디코더를 비자기회귀·병렬로, 디코더 입력을 학습형 query 로 변경.
- **↔ ViT(11주차)**: DETR 은 CNN 백본 + Transformer 의 하이브리드, ViT 는 CNN 없이 순수 Transformer. 이후 ViT/Swin 백본이 DETR 계열 탐지기에 흔히 쓰임.
- **→ 후속**: Deformable DETR(수렴 속도·작은 객체), Mask2Former(분할 통합), DINO-DETR 등 현재 탐지 SOTA 의 기반. 12주차 Swin 도 탐지 백본으로 평가됨.

## 6. 구현 노트

`implementation/model.py`:
- `PositionEmbeddingSine2D`, 직접 구현한 `MHA`, Post-LN 인코더/디코더 층(위치 인코딩을 q,k 에만 더함), 디코더 입력 0 + query_pos, 층별 출력 반환(aux loss).
- `linear_sum_assignment`: scipy 가 있으면 사용하고 없으면 직접 구현한 Hungarian(brute-force 와 비용 일치를 `__main__` 에서 검증).
- `SetCriterion`: 매칭 → CE(eos_coef=0.1) + L1 + GIoU, 디코더 중간층 aux loss 포함.
- 단순화: 사전학습/FrozenBN 미사용, 패딩 마스크 미지원, 데모용 소형 설정(자세한 사항은 모듈 docstring).

`implementation/train.py`: COCO 대신 더미 데이터에서 매칭·loss 와 optimizer step(backbone 은 낮은 lr, grad clip 0.1)을 시연.
