# Week 13. DINO

**Emerging Properties in Self-Supervised Vision Transformers**
Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr Bojanowski, Armand Joulin — *ICCV*, 2021
원문: [`paper_link.md`](./paper_link.md) 참고

## 1. 배경 및 문제의식

- ViT(Week 11)는 대규모 지도 사전학습에서 강력하지만, 자기지도 학습으로 ViT를 학습하면 CNN 대비 어떤 **고유한 성질**이 나타나는지는 불분명했다.
- 당시 자기지도 학습의 흐름: 대조학습(SimCLR, MoCo: negative 샘플 필요), BYOL(negative 없이 predictor + EMA 타깃), SwAV(클러스터 할당) 등.
- 논문의 질문: "자기지도 학습이 ViT에게 지도학습으로는 보이지 않는 특성을 주는가?"
- 관찰: 자기지도 ViT의 마지막 층 self-attention 맵에 **객체의 의미적 분할(semantic segmentation) 정보가 명시적으로 드러난다**. 또한 특징이 라벨 없이도 **k-NN 분류기로 매우 잘 동작**한다.
- 이를 위해 단순한 프레임워크 **DINO** (self-**DI**stillation with **NO** labels)를 제안: 라벨 없는 지식 증류 + EMA 교사.

## 2. 핵심 아이디어

1. **라벨 없는 self-distillation**: 학생(student) 네트워크가 교사(teacher) 네트워크의 출력 분포를 따라가도록 학습. 교사는 별도 사전학습 모델이 아니라 **학생의 지수이동평균(EMA)** 으로 만든다 (모멘텀 인코더).
2. **멀티크롭(multi-crop)**: 한 이미지에서 큰 글로벌 크롭 2개(224², 원본의 큰 영역)와 작은 로컬 크롭 여러 개(96², 작은 영역)를 만든다.
   - 교사는 **글로벌 크롭만**, 학생은 **모든 크롭**을 입력.
   - "local-to-global" 대응을 학습시켜 부분으로부터 전체를 추론하게 한다.
3. **collapse 방지는 centering + sharpening**
   - **Centering**: 교사 출력에서 배치 평균(EMA로 유지하는 center $c$)을 빼 → 한 차원이 지배하는 collapse 방지(그러나 균등 분포로 가는 경향).
   - **Sharpening**: 교사 softmax에 낮은 온도를 사용 → 균등 collapse 방지(그러나 한 차원 지배 경향).
   - 두 효과가 서로 상쇄되어 안정적 학습. 추가 negative/predictor/대규모 배치 불필요.
4. **stop-gradient**: 교사 쪽에는 기울기를 흘리지 않고, EMA로만 갱신.

## 3. 아키텍처/방법

### 3.1 구성

- 백본 $f$: ViT-S/16, ViT-S/8, ViT-B/16, ViT-B/8 또는 ResNet-50. (ViT는 [CLS] 토큰 출력 사용)
- 투영 헤드 $h$: 3층 MLP(hidden 2048, GELU) → 병목 256차원 → **L2 정규화** → weight-normalized 선형층(출력 $K$ = 65536 차원 프로토타입).
  - ViT에서는 BatchNorm을 쓰지 않는 "BN-free" 시스템이 가능.
- 학생 $g_{\theta_s}$와 교사 $g_{\theta_t}$는 같은 구조.

### 3.2 손실

학생/교사 확률 분포 (온도 $\tau_s$, $\tau_t$):

$$P_s(x)^{(i)} = \frac{\exp(g_{\theta_s}(x)^{(i)}/\tau_s)}{\sum_k \exp(g_{\theta_s}(x)^{(k)}/\tau_s)}$$

$$P_t(x)^{(i)} = \frac{\exp\big((g_{\theta_t}(x)^{(i)} - c^{(i)})/\tau_t\big)}{\sum_k \exp\big((g_{\theta_t}(x)^{(k)} - c^{(k)})/\tau_t\big)}$$

최소화할 손실(교사의 글로벌 뷰 $x\in\{x_1^g, x_2^g\}$, 학생의 다른 모든 뷰 $x'\neq x$):

$$\min_{\theta_s} \sum_{x\in\{x^g_1,x^g_2\}}\ \sum_{\substack{x'\in V\\ x'\neq x}} H\big(P_t(x),\,P_s(x')\big),\qquad H(a,b)=-a\log b$$

### 3.3 업데이트 규칙

- 교사 EMA: $\theta_t \leftarrow \lambda\,\theta_t + (1-\lambda)\,\theta_s$, $\lambda$는 cosine schedule로 0.996 → 1.
- center EMA: $c \leftarrow m\,c + (1-m)\,\frac{1}{B}\sum_{i}g_{\theta_t}(x_i)$, $m=0.9$.

### 3.4 주요 하이퍼파라미터(논문 기본, 요약)

| 항목 | 값 |
|---|---|
| 학생 온도 $\tau_s$ | 0.1 |
| 교사 온도 $\tau_t$ | 0.04 → 0.07 (warmup) |
| 출력 차원 $K$ | 65536 |
| 옵티마이저 | AdamW, lr은 배치 크기에 비례, cosine schedule |
| weight decay | 0.04 → 0.4 (cosine) |
| 증강 | RandomResizedCrop(멀티크롭), flip, color jitter, blur, solarization |
| 학습 | ImageNet-1K, 100~800 epoch |

### 3.5 평가 프로토콜

- **Linear**: 고정 특징 위에 선형 분류기.
- **k-NN**: 고정 특징에서 가중 k-NN(k=20). 하이퍼파라미터 튜닝이 거의 필요 없다.

## 4. 실험 결과 요약

수치는 논문 보고치 기억에 의한 "약" 표기.

- **ImageNet 선형 평가 top-1**: ViT-S/16 약 77%, ViT-B/16 약 78%, ViT-B/8 약 80%대 초반(약 80.1%); ResNet-50 약 75% (지도학습 ResNet-50과 비슷한 수준).
- **k-NN top-1**: ViT-S/16 약 74%, ViT-B/8 약 77~78% — 선형 평가와의 격차가 작아 **특징 공간 자체가 매우 판별적**임을 시사.
- **패치 크기**: 패치가 작을수록(/8) 성능이 좋아지지만 연산량 증가(처리량 감소).
- **Self-attention 시각화**: 마지막 층 [CLS]→패치 attention이 배경 없이 전경 객체 윤곽을 선명하게 분할. 지도학습 ViT에서는 이런 현상이 덜 뚜렷함. DAVIS 비디오 객체 분할에서 라벨 없는 특징으로 경쟁력 있는 성능.
- **Ablation**:
  - 모멘텀 교사가 필수적 (없으면 학습이 수렴하지 않거나 collapse).
  - centering만/sharpening만으로는 collapse, 둘을 함께 쓰면 안정.
  - 멀티크롭이 성능과 효율을 모두 향상(적은 연산으로 큰 이득).
  - 교사가 학생보다 학습 내내 더 좋은 성능을 보이는 "self-ensembling" 효과 (Polyak-Ruppert 평균 관점).
- **전이/다운스트림**: 이미지 검색(Oxford/Paris), 복제 탐지, 전이 학습 등에서 지도 사전학습과 동등하거나 우수.

## 5. 의의 (앞뒤 논문과의 연결)

- **ViT(Week 11)**: ViT에 대한 자기지도 학습의 강력함과 "attention이 객체를 분할한다"는 새로운 성질을 보였다. 이후 ViT 백본의 기본 특징 추출기로 널리 사용(DINOv2의 기반).
- **MAE(이번 주 앞 논문)**: MAE는 복원(생성적) 방식, DINO는 판별적 self-distillation 방식. DINO는 선형/k-NN 평가에서, MAE는 파인튜닝에서 강점이 있다는 보완 관계.
- **CLIP(Week 12)**: CLIP은 텍스트로 표현을 정렬(약지도), DINO는 이미지만으로 학습. DINOv2는 대규모 큐레이션 데이터로 두 갈래를 모두 위협하는 범용 시각 특징을 만든다.
- **BYOL/MoCo와의 관계**: BYOL과 유사하게 negative가 없고 EMA 교사를 쓰지만, predictor 대신 centering+sharpening으로 collapse를 막고 출력은 K차원 분포(소프트 클러스터 할당)로 다룬다.
- 후속: iBOT, DINOv2, DINOv3, 그리고 많은 분할/검출/제로샷 파이프라인(특징 추출기로 활용).

## 6. 구현 노트

- `implementation/model.py`: ViT(위치 임베딩 보간 포함), DINO 헤드(3층 MLP + L2 정규화 + weight-norm 마지막 층), 학생/교사 래퍼, `DINOLoss`(centering/sharpening/EMA center), EMA 업데이트를 구현했다.
- 현대적 단순화: 기본값은 CIFAR-10용 소형 ViT(patch 4, 글로벌 32², 로컬 16²)와 작은 출력 차원 K=4096(논문: 224/96, K=65536). 마지막 층의 weight-norm은 `F.normalize`로 직접 구현(g 고정 = 논문의 norm_last_layer=True와 동일 효과).
- `implementation/train.py`: CIFAR-10 라벨 없이 DINO 사전학습 후 k-NN 정확도로 평가한다. 파이프라인 이해용이며 논문 수치 재현이 아니다.
- 주의점: 교사 출력은 `torch.no_grad()`, 교사는 optimizer에 넣지 않고 EMA로만 갱신. 손실에서 같은 뷰끼리의 쌍(교사 view i - 학생 view i)은 제외한다.
