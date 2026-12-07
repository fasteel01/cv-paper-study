# Week 12-2. CLIP

**Learning Transferable Visual Models From Natural Language Supervision**
Alec Radford, Jong Wook Kim, Chris Hallacy, et al. (OpenAI) — *ICML*, 2021
원문: [`paper_link.md`](./paper_link.md) 참고

## 1. 배경 및 문제의식

- 지금까지의 비전 모델(AlexNet~ViT)은 **고정된 클래스 집합**(예: ImageNet 1000개)에 대한 사람이 만든 라벨로 학습한다. 새 개념을 다루려면 새 라벨 데이터가 필요하고, 일반성·유연성이 제한된다.
- NLP에서는 GPT-3처럼 **웹 규모의 raw text로 사전학습**하면 태스크별 데이터 없이도(zero-shot) 다양한 과제를 푼다는 사실이 확인되었다. 비전에서도 "자연어를 감독 신호로" 쓰면 되지 않을까?
- 선행 연구(VirTex, ConVIRT, ICMLM 등)는 있었지만 규모가 작아 성과가 제한적이었다. 핵심은 **규모(데이터 + 계산)와 효율적인 학습 목표**.
- 문제 설정: 인터넷에 이미 존재하는 (이미지, 텍스트) 쌍으로 시각 표현을 학습하고, 학습 후에는 **자연어 프롬프트만으로 임의의 분류 과제를 zero-shot 수행**.

## 2. 핵심 아이디어

1. **데이터: WIT(WebImageText)** — 인터넷에서 수집한 약 **4억 개**의 (이미지, 텍스트) 쌍. 50만 개 쿼리로 검색해 쿼리당 최대 약 2만 쌍으로 균형을 맞춤.
2. **학습 목표: 대조 학습(contrastive)** — 이미지가 텍스트를 *단어 단위로 생성*하게 하는 예측 방식은 느리고 비효율적. 대신 배치 안의 N개 이미지·N개 텍스트에서 **맞는 N개의 쌍을 N×N 쌍 중에서 찾는** 문제로 바꿔 학습 효율을 약 4~10배 향상(논문 비교).
3. **듀얼 인코더**: 이미지 인코더와 텍스트 인코더를 각각 두고 같은 임베딩 공간에 투영 → 코사인 유사도.
4. **Zero-shot 전이**: 클래스 이름을 문장("A photo of a {label}.")으로 만들어 텍스트 인코더에 넣어 "분류기 가중치"를 즉석에서 합성. 이미지 임베딩과 가장 유사한 문장의 클래스를 예측.
5. **Prompt engineering / ensembling**: 프롬프트 템플릿 선택과 여러 템플릿 앙상블로 ImageNet zero-shot 정확도가 크게 향상(논문 보고: 템플릿만으로 수 %p 이득).

## 3. 아키텍처/방법

### 3.1 인코더

| 구성 | 내용 |
|---|---|
| 이미지 인코더 | ResNet-50/101 계열(ResNet-D, antialiased pooling, attention pooling 으로 GAP 대체) 또는 **ViT-B/32, B/16, L/14** (ViT 에 `ln_pre` 추가) |
| 텍스트 인코더 | 12층, width 512, 8 heads 의 Transformer(GPT-2 스타일 **causal mask**). BPE 어휘 약 49k, 컨텍스트 길이 77. 시퀀스 끝 **[EOS] 토큰 위치의 최종 층 출력**을 텍스트 특징으로 사용 |
| 투영 | 각 인코더 출력에 선형 투영(비선형 아님)으로 공통 임베딩 차원(예: 512)에 매핑 후 L2 정규화 |
| 모델 규모 | 5종 ResNet + 3종 ViT. 가장 큰 모델은 ViT-L/14@336px (V100 592개로 약 12일 학습, 논문 보고) |

ViT-B/32의 전체 파라미터는 약 1.5억(구현으로 약 151M 확인).

### 3.2 대칭 대조 손실 (InfoNCE)

배치 크기 N, 이미지 임베딩 Iᵢ, 텍스트 임베딩 Tⱼ (정규화됨), 학습 가능한 temperature τ:

```
logits_ij = (Iᵢ · Tⱼ) / τ
L_i2t = −(1/N) Σ_i log [ exp(logits_ii) / Σ_j exp(logits_ij) ]
L_t2i = −(1/N) Σ_j log [ exp(logits_jj) / Σ_i exp(logits_ij) ]
L = (L_i2t + L_t2i) / 2
```

- 대각선(i,i)이 positive, 나머지 N²−N 개가 negative.
- **τ 는 하이퍼파라미터가 아니라 학습**한다. log 공간 파라미터로 두고 초기값 0.07, 로짓 스케일(1/τ)을 최대 100 으로 클리핑.
- **배치 크기 32,768**로 학습하며, 분산 환경에서 각 GPU는 자신의 로컬 N×N' 블록만 계산(임베딩만 all-gather).
- 논문 부록의 의사 코드는 `np.dot` 으로 로짓을 만들고 `cross_entropy_loss` 를 두 축에 적용하는 약 10줄 수준.
- 증강은 random square crop만 사용(대규모 데이터에서 과적합이 크지 않음).

### 3.3 Zero-shot 분류 절차

1. 클래스 이름 K개를 프롬프트("A photo of a {c}.")로 만들어 텍스트 인코더에 통과 → K개 텍스트 임베딩(=분류기 가중치).
2. 이미지 임베딩과 코사인 유사도 × 스케일 → softmax → 예측.
3. 이 분류기는 "자연어로 지정되는 선형 분류기"이며, 하이퍼네트워크로 해석할 수 있다.

## 4. 실험 결과 요약

수치는 논문 보고값 기준 "약"이다.

| 평가 | 결과 |
|---|---|
| ImageNet zero-shot (ViT-L/14@336px) | top-1 약 76.2% — **ResNet-50의 지도학습 결과(약 76.1%)와 동등**, 1.28M 라벨 데이터를 쓰지 않고 달성 |
| 27개 데이터셋 zero-shot | 다수에서 ResNet-50 지도 선형 프로브를 능가 (세부 영역 분류 등 일부는 약함) |
| Linear probe (27개 데이터셋 평균) | 당시 최고 수준의 ImageNet 지도학습 모델(예: Noisy Student EfficientNet-L2 등)보다 평균 성능이 우수하며 계산 효율도 더 좋음 |
| 분포 이동 강건성 | ImageNet 변형(ImageNet-V2/R/Sketch/A, ObjectNet)에서 지도학습 ResNet101 대비 effective robustness 격차를 크게(최대 약 75%) 줄임. 단 ImageNet에 파인튜닝하면 강건성 이득이 줄어든다 |
| Few-shot | zero-shot CLIP이 4-shot 선형 프로브 수준과 비슷한 경우가 많음 |

약점/한계(논문 논의):
- MNIST, 위성 이미지, 종양 분류, 객체 수 세기 등 **특수·추상적 과제**에서는 약함. 의미 있는 규모의 zero-shot 정확도가 아직 SOTA 지도학습에 못 미치는 경우가 있다.
- 거대한 연산량이 필요(향후 SOTA 도달에 약 1000배 계산 필요하다고 추정).
- 웹 데이터의 **사회적 편향**(성별/인종 등)을 그대로 학습하며, 프롬프트 설계에 민감.
- 클래스 이름 집합이 "닫힌 선택지"일 뿐, 새로운 캡션 생성은 못함.

## 5. 의의(앞뒤 논문과의 연결)

- **지도 학습 패러다임 이동**: "고정 라벨 분류" → "**자연어 감독 + 대규모 웹 데이터**". 이후 ALIGN, Florence, OpenCLIP, SigLIP 등으로 이어짐.
- **ViT(Week 11) 의 활용**: CLIP의 이미지 인코더로 ViT를 쓰고 텍스트에는 Transformer를 사용 — Transformer 아키텍처의 통일성을 보여준다. Swin(바로 앞 논문)도 CLIP 스타일의 이미지 타워로 쓸 수 있는 백본.
- **Zero-shot / open-vocabulary 탐지·분할**의 기반: DETR(Week 11)류 탐지기에 클래스 이름 임베딩을 결합한 OWL-ViT, 분할의 CLIPSeg, GLIP 등이 CLIP 임베딩 공간을 활용.
- **멀티모달 생성의 부품**: DALL·E 2(unCLIP), Stable Diffusion의 텍스트 조건 인코더, LLaVA류 VLM의 비전 인코더로 폭넓게 재사용.
- **다음 논문(MAE, DINO)과의 대비**: CLIP은 *텍스트*를 감독으로 쓰는 약지도 학습이고, MAE/DINO는 *텍스트 없이* 이미지 자체로 표현을 학습하는 **자기지도 학습**이다. 두 접근을 비교하며 읽으면 좋다.

## 6. 구현 노트

`implementation/model.py` 에서 다음을 직접 구현했다.

- `VisionEncoder`: ViT-B/32 구조(Conv 패치 임베딩, [CLS], 학습형 위치 임베딩, `ln_pre`, Pre-LN Transformer, `ln_post`, 선형 투영). 원본 CLIP 처럼 투영은 bias 없는 `width × embed_dim` 행렬.
- `TextEncoder`: 토큰 임베딩 + 위치 임베딩, **causal mask**(상삼각 −inf)를 쓰는 Transformer, `ln_final`, EOT 위치(`tokens.argmax`) 특징 추출 후 선형 투영.
- `CLIP.forward`: 두 임베딩을 L2 정규화 → `logit_scale.exp()`(최대 100으로 clamp) × 코사인 유사도 → `(B,B)` 로짓 2개.
- `clip_loss`: 대칭 cross-entropy (라벨 = `arange(B)`).
- `zero_shot_classify`: 클래스 프롬프트 토큰으로 분류기를 만들어 softmax 확률을 반환.
- 단순화: ViT 인코더만 구현(ResNet 변형 생략), BPE 토크나이저 생략(정수 토큰 입력), 분산 all-gather 생략. 자세한 내용은 `model.py` docstring 참고.
- `train.py`는 대규모 이미지-텍스트 데이터가 없으므로 **합성 데이터**로 학습 루프·손실·zero-shot 평가를 보여주는 데모다. 같은 배치 안에 같은 클래스가 중복되면 대각선 외 positive가 생겨 손실의 하한이 올라가는 점도 관찰할 수 있다.
