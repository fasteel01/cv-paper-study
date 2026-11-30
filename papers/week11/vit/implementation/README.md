# ViT 구현

`model.py`: PatchEmbed, 직접 구현한 multi-head self-attention, Pre-LN 인코더 블록, cls 토큰, 학습형 위치 임베딩,
해상도 변경용 위치 임베딩 보간을 `nn.MultiheadAttention` 없이 처음부터 구현한 PyTorch 모듈.
`train.py`: CIFAR-10(32×32, patch 4)으로 작은 ViT 를 학습 (AdamW + warmup/cosine, label smoothing).

## 실행 방법

```bash
pip install torch torchvision
python train.py --epochs 10
```

## 구조 확인만 하고 싶다면

```bash
python model.py   # 출력 shape, 위치 임베딩 보간, ViT-B/16 파라미터 수
```
