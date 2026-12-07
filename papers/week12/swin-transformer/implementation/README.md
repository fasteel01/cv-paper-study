# Swin Transformer 구현

`model.py`: Patch Embedding, Window/Shifted-Window Attention(relative position bias + attention mask), Patch Merging, 4-stage 계층 구조를 처음부터 구현. `swin_tiny/small/base` 헬퍼 제공.
`train.py`: 파이프라인 확인용 CIFAR-10 학습 스크립트 (작은 Swin, 32x32 입력). 논문 재현은 ImageNet 필요.

## 실행 방법

```bash
pip install torch torchvision
python train.py --epochs 10
```

## 구조 확인만 하고 싶다면

```bash
python model.py
```

Swin-T 의 출력 shape(`[2, 1000]`), 파라미터 수(약 28M), 각 stage 의 feature map shape 을 출력한다.
