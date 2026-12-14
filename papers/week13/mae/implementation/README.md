# MAE 구현

`model.py`: ViT 기반 Masked Autoencoder를 처음부터 구현 (랜덤 마스킹, 비대칭 인코더-디코더, norm-pix 손실).
`train.py`: CIFAR-10 MAE 사전학습 후 선형 프로빙으로 평가하는 파이프라인 확인용 스크립트.

## 실행 방법

```bash
pip install torch torchvision
python train.py --pretrain-epochs 5 --probe-epochs 5
```

## 구조 확인만 하고 싶다면

```bash
python model.py
```
