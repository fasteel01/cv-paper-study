# DINO 구현

`model.py`: ViT 백본 + DINO 헤드 + 학생/교사 + DINOLoss(centering, sharpening) + EMA 업데이트.
`train.py`: CIFAR-10 라벨 없이 멀티크롭 DINO 사전학습 후 k-NN 정확도로 평가하는 스크립트.

## 실행 방법

```bash
pip install torch torchvision
python train.py --epochs 5
```

## 구조 확인만 하고 싶다면

```bash
python model.py
```
