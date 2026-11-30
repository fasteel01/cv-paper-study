# DETR 구현

`model.py`: CNN backbone + 2D sine 위치 인코딩 + Transformer encoder/decoder(attention 직접 구현) + object queries,
class/box head, Hungarian matching(scipy 없이도 동작), set prediction loss(CE + L1 + GIoU, auxiliary loss 포함)를 구현.
`train.py`: COCO 대신 더미 데이터로 매칭·loss 계산과 학습 step 을 보여주는 스크립트(데이터 다운로드 불필요).

## 실행 방법

```bash
pip install torch torchvision
python train.py --steps 30
```

## 구조 확인만 하고 싶다면

```bash
python model.py   # 출력 shape, Hungarian 검증, loss 계산, DETR-R50 파라미터 수
```
