# CLIP 구현

`model.py`: ViT 이미지 인코더, causal-mask 텍스트 Transformer 인코더, 학습 가능한 temperature, 대칭 InfoNCE 손실(`clip_loss`), zero-shot 분류 함수(`zero_shot_classify`)를 처음부터 구현.
`train.py`: 합성 (이미지, 토큰) 쌍으로 대조 학습과 zero-shot 평가 인터페이스를 확인하는 데모. 원 논문은 4억 쌍의 웹 이미지-텍스트와 대규모 배치가 필요해 재현 불가.

## 실행 방법

```bash
pip install torch
python train.py --steps 200      # 데이터 다운로드 불필요
```

## 구조 확인만 하고 싶다면

```bash
python model.py
```

로짓 shape(`[B, B]`), 초기 손실(약 ln B), ViT-B/32 구성의 파라미터 수(약 151M)를 출력한다.
