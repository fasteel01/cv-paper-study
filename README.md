# CV Paper Study

컴퓨터 비전(Computer Vision) 학부연구생 · 대학원 진학 준비를 위한 논문 스터디 저장소입니다.
매주 2편씩, **기초(고전 CNN) → 객체 탐지 → 분할(Segmentation) → Transformer/자기지도학습** 순서로
"밑바닥부터" 논문을 읽고, 핵심 내용을 정리하고, 모델을 직접 구현합니다.

- 매주 월요일 오전 8시(KST) 자동으로 새 논문 2편의 폴더가 생성되고, 요약 노트 + 구현 스타터 코드가 커밋됩니다.
  ([GitHub Actions 워크플로](./.github/workflows/weekly-paper.yml)로 GitHub 서버에서 실행되므로 로컬 컴퓨터가 꺼져 있어도 동작합니다. Actions 탭에서 수동 실행도 가능.)
- 로컬에서는 `git pull`로 최신 내용을 받아오면 됩니다. 원문 PDF는 저작권 문제로 저장소에 올리지 않고 로컬에만 보관합니다(`.gitignore`).
- 전체 커리큘럼과 진행 상태는 [`curriculum.yml`](./curriculum.yml)에서 관리합니다.

## 폴더 구조

```
papers/
  weekNN/
    <paper-slug>/
      summary.md            # 논문 요약 노트 (배경, 방법론, 핵심 수식, 실험 결과, 코멘트)
      paper_link.md          # 원문 PDF/arXiv 링크
      implementation/
        model.py             # 핵심 아키텍처를 처음부터(from scratch) 구현
        train.py              # (해당 시) 간단한 학습/검증 스크립트
        README.md             # 실행 방법
```

## 진행 상황

| Week | 논문 | 분류 | 상태 |
|---|---|---|---|
| 1 | [LeNet-5](./papers/week01/lenet5) — Gradient-Based Learning Applied to Document Recognition (1998) | foundations | ✅ |
| 1 | [AlexNet](./papers/week01/alexnet) — ImageNet Classification with Deep CNNs (2012) | foundations | ✅ |
| 2 | [VGGNet](./papers/week02/vggnet) — Very Deep Convolutional Networks (2014) | foundations | ✅ |
| 2 | [GoogLeNet](./papers/week02/googlenet) — Going Deeper with Convolutions (2014) | foundations | ✅ |
| 3 | [BatchNorm](./papers/week03/batchnorm) (2015) | foundations | ✅ |
| 3 | [ResNet](./papers/week03/resnet) — Deep Residual Learning (2015) | foundations | ✅ |
| 4 | [DenseNet](./papers/week04/densenet) — Densely Connected Convolutional Networks (2017) | foundations | ✅ |
| 4 | [MobileNet](./papers/week04/mobilenet) — MobileNets: Efficient CNNs for Mobile Vision (2017) | foundations | ✅ |
| 5 | [R-CNN](./papers/week05/rcnn) (2014) | detection | ✅ |
| 5 | [Fast R-CNN](./papers/week05/fast-rcnn) (2015) | detection | ✅ |
| 6 | [Faster R-CNN](./papers/week06/faster-rcnn) (2015) | detection | ✅ |
| 6 | [YOLOv1](./papers/week06/yolov1) (2016) | detection | ✅ |
| 7 | [SSD](./papers/week07/ssd) (2016) | detection | ✅ |
| 7 | [FPN](./papers/week07/fpn) (2017) | detection | ✅ |
| 8 | [RetinaNet](./papers/week08/retinanet) (2017) | detection | ✅ |
| 8 | [FCN](./papers/week08/fcn) (2015) | segmentation | ✅ |
| 9 | [U-Net](./papers/week09/unet) (2015) | segmentation | ✅ |
| 9 | [Mask R-CNN](./papers/week09/mask-rcnn) (2017) | segmentation | ✅ |
| 10 | [DeepLabv3](./papers/week10/deeplabv3) (2017) | segmentation | ✅ |
| 10 | [Transformer](./papers/week10/transformer) — Attention Is All You Need (2017) | transformer-era | ✅ |
| 11 | [ViT](./papers/week11/vit) — An Image is Worth 16x16 Words (2020) | transformer-era | ✅ |
| 11 | [DETR](./papers/week11/detr) — End-to-End Object Detection with Transformers (2020) | transformer-era | ✅ |
| 12 | [Swin Transformer](./papers/week12/swin-transformer) — Hierarchical Vision Transformer using Shifted Windows (2021) | transformer-era | ✅ |
| 12 | [CLIP](./papers/week12/clip) — Learning Transferable Visual Models From Natural Language Supervision (2021) | transformer-era | ✅ |
| 13 | [MAE](./papers/week13/mae) — Masked Autoencoders Are Scalable Vision Learners (2021) | self-supervised | ✅ |
| 13 | [DINO](./papers/week13/dino) — Emerging Properties in Self-Supervised Vision Transformers (2021) | self-supervised | ✅ |

## 참고

- 각 논문 폴더의 `paper_link.md`에 원문(arXiv 등) 링크가 있습니다. 원문 PDF는 해당 링크에서 직접 받아보실 수 있습니다.
- `summary.md`는 논문의 핵심을 정리한 노트이며, `implementation/`의 코드는 원 논문 아키텍처를 학습 목적으로 기초부터 재구현한 것입니다(공식 구현이 아닙니다).
