"""
DETR 학습 데모: COCO 는 무거우므로 더미(랜덤) 데이터로 Hungarian matching + loss 계산과 1 step 학습을 보여준다.
작은 고정 배치에 오버피팅시키며 loss 가 감소하는지 확인한다(파이프라인 검증 목적).

실제 학습(COCO, 300~500 epoch, 사전학습 ResNet-50, AdamW lr 1e-4 / backbone 1e-5, grad clip 0.1)은
공식 구현(facebookresearch/detr)을 참고.

실행:
    pip install torch torchvision
    python train.py --steps 30
"""

import argparse

import torch

from model import DETR, SetCriterion


def dummy_batch(batch=2, num_classes=5, size=(256, 320)):
    images = torch.randn(batch, 3, *size)
    targets = []
    for _ in range(batch):
        n = int(torch.randint(1, 4, (1,)))
        cxcy = torch.rand(n, 2) * 0.6 + 0.2
        wh = torch.rand(n, 2) * 0.3 + 0.1
        targets.append({"labels": torch.randint(0, num_classes, (n,)), "boxes": torch.cat([cxcy, wh], 1)})
    return images, targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    torch.manual_seed(0)
    num_classes = 5
    model = DETR(num_classes=num_classes, num_queries=20, d_model=128, nhead=4, num_enc=2, num_dec=2,
                 dim_ff=256, backbone="resnet18")
    crit = SetCriterion(num_classes)
    backbone_params = list(model.backbone.parameters())
    others = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": others, "lr": args.lr}, {"params": backbone_params, "lr": args.lr * 0.1}],
                            weight_decay=1e-4)

    images, targets = dummy_batch(num_classes=num_classes)
    model.train()
    for step in range(args.steps):
        total, parts = crit(model(images), targets)
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        opt.step()
        if step % 5 == 0 or step == args.steps - 1:
            print(f"step {step:3d} total {total.item():.4f} ce {parts['loss_ce'].item():.3f} "
                  f"l1 {parts['loss_bbox'].item():.3f} giou {parts['loss_giou'].item():.3f}")


if __name__ == "__main__":
    main()
