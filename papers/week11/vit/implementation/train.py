"""
ViT 학습 스크립트 (데모용): CIFAR-10(32x32)에서 작은 ViT(patch 4 -> 64 토큰)를 학습한다.

주의: ViT 는 귀납 편향이 약해 소규모 데이터(CIFAR-10 단독)에서는 CNN 보다 정확도가 낮은 것이 정상이다.
(논문의 핵심 관찰: 대규모 사전학습이 있어야 ViT 가 빛난다.) 파이프라인 확인 + 증강/스케줄 효과 관찰 목적.

실행:
    pip install torch torchvision
    python train.py --epochs 10
"""

import argparse
import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import ViT


def get_loaders(batch_size):
    mean, std = (0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)
    train_tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor(), transforms.Normalize(mean, std)])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    tr = datasets.CIFAR10("./data", train=True, download=True, transform=train_tf)
    te = datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)
    return (DataLoader(tr, batch_size, shuffle=True, num_workers=2),
            DataLoader(te, batch_size, shuffle=False, num_workers=2))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup_epochs", type=int, default=1)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, test_loader = get_loaders(args.batch_size)
    model = ViT(img_size=32, patch_size=4, num_classes=10, dim=192, depth=6, num_heads=3, drop=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    total_steps = args.epochs * len(train_loader)
    warm = args.warmup_epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
        acc = evaluate(model, test_loader, device)
        print(f"epoch {epoch+1}/{args.epochs} loss {running/len(train_loader):.4f} test acc {acc:.4f}")


if __name__ == "__main__":
    main()
