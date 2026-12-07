"""
Swin Transformer CIFAR-10 학습 스크립트 (데모용, 작은 구성).

주의: 논문은 ImageNet-1K/22K 에서 학습하지만, 여기서는 32x32 CIFAR-10 에 맞춰
patch_size=2, window=4 의 작은 Swin 을 처음부터 학습해 파이프라인을 확인한다.
(ViT 계열은 데이터가 적으면 CNN 보다 약하므로 정확도 자체보다 학습 흐름 확인이 목적)

실행:
    pip install torch torchvision
    python train.py --epochs 10
"""

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import SwinTransformer


def get_dataloaders(batch_size):
    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    train_tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor(), transforms.Normalize(mean, std)])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train = datasets.CIFAR10("./data", train=True, download=True, transform=train_tf)
    test = datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)
    return (DataLoader(train, batch_size, shuffle=True, num_workers=2),
            DataLoader(test, batch_size, shuffle=False, num_workers=2))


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
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SwinTransformer(img_size=32, patch_size=2, num_classes=10, embed_dim=64, depths=(2, 2, 2),
                            num_heads=(2, 4, 8), window_size=4, drop_path_rate=0.1).to(device)
    train_loader, test_loader = get_dataloaders(args.batch_size)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr,
                                                    total_steps=args.epochs * len(train_loader))

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()
        acc = evaluate(model, test_loader, device)
        print(f"epoch {epoch}: loss={running / len(train_loader):.4f}  test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
