"""
MAE 학습 스크립트 (데모용).

1) CIFAR-10 이미지를 MAE로 사전학습 (라벨 미사용, 마스크된 패치 복원 손실)
2) 인코더를 고정하고 선형 프로빙(linear probing)으로 분류 정확도 평가

주의: 논문은 ImageNet-1K로 800~1600 epoch 학습한다. 여기서는 파이프라인 확인용 소규모 실험이다.

실행:
    pip install torch torchvision
    python train.py --pretrain-epochs 5 --probe-epochs 5
"""

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import MAE

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def get_loaders(batch_size):
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train_set = datasets.CIFAR10("./data", train=True, download=True, transform=train_tf)
    plain_train = datasets.CIFAR10("./data", train=True, download=True, transform=test_tf)
    test_set = datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)
    return (
        DataLoader(train_set, batch_size, shuffle=True, num_workers=2, drop_last=True),
        DataLoader(plain_train, batch_size, shuffle=True, num_workers=2),
        DataLoader(test_set, batch_size, shuffle=False, num_workers=2),
    )


def pretrain(model, loader, epochs, lr, mask_ratio, device):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader))
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, _ in loader:
            x = x.to(device)
            loss, _, _ = model(x, mask_ratio)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * x.size(0)
        print(f"[Pretrain {ep}/{epochs}] recon_loss={total / len(loader.dataset):.4f}")


def linear_probe(model, train_loader, test_loader, epochs, device):
    model.eval()
    head = nn.Linear(model.patch_embed.out_channels, 10).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    for ep in range(1, epochs + 1):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = head(model.extract_features(x))  # 인코더 고정(no_grad)
            loss = nn.functional.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        correct = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                correct += (head(model.extract_features(x)).argmax(1) == y).sum().item()
        print(f"[Probe {ep}/{epochs}] test_acc={correct / len(test_loader.dataset):.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrain-epochs", type=int, default=5)
    p.add_argument("--probe-epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pre_loader, probe_loader, test_loader = get_loaders(args.batch_size)
    model = MAE().to(device)
    pretrain(model, pre_loader, args.pretrain_epochs, args.lr, args.mask_ratio, device)
    linear_probe(model, probe_loader, test_loader, args.probe_epochs, device)


if __name__ == "__main__":
    main()
