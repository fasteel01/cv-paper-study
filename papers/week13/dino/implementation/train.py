"""
DINO 학습 스크립트 (데모용).

1) CIFAR-10을 라벨 없이 멀티크롭(글로벌 32x32 x2, 로컬 16x16 x N)으로 DINO 사전학습
2) 교사 백본 특징으로 k-NN(k=20) 정확도 평가

주의: 논문은 ImageNet-1K 100~800 epoch. 여기서는 파이프라인 확인용 소규모 실험이다.

실행:
    pip install torch torchvision
    python train.py --epochs 5
"""

import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DINO, DINOLoss, cosine_schedule

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


class MultiCrop:
    def __init__(self, n_local):
        norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        color = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
            ]
        )
        self.global_t = transforms.Compose(
            [transforms.RandomResizedCrop(32, scale=(0.4, 1.0)), color, norm]
        )
        self.local_t = transforms.Compose(
            [transforms.RandomResizedCrop(16, scale=(0.05, 0.4)), color, norm]
        )
        self.n_local = n_local

    def __call__(self, img):
        g = [self.global_t(img) for _ in range(2)]
        l = [self.local_t(img) for _ in range(self.n_local)]
        return g, l


def collate(batch):
    g1 = torch.stack([b[0][0][0] for b in batch])
    g2 = torch.stack([b[0][0][1] for b in batch])
    n_local = len(batch[0][0][1])
    locs = torch.cat([torch.stack([b[0][1][i] for b in batch]) for i in range(n_local)])
    return torch.cat([g1, g2]), locs


@torch.no_grad()
def extract(model, loader, device):
    feats, labels = [], []
    for x, y in loader:
        f = model.teacher.backbone(x.to(device))
        feats.append(F.normalize(f, dim=-1).cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


@torch.no_grad()
def knn_eval(model, train_loader, test_loader, device, k=20, T=0.07):
    model.eval()
    tr_f, tr_y = extract(model, train_loader, device)
    te_f, te_y = extract(model, test_loader, device)
    correct = 0
    for i in range(0, len(te_f), 1000):
        sim = te_f[i : i + 1000] @ tr_f.t()
        top_sim, top_idx = sim.topk(k, dim=1)
        w = (top_sim / T).exp()
        votes = torch.zeros(sim.size(0), 10).scatter_add_(1, tr_y[top_idx], w)
        correct += (votes.argmax(1) == te_y[i : i + 1000]).sum().item()
    return correct / len(te_f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--n-local", type=int, default=4)
    p.add_argument("--out-dim", type=int, default=4096)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = datasets.CIFAR10("./data", train=True, download=True, transform=MultiCrop(args.n_local))
    # collate는 (img_tuple, label) 배치를 받음
    loader = DataLoader(ds, args.batch_size, shuffle=True, num_workers=2, drop_last=True, collate_fn=collate_wrap)
    plain = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    knn_train = DataLoader(datasets.CIFAR10("./data", True, transform=plain), 500, num_workers=2)
    knn_test = DataLoader(datasets.CIFAR10("./data", False, transform=plain), 500, num_workers=2)

    model = DINO(out_dim=args.out_dim, img_size=32, patch_size=4).to(device)
    criterion = DINOLoss(args.out_dim, n_global=2, n_crops=2 + args.n_local).to(device)
    opt = torch.optim.AdamW(model.student.parameters(), lr=args.lr, weight_decay=0.04)

    total_steps = args.epochs * len(loader)
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        model.teacher.eval()  # 교사는 항상 eval (dropout 없음이므로 영향 적음)
        running = 0.0
        for g, l in loader:
            g, l = g.to(device), l.to(device)
            t_temp = min(0.04 + 0.03 * step / max(1, total_steps // 3), 0.07)  # 0.04 -> 0.07 warmup
            s_out, t_out = model(g, [l])
            loss = criterion(s_out, t_out, t_temp)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.student.parameters(), 3.0)
            opt.step()
            model.update_teacher(cosine_schedule(0.996, 1.0, step, total_steps))
            running += loss.item()
            step += 1
        acc = knn_eval(model, knn_train, knn_test, device)
        print(f"[Epoch {ep}/{args.epochs}] loss={running / len(loader):.4f} knn_acc={acc:.4f}")


def collate_wrap(batch):
    return collate([((b[0]), b[1]) for b in batch])


if __name__ == "__main__":
    main()
