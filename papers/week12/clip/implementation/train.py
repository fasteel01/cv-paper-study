"""
CLIP 대조 학습 데모 (더미 데이터).

실제 CLIP 은 4억 쌍의 (이미지, 텍스트) 데이터(WIT)와 매우 큰 배치(32,768)가 필요하므로 재현이 불가능하다.
여기서는 "클래스 i 의 이미지 <-> 클래스 i 를 설명하는 토큰열" 형태의 합성 데이터로
대칭 InfoNCE 손실과 학습 루프가 동작하는지, 그리고 zero-shot 분류 인터페이스를 확인한다.
(torchvision 데이터셋을 쓰고 싶다면 CIFAR-10 이미지와 'a photo of a {class}' 토큰을 짝지어 같은 방식으로 학습 가능)

실행:
    python train.py --steps 200
"""

import argparse

import torch

from model import CLIP, clip_loss, zero_shot_classify

NUM_CLASSES, VOCAB, CTX, EOT = 8, 1000, 8, 999


def make_batch(batch_size, class_tokens, img_size, g):
    """클래스별로 고유한 색 패턴 + 노이즈 이미지, 그리고 해당 클래스의 토큰열."""
    y = torch.randint(0, NUM_CLASSES, (batch_size,), generator=g)
    base = torch.linspace(-1, 1, NUM_CLASSES)[y].view(-1, 1, 1, 1)
    chan = torch.sin(torch.arange(3).view(1, 3, 1, 1) * (y.view(-1, 1, 1, 1) + 1.0))
    images = base * chan + 0.3 * torch.randn(batch_size, 3, img_size, img_size, generator=g)
    return images, class_tokens[y], y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()

    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 클래스별 토큰열: [랜덤 3 토큰 ..., EOT, 0 패딩]
    class_tokens = torch.zeros(NUM_CLASSES, CTX, dtype=torch.long)
    class_tokens[:, :3] = torch.randint(1, 998, (NUM_CLASSES, 3))
    class_tokens[:, 3] = EOT
    class_tokens = class_tokens.to(device)

    model = CLIP(embed_dim=32, img_size=32, patch_size=8, vision_width=64, vision_layers=2, vision_heads=4,
                 vocab_size=VOCAB, context_length=CTX, text_width=64, text_layers=2, text_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.2)

    for step in range(1, args.steps + 1):
        images, tokens, _ = make_batch(args.batch_size, class_tokens, 32, g)
        images, tokens = images.to(device), tokens.to(device)
        li, lt = model(images, tokens)
        # 같은 배치에 같은 클래스가 여러 개면 대각선 외에도 positive 가 있지만, 데모에서는 단순화
        loss = clip_loss(li, lt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == 1:
            print(f"step {step}: loss={loss.item():.4f}  logit_scale={model.logit_scale.exp().item():.1f}")

    # zero-shot: 클래스 토큰열을 "프롬프트"로 보고 이미지를 분류
    model.eval()
    images, _, y = make_batch(256, class_tokens, 32, g)
    probs = zero_shot_classify(model, images.to(device), class_tokens)
    acc = (probs.argmax(1).cpu() == y).float().mean().item()
    print(f"zero-shot accuracy on synthetic data: {acc:.3f}")


if __name__ == "__main__":
    main()
