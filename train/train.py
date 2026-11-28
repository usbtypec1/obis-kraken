"""Train on synthetic captchas (+ optional hash-verified real pseudo-labels).

uv run python train/train.py --epochs 8 [--pseudo train/pseudo.npz] [--init train/model.pt]
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import ALPHABET, Net, code_hash, greedy_decode

HERE = os.path.dirname(os.path.abspath(__file__))
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def encode(labels):
    return [[ALPHABET.index(ch) + 1 for ch in s] for s in labels]


def augment(x):
    """x: (B,1,H,W) float on device. Small affine + stroke thickness jitter."""
    b = x.shape[0]
    ang = (torch.rand(b, device=dev) - 0.5) * math.radians(4)
    sc = 1 + (torch.rand(b, device=dev) - 0.5) * 0.12
    tx = (torch.rand(b, device=dev) - 0.5) * 0.10   # ~±3 px
    ty = (torch.rand(b, device=dev) - 0.6) * 0.20   # bias up (real text sits ~1px higher)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin * 46 / 120, tx], 1),
                         torch.stack([sin * 120 / 46, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    # thicken (real images have ~5-8% more ink) or thin
    r = torch.rand(b, 1, 1, 1, device=dev)
    a = torch.rand(b, 1, 1, 1, device=dev)
    dil = F.max_pool2d(x, 3, 1, 1)
    ero = -F.max_pool2d(-x, 3, 1, 1)
    x = torch.where(r < 0.5, torch.maximum(x, a * 0.7 * dil), x)
    x = torch.where(r > 0.85, x * (1 - 0.4 * a) + ero * 0.4 * a, x)
    return x.clamp_(0, 1)


@torch.no_grad()
def eval_real(model, real, n=None):
    model.eval()
    hold = real["group"] % 5 == 0  # held-out groups, never pseudo-labeled
    x, hashes = real["x"][hold], real["hash"][hold]
    if n:
        x, hashes = x[:n], hashes[:n]
    ok = 0
    for i in range(0, len(x), 1024):
        xb = torch.from_numpy(x[i:i + 1024]).to(dev).float().div_(255).unsqueeze(1)
        for s, h in zip(greedy_decode(model(xb)), hashes[i:i + 1024]):
            ok += code_hash(s) == h
    model.train()
    return ok / len(x)


@torch.no_grad()
def eval_synth(model, x, y):
    model.eval()
    ok = 0
    for i in range(0, len(x), 1024):
        xb = torch.from_numpy(x[i:i + 1024]).to(dev).float().div_(255).unsqueeze(1)
        ok += sum(a == b for a, b in zip(greedy_decode(model(xb)), y[i:i + 1024]))
    model.train()
    return ok / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--pseudo", default=None)
    ap.add_argument("--init", default=None)
    ap.add_argument("--out", default=f"{HERE}/model.pt")
    args = ap.parse_args()

    syn = np.load(f"{HERE}/synth.npz")
    sx, sy = syn["x"], syn["y"]
    vx, vy = sx[-5000:], sy[-5000:]
    tx, ty = sx[:-5000], list(sy[:-5000])
    if args.pseudo:
        ps = np.load(args.pseudo)
        # oversample real pseudo-labels so they make up a decent share of each epoch
        rep = max(1, len(tx) // (4 * len(ps["x"])))
        tx = np.concatenate([tx] + [ps["x"]] * rep)
        ty = ty + list(ps["y"]) * rep
        print(f"pseudo-labels: {len(ps['x'])} x{rep}")
    real = dict(np.load(f"{HERE}/real.npz"))
    targets = encode(ty)

    model = Net().to(dev)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=dev))
    print("params", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(tx) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.15)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        perm = np.random.permutation(len(tx))
        for i in range(0, len(perm) - args.bs + 1, args.bs):
            idx = np.sort(perm[i:i + args.bs])
            xb = torch.from_numpy(tx[idx]).to(dev).float().div_(255).unsqueeze(1)
            xb = augment(xb)
            tg = [targets[j] for j in idx]
            flat = torch.tensor([c for t in tg for c in t], dtype=torch.long)
            tl = torch.tensor([len(t) for t in tg], dtype=torch.long)
            logp = model(xb).log_softmax(-1).permute(1, 0, 2).cpu()  # T,B,C (CTC on cpu)
            il = torch.full((len(idx),), logp.shape[0], dtype=torch.long)
            loss = ctc(logp, flat, il, tl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0:
                print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        print(f"== ep {ep} synth-val {eval_synth(model, vx, vy):.4f} "
              f"holdout-real-hash-match {eval_real(model, real):.4f}", flush=True)
        torch.save(model.state_dict(), args.out)


if __name__ == "__main__":
    main()
