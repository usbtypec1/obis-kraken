"""Fold BatchNorm into convs and write weights for the Go solver.

Format (little-endian):
  "YCAP" | uint32 nLayers
  per layer: uint32 OC, IC, KH, KW | float32 W[OC*IC*KH*KW] | float32 B[OC]
Layers are the convs of Net.features in order.

uv run python train/export.py train/model.pt yiicaptcha/weights.bin
"""
import struct
import sys

import numpy as np
import torch
import torch.nn as nn

from model import Net


@torch.no_grad()
def fold(model):
    layers = []
    mods = list(model.features)
    for i, m in enumerate(mods):
        if not isinstance(m, nn.Conv2d):
            continue
        w = m.weight.detach().double()
        b = m.bias.detach().double() if m.bias is not None else torch.zeros(w.shape[0], dtype=torch.double)
        if i + 1 < len(mods) and isinstance(mods[i + 1], nn.BatchNorm2d):
            bn = mods[i + 1]
            s = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
            w = w * s[:, None, None, None]
            b = (b - bn.running_mean.double()) * s + bn.bias.double()
        layers.append((w.float().numpy(), b.float().numpy()))
    return layers


def main(src, dst):
    model = Net()
    model.load_state_dict(torch.load(src, map_location="cpu"))
    model.eval()
    layers = fold(model)
    with open(dst, "wb") as f:
        f.write(b"YCAP")
        f.write(struct.pack("<I", len(layers)))
        for w, b in layers:
            f.write(struct.pack("<4I", *w.shape))
            f.write(np.ascontiguousarray(w, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(b, dtype="<f4").tobytes())
    print(dst, sum(w.size + b.size for w, b in layers), "params")


if __name__ == "__main__":
    main(*sys.argv[1:3])
