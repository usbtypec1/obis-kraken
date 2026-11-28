"""Build pseudo-labels from cmd/eval -labels output.

Groups with index % 5 == 0 are a held-out test set and are never used.
uv run python train/pseudo.py labels.tsv train/pseudo.npz
"""
import sys

import numpy as np

HOLDOUT = 5

src, dst = sys.argv[1:3]
codes = {}
for line in open(src):
    g, code = line.split()
    if int(g) % HOLDOUT:
        codes[int(g)] = code
real = np.load(sys.argv[3] if len(sys.argv) > 3 else "train/real.npz")
idx = [i for i, g in enumerate(real["group"]) if int(g) in codes]
np.savez(dst, x=real["x"][idx], y=np.array([codes[int(real["group"][i])] for i in idx]))
print(f"{len(codes)} groups, {len(idx)} images")
