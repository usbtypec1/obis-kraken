"""Pack PNG captchas into numpy arrays (ink = 255 - gray, uint8, 46x120)."""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    return 255 - np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def pack_synth():
    files = sorted(glob.glob(f"{ROOT}/synth/out_train/*/*.png"))
    with Pool() as p:
        x = np.stack(p.map(load, files, chunksize=1000))
    labels = np.array([os.path.basename(f).split("_")[0] for f in files])
    np.savez(f"{ROOT}/train/synth.npz", x=x, y=labels)
    print("synth", x.shape)


def pack_real():
    dirs = sorted(glob.glob(f"{ROOT}/dataset/*"))
    files, hashes, groups = [], [], []
    for g, d in enumerate(dirs):
        h = int(open(f"{d}/hash.txt").read())
        for f in sorted(glob.glob(f"{d}/images/*.png")):
            files.append(f); hashes.append(h); groups.append(g)
    with Pool() as p:
        x = np.stack(p.map(load, files, chunksize=500))
    np.savez(f"{ROOT}/train/real.npz", x=x, hash=np.array(hashes), group=np.array(groups))
    print("real", x.shape)


if __name__ == "__main__":
    {"synth": pack_synth, "real": pack_real}[sys.argv[1]]()
