"""Tiny CNN+CTC captcha recognizer.

Only conv2d / batchnorm / relu / maxpool so it ports to plain Go loops
(BN is folded into conv weights at export time).

Input : (B, 1, 46, 120) ink in [0, 1]
Output: (B, T=30, 27) logits, class 0 = CTC blank, 1..26 = 'a'..'z'
"""
import torch
import torch.nn as nn

H, W = 46, 120
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
NUM_CLASSES = len(ALPHABET) + 1


def cbr(cin, cout, k=3, pad=1):
    return [nn.Conv2d(cin, cout, k, padding=pad, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class Net(nn.Module):
    def __init__(self, c=(8, 24, 32, 48), head=96):
        super().__init__()
        c1, c2, c3, c4 = c
        self.features = nn.Sequential(
            *cbr(1, c1), nn.MaxPool2d(2),            # 23 x 60
            *cbr(c1, c2), nn.MaxPool2d(2),           # 11 x 30
            *cbr(c2, c3), nn.MaxPool2d((2, 1)),      #  5 x 30
            *cbr(c3, c4),                            #  5 x 30
            *cbr(c4, head, k=(5, 3), pad=(0, 1)),    #  1 x 30  (column + neighbours)
            nn.Conv2d(head, NUM_CLASSES, 1),         #  1 x 30
        )

    def forward(self, x):
        y = self.features(x)               # B, C, 1, T
        return y.squeeze(2).permute(0, 2, 1)  # B, T, C


def code_hash(code: str) -> int:
    """Yii2 CaptchaAction::generateValidationHash."""
    return sum(ord(ch) << i for i, ch in enumerate(code))


def greedy_decode(logits):
    """logits: (B, T, C) -> list[str]"""
    best = logits.argmax(-1).cpu().numpy()
    out = []
    for row in best:
        s, prev = [], 0
        for k in row:
            if k != prev and k != 0:
                s.append(ALPHABET[k - 1])
            prev = k
        out.append("".join(s))
    return out
