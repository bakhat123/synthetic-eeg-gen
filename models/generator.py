import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(w),
            nn.SiLU(),
            nn.Conv1d(w, w, 7, padding=3),
            nn.BatchNorm1d(w),
            nn.SiLU(),
            nn.Conv1d(w, w, 5, padding=2),
        )

    def forward(self, x):
        return x + self.net(x)


class Generator(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = c["width"]
        e = c["embedding"]
        self.emb = nn.Embedding(2, e)
        self.net = nn.Sequential(
            nn.Linear(c["latent"] + e, w * 25),
            nn.Unflatten(1, (w, 25)),
            *[
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
                    Block(w),
                )
                for _ in range(4)
            ],
            nn.Conv1d(w, 21, 7, padding=3)
        )

    def forward(self, z, y):
        return self.net(torch.cat([z, self.emb(y)], 1))
