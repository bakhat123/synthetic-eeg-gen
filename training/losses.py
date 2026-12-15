import torch


def hinge(r, f):
    return (1 - r).relu().mean() + (1 + f).relu().mean()


def norm(g):
    return torch.stack([p.float().norm() for p in g]).norm()
