from models.generator import *


def classifier():
    return nn.Sequential(
        nn.Conv1d(21, 32, 15, 2, 7),
        Block(32),
        nn.AvgPool1d(4),
        Block(32),
        nn.BatchNorm1d(32),
        nn.SiLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(32, 1),
        nn.Flatten(0),
    )
