import numpy as np, pandas as pd


def data(split):
    p = "data/cache/" + split
    m = pd.read_csv(p + ".csv")
    return np.memmap(p + ".bin", "f", "r", shape=(len(m), 21, 400)), m
