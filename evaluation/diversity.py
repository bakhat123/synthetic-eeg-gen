import numpy as np
from scipy.linalg import sqrtm


def frechet(x, y):
    a, b = np.cov(x.T), np.cov(y.T)
    return np.square(x.mean(0) - y.mean(0)).sum() + np.trace(
        a + b - 2 * sqrtm(a @ b).real
    )


def pairs(x):
    return np.sqrt(np.mean((x[::2] - x[1::2]) ** 2, (1, 2)))
