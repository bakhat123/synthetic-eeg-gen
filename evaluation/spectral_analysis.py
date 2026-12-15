import numpy as np
from scipy.signal import welch

bands = dict(delta=(0.5, 4), theta=(4, 8), alpha=(8, 12), beta=(12, 30), gamma=(30, 45))


def spectral(x):
    f, p = welch(x, 100, nperseg=200, noverlap=100)
    bp = np.stack(
        [p[:, :, (f >= a) & (f < b)].sum(-1) * 0.5 for a, b in bands.values()], -1
    )
    mask = (f >= 1) & (f <= 40)
    slope = np.polyfit(np.log(f[mask]), np.log(p.mean((0, 1))[mask] + 1e-15), 1)[0]
    return f, p.mean((0, 1)), bp, slope
