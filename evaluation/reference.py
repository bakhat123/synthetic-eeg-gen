"""Distribution shift between two random disjoint training-window sets."""

from evaluation.signal_quality import *


def reference():
    x, m = data("train")
    st = np.load("data/cache/stats.npz")
    rng = np.random.default_rng(42)
    rows = []
    for y in [0, 1]:
        i = rng.permutation(np.where(m.label == y)[0])
        samples = []
        for j in (0, 512):
            u = x[i[j : j + 512]] * st["sd"] + st["mu"]
            f, p, b, slope = spectral(u)
            samples.append((p, np.log(b + 1e-12).reshape(len(u), -1)))
        (a, b), (d, e) = samples
        rows.append(dict(label=y, JS=jensenshannon(a[1:91], d[1:91]), FD=frechet(b, e)))
    df = pd.DataFrame(rows)
    print(df)
    df.to_csv("outputs/comparisons/real_reference.csv", index=False)


if __name__ == "__main__":
    reference()
