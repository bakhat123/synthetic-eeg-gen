from preprocessing.audit_dataset import *
from scipy.signal import resample_poly


def windows(p, c):
    dur, s, g, b, _ = header(Path(p))
    raw = np.memmap(p, "<i2", "r", 5632, shape=(round(dur * 200 / s), 21, s))
    step = round(400 * (1 - c["overlap"]))
    assert 0 < step <= 400
    length = 400 + (c["windows"] - 1) * step
    center = int(dur * 100) // 2
    radius = min(length + 400, int(dur * 100) - 2 * min(6000, int(dur * 10)))
    left = max(0, (center * 2 - radius) // s)
    right = (center * 2 + radius) // s + 1
    left -= left % 2
    x = raw[left:right].transpose(1, 0, 2).reshape(21, -1) * g + b
    x = resample_poly(x.clip(-c["clip"], c["clip"]), 1, 2, axis=-1)
    start = max(0, center - left * s // 2 - length // 2)
    x = x[:, start : start + length]
    if x.shape[-1] < 400:
        return np.empty((0, 21, 400), dtype="f")
    w = np.lib.stride_tricks.sliding_window_view(x, 400, axis=1)[:, ::step].transpose(
        1, 0, 2
    )
    return w[np.isfinite(w).all((1, 2)) & (w.std(-1).min(1) > 1e-5)].astype("f")


def cache(c):
    start = time.time()
    report = (
        "# Preprocessing\n\nCentral nonoverlapping four-second windows, up to %d per recording. EDF digital calibration to µV then ±%g µV clipping, SciPy polyphase FIR decimation by two. No additional filtering. Reject nonfinite windows or any channel SD ≤ 1e-5 µV. Train-only channel statistics stored in stats.npz.\n"
        % (c["windows"], c["clip"])
    )
    for split in ("train", "validation", "test"):
        df = pd.read_csv("data/manifests/" + split + ".csv")
        meta = []
        bad = []
        path = "data/cache/" + split
        with open(path + ".bin", "wb") as f:
            for r in df.itertuples():
                w = windows(r.path, c)
                w.tofile(f)
                if not len(w):
                    bad.append(r.recording)
                meta.extend([(r.recording, r.label)] * len(w))
        m = pd.DataFrame(meta, columns=["recording", "label"])
        m.to_csv(path + ".csv", index=False)
        x = np.memmap(path + ".bin", "f", "r+", shape=(len(m), 21, 400))
        if split == "train":
            a = z = 0
            for i in range(0, len(x), 512):
                u = x[i : i + 512].astype(float)
                a += u.sum((0, 2))
                z += (u * u).sum((0, 2))
            mu = a[:, None] / (len(x) * 400)
            sd = np.sqrt(z[:, None] / (len(x) * 400) - mu**2)
            np.savez("data/cache/stats.npz", mu=mu, sd=sd)
        for i in range(0, len(x), 512):
            x[i : i + 512] = (x[i : i + 512] - mu) / sd
        x.flush()
        report += f'\n{split} windows by label {m.label.value_counts().to_dict()}, rejected recordings {bad}, missing windows {len(df)*c["windows"]-len(m)}.\n'
        print(report, flush=True)
    Path("reports/PREPROCESSING_REPORT.md").write_text(
        report + f"\nElapsed {time.time()-start:.1f} s"
    )
