"""Exact float32 match against all cached train windows, across labels."""

from preprocessing.dataset import data
from pathlib import Path
import hashlib, numpy as np, json


def hashes(x):
    return {hashlib.sha256(a.tobytes()).digest() for a in x}


def check():
    train, m = data("train")
    ref = hashes(train)
    out = dict(train_repeats=len(train) - len(ref))
    for path in Path("outputs/generated_samples").glob("*.npy"):
        x = np.load(path, mmap_mode="r")
        h = hashes(x)
        out[path.stem] = dict(
            samples=len(x), repeats=len(x) - len(h), train_matches=len(h & ref)
        )
    print(out)
    Path("outputs/metrics/exact.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    check()
