from preprocessing.dataset import *

for split in ["train", "validation", "test"]:
    x, m = data(split)
    assert len(m) == len(x)
    for i in range(0, len(x), 512):
        assert np.isfinite(x[i : i + 512]).all()
    print(split, len(x), m.recording.nunique())
    if split == "train":
        assert abs(x.mean((0, 2), dtype=float)).max() < 0.0001
    if split == "test":
        assert m.recording.nunique() == 185
