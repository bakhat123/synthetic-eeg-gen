from pathlib import Path
import pandas as pd


def discover(root):
    root = Path(root)
    a = pd.read_csv(root / "Labels.csv").set_index("recordname")
    b = pd.read_csv(root / "path_label_ref.csv")
    b.index = b.paths.map(lambda p: Path(p).name)
    assert (
        a.index.is_unique
        and b.index.is_unique
        and (a.label.eq("abnormal").astype(int) == b.loc[a.index].labels).all()
    )
    paths = list(root.glob("*/*/*.edf"))
    assert len(paths) == len(a) == len(set(p.name for p in paths)) and set(
        a.index
    ) == set(b.index)
    for p in sorted(paths):
        row = a.loc[p.name]
        assert row.loc["loc"] == p.parent.name and row.label == p.parent.parent.name
        yield p, int(row.label == "abnormal")
