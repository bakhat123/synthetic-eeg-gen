from pathlib import Path
import pandas as pd, numpy as np, json
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score


def verify():
    df = pd.read_csv("outputs/comparisons/all_seeds.csv")
    assert len(df) == 12 and not df.duplicated(["seed", "condition"]).any()
    for r in df.itertuples():
        folder = Path(".") if r.seed == 42 else Path("repeats") / str(r.seed)
        a = pd.read_csv(
            folder / "outputs/metrics" / f"{r.condition}.csv",
            float_precision="round_trip",
        )
        assert len(a) == 185 and a.label.sum() == 90
        pred = a.probability >= r.threshold
        assert np.isclose(r.BA, balanced_accuracy_score(a.label, pred))
        assert np.isclose(r.F1, f1_score(a.label, pred, average="macro"))
        assert (
            folder / "checkpoints/classifiers" / f"{r.condition}.pt"
        ).stat().st_size > 0
    for key in ["baseline_gan", "1g3d_gan"]:
        assert (Path("checkpoints") / key / "generator.pt").is_file()
    for p in Path("outputs/plots").glob("*.png"):
        with Image.open(p) as im:
            im.verify()
    assert len(list(Path("outputs/plots").glob("*.png"))) >= 19
    assert (
        np.isfinite(
            pd.read_csv("outputs/comparisons/fidelity.csv").drop(columns="model")
        )
        .all()
        .all()
    )
    print(
        "PASS 12 recording-level evaluations, 185 recordings each, independently recomputed BA and macro-F1, model files present, plots readable, finite signal metrics."
    )


if __name__ == "__main__":
    verify()
