"""Locked classifier repeats, sharing seed-42 data, GANs and split."""

from pathlib import Path
import sys, os, json, yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
os.chdir(root)
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="3", MPLBACKEND="Agg")
from training.train_classifier import run, pd, plt


def repeat(c):
    records = []
    for seed in [c["seed"], *c["classifier_repeats"]]:
        folder = root if seed == c["seed"] else root / "repeats" / str(seed)
        for sub in [
            "outputs/plots",
            "outputs/metrics",
            "outputs/comparisons",
            "checkpoints/classifiers",
        ]:
            (folder / sub).mkdir(exist_ok=True, parents=True)
        for sub in ["data", "outputs/generated_samples"]:
            if not (folder / sub).exists():
                (folder / sub).symlink_to(root / sub)
        out = folder / "outputs/metrics/classification.json"
        if not out.exists() or len(json.loads(out.read_text())) < 4:
            os.chdir(folder)
            print("Starting classifier seed", seed, flush=True)
            try:
                run(c | dict(seed=seed))
            finally:
                os.chdir(root)
                plt.close("all")
        for key, row in json.loads(out.read_text()).items():
            records.append(dict(seed=seed, condition=key, **row))
        df = pd.DataFrame(records)
        df.to_csv("outputs/comparisons/all_seeds.csv", index=False)
        Path("outputs/metrics/repeats.json").write_text(
            json.dumps(
                {
                    str(s): ("completed" if s in df.seed.values else "pending")
                    for s in [c["seed"], *c["classifier_repeats"]]
                },
                indent=2,
            )
        )
    print(
        df.groupby("condition")[["BA", "F1", "AUROC", "seconds"]].agg(["mean", "std"])
    )


if __name__ == "__main__":
    repeat(yaml.safe_load(open("configs/default.yaml")))
