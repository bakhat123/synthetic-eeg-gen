"""Summarize all classifier seeds, keeping the primary evaluation separate."""

from scripts.generate_report import *


def consolidate():
    d = pd.read_csv("outputs/comparisons/all_seeds.csv")
    keys = ["BA", "F1", "recall", "specificity", "AUROC", "precision", "accuracy"]
    summary = d.groupby("condition")[keys].mean()
    spread = d.groupby("condition")[keys].std()
    summary.to_csv("outputs/comparisons/means.csv")
    spread.to_csv("outputs/comparisons/std.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, k, title in zip(axes, ["BA", "F1"], ["Balanced accuracy", "Macro-F1"]):
        for s, r in d.groupby("seed"):
            ax.plot(r.condition, r[k], marker="o", alpha=0.7, label=f"Seed {s}")
        ax.plot(
            summary.index, summary[k], color="#182238", marker="D", lw=2.5, label="Mean"
        )
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Official evaluation score")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    plot("classifier_seeds")
    repeats = (
        "\n\n## Classifier repeats\nOne GAN seed and one recording split. Three paired classifier seeds share synthetic samples. Scores use all 185 official evaluation recordings. Variation across these seeds does not measure GAN or population uncertainty.\n\nMeans"
        + table(summary)
        + "Sample standard deviations"
        + table(spread)
        + "Individual runs"
        + table(d[["seed", "condition", "BA", "F1", "AUROC", "seconds", "matrix"]])
        + f"Total classifier training and validation time {d.seconds.sum():.1f} seconds. Thresholds and validation scores in outputs/comparisons/all_seeds.csv.\n"
    )
    for k in ["CLASSIFICATION_RESULTS", "FINAL_EXPERIMENT_REPORT"]:
        p = Path("reports/" + k + ".md")
        p.write_text(p.read_text().split("## Classifier repeats")[0].rstrip() + repeats)
    print(summary.round(4))


if __name__ == "__main__":
    consolidate()
