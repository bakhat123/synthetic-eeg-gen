from models.classifier import *
from training.train_baseline_gan import save, data, np, time, json, Path, pd
from evaluation.classification_metrics import *
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt


@torch.no_grad()
def predict(net, split):
    net.eval()
    x, m = data(split)
    p = np.concatenate(
        [
            net(torch.tensor(x[i : i + 256], device="cuda")).sigmoid().cpu().numpy()
            for i in range(0, len(x), 256)
        ]
    )
    return aggregate(m, p)


def run(c):
    results = {}
    fig, ax = plt.subplots()
    start = time.monotonic()
    for name in ("E1", "E2", "E3", "E4"):
        torch.manual_seed(c["seed"])
        rng = np.random.default_rng(c["seed"])
        net = classifier().cuda()
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        ck = Path("checkpoints/classifiers") / (name + ".pt")
        x, m = data("train")
        y = m.label.to_numpy()
        pos = np.flatnonzero(y)
        count = round(len(pos) * c["ratio"]) if name != "E1" else 0
        if name == "E4":
            extra = x[np.random.default_rng(c["seed"]).choice(pos, count)]
        elif count:
            extra = np.load(
                "outputs/generated_samples/"
                + ("baseline" if name == "E2" else "triple")
                + "_1.npy",
                mmap_mode="r",
            )[:count]
        labels = torch.tensor(
            np.r_[y, np.ones(count)], device="cuda", dtype=torch.float
        )
        loss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([(len(y) - len(pos)) / len(pos)], device="cuda")
        )
        best = -1
        st = time.monotonic()
        for epoch in range(c["epochs"]):
            net.train()
            order = rng.permutation(len(labels))
            for i in range(0, len(order), 128):
                j = order[i : i + 128]
                a = j >= len(x)
                u = x[j % len(x)]
                if a.any():
                    u[a] = extra[j[a] - len(x)]
                l = loss(net(torch.from_numpy(u).cuda()), labels[j])
                opt.zero_grad()
                l.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
                opt.step()
            v, p = predict(net, "validation")
            auc = sm.roc_auc_score(v, p)
            print(name, epoch, auc, flush=True)
            if auc > best:
                best = auc
                at = epoch
                save(net.state_dict(), ck)
            if (
                epoch - at >= c["patience"]
                or time.monotonic() - st > c["seconds"]["classification"] / 4
            ):
                break
        net.load_state_dict(torch.load(ck))
        v, p = predict(net, "validation")
        f, r, t = roc_curve(v, p)
        threshold = float(t[1:][np.argmax((r - f)[1:])])
        seconds = time.monotonic() - st
        v, p = predict(net, "test")
        results[name] = metrics(v, p, threshold) | dict(
            seconds=seconds,
            extra=count,
            threshold=threshold,
            validation_auc=best,
            epoch=at + 1,
        )
        print(results[name], flush=True)
        pd.DataFrame(dict(label=v, probability=p)).to_csv(
            "outputs/metrics/" + name + ".csv", index=False
        )
        sm.RocCurveDisplay.from_predictions(v, p, ax=ax, name=name)
        disp = sm.ConfusionMatrixDisplay.from_predictions(
            v, p >= threshold, cmap="Blues", colorbar=False
        )
        disp.ax_.set_title(name + " • official evaluation")
        disp.figure_.savefig("outputs/plots/confusion_matrix_" + name + ".png", dpi=240)
        plt.close(disp.figure_)
        Path("outputs/metrics/classification.json").write_text(
            json.dumps(results, indent=2)
        )
    fig.savefig("outputs/plots/roc_comparison.png", dpi=240, bbox_inches="tight")
    df = pd.DataFrame(results).T
    df.to_csv("outputs/comparisons/classification.csv")
    ax = (
        df[["BA", "F1", "AUROC"]]
        .astype(float)
        .plot.bar(rot=0, ylim=(0, 1), title="Recording-level evaluation")
    )
    ax.figure.savefig(
        "outputs/plots/classification_comparison.png", dpi=240, bbox_inches="tight"
    )
