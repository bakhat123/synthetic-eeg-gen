from evaluation.spectral_analysis import *
from evaluation.diversity import *
from evaluation.memorization import nearest
from models.generator import Generator, torch
from preprocessing.dataset import data, pd
from scipy.spatial.distance import jensenshannon
from pathlib import Path
import matplotlib.pyplot as plt, json


def plot(name):
    plt.tight_layout()
    plt.savefig("outputs/plots/" + name + ".png", dpi=250, bbox_inches="tight")
    plt.close()


@torch.no_grad()
def generate(c, n):
    for name, folder in [("baseline", "baseline_gan"), ("triple", "1g3d_gan")]:
        g = Generator(c).cuda().eval()
        g.load_state_dict(torch.load("checkpoints/" + folder + "/generator.pt"))
        torch.manual_seed(c["seed"] + 1)
        for y in (0, 1):
            a = np.concatenate(
                [
                    g(
                        torch.randn(128, c["latent"], device="cuda"),
                        torch.full((128,), y, device="cuda"),
                    )
                    .cpu()
                    .numpy()
                    for _ in range((n + 127) // 128)
                ]
            )[:n]
            assert np.isfinite(a).all()
            np.save(f"outputs/generated_samples/{name}_{y}.npy", a)


def evaluate(c):
    x, m = data("train")
    n = max(512, round(c["ratio"] * m.label.sum()))
    generate(c, n)
    stats = np.load("data/cache/stats.npz")
    mu = stats["mu"]
    sd = stats["sd"]
    rng = np.random.default_rng(c["seed"])
    rows = []
    channels = []
    dist = []
    for y in [0, 1]:
        idx = rng.permutation(np.where(m.label == y)[0])
        ref = idx[512:]
        psds = {}
        corrs = {}
        waves = {}
        for name in ["real", "baseline", "triple"]:
            raw = (
                x[idx[:512]]
                if name == "real"
                else np.load(f"outputs/generated_samples/{name}_{y}.npy")
            )
            duplicates = len(raw) - len(set(hash(v.tobytes()) for v in raw))
            z = raw[:512]
            nn = nearest(z, x, ref)
            pair = pairs(z)
            for k, vals in [("nearest_neighbor", nn), ("diversity", pair)]:
                dist.extend(dict(label=y, model=name, metric=k, value=v) for v in vals)
            u = z * sd + mu
            f, p, b, slope = spectral(u)
            psds[name] = p
            waves[name] = u[0, :4]
            corr = np.mean([np.corrcoef(a) for a in u], 0)
            corrs[name] = corr
            center = u - u.mean(-1, keepdims=True)
            ac = [
                (center[:, :, lag:] * center[:, :, :-lag]).mean() / center.var()
                for lag in [1, 10, 50, 100]
            ]
            feats = np.log(b + 1e-12).reshape(len(u), -1)
            if name == "real":
                base = feats
            row = dict(
                label=y,
                model=name,
                mean=u.mean(),
                std=u.std(),
                p2p=np.ptp(u, axis=2).mean(),
                rms=np.sqrt((u * u).mean()),
                slope=slope,
                JS=jensenshannon(p[1:91], psds["real"][1:91]),
                corr_mae=np.abs(corr - corrs["real"]).mean(),
                FD=frechet(base, feats),
                pair=np.median(pair),
                nearest=np.median(nn),
                minimum=nn.min(),
                duplicates=duplicates,
            )
            row.update(zip(["ac1", "ac10", "ac50", "ac100"], ac))
            row.update(zip(bands, b.mean((0, 1))))
            row.update(
                zip(
                    ["rel_" + k for k in bands],
                    (b / b.sum(-1, keepdims=True)).mean((0, 1)),
                )
            )
            rows.append(row)
            for j, a in enumerate(u.transpose(1, 0, 2)):
                channels.append(
                    [
                        y,
                        name,
                        j,
                        a.mean(),
                        a.std(),
                        *np.percentile(a, [1, 25, 50, 75, 99]),
                    ]
                )
        if y:
            for tag, names in dict(
                real_eeg_samples=["real"],
                baseline_generated_eeg=["baseline"],
                **{
                    "1g3d_generated_eeg": ["triple"],
                    "real_vs_baseline_eeg": ["real", "baseline"],
                    "real_vs_1g3d_eeg": ["real", "triple"],
                },
            ).items():
                fig, axes = plt.subplots(4, 1, figsize=(10, 6), sharex=True)
                for j, ax in enumerate(axes):
                    for key in names:
                        ax.plot(np.arange(400) / 100, waves[key][j], lw=0.8, label=key)
                    ax.set_ylabel(["FP1", "FP2", "F3", "F4"][j] + " µV")
                axes[0].legend(ncol=2)
                axes[-1].set_xlabel("Time (s)")
                plot(tag)
            for key, p in psds.items():
                plt.semilogy(f[1:], p[1:], label=key)
            plt.legend()
            plt.xlabel("Hz")
            plt.ylabel("Welch PSD (µV²/Hz)")
            plot("psd_comparison")
            fig, axes = plt.subplots(1, 3, figsize=(11, 4))
            for ax, (key, a) in zip(axes, corrs.items()):
                im = ax.imshow(a, vmin=-1, vmax=1, cmap="RdBu_r")
                ax.set_title(key)
                fig.colorbar(im, ax=ax, shrink=0.6)
            plot("channel_correlation_comparison")
    df = pd.DataFrame(rows)
    df.to_csv("outputs/comparisons/fidelity.csv", index=False)
    df.to_json("outputs/metrics/fidelity.json", orient="records", indent=2)
    df.query("label==1").set_index("model")[list(bands)].T.plot.bar(
        logy=True, rot=0, ylabel="Band power (µV²)"
    )
    plot("bandpower_comparison")
    pd.DataFrame(
        channels, columns="label model channel mean std p1 p25 p50 p75 p99".split()
    ).to_csv("outputs/comparisons/amplitude.csv", index=False)
    t = pd.DataFrame(dist)
    t.to_csv("outputs/comparisons/distances.csv", index=False)
    for k, g in t.groupby("metric"):
        g.boxplot(column="value", by=["label", "model"], rot=25)
        plt.suptitle("")
        plt.title(k.replace("_", " "))
        plt.ylabel("RMS distance (z units)")
        plot(k + "_comparison")
