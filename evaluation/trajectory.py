from evaluation.signal_quality import *
import yaml


@torch.no_grad()
def trajectory(c=None):
    c = c or yaml.safe_load(open("configs/default.yaml"))
    s = np.load("data/cache/stats.npz")
    x, m = data("train")
    rows = []
    for label in [0, 1]:
        idx = np.random.default_rng(42).choice(
            np.where(m.label == label)[0], 256, replace=False
        )
        for key, folder in [
            ("real", None),
            ("baseline", "baseline_gan"),
            ("triple", "1g3d_gan"),
        ]:
            if folder:
                d = Path("checkpoints") / folder
                paths = sorted(d.glob("g_*.pt")) + list(d.glob("generator.pt"))
            else:
                paths = [None]
            for path in paths:
                if path:
                    g = Generator(c).eval()
                    g.load_state_dict(torch.load(path, map_location="cpu"))
                    torch.manual_seed(43)
                    a = g(
                        torch.randn(256, c["latent"]), torch.full((256,), label)
                    ).numpy()
                else:
                    a = x[idx]
                u = a * s["sd"] + s["mu"]
                f, p, b, slope = spectral(u)
                if not path:
                    base = p
                rows.append(
                    dict(
                        label=label,
                        model=key,
                        checkpoint=path.stem if path else "real",
                        sd=u.std(),
                        JS=jensenshannon(base[1:91], p[1:91]),
                        slope=slope,
                        pair=np.median(pairs(a)),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv("outputs/comparisons/trajectory.csv", index=False)
    print(df.round(4))


if __name__ == "__main__":
    trajectory()
