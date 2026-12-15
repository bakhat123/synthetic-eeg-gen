from preprocessing.discover_dataset import *
from sklearn.model_selection import train_test_split
import numpy as np, hashlib, time, yaml

channels = "FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 FZ PZ CZ A1 A2"


def header(p):
    with open(p, "rb") as f:
        h = f.read(5632)
    assert int(h[252:256]) == 21 and int(h[184:192]) == 5632

    def fields(i, w, t=float):
        return [
            t(h[j : j + w].decode().strip())
            for j in range(256 + i * 21, 256 + (i + w) * 21, w)
        ]

    assert fields(0, 16, str) == channels.split() and fields(96, 8, str) == ["uV"] * 21
    n = int(h[236:244])
    d = float(h[244:252])
    s = fields(216, 8, int)
    assert (
        len(set(s)) == 1
        and np.isclose(s[0] / d, 200)
        and p.stat().st_size == 5632 + 42 * n * s[0]
    ), (p, n, d, s[0])
    lo, hi, a, b = [np.array(fields(i, 8))[:, None] for i in (104, 112, 120, 128)]
    gain = (hi - lo) / (b - a)
    return n * s[0] / 200, s[0], gain, lo - a * gain, h[8:88]


def audit(c):
    rows = []
    ids = set()
    start = time.time()
    for p, y in discover(c["root"]):
        dur, s, _, _, pid = header(p)
        ids.add(pid)
        with p.open("rb") as f:
            f.seek(5632)
            sha = hashlib.sha256(f.read()).hexdigest()
        rows.append(
            dict(
                recording=p.stem,
                subject="",
                path=str(p),
                label=y,
                duration=dur,
                channels=channels,
                split="test" if p.parent.name == "eval" else "train",
                sha=sha,
            )
        )
        if len(rows) % 300 == 0:
            print(len(rows), flush=True)
    df = pd.DataFrame(rows)
    tr = df.query("split=='train'")
    assert df.sha.is_unique, df[df.sha.duplicated(False)]
    _, v = train_test_split(
        tr.index, test_size=0.15, stratify=tr.label, random_state=c["seed"]
    )
    df.loc[v, "split"] = "validation"
    for k, g in df.groupby("split"):
        g.to_csv("data/manifests/" + k + ".csv", index=False)
    out = f"""# NMT audit
{len(df)} recordings, {df.label.sum()} abnormal. Both CSV mappings and directory assignments agree including the historical 30 corrections. No missing files, invalid sizes or identical SHA256 signal payloads. EDF patient field has {len(ids)} distinct values. No verified subject keys. Recording split with stratified 15% validation and official eval held out. Subject leakage remains possible.
All headers show 200 Hz and µV with ordered channels {channels}.

```
{df.groupby(['split','label']).duration.agg(['size','min','median','max'])}
```

Estimated cache {len(df)*c['windows']*8400*4/1e9:.3f} GB plus metadata. Audit seconds {time.time()-start:.2f}.
"""
    print(out)
    Path("reports/DATASET_AUDIT.md").write_text(out)


if __name__ == "__main__":
    audit(yaml.safe_load(open("configs/default.yaml")))
