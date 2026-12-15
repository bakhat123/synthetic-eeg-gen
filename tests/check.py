from preprocessing.preprocess_nmt import *
from models.lstm_discriminator import *
from models.transformer_discriminator import *
from models.classifier import classifier
from training.losses import *
from evaluation.classification_metrics import *
import mne


def smoke(c):
    c = c | yaml.safe_load(open("configs/smoke_test.yaml"))
    torch.manual_seed(c["seed"])
    ps = list(discover(c["root"]))
    assert len(ps) == 2417
    for p, y in [ps[0], ps[-1]] + [a for a in ps if header(a[0])[1] != 200]:
        w = windows(p, c)
        if header(p)[0] < 4:
            assert len(w) == 0
            continue
        if header(p)[0] < 20:
            continue
        assert w.shape == (4, 21, 400), p
        raw = mne.io.read_raw_edf(p, verbose="ERROR")
        assert [x.upper() for x in raw.ch_names] == channels.split()
        mid = raw.n_times // 4 * 2
        ref = resample_poly(
            raw.get_data(start=mid - 1600, stop=mid + 1600, units="uV").clip(-500, 500),
            1,
            2,
            axis=-1,
        )
        np.testing.assert_allclose(w[1], ref[:, 400:800], atol=0.001)
        print(p.name, "MNE agreement")
    w = windows(ps[0][0], c)
    df = pd.concat(
        [
            pd.read_csv("data/manifests/" + k + ".csv")
            for k in ["train", "validation", "test"]
        ]
    )
    assert (
        df.recording.is_unique
        and len(df) == len(ps)
        and df.split.eq("test").sum() == 185
    )
    m = w.mean((0, 2))[:, None]
    s = w.std((0, 2))[:, None]
    np.testing.assert_allclose((w - m) / s * s + m, w, atol=0.001)
    x = torch.tensor((w - m) / s, device="cuda")
    y = torch.arange(4, device="cuda") % 2
    g = Generator(c).cuda()
    z = torch.randn(4, c["latent"], device="cuda")
    fake = g(z, y)
    assert fake.shape == x.shape
    for D in (CNN, LSTM, Transformer):
        d = D(c).cuda()
        r, f = d(torch.cat([x, fake]), y.repeat(2)).chunk(2)
        loss = hinge(r, f)
        assert loss.isfinite()
        grad = norm(
            torch.autograd.grad(-f.mean(), list(g.parameters()), retain_graph=True)
        )
        assert grad.isfinite() and grad > 0
        print(D.__name__, loss.item(), grad.item())
    torch.save(g.state_dict(), "logs/smoke.pt")
    g.load_state_dict(torch.load("logs/smoke.pt"))
    torch.testing.assert_close(fake, g(z, y))
    p = classifier().cuda()(x).sigmoid().detach().cpu().numpy()
    a, b = aggregate(pd.DataFrame(dict(recording=[1, 1, 2, 2], label=[0, 0, 1, 1])), p)
    assert len(a) == 2 and np.isfinite(metrics(a, b, 0.5)["BA"])
    print(
        "PASS discovery, EDF, split, scaling, CUDA, gradients, checkpoint, synthesis and recording evaluation"
    )


if __name__ == "__main__":
    smoke(yaml.safe_load(open("configs/default.yaml")))
