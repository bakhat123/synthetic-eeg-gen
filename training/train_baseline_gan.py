from models.lstm_discriminator import *
from models.transformer_discriminator import *
from training.losses import *
from preprocessing.dataset import *
from pathlib import Path
import time, json, subprocess, gc


def save(obj, p):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(p)


def train(c, name):
    batch = c["batch"]
    while True:
        try:
            return fit(c, name, batch)
        except torch.cuda.OutOfMemoryError:
            if batch <= 8:
                raise
            batch //= 2
            print("OOM, retry", batch, flush=True)
        gc.collect()
        torch.cuda.empty_cache()


def fit(c, name, b):
    torch.manual_seed(c["seed"])
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(c["seed"])
    x, m = data("train")
    idx = [np.where(m.label == j)[0] for j in range(2)]
    g = Generator(c).cuda()
    ds = [
        D(c).cuda() for D in ([CNN] if name == "baseline" else [CNN, LSTM, Transformer])
    ]
    nets = [g, *ds]
    opts = [
        torch.optim.Adam(n.parameters(), lr=c["lr"], betas=c["betas"], fused=True)
        for n in nets
    ]
    counts = {type(n).__name__: sum(p.numel() for p in n.parameters()) for n in nets}
    print(name, counts, flush=True)
    folder = Path("checkpoints") / (
        "baseline_gan" if name == "baseline" else "1g3d_gan"
    )
    ck = folder / "latest.pt"
    step = 0
    elapsed = 0
    fixed = torch.randn(
        16, c["latent"], generator=torch.Generator().manual_seed(123)
    ).cuda()
    if ck.exists():
        state = torch.load(ck, map_location="cpu", weights_only=False)
        for n, s in zip(nets + opts, state["states"]):
            n.load_state_dict(s)
        step = state["step"]
        elapsed = state["seconds"]
        rng.bit_generator.state = state["rng"]
        torch.cuda.set_rng_state(state["cuda"])
    start = time.monotonic() - elapsed
    last = elapsed
    limit = c["seconds"][name]
    y = torch.arange(b, device="cuda") % 2
    amp = torch.cuda.is_bf16_supported()

    def update(loss, i):
        opts[i].zero_grad(set_to_none=True)
        loss.backward()
        v = nn.utils.clip_grad_norm_(nets[i].parameters(), 5, error_if_nonfinite=True)
        opts[i].step()
        return v

    while elapsed < limit:
        step += 1
        log = step == 1 or step % 100 == 0
        ii = np.stack([rng.choice(j, b // 2) for j in idx], 1).ravel()
        real = torch.from_numpy(x[ii]).cuda()
        z = torch.randn(b, c["latent"], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            fake = g(z, y).float()
        row = {}
        total = 0
        for i, (d, w) in enumerate(zip(ds, [1, 0.5, 0.5]), 1):
            key = type(d).__name__
            r, f = d(torch.cat([real, fake.detach()]), y.repeat(2)).chunk(2)
            dl = hinge(r, f)
            dn = update(dl, i)
            d.requires_grad_(False)
            gl = -d(fake, y).mean()
            total = total + w * gl
            if log:
                gn = norm(
                    torch.autograd.grad(gl, list(g.parameters()), retain_graph=True)
                )
                row.update(
                    {
                        key + "_" + k: v.detach().item()
                        for k, v in dict(
                            D=dl, G=gl, real=r.mean(), fake=f.mean(), grad=gn, Dgrad=dn
                        ).items()
                    }
                )
        n = update(total, 0)
        for d in ds:
            d.requires_grad_(True)
        elapsed = time.monotonic() - start
        if log:
            row.update(
                step=step,
                seconds=elapsed,
                G=total.item(),
                grad=n.item(),
                sd=fake.detach().std().item(),
                diversity=fake.detach()[::2].std(0).mean().item(),
                peak=fake.detach().abs().max().item(),
                batch=b,
            )
            with open("logs/" + name + ".jsonl", "a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
        if (
            elapsed - last >= 120
            or step == 1
            or elapsed >= limit
            or step in (1000, 5000, 10000, 20000, 50000, 100000)
        ):
            last = elapsed
            save(
                dict(
                    states=[n.state_dict() for n in nets + opts],
                    step=step,
                    seconds=elapsed,
                    rng=rng.bit_generator.state,
                    cuda=torch.cuda.get_rng_state(),
                ),
                ck,
            )
            g.eval()
            with torch.no_grad():
                np.save(
                    folder / f"preview_{step}.npy",
                    g(fixed, torch.arange(16, device="cuda") % 2).cpu().numpy(),
                )
            g.train()
            if step in (1000, 5000, 10000, 20000, 50000, 100000):
                save(g.state_dict(), folder / f"g_{step}.pt")
            info = dict(
                step=step,
                seconds=elapsed,
                epochs=step * b / len(x),
                peak_MB=torch.cuda.max_memory_allocated() / 1e6,
                params=counts,
                batch=b,
                amp=amp,
                util=subprocess.getoutput(
                    "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader"
                ),
            )
            with open("logs/" + name + "_progress.jsonl", "a") as f:
                print(json.dumps(info), file=f)
            print(info, flush=True)
    save(g.state_dict(), folder / "generator.pt")
