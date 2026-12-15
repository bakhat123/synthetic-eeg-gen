from evaluation.signal_quality import *
from models.classifier import classifier


def table(d):
    return "\n\n```\n" + d.round(4).to_string() + "\n```\n\n"


def write(name, body):
    Path("reports/" + name + ".md").write_text(
        "# " + name.replace("_", " ") + "\n\n" + body
    )


def report(c):
    runs = {}
    summary = []
    for name, tag, title in [
        ("baseline", "baseline", "BASELINE_GAN_RESULTS"),
        ("triple", "1g3d", "1G3D_GAN_RESULTS"),
    ]:
        df = (
            pd.read_json("logs/" + name + ".jsonl", lines=True)
            .drop_duplicates("step", keep="last")
            .set_index("step")
        )
        runs[name] = df
        hist = pd.read_json("logs/" + name + "_progress.jsonl", lines=True)
        h = hist.iloc[-1]
        util = hist.util.str.split().str[0].astype(float).median()
        summary.append(
            dict(
                model=name,
                steps=h.step,
                seconds=h.seconds,
                epochs=h.epochs,
                MB=h.peak_MB,
                median_gpu_percent=util,
            )
        )
        write(
            title,
            str(h.params)
            + "\n\nFinal checkpoint statistics"
            + table(hist.tail(1))
            + "Last 10% of logged steps"
            + table(df.tail(max(1, len(df) // 10)).describe().T),
        )
        for tag2, cols in [
            (tag + "_training_losses", ["G"] + [k for k in df if k.endswith("_D")]),
            ("individual_discriminator_losses", [k for k in df if k.endswith("_D")]),
            ("generator_gradient_balance", [k for k in df if k.endswith("_grad")]),
        ]:
            if name == "baseline" and not tag2.startswith("baseline"):
                continue
            df[cols].rolling(20, min_periods=1).mean().plot(
                figsize=(9, 4), ylabel="20-point moving mean"
            )
            plot(tag2)
    summary = pd.DataFrame(summary)
    summary.to_csv("outputs/comparisons/training.csv", index=False)
    matched = []
    for mode in ["step", "seconds"]:
        lim = min(d.reset_index()[mode].max() for d in runs.values())
        for k, d in runs.items():
            u = d.reset_index()
            u = u[u[mode] <= lim].tail(50)
            matched.append(
                dict(
                    match=mode,
                    model=k,
                    end_step=u.step.max(),
                    end_seconds=u.seconds.max(),
                    **u[["CNN_D", "CNN_G", "sd", "diversity"]].mean().to_dict()
                )
            )
    matched = pd.DataFrame(matched)
    matched.to_csv("outputs/comparisons/matched.csv", index=False)
    f = pd.read_csv("outputs/comparisons/fidelity.csv")
    sig = (
        "512 queries per class and source. EEG amplitudes in µV after one inverse transform. Welch 200 points, half overlap, 100 Hz. JS is Jensen-Shannon distance on normalized PSD, FD uses log channel-band powers. Autocorrelations at 1, 10, 50 and 100 samples. Pair and nearest values are median normalized RMS distances against random pairs and remaining same-class training windows respectively. Real query windows excluded from references. Duplicate counts cover exact repeats within each analyzed array. Distance checks cannot exclude memorization. Plots of spectra, waveforms, bands and correlations show the abnormal class."
        + table(f.T)
    )
    write("SIGNAL_FIDELITY_REPORT", sig)
    a = pd.DataFrame(
        json.loads(Path("outputs/metrics/classification.json").read_text())
    ).T
    cl = (
        "E1 real only, E2 baseline addition, E3 three-critic addition, E4 random oversampling. Matrix rows true, columns predicted, normal first. Classifier parameters "
        + str(sum(p.numel() for p in classifier().parameters()))
        + table(a.drop(columns="matrix").astype(float))
        + table(a[["matrix"]])
    )
    write("CLASSIFICATION_RESULTS", cl)
    win = all(
        a.loc["E3", k] >= max(a.loc["E1", k], a.loc["E2", k]) for k in ["BA", "F1"]
    )
    decision = (
        "Training stability and fidelity require review of traces and spectra. Downstream criterion "
        + ("PASS" if win else "FAIL")
        + ". Hold TUAB pending review."
    )
    write("GO_NO_GO_DECISION", decision)
    train = (
        table(summary)
        + "Shared CNN measures over last 50 observations at common step and wall time. Generator objectives have different scales."
        + table(matched)
    )
    body = "\n\n".join(
        Path("reports/" + k + ".md").read_text()
        for k in [
            "ENVIRONMENT_DISCOVERY",
            "DATASET_AUDIT",
            "PREPROCESSING_REPORT",
            "ARCHITECTURE",
            "TEST_RESULTS",
            "BASELINE_GAN_RESULTS",
            "1G3D_GAN_RESULTS",
        ]
    )
    write(
        "FINAL_EXPERIMENT_REPORT",
        body
        + "\n## Configuration\n"
        + str(c)
        + "\n"
        + train
        + "\n## Signal fidelity\n"
        + sig
        + "\n## Classification\n"
        + cl
        + decision
        + "\n\nSingle-seed feasibility only. Weak recording labels do not validate individual events. See README.md. Run bash scripts/run_experiment.sh from the project directory.",
    )
    write(
        "MID_DEFENSE_SUMMARY",
        "NMT only. Conditional CNN versus CNN + LSTM + Transformer feedback. Single seed."
        + train
        + cl
        + decision
        + "\n\nFigures in outputs/plots/psd_comparison.png and outputs/plots/classification_comparison.png.",
    )
