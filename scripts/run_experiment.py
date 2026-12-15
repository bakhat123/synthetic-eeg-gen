import sys, os, argparse, time, yaml, traceback, json
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.getcwd())
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="3", MPLBACKEND="Agg")
from tests.check import smoke, audit, cache
from training.train_1g3d_gan import train, triple


def fidelity(c):
    from evaluation.signal_quality import evaluate

    evaluate(c)
    from evaluation.exact_copy import check
    from evaluation.trajectory import trajectory

    check()
    trajectory(c)
    from evaluation.reference import reference

    reference()


def classification(c):
    from training.train_classifier import run

    run(c)
    from scripts.repeat_classifiers import repeat

    repeat(c)


def reports(c):
    from scripts.generate_report import report

    report(c)
    from scripts.consolidate import consolidate
    from scripts.check_results import verify

    consolidate()
    verify()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--config", default="configs/default.yaml")
    a.add_argument("--resume", action="store_true")
    args = a.parse_args()
    c = yaml.safe_load(open(args.config))
    stages = dict(
        audit=audit,
        smoke=smoke,
        cache=cache,
        baseline=lambda c: train(c, "baseline"),
        triple=triple,
        fidelity=fidelity,
        classification=classification,
        reports=reports,
    )
    path = Path("progress.json")
    state = dict.fromkeys(stages, "pending")
    if path.exists():
        assert args.resume, "Use --resume"
        state.update(json.loads(path.read_text()))

    def status(k, s):
        state[k] = s
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(path)
        with open("logs/history", "a") as f:
            print(time.ctime(), k, s, file=f)
        print(time.ctime(), k, s, flush=True)

    for k, fn in stages.items():
        if state[k] == "completed":
            continue
        status(k, "running")
        try:
            fn(c)
        except BaseException:
            status(k, "failed")
            raise
        status(k, "completed")


if __name__ == "__main__":
    main()
