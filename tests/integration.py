import os, sys, yaml
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from training.train_baseline_gan import train
from evaluation.signal_quality import evaluate
from training.train_classifier import run

c = yaml.safe_load(open("configs/default.yaml"))
c.update(epochs=1, ratio=0.01)
c["seconds"].update(baseline=2, triple=3)
os.chdir("logs/integration")
from preprocessing.dataset import data
import preprocessing.dataset as ds

# use only train and validation during integration
import training.train_classifier as cl

cl.data = lambda split: data("validation" if split == "test" else split)
for k in ["baseline", "triple"]:
    train(c, k)
c["seconds"]["triple"] = 4
train(c, "triple")
evaluate(c)
run(c)
