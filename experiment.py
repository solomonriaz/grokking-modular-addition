"""Grokking on (a + b) mod 113: when it happens, and what the network learns.

    python experiment.py train-wd        # weight-decay sweep, ~1 h on an M4 GPU
    python experiment.py train-fraction  # training-fraction sweep (run alongside)
    python experiment.py analyze         # Fourier analysis, writes metrics.json

Training writes data/*.pt (not tracked). Every number in the README comes
from metrics.json.
"""
import json
import pathlib
import sys

import torch

from src.train import train_runs

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data"
P = 113
STEPS = 25_000
MAIN = dict(fraction=0.3, weight_decay=1.0)  # Nanda et al. (2023)'s setting
MAIN_SEEDS = (0, 1, 2)
WEIGHT_DECAYS = (0.0, 0.03, 0.1, 0.3, 1.0, 3.0)
FRACTIONS = (0.2, 0.25, 0.4, 0.5, 0.7)


def device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def save(results, name):
    DATA.mkdir(exist_ok=True)
    torch.save(results, DATA / f"{name}.pt")


def train_wd(dev):
    runs = []
    for wd in WEIGHT_DECAYS:
        seeds = MAIN_SEEDS if wd == MAIN["weight_decay"] else MAIN_SEEDS[:2]
        for s in seeds:
            runs.append(dict(name=f"wd={wd},seed={s}", seed=s, fraction=MAIN["fraction"],
                             weight_decay=wd, checkpoint=wd == MAIN["weight_decay"]))
    save(train_runs(runs, P, STEPS, dev, checkpoint_every=250, stop_after_grok=2000), "wd")


def train_fraction(dev):
    results = {}
    for frac in FRACTIONS:
        runs = [dict(name=f"fraction={frac},seed={s}", seed=s, fraction=frac,
                     weight_decay=MAIN["weight_decay"]) for s in MAIN_SEEDS[:2]]
        results.update(train_runs(runs, P, STEPS, dev, stop_after_grok=2000))
        save(results, "fraction")


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    torch.manual_seed(0)
    if part == "train-wd":
        train_wd(sys.argv[2] if len(sys.argv) > 2 else device())
    elif part == "train-fraction":
        train_fraction(sys.argv[2] if len(sys.argv) > 2 else device())
    elif part == "analyze":
        from src.report import write_metrics
        write_metrics(DATA, ROOT / "metrics.json", P, MAIN, MAIN_SEEDS)
    else:
        sys.exit(__doc__)
