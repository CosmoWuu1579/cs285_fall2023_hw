import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
OUT_DIR = os.path.join(HERE, "figures")  # all pngs go here


def load_scalar(run_dir, tag):
    """Return (steps, values) logged under `tag`. In hw3 the step IS the env step."""
    ea = EventAccumulator(run_dir, size_guidance={"scalars": 0})  # 0 = keep every point
    ea.Reload()
    events = ea.Scalars(tag)
    return [e.step for e in events], [e.value for e in events]


def find_runs(pattern):
    """Return all data folders matching `pattern`, e.g. 'hw3_dqn_dqn_CartPole-v1_*'.
    Seeds aren't in the folder name, so several seeds of one config all match.
    Sorted oldest -> newest, so [-1] is your latest run."""
    matches = sorted(glob.glob(os.path.join(DATA_DIR, pattern)), key=os.path.getmtime)
    assert matches, f"no runs found for {pattern}"
    return matches


def smooth(y, k):
    """k-point moving average (k=1 means no smoothing)."""
    if k <= 1 or len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def plot_curves(curves, tag, ylabel, title, out_file, k=1):
    """curves: list of (run_dir, label, color). Plots `tag` vs env steps.
    Pass label=None for repeat seeds so the legend shows each group once."""
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.figure()
    for run_dir, label, color in curves:
        x, y = load_scalar(run_dir, tag)
        y = smooth(y, k)
        plt.plot(x[len(x) - len(y):], y, label=label, color=color)
    plt.xlabel("Env Steps")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.savefig(os.path.join(OUT_DIR, out_file))
    plt.close()
