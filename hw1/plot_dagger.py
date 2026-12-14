"""Plot DAgger learning curves for Ant-v4 and Hopper-v4, with expert and BC reference lines.

Reads data/q2_dagger_<task>_*/ (DAgger) and data/q1_bc_<task>_<Env>_*/ (BC, from Q1),
and saves dagger_curves.png. Run from the hw1 folder:  python plot_dagger.py
"""
import glob
import os

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

SERIES = "#257de0"   # DAgger curve
BC = "#f47230"       # BC reference line
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

TASKS = [("ant", "Ant-v4"), ("hopper", "Hopper-v4")]


def load(pattern):
    matches = sorted(glob.glob(os.path.join(DATA, pattern)))
    if not matches:
        raise FileNotFoundError(f"no run matching {pattern}")
    ea = EventAccumulator(matches[-1])  # most recent run
    ea.Reload()
    return ea


def series(ea, tag):
    return [(e.step, e.value) for e in ea.Scalars(tag)]


fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200)
fig.patch.set_facecolor("white")

for ax, (short, env) in zip(axes, TASKS):
    dagger = load(f"q2_dagger_{short}_{env}_*")
    bc = load(f"q1_bc_{short}_{env}_*")

    mean = series(dagger, "Eval_AverageReturn")
    std = series(dagger, "Eval_StdReturn")
    iters = [s for s, _ in mean]
    means = [v for _, v in mean]
    stds = [v for _, v in std]
    expert = dagger.Scalars("Initial_DataCollection_AverageReturn")[0].value
    bc_ret = bc.Scalars("Eval_AverageReturn")[-1].value

    print(f"{env}: expert {expert:.1f}, BC {bc_ret:.1f}")
    for i, m, s in zip(iters, means, stds):
        print(f"  iter {i}: {m:8.1f} ± {s:6.1f}  ({100 * m / expert:5.1f}% of expert)")

    ax.axhline(expert, color=INK_2, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1,
               label=f"Expert ({expert:.0f})")
    ax.axhline(bc_ret, color=BC, linestyle=(0, (1, 2)), linewidth=2, zorder=1,
               label=f"BC ({bc_ret:.0f})")
    ax.errorbar(iters, means, yerr=stds, color=SERIES, linewidth=2, marker="o",
                markersize=6, markeredgecolor="white", markeredgewidth=1.5,
                capsize=3, elinewidth=1.2, zorder=3, label="DAgger (mean ± std)")

    top = max(expert, max(m + s for m, s in zip(means, stds)))
    ax.set_ylim(0, top * 1.12)
    ax.set_xticks(iters)
    ax.set_xlabel("DAgger iteration", color=INK_2)
    ax.set_ylabel("Eval average return", color=INK_2)
    ax.set_title(env, color=INK, fontsize=11, loc="left")

    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    leg = ax.legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=0.95,
                    edgecolor=GRID)
    for t in leg.get_texts():
        t.set_color(INK)

fig.tight_layout()
out = os.path.join(HERE, "dagger_curves.png")
fig.savefig(out)
print("saved", out)
