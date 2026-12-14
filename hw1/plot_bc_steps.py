"""Plot BC performance on Hopper-v4 vs. number of training steps.

Reads the TensorBoard logs in data/q1_bc_hopper_steps*/ and saves bc_hopper_steps.png.
Run from the hw1 folder:  python plot_bc_steps.py
"""
import glob
import os
import re

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

EXPERT_RETURN = 3717.5  # mean return of the Hopper expert data (from the full-data BC run)

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = "#257de0"   # line + markers
INK = "#191919"      # primary text
INK_2 = "#666666"    # axes, ticks, reference line
GRID = "#e6e6e6"


def last_scalar(ea, tag):
    return ea.Scalars(tag)[-1].value


rows = []
for d in glob.glob(os.path.join(HERE, "data", "q1_bc_hopper_steps*")):
    steps = int(re.search(r"steps(\d+)_", os.path.basename(d)).group(1))
    ea = EventAccumulator(d)
    ea.Reload()
    rows.append((
        steps,
        last_scalar(ea, "Eval_AverageReturn"),
        last_scalar(ea, "Eval_StdReturn"),
        last_scalar(ea, "Eval_AverageEpLen"),
    ))
rows.sort()

print(f"{'steps':>6} {'mean':>9} {'std':>8} {'ep_len':>7} {'% expert':>9}")
for s, m, sd, L in rows:
    print(f"{s:>6} {m:>9.1f} {sd:>8.1f} {L:>7.1f} {100 * m / EXPERT_RETURN:>8.1f}%")

steps = [r[0] for r in rows]
means = [r[1] for r in rows]
stds = [r[2] for r in rows]

fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
fig.patch.set_facecolor("white")

ax.axhline(EXPERT_RETURN, color=INK_2, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
ax.text(steps[0], EXPERT_RETURN, f"Expert ({EXPERT_RETURN:.0f})", color=INK_2,
        fontsize=9, va="bottom", ha="left")

ax.errorbar(steps, means, yerr=stds, color=SERIES, linewidth=2, marker="o",
            markersize=6, markeredgecolor="white", markeredgewidth=1.5,
            capsize=3, elinewidth=1.2, zorder=3)

ax.set_xscale("log")
ax.set_xticks(steps)
ax.set_xticklabels([str(s) for s in steps])
ax.minorticks_off()
ax.set_ylim(bottom=0, top=EXPERT_RETURN * 1.12)

ax.set_xlabel("Training steps (num_agent_train_steps_per_iter, log scale)", color=INK_2)
ax.set_ylabel("Eval average return", color=INK_2)
ax.set_title("BC on Hopper-v4: return vs. training steps", color=INK, fontsize=11,
             loc="left")

ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(INK_2)
ax.tick_params(colors=INK_2, labelsize=9)

fig.tight_layout()
out = os.path.join(HERE, "bc_hopper_steps.png")
fig.savefig(out)
print("saved", out)
