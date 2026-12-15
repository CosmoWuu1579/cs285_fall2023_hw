import glob
import os

import matplotlib.pyplot as plt
import numpy as np

from plot_cartpole import DATA_DIR, load_scalar

ENV = "LunarLander-v2"
LAMBDAS = ["0", "0.95", "0.98", "0.99", "1"]
SMOOTH = 10  # moving-average window, in iterations


def find_run(exp_name):
    """Return the data folder for one LunarLander experiment."""
    matches = glob.glob(os.path.join(DATA_DIR, f"q2_pg_{exp_name}_{ENV}_*"))
    assert len(matches) == 1, f"expected 1 run for {exp_name}, found {matches}"
    return matches[0]


if __name__ == "__main__":
    plt.figure()
    for lam in LAMBDAS:
        run_dir = find_run(f"lunar_lander_lambda{lam}")
        x = load_scalar(run_dir, "Train_EnvstepsSoFar")
        y = load_scalar(run_dir, "Eval_AverageReturn")
        # Raw curve, faint, plus a 10-iteration moving average on top.
        line, = plt.plot(x, y, alpha=0.2)
        k = SMOOTH
        y_smooth = np.convolve(y, np.ones(k) / k, mode="valid")
        plt.plot(x[k - 1:], y_smooth, color=line.get_color(), label=f"λ = {lam}")
    plt.xlabel("Train Env Steps So Far")
    plt.ylabel(f"Eval Average Return ({SMOOTH}-iter moving avg)")
    plt.title("LunarLander: GAE λ sweep")
    plt.legend()
    plt.savefig("lunar_lander_lambda.png")
    plt.close()
