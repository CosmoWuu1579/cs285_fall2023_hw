import os

import matplotlib.pyplot as plt

from plot_utils import OUT_DIR, find_runs, load_scalar, smooth

SMOOTH = 20  # train_return is logged every episode, so it's noisy

if __name__ == "__main__":
    run = find_runs("hw3_dqn_dqn_MsPacmanNoFrameskip-v0_*")[-1]

    os.makedirs(OUT_DIR, exist_ok=True)
    plt.figure()
    x, y = load_scalar(run, "train_return")
    y = smooth(y, SMOOTH)
    plt.plot(x[len(x) - len(y):], y, label=f"train_return ({SMOOTH}-episode avg)")
    x, y = load_scalar(run, "eval_return")
    plt.plot(x, y, label="eval_return")
    plt.xlabel("Env Steps")
    plt.ylabel("Return")
    plt.title("MsPacman: train vs. eval return")
    plt.legend()
    plt.savefig(os.path.join(OUT_DIR, "mspacman_train_vs_eval.png"))
    plt.close()
