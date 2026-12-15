import glob
import os

import matplotlib.pyplot as plt

from plot_cartpole import DATA_DIR, load_scalar

ENV = "HalfCheetah-v4"


def find_run(exp_name):
    """Return the data folder for one cheetah experiment, e.g. 'cheetah_baseline'."""
    matches = glob.glob(os.path.join(DATA_DIR, f"q2_pg_{exp_name}_{ENV}_*"))
    assert len(matches) == 1, f"expected 1 run for {exp_name}, found {matches}"
    return matches[0]


def plot_metric(exp_names, tag, ylabel, title, out_file):
    """One line per experiment: `tag` vs. env steps."""
    plt.figure()
    for name in exp_names:
        run_dir = find_run(name)
        x = load_scalar(run_dir, "Train_EnvstepsSoFar")
        y = load_scalar(run_dir, tag)
        plt.plot(x, y, label=name)
    plt.xlabel("Train Env Steps So Far")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.savefig(out_file)
    plt.close()


if __name__ == "__main__":
    # Runs that have a critic (only these log a baseline loss).
    # Add your reduced -bgs / -blr runs here once they finish.
    baseline_runs = ["cheetah_baseline", "cheetah_baseline_bgs1", "cheetah_baseline_blr0.001", "cheetah_baseline_na"]
    all_runs = ["cheetah"] + baseline_runs

    # Note: tensorboardX turns the space in "Baseline Loss" into an underscore.
    plot_metric(baseline_runs, "Baseline_Loss", "Baseline Loss",
                "HalfCheetah: baseline loss", "cheetah_baseline_loss.png")
    plot_metric(all_runs, "Eval_AverageReturn", "Eval Average Return",
                "HalfCheetah: eval return", "cheetah_eval_return.png")

# Result
# The learning curve learned slower and the performance of the policy also went down
