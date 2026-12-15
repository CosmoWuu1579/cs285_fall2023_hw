import glob
import os

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def load_scalar(run_dir, tag):
    """Return the values logged under `tag` (one per iteration), in order."""
    ea = EventAccumulator(run_dir)
    ea.Reload()
    return [event.value for event in ea.Scalars(tag)]


def find_run(exp_name):
    """Return the data folder for one experiment, e.g. 'cartpole_rtg'."""
    matches = glob.glob(os.path.join(DATA_DIR, f"q2_pg_{exp_name}_CartPole-v0_*"))
    assert len(matches) == 1, f"expected 1 run for {exp_name}, found {matches}"
    return matches[0]


def plot_group(exp_names, title, out_file):
    plt.figure()
    for name in exp_names:
        run_dir = find_run(name)
        # TODO: load x = the env steps so far, y = the average eval return
        x = load_scalar(run_dir, "Train_EnvstepsSoFar")
        y = load_scalar(run_dir, "Eval_AverageReturn")
        # TODO: plot y against x, with label=name so the legend can tell lines apart
        plt.plot(x, y, label = name)
    # TODO: x-axis label, y-axis label, title, legend
    plt.xlabel("Train Env Steps So Far")
    plt.ylabel("Eval Average Return")
    plt.title(title)
    plt.legend()
    plt.savefig(out_file)
    plt.close()


if __name__ == "__main__":
    small = ["cartpole", "cartpole_rtg", "cartpole_na", "cartpole_rtg_na"]
    # TODO: list the four large-batch experiment names
    large = ["cartpole_lb", "cartpole_lb_rtg", "cartpole_lb_na", "cartpole_lb_rtg_na"]

    plot_group(small, "CartPole, small batch (b=1000)", "cartpole_small.png")
    # TODO: call plot_group for the large-batch runs
    plot_group(large, "CartPole Large-Batch (b=4000)", "cartpole_large.png")
# *** Write up ***

# **** 1. Which value estimator has better performance without 
# # advantage normalization: the trajectorycentric one, 
# # or the one using reward-to-go? ****

# COSMO: In general, the one with reward to go seems to have
# better performance, reaching an average of 200 in most cases.
# This is because it reduces variance via causality 
# and thus makes training more stable. 

# **** 2. Did advantage normalization help? ****

# COSMO: Yes, as it made training stabler as the steps are 
# no longer overly large for the ones with high Q values. 

# **** 3. Did the batch size make an impact? ****

# COSMO: No. It made training slower and didn't really make training 
# stabilize any faster.