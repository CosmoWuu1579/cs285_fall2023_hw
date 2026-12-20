from plot_utils import find_runs, plot_curves

# Give each of your 4 configs in experiments/dqn/hyperparameters/ an exp_name like
#   exp_name: hp_lr1e-3      (the default value, from Question 1)
#   exp_name: hp_lr1e-4
#   ...
# and list those exp_names here.
EXP_NAMES = ["hp_lr1e-3", "hp_lr1e-4", "hp_lr3e-3", "hp_lr1e-2"]
ENV = "LunarLander-v2"
HYPERPARAM = "learning rate"

if __name__ == "__main__":
    curves = [(find_runs(f"hw3_dqn_{name}_{ENV}_*")[-1], name, None) for name in EXP_NAMES]
    plot_curves(curves, "eval_return", "Eval Return", f"{ENV}: DQN {HYPERPARAM} sweep",
                "dqn_hyperparams.png")
