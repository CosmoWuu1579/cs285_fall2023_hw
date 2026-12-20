from plot_utils import find_runs, plot_curves

ENV = "LunarLander-v2"

if __name__ == "__main__":
    # Vanilla folders end in "_d0.99_<timestamp>", double-Q in "_d0.99_doubleq_<timestamp>".
    vanilla = find_runs(f"hw3_dqn_dqn_{ENV}_*_d0.99_[0-9]*")
    doubleq = find_runs(f"hw3_dqn_dqn_{ENV}_*_doubleq_*")

    # One line per seed; only label the first of each group so the legend isn't repeated.
    curves = [(r, "DQN" if i == 0 else None, "blue") for i, r in enumerate(vanilla)]
    curves += [(r, "Double DQN" if i == 0 else None, "red") for i, r in enumerate(doubleq)]

    plot_curves(curves, "eval_return", "Eval Return",
                "LunarLander: DQN (blue) vs. Double DQN (red), 3 seeds each",
                "lunar_dqn_vs_doubleq.png")

# What caused the difference was that the overestimation of Q was no longer occuring
# and so thhe results got better?