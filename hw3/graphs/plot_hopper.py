from plot_utils import find_runs, plot_curves

ENV = "Hopper-v4"

if __name__ == "__main__":
    curves = [
        (find_runs(f"hw3_sac_sac_hopper_singlecritic_{ENV}_*")[-1], "single-Q", None),
        (find_runs(f"hw3_sac_sac_hopper_doubleq_{ENV}_*")[-1], "double-Q", None),
        (find_runs(f"hw3_sac_sac_hopper_clipq_{ENV}_*")[-1], "clipped double-Q", None),
    ]
    plot_curves(curves, "eval_return", "Eval Return", "Hopper: eval return",
                "hopper_eval_return.png")
    plot_curves(curves, "q_values", "Predicted Q-values", "Hopper: Q-values",
                "hopper_q_values.png")
