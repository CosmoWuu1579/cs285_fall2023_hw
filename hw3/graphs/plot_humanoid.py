from plot_utils import find_runs, plot_curves

if __name__ == "__main__":
    run = find_runs("hw3_sac_sac_humanoid_Humanoid-v4_*")[-1]
    plot_curves([(run, "SAC", None)], "eval_return", "Eval Return", "Humanoid: SAC",
                "humanoid_eval_return.png")
