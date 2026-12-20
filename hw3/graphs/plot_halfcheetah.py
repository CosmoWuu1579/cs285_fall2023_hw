from plot_utils import find_runs, plot_curves

ENV = "HalfCheetah-v4"


def run(exp_name):
    return find_runs(f"hw3_sac_{exp_name}_{ENV}_*")[-1]


if __name__ == "__main__":
    r1 = (run("reinforce1"), "REINFORCE-1", None)
    r10 = (run("reinforce10"), "REINFORCE-10", None)

    plot_curves([r1, r10], "eval_return", "Eval Return",
                "HalfCheetah: REINFORCE-1 vs. REINFORCE-10", "halfcheetah_reinforce.png")

    # Comment this part out until the reparametrize run is done.
    rp = (run("reparametrize"), "REPARAMETRIZE", None)
    plot_curves([r1, r10, rp], "eval_return", "Eval Return",
                "HalfCheetah: actor gradient estimators", "halfcheetah_all_estimators.png")
