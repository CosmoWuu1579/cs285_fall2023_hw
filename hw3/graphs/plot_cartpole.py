from plot_utils import find_runs, plot_curves

# Default run:  experiments/dqn/cartpole.yaml
# lr=0.05 run:  experiments/dqn/cartpole_lr0.05.yaml  (exp_name: dqn_lr0.05)
DEFAULT = find_runs("hw3_dqn_dqn_CartPole-v1_*")[-1]
HIGH_LR = find_runs("hw3_dqn_dqn_lr0.05_CartPole-v1_*")[-1]

if __name__ == "__main__":
    plot_curves([(DEFAULT, "DQN", None)],
                "eval_return", "Eval Return", "CartPole: DQN", "cartpole_eval_return.png")

    # lr=0.05 question: (a) predicted Q-values and (b) critic error
    both = [(DEFAULT, "lr = 1e-3", None), (HIGH_LR, "lr = 0.05", None)]
    plot_curves(both, "q_values", "Predicted Q-values", "CartPole: Q-values vs. learning rate",
                "cartpole_lr_q_values.png")
    plot_curves(both, "critic_loss", "Critic Loss", "CartPole: critic loss vs. learning rate",
                "cartpole_lr_critic_loss.png")
    plot_curves(both, "eval_return", "Eval Return", "CartPole: eval return vs. learning rate",
                "cartpole_lr_eval_return.png")

# The predicted Q-values went up faster, and the critic loss also 
# went up. This is likely because of the way the Q is being 
# evaluated, as it's using the max over all the Q values for the
# target critic, which is bias and goes too high, leading 
# to poor training. This is mainly because the higher lr
# makes the network move a long way, leading to 
# the network overshooting easily

"""
With lr = 0.05, the predicted Q-values rise faster and overshoot the maximum achievable 
value of 1/(1−γ) = 100, so the critic clearly overestimates. The critic loss is also 
about 100× higher and very noisy. A large learning rate makes each update overshoot, 
and because the targets are bootstrapped from the critic itself, the targets keep shifting, 
so the critic never fits them. The noisier Q estimates then get pushed up by the max in 
the target (E[max Q̂] ≥ max E[Q̂]), and bootstrapping compounds that overestimation. 
This shows that fitted Q-iteration with function approximation has no convergence guarantee,
unlike regular gradient descent.


"""