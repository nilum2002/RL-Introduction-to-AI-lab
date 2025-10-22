import gymnasium as gym 
import numpy as np
import matplotlib.pyplot as plt 
from IPython import display as ipythonDisplay 
import time 
from Qlearning import q_learning,evaluate_policy



def hyperparameter_experiments():
    
    env_template = gym.make("Taxi-v3")
    # hyperparameter grid (tweak as needed)
    alphas = [0.1, 0.5,0.6]
    gammas = [0.95, 0.99, 0.8]
    epsilons = [1.0]  # initial epsilon
    epsilon_decay = 0.995
    min_epsilon = 0.01

    num_episodes = 3000
    trials_per_config = 3

    results = {}

    for alpha in alphas:
        for gamma in gammas:
            key = f"alpha={alpha}_gamma={gamma}"
            print("Running config:", key)
            all_trials_rewards = []

            for trial in range(trials_per_config):
                env = gym.make("Taxi-v3") # fresh environment each trial
                seed = 1000 + trial
                q_table, rewards, _ = q_learning(
                    env,
                    num_episodes=num_episodes,
                    alpha=alpha,
                    gamma=gamma,
                    epsilon=epsilons[0],
                    min_epsilon=min_epsilon,
                    epsilon_decay=epsilon_decay,
                    seed=seed,
                )
                all_trials_rewards.append(rewards)
                env.close()

            # compute average across trials, per episode
            avg_rewards = np.mean(np.stack(all_trials_rewards, axis=0), axis=0)
            results[key] = avg_rewards
            print("  Done", key)

    # plot averaged curves
    plt.figure(figsize=(12, 6))
    for k, avg_rewards in results.items():
        plt.plot(avg_rewards, label=k, alpha=0.8)
    plt.xlabel("Episode")
    plt.ylabel("Average total reward")
    plt.title("Hyperparameter comparison (averaged across trials)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    env_template.close()






hyperparameter_experiments()
