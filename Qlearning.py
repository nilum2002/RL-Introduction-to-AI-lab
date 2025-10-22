import gymnasium as gym 
import numpy as np
import matplotlib.pyplot as plt 
from IPython import display as ipythonDisplay 
import time 


def evaluate_policy(env, q_table, episodes=10, max_steps=200, render=False, delay=0.05):
    results = []
    for ep in range(episodes):
        reset_ret = env.reset()
        state = ensure_obs(reset_ret)
        done = False
        total_r = 0
        steps = 0
        while not done and steps < max_steps:
            action = int(np.argmax(q_table[state]))
            step_ret = env.step(action)
            if len(step_ret) == 5:
                state, reward, terminated, truncated, info = step_ret
                done = terminated or truncated
            else:
                state, reward, done, info = step_ret

            total_r += reward
            steps += 1

            if render:
                # gymnasium uses env.render() policy might differ; we attempt it
                try:
                    env.render()
                except Exception:
                    pass
                time.sleep(delay)
        results.append((total_r, steps))
    return results





def plot_learning_curve(rewards, window=50, title="Learning curve", label=None):
    rewards = np.array(rewards)
    cumsum = np.cumsum(rewards)
    # rolling mean
    if len(rewards) >= window:
        roll_mean = np.convolve(rewards, np.ones(window) / window, mode="valid")
        xs = np.arange(window - 1, len(rewards))
    else:
        roll_mean = rewards
        xs = np.arange(len(rewards))

    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.3, label=(label or "episode reward"))
    plt.plot(xs, roll_mean, label="rolling mean (window={})".format(window))
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()



def ensure_obs(env_reset_ret):
    """Return observation when reset() could return (obs, info) or just obs."""
    if isinstance(env_reset_ret, tuple):
        return env_reset_ret[0]
    return env_reset_ret

def q_learning(env, num_episodes=2000, max_steps_per_episode=200, alpha=0.1, gamma=0.99, epsilon=1.0, min_epsilon=0.01, epsilon_decay=0.995,seed=None):
    """
    q_table, list(total_rewards per episode), list(steps per episode)
    """
    if seed is not None:
        np.random.seed(seed)
        try:
            env.seed(seed)
        except Exception:
            pass
    # 500 states
    n_states = env.observation_space.n
    # 6 actions 
    n_actions = env.action_space.n

    q_table = np.zeros((n_states, n_actions), dtype=np.float64)

    # +20  for successfull dropoff
    # -1 per timestep 
    # -10 illegal pick up
    rewards_all_episodes = []
    steps_all_episodes = []

    eps = epsilon

    for episode in range(num_episodes):
        reset_ret = env.reset()
        state = ensure_obs(reset_ret)

        total_rewards = 0
        done = False
        steps = 0

        for _ in range(max_steps_per_episode):
            # epsilon-greedy
            if np.random.random() < eps:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            step_ret = env.step(action)
            # step_ret can be (obs, reward, terminated, truncated, info) in gymnasium
            # or (obs, reward, done, info) in gym. Handle both.
            if len(step_ret) == 5:
                new_state, reward, terminated, truncated, info = step_ret
                done = terminated or truncated
            else:
                new_state, reward, done, info = step_ret

            # Q-learning update
            old_value = q_table[state, action]
            next_max = np.max(q_table[new_state])

            new_value = old_value + alpha * (reward + gamma * next_max - old_value)
            q_table[state, action] = new_value

            state = new_state
            total_rewards += reward
            steps += 1

            if done:
                break

        # decay epsilon
        eps = max(min_epsilon, eps * epsilon_decay)

        rewards_all_episodes.append(total_rewards)
        steps_all_episodes.append(steps)

    return q_table, rewards_all_episodes, steps_all_episodes



# environment 
env = gym.make("Taxi-v3")
env.reset()

num_episodes = 2000
alpha = 0.4          # learning rate
gamma = 0.99         # discount factor
epsilon = 1.0        # start exploration
min_epsilon = 0.01
epsilon_decay = 0.995

q_table, rewards, steps = q_learning(env,num_episodes=num_episodes,alpha=alpha,gamma=gamma,epsilon=epsilon,min_epsilon=min_epsilon,epsilon_decay=epsilon_decay,seed=42)


#plot learning curve 
plot_learning_curve(rewards, window=100, title="Taxi-v3 Q-learning (alpha={}, gamma={})".format(alpha, gamma))

#evaluate for 10 episodes 
print("Evaluating greedy policy for 10 episodes")
eval_results = evaluate_policy(env, q_table, episodes=10, render=False)
for i, (r, s) in enumerate(eval_results):
    print(f"  Episode {i+1}: total_reward={r}, steps={s}")



