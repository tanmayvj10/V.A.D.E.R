# train_dqn.py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from gridworld_env import GridWorldEnv
from dqn_agent import QNetwork, ReplayBuffer

import csv

def train_dqn(
    num_episodes=300,
    batch_size=64,
    gamma=0.99,
    lr=1e-3,
    buffer_capacity=5000,
    min_buffer_size=500,
    target_update_freq=100,
    render_every=50,  # render env for demo every N episodes
):
    env = GridWorldEnv()
    obs_dim = env._get_observation().shape[0]  # 248
    n_actions = 4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy_net = QNetwork(obs_dim, n_actions).to(device)
    target_net = QNetwork(obs_dim, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    replay = ReplayBuffer(capacity=buffer_capacity)

    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay = num_episodes * 0.3  # decay over 80% of training

    episode_rewards = []

    global_step = 0

    log_file = open("training_log.csv", "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow([
        "episode", "reward", "steps",
        "ate_food", "total_food", "food_ratio",
        "ate_danger", "total_danger", "danger_ratio",
        "epsilon", "all_food_collected"
    ])

    for episode in range(num_episodes):
        state = env.reset()
        done = False
        ep_reward = 0.0

        # Compute epsilon for this episode
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-1.0 * episode / epsilon_decay)

        while not done:
            global_step += 1

            # Epsilon-greedy action
            if np.random.rand() < epsilon:
                action = np.random.randint(n_actions)
            else:
                s_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                with torch.no_grad():
                    q_values = policy_net(s_tensor)
                action = int(torch.argmax(q_values, dim=1).item())

            next_state, reward, done, info = env.step(action)
            ep_reward += reward

            replay.push(state, action, reward, next_state, done)
            state = next_state

            # Optional: render occasionally
            if (episode + 1) % render_every == 0:
                env.render()

            # Learn
            if len(replay) >= min_buffer_size:
                batch = replay.sample(batch_size)
                states_b, actions_b, rewards_b, next_states_b, dones_b = batch

                states_t = torch.FloatTensor(states_b).to(device)
                actions_t = torch.LongTensor(actions_b).unsqueeze(1).to(device)
                rewards_t = torch.FloatTensor(rewards_b).unsqueeze(1).to(device)
                next_states_t = torch.FloatTensor(next_states_b).to(device)
                dones_t = torch.FloatTensor(dones_b).unsqueeze(1).to(device)

                # Q(s,a)
                q_values = policy_net(states_t).gather(1, actions_t)

                # Target Q
                with torch.no_grad():
                    next_q_values = target_net(next_states_t).max(1, keepdim=True)[0]
                    target_q = rewards_t + (1 - dones_t) * gamma * next_q_values

                loss = nn.MSELoss()(q_values, target_q)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Update target network
            if global_step % target_update_freq == 0:
                target_net.load_state_dict(policy_net.state_dict())

        episode_rewards.append(ep_reward)
        
        food_ratio = info["ate_food"] / info["total_food"] if info["total_food"] > 0 else 0
        danger_ratio = info["ate_danger"] / info["total_danger"] if info["total_danger"] > 0 else 0
        all_food_collected = 1 if info["ate_food"] == info["total_food"] and info["total_food"] > 0 else 0

        log_writer.writerow([
            episode + 1,
            ep_reward,
            env.steps,
            info["ate_food"], info["total_food"], food_ratio,
            info["ate_danger"], info["total_danger"], danger_ratio,
            epsilon,
            all_food_collected
        ])

        print(
            f"Episode {episode+1}/{num_episodes} | "
            f"Reward: {ep_reward:.2f} | "
            f"Epsilon: {epsilon:.3f} | "
            f"Food eaten: {info['ate_food']}/{info['total_food']} | "
            f"Danger stepped: {info['ate_danger']}/{info['total_danger']}"
        )
        if info["ate_food"] == info["total_food"]:
            print("✔ All food collected!")

    log_file.close()
    env.close()
    
    print("Training completed. Run: python dashboard.py to view analytics.")

    # Plot learning curve
    plt.figure()
    plt.plot(episode_rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("DQN Training - GridWorld")
    plt.grid(True)
    plt.show()

    return policy_net, episode_rewards

if __name__ == "__main__":
    train_dqn(num_episodes=300)  # start small, then increase
