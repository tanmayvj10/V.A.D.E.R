# train_dqn.py (CNN version with full logging)
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import csv

from gridworld_env import GridWorldEnv
from dqn_agent import CNN_QNetwork, ReplayBuffer


def train_dqn(
    num_episodes=300,
    batch_size=64,
    gamma=0.99,
    lr=1e-3,
    buffer_capacity=50000,
    min_buffer_size=2000,
    target_update_freq=500,
    render_every=50,
):

    env = GridWorldEnv()
    grid, extra = env.reset()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_actions = 4

    policy_net = CNN_QNetwork(num_actions=n_actions).to(device)
    target_net = CNN_QNetwork(num_actions=n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    replay = ReplayBuffer(buffer_capacity)

    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay = num_episodes * 0.3

    episode_rewards = []
    global_step = 0

    # ----------------------------
    # CSV LOGGING
    # ----------------------------
    log_file = open("training_log.csv", "w", newline="")
    log_writer = csv.writer(log_file)

    log_writer.writerow([
        "episode", "reward", "steps",
        "ate_food", "total_food", "food_ratio",
        "ate_danger", "total_danger", "danger_ratio",
        "epsilon", "all_food_collected"
    ])

    # ----------------------------
    # TRAINING LOOP
    # ----------------------------
    for episode in range(num_episodes):
        grid, extra = env.reset()
        done = False
        ep_reward = 0.0

        epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-episode / epsilon_decay)

        while not done:
            global_step += 1

            # ----------------------------
            # Epsilon-greedy action
            # ----------------------------
            if np.random.rand() < epsilon:
                action = np.random.randint(n_actions)
            else:
                g = torch.FloatTensor(grid).unsqueeze(0).to(device)   # (1, 3, 5, 5)
                e = torch.FloatTensor(extra).unsqueeze(0).to(device) # (1, 3)

                with torch.no_grad():
                    q_vals = policy_net(g, e)
                action = int(torch.argmax(q_vals, dim=1).item())

            # ----------------------------
            # Step env
            # ----------------------------
            (next_grid, next_extra), reward, done, info = env.step(action)
            ep_reward += reward

            replay.push(grid, extra, action, reward, next_grid, next_extra, done)

            grid = next_grid
            extra = next_extra

            if (episode + 1) % render_every == 0:
                env.render()

            # ----------------------------
            # TRAINING STEP
            # ----------------------------
            if len(replay) >= min_buffer_size:

                batch = replay.sample(batch_size)
                (
                    grids_b, extras_b, actions_b, rewards_b,
                    next_grids_b, next_extras_b, dones_b
                ) = batch

                grids_t = torch.FloatTensor(grids_b).to(device)
                extras_t = torch.FloatTensor(extras_b).to(device)
                actions_t = torch.LongTensor(actions_b).unsqueeze(1).to(device)
                rewards_t = torch.FloatTensor(rewards_b).unsqueeze(1).to(device)
                next_grids_t = torch.FloatTensor(next_grids_b).to(device)
                next_extras_t = torch.FloatTensor(next_extras_b).to(device)
                dones_t = torch.FloatTensor(dones_b).unsqueeze(1).to(device)

                # Q(s,a)
                q_values = policy_net(grids_t, extras_t).gather(1, actions_t)

                # Target
                with torch.no_grad():
                    next_q = target_net(next_grids_t, next_extras_t).max(1, keepdim=True)[0]
                    target_q = rewards_t + (1 - dones_t) * gamma * next_q

                loss = nn.MSELoss()(q_values, target_q)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Update target network
            if global_step % target_update_freq == 0:
                target_net.load_state_dict(policy_net.state_dict())

        # ----------------------------
        # Episode logging
        # ----------------------------
        episode_rewards.append(ep_reward)

        food_ratio = (
            info["ate_food"] / info["total_food"]
            if info["total_food"] > 0 else 0
        )
        danger_ratio = (
            info["ate_danger"] / info["total_danger"]
            if info["total_danger"] > 0 else 0
        )
        all_food_collected = int(info["ate_food"] == info["total_food"] and info["total_food"] > 0)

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
            f"Food: {info['ate_food']}/{info['total_food']} | "
            f"Danger: {info['ate_danger']}/{info['total_danger']} | "
            f"All food collected: {all_food_collected}"
        )

    log_file.close()
    env.close()

    print("Training complete — run dashboard.py to view analytics.")

    # ----------------------------
    # Reward Plot
    # ----------------------------
    plt.figure()
    plt.plot(episode_rewards)
    plt.title("Training Reward Curve")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid(True)
    plt.show()

    return policy_net, episode_rewards


if __name__ == "__main__":
    train_dqn(num_episodes=300)
