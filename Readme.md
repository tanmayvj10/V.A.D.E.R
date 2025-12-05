# Reinforcement Learning Bot

## Stage 1
A Pygame gridworld (visual).

A DQN (neural network) agent.

Plots of learning curves with matplotlib.

A design that’s easy to extend later (Stage 2 NPCs).

I’ll first summarize the exact design decisions (so you don’t have to rethink anything), then give you a code skeleton you can start running and modifying.

1. Finalized Stage-1 Design
1.1 World / Grid

Grid size: let’s start with N = 10 (10×10). Easy to visualize, small enough to train.

Cells:

Empty

Wall (fixed)

Food (random positions each episode, but walls are fixed)

Danger (random positions, you get punished and lose health)

Agent (your bot)

Walls:

Outer border can be “hard” walls.

Plus a simple fixed pattern inside (you can expand it later).

Food & danger:

Randomly scattered each episode (respecting walls & not overlapping).

Example configuration:

NUM_FOOD = 8

NUM_DANGER = 6
(You can tweak after you see learning behavior.)

1.2 Agent – State / Observation

You wanted:

Local view (not full grid).

Can see “3–4 tiles ahead”.

Knows:

Its own coordinates.

Its remaining health.

So we’ll do:

Local view radius: R = 3
→ Agent sees a 7×7 window centered on itself. Anything outside the grid is treated like a wall or “blocked”.

Each cell in that 7×7 window is one of:
{empty, food, danger, wall, agent}.

We one-hot encode each cell. So for each of 49 cells, we have 5 features.
→ 49 * 5 = 245 features.

We append:

health / MAX_HEALTH (0–1, float)

x / (N-1) and y / (N-1) (normalized coordinates)

Final state vector size: 245 + 3 = 248 features.

This is then fed into a small MLP (no CNN needed at this scale).

1.3 Actions

Discrete 4 actions:

0 = up

1 = down

2 = left

3 = right

If move hits a wall -> agent stays in place (optional small penalty, but for now treat as a normal step with step cost).

1.4 Health & Episode Rules

MAX_HEALTH = 100

Health decay per step: HEALTH_DECAY = 1 (every step).

Food:

Collecting food:

+ FOOD_HEAL = 20 health (clipped at 100)

Reward: + REWARD_FOOD = +1.0

Danger:

Stepping on danger:

DANGER_DAMAGE = 30

Reward: REWARD_DANGER = -1.0

Step cost: REWARD_STEP = -0.01 (small negative, encourages efficiency).

Death (health ≤ 0):

Terminal

Extra penalty: REWARD_DEATH = -5.0

Collect all food:

Terminal

Bonus reward: REWARD_ALL_FOOD = +5.0

Max steps per episode:

MAX_STEPS = 200 to prevent endless wandering.

All of these are hyperparameters you can tune.

1.5 RL Algorithm

Since you want NN and scalability:

Use a DQN with:

Input: 248-dim state vector.

Output: 4 Q-values (for 4 actions).

Small MLP: 2 hidden layers of 128 units each.

Exploration: ε-greedy with decay.

epsilon_start = 1.0

epsilon_end = 0.05

epsilon_decay_episodes = 500 (rough idea).

Replay buffer with random minibatch sampling.

Loss: MSE between current Q and target Q:

target = r + gamma * max_a' Q(next_state, a') (if not done)

target = r (if done)

Discount factor: gamma = 0.99.

2. Environment Code (GridWorld with Pygame Render)

Below is a single-file environment you can put into gridworld_env.py.
It has:

GridWorldEnv class:

reset()

step(action)

render() using pygame

close()