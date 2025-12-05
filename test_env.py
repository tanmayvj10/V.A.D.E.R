# test_env.py
from gridworld_env import GridWorldEnv

env = GridWorldEnv()
obs = env.reset()
done = False

while not done:
    action = 0  # e.g., always go up, just to see movement
    obs, reward, done, info = env.step(action)
    env.render()

env.close()
