# # config.py

# from dataclasses import dataclass

# @dataclass
# class EnvConfig:
#     grid_size: int = 10
#     num_food: int = 8
#     num_danger: int = 6

#     max_health: int = 100
#     health_decay: int = 1
#     food_heal: int = 20
#     danger_damage: int = 30

#     reward_food: float = 1.0
#     reward_danger: float = -1.0
#     reward_step: float = -0.01
#     reward_death: float = -5.0
#     reward_all_food: float = 5.0

#     max_steps: int = 200
#     local_radius: int = 3  

#     # Rendering
#     cell_size: int = 40
#     render_fps: int = 10
#     render_every: int = 50


# @dataclass
# class DQNConfig:
#     # RL Hyperparameters
#     gamma: float = 0.99
#     lr: float = 1e-3
#     batch_size: int = 64
#     replay_capacity: int = 20000
#     min_buffer_size: int = 1000
#     target_update_freq: int = 100

#     # Exploration
#     epsilon_start: float = 1.0
#     epsilon_end: float = 0.05
#     epsilon_decay_episodes: int = 800

#     # Training
#     num_episodes: int = 300

#     # Network
#     hidden_dim: int = 128
