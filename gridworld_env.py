# gridworld_env.py
import numpy as np
import pygame
import sys
from dataclasses import dataclass

@dataclass
class GridWorldConfig:
    grid_size: int = 10
    num_food: int = 8
    num_danger: int = 6
    max_health: int = 100
    health_decay: int = 1
    food_heal: int = 20
    danger_damage: int = 20
    reward_food: float = 5.0
    reward_danger: float = -2.0
    reward_step: float = -0.005
    reward_death: float = -10.0
    reward_all_food: float = 15.0
    max_steps: int = 200
    local_radius: int = 2   # 5x5 view
    cell_size: int = 40     # pixels for pygame
    render_fps: int = 10

class GridWorldEnv:
    # Cell types
    EMPTY = 0
    WALL = 1
    FOOD = 2
    DANGER = 3

    def __init__(self, config: GridWorldConfig = GridWorldConfig()):
        self.cfg = config
        self.grid_size = config.grid_size
        self.local_radius = config.local_radius
        self.local_size = 2 * self.local_radius + 1  # e.g. 7

        # Pygame stuff
        self.screen = None
        self.clock = None

        self.reset()

    def _init_walls(self):
        self.walls = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        # Borders as walls
        self.walls[0, :] = 1
        self.walls[-1, :] = 1
        self.walls[:, 0] = 1
        self.walls[:, -1] = 1
        # Simple internal pattern (customize later)
        # mid = self.grid_size // 2
        # self.walls[mid, 2:-2] = 1

    def _random_empty_cell(self):
        while True:
            x = np.random.randint(1, self.grid_size - 1)
            y = np.random.randint(1, self.grid_size - 1)
            if self.walls[y, x] == 0 and (x, y) != (self.agent_x, self.agent_y) \
               and self.food[y, x] == 0 and self.danger[y, x] == 0:
                return x, y

    def reset(self):
        self._init_walls()
        self.food = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.danger = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.ate_food = 0
        self.ate_danger = 0
        self.visited = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)

        # track previous action and recent positions for potential use
        self.prev_action = None
        self.recent_positions = []

        # Place agent somewhere not in a wall
        while True:
            self.agent_x = np.random.randint(1, self.grid_size - 1)
            self.agent_y = np.random.randint(1, self.grid_size - 1)
            if self.walls[self.agent_y, self.agent_x] == 0:
                break

        # Place food
        for _ in range(self.cfg.num_food):
            x, y = self._random_empty_cell()
            self.food[y, x] = 1

        # Place danger
        for _ in range(self.cfg.num_danger):
            x, y = self._random_empty_cell()
            self.danger[y, x] = 1

        self.total_food = np.sum(self.food)
        self.total_danger = np.sum(self.danger)

        self.health = self.cfg.max_health
        self.steps = 0

        return self._get_observation()

    def _get_local_window(self):
        R = self.local_radius
        size = self.local_size
        # Local grid with padding
        local = np.full((size, size), self.WALL, dtype=np.int32)  # treat out-of-bounds as wall

        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                gx = self.agent_x + dx
                gy = self.agent_y + dy
                lx = dx + R
                ly = dy + R

                if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                    if self.walls[gy, gx] == 1:
                        cell = self.WALL
                    elif self.food[gy, gx] == 1:
                        cell = self.FOOD
                    elif self.danger[gy, gx] == 1:
                        cell = self.DANGER
                    else:
                        cell = self.EMPTY
                else:
                    cell = self.WALL
                local[ly, lx] = cell

        # Mark agent in the center if you like (but we'll handle that via one-hot)
        # center = (R, R)
        # local[center[1], center[0]] = AGENT (but we can keep agent implicit)

        return local

    def _one_hot_encode_local(self, local):
        # Map to 5 categories: empty, wall, food, danger, agent
        # For now agent is implicitly at center. We'll one-hot a 5th type only at center.
        size = self.local_size
        num_cells = size * size
        num_types = 5

        flat = local.flatten()
        # 0: empty, 1: wall, 2: food, 3: danger
        # We'll assign agent as type_index = 4 at center index
        center_idx = (self.local_radius * size) + self.local_radius

        encoded = np.zeros((num_cells, num_types), dtype=np.float32)

        for i, v in enumerate(flat):
            if i == center_idx:
                type_idx = 4  # agent
            else:
                # Map cell value to type index
                if v == self.EMPTY:
                    type_idx = 0
                elif v == self.WALL:
                    type_idx = 1
                elif v == self.FOOD:
                    type_idx = 2
                elif v == self.DANGER:
                    type_idx = 3
                else:
                    type_idx = 0
            encoded[i, type_idx] = 1.0

        return encoded.flatten()  # shape: (num_cells * num_types, )

    def _get_observation(self):
        local = self._get_local_window()
        one_hot = self._one_hot_encode_local(local)  # 49*5 = 245

        health_norm = np.array([self.health / self.cfg.max_health], dtype=np.float32)
        x_norm = np.array([self.agent_x / (self.grid_size - 1)], dtype=np.float32)
        y_norm = np.array([self.agent_y / (self.grid_size - 1)], dtype=np.float32)

        obs = np.concatenate([one_hot, health_norm, x_norm, y_norm])  # (248,)
        return obs

    def step(self, action):
        """
        action: 0=up, 1=down, 2=left, 3=right
        """
        self.steps += 1
        reward = self.cfg.reward_step
        done = False

        dx, dy = 0, 0
        if action == 0:   # up
            dy = -1
        elif action == 1: # down
            dy = 1
        elif action == 2: # left
            dx = -1
        elif action == 3: # right
            dx = 1

        nx = self.agent_x + dx
        ny = self.agent_y + dy

        # Check wall
        if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size and self.walls[ny, nx] == 0:
            self.agent_x, self.agent_y = nx, ny

        # --------------------------------------------
        # BACKTRACK & LOOP PREVENTION LOGIC
        # --------------------------------------------

        # 1. Penalize reversing last action (up->down, left->right, etc.)
        reverse_pairs = {(0,1), (1,0), (2,3), (3,2)}  # (prev, current)
        if self.prev_action is not None:
            if (self.prev_action, action) in reverse_pairs:
                reward -= 0.08  # small penalty for backtracking

        # 2. Penalize revisiting recent positions (loop avoidance)
        if (self.agent_x, self.agent_y) in self.recent_positions:
            reward -= 0.03

        # Add new position to memory
        self.recent_positions.append((self.agent_x, self.agent_y))
        if len(self.recent_positions) > 15:
            self.recent_positions.pop(0)

        visits = self.visited[self.agent_y, self.agent_x]

        if visits == 0:
            reward += 0.05      # reward exploring new tile (encourages coverage)
        elif visits > 3:
            reward -= 0.03      # punish repeatedly visiting same tile

        # Update visitation map
        self.visited[self.agent_y, self.agent_x] += 1

        # Update previous action
        self.prev_action = action


        # Health decay every step
        self.health -= self.cfg.health_decay

        # Food
        if self.food[self.agent_y, self.agent_x] == 1:
            self.food[self.agent_y, self.agent_x] = 0
            self.ate_food += 1
            self.health = min(self.cfg.max_health, self.health + self.cfg.food_heal)
            reward += self.cfg.reward_food

        # Danger
        if self.danger[self.agent_y, self.agent_x] == 1:
            self.ate_danger += 1
            self.danger[self.agent_y, self.agent_x] = 0  # or keep danger
            self.health -= self.cfg.danger_damage
            reward += self.cfg.reward_danger

        # Check death
        if self.health <= 0:
            reward += self.cfg.reward_death
            done = True

        # Check all food collected
        if np.sum(self.food) == 0:
            reward += self.cfg.reward_all_food
            done = True

        # Max steps
        if self.steps >= self.cfg.max_steps:
            done = True

        obs = self._get_observation()
        info = {
                "ate_food": self.ate_food,
                "total_food": self.total_food,
                "ate_danger": self.ate_danger,
                "total_danger": self.total_danger,
            }
        return obs, reward, done, info

    # ---------- Pygame Rendering ----------
    def render(self):
        if self.screen is None:
            pygame.init()
            width = self.grid_size * self.cfg.cell_size
            height = self.grid_size * self.cfg.cell_size + 40  # extra for health bar
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("GridWorld RL")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Arial", 18)


        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        self.screen.fill((0, 0, 0))

        # Colors
        COLOR_EMPTY = (50, 50, 50)
        COLOR_WALL = (120, 120, 120)
        COLOR_FOOD = (0, 200, 0)
        COLOR_DANGER = (200, 0, 0)
        COLOR_AGENT = (0, 0, 200)

        for y in range(self.grid_size):
            for x in range(self.grid_size):
                rect = pygame.Rect(
                    x * self.cfg.cell_size,
                    y * self.cfg.cell_size,
                    self.cfg.cell_size,
                    self.cfg.cell_size,
                )
                if self.walls[y, x] == 1:
                    color = COLOR_WALL
                elif self.food[y, x] == 1:
                    color = COLOR_FOOD
                elif self.danger[y, x] == 1:
                    color = COLOR_DANGER
                else:
                    color = COLOR_EMPTY

                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, (30, 30, 30), rect, 1)

                # --------------------------------------------
        
        # Highlight the agent's view (local observation window)
        # --------------------------------------------
        R = self.cfg.local_radius
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                vx = self.agent_x + dx
                vy = self.agent_y + dy
                if 0 <= vx < self.grid_size and 0 <= vy < self.grid_size:
                    rect = pygame.Rect(
                        vx * self.cfg.cell_size,
                        vy * self.cfg.cell_size,
                        self.cfg.cell_size,
                        self.cfg.cell_size
                    )
                    overlay = pygame.Surface((self.cfg.cell_size, self.cfg.cell_size), pygame.SRCALPHA)
                    overlay.fill((255, 255, 0, 40))  # yellow transparent overlay
                    self.screen.blit(overlay, rect.topleft)

        # Draw agent
        ax = self.agent_x * self.cfg.cell_size + self.cfg.cell_size // 2
        ay = self.agent_y * self.cfg.cell_size + self.cfg.cell_size // 2
        pygame.draw.circle(self.screen, COLOR_AGENT, (ax, ay), self.cfg.cell_size // 3)

        # Health bar
        bar_x = 10
        bar_y = self.grid_size * self.cfg.cell_size + 10
        bar_width = self.grid_size * self.cfg.cell_size - 20
        bar_height = 20

        pygame.draw.rect(self.screen, (80, 80, 80), (bar_x, bar_y, bar_width, bar_height))
        health_ratio = max(0, self.health) / self.cfg.max_health
        pygame.draw.rect(
            self.screen,
            (0, 200, 0),
            (bar_x, bar_y, int(bar_width * health_ratio), bar_height),
        )

        # Text display
        text_surface = self.font.render(
            f"Food: {self.ate_food}/{self.total_food}   Danger: {self.ate_danger}/{self.total_danger}",
            True,
            (255, 255, 255)
        )
        self.screen.blit(text_surface, (10, self.grid_size * self.cfg.cell_size + 10))

        pygame.display.flip()
        self.clock.tick(self.cfg.render_fps)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
