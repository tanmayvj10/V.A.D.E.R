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
    local_radius: int = 2  # 5x5 view
    cell_size: int = 40
    render_fps: int = 10


class GridWorldEnv:
    EMPTY = 0
    WALL = 1
    FOOD = 2
    DANGER = 3

    def __init__(self, config: GridWorldConfig = GridWorldConfig(), difficulty: int = 0):
        self.cfg = config
        self.grid_size = config.grid_size
        self.local_radius = config.local_radius
        self.local_size = 2 * self.local_radius + 1

        self.difficulty = difficulty  # curriculum stage: 0,1,2,...

        self.screen = None
        self.clock = None

        self.reset()

    # ---------------------------------------------------
    # GRID INITIALIZATION (depends on difficulty)
    # ---------------------------------------------------
    def _init_walls(self):
        self.walls = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)

        # Always keep borders as walls
        self.walls[0, :] = 1
        self.walls[-1, :] = 1
        self.walls[:, 0] = 1
        self.walls[:, -1] = 1

        d = getattr(self, "difficulty", 0)

        # ---------------------------
        # Difficulty 0: OPEN FIELD
        # ---------------------------
        if d == 0:
            return

        # ---------------------------
        # Difficulty 1: SPARSE RANDOM BLOCKS
        # ---------------------------
        if d == 1:
            num_blocks = 12
            for _ in range(num_blocks):
                x = np.random.randint(2, self.grid_size - 2)
                y = np.random.randint(2, self.grid_size - 2)
                # Never create 2×2 solid blocks
                if not (
                    self.walls[y, x] == 0 and
                    self.walls[y-1, x] == 0 and
                    self.walls[y, x-1] == 0 and
                    self.walls[y-1, x-1] == 0
                ):
                    continue
                self.walls[y, x] = 1
            return

        # ---------------------------
        # Difficulty 2: GUARANTEED-PATH VERTICAL WALL
        # ---------------------------
        if d >= 2:
            mid_col = self.grid_size // 2

            # Make full vertical wall
            for y in range(1, self.grid_size - 1):
                self.walls[y, mid_col] = 1

            # Create 2 guaranteed gaps
            gap1 = np.random.randint(2, self.grid_size - 3)
            gap2 = np.random.randint(2, self.grid_size - 3)

            self.walls[gap1, mid_col] = 0
            self.walls[gap2, mid_col] = 0

        # ---------------------------
        # Difficulty 3: ADD HORIZONTAL WALL WITH GAPS
        # ---------------------------
        if d >= 3:
            mid_row = self.grid_size // 2

            for x in range(1, self.grid_size - 1):
                self.walls[mid_row, x] = 1

            gap1 = np.random.randint(2, self.grid_size - 3)
            gap2 = np.random.randint(2, self.grid_size - 3)

            self.walls[mid_row, gap1] = 0
            self.walls[mid_row, gap2] = 0

    def _random_empty_cell(self):
        while True:
            x = np.random.randint(1, self.grid_size - 1)
            y = np.random.randint(1, self.grid_size - 1)
            if (
                self.walls[y, x] == 0 and
                (x, y) != (self.agent_x, self.agent_y) and
                self.food[y, x] == 0 and
                self.danger[y, x] == 0
            ):
                return x, y

    # ---------------------------------------------------
    # RESET
    # ---------------------------------------------------
    def reset(self):
        self._init_walls()

        self.food = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.danger = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.visited = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)

        self.ate_food = 0
        self.ate_danger = 0

        self.prev_action = None
        self.recent_positions = []

        # Place agent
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

    # ---------------------------------------------------
    # CNN LOCAL OBSERVATION (3 CHANNELS)
    # ---------------------------------------------------
    def _get_local_grid(self):
        R = self.local_radius
        size = self.local_size

        food_view = np.zeros((size, size), dtype=np.float32)
        danger_view = np.zeros((size, size), dtype=np.float32)
        wall_view = np.zeros((size, size), dtype=np.float32)

        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                gx = self.agent_x + dx
                gy = self.agent_y + dy
                lx = dx + R
                ly = dy + R

                if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                    food_view[ly, lx] = 1 if self.food[gy, gx] else 0
                    danger_view[ly, lx] = 1 if self.danger[gy, gx] else 0
                    wall_view[ly, lx] = 1 if self.walls[gy, gx] else 0
                else:
                    wall_view[ly, lx] = 1  # out-of-bounds = wall

        grid_tensor = np.stack([food_view, danger_view, wall_view], axis=0)  # (3, 5, 5)
        return grid_tensor

    def _get_observation(self):
        grid = self._get_local_grid()

        extra = np.array([
            self.health / self.cfg.max_health,
            self.agent_x / self.grid_size,
            self.agent_y / self.grid_size
        ], dtype=np.float32)

        return grid, extra

    # ---------------------------------------------------
    # STEP FUNCTION
    # ---------------------------------------------------
    def step(self, action):
        self.steps += 1
        reward = self.cfg.reward_step
        done = False

        # Movement
        moves = [(0,-1), (0,1), (-1,0), (1,0)]
        dx, dy = moves[action]
        nx, ny = self.agent_x + dx, self.agent_y + dy

        if (
            0 <= nx < self.grid_size and
            0 <= ny < self.grid_size and
            self.walls[ny, nx] == 0
        ):
            self.agent_x, self.agent_y = nx, ny

        # ------------ BACKTRACK + LOOP PENALTIES ----------
        reverse_pairs = {(0,1), (1,0), (2,3), (3,2)}
        if self.prev_action is not None:
            if (self.prev_action, action) in reverse_pairs:
                reward -= 0.04

        if (self.agent_x, self.agent_y) in self.recent_positions:
            reward -= 0.02

        self.recent_positions.append((self.agent_x, self.agent_y))
        if len(self.recent_positions) > 15:
            self.recent_positions.pop(0)

        visits = self.visited[self.agent_y, self.agent_x]
        if visits == 0:
            reward += 0.08
        elif visits > 3:
            reward -= 0.02

        self.visited[self.agent_y, self.agent_x] += 1
        self.prev_action = action

        # ------------ HEALTH + FOOD + DANGER -------------
        self.health -= self.cfg.health_decay

        if self.food[self.agent_y, self.agent_x] == 1:
            self.food[self.agent_y, self.agent_x] = 0
            self.ate_food += 1
            self.health = min(self.cfg.max_health, self.health + self.cfg.food_heal)
            reward += self.cfg.reward_food

        if self.danger[self.agent_y, self.agent_x] == 1:
            self.danger[self.agent_y, self.agent_x] = 0
            self.ate_danger += 1
            self.health -= self.cfg.danger_damage
            reward += self.cfg.reward_danger

        if self.health <= 0:
            reward += self.cfg.reward_death
            done = True

        if np.sum(self.food) == 0:
            reward += self.cfg.reward_all_food
            done = True

        if self.steps >= self.cfg.max_steps:
            done = True

        obs = self._get_observation()

        info = dict(
            ate_food=self.ate_food,
            total_food=self.total_food,
            ate_danger=self.ate_danger,
            total_danger=self.total_danger
        )

        return obs, reward, done, info

    # ---------------------------------------------------
    # RENDERING (UNCHANGED)
    # ---------------------------------------------------
    def render(self):
        if self.screen is None:
            pygame.init()
            width = self.grid_size * self.cfg.cell_size
            height = self.grid_size * self.cfg.cell_size + 40
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("GridWorld RL")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Arial", 18)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        self.screen.fill((0,0,0))

        COLOR_EMPTY = (50,50,50)
        COLOR_WALL = (120,120,120)
        COLOR_FOOD = (0,200,0)
        COLOR_DANGER = (200,0,0)
        COLOR_AGENT = (0,0,200)

        for y in range(self.grid_size):
            for x in range(self.grid_size):
                rect = pygame.Rect(
                    x * self.cfg.cell_size,
                    y * self.cfg.cell_size,
                    self.cfg.cell_size,
                    self.cfg.cell_size
                )

                if self.walls[y,x] == 1:
                    color = COLOR_WALL
                elif self.food[y,x] == 1:
                    color = COLOR_FOOD
                elif self.danger[y,x] == 1:
                    color = COLOR_DANGER
                else:
                    color = COLOR_EMPTY

                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, (30,30,30), rect, 1)

        # ---- highlight view ----
        R = self.local_radius
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                vx = self.agent_x + dx
                vy = self.agent_y + dy
                if 0 <= vx < self.grid_size and 0 <= vy < self.grid_size:
                    overlay = pygame.Surface((self.cfg.cell_size, self.cfg.cell_size), pygame.SRCALPHA)
                    overlay.fill((255,255,0,40))
                    self.screen.blit(overlay, (vx*self.cfg.cell_size, vy*self.cfg.cell_size))

        # Agent
        ax = self.agent_x * self.cfg.cell_size + self.cfg.cell_size//2
        ay = self.agent_y * self.cfg.cell_size + self.cfg.cell_size//2
        pygame.draw.circle(self.screen, COLOR_AGENT, (ax,ay), self.cfg.cell_size//3)

        # Health bar
        bar_x = 10
        bar_y = self.grid_size*self.cfg.cell_size + 10
        bar_width = self.grid_size*self.cfg.cell_size - 20
        bar_height = 20

        pygame.draw.rect(self.screen, (80,80,80), (bar_x, bar_y, bar_width, bar_height))
        health_ratio = max(0, self.health) / self.cfg.max_health
        pygame.draw.rect(
            self.screen, (0,200,0),
            (bar_x, bar_y, int(bar_width*health_ratio), bar_height)
        )

        # Text
        text = self.font.render(
            f"Food: {self.ate_food}/{self.total_food}  Danger: {self.ate_danger}/{self.total_danger}  Diff:{self.difficulty}",
            True, (255,255,255)
        )
        self.screen.blit(text, (10, bar_y))

        pygame.display.flip()
        self.clock.tick(self.cfg.render_fps)

    def close(self):
        if self.screen:
            pygame.quit()
            self.screen = None
