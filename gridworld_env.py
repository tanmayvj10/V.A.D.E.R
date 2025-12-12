# gridworld_env.py
import numpy as np
import pygame
import sys
from dataclasses import dataclass
from collections import deque

# ---------------------------------------
# GLOBAL PER-LEVEL PARAMETERS (0..5)
# ---------------------------------------

# Grid sizes per difficulty
GRID_SIZES = [10, 10, 12, 15, 15, 18]

# Food & danger counts per difficulty
FOOD_COUNTS   = [8, 5, 6, 7, 7, 4]
DANGER_COUNTS = [8, 8, 6, 7, 7, 7]

# Rewards per difficulty (indexed by difficulty level)
FOOD_REWARD      = [5.0, 7.0, 5.0, 4.0, 4.0, 5.0]
DANGER_REWARD    = [-2.0, -2.0, -3.0, -3.5, -4.0, -5.0]
STEP_REWARD      = [-0.005] * 6
DEATH_REWARD     = [-10.0] * 6
ALL_FOOD_REWARD  = [15.0] * 6


@dataclass
class GridWorldConfig:
    grid_size: int = 10      # initial, will be overridden by curriculum per level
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
    max_steps: int = 200     # not used for termination now
    local_radius: int = 2    # 5x5 view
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

        self.difficulty = difficulty  # curriculum stage: 0..5

        self.screen = None
        self.clock = None

        self.reset()

    # ---------------------------------------------------
    # Curriculum level parameters (grid, counts, rewards)
    # ---------------------------------------------------
    def _apply_level_params(self):
        # clamp difficulty to [0, 5]
        d = int(getattr(self, "difficulty", 0))
        d = max(0, min(d, 5))
        self.difficulty = d

        # grid size
        new_grid_size = GRID_SIZES[d]
        if new_grid_size != self.grid_size:
            self.grid_size = new_grid_size
            # force pygame window to recreate with new size
            if self.screen is not None:
                self.close()

        # counts
        self.cfg.num_food = FOOD_COUNTS[d]
        self.cfg.num_danger = DANGER_COUNTS[d]

        # rewards
        self.cfg.reward_food = FOOD_REWARD[d]
        self.cfg.reward_danger = DANGER_REWARD[d]
        self.cfg.reward_step = STEP_REWARD[d]
        self.cfg.reward_death = DEATH_REWARD[d]
        self.cfg.reward_all_food = ALL_FOOD_REWARD[d]

    # ---------------------------------------------------
    # GRID INITIALIZATION (depends on difficulty)
    # ---------------------------------------------------
    def _init_walls(self):
        """
        Build walls according to difficulty, ensuring connectivity for walkable cells.
        L0, L1: no internal walls (open field).
        L2: scattered single blocks.
        L3–L5: longer segments.
        """
        d = self.difficulty
        N = self.grid_size

        # Difficulties 0 and 1: open field (only borders)
        if d <= 1:
            self.walls = np.zeros((N, N), dtype=np.int32)
            self.walls[0, :] = 1
            self.walls[-1, :] = 1
            self.walls[:, 0] = 1
            self.walls[:, -1] = 1
            return

        # L2–L5: we may create patterns, then enforce connectivity
        max_attempts = 20
        for _ in range(max_attempts):
            self.walls = np.zeros((N, N), dtype=np.int32)
            # Borders
            self.walls[0, :] = 1
            self.walls[-1, :] = 1
            self.walls[:, 0] = 1
            self.walls[:, -1] = 1

            if d == 2:
                self._add_scattered_blocks(num_blocks=10)
            elif d == 3:
                self._add_wall_segments(num_segments=3)
            elif d == 4:
                self._add_wall_segments(num_segments=4)
            else:  # d == 5
                self._add_wall_segments(num_segments=6)

            if self._is_fully_connected():
                return

        # Fallback: just borders
        self.walls = np.zeros((N, N), dtype=np.int32)
        self.walls[0, :] = 1
        self.walls[-1, :] = 1
        self.walls[:, 0] = 1
        self.walls[:, -1] = 1

    def _add_scattered_blocks(self, num_blocks: int):
        N = self.grid_size
        for _ in range(num_blocks):
            x = np.random.randint(1, N - 1)
            y = np.random.randint(1, N - 1)
            if self.walls[y, x] == 0:
                self.walls[y, x] = 1

    def _add_wall_segments(self, num_segments: int):
        """
        Add horizontal or vertical line segments of walls.
        Connectivity will be checked afterward.
        """
        N = self.grid_size
        for _ in range(num_segments):
            horizontal = (np.random.rand() < 0.5)
            if horizontal:
                y = np.random.randint(1, N - 1)
                max_len = min(7, N - 2)
                length = np.random.randint(3, max_len + 1)
                x_start = np.random.randint(1, N - length)
                for x in range(x_start, x_start + length):
                    if self.walls[y, x] == 0:
                        self.walls[y, x] = 1
            else:
                x = np.random.randint(1, N - 1)
                max_len = min(7, N - 2)
                length = np.random.randint(3, max_len + 1)
                y_start = np.random.randint(1, N - length)
                for y in range(y_start, y_start + length):
                    if self.walls[y, x] == 0:
                        self.walls[y, x] = 1

    def _is_fully_connected(self) -> bool:
        """
        BFS flood-fill to ensure all free cells are in a single connected component.
        """
        N = self.grid_size
        # find a free cell
        start = None
        for y in range(N):
            for x in range(N):
                if self.walls[y, x] == 0:
                    start = (x, y)
                    break
            if start:
                break

        if not start:
            return False

        q = deque([start])
        visited = set([start])

        while q:
            cx, cy = q.popleft()
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < N and 0 <= ny < N:
                    if self.walls[ny, nx] == 0 and (nx, ny) not in visited:
                        visited.add((nx, ny))
                        q.append((nx, ny))

        total_free = int(np.sum(self.walls == 0))
        return len(visited) == total_free

    def _random_empty_cell(self):
        while True:
            x = np.random.randint(1, self.grid_size - 1)
            y = np.random.randint(1, self.grid_size - 1)
            if (
                self.walls[y, x] == 0 and
                self.food[y, x] == 0 and
                self.danger[y, x] == 0 and
                (x, y) != (self.agent_x, self.agent_y)
            ):
                return x, y

    # ---------------------------------------------------
    # RESET
    # ---------------------------------------------------
    def reset(self):
        # Apply curriculum-level grid size, counts, rewards
        self._apply_level_params()

        # Create walls per difficulty
        self._init_walls()

        # Allocate maps
        self.food = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.danger = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.visited = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)

        self.ate_food = 0
        self.ate_danger = 0

        self.prev_action = None
        self.recent_positions = []

        # Place agent and items
        if self.difficulty in (4, 5):
            self._place_agent_and_items_level_4_5()
        else:
            self._place_agent_and_items_standard()

        self.total_food = int(np.sum(self.food))
        self.total_danger = int(np.sum(self.danger))

        self.health = self.cfg.max_health
        self.steps = 0

        return self._get_observation()

    def _place_agent_and_items_standard(self):
        # Agent anywhere not in a wall
        while True:
            self.agent_x = np.random.randint(1, self.grid_size - 1)
            self.agent_y = np.random.randint(1, self.grid_size - 1)
            if self.walls[self.agent_y, self.agent_x] == 0:
                break

        # Food
        for _ in range(self.cfg.num_food):
            x, y = self._random_empty_cell()
            self.food[y, x] = 1

        # Danger
        for _ in range(self.cfg.num_danger):
            x, y = self._random_empty_cell()
            self.danger[y, x] = 1

    def _place_agent_and_items_level_4_5(self):
        """
        L4 & L5:
          - Spawn agent near a danger (distance <= 2).
          - Food placed farther away (distance >= ~6).
        """
        N = self.grid_size

        # 1) Place agent at random free cell
        while True:
            self.agent_x = np.random.randint(1, N - 1)
            self.agent_y = np.random.randint(1, N - 1)
            if self.walls[self.agent_y, self.agent_x] == 0:
                break

        # 2) Place some dangers near the agent
        #    Then remaining dangers anywhere else.
        near_cells = []
        for y in range(1, N - 1):
            for x in range(1, N - 1):
                if self.walls[y, x] == 0:
                    manhattan = abs(x - self.agent_x) + abs(y - self.agent_y)
                    if 1 <= manhattan <= 2:  # "close to danger"
                        near_cells.append((x, y))

        np.random.shuffle(near_cells)
        num_d = self.cfg.num_danger
        num_near = min(max(2, num_d // 3), len(near_cells))  # at least 2 near if possible

        self.danger[:, :] = 0
        count = 0

        # place near-agent dangers
        for i in range(num_near):
            x, y = near_cells[i]
            self.danger[y, x] = 1
            count += 1

        # place remaining dangers anywhere
        while count < num_d:
            x = np.random.randint(1, N - 1)
            y = np.random.randint(1, N - 1)
            if self.walls[y, x] == 0 and self.danger[y, x] == 0 and (x, y) != (self.agent_x, self.agent_y):
                self.danger[y, x] = 1
                count += 1

        # 3) Place food far from agent
        self.food[:, :] = 0
        num_f = self.cfg.num_food
        placed_f = 0
        min_food_dist = 6 if N >= 15 else 5

        max_tries = 300
        while placed_f < num_f and max_tries > 0:
            max_tries -= 1
            x = np.random.randint(1, N - 1)
            y = np.random.randint(1, N - 1)
            if self.walls[y, x] == 0 and self.danger[y, x] == 0 and self.food[y, x] == 0:
                manhattan = abs(x - self.agent_x) + abs(y - self.agent_y)
                if manhattan >= min_food_dist:
                    self.food[y, x] = 1
                    placed_f += 1

        # Fallback: if we couldn't place enough far-away food, fill remaining anywhere
        while placed_f < num_f:
            x, y = self._random_empty_cell()
            self.food[y, x] = 1
            placed_f += 1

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
        moves = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        dx, dy = moves[action]
        nx, ny = self.agent_x + dx, self.agent_y + dy

        if (
            0 <= nx < self.grid_size and
            0 <= ny < self.grid_size and
            self.walls[ny, nx] == 0
        ):
            self.agent_x, self.agent_y = nx, ny

        # ------------ BACKTRACK + LOOP PENALTIES ----------
        reverse_pairs = {(0, 1), (1, 0), (2, 3), (3, 2)}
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

        # Food
        if self.food[self.agent_y, self.agent_x] == 1:
            self.food[self.agent_y, self.agent_x] = 0
            self.ate_food += 1
            self.health = min(self.cfg.max_health, self.health + self.cfg.food_heal)
            reward += self.cfg.reward_food

        # Danger
        if self.danger[self.agent_y, self.agent_x] == 1:
            self.danger[self.agent_y, self.agent_x] = 0
            self.ate_danger += 1
            self.health -= self.cfg.danger_damage
            reward += self.cfg.reward_danger

        # Episode termination
        if self.health <= 0:
            reward += self.cfg.reward_death
            done = True

        if np.sum(self.food) == 0:
            reward += self.cfg.reward_all_food
            done = True

        # Note: no max_steps termination; health decay handles it.

        obs = self._get_observation()

        info = dict(
            ate_food=self.ate_food,
            total_food=self.total_food,
            ate_danger=self.ate_danger,
            total_danger=self.total_danger
        )

        return obs, reward, done, info

    # ---------------------------------------------------
    # RENDERING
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

        self.screen.fill((0, 0, 0))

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
                    self.cfg.cell_size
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

        # ---- highlight view ----
        R = self.local_radius
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                vx = self.agent_x + dx
                vy = self.agent_y + dy
                if 0 <= vx < self.grid_size and 0 <= vy < self.grid_size:
                    overlay = pygame.Surface((self.cfg.cell_size, self.cfg.cell_size), pygame.SRCALPHA)
                    overlay.fill((255, 255, 0, 40))
                    self.screen.blit(overlay, (vx * self.cfg.cell_size, vy * self.cfg.cell_size))

        # Agent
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
            self.screen, (0, 200, 0),
            (bar_x, bar_y, int(bar_width * health_ratio), bar_height)
        )

        # Text
        text = self.font.render(
            f"Food: {self.ate_food}/{self.total_food}  "
            f"Danger: {self.ate_danger}/{self.total_danger}  "
            f"Diff: {self.difficulty}",
            True, (255, 255, 255)
        )
        self.screen.blit(text, (10, bar_y))

        pygame.display.flip()
        self.clock.tick(self.cfg.render_fps)

    def close(self):
        if self.screen:
            pygame.quit()
            self.screen = None
