
# IMPORTS
# ------------------------------------------------------------

from dataclasses import asdict, dataclass, replace              
import numpy as np                                              

# Q World
## is a 5 x 5 grid
## has one agent
## has one gem worth 1 point
## best play = walk the shortest path


# SETTINGS
# ------------------------------------------------------------

@dataclass(frozen=True)                                         
class Config:
    size: int = 5                                               # grid is size x size; the edges are walls
    gem_reward: float = 1.0                                     # points for gem
    num_steps: int = 200                                        # steps per episode

    def __post_init__(self):                                    
        if self.size < 2:
            raise ValueError("size must be at least 2, so the gem has somewhere to go.")
        if self.num_steps < 1:
            raise ValueError("num_steps must be at least 1.")


# MOVEMENT
# ------------------------------------------------------------

ACTION_NAMES = ("stay", "up", "down", "left", "right")          # action names
ACTION_ARROWS = ("·", "↑", "↓", "←", "→")                       # action policy visual
MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])    # actions


# WORLD
# ------------------------------------------------------------

class QWorld:

    def __init__(self, config: Config | None = None, **overrides):   
        self.config = replace(config or Config(), **overrides)  
        self.size = self.config.size
        self.num_actions = len(ACTION_NAMES)

    # REPORTS
    # ------------------------------------------------------------

    # Every step reports where things are: (agent row, agent col, gem row, gem col).
    # Agents can turn that into states in different ways (see q_625.py, q_80.py, q_8.py),

    def observe(self):
        return (int(self.agent[0]), int(self.agent[1]), int(self.gem[0]), int(self.gem[1]))

    # EPISODE
    # ------------------------------------------------------------

    def reset(self, rng):                                       # start an episode
        cells = rng.choice(self.size * self.size, size=2, replace=False)
        self.agent = np.array(divmod(cells[0], self.size))
        self.gem = np.array(divmod(cells[1], self.size))
        self.t = 0                                              # steps taken
        return self.observe()

    def step(self, action, rng):                                # one step -> (what the world reports, reward, done)
        self.agent = np.clip(self.agent + MOVES[action], 0, self.size - 1)   # move; clip = the edges block

        reward = 0.0
        if (self.agent == self.gem).all():                      #  pick up gem if on it
            reward = self.config.gem_reward
            empty = [c for c in range(self.size * self.size)    # every cell except the agent's
                     if c != self.agent[0] * self.size + self.agent[1]]
            self.gem = np.array(divmod(rng.choice(empty), self.size))   # spawn new gem immediately, never under agent

        self.t += 1
        done = self.t >= self.config.num_steps                  # finish episode
        return self.observe(), reward, done

    # GRAPHICS - for checking by eye and for the episode GIFs
    # ------------------------------------------------------------

    def render(self, cell_size=40):                             
        img = np.full((self.size, self.size, 3), 235, np.uint8) # floor:  grey
        img[self.gem[0], self.gem[1]] = (60, 170, 70)           # gem: green
        img[self.agent[0], self.agent[1]] = (230, 57, 57)       # agent: red
        img = img.repeat(cell_size, axis=0).repeat(cell_size, axis=1)  
        img[::cell_size, :] = 200                               # grid lines
        img[:, ::cell_size] = 200
        return img

    # TEXT
    # ------------------------------------------------------------

    def render_text(self):                                      # grid as text: agent 0, gem G
        grid = np.full((self.size, self.size), ".", dtype=object)
        grid[self.gem[0], self.gem[1]] = "G"
        grid[self.agent[0], self.agent[1]] = "0"
        return "\n".join("".join(row) for row in grid)


# WATCH - python q_world.py
# ------------------------------------------------------------

if __name__ == "__main__":
    world = QWorld()                                            # or QWorld(size=7), or QWorld(my_config)
    print("Settings:", asdict(world.config))
    print(f"Actions: {ACTION_NAMES}\n")

    rng = np.random.default_rng(0)                              # world's dice; same seed, same episode
    world.reset(rng)
    print("Start:\n" + world.render_text() + "\n")

    gems, done = 0.0, False
    while not done:                                             # random moves until the episode ends
        _, reward, done = world.step(rng.integers(world.num_actions), rng)
        gems += reward
    print(f"Random play, one episode of {world.config.num_steps} steps: {gems:.0f} gems")
