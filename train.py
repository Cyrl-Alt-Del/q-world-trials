
# IMPORTS
# ------------------------------------------------------------

from dataclasses import asdict, dataclass                       # settings
from datetime import datetime                                   # name results by date and time
from pathlib import Path                                        # find Q World Results inside the Q World folder
from typing import Callable                                  
import csv                 
import numpy as np               
from q_world import ACTION_ARROWS, ACTION_NAMES, QWorld

# Agent
## Q table:  Q[state, action] = expected points for next action from here, assuming best play
## after each step: new guess = old guess + learning_rate * (reward + discount * best guess - old guess)
## choosing: with chance (epsilon) a random move (explore), otherwise the move with the highest Q (exploit)
##     epsilon high and falling, so: explore more first, exploit more later

# Each training writes to a new folder:
##   Q World Results
##     summary.txt          settings, results, and a check of the learned policy
##     q_table.csv          the Q table with a row per state
##     policy.txt           learned policy, as arrows, for each possible gem position
##     policy.png           arrows over learned value of each cell
##     learning_curve.png   gems collected
##     episode_0001.gif...  training episodes as gif_episodes


# SETTINGS
# ------------------------------------------------------------

@dataclass(frozen=True)                                         # agent's settings
class Learner:
    learning_rate: float = 0.1                                  # how far each guess moves towards new estimate (0 to 1)
    discount: float = 0.9                                       # next action discountingL: how much a point next step is worth vs one nowh
    epsilon_start: float = 1.0                                  # chance of a random move before training
    epsilon_end: float = 0.05                                   
    epsilon_decay_episodes: int = 1000                          # epsilon falls from start to end

    def __post_init__(self):                                   
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be above 0 and at most 1.")
        if not 0 <= self.discount < 1:
            raise ValueError("discount must be at least 0 and below 1.")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Need 0 <= epsilon_end <= epsilon_start <= 1.")
        if self.epsilon_decay_episodes < 1:
            raise ValueError("epsilon_decay_episodes must be at least 1.")


@dataclass(frozen=True)                                         # one training block
class Training:
    num_episodes: int = 1000
    gif_episodes: tuple = (1, 10, 100, 250, 500, 1000)          # save GIFs 
                                                                
    gif_frame_ms: int = 100                                     # frame length in ms
    seed: int = 0                                               

    def __post_init__(self):
        if self.num_episodes < 1:
            raise ValueError("num_episodes must be at least 1.")
        bad = [e for e in self.gif_episodes if not 1 <= e <= self.num_episodes]
        if bad:
            raise ValueError(f"gif_episodes {bad} are outside 1 to {self.num_episodes}.")


RESULTS = Path(__file__).resolve().parent / "Q World Results"   # inside the Q World folder; one sub-folder per agent


# REPRESENTATION
# ------------------------------------------------------------

@dataclass(frozen=True)
class Representation:
    name: str    
    num_states: Callable                                        # (world) -> number of rows in the Q table
    state: Callable                                             # (world, (agent row, agent col, gem row, gem col)) -> row number
    describe: Callable                                          # (world, row number) -> {column name: value}, for q_table.csv


def situations(world):                                          # every (agent row, agent col, gem row, gem col) that can happen:
    n = world.size                                              # any two different cells becausde agent gems just move when picked up
    return [(ar, ac, gr, gc) for ar in range(n) for ac in range(n) for gr in range(n) for gc in range(n)
            if (ar, ac) != (gr, gc)]


# TRAINING
# ------------------------------------------------------------

def epsilon_at(learner, episode):                              
    progress = min((episode - 1) / learner.epsilon_decay_episodes, 1.0)
    return learner.epsilon_start + progress * (learner.epsilon_end - learner.epsilon_start)


def choose_action(Q, s, epsilon, rng):                          # epsilon-greedy
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))                    # explore
    best = np.flatnonzero(Q[s] == Q[s].max())                   # every action with the highest Q
    return int(rng.choice(best))                                # exploit; random choice among equally good ones, 


def train(world, rep, learner, training):                       # -> Q table, visit counts, gems per episode, GIF frames
    rng = np.random.default_rng(training.seed)         
    Q = np.zeros((rep.num_states(world), world.num_actions))   
    visits = np.zeros(Q.shape, dtype=int)                       # how often each (state, action) was tried
    gems_per_episode = []
    frames = {}                                            

    for episode in range(1, training.num_episodes + 1):
        epsilon = epsilon_at(learner, episode)
        recording = episode in training.gif_episodes
        s = rep.state(world, world.reset(rng))                  # world reports positions; the agent turns them into its state
        gems, done = 0, False
        if recording:
            frames[episode] = [(world.render(), 0, gems)]       # step 0 = start

        while not done:
            a = choose_action(Q, s, epsilon, rng)
            seen, reward, done = world.step(a, rng)
            s_next = rep.state(world, seen)

            target = reward + learner.discount * Q[s_next].max()   # what this move was worth
            Q[s, a] += learner.learning_rate * (target - Q[s, a])  # nudge the old guess
            visits[s, a] += 1

            s = s_next
            gems += reward
            if recording:
                frames[episode].append((world.render(), world.t, gems))

        gems_per_episode.append(gems)

    return Q, visits, np.array(gems_per_episode), frames


# CHECK - CLAUDE :) 
# ------------------------------------------------------------


def check_policy(world, rep, Q):                                
    wrong = []
    all_situations = situations(world)
    for ar, ac, gr, gc in all_situations:
        a = int(Q[rep.state(world, (ar, ac, gr, gc))].argmax()) # the greedy move
        nr = min(max(ar + (a == 2) - (a == 1), 0), world.size - 1)   # where it lands
        nc = min(max(ac + (a == 4) - (a == 3), 0), world.size - 1)
        if abs(nr - gr) + abs(nc - gc) != abs(ar - gr) + abs(ac - gc) - 1:
            wrong.append((ar, ac, gr, gc))
    return 1 - len(wrong) / len(all_situations), wrong


# SAVING -- CLAUDE :) 
# ------------------------------------------------------------

def save_q_table(world, rep, Q, visits, folder):                # one row per state, so a spreadsheet can sort and filter it
    np.save(folder / "q_table.npy", Q)
    with open(folder / "q_table.csv", "w", newline="") as f:
        out = csv.writer(f)
        labels = list(rep.describe(world, 0))                   # the columns that say what each state means
        out.writerow(["state", *labels, *[f"Q_{name}" for name in ACTION_NAMES], "best_action", "times_visited"])
        for s in range(Q.shape[0]):
            best = ACTION_NAMES[int(Q[s].argmax())] if visits[s].sum() else "never visited"   # states that can't happen
            out.writerow([s, *rep.describe(world, s).values(), *[f"{q:.4f}" for q in Q[s]],
                          best, int(visits[s].sum())])


def policy_grid(world, rep, Q, gem):                            # greedy move from every cell, for one gem position
    return [[None if (ar, ac) == gem else int(Q[rep.state(world, (ar, ac, *gem))].argmax())
             for ac in range(world.size)] for ar in range(world.size)]


def save_policy_text(world, rep, Q, folder):                    # one small grid per gem position: G = gem, arrow = greedy move from that cell
    n = world.size
    blocks = []
    for gr in range(n):
        for gc in range(n):
            lines = [f"Gem at row {gr}, col {gc}"]
            for row in policy_grid(world, rep, Q, (gr, gc)):
                lines.append(" ".join("G" if a is None else ACTION_ARROWS[a] for a in row))
            blocks.append(lines)

    width = max(len(line) for b in blocks for line in b) + 4   # lay the grids out n across, like the grid itself
    text = [f"{rep.name} learned policy: the greedy action from every cell, for each gem position.",
            f"Arrows: {', '.join(f'{arr} {name}' for arr, name in zip(ACTION_ARROWS, ACTION_NAMES))}. "
            "G: the gem.", ""]
    for i in range(0, len(blocks), n):
        group = blocks[i:i + n]
        for line_no in range(len(group[0])):
            text.append("".join(b[line_no].ljust(width) for b in group).rstrip())
        text.append("")
    (folder / "policy.txt").write_text("\n".join(text), encoding="utf-8")


def save_policy_picture(world, rep, Q, folder):                 # the same grids, drawn over the learned value of each cell (max Q):
                                                                # the agent's picture of how good it is to be where. Cells that share
                                                                # a state share a colour, so Q-8 shows blocks where Q-625 shows a slope
    import matplotlib
    matplotlib.use("Agg")                                       # draw to a file, no window
    import matplotlib.pyplot as plt

    n = world.size
    V = Q.max(axis=1)                                           # value of each state = its best Q
    seen = [V[rep.state(world, x)] for x in situations(world)]  # colour scale from states that can happen
    fig, axes = plt.subplots(n, n, figsize=(2 * n, 2 * n))      # one panel per gem position
    arrow_dx = {1: (0, -0.3), 2: (0, 0.3), 3: (-0.3, 0), 4: (0.3, 0)}   # action -> arrow (x change, y change)
    for gr in range(n):
        for gc in range(n):
            ax = axes[gr, gc]
            grid = np.array([[np.nan if (ar, ac) == (gr, gc) else V[rep.state(world, (ar, ac, gr, gc))]   # blank under the gem
                              for ac in range(n)] for ar in range(n)])
            ax.imshow(grid, cmap="viridis", vmin=min(seen), vmax=max(seen))
            ax.text(gc, gr, "G", ha="center", va="center", color="#3caa46", fontweight="bold")
            for ar, row in enumerate(policy_grid(world, rep, Q, (gr, gc))):
                for ac, a in enumerate(row):
                    if a is None:
                        continue
                    if a == 0:
                        ax.plot(ac, ar, "o", color="white", markersize=3)   # stay = dot
                    else:
                        dx, dy = arrow_dx[a]
                        ax.arrow(ac - dx / 2, ar - dy / 2, dx, dy, color="white",
                                 head_width=0.18, length_includes_head=True)
            ax.set_title(f"gem ({gr},{gc})", fontsize=8)
            ax.set_xticks([])                                   # hide axes
            ax.set_yticks([])
    fig.suptitle(f"{rep.name}: learned policy (arrows) over learned value max Q (colour), one panel per gem position")
    fig.colorbar(axes[0, 0].images[0], ax=axes, shrink=0.6, label="max Q")
    fig.savefig(folder / "policy.png", dpi=120)
    plt.close(fig)


def save_learning_curve(rep, gems_per_episode, learner, folder):   # gems per episode, plus a rolling average
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes = np.arange(1, len(gems_per_episode) + 1)
    window = 20                                                 # rolling average over this many episodes
    smooth = np.convolve(gems_per_episode, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(episodes, gems_per_episode, color="#bbbbbb", linewidth=0.8, label="each episode")
    ax.plot(episodes[window - 1:], smooth, color="#3caa46", label=f"average of last {window}")
    ax.axvline(learner.epsilon_decay_episodes, color="#888888", linestyle=":",
               label="exploration reaches its minimum")
    ax.set_title(rep.name)
    ax.set_xlabel("episode")
    ax.set_ylabel("gems collected")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "learning_curve.png", dpi=120)
    plt.close(fig)


def save_gif(frames, episode, frame_ms, folder):               # each frame gets a strip on top: episode, step, score
    from PIL import Image, ImageDraw

    images = []
    for img, t, gems in frames:
        strip = np.full((22, img.shape[1], 3), 255, np.uint8)   # white strip for the text
        frame = Image.fromarray(np.vstack([strip, img]))
        ImageDraw.Draw(frame).text((4, 5), f"ep {episode}  step {t}  gems {gems:.0f}", fill=(0, 0, 0))
        images.append(frame)
    images[0].save(folder / f"episode_{episode:04d}.gif", save_all=True,
                   append_images=images[1:], duration=frame_ms, loop=0)


def save_summary(world, rep, learner, training, Q, visits, gems_per_episode, share_right, wrong, folder):
    def last(k):                                                # mean gems over the last k episodes
        return gems_per_episode[-k:].mean()

    cells = [(r, c) for r in range(world.size) for c in range(world.size)]
    mean_distance = np.mean([abs(r1 - r2) + abs(c1 - c2)        # perfect play needs, on average, the distance between two different
                             for r1, c1 in cells for r2, c2 in cells if (r1, c1) != (r2, c2)])   # random cells per gem;
    perfect = world.config.num_steps / mean_distance            # worked out here, not typed in
    used = len({rep.state(world, x) for x in situations(world)})   # states that can actually happen

    lines = [
        f"Q World, {rep.name}: one training block",
        f"Saved {datetime.now():%d %b %Y, %H:%M:%S}",
        "",
        "World:    " + ", ".join(f"{k}={v}" for k, v in asdict(world.config).items()),
        "Learner:  " + ", ".join(f"{k}={v}" for k, v in asdict(learner).items()),
        "Training: " + ", ".join(f"{k}={v}" for k, v in asdict(training).items()),
        f"States:   {Q.shape[0]} rows in the Q table, {used} can happen, {int((visits.sum(axis=1) > 0).sum())} visited",
        "",
        "Gems collected per episode",
        f"  first 10 episodes: {gems_per_episode[:10].mean():.1f}",
        f"  last 100 episodes: {last(100):.1f}",
        f"  a perfect agent: about {perfect:.0f} ({mean_distance:.2f} steps per gem on average)",
        f"  (the trained agent still takes a random action {learner.epsilon_end:.0%} of the time)",
        "",
        "Check: does the greedy action step straight towards the gem?",
        f"  yes in {share_right:.1%} of the {len(situations(world))} situations that can happen",
    ]
    if wrong:
        lines.append("  situations where it doesn't (agent row, agent col, gem row, gem col):")
        lines += [f"    {x}" for x in wrong[:50]]
        if len(wrong) > 50:
            lines.append(f"    ... and {len(wrong) - 50} more; see policy.txt")
    (folder / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


# RUN (call by agent)
# ------------------------------------------------------------

def run(rep, world=None, learner=None, training=None):         
    world = world or QWorld()
    learner = learner or Learner()
    training = training or Training()

    folder = RESULTS / rep.name.replace("-", " ") / f"{datetime.now():%Y-%m-%d_%H-%M-%S}"   
                                                               
    folder.mkdir(parents=True)
    print(f"{rep.name}: training for {training.num_episodes} episodes of {world.config.num_steps} steps...")

    Q, visits, gems_per_episode, frames = train(world, rep, learner, training)
    share_right, wrong = check_policy(world, rep, Q)

    save_q_table(world, rep, Q, visits, folder)
    save_policy_text(world, rep, Q, folder)
    save_policy_picture(world, rep, Q, folder)
    save_learning_curve(rep, gems_per_episode, learner, folder)
    for episode, episode_frames in frames.items():
        save_gif(episode_frames, episode, training.gif_frame_ms, folder)
    summary = save_summary(world, rep, learner, training, Q, visits, gems_per_episode, share_right, wrong, folder)

    print("\n".join(summary[6:16]))
    print(f"\nSaved to {folder}")
    return folder
