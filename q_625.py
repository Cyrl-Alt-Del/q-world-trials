
# Q-625
# ------------------------------------------------------------

## sees:    where it is and where the gem is: (agent row, agent col, gem row, gem col)
## states:  25 agent cells x 25 gem cells = 625. 600 happen; the other 25 have the agent on the gem 
##          which never really happens because the gem moves when collected
## so:      only the gem's position *relative to itself* matters.
##          agent works this out for 600 situations

# python q_625.py    one training block; results appear in Q World Results/Q 625/<date>_<time>/

from train import Representation, run                           # shared training and saving


def num_states(world):
    return world.size ** 4                                      


def state(world, seen):                                         # (agent row, agent col, gem row, gem col) -> one number, 0 to 624
    ar, ac, gr, gc = seen
    n = world.size
    return ((ar * n + ac) * n + gr) * n + gc                    


def describe(world, s):                                         
    n = world.size
    return {"agent_row": s // n**3, "agent_col": (s // n**2) % n,
            "gem_row": (s // n) % n, "gem_col": s % n}


if __name__ == "__main__":
    run(Representation("Q-625", num_states, state, describe))
