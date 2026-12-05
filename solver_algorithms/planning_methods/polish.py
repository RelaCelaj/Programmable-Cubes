"""
Polish a saved plan with alternating forward and reverse shortening rounds.

Forward round: goal swaps, 3-cycles, dropping blocks, retiming and rerouting
on the plan as it is (prune.py, all with block repair).

Reverse round: the plan is played backwards (every move inverted, m ^ 1),
which leads from its final state back to the initial layout. The same
operations run on this reversed plan; there the first blocks of the forward
plan are the last ones, so a goal swap changes which cube leaves from which
start position. Afterwards the plan is turned forward again: the cube that
ends on an initial position takes the ID of the initial cube there.

The submission file is only overwritten when the official fitness improves.

Usage (from the project root):
    python solver_algorithms/planning_methods/polish.py <ISS|JWST|Enterprise> [minutes per step] [rounds]
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.programmable_cubes_UDP import programmable_cubes_UDP
from src.submission_helper import create_submission
from solver_algorithms.planning_methods.fast_cubes import FastCubes
from solver_algorithms.planning_methods.planner import reverse_to_forward, to_chromosome
from solver_algorithms.planning_methods.prune import (cycle_goals, drop_blocks, replay, reroute, retime,
                                                       swap_goals)
from solver_algorithms.planning_methods.run_planner import (CHALLENGE_ID, load_saved_commands,
                                                            padded_decision_vector)


def counter(cells, cell_types, cube_types):
    """Number of cubes standing on a cell of their own type."""
    type_at = {tuple(int(v) for v in p): int(t) for p, t in zip(cells, cell_types)}
    return lambda pos: sum(type_at.get(tuple(int(v) for v in p)) == int(t) for p, t in zip(pos, cube_types))


def shorten(init_pos, frame, commands, types, count_correct, minutes, log):
    for name, step in (("swaps", lambda c: swap_goals(init_pos, frame, c, types, count_correct, minutes)),
                       ("swaps (wider)", lambda c: swap_goals(init_pos, frame, c, types, count_correct, minutes,
                                                             min_est=-6)),
                       ("3-cycles", lambda c: cycle_goals(init_pos, frame, c, types, count_correct, minutes)),
                       ("drop blocks", lambda c: drop_blocks(init_pos, frame, c, count_correct, minutes)),
                       ("retime", lambda c: retime(init_pos, frame, c, count_correct, minutes)),
                       ("reroute", lambda c: reroute(init_pos, frame, c))):
        t, before = time.time(), len(commands)
        commands = step(commands)
        log(f"    {name}: {before} -> {len(commands)} ({time.time() - t:.0f} s)")
    return commands


def reverse_round(init_pos, tgt, commands, types, minutes, log):
    final = replay(init_pos, tgt, commands)
    rev = [(c, m ^ 1) for c, m in reversed(commands)]
    rev = shorten(final, init_pos, rev, types, counter(init_pos, types, types), minutes, log)
    sim = FastCubes(final, frame_points=init_pos)
    for c, m in rev:
        if not sim.move(c, m):
            return None
    return reverse_to_forward(rev, sim, init_pos, types, types)


def polish(problem, minutes=5.0, rounds=3, log=print):
    udp = programmable_cubes_UDP(problem)
    init = np.load(os.path.join(udp.setup["path"], "Initial_Config.npy"))
    tgt, tgt_types, types = udp.target_cube_positions, udp.target_cube_types, udp.initial_cube_types
    path = f"final_submissions/planner_{problem.lower()}_submission.json"
    commands = load_saved_commands(path)
    best_fit = udp.fitness(to_chromosome(commands))[0]
    log(f"{problem}: start {len(commands)} commands, fitness {best_fit:.5f}")
    for r in range(rounds):
        log(f"  round {r + 1}, forward")
        commands = shorten(init, tgt, commands, types, counter(tgt, tgt_types, types), minutes, log)
        log(f"  round {r + 1}, reverse")
        back = reverse_round(init, tgt, commands, types, minutes, log)
        if back is not None and udp.fitness(to_chromosome(back))[0] <= udp.fitness(to_chromosome(commands))[0]:
            commands = back
        fit = udp.fitness(to_chromosome(commands))[0]
        log(f"  round {r + 1}: {len(commands)} commands, fitness {fit:.5f}")
        if fit < best_fit:
            best_fit = fit
            final = replay(init, tgt, commands)
            correct = counter(tgt, tgt_types, types)(final)
            create_submission(CHALLENGE_ID, problem.lower(),
                              padded_decision_vector(commands, udp.setup["max_cmds"]), path,
                              name=f"Path planning solver - {problem}",
                              description=f"fitness {fit:.5f}, {correct}/{len(types)} cubes, {len(commands)} commands")
            log(f"  saved {path}")
    return commands


if __name__ == "__main__":
    polish(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 5.0,
           int(sys.argv[3]) if len(sys.argv) > 3 else 3)
