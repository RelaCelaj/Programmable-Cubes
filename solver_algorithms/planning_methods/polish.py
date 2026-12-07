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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from solver_algorithms.planning_methods.fast_cubes import FastCubes
from solver_algorithms.planning_methods.planner import reverse_to_forward
from solver_algorithms.planning_methods.prune import (cycle_goals, drop_blocks, replay, reroute, retime,
                                                       swap_goals)
from solver_algorithms.common import (evaluate, load_problem, load_saved_commands, problem_from_argv,
                                      save_submission, submission_path)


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
    udp, init = load_problem(problem)
    tgt, tgt_types, types = udp.target_cube_positions, udp.target_cube_types, udp.initial_cube_types
    commands = load_saved_commands(submission_path(problem, "planner"))
    best_fit = evaluate(udp, commands)
    log(f"{problem}: start {len(commands)} commands, fitness {best_fit:.5f}")
    for r in range(rounds):
        log(f"  round {r + 1}, forward")
        commands = shorten(init, tgt, commands, types, counter(tgt, tgt_types, types), minutes, log)
        log(f"  round {r + 1}, reverse")
        back = reverse_round(init, tgt, commands, types, minutes, log)
        if back is not None and evaluate(udp, back) <= evaluate(udp, commands):
            commands = back
        fit = evaluate(udp, commands)
        log(f"  round {r + 1}: {len(commands)} commands, fitness {fit:.5f}")
        if fit < best_fit:
            best_fit = fit
            save_submission(problem, "planner", "Path planning solver", udp, commands, fit)
    return commands


if __name__ == "__main__":
    polish(problem_from_argv(), float(sys.argv[2]) if len(sys.argv) > 2 else 5.0,
           int(sys.argv[3]) if len(sys.argv) > 3 else 3)
