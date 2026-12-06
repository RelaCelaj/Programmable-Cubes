"""
Iterated local search on a saved plan (used for the last ISS commands).

One step:
  1. perturb: 1-4 random goal swaps between nearby cubes of the same type,
     either on the plan or on the reversed plan (block repair keeps the plan
     legal; the plan may get longer),
  2. polish with forward and reverse shortening rounds (polish.py),
  3. keep the result as the new current plan if it is not longer (sometimes
     also when it is), and jump back to the best plan now and then.
Several copies with different seeds run well in parallel. The submission is
only overwritten when the official fitness improves.

Usage (from the project root):
    python solver_algorithms/planning_methods/ils.py <ISS|JWST|Enterprise> [minutes] [seed]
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
from solver_algorithms.planning_methods.polish import counter, reverse_round, shorten
from solver_algorithms.planning_methods.prune import _blocks, _end_cells, _repair, replay
from solver_algorithms.planning_methods.run_planner import (CHALLENGE_ID, load_saved_commands,
                                                            padded_decision_vector)


def perturb(start, frame, commands, types, k, rng):
    """k random swaps of the end cells of two nearby same-type cubes' last blocks (with repair)."""
    for _ in range(k):
        ends = _end_cells(start, frame, commands)
        last = {}
        for s0, e0, c in _blocks(commands):
            last[c] = (s0, e0)
        cubes = sorted(last)
        a = cubes[int(rng.integers(len(cubes)))]
        same = [c for c in cubes if c != a and types[c] == types[a]]
        if not same:
            continue
        ea = np.array(ends[last[a][1] - 1])
        same.sort(key=lambda c: np.abs(np.array(ends[last[c][1] - 1]) - ea).sum())
        b = same[int(rng.integers(min(6, len(same))))]
        new_ends = list(ends)
        for i in range(*last[a]):
            new_ends[i] = ends[last[b][1] - 1]
        for i in range(*last[b]):
            new_ends[i] = ends[last[a][1] - 1]
        fixed = _repair(start, frame, commands, new_ends)
        if fixed is not None:
            commands = fixed[0]
    return commands


def iterated_search(problem, minutes=60.0, seed=0, step=0.15, log=print):
    udp = programmable_cubes_UDP(problem)
    init = np.load(os.path.join(udp.setup["path"], "Initial_Config.npy"))
    tgt, tgt_types, types = udp.target_cube_positions, udp.target_cube_types, udp.initial_cube_types
    count_correct = counter(tgt, tgt_types, types)
    path = f"final_submissions/planner_{problem.lower()}_submission.json"
    best = load_saved_commands(path)
    best_fit = udp.fitness(to_chromosome(best))[0]
    need = count_correct(replay(init, tgt, best))
    current = list(best)
    rng = np.random.default_rng(seed)
    quiet = lambda *a: None
    log(f"{problem}: start {len(best)} commands, fitness {best_fit:.5f}")
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        candidate = list(current)
        k = int(rng.integers(1, 5))
        if rng.random() < 0.5:
            candidate = perturb(init, tgt, candidate, types, k, rng)
        else:
            final = replay(init, tgt, candidate)
            rev = perturb(final, init, [(c, m ^ 1) for c, m in reversed(candidate)], types, k, rng)
            sim = FastCubes(final, frame_points=init)
            if not all(sim.move(c, m) for c, m in rev):
                continue
            candidate = reverse_to_forward(rev, sim, init, types, types)
            if candidate is None:
                continue
        for _ in range(3):
            before = len(candidate)
            candidate = shorten(init, tgt, candidate, types, count_correct, step, quiet)
            back = reverse_round(init, tgt, candidate, types, step, quiet)
            if back is not None and len(back) <= len(candidate):
                candidate = back
            if len(candidate) >= before:
                break
        final = replay(init, tgt, candidate)
        if final is None or count_correct(final) < need:
            continue
        fit = udp.fitness(to_chromosome(candidate))[0]
        if fit < best_fit:
            best, best_fit = list(candidate), fit
            create_submission(CHALLENGE_ID, problem.lower(),
                              padded_decision_vector(best, udp.setup["max_cmds"]), path,
                              name=f"Path planning solver - {problem}",
                              description=f"fitness {fit:.5f}, {need}/{len(types)} cubes, {len(best)} commands")
            log(f"  new best: {len(best)} commands, fitness {fit:.5f} (saved)")
        if len(candidate) <= len(current) or rng.random() < 0.1:
            current = candidate
        if rng.random() < 0.05:
            current = list(best)
    return best


if __name__ == "__main__":
    iterated_search(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 60.0,
                    int(sys.argv[3]) if len(sys.argv) > 3 else 0)
