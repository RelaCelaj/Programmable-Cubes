"""
Greedy heuristic for all three problems.

A solution is built one command at a time:
  1. pick a random cube that is not yet on a target cell of its own type,
  2. try its six pivot moves with the fast simulator (it applies the official
     move rules and is tested to give exactly the same results as the ESA
     simulator, see tests/test_fast_simulator.py),
  3. take the move that brings the cube closest (L1 distance) to the nearest
     free target cell of its type. If no move gets it closer, a non-improving
     move is taken only with a small probability (exploration); a move that
     would undo the cube's previous move is never taken.
The construction is repeated several times with different random choices.
Along each construction the official fitness is computed at regular
checkpoints, and the best prefix of all runs is kept (longer is not always
better, because the fitness also counts the number of commands).

Usage (from the project root):
    python solver_algorithms/heuristic_methods/greedy_solver.py ISS
    python solver_algorithms/heuristic_methods/greedy_solver.py JWST
    python solver_algorithms/heuristic_methods/greedy_solver.py Enterprise

Output:
    solver_algorithms/results_output/<problem>/heuristic_methods/   results JSON + plots
    final_submissions/greedy_<problem>_submission.json              competition submission
"""
import os
import sys
import time

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from solver_algorithms.common import (INVERSE_MOVE, evaluate, load_problem,  # noqa: E402
                                      problem_from_argv, save_results, save_submission)
from solver_algorithms.planning_methods.fast_cubes import FastCubes  # noqa: E402

KEY, TITLE, METHOD_DIR = "greedy", "Greedy", "heuristic_methods"

# runs: independent constructions; max_moves: length of one construction;
# explore: probability of taking a non-improving move; checkpoints: official
# fitness evaluations per construction (the best prefix is kept).
SETTINGS = {
    "ISS":        dict(runs=20, max_moves=1500,  explore=0.05, checkpoints=30),
    "JWST":       dict(runs=8,  max_moves=10000, explore=0.05, checkpoints=30),
    "Enterprise": dict(runs=5,  max_moves=40000, explore=0.05, checkpoints=30),
}
SEED = 42
MAX_FAILURES = 300  # stop a construction after this many steps in a row without a move


class GreedyBuilder:
    """Builds greedy command lists on the fast simulator."""

    def __init__(self, udp, init):
        self.init = init
        self.types = np.asarray(udp.initial_cube_types)
        self.tgt = np.asarray(udp.target_cube_positions)
        self.tgt_types = np.asarray(udp.target_cube_types)
        self.n = len(init)

    def run(self, max_moves, explore, rng, checkpoints):
        sim = FastCubes(self.init, frame_points=self.tgt)
        types = self.types
        # target cells in grid coordinates, per type, and the type wanted on each cell
        cells = {t: np.array([sim.cell(p) for p in self.tgt[self.tgt_types == t]]) for t in np.unique(self.tgt_types)}
        wanted = np.full(sim.grid.shape, -1, dtype=np.int64)
        for t, cs in cells.items():
            wanted[cs[:, 0], cs[:, 1], cs[:, 2]] = t
        lo, hi = np.asarray(sim.lo), np.asarray(sim.hi)

        def on_target(c):
            x, y, z = sim.pos[c]
            return wanted[x, y, z] == types[c]

        def free_cells(t):
            cs = cells[t]
            occ = sim.grid[cs[:, 0], cs[:, 1], cs[:, 2]]
            taken = (occ >= 0) & (types[np.maximum(occ, 0)] == t)
            return cs[~taken]

        wrong = [c for c in range(self.n) if not on_target(c)]
        last_move = {}
        commands, fails = [], 0
        while len(commands) < max_moves and fails < MAX_FAILURES and wrong:
            c = wrong[rng.integers(len(wrong))]
            free = free_cells(types[c])
            if len(free) == 0:
                fails += 1
                continue
            start = sim.pos[c].copy()
            d0 = np.abs(free - start).sum(axis=1).min()
            options = []
            for m in rng.permutation(6):
                if last_move.get(c) == INVERSE_MOVE[m]:
                    continue  # do not undo the previous move of this cube
                if sim.move(c, int(m)):
                    p = sim.pos[c]
                    if np.all(p >= lo) and np.all(p <= hi):
                        options.append((np.abs(free - p).sum(axis=1).min(), int(m)))
                    sim.teleport(c, tuple(int(v) for v in start))
            if not options:
                fails += 1
                continue
            d, m = min(options)
            if d >= d0 and rng.random() >= explore:
                fails += 1
                continue
            sim.move(c, m)
            commands.append((c, m))
            last_move[c] = m
            fails = 0
            if on_target(c):
                wrong.remove(c)
        return commands

    @staticmethod
    def best_prefix(udp, commands, checkpoints):
        """Official fitness at evenly spaced prefixes; returns (best prefix, its fitness, all values)."""
        if not commands:
            return [], evaluate(udp, []), []
        ends = sorted({max(1, round(len(commands) * k / checkpoints)) for k in range(1, checkpoints + 1)})
        values = [(evaluate(udp, commands[:e]), e) for e in ends]
        fit, e = min(values)
        return commands[:e], fit, [v for v, _ in values]


def greedy(problem, runs, max_moves, explore, checkpoints, seed=SEED):
    rng = np.random.default_rng(seed)
    udp, init = load_problem(problem)
    builder = GreedyBuilder(udp, init)

    best, best_fit = None, float("inf")
    all_fitness, best_fitness = [], []
    start = time.time()
    for _ in tqdm(range(runs), desc=f"Greedy {problem}"):
        commands = builder.run(max_moves, explore, rng, checkpoints)
        prefix, fit, values = builder.best_prefix(udp, commands, checkpoints)
        all_fitness += values
        if fit < best_fit:
            best, best_fit = prefix, fit
        best_fitness.append(best_fit)
    runtime = time.time() - start

    print(f"{problem}: best fitness {best_fit:.6f} with {len(best)} commands ({runtime:.1f} s)")
    data = dict(settings=dict(runs=runs, max_moves=max_moves, explore=explore, checkpoints=checkpoints, seed=seed),
                results=dict(best_fitness=best_fit, commands=len(best), runtime_seconds=runtime))
    save_results(problem, METHOD_DIR, KEY, TITLE, udp, best, data, all_fitness, best_fitness, "evaluation")
    save_submission(problem, KEY, TITLE, udp, best, best_fit)
    return best, best_fit


if __name__ == "__main__":
    p = problem_from_argv()
    greedy(p, **SETTINGS[p])
