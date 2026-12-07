"""
Random Search baseline for all three problems.

Each iteration draws a random solution: a random number of commands, each one a
random cube with a random move (0-5). Every solution is evaluated with the
official ESA simulator and the best one is kept. Commands that the simulator
rejects are simply skipped by it, exactly as on the competition platform.

Usage (from the project root):
    python solver_algorithms/baseline_methods/random_search.py ISS
    python solver_algorithms/baseline_methods/random_search.py JWST
    python solver_algorithms/baseline_methods/random_search.py Enterprise

Output:
    solver_algorithms/results_output/<problem>/baseline_methods/   results JSON + plots
    final_submissions/random_search_<problem>_submission.json      competition submission
"""
import os
import random
import sys
import time

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from solver_algorithms.common import (evaluate, load_problem, problem_from_argv,  # noqa: E402
                                      save_results, save_submission)

KEY, TITLE, METHOD_DIR = "random_search", "Random Search", "baseline_methods"

# Only the size of the search differs between the problems: larger structures
# get longer random solutions and, because every evaluation is slower, fewer iterations.
SETTINGS = {
    "ISS":        dict(iterations=1000, max_moves=200),
    "JWST":       dict(iterations=1000, max_moves=3000),
    "Enterprise": dict(iterations=500,  max_moves=2000),
}
SEED = 42


def random_solution(num_cubes, max_moves):
    """A random number (1..max_moves) of random (cube, move) commands."""
    length = random.randint(1, max_moves)
    return [(random.randrange(num_cubes), random.randrange(6)) for _ in range(length)]


def random_search(problem, iterations, max_moves, seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    udp, _ = load_problem(problem)
    num_cubes = udp.setup["num_cubes"]

    best, best_fit = None, float("inf")
    all_fitness, best_fitness = [], []
    start = time.time()
    for _ in tqdm(range(iterations), desc=f"Random Search {problem}"):
        commands = random_solution(num_cubes, max_moves)
        fit = evaluate(udp, commands)
        all_fitness.append(fit)
        if fit < best_fit:
            best, best_fit = commands, fit
        best_fitness.append(best_fit)
    runtime = time.time() - start

    print(f"{problem}: best fitness {best_fit:.6f} with {len(best)} commands ({runtime:.1f} s)")
    data = dict(settings=dict(iterations=iterations, max_moves=max_moves, seed=seed),
                results=dict(best_fitness=best_fit, commands=len(best), runtime_seconds=runtime,
                             mean_fitness=float(np.mean(all_fitness)), std_fitness=float(np.std(all_fitness))))
    save_results(problem, METHOD_DIR, KEY, TITLE, udp, best, data, all_fitness, best_fitness, "iteration")
    save_submission(problem, KEY, TITLE, udp, best, best_fit)
    return best, best_fit


if __name__ == "__main__":
    p = problem_from_argv()
    random_search(p, **SETTINGS[p])
