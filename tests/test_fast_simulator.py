"""
The fast simulator used by the path planning solver must give exactly the same
results as the official ESA simulator.

Random pivots are applied to both simulators; every decision (legal / illegal)
and the final cube positions must match.

Run from the project root:
    python tests/test_fast_simulator.py
or  python -m pytest tests
"""
import os
import sys

import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, repo_root)
os.chdir(repo_root)

from src.programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP
from solver_algorithms.planning_methods.fast_cubes import FastCubes

STEPS = {"ISS": 20000, "JWST": 10000, "Enterprise": 5000}


def check_problem(problem, steps, seed=1):
    udp = programmable_cubes_UDP(problem)
    init = np.load(os.path.join(udp.setup["path"], "Initial_Config.npy"))
    official = ProgrammableCubes(init)
    fast = FastCubes(init, frame_points=udp.target_cube_positions)
    rng = np.random.default_rng(seed)
    legal = 0
    for step in range(steps):
        cube, move = int(rng.integers(len(init))), int(rng.integers(6))
        a = bool(official.apply_single_update_step(cube, move))
        b = fast.move(cube, move)
        assert a == b, f"{problem}: step {step}, cube {cube}, move {move}: official={a}, fast={b}"
        legal += a
    assert np.array_equal(official.cube_position, fast.positions()), f"{problem}: final positions differ"
    return legal


def test_iss():
    check_problem("ISS", STEPS["ISS"])


def test_jwst():
    check_problem("JWST", STEPS["JWST"])


def test_enterprise():
    check_problem("Enterprise", STEPS["Enterprise"])


if __name__ == "__main__":
    for name, steps in STEPS.items():
        legal = check_problem(name, steps)
        print(f"{name:10s} OK  ({steps} random moves, {legal} legal, identical to the official simulator)")
