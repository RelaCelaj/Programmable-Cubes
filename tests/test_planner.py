"""
A single run of the path planner on ISS must produce a legal plan (checked with
the official simulator) that places almost every cube.

Run from the project root:
    python tests/test_planner.py
or  python -m pytest tests
"""
import os
import sys

import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, repo_root)
os.chdir(repo_root)

from src.programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP
from solver_algorithms.planning_methods.planner import best_prefix, plan, to_chromosome


def run_iss_plan(seed=3):
    udp = programmable_cubes_UDP("ISS")
    init = np.load(os.path.join(udp.setup["path"], "Initial_Config.npy"))
    commands, _, history = plan(init, udp.initial_cube_types, udp.target_cube_positions,
                                udp.target_cube_types, seed=seed)
    commands = commands[:best_prefix(history, len(init), udp.setup["max_cmds"])]

    # every planned command must be legal for the official simulator
    official = ProgrammableCubes(init)
    for i, (cube, move) in enumerate(commands):
        assert official.apply_single_update_step(cube, move) == 1, f"command {i} is illegal"
    fitness = udp.fitness(to_chromosome(commands))[0]
    return fitness, len(commands)


def test_iss_plan():
    fitness, _ = run_iss_plan()
    assert fitness < -0.9, f"planner fitness {fitness:.4f} is worse than expected"


if __name__ == "__main__":
    fitness, length = run_iss_plan()
    print(f"ISS single planner run: {length} legal commands, official fitness {fitness:.5f}  OK")
