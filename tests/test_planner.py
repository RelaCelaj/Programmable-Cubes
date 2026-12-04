"""
A single run of the path planner on ISS must produce a legal plan (checked with
the official simulator) that places almost every cube. The saved JWST plan is
used to check the forward/reverse conversion and the block rerouting.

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
from solver_algorithms.planning_methods.fast_cubes import FastCubes
from solver_algorithms.planning_methods.planner import (best_prefix, forward_to_reverse, plan,
                                                        reverse_to_forward, to_chromosome)
from solver_algorithms.planning_methods.prune import _end_cells, _repair, reroute, retarget, retime, swap_goals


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


def check_saved_jwst_plan():
    """The saved JWST plan survives forward -> reverse -> forward unchanged, and
    rerouting keeps it legal with the same fitness or better."""
    from solver_algorithms.planning_methods.run_planner import load_saved_commands
    udp = programmable_cubes_UDP("JWST")
    init = np.load(os.path.join(udp.setup["path"], "Initial_Config.npy"))
    commands = load_saved_commands("final_submissions/planner_jwst_submission.json")
    fitness = udp.fitness(to_chromosome(commands))[0]
    rev = forward_to_reverse(commands, udp.final_cube_positions, udp.target_cube_positions,
                             udp.initial_cube_types, udp.target_cube_types)
    sim = FastCubes(udp.target_cube_positions, frame_points=init)
    for cube, move in rev:
        assert sim.move(cube, move), "reverse plan has an illegal move"
    back = reverse_to_forward(rev, sim, init, udp.initial_cube_types, udp.target_cube_types)
    assert back == commands, "forward -> reverse -> forward changed the plan"
    shorter = reroute(init, udp.target_cube_positions, commands)
    new_fitness = udp.fitness(to_chromosome(shorter))[0]
    assert new_fitness <= fitness, "reroute made the plan worse"
    target_type_at = {tuple(map(int, p)): int(t) for p, t in zip(udp.target_cube_positions, udp.target_cube_types)}
    count = lambda pos: sum(target_type_at.get(tuple(map(int, p))) == int(t) for p, t in zip(pos, udp.initial_cube_types))
    retimed = retime(init, udp.target_cube_positions, shorter, count, minutes=0.3)
    assert udp.fitness(to_chromosome(retimed))[0] <= new_fitness, "retime made the plan worse"
    swapped = retarget(init, udp.target_cube_positions, retimed, udp.initial_cube_types, count, minutes=0.3)
    assert udp.fitness(to_chromosome(swapped))[0] <= udp.fitness(to_chromosome(retimed))[0], "retarget made the plan worse"
    # an unchanged plan must pass the block repair unchanged
    ends = _end_cells(init, udp.target_cube_positions, swapped)
    assert _repair(init, udp.target_cube_positions, swapped, ends)[0] == swapped, "repair changed a legal plan"
    goals = swap_goals(init, udp.target_cube_positions, swapped, udp.initial_cube_types, count, minutes=0.3)
    assert udp.fitness(to_chromosome(goals))[0] <= udp.fitness(to_chromosome(swapped))[0], "swap_goals made the plan worse"
    return len(commands), len(goals)


def test_saved_jwst_plan():
    check_saved_jwst_plan()


if __name__ == "__main__":
    fitness, length = run_iss_plan()
    print(f"ISS single planner run: {length} legal commands, official fitness {fitness:.5f}  OK")
    before, after = check_saved_jwst_plan()
    print(f"JWST saved plan: reverse round trip OK, reroute + retime + retarget + swap_goals {before} -> {after} commands  OK")
