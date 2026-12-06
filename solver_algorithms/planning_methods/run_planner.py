"""
Run the path planning solver for one problem and save everything:

* solver_algorithms/results_output/<problem>/planning_methods/  plots + JSON results
* final_submissions/planner_<problem>_submission.json           competition submission

If a submission from an earlier run exists, the search continues from it,
so running the script again can only keep or improve the result.
"""
import json
import os
import sys
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, repo_root)

from src.programmable_cubes_UDP import programmable_cubes_UDP
from src.submission_helper import create_submission
from solver_algorithms.planning_methods.planner import solve, to_chromosome

CHALLENGE_ID = "spoc-3-programmable-cubes"

# What works best for each problem (found by experiments, see README):
# ISS and Enterprise are solved best forward; JWST only gets complete in the
# reverse direction with growth ordering, neutral kicks and a bridge.
# The LNS works in both directions on ISS and JWST: forward steps re-plan the
# end of the best plan, reverse steps re-plan its beginning.
SETTINGS = {
    "ISS": dict(multistart_share=0.02, anneal_start=8.0, anneal_end=1.0,
                shorten_forward=0.1, shorten_reverse=0.1, lns_reverse_share=0.5, polish=1.0,
                lns_partner=True),
    "JWST": dict(directions=("reverse",), shorten_reverse=1.5, shorten_forward=1.5, multistart_share=0.02,
                 anneal_start=150.0, anneal_end=5.0, restart_after=100, tail_bias=0.3, lns_reverse_share=0.7,
                 fixed_params=dict(rank_mode="grow", neutral_kicks=0.3, max_kicks=3000)),
    "Enterprise": dict(directions=("forward",),
                       fixed_params=dict(rare_priority=5.0, vacancy_routing=True, vacancy_time=120.0)),
}


def load_saved_commands(path):
    """Command list stored in an earlier submission file (None if there is none)."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        vector = json.load(f)[0]["decisionVector"]
    commands = []
    for i in range(0, len(vector) - 1, 2):
        if vector[i] == -1:
            break
        commands.append((int(vector[i]), int(vector[i + 1])))
    return commands or None


def padded_decision_vector(commands, max_cmds):
    """Fixed-length vector: commands, then (-1, 0) no-op pairs, then the final -1."""
    vector = [v for c, m in commands for v in (int(c), int(m))]
    vector += [-1, 0] * (max_cmds - len(commands))
    vector.append(-1)
    return vector


def count_correct(udp):
    correct = 0
    final = udp.final_cube_positions
    for t in range(udp.setup["num_cube_types"]):
        targets = {tuple(p) for p in udp.target_cube_positions[udp.target_cube_types == t].tolist()}
        correct += sum(tuple(p) in targets for p in final[udp.initial_cube_types == t].tolist())
    return correct


def run(problem, minutes, seed=0):
    os.chdir(repo_root)
    udp = programmable_cubes_UDP(problem)
    setup = udp.setup
    init = np.load(os.path.join(setup["path"], "Initial_Config.npy"))
    n, max_cmds = len(init), setup["max_cmds"]
    key = problem.lower()
    submission_path = os.path.join(repo_root, "final_submissions", f"planner_{key}_submission.json")
    results_dir = os.path.join(repo_root, "solver_algorithms", "results_output", key, "planning_methods")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 80)
    print(f"PATH PLANNING SOLVER - {problem}")
    print(f"cubes: {n} | cube types: {setup['num_cube_types']} | command limit: {max_cmds} | time budget: {minutes} min")
    print("=" * 80)

    saved = load_saved_commands(submission_path)
    start = time.time()
    best = solve(udp, init, minutes=minutes, seed=seed, initial=saved, **SETTINGS.get(problem, {}))
    elapsed = time.time() - start

    # Official verification of the final solution
    commands = best["commands"]
    fitness = float(udp.fitness(to_chromosome(commands))[0])
    correct = count_correct(udp)
    print("-" * 80)
    print(f"official fitness: {fitness:.5f} | correct cubes: {correct}/{n} | commands: {len(commands)}")
    print(f"planner runs: {best['runs']} | LNS steps: {best['lns_steps']} | time: {elapsed:.1f} s")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_types = list(range(setup["num_cube_types"]))
    udp.plot("ensemble", all_types)
    plt.savefig(os.path.join(results_dir, f"planner_{key}_ensemble_{stamp}.png"), dpi=200, bbox_inches="tight")
    plt.close("all")
    udp.plot("target", all_types)
    plt.savefig(os.path.join(results_dir, f"planner_{key}_target_{stamp}.png"), dpi=200, bbox_inches="tight")
    plt.close("all")

    if best["trace"]:
        t, f = zip(*best["trace"])
        plt.figure(figsize=(8, 4.5))
        plt.step(t, f, where="post", color="darkblue", linewidth=2)
        plt.xlabel("time (s)")
        plt.ylabel("best fitness (lower is better)")
        plt.title(f"Path planning solver - {problem}")
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(results_dir, f"planner_{key}_convergence_{stamp}.png"), dpi=200, bbox_inches="tight")
        plt.close("all")

    with open(os.path.join(results_dir, f"planner_{key}_results_{stamp}.json"), "w") as f:
        json.dump({
            "problem": problem,
            "algorithm": "path planning (BFS + ejection chains + multi-start + LNS)",
            "fitness": fitness,
            "correct_cubes": correct,
            "num_cubes": n,
            "commands": len(commands),
            "max_commands": max_cmds,
            "runtime_seconds": elapsed,
            "planner_runs": best["runs"],
            "lns_steps": best["lns_steps"],
            "best_run": best["run"],
            "trace": best["trace"],
        }, f, indent=2)

    create_submission(CHALLENGE_ID, key, padded_decision_vector(commands, max_cmds), submission_path,
                      name=f"Path planning solver - {problem}",
                      description=f"fitness {fitness:.5f}, {correct}/{n} cubes, {len(commands)} commands")
    print(f"submission saved: {submission_path}")
    return fitness


if __name__ == "__main__":
    problem = sys.argv[1] if len(sys.argv) > 1 else "ISS"
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    run(problem, minutes, seed)
