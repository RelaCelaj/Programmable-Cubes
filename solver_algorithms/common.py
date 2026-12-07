"""
Code shared by all algorithms (Random Search, Greedy, Genetic Algorithm, Path Planning).

Every algorithm works on all three problems (ISS, JWST, Enterprise); only its
SETTINGS differ per problem. This module holds everything the algorithms have
in common:

* loading a problem and reading its name from the command line,
* reading a saved submission back into a command list,
* the solution format: a list of (cube, move) commands, turned into the
  official chromosome [cube, move, cube, move, ..., -1],
* evaluation with the official ESA simulator and fitness function,
* saving results (JSON + plots) to solver_algorithms/results_output/<problem>/<method>/,
* saving the competition submission to final_submissions/<algorithm>_<problem>_submission.json.
"""
import json
import os
import sys
from datetime import datetime

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.programmable_cubes_UDP import programmable_cubes_UDP  # noqa: E402
from src.submission_helper import create_submission  # noqa: E402

CHALLENGE_ID = "spoc-3-programmable-cubes"
PROBLEMS = ("ISS", "JWST", "Enterprise")
INVERSE_MOVE = (1, 0, 3, 2, 5, 4)  # move m is undone by move m ^ 1 (same axis, other direction)


# ----------------------------------------------------------------------------- problem and command line

def problem_from_argv(default="ISS"):
    """Problem name from the first command line argument (case-insensitive)."""
    name = sys.argv[1] if len(sys.argv) > 1 else default
    for p in PROBLEMS:
        if p.lower() == name.lower():
            return p
    raise SystemExit(f"unknown problem {name!r}; use one of {', '.join(PROBLEMS)}")


def load_problem(problem):
    """Official UDP of the problem and its initial cube positions."""
    udp = programmable_cubes_UDP(problem, REPO_ROOT)
    init = np.load(os.path.join(REPO_ROOT, udp.setup["path"], "Initial_Config.npy"))
    return udp, init


# ----------------------------------------------------------------------------- solutions

def to_chromosome(commands):
    """[(cube, move), ...] -> official chromosome [cube, move, ..., -1]."""
    flat = [int(v) for cm in commands for v in cm]
    return np.array(flat + [-1], dtype=int)


def evaluate(udp, commands):
    """Official fitness of a command list (lower is better, -1 is perfect)."""
    return float(udp.fitness(to_chromosome(commands))[0])


def correct_cubes(udp):
    """Number of cubes on a target cell of their own type after the last udp.fitness call."""
    final = udp.final_cube_positions
    correct = 0
    for t in np.unique(udp.target_cube_types):
        targets = {tuple(p) for p in udp.target_cube_positions[udp.target_cube_types == t]}
        correct += sum(tuple(p) in targets for p in final[udp.initial_cube_types == t])
    return int(correct)


def load_saved_commands(path):
    """Command list stored in a submission file (None if there is none)."""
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
    """Fixed-length submission vector: the commands, padded with (-1, 0) no-ops, ending with -1."""
    vector = [int(v) for cm in commands for v in cm]
    vector += [-1, 0] * (max_cmds - len(commands))
    return vector + [-1]


# ----------------------------------------------------------------------------- saving

def results_dir(problem, method_dir):
    path = os.path.join(REPO_ROOT, "solver_algorithms", "results_output", problem.lower(), method_dir)
    os.makedirs(path, exist_ok=True)
    return path


def save_results(problem, method_dir, key, title, udp, commands, data, all_fitness, best_fitness, xlabel):
    """
    Save one run: a JSON file with the settings and results, the final and the
    target configuration as 3D plots, and a convergence plot. All files get a
    time stamp, so earlier runs are never overwritten.
    """
    import matplotlib
    matplotlib.use("Agg")  # plots are only saved to files (imported here, so that importing
    import matplotlib.pyplot as plt  # this module never changes the plotting backend of a notebook)

    out = results_dir(problem, method_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = os.path.join(out, f"{key}_{problem.lower()}")

    # convergence: every evaluated solution and the best one so far
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    a.plot(all_fitness, ".", ms=2, alpha=0.4, color="tab:blue", label="evaluated solutions")
    a.plot(np.linspace(0, len(all_fitness) - 1, len(best_fitness)), best_fitness, color="darkblue", lw=2,
           label="best so far")
    a.set_xlabel(xlabel)
    a.set_ylabel("fitness (lower is better)")
    a.set_title(f"{title} - {problem}")
    a.legend()
    a.grid(alpha=0.3)
    b.hist(all_fitness, bins=50, color="skyblue", edgecolor="black")
    b.axvline(min(all_fitness), color="green", ls="--", label=f"best {min(all_fitness):.5f}")
    b.set_xlabel("fitness")
    b.set_ylabel("count")
    b.set_title("distribution of the evaluated solutions")
    b.legend()
    plt.tight_layout()
    plt.savefig(f"{prefix}_convergence_{stamp}.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # final configuration of the best solution and the target shape
    udp.fitness(to_chromosome(commands))
    for which in ("ensemble", "target"):
        try:
            udp.plot(which, list(range(udp.setup["num_cube_types"])))
            plt.savefig(f"{prefix}_{which}_{stamp}.png", dpi=150, bbox_inches="tight")
        except Exception as e:  # plotting must never lose the results
            print(f"plot {which} failed: {e}")
        plt.close("all")

    data = dict(data, problem=problem, algorithm=title, timestamp=stamp,
                best_commands=[[int(c), int(m)] for c, m in commands],
                convergence=dict(best_fitness=[float(f) for f in best_fitness]))
    path = f"{prefix}_results_{stamp}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"results saved: {path}")
    return path


def submission_path(problem, key):
    """final_submissions/<key>_<problem>_submission.json"""
    return os.path.join(REPO_ROOT, "final_submissions", f"{key}_{problem.lower()}_submission.json")


def save_submission(problem, key, title, udp, commands, fitness):
    """Competition file final_submissions/<key>_<problem>_submission.json."""
    path = submission_path(problem, key)
    udp.fitness(to_chromosome(commands))
    correct = correct_cubes(udp)
    create_submission(CHALLENGE_ID, problem.lower(), padded_decision_vector(commands, udp.setup["max_cmds"]),
                      path, name=f"{title} - {problem}",
                      description=f"fitness {fitness:.5f}, {correct}/{len(udp.initial_cube_types)} cubes, "
                                  f"{len(commands)} commands")
    print(f"submission saved: {path}")
    return path
