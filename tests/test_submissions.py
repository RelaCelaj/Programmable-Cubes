"""
Every file in final_submissions/ must follow the official submission format and
is re-evaluated with the official simulator.

Checks: JSON list with one entry, challenge id, lowercase problem id, fixed
vector length (2 x command limit + 1), integer values inside the bounds,
final -1, and a fitness better than the initial configuration (< 0).

Run from the project root:
    python tests/test_submissions.py
or  python -m pytest tests
"""
import glob
import json
import os
import sys

import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, repo_root)
os.chdir(repo_root)

from src.programmable_cubes_UDP import programmable_cubes_UDP

PROBLEMS = {"iss": "ISS", "jwst": "JWST", "enterprise": "Enterprise"}
_udps = {}


def evaluate(path):
    """Validate one submission file and return (problem id, official fitness)."""
    with open(path) as f:
        submission = json.load(f)
    assert isinstance(submission, list) and len(submission) == 1, "must be a JSON list with one entry"
    entry = submission[0]
    assert entry.get("challenge") == "spoc-3-programmable-cubes", "wrong challenge id"
    problem = entry.get("problem")
    assert problem in PROBLEMS, f"unknown problem id {problem!r}"

    udp = _udps.setdefault(problem, programmable_cubes_UDP(PROBLEMS[problem]))
    x = np.array(entry["decisionVector"])
    lower, upper = (np.array(b) for b in udp.get_bounds())
    assert len(x) == udp.get_nix(), f"length {len(x)}, expected {udp.get_nix()}"
    assert np.all(x == np.round(x)), "values must be integers"
    assert np.all(x >= lower) and np.all(x <= upper), "values outside the bounds"
    assert x[-1] == -1, "vector must end with -1"
    fitness = udp.fitness(x)[0]
    assert fitness < 0, f"fitness {fitness:.4f} is not better than the initial configuration"
    return problem, fitness


def submission_files():
    files = sorted(glob.glob(os.path.join(repo_root, "final_submissions", "*.json")))
    assert files, "no submission files found"
    return files


def test_all_submissions():
    for path in submission_files():
        evaluate(path)


if __name__ == "__main__":
    for path in submission_files():
        problem, fitness = evaluate(path)
        print(f"{os.path.basename(path):45s} {problem:10s} fitness {fitness:+.5f}  OK")
