"""
Path planning solver for the Enterprise problem.

Usage (from the project root):
    python solver_algorithms/planning_methods/enterprise/submit_planner_enterprise.py [minutes] [seed]
"""
import os
import sys

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, repo_root)

from solver_algorithms.planning_methods.run_planner import run

if __name__ == "__main__":
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0  # another seed explores other LNS steps
    run("Enterprise", minutes, seed)
