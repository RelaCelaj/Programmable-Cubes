"""
Benchmark: compares the four algorithms on the three problems.

Every saved solution in final_submissions/ (one per algorithm and problem) is
evaluated again with the official ESA simulator, under exactly the same
conditions, and compared on:

* fitness (official, lower is better, -1 is perfect),
* correctly placed cubes,
* number of commands and the share of the command limit they use,
* rank of the algorithm on each problem.

The table is printed and saved (CSV, Markdown and a chart) to
solver_algorithms/results_output/benchmark/benchmark_<time>.*  (about 10 s).

Usage (from the project root):
    python solver_algorithms/benchmark.py                 # all three problems
    python solver_algorithms/benchmark.py ISS JWST        # only some problems
"""
import csv
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from solver_algorithms.common import (PROBLEMS, REPO_ROOT, correct_cubes, evaluate,  # noqa: E402
                                      load_problem, load_saved_commands, submission_path)

# algorithm key (file prefix in final_submissions/) -> display name, in a fixed order
ALGORITHMS = {
    "random_search": "Random Search",
    "greedy": "Greedy",
    "genetic_algorithm": "Genetic Algorithm",
    "planner": "Path Planning",
}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # one fixed colour per algorithm
OUT_DIR = os.path.join(REPO_ROOT, "solver_algorithms", "results_output", "benchmark")


def benchmark(problems):
    rows = []
    for problem in problems:
        udp, _ = load_problem(problem)
        n, limit = len(udp.initial_cube_types), udp.setup["max_cmds"]
        for key, name in ALGORITHMS.items():
            commands = load_saved_commands(submission_path(problem, key))
            if commands is None:
                print(f"  {problem:<10} {name:<18} no saved solution")
                continue
            start = time.time()
            fitness = evaluate(udp, commands)
            seconds = time.time() - start
            correct = correct_cubes(udp)
            rows.append(dict(problem=problem, algorithm=name, fitness=round(fitness, 5),
                             correct_cubes=correct, total_cubes=n, correct_percent=round(100 * correct / n, 1),
                             commands=len(commands), command_limit=limit,
                             limit_percent=round(100 * len(commands) / limit, 1),
                             evaluation_seconds=round(seconds, 2)))
        ranked = sorted((r for r in rows if r["problem"] == problem), key=lambda r: r["fitness"])
        for rank, r in enumerate(ranked, 1):
            r["rank"] = rank
    return rows


def as_table(rows, problem):
    header = ["Rank", "Algorithm", "Fitness", "Correct cubes", "Commands", "% of limit"]
    lines = [[str(r["rank"]), r["algorithm"], f"{r['fitness']:.5f}",
              f"{r['correct_cubes']}/{r['total_cubes']} ({r['correct_percent']:.1f}%)",
              str(r["commands"]), f"{r['limit_percent']:.1f}%"]
             for r in sorted((r for r in rows if r["problem"] == problem), key=lambda r: r["rank"])]
    return header, lines


def print_tables(rows, problems):
    for problem in problems:
        header, lines = as_table(rows, problem)
        widths = [max(len(x) for x in col) for col in zip(header, *lines)]
        fmt = "  ".join(f"{{:<{w}}}" if i < 2 else f"{{:>{w}}}" for i, w in enumerate(widths))
        print(f"\n{problem}")
        print(fmt.format(*header))
        print("  ".join("-" * w for w in widths))
        for line in lines:
            print(fmt.format(*line))
    print("\nBest algorithm per problem:")
    for problem in problems:
        best = min((r for r in rows if r["problem"] == problem), key=lambda r: r["fitness"])
        print(f"  {problem:<10} {best['algorithm']} (fitness {best['fitness']:.5f}, "
              f"{best['correct_cubes']}/{best['total_cubes']} cubes)")
    print("\nAverage rank over the problems:")
    for name in ALGORITHMS.values():
        ranks = [r["rank"] for r in rows if r["algorithm"] == name]
        if ranks:
            print(f"  {name:<18} {sum(ranks) / len(ranks):.2f}")


def save(rows, problems):
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = os.path.join(OUT_DIR, f"benchmark_{stamp}")

    with open(prefix + ".csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with open(prefix + ".md", "w", encoding="utf-8") as f:
        f.write(f"# Benchmark of the algorithms ({stamp})\n\n"
                "All solutions evaluated with the official ESA simulator (fitness: lower is better).\n")
        for problem in problems:
            header, lines = as_table(rows, problem)
            f.write(f"\n## {problem}\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
            for line in lines:
                f.write("| " + " | ".join(line) + " |\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(ALGORITHMS.values())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    panels = [("fitness", lambda r: -r["fitness"], "− fitness (higher is better)", "{:.3f}"),
              ("correct cubes", lambda r: r["correct_percent"], "correct cubes (%)", "{:.0f}")]
    width = 0.8 / len(names)
    for ax, (title, value, ylabel, label) in zip(axes, panels):
        for i, name in enumerate(names):
            xs, ys = [], []
            for p, problem in enumerate(problems):
                r = next((r for r in rows if r["problem"] == problem and r["algorithm"] == name), None)
                if r:
                    xs.append(p + (i - (len(names) - 1) / 2) * width)
                    ys.append(value(r))
            bars = ax.bar(xs, ys, width * 0.92, color=COLORS[i], label=name)
            for bar, y in zip(bars, ys):
                ax.text(bar.get_x() + bar.get_width() / 2, y, label.format(y), ha="center", va="bottom",
                        fontsize=7, color="#333333")
        ax.set_xticks(range(len(problems)), problems)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Benchmark: {title}")
        ax.set_ylim(0, 1.1 if title == "fitness" else 110)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(names), frameon=False, fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig(prefix + ".png", dpi=150)
    plt.close(fig)
    print(f"\nsaved: {prefix}.csv / .md / .png")


if __name__ == "__main__":
    wanted = [a for a in sys.argv[1:]] or list(PROBLEMS)
    problems = [p for p in PROBLEMS if p.lower() in {w.lower() for w in wanted}]
    if not problems:
        raise SystemExit(f"unknown problem(s) {wanted}; use {', '.join(PROBLEMS)}")
    print("Benchmark: saved solutions evaluated with the official ESA simulator")
    start = time.time()
    rows = benchmark(problems)
    print_tables(rows, problems)
    save(rows, problems)
    print(f"done in {time.time() - start:.1f} s")
