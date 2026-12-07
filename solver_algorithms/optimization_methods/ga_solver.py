"""
Genetic Algorithm for all three problems.

A solution (individual) is a variable-length list of (cube, move) commands. The
fitness is the official ESA fitness (lower is better). The algorithm:

* initial population: random command lists of length MIN..MAX, with
  "undo" pairs removed (a cube moving and immediately moving back),
* tournament selection,
* crossover biased towards the better parent: gene by gene the child takes the
  command of the better parent with probability 0.75, otherwise the command of
  the other parent; the tail of the longer, better parent is kept,
* repair: undo pairs removed, length clipped to MIN..MAX,
* adaptive mutation (insert / delete / change a command); the mutation rate grows
  while the best fitness stagnates and shrinks again after an improvement,
* optional local search: single-command changes that are kept when they improve,
* elitism, and a restart of the non-elite part of the population after long stagnation,
* a fitness cache, so that identical individuals are never evaluated twice.

Usage (from the project root):
    python solver_algorithms/optimization_methods/ga_solver.py ISS
    python solver_algorithms/optimization_methods/ga_solver.py JWST
    python solver_algorithms/optimization_methods/ga_solver.py Enterprise

Output:
    solver_algorithms/results_output/<problem>/optimization_methods/   results JSON + plots
    final_submissions/genetic_algorithm_<problem>_submission.json      competition submission
"""
import os
import random
import sys
import time

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from solver_algorithms.common import (INVERSE_MOVE, evaluate, load_problem,  # noqa: E402
                                      problem_from_argv, save_results, save_submission)

KEY, TITLE, METHOD_DIR = "genetic_algorithm", "Genetic Algorithm", "optimization_methods"

# Larger structures: longer solutions, smaller populations and fewer generations
# (every evaluation takes longer: one Enterprise evaluation takes about 0.2-0.5 s),
# lower mutation rates and no local search on the two large problems.
SETTINGS = {
    "ISS": dict(population=100, generations=250, tournament=5, elite=10, crossover_rate=0.85,
                mutation_rate=0.08, max_mutation_rate=0.25, min_len=80, max_len=800,
                local_search_rate=0.3, local_search_steps=15, stagnation=25),
    "JWST": dict(population=50, generations=120, tournament=5, elite=5, crossover_rate=0.8,
                 mutation_rate=0.1, max_mutation_rate=0.3, min_len=50, max_len=1500,
                 local_search_rate=0.0, local_search_steps=0, stagnation=15),
    "Enterprise": dict(population=40, generations=60, tournament=3, elite=5, crossover_rate=0.85,
                       mutation_rate=0.04, max_mutation_rate=0.2, min_len=50, max_len=1500,
                       local_search_rate=0.0, local_search_steps=0, stagnation=10),
}
SEED = 42
CLEANUP_RATE = 0.8      # probability that repair removes undo pairs
PARENT_BIAS = 0.75      # crossover: probability of taking the gene of the better parent
MUTATION_GROWTH = 1.5   # mutation rate factor while stagnating


def remove_undo_pairs(commands):
    """Drop pairs where a cube moves and immediately moves back (they change nothing)."""
    out = []
    for c, m in commands:
        if out and out[-1][0] == c and INVERSE_MOVE[out[-1][1]] == m:
            out.pop()
        else:
            out.append((c, m))
    return out


class GeneticAlgorithm:
    def __init__(self, udp, s):
        self.udp, self.s = udp, s
        self.num_cubes = udp.setup["num_cubes"]
        self.cache = {}
        self.all_fitness = []

    # --------------------------------------------------------------- basic operations
    def fitness(self, commands):
        key = tuple(commands)
        if key not in self.cache:
            self.cache[key] = evaluate(self.udp, commands)
            self.all_fitness.append(self.cache[key])
        return self.cache[key]

    def random_command(self):
        return (random.randrange(self.num_cubes), random.randrange(6))

    def random_individual(self):
        n = random.randint(self.s["min_len"], self.s["max_len"])
        return self.repair([self.random_command() for _ in range(n)])

    def repair(self, commands):
        if random.random() < CLEANUP_RATE:
            commands = remove_undo_pairs(commands)
        while len(commands) < self.s["min_len"]:
            commands.append(self.random_command())
        return commands[:self.s["max_len"]]

    def tournament(self, population):
        return min(random.sample(population, min(self.s["tournament"], len(population))), key=self.fitness)

    def crossover(self, a, b):
        if random.random() > self.s["crossover_rate"]:
            return list(a), list(b)
        better, worse = (a, b) if self.fitness(a) <= self.fitness(b) else (b, a)
        n = min(len(better), len(worse))
        child1, child2 = [], []
        for i in range(n):
            if random.random() < PARENT_BIAS:
                child1.append(better[i]); child2.append(worse[i])
            else:
                child1.append(worse[i]); child2.append(better[i])
        child1 += better[n:]
        return self.repair(child1), self.repair(child2)

    def mutate(self, commands, rate):
        if random.random() > rate:
            return commands
        commands = list(commands)
        for _ in range(max(1, int(len(commands) * rate / 20))):
            r = random.random()
            if r < 0.4 and len(commands) < self.s["max_len"]:
                commands.insert(random.randint(0, len(commands)), self.random_command())
            elif r < 0.7 and len(commands) > self.s["min_len"]:
                commands.pop(random.randrange(len(commands)))
            else:
                i = random.randrange(len(commands))
                c, m = commands[i]
                commands[i] = (random.randrange(self.num_cubes), m) if random.random() < 0.5 else (c, random.randrange(6))
        return self.repair(commands)

    def local_search(self, commands):
        if self.s["local_search_steps"] == 0 or random.random() > self.s["local_search_rate"]:
            return commands
        best = commands
        for _ in range(self.s["local_search_steps"]):
            cand = list(best)
            i = random.randrange(len(cand))
            c, m = cand[i]
            cand[i] = (random.randrange(self.num_cubes), m) if random.random() < 0.5 else (c, random.randrange(6))
            if self.fitness(cand) < self.fitness(best):
                best = cand
        return best

    # --------------------------------------------------------------- main loop
    def run(self, problem):
        s = self.s
        population = [self.random_individual() for _ in range(s["population"])]
        best = min(population, key=self.fitness)
        best_history = [self.fitness(best)]
        rate, stagnation = s["mutation_rate"], 0
        for _ in tqdm(range(s["generations"]), desc=f"GA {problem}"):
            population.sort(key=self.fitness)
            new = [list(ind) for ind in population[:s["elite"]]]
            while len(new) < s["population"]:
                c1, c2 = self.crossover(self.tournament(population), self.tournament(population))
                new += [self.local_search(self.mutate(c1, rate)), self.local_search(self.mutate(c2, rate))]
            population = new[:s["population"]]
            gen_best = min(population, key=self.fitness)
            if self.fitness(gen_best) < self.fitness(best):
                best, stagnation = gen_best, 0
                rate = max(s["mutation_rate"], rate * 0.98)
            else:
                stagnation += 1
                if stagnation > s["stagnation"]:
                    rate = min(s["max_mutation_rate"], rate * MUTATION_GROWTH)
            if stagnation > 2 * s["stagnation"]:  # restart everything except the elite
                population.sort(key=self.fitness)
                population = population[:s["elite"]] + [self.random_individual()
                                                         for _ in range(s["population"] - s["elite"])]
                rate, stagnation = s["mutation_rate"], 0
            best_history.append(self.fitness(best))
        return best, self.fitness(best), best_history


def genetic_algorithm(problem, seed=SEED, **settings):
    random.seed(seed)
    np.random.seed(seed)
    udp, _ = load_problem(problem)
    ga = GeneticAlgorithm(udp, settings)
    start = time.time()
    best, best_fit, history = ga.run(problem)
    runtime = time.time() - start

    print(f"{problem}: best fitness {best_fit:.6f} with {len(best)} commands "
          f"({len(ga.cache)} evaluations, {runtime:.1f} s)")
    data = dict(settings=dict(settings, seed=seed),
                results=dict(best_fitness=best_fit, commands=len(best), evaluations=len(ga.cache),
                             runtime_seconds=runtime))
    save_results(problem, METHOD_DIR, KEY, TITLE, udp, best, data, ga.all_fitness, history, "evaluation")
    save_submission(problem, KEY, TITLE, udp, best, best_fit)
    return best, best_fit


if __name__ == "__main__":
    p = problem_from_argv()
    genetic_algorithm(p, **SETTINGS[p])
