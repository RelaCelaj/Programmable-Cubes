# Programmable Cubes

Optimization algorithms that plan how a structure made of **programmable cubes** can reconfigure itself, one pivot at a time, from a starting layout into a target spacecraft shape.

The problem comes from the **Programmable Cubes** challenge of the ESA Space Optimisation Competition (SpOC 3, GECCO 2024). Three spacecraft of increasing size are solved with three families of algorithms: a random search baseline, a greedy heuristic and a genetic algorithm.

---

## Table of Contents

1. [The Problem](#the-problem)
2. [Problem Instances](#problem-instances)
3. [How a Solution Is Encoded](#how-a-solution-is-encoded)
4. [Fitness Function](#fitness-function)
5. [Algorithms](#algorithms)
6. [Results](#results)
7. [Project Structure](#project-structure)
8. [Installation](#installation)
9. [Running the Algorithms](#running-the-algorithms)
10. [Output Files](#output-files)
11. [Running on Kaggle](#running-on-kaggle)
12. [Technologies](#technologies)
13. [Acknowledgements](#acknowledgements)

---

## The Problem

A spacecraft is built from many small identical-size cubes. Each cube can move by **pivoting around one of its neighbours**, rotating 90° around the x, y or z axis, clockwise or counter-clockwise. That gives **6 possible moves per cube**.

A move is only legal when:

- the structure **stays connected** after the cube leaves its place (a cube that holds two parts together cannot move), and
- the cube **does not collide** with other cubes and stays attached along the way.

Illegal moves are simply skipped by the simulator but still count as a used command.

**Goal:** find a sequence of moves that turns the initial configuration into a structure as close as possible to the target shape, using as few commands as possible and never more than the command limit.

Cubes also have **types** (shown as colours). A cube counts as correctly placed only if a cube of the **right type** sits on a target position.

---

## Problem Instances

| Instance | Spacecraft | Cubes | Cube types | Command limit |
|---|---|---:|---:|---:|
| **ISS** | International Space Station | 148 | 3 | 6,000 |
| **JWST** | James Webb Space Telescope | 643 | 6 | 30,000 |
| **Enterprise** | Starship Enterprise | 1,472 | 10 | 100,000 |

The problem settings for each instance are in [`problems/`](problems/), and the cube positions and types are stored as NumPy arrays in [`cube_data/spoc3/cubes/`](cube_data/spoc3/cubes/):

| File | Content |
|---|---|
| `Initial_Config.npy` | (x, y, z) position of every cube at the start |
| `Initial_Cube_Types.npy` | Type of every cube at the start |
| `Target_Config.npy` | (x, y, z) positions of the target shape |
| `Target_Cube_Types.npy` | Required cube type at each target position |

---

## How a Solution Is Encoded

A solution (a **chromosome** or *decision vector*) is a flat list of integers made of `(cube ID, move ID)` pairs, terminated by `-1`:

```text
[cube, move, cube, move, ..., cube, move, -1]
```

- `cube`: index of the cube to move (`0` … `num_cubes - 1`)
- `move`: `0`–`5`, i.e. clockwise / counter-clockwise rotation around the x, y or z axis
- `-1`: end of the sequence; everything after it is ignored

Example: `[5, 2, 17, 0, -1]` means "pivot cube 5 with move 2, then pivot cube 17 with move 0, then stop".

For submission, the vector is always padded to a fixed length of `2 × command_limit + 1` (12,001 for ISS, 60,001 for JWST, 200,001 for Enterprise).

---

## Fitness Function

The fitness is computed by the simulator in [`src/programmable_cubes_UDP.py`](src/programmable_cubes_UDP.py):

```text
score   = 0.9 × (correctly placed cubes / total cubes)  +  0.1 × (1 − used commands / command limit)
fitness = −(score − offset) / (1 − offset)
```

- 90% of the score rewards **matching the target shape**, 10% rewards **using fewer commands**.
- `offset` is the score of the untouched initial configuration, so doing nothing gives a fitness of **0**.
- The value is returned **negated**, so the problem is a **minimization** problem.

| Fitness | Meaning |
|---:|---|
| `0` | Same quality as the starting configuration |
| `< 0` | Better than the start (**lower is better**) |
| `−1` | Perfect: target shape reached with zero commands (theoretical best) |
| `> 0` | Worse than the start |

---

## Algorithms

Every algorithm is implemented separately for each instance, because the instances differ a lot in size. Each one has two files:

- a **solver** (`random_search.py`, `greedy_solver.py`, `ga_solver.py` / `enhanced_ga_solver.py`) that contains the algorithm and saves plots and results, and
- a **submit script** (`submit_*.py`) that runs the solver, prints a performance summary and writes the competition submission file.

### 1. Baseline: Random Search
`solver_algorithms/baseline_methods/`

Generates many random move sequences, evaluates each one with the simulator and keeps the best. It uses no knowledge of the problem, so it serves as the **reference point** that every smarter method must beat.

| | ISS | JWST | Enterprise |
|---|---:|---:|---:|
| Iterations | 1,000 | 1,000 | 500 |

### 2. Heuristic: Greedy
`solver_algorithms/heuristic_methods/`

Builds a solution step by step, at each step picking the cube and move that look best **right now**:

- prefers cubes that are far from any target position (they need to move),
- scores each candidate move by how much it brings the cube closer to the target,
- mixes greedy choices with random exploration (≈70% / 30%) so it does not always repeat the same path,
- remembers recent moves to avoid undoing them (e.g. moving a cube back and forth).

It is fast but can get stuck in **local optima**, because a move that looks good now may block better moves later.

| | ISS | JWST | Enterprise |
|---|---:|---:|---:|
| Construction runs | 500 | 500 | 500 |
| Max moves per solution | 200 | 1,200 | 10,000 |

### 3. Optimizer: Genetic Algorithm
`solver_algorithms/optimization_methods/`

An evolutionary algorithm that improves a **population** of solutions over many generations:

1. **Initialization**: mix of smart (target-aware), greedy and random individuals.
2. **Selection**: tournament selection picks parents with better fitness.
3. **Crossover**: combines move sequences of two parents into a child.
4. **Mutation**: randomly changes, inserts or deletes moves. The mutation rate **adapts**: it increases when progress stalls.
5. **Elitism**: the best individuals are always kept for the next generation.
6. **Local search and cleanup**: small improvements on good individuals and removal of moves that cancel each other (a move followed by its inverse).

The **enhanced** versions for JWST and Enterprise add diversity preservation, a memory of good solutions to avoid duplicates, and parameters scaled to the larger structures.

| | ISS (GA) | JWST (Enhanced GA) | Enterprise (Enhanced GA) |
|---|---:|---:|---:|
| Population | 100 | 50 | 40 |
| Generations | 250 | 120 | 100 |
| Max chromosome length | 800 | 1,500 | 1,500 |

---

## Results

Best fitness obtained by each algorithm in our runs (**lower is better**):

| Instance | Random Search | Greedy | Genetic Algorithm |
|---|---:|---:|---:|
| **ISS** | −0.0285 | −0.0274 | **−0.1749** |
| **JWST** | −0.0167 | −0.0151 | **−0.0424** |
| **Enterprise** | −0.0092 | −0.0027 | **−0.0189** |

Approximate running time on a 12-core laptop:

| Instance | Random Search | Greedy | Genetic Algorithm |
|---|---:|---:|---:|
| **ISS** | ~11 s | ~10–35 s | ~36 min |
| **JWST** | ~6 min | ~2.5 min | ~11 min |
| **Enterprise** | ~5 min | ~32 min | ~10 min |

**Observations**

- The **genetic algorithm is the best method on all three instances**. On ISS it is about **6× better** than random search.
- The greedy heuristic performs about as well as random search (slightly better or worse depending on the run): short-sighted choices often block later moves.
- All values above were re-checked by evaluating the files in `final_submissions/` with the official simulator.
- The larger the structure, the harder the problem: with the same kind of budget, scores get closer to 0 as the number of cubes grows.
- Results vary slightly between runs because all methods use randomness.

### Example: Genetic Algorithm on ISS

Convergence of the best fitness over the generations (left) and the distribution of all evaluated fitness values (right):

![GA convergence on ISS](solver_algorithms/results_output/iss/optimization_methods/genetic_algorithm_iss_convergence_20261117_222216.png)

| Target shape | Result of the genetic algorithm |
|---|---|
| ![ISS target](solver_algorithms/results_output/iss/optimization_methods/genetic_algorithm_iss_target_20261117_222216.png) | ![ISS GA result](solver_algorithms/results_output/iss/optimization_methods/genetic_algorithm_iss_ensemble_20261117_222216.png) |

---

## Project Structure

```text
Programmable-Cubes/
├── cube_data/spoc3/cubes/            # Cube positions and types (.npy)
│   ├── ISS/
│   ├── JWST/
│   └── Enterprise/
├── problems/                         # Problem settings for each instance
│   ├── ISS.json
│   ├── JWST.json
│   └── Enterprise.json
├── src/                              # Simulator (core of the project)
│   ├── CubeMoveset.py                #   the 6 pivot moves and their rules
│   ├── programmable_cubes_UDP.py     #   loads a problem, applies moves, computes fitness, plots
│   └── submission_helper.py          #   writes the submission .json file
├── solver_algorithms/
│   ├── baseline_methods/             # Random search
│   │   ├── iss/        random_search.py, submit_random_search_iss.py
│   │   ├── jwst/       random_search.py, submit_random_search_jwst.py
│   │   └── enterprise/ random_search.py, submit_random_search_enterprise.py
│   ├── heuristic_methods/            # Greedy
│   │   ├── iss/        greedy_solver.py, submit_greedy_iss.py
│   │   ├── jwst/       greedy_solver.py, submit_greedy_jwst.py
│   │   └── enterprise/ greedy_solver.py, submit_greedy_enterprise.py
│   ├── optimization_methods/         # Genetic algorithms
│   │   ├── iss/        ga_solver.py, submit_ga_iss.py
│   │   ├── jwst/       enhanced_ga_solver.py, submit_enhanced_ga_jwst.py
│   │   └── enterprise/ enhanced_ga_solver.py, submit_enhanced_ga_enterprise.py
│   ├── results_output/               # Plots and JSON results of every run
│   │   └── <instance>/<method>/
│   └── test.py
├── final_submissions/                # Competition submission files (.json)
├── requirements.txt
└── README.md
```

---

## Installation

Requires **Python 3.10+** (tested with Python 3.12).

```bash
git clone https://github.com/RelaCelaj/Programmable-Cubes.git
cd Programmable-Cubes

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Running the Algorithms

Always run the scripts **from the project root folder**. Each submit script runs the algorithm, saves plots and results, and writes a submission file.

**ISS** (fastest; good for a first test)

```bash
python solver_algorithms/baseline_methods/iss/submit_random_search_iss.py
python solver_algorithms/heuristic_methods/iss/submit_greedy_iss.py
python solver_algorithms/optimization_methods/iss/submit_ga_iss.py
```

**JWST**

```bash
python solver_algorithms/baseline_methods/jwst/submit_random_search_jwst.py
python solver_algorithms/heuristic_methods/jwst/submit_greedy_jwst.py
python solver_algorithms/optimization_methods/jwst/submit_enhanced_ga_jwst.py
```

**Enterprise**

```bash
python solver_algorithms/baseline_methods/enterprise/submit_random_search_enterprise.py
python solver_algorithms/heuristic_methods/enterprise/submit_greedy_enterprise.py
python solver_algorithms/optimization_methods/enterprise/submit_enhanced_ga_enterprise.py
```

The first run is a few seconds slower because **Numba** compiles the simulator functions; later runs use the cache.

To experiment, change the constants at the top of each solver file (for example `N_ITERATIONS`, `POPULATION_SIZE`, `GENERATIONS`).

---

## Output Files

Every run creates timestamped files, so earlier results are never overwritten.

**`solver_algorithms/results_output/<instance>/<method>/`**

| File | Content |
|---|---|
| `*_target_<time>.png` | 3D plot of the target shape |
| `*_ensemble_<time>.png` | 3D plot of the structure after applying the best solution |
| `*_convergence_<time>.png` | Best fitness over iterations / generations |
| `*_results_<time>.json` / `*_experiment_<time>.json` | Parameters, best fitness, number of moves, running time |

**`final_submissions/`**

| File | Algorithm |
|---|---|
| `random_search_iss_submission.json` | Random search, ISS |
| `greedy_iss_submission.json` | Greedy, ISS |
| `genetic_algorithm_iss_submission.json` | GA, ISS |
| `random_search_jwst_submission.json` | Random search, JWST |
| `greedy_jwst_submission.json` | Greedy, JWST |
| `enhanced_ga_jwst_submission.json` | Enhanced GA, JWST |
| `random_search_enterprise_submission.json` | Random search, Enterprise |
| `greedy_enterprise_submission.json` | Greedy, Enterprise |
| `enhanced_ga_enterprise_submission.json` | Enhanced GA, Enterprise |

Each file follows the format used by the [ESA Optimize platform](https://optimize.esa.int/):

```json
[
  {
    "challenge": "spoc-3-programmable-cubes",
    "problem": "iss",
    "decisionVector": [25, 4, 10, 5, ..., -1]
  }
]
```

---

## Running on Kaggle

The project can also run in a Kaggle notebook (Settings → **Internet: On**):

```python
!git clone https://github.com/RelaCelaj/Programmable-Cubes.git
%cd Programmable-Cubes
!pip install -r requirements.txt

!python solver_algorithms/baseline_methods/iss/submit_random_search_iss.py
!python solver_algorithms/heuristic_methods/iss/submit_greedy_iss.py
!python solver_algorithms/optimization_methods/iss/submit_ga_iss.py
```

---

## Technologies

| Library | Used for |
|---|---|
| **Python** | Programming language |
| **NumPy** | Cube positions, vector operations |
| **Numba** | JIT compilation of the simulator for speed |
| **SciPy** | Distance computations in the heuristics |
| **Matplotlib** | 3D plots and convergence charts |
| **tqdm** | Progress bars |

---

## Acknowledgements

- The problem definition, cube data and simulator (`src/`) come from the **Programmable Cubes** challenge of the ESA Space Optimisation Competition (SpOC 3), hosted on [optimize.esa.int](https://optimize.esa.int/), held at GECCO 2024.
