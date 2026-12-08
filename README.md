# Programmable Cubes

Optimization algorithms that plan how a structure made of **programmable cubes** can reconfigure itself, one pivot at a time, from a starting layout into a target spacecraft shape.

The problem comes from the **Programmable Cubes** challenge of the ESA Space Optimisation Competition (SpOC 3, GECCO 2024). Three spacecraft of increasing size are solved with four families of algorithms: a random search baseline, a greedy heuristic, a genetic algorithm and a **path planning solver** that places every cube of all three spacecraft exactly where it belongs.

| Best result (official fitness, −1 is perfect) | ISS | JWST | Enterprise |
|---|---:|---:|---:|
| **Path planning solver** | **−0.9912** | **−0.9855** | **−0.9903** |
| Cubes placed correctly | 148 / 148 | 643 / 643 | 1,472 / 1,472 |
| Place on the live ESA leaderboard (December 2026) | 1st | 1st | 1st |

Technical report (in Albanian): [`docs/Dokumentim_Teknik_Programmable_Cubes.docx`](docs/Dokumentim_Teknik_Programmable_Cubes.docx)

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
10. [Tests](#tests)
11. [Output Files](#output-files)
12. [Running on Kaggle](#running-on-kaggle)
13. [Technologies](#technologies)
14. [Acknowledgements](#acknowledgements)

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

An important property of all three instances: the **initial shapes are sparse and tree-like** (most cubes have 1–3 neighbours), while the **target shapes are dense** (many cubes are completely surrounded by others).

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

Once every cube is in place, only the number of commands still matters. For example, on JWST 1,000 extra commands cost about 0.005 fitness.

---

## Algorithms

The project contains four methods. **Each method is one file that solves all three problems**; only a `SETTINGS` table with the parameters for ISS, JWST and Enterprise differs (larger structures need longer solutions, smaller populations, and so on). Everything the methods have in common is in [`solver_algorithms/common.py`](solver_algorithms/common.py): loading a problem, the solution format, evaluation with the official simulator, saving results and plots, and writing the submission file. The first three methods are kept as **baselines**; the fourth plans where every cube has to go and how it gets there.

### 1. Baseline: Random Search
[`solver_algorithms/baseline_methods/random_search.py`](solver_algorithms/baseline_methods/random_search.py)

Generates many random move sequences, evaluates each one with the simulator and keeps the best. It uses no knowledge of the problem, so it serves as the **reference point** that every smarter method must beat.

| | ISS | JWST | Enterprise |
|---|---:|---:|---:|
| Iterations | 1,000 | 1,000 | 500 |
| Max moves per solution | 200 | 3,000 | 2,000 |

### 2. Heuristic: Greedy
[`solver_algorithms/heuristic_methods/greedy_solver.py`](solver_algorithms/heuristic_methods/greedy_solver.py)

Builds a solution one move at a time, always taking the move that looks best **right now**:

1. pick a random cube that is not yet on a target cell of its own type,
2. try its six pivot moves in the fast simulator (same rules as the official one, see the tests),
3. take the move that brings the cube closest to the nearest free target cell of its type; if no move gets it closer, a non-improving move is taken only with a small probability (5%), and a move that would undo the cube's previous move is never taken.

The construction is repeated several times with different random choices, and the official fitness is checked at regular points along each construction; the best prefix is kept, because more moves also cost fitness. The greedy method is fast and places most cubes, but it gets stuck in **local optima**: a cube can only follow the moves that look good right now, and cubes block each other.

| | ISS | JWST | Enterprise |
|---|---:|---:|---:|
| Construction runs | 20 | 8 | 5 |
| Max moves per construction | 1,500 | 10,000 | 40,000 |

### 3. Optimizer: Genetic Algorithm
[`solver_algorithms/optimization_methods/ga_solver.py`](solver_algorithms/optimization_methods/ga_solver.py)

An evolutionary algorithm that improves a **population** of move lists over many generations:

1. **Initialization**: random move lists, with moves that cancel each other removed.
2. **Selection**: tournament selection picks parents with better fitness.
3. **Crossover**: gene by gene the child takes the move of the better parent with probability 0.75.
4. **Mutation**: inserts, deletes or changes moves. The mutation rate **adapts**: it grows while the best fitness stagnates and shrinks after an improvement.
5. **Elitism**: the best individuals are always kept; after long stagnation the rest of the population is restarted.
6. **Local search and cleanup**: single-move changes that are kept when they improve, and removal of a move followed by its inverse.
7. **Fitness cache**: identical individuals are never evaluated twice.

| | ISS | JWST | Enterprise |
|---|---:|---:|---:|
| Population | 100 | 50 | 40 |
| Generations | 250 | 120 | 60 |
| Moves per solution | 80–800 | 50–1,500 | 50–1,500 |
| Local search | 30% × 15 steps | – | – |

### 4. Path Planning Solver
`solver_algorithms/planning_methods/`

**Why the baselines do not finish the job:** random search and the genetic algorithm search over random lists of moves; they do not know which target position each cube should go to, and they re-run the whole move list from the start for every evaluation, which makes them slow. The greedy method knows the targets and places most cubes, but it only looks one move ahead: a cube follows whatever move gets it closer right now, cubes block each other, and nothing decides in which order the cells should be filled, so the last cubes get stuck.

The path planning solver works the other way round: every cube that is not yet in a correct place is sent along the **shortest legal path** to a free target position of its own type. It is built from the following parts.

**Fast simulator** ([`fast_cubes.py`](solver_algorithms/planning_methods/fast_cubes.py))
- Same pivot rules as the official simulator, but the ensemble is stored in a dense 3D grid and the hot loops are compiled with Numba. Tested on 100,000 random moves: **identical results**, up to **13× faster**.
- Key observation: the connectivity rule ("removing the cube must not split the ensemble") depends only on the *other* cubes. While one cube walks along a path the others stand still, so the rule is checked **once per cube instead of once per step**.

**Planner** ([`planner.py`](solver_algorithms/planning_methods/planner.py))
1. **Shortest paths (BFS):** a breadth-first search over the positions one cube can pivot to finds the shortest route to the nearest free target of its type.
2. **Filling order:** dense target shapes are filled **from the inside out** (target cells that will end up surrounded are filled first); sparse shapes are **grown like a tree** from the parts that are already correct, so no gap is left in the middle of a chain of cubes.
3. **Safety checks:** a placement is undone if it cuts free target cells off from the outside (flood fill) or turns a nearby hole into a pocket that no cube can pivot into any more (checked with the official move patterns).
4. **Ejection chains:** a hole that can only be entered from a cell that is already occupied is filled by moving that cube in and refilling the cell it leaves, recursively.
5. **Vacancy chains** ([`vacancy_chains.py`](solver_algorithms/planning_methods/vacancy_chains.py)): a hole enclosed deep inside the structure is moved to the surface like a tile in a sliding puzzle: a correct cube of the same type next to the hole pivots into it (it stays correct) and the hole moves to the cell it left. A BFS over hole positions finds the route; then a wrong cube fills the hole at the surface. When a hole cannot move (rare cube types surrounded by type-0 cubes), the right cube is routed to it instead: a surface cube steps aside as a door, the cube enters, and a best-first search over (cube position, blank position) slides it through the ship. Wrong cubes enclosed on cells of another type are relocated the same way. Target cells of rare cube types are also given priority during planning so they are not sealed in the first place.
6. **Kicks and digging:** when the planner is stuck, it tries small helper moves: a correct cube next to a stuck cube steps aside and comes back, or a wrong cube is parked closer to its target. Neutral kicks (that do not lose correct cubes) are sometimes kept to escape plateaus.
7. **Two directions:** the problem can be solved **forward** (initial → target) or **in reverse** (target → initial, then the move list is played backwards with every move replaced by its inverse, `move ^ 1`). When the reverse plan misses a few cubes, a short forward **bridge** plan connects the two.

**Search and improvement** (`solve` in [`planner.py`](solver_algorithms/planning_methods/planner.py))
- **Multi-start:** the planner is run many times with different random tie-breaks and settings.
- **Parallel search:** multi-start and LNS run on all CPU cores but one at the same time (11 worker processes on a 12-core laptop); as soon as one planner run finishes, its result is compared with the best plan and the next run starts.
- **LNS (Large Neighborhood Search):** a random prefix of the best plan is kept and the rest is re-planned; shorter plans are accepted.
- **LNS in both directions:** a complete plan is turned into its exact reverse (`forward_to_reverse`), so a reverse LNS step keeps the *end* of the plan and re-plans the *beginning*. Forward steps keep the beginning and re-plan the end.
- **Simulated annealing acceptance:** the LNS works on a "current" plan that may be a little worse than the best one; a worse plan is accepted with probability exp(−Δ/T), with the temperature T (in commands) cooling during the run. This lets the search leave plateaus.
- Every result is checked with the **official simulator** before it is saved, and a new run always continues from the best saved solution.

**Shortening a finished plan** ([`prune.py`](solver_algorithms/planning_methods/prune.py)). Every change is verified by replaying the whole plan (all moves legal, no correct cube lost):
- **Pruning:** moves of a cube that leaves a cell and later comes back are removed (many at once, split in halves when the replay fails).
- **Consolidation:** a cube that moves in several separate blocks is sent along one shortest path instead.
- **Rerouting:** every block of moves of one cube is replaced by a shortest path to the same end cell at the same moment. Nothing else changes, so this is always safe.
- **Retiming:** some cubes walked 80+ moves to travel 8 cells because the structure was in their way at that moment. Their block is moved to an earlier or later moment of the plan where the path is short.
- **Retargeting:** cubes of one type are interchangeable, so two cubes may swap their final cells: each goes along a shortest path to the other one's cell at the same moment. Also tried for cycles of three cubes and for the cycles suggested by the globally optimal (Hungarian) assignment; these early variants (and a "ruin and recreate" step) were later replaced by the versions with block repair below and removed from the code. This was the biggest single improvement: the analysis showed that the cubes travelled about twice the distance of the optimal assignment.

- **Block repair** (`_repair`): the methods above fail as soon as one later block of another cube becomes illegal. The repair replays the changed plan block by block; every block that no longer works is replaced by a shortest path to the same end cell at the same moment, and the change is kept only if the whole plan becomes shorter. With the repair, three operations became very effective:
  - **Goal swaps and 3-cycles** (`swap_goals`, `cycle_goals`): two or three cubes of one type exchange the end cells of their last blocks; candidates are ordered by the estimated gain (L1 distances).
  - **Dropping blocks** (`drop_blocks`): an earlier block of a cube (for example a detour to a parking cell) is removed, and the cube's next block starts from where it still stands.
  - **Keeping cubes in place** (`keep_in_place`): on JWST 36 cubes started on a correct target cell but were moved away anyway (658 moves). Such a cube now stays, and the cube that would have taken its cell goes to the cell where it would have ended.

  This cut JWST from 5,075 to about 4,100 commands, Enterprise from 10,351 to about 9,000, and ISS from 448 to 443.
- **The same operations on the reversed plan:** played backwards (every move inverted, `move ^ 1`), a plan leads from its final state back to the initial layout. In that direction the *first* blocks of the forward plan are the last ones, so a goal swap there changes **which cube leaves from which start position**, something the forward operations cannot change. After the reverse rounds the plan is turned forward again (cube IDs follow the start positions). Alternating forward and reverse rounds was the biggest single improvement of the project: JWST 4,072 → 3,051 and Enterprise 8,959 → 6,672 commands. The rounds are run with [`polish.py`](solver_algorithms/planning_methods/polish.py): `python solver_algorithms/planning_methods/polish.py JWST 8 3` (minutes per step, rounds); it overwrites the submission only when the official fitness improves.
- **Iterated local search** ([`ils.py`](solver_algorithms/planning_methods/ils.py)): when the polished ISS plan stopped improving, a few random goal swaps (on the plan or on the reversed plan, kept legal by the block repair; the plan may get longer) followed by polishing escaped the local optimum. Eleven copies with different seeds took ISS from 414 to 403 commands. The polishing also runs inside the LNS workers (`polish` setting in `run_planner.py`), which took ISS from 435 to 414. Letting the LNS follow the globally optimal (Hungarian) assignment was also tried and gave no improvement, so it was removed again.

**Endgame for the last cubes** ([`endgame.py`](solver_algorithms/planning_methods/endgame.py)). On Enterprise the last cubes belong in holes one layer under the surface. A cube can pivot into a pit in a flat surface, but not into a shaft two cells deep, so removing only the cube above the hole is not enough. The endgame digs a small **crater** (the cubes above the hole are parked outside), lets the right cube in, and refills the crater with the planner (or with a backtracking search over the filling order). One correct cube is worth about 600 commands on Enterprise, so the extra moves pay off. This placed 13 of the 14 missing cubes: ten in the first run, two more when the endgame was run again on the shortened plan, and one by swapping a wrong cube that was enclosed in the hull (four neighbouring cells are opened, the wrong cube leaves, the right one enters, and the cells are closed again).

**The last cube: a chain shift in the middle of the plan.** The last hole was at the end of a closed cavity inside the ship. At the end of the plan no cube can enter it, and the only cells from which any cube can pivot into it are its own neighbours. So the hole is filled by a chain at an earlier moment of the plan (step 6,096), when the cells above are still open: the neighbouring cube 406 slides into the hole, cube 702 slides into the cell 406 left, and a type-0 cube that is still travelling to its goal fills the cell of 702. That cube's later moves are dropped, the rest of the plan is repaired with the block repair, and at the end the last free cube takes the goal of the travelling cube. All 1,472 cubes are then correct with only 24 extra moves.

Settings that work best per instance (found by experiments, set in [`run_planner.py`](solver_algorithms/planning_methods/run_planner.py)):

| | ISS | JWST | Enterprise |
|---|---|---|---|
| Direction (multi-start) | forward and reverse | reverse + bridge | forward |
| LNS steps | half forward, half reverse, annealing | 70 % reverse, annealing | forward |
| Filling order | random mix | tree growth | random mix, rare types first |
| Neutral kicks | random mix | yes | random mix |

---

## Results

Best fitness obtained by each algorithm (**lower is better**). All values were re-checked by evaluating the files in `final_submissions/` with the official simulator. The whole comparison can be reproduced in a few seconds with the benchmark script (see *Running the Algorithms*):

```bash
python solver_algorithms/benchmark.py
```

| Instance | Random Search | Greedy | Genetic Algorithm | **Path Planning** |
|---|---:|---:|---:|---:|
| **ISS** | −0.0285 | −0.8776 | −0.1485 | **−0.9912** |
| **JWST** | −0.0167 | −0.6154 | −0.0613 | **−0.9855** |
| **Enterprise** | −0.0092 | −0.7256 | −0.0279 | **−0.9903** |

Correct cubes in the saved solutions:

| Instance | Random Search | Greedy | Genetic Algorithm | **Path Planning** |
|---|---:|---:|---:|---:|
| **ISS** | 26 / 148 | 136 / 148 | 41 / 148 | **148 / 148** |
| **JWST** | 153 / 643 | 465 / 643 | 176 / 643 | **643 / 643** |
| **Enterprise** | 349 / 1,472 | 1,193 / 1,472 | 369 / 1,472 | **1,472 / 1,472** |

A fitness close to 0 does not mean that no cube is correct: part of the start layout already overlaps the target, and the fitness is measured relative to the start (see *Fitness Function*).

Details of the path planning solutions:

| Instance | Correct cubes | Commands used | Command limit |
|---|---:|---:|---:|
| **ISS** | 148 / 148 | 403 | 6,000 |
| **JWST** | 643 / 643 | 3,051 | 30,000 |
| **Enterprise** | 1,472 / 1,472 | 6,735 | 100,000 |

Approximate running time on a 12-core laptop (the baselines: all nine runs at the same time):

| Instance | Random Search | Greedy | Genetic Algorithm | Path Planning |
|---|---:|---:|---:|---:|
| **ISS** | ~13 s | ~3 min | ~17 min | first complete solution < 1 s; −0.990 after ~8 min; final result after several hours of LNS, polishing and iterated local search |
| **JWST** | ~8 min | ~9 min | ~14 min | first complete solution ~1 min; −0.976 after ~1 h of LNS; final result after a few more hours of polishing |
| **Enterprise** | ~8 min | ~20 min | ~10 min | −0.93 to −0.95 in under a minute; −0.970 after ~45 min; final result after endgame and a few hours of polishing |

**Observations**

- **Path planning is the only method that actually rebuilds the spacecraft**: all cubes of ISS, JWST and Enterprise end up in the right place, with far fewer moves than the greedy method.
- The **greedy** method is by far the best baseline (−0.88 / −0.62 / −0.73): knowing where the cubes have to go matters much more than the search strategy. It places 92% of the ISS cubes, but only 72% of JWST and 81% of Enterprise, where more cubes block each other.
- **Random search and the genetic algorithm** stay close to 0: a random list of moves almost never moves a cube to a target. The genetic algorithm improves on random search (−0.15 against −0.03 on ISS), but every evaluation replays the whole move list, so on the large problems it can only afford a few thousand evaluations.
- JWST is the hardest instance for the planner: in the forward direction some wrong cubes get trapped inside the dense target, so it only gets complete in the reverse direction with a bridge.
- On Enterprise the last cubes are blocked. Holes of rare cube types get sealed when the common type-0 cubes around them are placed first; filling rare-type cells early and routing cubes through the ship sliding-puzzle style reduced the missing cubes from 38 to 14, the crater endgame to 1, and a chain shift in the middle of the plan to 0 (all 1,472 cubes correct).
- The biggest lever was the assignment of cubes to targets: on JWST the cubes travelled about 3,800 cells (L1) where the optimal assignment would need about 2,100. Swapping targets inside a fixed plan only worked for a few pairs until the block repair was added: a swap almost always breaks some later block of another cube, and repairing those blocks with shortest paths made most swaps possible.
- Results vary between runs because all methods use randomness.

### Optimization history

How the result improved step by step. Rows marked with a timestamp have their plots and JSON results saved in `solver_algorithms/results_output/<instance>/planning_methods/` (files `planner_<instance>_*_<timestamp>.*`); the other rows come from intermediate experiments during development.

**ISS**

| Step | What changed | Fitness | Correct cubes | Commands |
|---|---|---:|---:|---:|
| Baseline | Best of the old methods (genetic algorithm) | −0.1749 | – | – |
| 1 | Planner, single run: BFS paths, inside-out filling order, pocket check | −0.9822 | 148 / 148 | 818 |
| 2 | + multi-start (hundreds of runs with different settings) | −0.9837 | 148 / 148 | 749 |
| 3 | + LNS (re-plan the end of the best plan) | −0.9870 | 148 / 148 | 598 |
| 4 | 8-minute run, `20261118_024301` | −0.98762 | 148 / 148 | 569 |
| 5 | further run, `20261118_231831` | −0.98767 | 148 / 148 | 567 |
| 6 | + optional "shortest real path first" cube selection, 10-minute parallel run, `20261121_002221` | −0.98784 | 148 / 148 | 559 |
| 7 | + simulated annealing acceptance in the LNS, `20261202_235944` | −0.98819 | 148 / 148 | 543 |
| 8 | 60-minute annealing run, `20261203_005131` | −0.98965 | 148 / 148 | 476 |
| 9 | + retiming of blocks | −0.98969 | 148 / 148 | 474 |
| 10 | + retargeting (swap the final cells of two cubes) | −0.99004 | 148 / 148 | 458 |
| 11 | + LNS in both directions with retargeting in the shortening step, `20261203_234748` | −0.99017 | 148 / 148 | 452 |
| 12 | further run, `20261204_003154` | −0.99026 | 148 / 148 | 448 |
| 13 | + goal swaps and 3-cycles with block repair | −0.99036 | 148 / 148 | 443 |
| 14 | + the same operations on the reversed plan | −0.99054 | 148 / 148 | 435 |
| 15 | + polishing inside the LNS workers, 4-minute run, `20261205_225717` | −0.99069 | 148 / 148 | 428 |
| 16 | 90-minute run, `20261206_001402` | −0.99099 | 148 / 148 | 414 |
| 17 | + iterated local search (random goal swaps + polishing, 11 parallel copies) | −0.99108 | 148 / 148 | 410 |
| 18 | further iterated local search rounds | −0.99121 | 148 / 148 | 404 |
| 19 | further iterated local search rounds | −0.99123 | 148 / 148 | 403 |

**JWST**

| Step | What changed | Fitness | Correct cubes | Commands |
|---|---|---:|---:|---:|
| Baseline | Best of the old methods (enhanced genetic algorithm) | −0.0424 | – | – |
| 1 | Planner, forward, single run | −0.84 | ~574 / 643 | ~3,700 |
| 2 | + ejection chains, digging kicks, enterability check | −0.87 | ~590 / 643 | ~4,100 |
| 3 | 20-minute forward run with LNS, `20261118_221318` | −0.91256 | 609 / 643 | 4,081 |
| 4 | Reverse direction + tree-growth order + neutral kicks + bridge: **first complete solution** | −0.95804 | 643 / 643 | 8,809 |
| 5 | + pruning of excursions | −0.96594 | 643 / 643 | 7,151 |
| 6 | + consolidation of split moves | −0.96697 | 643 / 643 | 6,934 |
| 7 | + LNS, `20261118_224014` | −0.96766 | 643 / 643 | 6,789 |
| 8 | + parallel search on 11 cores, `20261119_001828` | −0.96815 | 643 / 643 | 6,688 |
| 9 | + shortening inside the parallel workers, `20261119_234448` | −0.96837 | 643 / 643 | 6,641 |
| 10 | + reverse LNS continued from the saved plan (`forward_to_reverse`), annealing, `20261203_022248` | −0.96933 | 643 / 643 | 6,439 |
| 11 | + rerouting and retiming of blocks | −0.97079 | 643 / 643 | 6,133 |
| 12 | + LNS in both directions, `20261203_221244` | −0.97135 | 643 / 643 | 6,015 |
| 13 | + retargeting, two rounds | −0.97540 | 643 / 643 | 5,164 |
| 14 | + repeated retargeting / retiming / pruning rounds | −0.97579 | 643 / 643 | 5,082 |
| 15 | 60-minute LNS run with retargeting in the shortening step, `20261204_020223` | −0.97583 | 643 / 643 | 5,075 |
| 16 | + ruin and recreate, keeping cubes in place | −0.97590 | 643 / 643 | 5,059 |
| 17 | + block repair: keep_in_place, goal swaps | −0.97677 | 643 / 643 | 4,878 |
| 18 | + dropping blocks, repeated rounds (goal swaps, retiming, dropping, rerouting) | −0.97873 | 643 / 643 | 4,466 |
| 19 | further rounds | −0.97981 | 643 / 643 | 4,238 |
| 20 | + 3-cycles of goals | −0.98040 | 643 / 643 | 4,115 |
| 21 | further rounds | −0.98061 | 643 / 643 | 4,072 |
| 22 | + goal swaps and dropping blocks on the **reversed plan** | −0.98282 | 643 / 643 | 3,607 |
| 23 | further reverse rounds | −0.98455 | 643 / 643 | 3,244 |
| 24 | alternating forward and reverse rounds | −0.98538 | 643 / 643 | 3,070 |
| 25 | third alternating round | −0.98547 | 643 / 643 | 3,051 |

**Enterprise**

| Step | What changed | Fitness | Correct cubes | Commands |
|---|---|---:|---:|---:|
| Baseline | Best of the old methods (enhanced genetic algorithm) | −0.0189 | – | – |
| 1 | Planner, forward, single run (~40 s) | −0.9477 | – | 13,158 |
| 2 | 20-minute run, multi-start + LNS, `20261118_221559` | −0.94513 | 1,428 / 1,472 | 11,211 |
| 3 | forward-only settings, `20261118_223840` | −0.94678 | 1,430 / 1,472 | 11,283 |
| 4 | + parallel search on 11 cores, `20261119_004447` | −0.95011 | 1,434 / 1,472 | 11,416 |
| 5 | Reverse direction + bridge (as for JWST), `20261119_230931` | −0.95011 | no improvement | – |
| 6 | + vacancy chains (holes deep inside the ship are moved to the surface), `20261121_010132` | −0.96447 | 1,453 / 1,472 | 13,061 |
| 7 | second 30-minute run, `20261121_012847` | −0.96532 | 1,454 / 1,472 | 13,079 |
| 8 | + rare-type cells filled first, sliding-puzzle routing of cubes to sealed holes, blocker relocation, `20261121_022600` | −0.96958 | 1,458 / 1,472 | 12,571 |
| 9 | + rerouting and retiming of blocks | −0.96996 | 1,458 / 1,472 | 12,308 |
| 10 | + crater endgame (dig, let the right cube in, refill) | −0.97615 | 1,468 / 1,472 | 14,118 |
| 11 | + shortening of the crater moves | −0.97703 | 1,468 / 1,472 | 13,511 |
| 12 | + retargeting, two rounds | −0.98075 | 1,468 / 1,472 | 10,922 |
| 13 | + repeated retargeting / retiming / pruning rounds (four rounds) | −0.98158 | 1,468 / 1,472 | 10,351 |
| 14 | + block repair: goal swaps, dropping blocks, 3-cycles (two rounds) | −0.98278 | 1,468 / 1,472 | 9,515 |
| 15 | third round | −0.98347 | 1,468 / 1,472 | 9,034 |
| 16 | further rounds | −0.98358 | 1,468 / 1,472 | 8,959 |
| 17 | + goal swaps and dropping blocks on the **reversed plan** | −0.98479 | 1,468 / 1,472 | 8,120 |
| 18 | second reverse round | −0.98572 | 1,468 / 1,472 | 7,474 |
| 19 | alternating forward and reverse rounds | −0.98632 | 1,468 / 1,472 | 7,054 |
| 20 | second alternating round | −0.98687 | 1,468 / 1,472 | 6,672 |
| 21 | crater endgame again on the shortened plan | −0.98835 | 1,470 / 1,472 | 6,869 |
| 22 | polishing (forward and reverse rounds) | −0.98852 | 1,470 / 1,472 | 6,749 |
| 23 | wrong cube enclosed in the hull swapped out (small crater) | −0.98928 | 1,471 / 1,472 | 6,835 |
| 24 | last hole filled by a chain shift in the middle of the plan | −0.99012 | 1,472 / 1,472 | 6,859 |
| 25 | polishing of the complete plan (forward and reverse rounds) | −0.99027 | 1,472 / 1,472 | 6,755 |
| 26 | `run_planner.py Enterprise 0.5`, LNS on the saved plan, `20261207_223728` | −0.99029 | 1,472 / 1,472 | 6,745 |
| 27 | `run_planner.py Enterprise 1`, LNS on the saved plan, `20261207_224405` | −0.99030 | 1,472 / 1,472 | 6,735 |

Steps without a timestamp were done by the shortening and endgame functions on the saved plan (scratch scripts that call `prune.py` and `endgame.py`); their result is the submission file of that commit in the git history.

Enterprise step 1 was a separate test run with the default settings; it was not saved. The first multi-start run (step 2) tried randomly chosen settings that turned out worse for Enterprise, which is why the per-instance settings in `run_planner.py` now use only the forward direction for Enterprise.

### Comparison with the ESA Optimize leaderboard

The challenge has public leaderboards on [optimize.esa.int](https://optimize.esa.int/challenge/spoc-3-programmable-cubes/About). The table shows the live scores of 4–5 December 2026 (read from the site's public API; it lists one best score per user) and where this project's solutions would rank:

| Instance | 1st | 2nd | 3rd | 4th | **This project** | Would rank |
|---|---:|---:|---:|---:|---:|---|
| **ISS** | −0.99119 | −0.99030 | −0.98643 | −0.98088 | **−0.99123** | **1st** |
| **JWST** | −0.98155 | −0.98148 | −0.97855 | −0.95364 | **−0.98547** | **1st** |
| **Enterprise** | −0.98610 | −0.98483 | −0.97918 | −0.97831 | **−0.99030** | **1st** |

The ranks only count once the files in `final_submissions/` are submitted on the site.

### Example: Path planning on ISS

All 148 cubes reach their target position (left: target shape, right: result of the planner):

| Target shape | Result of the path planning solver |
|---|---|
| ![ISS target](solver_algorithms/results_output/iss/planning_methods/planner_iss_target_20261118_024301.png) | ![ISS planner result](solver_algorithms/results_output/iss/planning_methods/planner_iss_ensemble_20261118_024301.png) |

Improvement of the best fitness during the search (multi-start, then LNS):

![Planner convergence on ISS](solver_algorithms/results_output/iss/planning_methods/planner_iss_convergence_20261118_024301.png)

### Example: Path planning on JWST

| Target shape | Result of the path planning solver |
|---|---|
| ![JWST target](solver_algorithms/results_output/jwst/planning_methods/planner_jwst_target_20261118_224014.png) | ![JWST planner result](solver_algorithms/results_output/jwst/planning_methods/planner_jwst_ensemble_20261118_224014.png) |

### Example: Greedy on ISS (best baseline)

For comparison, the greedy method places 136 of the 148 cubes; the last ones are blocked by cubes that were placed before them:

| Target shape | Result of the greedy method |
|---|---|
| ![ISS target](solver_algorithms/results_output/iss/heuristic_methods/greedy_iss_target_20261207_212228.png) | ![ISS greedy result](solver_algorithms/results_output/iss/heuristic_methods/greedy_iss_ensemble_20261207_212228.png) |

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
├── src/                              # Official simulator
│   ├── CubeMoveset.py                #   the 6 pivot moves and their rules
│   ├── programmable_cubes_UDP.py     #   loads a problem, applies moves, computes fitness, plots
│   └── submission_helper.py          #   writes the submission .json file
├── solver_algorithms/
│   ├── common.py                     # Shared by all methods: problem, evaluation, results, submission
│   ├── benchmark.py                  # Compares the 4 algorithms on the 3 problems (official simulator)
│   ├── baseline_methods/
│   │   └── random_search.py          # 1. Random search (ISS, JWST, Enterprise)
│   ├── heuristic_methods/
│   │   └── greedy_solver.py          # 2. Greedy (ISS, JWST, Enterprise)
│   ├── optimization_methods/
│   │   └── ga_solver.py              # 3. Genetic algorithm (ISS, JWST, Enterprise)
│   ├── planning_methods/             # 4. Path planning solver (ISS, JWST, Enterprise)
│   │   ├── fast_cubes.py             #   fast grid simulator (Numba)
│   │   ├── planner.py                #   BFS planner, chains, kicks, bridge, multi-start, LNS
│   │   ├── prune.py                  #   shortening: prune, reroute, retime, retarget, block repair, goal swaps
│   │   ├── vacancy_chains.py         #   moves enclosed holes to the surface
│   │   ├── endgame.py                #   crater endgame for the last enclosed holes
│   │   ├── run_planner.py            #   runs a problem, saves results and submission
│   │   ├── polish.py                 #   alternating forward / reverse shortening rounds
│   │   └── ils.py                    #   iterated local search (random swaps + polish)
│   └── results_output/               # Plots and JSON results of every run (timestamped)
│       └── <instance>/<method>/
├── tests/                            # Checks that the results can be trusted
│   ├── test_fast_simulator.py        #   fast simulator == official simulator
│   ├── test_planner.py               #   planner produces only legal moves
│   └── test_submissions.py           #   all submissions valid + official fitness
├── final_submissions/                # Competition submission files (.json)
├── docs/
│   └── Dokumentim_Teknik_Programmable_Cubes.docx  # Technical report (Albanian, Word)
├── programmable-cubes-notebook.ipynb # Kaggle notebook (with outputs): evaluation, live demo, plots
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

Run the scripts **from the project root folder**. Every script takes the problem (`ISS`, `JWST` or `Enterprise`) as its first argument; it runs the algorithm, saves plots and results, and writes the submission file.

**Path planning solver** (problem, time budget in minutes, optional seed)

```bash
python solver_algorithms/planning_methods/run_planner.py ISS 5
python solver_algorithms/planning_methods/run_planner.py JWST 30
python solver_algorithms/planning_methods/run_planner.py Enterprise 30
```

Each run starts from the best solution already saved in `final_submissions/` and only overwrites it with a better one, so running a script again can only keep or improve the result.

**Shortening a saved plan** (also only saves when the result is better)

```bash
# alternating forward / reverse shortening rounds: problem, minutes per step, rounds
python solver_algorithms/planning_methods/polish.py JWST 8 3
# iterated local search: problem, minutes, seed (several copies with different seeds can run in parallel)
python solver_algorithms/planning_methods/ils.py ISS 60 1
```

**Baselines** (the same three commands for `ISS`, `JWST` and `Enterprise`; ISS is the fastest)

```bash
python solver_algorithms/baseline_methods/random_search.py ISS
python solver_algorithms/heuristic_methods/greedy_solver.py ISS
python solver_algorithms/optimization_methods/ga_solver.py ISS
```

The first run is a few seconds slower because **Numba** compiles the simulator functions; later runs use the cache.

To experiment, change the `SETTINGS` table at the top of a script (one line per problem).

**Benchmark** (compares all algorithms, about 10 s)

```bash
python solver_algorithms/benchmark.py              # all three problems
python solver_algorithms/benchmark.py ISS          # one problem
```

The saved solution of every algorithm in `final_submissions/` is evaluated again with the official simulator under the same conditions. For each problem it prints a ranked table (fitness, correct cubes, commands, share of the command limit), the best algorithm and the average rank, and saves the table as CSV and Markdown plus a chart to `solver_algorithms/results_output/benchmark/benchmark_<time>.*`.

---

## Tests

Three checks show that the reported results can be trusted. Run them from the project root:

```bash
python tests/test_fast_simulator.py   # ~10 s
python tests/test_planner.py          # ~5 s
python tests/test_submissions.py      # ~5 s
```

| Test | What it checks |
|---|---|
| `test_fast_simulator.py` | Thousands of random moves on ISS, JWST and Enterprise give **exactly the same** decisions and final positions in the fast simulator and in the official ESA simulator. |
| `test_planner.py` | A planner run on ISS produces only moves that the **official simulator accepts**, and reaches a fitness below −0.9. |
| `test_submissions.py` | Every file in `final_submissions/` has the official format (challenge id, problem id, length, bounds, final `-1`) and its fitness is **recomputed with the official simulator**. |

The tests are written as plain functions, so they also run with `pytest tests` if pytest is installed.

---

## Output Files

Every run creates timestamped files, so earlier results are never overwritten.

**`solver_algorithms/results_output/<instance>/<method>/`**

| File | Content |
|---|---|
| `*_target_<time>.png` | 3D plot of the target shape |
| `*_ensemble_<time>.png` | 3D plot of the structure after applying the best solution |
| `*_convergence_<time>.png` | Best fitness over iterations / generations / time |
| `*_results_<time>.json` (older runs: `*_experiment_<time>.json`) | Parameters, best fitness, number of moves, running time |

**`solver_algorithms/results_output/benchmark/`** (from `benchmark.py`)

| File | Content |
|---|---|
| `benchmark_<time>.csv` | One row per algorithm and problem: fitness, correct cubes, commands, share of the limit, rank |
| `benchmark_<time>.md` | The ranked tables per problem |
| `benchmark_<time>.png` | Chart: fitness and correct cubes of the four algorithms on the three problems |

**`final_submissions/`**

| File | Algorithm |
|---|---|
| `random_search_iss_submission.json` | Random search, ISS |
| `greedy_iss_submission.json` | Greedy, ISS |
| `genetic_algorithm_iss_submission.json` | GA, ISS |
| `planner_iss_submission.json` | **Path planning, ISS** |
| `random_search_jwst_submission.json` | Random search, JWST |
| `greedy_jwst_submission.json` | Greedy, JWST |
| `genetic_algorithm_jwst_submission.json` | GA, JWST |
| `planner_jwst_submission.json` | **Path planning, JWST** |
| `random_search_enterprise_submission.json` | Random search, Enterprise |
| `greedy_enterprise_submission.json` | Greedy, Enterprise |
| `genetic_algorithm_enterprise_submission.json` | GA, Enterprise |
| `planner_enterprise_submission.json` | **Path planning, Enterprise** |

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

The notebook [`programmable-cubes-notebook.ipynb`](programmable-cubes-notebook.ipynb) runs the project on Kaggle. It

1. loads and plots the three instances,
2. re-evaluates every file in `final_submissions/` with the official simulator and compares the four algorithm families,
3. replays every move of the best plans with the official simulator,
4. runs the path planning solver live on ISS (a fresh plan in about a second, then the shortening steps: about 966 → 520 commands in a minute),
5. plots the optimization history and compares the results with the live ESA leaderboard.

The file in the repository is the notebook as saved on Kaggle, **with the outputs of its last run** (7 December 2026), so the tables and plots can be read on GitHub without running it.

To open it on Kaggle:

1. Upload the project as a dataset: **Create → New Dataset**, upload a zip of the repository
   (`git archive --format=zip --prefix=Programmable-Cubes/ -o Programmable-Cubes.zip HEAD`).
2. **Create → New Notebook → File → Import Notebook → File**, upload `programmable-cubes-notebook.ipynb`.
3. In the notebook: **Add Input** → the dataset from step 1, then **Run All**.

The first cell copies the project from the dataset; without a dataset it clones the repository from GitHub
instead (needs **Internet: On** and a public repository). Everything runs on the free CPU session in a few minutes.

The algorithms can also be started from a notebook cell like on a local machine, for example:

```python
!python solver_algorithms/planning_methods/run_planner.py ISS 5
!python solver_algorithms/baseline_methods/random_search.py ISS
```

---

## Technologies

| Library | Used for |
|---|---|
| **Python** | Programming language |
| **NumPy** | Cube positions, vector operations |
| **Numba** | JIT compilation of the simulators for speed |
| **Matplotlib** | 3D plots and convergence charts |
| **pandas** | Result tables in the notebook |
| **tqdm** | Progress bars |

---

## Acknowledgements

- The problem definition, cube data and simulator (`src/`) come from the **Programmable Cubes** challenge of the ESA Space Optimisation Competition (SpOC 3), hosted on [optimize.esa.int](https://optimize.esa.int/), held at GECCO 2024.
