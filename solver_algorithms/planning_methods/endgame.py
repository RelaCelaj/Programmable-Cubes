"""
Endgame for the last missing cubes: dig a crater, let the right cube in, refill.

At the end of a plan a few target cells are often still wrong. Typically such a
cell lies one or two layers under the surface: the cubes above it were placed
first, so the hole is closed. Even if the one cube above the hole is taken
away, the opening is a shaft one cell wide, and the pivot rules do not allow a
cube to move down into such a narrow shaft.

The fix is to open the structure a little wider:
  1. take the correct cubes above the hole (all target cells within a small
     box around the hole that are closer to the surface) out of the structure
     and park them outside, shallowest first,
  2. if a wrong cube sits on the hole cell itself, take it out as well,
  3. continue the normal planner from this state: it fills the deepest free
     target cells first, so the right cube goes into the hole, and then the
     parked cubes (mostly of the common type 0, which fit every type-0 cell)
     refill the crater.
A fixed cube is worth far more than the extra moves (on Enterprise one correct
cube is worth about 600 commands), so the change is kept whenever the official
score formula improves.
"""
import time

import numpy as np

from solver_algorithms.planning_methods.fast_cubes import FastCubes
from solver_algorithms.planning_methods.planner import goal_depths, plan


def score(correct, length, n, max_cmds):
    """Larger is better; same ordering as the official fitness."""
    return 0.9 * correct / n - 0.1 * length / max_cmds


class Endgame:
    def __init__(self, init_pos, init_types, tgt, tgt_types, max_cmds, plan_params=None, log=print):
        self.init_pos = np.asarray(init_pos)
        self.init_types = np.asarray(init_types)
        self.tgt, self.tgt_types = np.asarray(tgt), np.asarray(tgt_types)
        self.n, self.max_cmds = len(init_pos), max_cmds
        self.plan_params = dict(rare_priority=5.0, max_kicks=30, vacancy_time=10.0)
        self.plan_params.update(plan_params or {})
        self.log = log

    def replay(self, commands):
        sim = FastCubes(self.init_pos, frame_points=self.tgt)
        for c, m in commands:
            if not sim.move(c, m):
                raise RuntimeError("illegal move in plan")
        return sim

    def state_info(self, sim):
        goal_type_at = {sim.cell(p): int(t) for p, t in zip(self.tgt, self.tgt_types)}
        where = {tuple(int(v) for v in sim.pos[c]): c for c in range(self.n)}
        bad = [g for g, t in goal_type_at.items()
               if g not in where or int(self.init_types[where[g]]) != t]
        correct = self.n - sum(goal_type_at.get(tuple(int(v) for v in sim.pos[c])) != int(self.init_types[c])
                               for c in range(self.n))
        return goal_type_at, where, bad, correct

    def dig(self, sim, hole, radius, goal_type_at, depth):
        """Park the cubes above `hole` (and a wrong cube on it) outside. Returns commands or None."""
        h = np.array(hole)
        crater = [g for g in goal_type_at
                  if np.abs(np.array(g) - h).max() <= radius and depth[g] < depth[hole]
                  and sim.grid[g] >= 0]
        crater.sort(key=lambda g: (depth[g], np.abs(np.array(g) - h).sum()))
        if sim.grid[hole] >= 0:
            crater.append(hole)
        if not crater:
            return None
        # parking: empty non-target cells well away from the hole
        park = np.ones(sim.grid.shape, dtype=np.uint8)
        for g in goal_type_at:
            park[g] = 0
        lo = np.maximum(h - radius - 3, 0)
        hi = np.minimum(h + radius + 4, sim.grid.shape)
        park[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 0
        commands = []
        pending = list(crater)
        progress = True
        while pending and progress:
            progress = False
            for g in list(pending):
                c = int(sim.grid[g])
                path = sim.path_to(c, park)
                if path is None:
                    continue
                sim.follow(c, path)
                commands.extend((c, int(m)) for m in path)
                pending.remove(g)
                progress = True
        if hole in pending:
            return None  # the hole itself could not be emptied
        return commands

    def improve(self, commands, time_limit=600.0, radii=(1, 2), seed=0):
        """Try every wrong target cell with craters of growing size; keep improvements."""
        deadline = time.time() + time_limit
        rng = np.random.default_rng(seed)
        sim = self.replay(commands)
        goal_type_at, _, bad, correct = self.state_info(sim)
        best = score(correct, len(commands), self.n, self.max_cmds)
        depth = goal_depths(list(goal_type_at))
        self.log(f"endgame start: {correct}/{self.n} correct, {len(commands)} commands, {len(bad)} wrong cells")
        tried = set()
        improved = True
        while improved and time.time() < deadline:
            improved = False
            sim = self.replay(commands)
            goal_type_at, _, bad, correct = self.state_info(sim)
            bad.sort(key=lambda g: -depth[g])
            for hole in bad:
                for radius in radii:
                    if time.time() > deadline:
                        break
                    key = (hole, radius, len(commands))
                    if key in tried:
                        continue
                    tried.add(key)
                    sim = self.replay(commands)
                    dug = self.dig(sim, hole, radius, goal_type_at, depth)
                    if not dug:
                        continue
                    left = deadline - time.time()
                    new, _, history = plan(self.init_pos, self.init_types, self.tgt, self.tgt_types,
                                           seed=int(rng.integers(1 << 30)), prefix=commands + dug,
                                           time_limit=max(5.0, min(120.0, left)), **self.plan_params)
                    new_correct = history[-1][1]
                    s = score(new_correct, len(new), self.n, self.max_cmds)
                    self.log(f"  hole {hole} (depth {depth[hole]}), crater radius {radius}: "
                             f"dug {len(dug)} moves -> {new_correct}/{self.n} correct, {len(new)} commands"
                             + ("  KEPT" if s > best else ""))
                    if s > best:
                        best, commands = s, new
                        improved = True
                        break
                if improved:
                    break
        return commands
