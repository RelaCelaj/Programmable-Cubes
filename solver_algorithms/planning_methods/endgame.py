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

from solver_algorithms.planning_methods.fast_cubes import FastCubes, can_be_entered

_FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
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

    def dig(self, sim, hole, radius, goal_type_at, depth, wide=False):
        """Park the cubes above `hole` (and a wrong cube on it) outside. Returns commands or None.

        wide=True also takes the cubes at the same depth as the hole (needed for pits
        on the surface, which have no cubes above them).
        """
        h = np.array(hole)
        crater = [g for g in goal_type_at
                  if g != hole and np.abs(np.array(g) - h).max() <= radius
                  and (depth[g] < depth[hole] or (wide and depth[g] == depth[hole]))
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

    def refill(self, sim, cells, goal_type_at, depth, max_nodes=3000, deadline=None):
        """
        Fill the empty target `cells` (crater + hole) with a backtracking search
        over the filling order: a cell is filled only while every other empty
        cell can still be entered (official move patterns); if the search gets
        stuck it undoes the last placement and tries another cell. The greedy
        planner sometimes refills a crater in an order that closes its last cell.
        Returns the commands, or None (the simulator is then left unchanged).
        """
        types = self.init_types
        nodes = [0]

        def cell_of(c):
            return tuple(int(v) for v in sim.pos[c])

        def faces(e):
            return sum(sim.grid[e[0] + f[0], e[1] + f[1], e[2] + f[2]] >= 0 for f in _FACES)

        def rec(remaining):
            if not remaining:
                return []
            nodes[0] += 1
            if nodes[0] > max_nodes or (deadline is not None and time.time() > deadline):
                return None
            # A cell with few occupied faces may just lack a cube to pivot around (it
            # becomes enterable later); a mostly closed cell that cannot be entered is dead.
            if any(faces(e) >= 4 and not can_be_entered(sim.grid, *e) for e in remaining):
                return None
            for e in sorted(remaining, key=lambda e: (-depth[e], -faces(e))):
                t = goal_type_at[e]
                goal = np.zeros(sim.grid.shape, dtype=np.uint8)
                goal[e] = 1
                e_arr = np.array(e)
                pool = [c for c in range(self.n) if int(types[c]) == t
                        and goal_type_at.get(cell_of(c)) != t]
                pool.sort(key=lambda c: np.abs(sim.pos[c] - e_arr).sum())
                for c in pool[:4]:
                    path = sim.path_to(c, goal)
                    if path is None:
                        continue
                    state = sim.snapshot()
                    sim.follow(c, path)
                    rest = rec(remaining - {e})
                    if rest is not None:
                        return [(c, int(m)) for m in path] + rest
                    sim.restore(state)
                    break  # this cell with the nearest cube failed: try another cell
            return None

        result = rec(frozenset(cells))
        self.last_refill_nodes = nodes[0]
        return result

    def improve(self, commands, time_limit=600.0, radii=((1, False), (1, True), (2, False), (2, True)), seed=0):
        """Try every wrong target cell with craters of growing size; keep improvements."""
        deadline = time.time() + time_limit
        rng = np.random.default_rng(seed)
        sim = self.replay(commands)
        goal_type_at, _, bad, correct = self.state_info(sim)
        best = score(correct, len(commands), self.n, self.max_cmds)
        depth = goal_depths(list(goal_type_at))
        self.log(f"endgame start: {correct}/{self.n} correct, {len(commands)} commands, {len(bad)} wrong cells")
        tried = set()
        failed = {}  # holes that already failed are tried last
        improved = True
        while improved and time.time() < deadline:
            improved = False
            sim = self.replay(commands)
            goal_type_at, _, bad, correct = self.state_info(sim)
            bad.sort(key=lambda g: (failed.get(g, 0), -depth[g]))
            for hole in bad:
                for radius, wide in radii:
                    if time.time() > deadline:
                        break
                    key = (hole, radius, wide, len(commands))
                    if key in tried:
                        continue
                    tried.add(key)
                    sim = self.replay(commands)
                    dug = self.dig(sim, hole, radius, goal_type_at, depth, wide)
                    if not dug:
                        self.log(f"  hole {hole}: crater radius {radius}{' wide' if wide else ''} cannot be dug")
                        continue
                    # first: refill the crater with the backtracking search ...
                    _, _, bad_now, _ = self.state_info(sim)
                    h = np.array(hole)
                    region = [g for g in bad_now if np.abs(np.array(g) - h).max() <= radius + 1
                              and sim.grid[g] < 0]
                    filled = self.refill(sim, region, goal_type_at, depth,
                                         deadline=min(deadline, time.time() + 120))
                    if filled is not None:
                        new = commands + dug + filled
                        new_correct = self.state_info(sim)[3]
                    else:
                        # ... otherwise let the greedy planner continue
                        left = deadline - time.time()
                        new, _, history = plan(self.init_pos, self.init_types, self.tgt, self.tgt_types,
                                               seed=int(rng.integers(1 << 30)), prefix=commands + dug,
                                               time_limit=max(5.0, min(120.0, left)), **self.plan_params)
                        new_correct = history[-1][1]
                    self.log(f"    refill search of {len(region)} cells {'succeeded' if filled is not None else 'failed'}"
                             f" ({self.last_refill_nodes} nodes)")
                    s = score(new_correct, len(new), self.n, self.max_cmds)
                    self.log(f"  hole {hole} (depth {depth[hole]}), crater radius {radius}{' wide' if wide else ''}: "
                             f"dug {len(dug)} moves -> {new_correct}/{self.n} correct, {len(new)} commands"
                             + ("  KEPT" if s > best else ""))
                    if s > best:
                        best, commands = s, new
                        improved = True
                        break
                    failed[hole] = failed.get(hole, 0) + 1
                if improved:
                    break
        return commands
