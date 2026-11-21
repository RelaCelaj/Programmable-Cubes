"""
Fill holes deep inside the structure by moving the hole ("vacancy") to the surface.

A target cell that is surrounded by cubes on almost every side can no longer be
reached by a cube from outside. But a correct cube of the same type standing
next to the hole can pivot into it: the cube stays correct (both cells are
targets of its type) and the hole moves one step, to the cell the cube left.
Repeating this moves the hole through the structure like a tile in a sliding
puzzle. As soon as the hole sits where a wrong cube of the right type can
reach it, that cube fills it.

The route of the hole is found with a BFS over hole positions. Each step is a
single pivot checked with the official rules (connectivity and move patterns)
on the structure as it is at that moment: the original hole already filled
and only the current hole empty.
"""
import time
from collections import deque

import numpy as np

from solver_algorithms.planning_methods.fast_cubes import DISP, FastCubes, pivot_destination

FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
# Cells from which a cube can pivot into a given cell (all move displacements, without duplicates)
ENTRY_OFFSETS = sorted({tuple(int(v) for v in -DISP[k]) for k in range(len(DISP))})


class HoleFiller:
    def __init__(self, sim, start_types, goal_type_at, max_hole_steps=4000, max_path_states=200000):
        self.sim = sim
        self.types = np.asarray(start_types)
        self.goal_type_at = goal_type_at  # grid cell -> required cube type
        self.max_hole_steps = max_hole_steps
        self.max_path_states = max_path_states
        self.n = len(start_types)

    def cell(self, c):
        return tuple(int(v) for v in self.sim.pos[c])

    def is_correct(self, c):
        return self.goal_type_at.get(self.cell(c)) == int(self.types[c])

    def free_holes(self):
        taken = {self.cell(c) for c in range(self.n) if self.is_correct(c)}
        return [g for g in self.goal_type_at if g not in taken and self.sim.grid[g] < 0]

    def _with_hole_moved(self, start_hole, hole):
        """Temporarily: start_hole occupied (by a placeholder), hole empty. Returns an undo function."""
        grid = self.sim.grid
        if hole == start_hole:
            return lambda: None
        saved_start, saved_hole = grid[start_hole], grid[hole]
        grid[start_hole] = self.n  # placeholder: occupied, no real cube
        grid[hole] = -1

        def undo():
            grid[start_hole], grid[hole] = saved_start, saved_hole
        return undo

    def _filler_path(self, hole, t, candidates):
        """A wrong cube of type t that can reach `hole` now: (cube, path) or None."""
        target = np.zeros(self.sim.grid.shape, dtype=np.uint8)
        target[hole] = 1
        for c in candidates:
            path = self.sim.path_to(c, target, max_states=self.max_path_states)
            if path is not None:
                return c, path
        return None

    def find_chain(self, start_hole):
        """
        BFS over hole positions. Returns (shift moves, filler cube, filler path) or None.
        shift moves are (cube, move) pairs in execution order (from the start hole outwards).
        """
        t = self.goal_type_at[start_hole]
        wrong = [c for c in range(self.n) if not self.is_correct(c) and int(self.types[c]) == t]
        if not wrong:
            return None
        grid = self.sim.grid
        parent = {start_hole: None}
        queue = deque([start_hole])
        steps = 0
        while queue and steps < self.max_hole_steps:
            hole = queue.popleft()
            steps += 1
            undo = self._with_hole_moved(start_hole, hole)
            try:
                # Can a wrong cube of the right type reach the hole where it is now?
                hole_arr = np.array(hole)
                near = sorted(wrong, key=lambda c: np.abs(self.sim.pos[c] - hole_arr).sum())[:6]
                found = self._filler_path(hole, t, near)
                if found is not None:
                    shifts = []
                    h = hole
                    while parent[h] is not None:
                        prev, cube, move = parent[h]
                        shifts.append((cube, move))
                        h = prev
                    shifts.reverse()
                    return shifts, found[0], found[1]
                # Otherwise: which correct cube of type t could pivot into the hole?
                for off in ENTRY_OFFSETS:
                    p = (hole[0] + off[0], hole[1] + off[1], hole[2] + off[2])
                    if p in parent:
                        continue
                    cube = int(grid[p])
                    if cube < 0 or cube >= self.n or int(self.types[cube]) != t:
                        continue
                    if self.goal_type_at.get(p) != t:
                        continue  # the cube must stay correct after the shift: p must be a target of type t
                    if not self.sim.can_leave(cube):
                        continue
                    for move in range(6):
                        ok, nx, ny, nz = pivot_destination(grid, p[0], p[1], p[2], move)
                        if ok and (nx, ny, nz) == hole:
                            parent[p] = (hole, cube, move)
                            queue.append(p)
                            break
            finally:
                undo()
        return None

    def apply(self, shifts, filler, filler_path):
        """Execute a chain on the simulator (every move re-checked with the official rules)."""
        commands = []
        for cube, move in shifts:
            if not self.sim.move(cube, move):
                raise RuntimeError("hole shift became illegal")
            commands.append((cube, move))
        for move in filler_path:
            if not self.sim.move(filler, int(move)):
                raise RuntimeError("filler path became illegal")
            commands.append((filler, int(move)))
        return commands

    def fill(self, time_limit=600, log=None):
        """Fill as many holes as possible. Returns the list of added commands."""
        deadline = time.time() + time_limit
        added = []
        progress = True
        while progress and time.time() < deadline:
            progress = False
            for hole in self.free_holes():
                if time.time() > deadline:
                    break
                chain = self.find_chain(hole)
                if chain is None:
                    continue
                added += self.apply(*chain)
                progress = True
                if log:
                    correct = sum(self.is_correct(c) for c in range(self.n))
                    log(f"  hole filled: chain of {len(chain[0])} shifts + {len(chain[2])} filler moves "
                        f"-> {correct}/{self.n} correct, +{len(added)} commands")
        return added


def fill_holes(init_pos, init_types, tgt, tgt_types, commands, time_limit=600, log=None):
    """Replay `commands`, then fill holes with vacancy chains. Returns the extended command list."""
    sim = FastCubes(init_pos, frame_points=tgt)
    for c, m in commands:
        if not sim.move(c, m):
            raise RuntimeError("input plan contains an illegal move")
    goal_type_at = {sim.cell(p): int(t) for p, t in zip(tgt, tgt_types)}
    filler = HoleFiller(sim, init_types, goal_type_at)
    return list(commands) + filler.fill(time_limit=time_limit, log=log)
