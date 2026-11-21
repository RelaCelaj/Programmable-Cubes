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
import heapq
import time
from collections import deque

import numpy as np

from solver_algorithms.planning_methods.fast_cubes import DISP, FastCubes, pivot_destination, stays_connected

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

    # --- Sliding-puzzle routing for holes whose hole cannot move -------------------
    #
    # A hole of a rare cube type is surrounded by type-0 cubes, so no vacancy chain
    # can move it. Instead, the right cube is routed to the hole:
    #   1. a correct type-0 cube on the surface near the hole steps outside ("door"),
    #   2. the wrong cube of the hole's type enters through the door,
    #   3. a best-first search over states (cube position, blank position) moves
    #      type-0 cubes one pivot at a time so the blank is always in front of the
    #      cube, until the cube pivots into its hole,
    #   4. the blank left behind is sent back to the surface with a vacancy chain and
    #      the parked type-0 cube fills it again.
    # Type-0 cubes only move between type-0 target cells, so they stay correct.
    # If any step fails, every moved cube is put back.

    def non_goal_mask(self):
        """1 on every cell that is not a target cell (computed once)."""
        if not hasattr(self, "_non_goal"):
            self._non_goal = np.ones(self.sim.grid.shape, dtype=np.uint8)
            for g in self.goal_type_at:
                self._non_goal[g] = 0
        return self._non_goal

    def _connected_without(self, grid, cell):
        return stays_connected(grid, self.sim.stamp, self.sim._next_token(),
                               cell[0], cell[1], cell[2], self.sim.queue)

    def _route_cube(self, cube, hole, door, region, max_expansions, temp_cells=frozenset(), goal_blank=None):
        """
        Best-first search: `cube` stands on `door`, the only empty cell of the region is
        `hole` (its target). Returns a list of actions or None.
        Actions: ("blank", cell, move) moves the type-0 cube on `cell` into the blank,
                 ("cube", move) moves the routed cube into the blank.
        `temp_cells` may be crossed by type-0 cubes although they are not type-0 targets;
        `goal_blank`, if given, is where the blank has to be at the end (that cell ends empty).
        """
        grid = self.sim.grid
        placeholder = self.n  # an occupied cell whose cube does not matter (a type-0 cube)

        def set_state(wc, bc):
            saved = {c: int(grid[c]) for c in {hole, door, wc, bc}}
            for c in (hole, door):
                grid[c] = placeholder
            grid[wc] = cube
            grid[bc] = -1
            return saved

        def restore(saved):
            for c, v in saved.items():
                grid[c] = v

        def score(wc, bc):
            return 3 * sum(abs(a - b) for a, b in zip(wc, hole)) + sum(abs(a - b) for a, b in zip(bc, wc))

        start = (door, hole)
        parent = {start: None}
        heap = [(score(*start), 0, start)]
        counter = 0
        while heap and counter < max_expansions:
            _, _, (wc, bc) = heapq.heappop(heap)
            counter += 1
            saved = set_state(wc, bc)
            try:
                successors = []
                # the routed cube pivots into the blank
                if self._connected_without(grid, wc):
                    for move in range(6):
                        ok, x, y, z = pivot_destination(grid, wc[0], wc[1], wc[2], move)
                        if ok and (x, y, z) == bc:
                            successors.append(((bc, wc), ("cube", move)))
                            break
                # a type-0 cube next to the blank pivots into it
                for off in ENTRY_OFFSETS:
                    p = (bc[0] + off[0], bc[1] + off[1], bc[2] + off[2])
                    if p not in region or p == wc:
                        continue
                    if bc != hole and bc not in temp_cells and self.goal_type_at.get(bc) != 0:
                        continue
                    if not self._connected_without(grid, p):
                        continue
                    for move in range(6):
                        ok, x, y, z = pivot_destination(grid, p[0], p[1], p[2], move)
                        if ok and (x, y, z) == bc:
                            successors.append(((wc, p), ("blank", p, move)))
                            break
            finally:
                restore(saved)
            for state, action in successors:
                if state in parent:
                    continue
                parent[state] = ((wc, bc), action)
                if state[0] == hole and (goal_blank is None or state[1] == goal_blank):
                    actions = []
                    s = state
                    while parent[s] is not None:
                        prev, act = parent[s]
                        actions.append(act)
                        s = prev
                    return actions[::-1]
                counter_tie = len(parent)
                heapq.heappush(heap, (score(*state), counter_tie, state))
        return None

    def _undo_moves(self, original):
        """Put every moved cube back on its original cell."""
        for c in original:
            self.sim.grid[tuple(int(v) for v in self.sim.pos[c])] = -1
        for c, cell in original.items():
            self.sim.grid[cell] = c
            self.sim.pos[c] = cell

    def fill_by_routing(self, hole, radius=4, max_doors=40, max_door_distance=14, max_expansions=60000):
        """Route a wrong cube of the hole's type into the hole. Returns added commands or None."""
        t = self.goal_type_at[hole]
        sim, grid = self.sim, self.sim.grid
        hole_arr = np.array(hole)
        wrong = [c for c in range(self.n) if not self.is_correct(c) and int(self.types[c]) == t
                 and sim.can_leave(c)]
        self.failures = getattr(self, "failures", {})
        def fail(stage):
            self.failures[stage] = self.failures.get(stage, 0) + 1
        if not wrong:
            fail("no movable cube of this type")
            return None
        wrong.sort(key=lambda c: np.abs(sim.pos[c] - hole_arr).sum())

        # Doors: correct type-0 cubes on type-0 targets close to the hole that touch empty space.
        doors = []
        for c in range(self.n):
            here = self.cell(c)
            if int(self.types[c]) != 0 or not self.is_correct(c):
                continue
            d = int(np.abs(np.array(here) - hole_arr).sum())
            if d > max_door_distance:
                continue
            neighbours = sum(grid[here[0] + f[0], here[1] + f[1], here[2] + f[2]] >= 0 for f in FACES)
            if neighbours == 6:
                continue
            # Cubes on edges and corners (few neighbours) can pivot out; cubes inside a flat face cannot.
            doors.append((neighbours, d, c))
        doors.sort()

        for _, _, door_cube in doors[:max_doors]:
            door = self.cell(door_cube)
            if not sim.can_leave(door_cube):
                continue
            original = {}
            commands = []

            def do(c, path):
                original.setdefault(c, self.cell(c))
                for m in path:
                    if not sim.move(c, int(m)):
                        return False
                    commands.append((c, int(m)))
                return True

            # 1. park the door cube on the nearest empty cell outside the target shape
            park = self.non_goal_mask()
            path = sim.path_to(door_cube, park, max_states=self.max_path_states)
            if path is None or not do(door_cube, path):
                fail("door cube cannot park")
                self._undo_moves(original)
                continue
            # 2. a wrong cube of the hole's type enters through the door
            target = np.zeros(grid.shape, dtype=np.uint8)
            target[door] = 1
            entered = False
            for w in wrong[:4]:
                path = sim.path_to(w, target, max_states=self.max_path_states)
                if path is not None and do(w, path):
                    entered = True
                    break
            if not entered:
                fail("cube cannot reach the door")
                self._undo_moves(original)
                continue
            # 3. sliding-puzzle search from the door to the hole
            lo, hi = np.minimum(np.array(door), hole_arr) - radius, np.maximum(np.array(door), hole_arr) + radius
            region = {g for g, gt in self.goal_type_at.items()
                      if gt == 0 and all(lo[i] <= g[i] <= hi[i] for i in range(3))
                      and 0 <= int(grid[g]) < self.n and int(self.types[int(grid[g])]) == 0
                      and self.goal_type_at.get(self.cell(int(grid[g]))) == 0}
            region |= {hole, door}
            actions = self._route_cube(w, hole, door, region, max_expansions)
            ok = actions is not None
            if not ok:
                fail("no sliding-puzzle route")
            if ok:
                for act in actions:
                    if act[0] == "cube":
                        ok = do(w, [act[1]])
                    else:
                        mover = int(grid[act[1]])
                        ok = 0 <= mover < self.n and do(mover, [act[2]])
                    if not ok:
                        break
            if ok and self.is_correct(w):
                # 4. send the blank left behind back to the surface; the parked cube refills it
                holes0 = [g for g in self.free_holes() if self.goal_type_at[g] == 0]
                blank = min(holes0, key=lambda g: np.abs(np.array(g) - sim.pos[w]).sum(), default=None)
                chain = self.find_chain(blank) if blank is not None else None
                if chain is not None:
                    shifts, filler, filler_path = chain
                    for c, m in shifts:
                        if not do(c, [m]):
                            ok = False
                            break
                    if ok:
                        ok = do(filler, filler_path)
                    if ok:
                        return commands
                fail("blank cannot be sent back")
            elif ok:
                fail("route did not end correct")
            self._undo_moves(original)
        return None

    def relocate_blocker(self, blocker, radius=4, max_targets=4, max_expansions=60000):
        """
        A wrong cube enclosed inside the structure on a target cell of another type is
        slid, sliding-puzzle style, into a free hole of its own type. The cell it leaves
        becomes an empty hole of the right type for another cube. Returns commands or None.
        """
        sim, grid = self.sim, self.sim.grid
        q = self.cell(blocker)
        a = int(self.types[blocker])
        q_arr = np.array(q)
        targets = sorted((g for g in self.free_holes() if self.goal_type_at[g] == a),
                         key=lambda g: np.abs(np.array(g) - q_arr).sum())[:max_targets]
        for h in targets:
            lo = np.minimum(q_arr, np.array(h)) - radius
            hi = np.maximum(q_arr, np.array(h)) + radius
            region = {g for g, gt in self.goal_type_at.items()
                      if gt == 0 and all(lo[i] <= g[i] <= hi[i] for i in range(3))
                      and 0 <= int(grid[g]) < self.n and int(self.types[int(grid[g])]) == 0
                      and self.goal_type_at.get(self.cell(int(grid[g]))) == 0}
            region |= {h, q}
            actions = self._route_cube(blocker, h, q, region, max_expansions,
                                       temp_cells=frozenset({q}), goal_blank=q)
            if actions is None:
                continue
            original, commands = {}, []
            ok = True
            for act in actions:
                mover, moves = (blocker, [act[1]]) if act[0] == "cube" else (int(grid[act[1]]), [act[2]])
                if not 0 <= mover < self.n:
                    ok = False
                    break
                original.setdefault(mover, self.cell(mover))
                for m in moves:
                    if not sim.move(mover, int(m)):
                        ok = False
                        break
                    commands.append((mover, int(m)))
                if not ok:
                    break
            if ok and self.is_correct(blocker) and grid[q] < 0:
                return commands
            self._undo_moves(original)
        return None

    def fill(self, time_limit=600, routing=True, log=None):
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
            if progress or not routing:
                continue
            # No hole can be moved any more: route the right cube to the hole instead.
            for hole in self.free_holes():
                if time.time() > deadline:
                    break
                commands = self.fill_by_routing(hole)
                if commands is None:
                    continue
                added += commands
                progress = True
                if log:
                    correct = sum(self.is_correct(c) for c in range(self.n))
                    log(f"  hole filled by routing: {len(commands)} moves "
                        f"-> {correct}/{self.n} correct, +{len(added)} commands")
                break  # the structure changed: try the cheaper chains again first
            if progress:
                continue
            # Still stuck: move enclosed wrong cubes ("blockers") into holes of their own type.
            for c in range(self.n):
                if time.time() > deadline:
                    break
                if self.is_correct(c) or self.cell(c) not in self.goal_type_at:
                    continue
                commands = self.relocate_blocker(c)
                if commands is None:
                    continue
                added += commands
                progress = True
                if log:
                    correct = sum(self.is_correct(x) for x in range(self.n))
                    log(f"  blocker {c} moved into its own hole: {len(commands)} moves "
                        f"-> {correct}/{self.n} correct, +{len(added)} commands")
                break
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
