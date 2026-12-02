"""
Fast cube simulator for path planning.

Implements exactly the same pivot rules as the official ESA simulator
(src/programmable_cubes_UDP.py + src/CubeMoveset.py), but stores the ensemble
in a dense 3D occupancy grid so that a move check is a handful of array
lookups. All hot loops are compiled with Numba.

Key observation used by the planner: the official connectivity rule
("removing the cube must not split the ensemble") only depends on the *other*
cubes. While one cube travels along a path, the other cubes do not move, so
the rule has to be checked once per cube, not once per step.
"""
import numpy as np
from numba import njit

from src.CubeMoveset import (
    diffs_to_surrounding,
    displacements,
    move_pattern_mapping,
    move_patterns_empty,
    move_patterns_occupied,
)


def _padded(patterns, width):
    table = np.full((len(patterns), width), -1, dtype=np.int64)
    lengths = np.zeros(len(patterns), dtype=np.int64)
    for i, cells in enumerate(patterns):
        table[i, :len(cells)] = cells
        lengths[i] = len(cells)
    return table, lengths


OCC_PAT, OCC_LEN = _padded(move_patterns_occupied, 2)
EMP_PAT, EMP_LEN = _padded(move_patterns_empty, 6)
DIRECTION_PATTERNS = np.array([list(m) for m in move_pattern_mapping], dtype=np.int64)  # (2, 8)
DISP = np.array(displacements, dtype=np.int64)  # (48, 3): axis * 16 + pattern
SURR = np.array(diffs_to_surrounding, dtype=np.int64)  # (3, 24, 3)
FACES = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)

PADDING = 6  # free cells around the bounding box of all initial and target cubes


@njit(cache=True)
def pivot_destination(grid, x, y, z, move):
    """Destination of pivoting the cube at (x, y, z) with `move`, or ok=False if blocked."""
    axis = move // 2
    direction = move % 2
    for k in range(8):
        p = DIRECTION_PATTERNS[direction, k]
        ok = True
        for j in range(OCC_LEN[p]):
            s = OCC_PAT[p, j]
            if grid[x + SURR[axis, s, 0], y + SURR[axis, s, 1], z + SURR[axis, s, 2]] < 0:
                ok = False
                break
        if not ok:
            continue
        for j in range(EMP_LEN[p]):
            s = EMP_PAT[p, j]
            if grid[x + SURR[axis, s, 0], y + SURR[axis, s, 1], z + SURR[axis, s, 2]] >= 0:
                ok = False
                break
        if ok:
            d = axis * 16 + p
            return True, x + DISP[d, 0], y + DISP[d, 1], z + DISP[d, 2]
    return False, x, y, z


@njit(cache=True)
def stays_connected(grid, stamp, token, x, y, z, queue):
    """True if the ensemble stays connected when the cube at (x, y, z) is removed."""
    neighbours = 0
    for f in range(6):
        if grid[x + FACES[f, 0], y + FACES[f, 1], z + FACES[f, 2]] >= 0:
            neighbours += 1
    if neighbours <= 1:
        return True

    stamp[x, y, z] = token
    head, tail, found = 0, 0, 0
    for f in range(6):
        nx, ny, nz = x + FACES[f, 0], y + FACES[f, 1], z + FACES[f, 2]
        if grid[nx, ny, nz] >= 0:
            stamp[nx, ny, nz] = token
            queue[tail, 0], queue[tail, 1], queue[tail, 2] = nx, ny, nz
            tail += 1
            found = 1
            break
    while head < tail:
        cx, cy, cz = queue[head, 0], queue[head, 1], queue[head, 2]
        head += 1
        for f in range(6):
            nx, ny, nz = cx + FACES[f, 0], cy + FACES[f, 1], cz + FACES[f, 2]
            if grid[nx, ny, nz] < 0 or stamp[nx, ny, nz] == token:
                continue
            stamp[nx, ny, nz] = token
            queue[tail, 0], queue[tail, 1], queue[tail, 2] = nx, ny, nz
            tail += 1
            if abs(nx - x) + abs(ny - y) + abs(nz - z) == 1:
                found += 1
                if found == neighbours:
                    return True
    return False


@njit(cache=True)
def shortest_path(grid, goal, stamp, token, sx, sy, sz, max_states, lo, hi):
    """
    BFS over the positions of one cube (which must already be removed from `grid`).

    Returns the move list to the closest cell with goal[...] == 1, or an empty
    array with found=False. Positions are kept inside [lo, hi] on every axis.
    """
    qx = np.empty(max_states, dtype=np.int64)
    qy = np.empty(max_states, dtype=np.int64)
    qz = np.empty(max_states, dtype=np.int64)
    parent = np.empty(max_states, dtype=np.int64)
    via = np.empty(max_states, dtype=np.int64)
    qx[0], qy[0], qz[0], parent[0], via[0] = sx, sy, sz, -1, -1
    stamp[sx, sy, sz] = token
    head, tail = 0, 1
    while head < tail:
        x, y, z = qx[head], qy[head], qz[head]
        for move in range(6):
            ok, nx, ny, nz = pivot_destination(grid, x, y, z, move)
            if not ok:
                continue
            if nx < lo or ny < lo or nz < lo or nx > hi[0] or ny > hi[1] or nz > hi[2]:
                continue
            if stamp[nx, ny, nz] == token:
                continue
            stamp[nx, ny, nz] = token
            qx[tail], qy[tail], qz[tail], parent[tail], via[tail] = nx, ny, nz, head, move
            if goal[nx, ny, nz] == 1:
                length = 0
                i = tail
                while parent[i] >= 0:
                    length += 1
                    i = parent[i]
                path = np.empty(length, dtype=np.int64)
                i = tail
                for k in range(length - 1, -1, -1):
                    path[k] = via[i]
                    i = parent[i]
                return True, path
            tail += 1
            if tail >= max_states:
                return False, np.empty(0, dtype=np.int64)
        head += 1
    return False, np.empty(0, dtype=np.int64)


@njit(cache=True)
def bfs_distances(grid, stamp, token, sx, sy, sz, max_states, lo, hi, dist):
    """
    BFS over the positions of one cube (already removed from `grid`): writes into `dist`
    the number of pivots needed to reach every reachable cell (dist must be -1 elsewhere).
    """
    qx = np.empty(max_states, dtype=np.int64)
    qy = np.empty(max_states, dtype=np.int64)
    qz = np.empty(max_states, dtype=np.int64)
    qx[0], qy[0], qz[0] = sx, sy, sz
    stamp[sx, sy, sz] = token
    dist[sx, sy, sz] = 0
    head, tail = 0, 1
    while head < tail:
        x, y, z = qx[head], qy[head], qz[head]
        head += 1
        for move in range(6):
            ok, nx, ny, nz = pivot_destination(grid, x, y, z, move)
            if not ok:
                continue
            if nx < lo or ny < lo or nz < lo or nx > hi[0] or ny > hi[1] or nz > hi[2]:
                continue
            if stamp[nx, ny, nz] == token:
                continue
            stamp[nx, ny, nz] = token
            dist[nx, ny, nz] = dist[x, y, z] + 1
            if tail >= max_states:
                return tail
            qx[tail], qy[tail], qz[tail] = nx, ny, nz
            tail += 1
    return tail


@njit(cache=True)
def can_be_entered(grid, hx, hy, hz):
    """
    True if some cube standing next to the empty cell (hx, hy, hz) could pivot into it
    with the official rules. A target cell that fails this test can never be filled.
    """
    for k in range(48):
        px, py, pz = hx - DISP[k, 0], hy - DISP[k, 1], hz - DISP[k, 2]
        for move in range(6):
            ok, nx, ny, nz = pivot_destination(grid, px, py, pz, move)
            if ok and nx == hx and ny == hy and nz == hz:
                return True
    return False


@njit(cache=True)
def flood_empty(grid, stamp, token, queue):
    """Mark (stamp == token) every empty cell reachable from the grid corner through empty cells."""
    sx, sy, sz = grid.shape
    stamp[0, 0, 0] = token
    queue[0, 0], queue[0, 1], queue[0, 2] = 0, 0, 0
    head, tail = 0, 1
    while head < tail:
        x, y, z = queue[head, 0], queue[head, 1], queue[head, 2]
        head += 1
        for f in range(6):
            nx, ny, nz = x + FACES[f, 0], y + FACES[f, 1], z + FACES[f, 2]
            if nx < 0 or ny < 0 or nz < 0 or nx >= sx or ny >= sy or nz >= sz:
                continue
            if grid[nx, ny, nz] >= 0 or stamp[nx, ny, nz] == token:
                continue
            stamp[nx, ny, nz] = token
            queue[tail, 0], queue[tail, 1], queue[tail, 2] = nx, ny, nz
            tail += 1


class FastCubes:
    """Cube ensemble on a dense grid. Cube IDs are indices into the initial position list."""

    def __init__(self, positions, frame_points=None):
        positions = np.asarray(positions, dtype=np.int64)
        frame = positions if frame_points is None else np.vstack([positions, frame_points])
        self.origin = frame.min(axis=0) - PADDING
        size = frame.max(axis=0) - frame.min(axis=0) + 2 * PADDING + 1
        self.grid = np.full(tuple(size), -1, dtype=np.int64)
        self.stamp = np.zeros(tuple(size), dtype=np.int64)
        self.token = 0
        self.lo = 3
        self.hi = size - 4
        self.pos = positions - self.origin
        self.queue = np.empty((len(positions) + 1, 3), dtype=np.int64)
        self.space_queue = np.empty((self.grid.size, 3), dtype=np.int64)
        for i, (x, y, z) in enumerate(self.pos):
            self.grid[x, y, z] = i

    def _next_token(self):
        self.token += 1
        return self.token

    def can_leave(self, cube):
        """Official connectivity rule: the other cubes stay connected without this cube."""
        x, y, z = self.pos[cube]
        return stays_connected(self.grid, self.stamp, self._next_token(), x, y, z, self.queue)

    def move(self, cube, move):
        """Apply one pivot with the official rules. Returns True if the cube moved."""
        if not self.can_leave(cube):
            return False
        x, y, z = self.pos[cube]
        ok, nx, ny, nz = pivot_destination(self.grid, x, y, z, move)
        if not ok:
            return False
        self.grid[x, y, z] = -1
        self.grid[nx, ny, nz] = cube
        self.pos[cube] = (nx, ny, nz)
        return True

    def path_to(self, cube, goal, max_states=200000):
        """Shortest move list that brings `cube` to any cell with goal == 1 (None if impossible)."""
        if not self.can_leave(cube):
            return None
        x, y, z = self.pos[cube]
        self.grid[x, y, z] = -1
        found, path = shortest_path(self.grid, goal, self.stamp, self._next_token(),
                                    x, y, z, max_states, self.lo, self.hi)
        self.grid[x, y, z] = cube
        return path if found else None

    def distances_from(self, cube, max_states=200000):
        """Pivot distance from `cube` to every cell it can reach (-1 = unreachable), or None."""
        if not self.can_leave(cube):
            return None
        x, y, z = self.pos[cube]
        dist = np.full(self.grid.shape, -1, dtype=np.int64)
        self.grid[x, y, z] = -1
        bfs_distances(self.grid, self.stamp, self._next_token(), x, y, z, max_states, self.lo, self.hi, dist)
        self.grid[x, y, z] = cube
        return dist

    def outside_space(self):
        """Token t such that (self.stamp == t) marks empty cells connected to the outside."""
        token = self._next_token()
        flood_empty(self.grid, self.stamp, token, self.space_queue)
        return token

    def teleport(self, cube, cell):
        """Put a cube back on a cell without rules (only used to undo trial moves)."""
        x, y, z = self.pos[cube]
        self.grid[x, y, z] = -1
        self.grid[cell] = cube
        self.pos[cube] = cell

    def snapshot(self):
        return self.grid.copy(), self.pos.copy()

    def restore(self, state):
        self.grid[...], self.pos[...] = state

    def follow(self, cube, path):
        """Apply a path returned by path_to (moves are re-checked with the official rules)."""
        for m in path:
            if not self.move(cube, int(m)):
                raise RuntimeError(f"planned move {m} of cube {cube} is not legal")

    def positions(self):
        """Cube positions in the original (problem) coordinates."""
        return self.pos + self.origin

    def cell(self, point):
        """Grid index of a point given in problem coordinates."""
        return tuple(np.asarray(point, dtype=np.int64) - self.origin)
