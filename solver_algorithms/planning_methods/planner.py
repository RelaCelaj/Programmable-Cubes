"""
Path planning solver for the Programmable Cubes problem.

Idea
----
Instead of searching over random move lists, every cube that is not yet in a
correct place is sent along the *shortest legal path* (BFS on the fast
simulator) to a free target cell of its own type. Target cells are filled from
the inside of the target shape outwards, so that no target cell gets enclosed
before it is filled.

The same planner can run in two directions:

* forward : initial configuration -> target shape
* reverse : target shape -> initial configuration, then the move list is
            played backwards with every move replaced by its inverse
            (every pivot can be undone by the opposite rotation, move ^ 1)

Both directions are tried with several random tie-breaks and the shortest
complete solution is kept. Every result is verified with the official
simulator before it is returned.
"""
import time
from collections import deque

import numpy as np

from solver_algorithms.planning_methods.fast_cubes import FastCubes, can_be_entered

FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
POCKET = 5  # an empty cell with this many occupied faces can no longer be entered
ENTER_RADIUS = 4  # placing a cube can only change enterability of cells this close


def _shift(cell, f):
    return (cell[0] + f[0], cell[1] + f[1], cell[2] + f[2])


def goal_depths(goal_cells):
    """Depth of every goal cell: 1 on the outer surface of the goal shape, growing inwards."""
    cells = set(goal_cells)
    pts = np.array(list(cells))
    lo, hi = pts.min(axis=0) - 1, pts.max(axis=0) + 1

    def inside(p):
        return all(lo[i] <= p[i] <= hi[i] for i in range(3))

    start = tuple(lo)
    outside = {start}
    queue = deque([start])
    while queue:
        p = queue.popleft()
        for f in FACES:
            q = (p[0] + f[0], p[1] + f[1], p[2] + f[2])
            if inside(q) and q not in cells and q not in outside:
                outside.add(q)
                queue.append(q)

    depth = {}
    queue = deque()
    for p in cells:
        if any((p[0] + f[0], p[1] + f[1], p[2] + f[2]) in outside for f in FACES):
            depth[p] = 1
            queue.append(p)
    while queue:
        p = queue.popleft()
        for f in FACES:
            q = (p[0] + f[0], p[1] + f[1], p[2] + f[2])
            if q in cells and q not in depth:
                depth[q] = depth[p] + 1
                queue.append(q)
    for p in cells:  # cells only reachable through enclosed voids
        depth.setdefault(p, max(depth.values(), default=1) + 1)
    return depth


def plan(start_pos, start_types, goal_pos, goal_types, seed=0, window=0.3, noise=1.0,
         max_states=200000, max_kicks=200, kick_radius=3, time_limit=None, prefix=None,
         seal_check=True, log=None):
    """
    Move the cubes of `start_pos` onto `goal_pos` (matching types).

    If `prefix` is given, those commands are applied first and planning
    continues from the resulting state (used by the LNS improvement step).

    Returns (commands, sim, history) where commands is a list of (cube, move)
    with cube IDs indexing start_pos, sim is the final FastCubes state and
    history is a list of (number of commands, number of correct cubes).
    """
    rng = np.random.default_rng(seed)
    start_types = np.asarray(start_types)
    goal_types = np.asarray(goal_types)
    sim = FastCubes(start_pos, frame_points=goal_pos)
    for c, m in prefix or []:
        sim.move(c, m)
    n = len(start_pos)
    shape = sim.grid.shape
    deadline = None if time_limit is None else time.time() + time_limit

    goal_cells = [tuple(int(v) for v in np.asarray(p) - sim.origin) for p in goal_pos]
    goal_type_at = {cell: int(t) for cell, t in zip(goal_cells, goal_types)}
    depth = goal_depths(goal_cells)
    # Cells that will end up surrounded by many other goal cells are filled first,
    # otherwise they can turn into pockets that no cube can pivot into any more.
    goal_set = set(goal_cells)
    enclosure = {cell: sum(_shift(cell, f) in goal_set for f in FACES) for cell in goal_cells}
    rank_key = {cell: -(depth[cell] + enclosure[cell]) + noise * rng.random() for cell in goal_cells}
    ranked = sorted(goal_cells, key=rank_key.get)
    rank = {cell: i for i, cell in enumerate(ranked)}
    types_present = sorted(set(int(t) for t in start_types))
    non_goal = np.ones(shape, dtype=np.uint8)
    for cell in goal_cells:
        non_goal[cell] = 0

    def cell_of(c):
        return tuple(int(v) for v in sim.pos[c])

    def is_correct(c):
        return goal_type_at.get(cell_of(c)) == int(start_types[c])

    correct = np.array([is_correct(c) for c in range(n)])
    commands = list(prefix or [])
    history = [(len(commands), int(correct.sum()))]

    def timed_out():
        return deadline is not None and time.time() > deadline

    def free_goals():
        taken = {cell_of(c) for c in range(n) if correct[c]}
        return sorted((cell for cell in goal_cells if cell not in taken), key=rank.get)

    def move_along(c, path):
        sim.follow(c, path)
        commands.extend((c, int(m)) for m in path)
        correct[c] = is_correct(c)
        history.append((len(commands), int(correct.sum())))

    def occupied_faces(cell):
        return sum(sim.grid[_shift(cell, f)] >= 0 for f in FACES)

    def creates_pocket(cell):
        """Would filling `cell` seal an empty neighbouring goal cell into a pocket?"""
        for f in FACES:
            h = _shift(cell, f)
            if h in goal_set and sim.grid[h] < 0 and occupied_faces(h) + 1 >= POCKET:
                return True
        return False

    def placement_pass(frac, safe):
        """Send every wrong cube along its shortest path to an allowed free goal of its type."""
        free = free_goals()
        allowed = free[:max(1, int(len(free) * frac))]
        masks = {t: np.zeros(shape, dtype=np.uint8) for t in types_present}
        allowed_by_type = {t: [] for t in types_present}
        for cell in allowed:
            t = goal_type_at[cell]
            if t in masks and not (safe and creates_pocket(cell)):
                masks[t][cell] = 1
                allowed_by_type[t].append(cell)

        def refresh_safety(cell):
            # Filling `cell` may make cells two steps away unsafe.
            for f in FACES:
                h = _shift(cell, f)
                for g in (_shift(h, f2) for f2 in FACES):
                    t = goal_type_at.get(g)
                    if t in masks and masks[t][g] and creates_pocket(g):
                        masks[t][g] = 0

        def order_key(c):
            here = cell_of(c)
            blocker = 0 if here in goal_type_at else 1
            options = allowed_by_type[int(start_types[c])]
            if not options:
                return (2, 0.0)
            d = np.abs(np.array(options) - np.array(here)).sum(axis=1).min()
            return (blocker, d + noise * 3 * rng.random())

        free_mask = np.zeros(shape, dtype=bool)
        for cell in free:
            free_mask[cell] = True

        def try_safe_placement(c, path):
            """Apply the path only if no free goal gets cut off from the outside space."""
            token = sim.outside_space()
            reachable_before = int((free_mask & (sim.stamp == token)).sum())
            state = sim.snapshot()
            sim.follow(c, path)
            g = cell_of(c)
            was_reachable = int(sim.stamp[g] == token)
            free_mask[g] = False
            token = sim.outside_space()
            reachable_after = int((free_mask & (sim.stamp == token)).sum())
            # Every nearby empty free goal that could be entered before must still be enterable.
            before_grid = state[0]
            lo = np.maximum(np.array(g) - ENTER_RADIUS, 0)
            hi = np.minimum(np.array(g) + ENTER_RADIUS + 1, shape)
            sealed = False
            nearby = np.argwhere(free_mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) + lo if seal_check else []
            for h in nearby:
                hx, hy, hz = int(h[0]), int(h[1]), int(h[2])
                if sim.grid[hx, hy, hz] >= 0:
                    continue
                if can_be_entered(before_grid, hx, hy, hz) and not can_be_entered(sim.grid, hx, hy, hz):
                    sealed = True
                    break
            if reachable_after >= reachable_before - was_reachable and not sealed:
                return True, g
            sim.restore(state)
            free_mask[g] = True
            return False, g

        progress = False
        for c in sorted((c for c in range(n) if not correct[c]), key=order_key):
            t = int(start_types[c])
            for _ in range(8):
                if correct[c] or not masks[t].any():
                    break
                path = sim.path_to(c, masks[t], max_states=max_states)
                if path is None:
                    break
                if safe:
                    ok, g = try_safe_placement(c, path)
                    if not ok:
                        masks[t][g] = 0  # that goal would seal others: skip it for now
                        continue
                    commands.extend((c, int(m)) for m in path)
                    correct[c] = is_correct(c)
                    history.append((len(commands), int(correct.sum())))
                else:
                    move_along(c, path)
                g = cell_of(c)
                masks[t][g] = 0
                free_mask[g] = False
                if safe:
                    refresh_safety(g)
                progress = True
                break
            if timed_out():
                break
        return progress

    def place_all(frac):
        """Repeat placement passes, widening the window whenever nothing fits.
        Unsafe placements (that create pockets) are only allowed as a last resort."""
        safe = True
        while not correct.all() and not timed_out():
            if placement_pass(frac, safe):
                safe = True
                continue
            if frac < 1.0:
                frac = min(1.0, frac * 2)
            elif safe:
                safe = False
            else:
                break
        return frac

    def kick_candidates():
        """Small helper moves that may unblock the remaining cubes."""
        free = free_goals()
        if not free:
            return []
        free_arr = np.array(free)
        kicks = []
        for c in range(n):
            here = np.array(cell_of(c))
            near = np.abs(free_arr - here).sum(axis=1) <= kick_radius
            if correct[c] and not near.any():
                continue
            if not sim.can_leave(c):
                continue
            if correct[c]:
                # Relay: a correct cube moves into a hole of its own type and leaves
                # its old cell free for a wrong cube that cannot reach the hole itself.
                t = int(start_types[c])
                relay = np.zeros(shape, dtype=np.uint8)
                for g in free:
                    if goal_type_at[g] == t:
                        relay[g] = 1
                if relay.any():
                    kicks.append((c, relay))
            # Park the cube on a non-goal cell next to the holes it should help with.
            mask = np.zeros(shape, dtype=np.uint8)
            targets = free_arr if not correct[c] else free_arr[near]
            for g in targets:
                lo = np.maximum(g - kick_radius, 0)
                hi = np.minimum(g + kick_radius + 1, shape)
                mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 1
            mask &= non_goal
            mask[tuple(here)] = 0
            kicks.append((c, mask))
            # Or simply step aside to the nearest non-goal cell.
            kicks.append((c, non_goal.copy()))
        rng.shuffle(kicks)
        return kicks

    def chain_fill(hole, depth, fanout, trail):
        """
        Fill `hole` with an ejection chain: either a wrong cube of the right type
        reaches it directly, or a correct cube of that type next to the hole
        moves in and the cell it leaves is filled recursively.
        `trail` collects (cube, old cell, number of moves) so the chain can be undone.
        """
        t = goal_type_at[hole]
        target = np.zeros(shape, dtype=np.uint8)
        target[hole] = 1
        hole_arr = np.array(hole)

        wrong = [c for c in range(n) if not correct[c] and int(start_types[c]) == t]
        wrong.sort(key=lambda c: np.abs(sim.pos[c] - hole_arr).sum())
        for c in wrong[:fanout]:
            path = sim.path_to(c, target, max_states=max_states)
            if path is not None:
                trail.append((c, cell_of(c), len(path)))
                sim.follow(c, path)
                commands.extend((c, int(m)) for m in path)
                return True
        if depth == 0:
            return False

        helpers = [c for c in range(n) if correct[c] and int(start_types[c]) == t
                   and np.abs(sim.pos[c] - hole_arr).sum() <= 3]
        helpers.sort(key=lambda c: np.abs(sim.pos[c] - hole_arr).sum())
        for c in helpers[:fanout]:
            path = sim.path_to(c, target, max_states=2000)
            if path is None:
                continue
            old = cell_of(c)
            trail.append((c, old, len(path)))
            sim.follow(c, path)
            commands.extend((c, int(m)) for m in path)
            if chain_fill(old, depth - 1, fanout, trail):
                return True
            # undo this link of the chain
            trail.pop()
            del commands[len(commands) - len(path):]
            sim.teleport(c, old)
        return False

    def fill_holes_with_chains(depth=3, fanout=4):
        progress = False
        for hole in free_goals():
            if sim.grid[hole] >= 0 or timed_out():
                continue
            trail = []
            if chain_fill(hole, depth, fanout, trail):
                for c, _, _ in trail:
                    correct[c] = is_correct(c)
                history.append((len(commands), int(correct.sum())))
                progress = True
        return progress

    frac = place_all(window)
    while not correct.all() and not timed_out():
        if not fill_holes_with_chains():
            break
        place_all(1.0)
        if log:
            log(f"  chains: {int(correct.sum())}/{n} correct, {len(commands)} commands")
    kicks_used = 0
    while not correct.all() and kicks_used < max_kicks and not timed_out():
        before = int(correct.sum())
        improved = False
        for c, mask in kick_candidates():
            if timed_out() or kicks_used >= max_kicks:
                break
            path = sim.path_to(c, mask, max_states=max_states)
            if path is None or len(path) == 0:
                continue
            kicks_used += 1
            saved = (sim.grid.copy(), sim.pos.copy(), correct.copy(), len(commands), len(history))
            move_along(c, path)
            place_all(1.0)
            if int(correct.sum()) > before:
                improved = True
                break
            sim.grid[...], sim.pos[...], correct[...] = saved[0], saved[1], saved[2]
            del commands[saved[3]:], history[saved[4]:]
        if log:
            log(f"  kicks {kicks_used}: {int(correct.sum())}/{n} correct, {len(commands)} commands")
        if not improved:
            break
    return commands, sim, history


def reverse_to_forward(commands, sim, init_pos, init_types, target_types):
    """
    Turn a reverse plan (target -> initial) into forward commands (initial -> target).

    After the reverse plan every target-indexed cube k sits on an initial
    position; that position tells which initial cube ID it corresponds to.
    """
    index = {tuple(int(v) for v in p): i for i, p in enumerate(np.asarray(init_pos))}
    final = sim.positions()
    mapping = {}
    for k, p in enumerate(final):
        i = index.get(tuple(int(v) for v in p))
        if i is None or int(init_types[i]) != int(target_types[k]):
            return None
        mapping[k] = i
    return [(mapping[k], m ^ 1) for k, m in reversed(commands)]


def best_prefix(history, n, max_cmds):
    """Length of the command prefix with the best official score (used for incomplete plans)."""
    best_len, best_score = 0, -1e9
    for length, correct in history:
        if length > max_cmds:
            break
        score = 0.9 * correct / n - 0.1 * length / max_cmds
        if score > best_score:
            best_score, best_len = score, length
    return best_len


def to_chromosome(commands):
    return np.array([v for c, m in commands for v in (int(c), int(m))] + [-1], dtype=np.int64)


def block_starts(commands):
    """Indices where a new cube starts moving (natural cut points of a plan)."""
    return [i for i in range(1, len(commands)) if commands[i][0] != commands[i - 1][0]]


def solve(udp, init_pos, minutes=5.0, seed=0, directions=("forward", "reverse"),
          multistart_share=0.4, initial=None, log=print):
    """
    1. Multi-start: run the planner many times with different random
       tie-breaks and settings, in both directions.
    2. LNS: repeatedly keep a random prefix of the best plan and re-plan the
       rest with a new random seed; accept shorter / better plans.
    The official fitness function decides what "better" means.
    `initial` (a command list, e.g. the best solution of an earlier run) is
    used as the starting best solution.
    """
    setup = udp.setup
    init_types = udp.initial_cube_types
    tgt, tgt_types = udp.target_cube_positions, udp.target_cube_types
    n, max_cmds = len(init_pos), setup["max_cmds"]
    rng = np.random.default_rng(seed)
    start = time.time()
    deadline = start + minutes * 60
    multistart_end = start + minutes * 60 * multistart_share

    best = {"fitness": 0.0, "commands": [], "run": None}
    trace = []
    if initial:
        best = {"fitness": udp.fitness(to_chromosome(initial))[0], "commands": list(initial),
                "run": {"direction": "resumed"}}
        trace.append((0.0, best["fitness"]))
        log(f"  resumed from saved solution: fitness {best['fitness']:.5f}, {len(initial)} commands")
    runs = 0
    while time.time() < multistart_end or not best["commands"]:
        if time.time() > deadline:
            break
        run_seed = int(rng.integers(1 << 30))
        direction = directions[runs % len(directions)]
        params = dict(window=float(rng.choice([0.15, 0.3, 0.5])),
                      noise=float(rng.choice([0.5, 1.0, 2.0])),
                      seal_check=bool(rng.random() < 0.5),
                      time_limit=max(1.0, min(deadline, multistart_end) - time.time()))
        runs += 1
        if direction == "forward":
            commands, _, history = plan(init_pos, init_types, tgt, tgt_types, seed=run_seed, **params)
            commands = commands[:best_prefix(history, n, max_cmds)]
        else:
            commands, sim, history = plan(tgt, tgt_types, init_pos, init_types, seed=run_seed, **params)
            if history[-1][1] != n:
                continue
            commands = reverse_to_forward(commands, sim, init_pos, init_types, tgt_types)
            if commands is None:
                continue
        if not commands or len(commands) > max_cmds:
            continue
        fitness = udp.fitness(to_chromosome(commands))[0]
        if fitness < best["fitness"]:
            best = {"fitness": fitness, "commands": commands,
                    "run": dict(direction=direction, seed=run_seed, **params)}
            trace.append((time.time() - start, fitness))
            log(f"  run {runs:4d} ({direction}): fitness {fitness:.5f}, {len(commands)} commands")

    # LNS: keep a prefix, re-plan the suffix.
    lns_steps = 0
    while time.time() < deadline and best["commands"]:
        lns_steps += 1
        cuts = block_starts(best["commands"])
        if not cuts:
            break
        cut = cuts[int(rng.integers(len(cuts)))]
        prefix = best["commands"][:cut]
        commands, _, history = plan(init_pos, init_types, tgt, tgt_types,
                                    seed=int(rng.integers(1 << 30)), prefix=prefix,
                                    window=float(rng.choice([0.15, 0.3, 0.5, 1.0])),
                                    noise=float(rng.choice([0.5, 1.0, 2.0])),
                                    seal_check=bool(rng.random() < 0.5),
                                    time_limit=max(1.0, deadline - time.time()))
        commands = commands[:best_prefix(history, n, max_cmds)]
        if not commands or len(commands) > max_cmds:
            continue
        fitness = udp.fitness(to_chromosome(commands))[0]
        if fitness < best["fitness"]:
            best = {"fitness": fitness, "commands": commands,
                    "run": dict(best["run"] or {}, lns_steps=lns_steps)}
            trace.append((time.time() - start, fitness))
            log(f"  LNS {lns_steps:4d} (cut {cut}): fitness {fitness:.5f}, {len(commands)} commands")
    best["runs"] = runs
    best["lns_steps"] = lns_steps
    best["trace"] = trace
    return best
