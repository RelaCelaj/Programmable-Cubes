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
import multiprocessing
import os
import time
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from solver_algorithms.planning_methods.fast_cubes import FastCubes, can_be_entered
from solver_algorithms.planning_methods.prune import consolidate, prune, replay, reroute, retarget, retime
from solver_algorithms.planning_methods.vacancy_chains import HoleFiller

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


def growth_order(goal_cells, goal_type_at, occupied_types):
    """
    Graph distance of every goal cell from the goal cells that are already
    correctly occupied (the "roots"). Filling in this order grows sparse,
    tree-like goal shapes branch by branch, so no gap is left in the middle of
    a chain of cubes (such a gap could never be entered again).
    """
    cells = set(goal_cells)
    dist = {}
    queue = deque()
    for cell in goal_cells:
        if occupied_types.get(cell) == goal_type_at[cell]:
            dist[cell] = 0
            queue.append(cell)
    if not queue:  # no roots: start next to the existing structure
        for cell in goal_cells:
            if any(_shift(cell, f) in occupied_types for f in FACES):
                dist[cell] = 0
                queue.append(cell)
    while True:
        while queue:
            p = queue.popleft()
            for f in FACES:
                q = _shift(p, f)
                if q in cells and q not in dist:
                    dist[q] = dist[p] + 1
                    queue.append(q)
        rest = [cell for cell in goal_cells if cell not in dist]
        if not rest:
            return dist
        far = max(dist.values(), default=0) + 1
        dist[rest[0]] = far
        queue.append(rest[0])


def plan(start_pos, start_types, goal_pos, goal_types, seed=0, window=0.3, noise=1.0,
         max_states=200000, max_kicks=200, kick_radius=3, time_limit=None, prefix=None,
         seal_check=True, rank_mode="depth", neutral_kicks=0.0, shortest_first=False,
         vacancy_chains=True, vacancy_routing=False, vacancy_time=20.0, rare_priority=0.0,
         assignment=False, partner_slack=None, log=None):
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
    if rank_mode == "grow":
        occupied_types = {tuple(int(v) for v in sim.pos[c]): int(start_types[c]) for c in range(len(start_pos))}
        grow = growth_order(goal_cells, goal_type_at, occupied_types)
        rank_key = {cell: grow[cell] - 0.1 * enclosure[cell] + noise * rng.random() for cell in goal_cells}
    else:
        rank_key = {cell: -(depth[cell] + enclosure[cell]) + noise * rng.random() for cell in goal_cells}
    if rare_priority:
        # Target cells of rare cube types are filled early: if the common cubes enclose them
        # first, the rare cube can no longer pivot in at the end.
        counts = np.bincount(goal_types)
        common = counts.max()
        for cell in goal_cells:
            if counts[goal_type_at[cell]] < 0.2 * common:
                rank_key[cell] -= rare_priority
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

    # Partner targets (partner_slack is not None): a globally optimal assignment of
    # the wrong cubes to the free targets of their type (Hungarian algorithm on
    # straight-line distances). A cube goes to its partner if that costs at most
    # `partner_slack` moves more than the nearest allowed target. When a cube takes
    # another target, it swaps partners with that target's cube, so every cube keeps one.
    partner, owner = {}, {}
    if partner_slack is not None:
        taken = {cell_of(c) for c in range(n) if correct[c]}
        for t in types_present:
            cubes_t = [c for c in range(n) if not correct[c] and int(start_types[c]) == t]
            goals_t = [g for g in goal_cells if goal_type_at[g] == t and g not in taken]
            if not cubes_t or not goals_t:
                continue
            a = np.array([sim.pos[c] for c in cubes_t])
            b = np.array(goals_t)
            cost = np.abs(a[:, None, :] - b[None, :, :]).sum(axis=2)
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                partner[cubes_t[i]] = goals_t[j]
                owner[goals_t[j]] = cubes_t[i]

    def take_target(c, g):
        """Cube c now sits on target g: swap partners with the cube that had g."""
        if partner_slack is None:
            return
        old, other = partner.get(c), owner.get(g)
        if other is not None and other != c:
            if old is not None:
                partner[other], owner[old] = old, other
            else:
                partner.pop(other, None)
        partner[c], owner[g] = g, c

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

        def place(c, path):
            """Apply a found path (with the safety check in safe mode). Returns False if refused."""
            t = int(start_types[c])
            if safe:
                ok, g = try_safe_placement(c, path)
                if not ok:
                    masks[t][g] = 0  # that goal would seal others: skip it for now
                    return False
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
            return True

        progress = False
        # shortest_first: fraction of cubes placed with "shortest real path first";
        # the rest uses the safe inside-out order (0 = off, 1 = always).
        if shortest_first and correct.sum() < float(shortest_first) * n:
            # Always move the wrong cube whose real (BFS) path is the shortest right now.
            while not timed_out() and correct.sum() < float(shortest_first) * n:
                best = None
                for c in range(n):
                    t = int(start_types[c])
                    if correct[c] or not masks[t].any():
                        continue
                    path = sim.path_to(c, masks[t], max_states=max_states)
                    if path is None:
                        continue
                    if best is None or len(path) < len(best[1]) or (len(path) == len(best[1]) and rng.random() < 0.5):
                        best = (c, path)
                if best is None:
                    break
                if place(*best):
                    progress = True
            return progress

        if assignment:
            # Assign all wrong cubes to the allowed free targets at once (Hungarian
            # algorithm), minimising the total real (BFS) path length, then move them,
            # shortest assigned path first.
            pairs = []
            big = 10 ** 6
            for t in types_present:
                goals = allowed_by_type[t]
                cubes_t = [c for c in range(n) if not correct[c] and int(start_types[c]) == t]
                if not goals or not cubes_t:
                    continue
                rows_cubes, cost_rows = [], []
                for c in cubes_t:
                    dist = sim.distances_from(c, max_states=max_states)
                    if dist is None:
                        continue
                    row = np.array([dist[g] if dist[g] > 0 else big for g in goals], dtype=np.int64)
                    rows_cubes.append(c)
                    cost_rows.append(row)
                if not rows_cubes:
                    continue
                cost = np.vstack(cost_rows)
                rows, cols = linear_sum_assignment(cost)
                pairs += [(int(cost[i, j]), rows_cubes[i], goals[j]) for i, j in zip(rows, cols) if cost[i, j] < big]
            pairs.sort()
            for _, c, g in pairs:
                t = int(start_types[c])
                if correct[c] or not masks[t][g]:
                    continue
                single = np.zeros(shape, dtype=np.uint8)
                single[g] = 1
                path = sim.path_to(c, single, max_states=max_states)
                if path is None:  # the structure changed since the assignment
                    path = sim.path_to(c, masks[t], max_states=max_states)
                if path is not None and place(c, path):
                    progress = True
                if timed_out():
                    break
            return progress

        for c in sorted((c for c in range(n) if not correct[c]), key=order_key):
            t = int(start_types[c])
            for _ in range(8):
                if correct[c] or not masks[t].any():
                    break
                path = sim.path_to(c, masks[t], max_states=max_states)
                if path is None:
                    break
                g_star = partner.get(c)
                if g_star is not None and masks[t][g_star]:
                    # prefer the partner target if it costs only a few moves more
                    single = np.zeros(shape, dtype=np.uint8)
                    single[g_star] = 1
                    p2 = sim.path_to(c, single, max_states=max_states)
                    if p2 is not None and len(p2) <= len(path) + partner_slack:
                        path = p2
                if place(c, path):
                    take_target(c, cell_of(c))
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
        wrong_arr = np.array([sim.pos[c] for c in range(n) if not correct[c]])
        kicks = []  # (priority, tie-break, cube, destination mask)
        for c in range(n):
            here = np.array(cell_of(c))
            near = np.abs(free_arr - here).sum(axis=1) <= kick_radius
            # Digging: correct cubes that surround a stuck wrong cube may have to step aside.
            dig_dist = int(np.abs(wrong_arr - here).sum(axis=1).min()) if correct[c] and len(wrong_arr) else 99
            if correct[c] and not near.any() and dig_dist > 2:
                continue
            if not sim.can_leave(c):
                continue
            tie = rng.random()
            if correct[c]:
                # Relay: a correct cube moves into a hole of its own type and leaves
                # its old cell free for a wrong cube that cannot reach the hole itself.
                t = int(start_types[c])
                relay = np.zeros(shape, dtype=np.uint8)
                for g in free:
                    if goal_type_at[g] == t:
                        relay[g] = 1
                if relay.any():
                    kicks.append((1, tie, c, relay))
            # Park the cube on a non-goal cell next to the holes it should help with.
            mask = np.zeros(shape, dtype=np.uint8)
            targets = free_arr if not correct[c] else free_arr[near]
            if len(targets) == 0:
                targets = here[None, :]  # digging cube: park it close to where it was
            for g in targets:
                lo = np.maximum(g - kick_radius, 0)
                hi = np.minimum(g + kick_radius + 1, shape)
                mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 1
            mask &= non_goal
            mask[tuple(here)] = 0
            if correct[c] and dig_dist <= 2:
                kicks.append((0, dig_dist + tie, c, mask))  # dig next to a stuck cube first
            else:
                kicks.append((2, tie, c, mask))
            # Or simply step aside to the nearest non-goal cell.
            kicks.append((3, tie, c, non_goal.copy()))
        kicks.sort(key=lambda k: (k[0], k[1]))
        return [(c, mask) for _, _, c, mask in kicks]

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
    if vacancy_chains and not correct.all() and not timed_out():
        # Move holes that are enclosed deep inside the structure to the surface.
        filler = HoleFiller(sim, start_types, goal_type_at)
        budget = vacancy_time if deadline is None else max(1.0, min(vacancy_time, deadline - time.time()))
        added = filler.fill(time_limit=budget, routing=vacancy_routing)
        if added:
            commands.extend(added)
            correct[:] = [is_correct(c) for c in range(n)]
            history.append((len(commands), int(correct.sum())))
            place_all(1.0)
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
            after = int(correct.sum())
            # Neutral kicks (same number of correct cubes) are sometimes kept to escape plateaus.
            if after > before or (after == before and rng.random() < neutral_kicks):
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
    `init_pos` may also be the positions of the initial cubes after a bridge.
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


def forward_to_reverse(commands, final_pos, target_pos, init_types, target_types):
    """
    Turn a complete forward plan into a reverse plan (target -> initial).

    `final_pos` are the positions of the initial cubes after the forward plan.
    Every move is undone by its inverse (m ^ 1), so the reversed command list
    with inverted moves, written with target cube indices, is a valid reverse
    plan. Used to continue the reverse-direction LNS from a saved solution.
    """
    index = {tuple(int(v) for v in p): k for k, p in enumerate(np.asarray(target_pos))}
    mapping = {}
    for i, p in enumerate(np.asarray(final_pos)):
        k = index.get(tuple(int(v) for v in p))
        if k is None or int(init_types[i]) != int(target_types[k]):
            return None
        mapping[i] = k
    return [(mapping[c], m ^ 1) for c, m in reversed(commands)]


def bridge_reverse_plan(rev_commands, rev_sim, init_pos, init_types, tgt_types, seed=0, time_limit=None):
    """
    Make an incomplete reverse plan usable.

    The reverse plan ends in a state Y that equals the initial configuration
    except for a few cubes left elsewhere. A short forward "bridge" plan moves
    exactly those cubes from the initial configuration to Y; then
    bridge + inverted reverse plan solves the whole problem.
    """
    y_pos = rev_sim.positions()
    bridge, bridge_sim, history = plan(init_pos, init_types, y_pos, tgt_types, seed=seed,
                                       rank_mode="grow", max_kicks=3000, neutral_kicks=0.3,
                                       time_limit=time_limit)
    if history[-1][1] != len(init_pos):
        return None
    tail = reverse_to_forward(rev_commands, rev_sim, bridge_sim.positions(), init_types, tgt_types)
    return None if tail is None else bridge + tail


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


# --- Parallel search ------------------------------------------------------
# Each worker process keeps its own copy of the problem data and runs single
# planner calls; the main process decides which results to keep.

_WORKER = {}


def _init_worker(init_pos, init_types, tgt, tgt_types, max_cmds):
    target_type_at = {tuple(int(v) for v in p): int(t) for p, t in zip(tgt, tgt_types)}

    def count_correct(positions):
        return sum(target_type_at.get(tuple(int(v) for v in p)) == int(t)
                   for p, t in zip(positions, init_types))

    _WORKER.update(init_pos=init_pos, init_types=init_types, tgt=tgt, tgt_types=tgt_types,
                   max_cmds=max_cmds, count_correct=count_correct)


def _run_task(task):
    """One planner run. Returns (forward commands or None, reverse commands or None)."""
    w = _WORKER
    n = len(w["init_pos"])
    direction, seed, params, prefix = task["direction"], task["seed"], task["params"], task["prefix"]
    rev = None
    if direction == "forward":
        commands, _, history = plan(w["init_pos"], w["init_types"], w["tgt"], w["tgt_types"],
                                    seed=seed, prefix=prefix, **params)
        forward = commands[:best_prefix(history, n, w["max_cmds"])]
    else:
        rev, sim, history = plan(w["tgt"], w["tgt_types"], w["init_pos"], w["init_types"],
                                 seed=seed, prefix=prefix, **params)
        if history[-1][1] == n:
            forward = reverse_to_forward(rev, sim, w["init_pos"], w["init_types"], w["tgt_types"])
        else:
            left = task["deadline"] - time.time()
            if left < 5:
                return None, rev
            forward = bridge_reverse_plan(rev, sim, w["init_pos"], w["init_types"], w["tgt_types"],
                                          seed=seed, time_limit=min(180.0, left))
    left_minutes = (task["deadline"] - time.time()) / 60
    if forward and task.get("shorten") and left_minutes > 0.1:
        # Shorten here, in parallel, so new plans can be compared fairly with the
        # (already shortened) best plan. Reverse plans carry many detours.
        minutes = min(task["shorten"], left_minutes)
        forward = reroute(w["init_pos"], w["tgt"], forward)
        forward = consolidate(w["init_pos"], w["tgt"], forward, w["count_correct"], minutes=minutes / 4)
        forward = prune(w["init_pos"], w["tgt"], forward, w["count_correct"], minutes=minutes / 3)
        forward = reroute(w["init_pos"], w["tgt"], forward)
        forward = retarget(w["init_pos"], w["tgt"], forward, w["init_types"], w["count_correct"],
                           minutes=minutes / 5)
        forward = retime(w["init_pos"], w["tgt"], forward, w["count_correct"], minutes=minutes / 4)
        forward = reroute(w["init_pos"], w["tgt"], forward)
    if forward and task.get("polish"):
        # goal swaps / dropped blocks with block repair, forward and on the reversed plan
        from solver_algorithms.planning_methods.polish import reverse_round, shorten as polish_shorten
        quiet = lambda *a: None
        for _ in range(3):
            left_minutes = (task["deadline"] - time.time()) / 60
            step = min(task["polish"] / 12, left_minutes / 12)
            if step < 0.01 or w["count_correct"](replay(w["init_pos"], w["tgt"], forward)) < n:
                break
            before = len(forward)
            forward = polish_shorten(w["init_pos"], w["tgt"], forward, w["init_types"], w["count_correct"],
                                     step, quiet)
            back = reverse_round(w["init_pos"], w["tgt"], forward, w["init_types"], step, quiet)
            if back is not None and len(back) <= len(forward):
                forward = back
            if len(forward) >= before:
                break
    return forward, rev


class _InlinePool:
    """Same interface as multiprocessing.Pool for workers=1 (runs tasks immediately)."""

    class _Done:
        def __init__(self, value):
            self.value = value

        def ready(self):
            return True

        def get(self):
            return self.value

    def apply_async(self, fn, args):
        return self._Done(fn(*args))

    def terminate(self):
        pass


def solve(udp, init_pos, minutes=5.0, seed=0, directions=("forward", "reverse"),
          multistart_share=0.4, initial=None, fixed_params=None, workers=None,
          shorten_reverse=0.0, shorten_forward=0.0, anneal_start=0.0, anneal_end=1.0,
          restart_after=400, tail_bias=0.0, lns_reverse_share=None, polish=0.0, lns_partner=False, log=print):
    """
    1. Multi-start: run the planner many times with different random
       tie-breaks and settings, in both directions.
    2. LNS: repeatedly keep a random prefix of the best plan and re-plan the
       rest with a new random seed; accept shorter / better plans. Reverse
       steps do the same with the reverse plan, i.e. re-plan the beginning.
    3. Shorten the best plan (consolidate split moves, prune excursions).

    With anneal_start > 0 the LNS works like simulated annealing: it improves a
    "current" plan that may be slightly worse than the best one. A worse plan is
    accepted with probability exp(-delta / T); the temperature T is given in
    commands (anneal_start -> anneal_end over the LNS phase). After
    `restart_after` LNS steps without a new best plan, the search returns to
    the best plan. With tail_bias > 0 that share of the LNS steps re-plans only
    the last third of the plan (short steps, so many more of them per hour).
    `lns_reverse_share` is the share of LNS steps done in the reverse direction
    (default: all of them if the problem is solved only in reverse, else none).
    A forward step keeps the beginning of the plan and re-plans the end; a
    reverse step keeps the end and re-plans the beginning.

    Steps 1 and 2 run in parallel on `workers` processes (default: all CPU
    cores but one): as soon as one planner run finishes, its result is
    compared with the best plan and the next run is started.
    The official fitness function decides what "better" means.
    `initial` (a command list, e.g. the best solution of an earlier run) is
    used as the starting best solution.
    """
    setup = udp.setup
    init_types = udp.initial_cube_types
    tgt, tgt_types = udp.target_cube_positions, udp.target_cube_types
    n, max_cmds = len(init_pos), setup["max_cmds"]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    rng = np.random.default_rng(seed)
    start = time.time()
    deadline = start + minutes * 60
    multistart_end = start + minutes * 60 * multistart_share
    lns_end = deadline - 0.15 * minutes * 60  # the rest is kept for shortening

    target_type_at = {tuple(int(v) for v in p): int(t) for p, t in zip(tgt, tgt_types)}

    def count_correct(positions):
        return sum(target_type_at.get(tuple(int(v) for v in p)) == int(t)
                   for p, t in zip(positions, init_types))

    best = {"fitness": 0.0, "commands": [], "run": None, "reverse": None}
    current = best  # the plan the LNS works on (may be worse than best when annealing)
    trace = []
    fitness_per_command = 0.1 / max_cmds / (1.0 - setup["fitness_offset"])
    if lns_reverse_share is None:
        lns_reverse_share = 0.0 if "forward" in directions else 1.0
    reverse_share = lns_reverse_share
    anneal = {"since_best": 0, "accepted_worse": 0}

    def temperature():
        """Annealing temperature in fitness units (geometric cooling over the LNS phase)."""
        span = max(1.0, lns_end - multistart_end)
        x = min(1.0, max(0.0, (time.time() - multistart_end) / span))
        commands_t = anneal_start * (anneal_end / anneal_start) ** x
        return commands_t * fitness_per_command

    def consider(commands, info, reverse=None, label="", lns=False):
        nonlocal best, current
        if not commands or len(commands) > max_cmds:
            return False
        fitness = udp.fitness(to_chromosome(commands))[0]
        # The exact reverse of a complete (already shortened) plan is the base of the
        # reverse LNS steps, which re-plan the *beginning* of the forward plan.
        reverse = forward_to_reverse(commands, udp.final_cube_positions, tgt, init_types, tgt_types) or reverse
        candidate ={"fitness": fitness, "commands": commands, "run": info, "reverse": reverse}
        if fitness < best["fitness"]:
            best = current = candidate
            anneal["since_best"] = 0
            trace.append((time.time() - start, fitness))
            log(f"  {label}: fitness {fitness:.5f}, {len(commands)} commands")
            return True
        if lns and anneal_start > 0:
            anneal["since_best"] += 1
            delta = fitness - current["fitness"]
            if delta < 0 or rng.random() < np.exp(-delta / temperature()):
                if delta >= 0:
                    anneal["accepted_worse"] += 1
                current = candidate
            if anneal["since_best"] >= restart_after:
                current = best
                anneal["since_best"] = 0
        return False

    if initial:
        consider(list(initial), {"direction": "resumed"}, label="resumed from saved solution")

    counts = {"runs": 0, "lns": 0}

    def multistart_task(phase_end):
        direction = directions[counts["runs"] % len(directions)]
        counts["runs"] += 1
        params = dict(window=float(rng.choice([0.15, 0.3, 0.5])),
                      noise=float(rng.choice([0.5, 1.0, 2.0])),
                      seal_check=bool(rng.random() < 0.5),
                      rank_mode=str(rng.choice(["depth", "grow"])),
                      neutral_kicks=float(rng.choice([0.0, 0.3])),
                      max_kicks=int(rng.choice([300, 3000])),
                      shortest_first=bool(rng.random() < 0.5),
                      time_limit=max(1.0, phase_end - time.time()))
        params.update(fixed_params or {})
        return dict(direction=direction, seed=int(rng.integers(1 << 30)), params=params, prefix=None,
                    shorten=shorten_reverse if direction == "reverse" else 0.0, polish=polish,
                    label=f"run {counts['runs']:4d} ({direction})")

    def lns_task(phase_end):
        counts["lns"] += 1
        params = dict(window=float(rng.choice([0.15, 0.3, 0.5, 1.0])),
                      noise=float(rng.choice([0.5, 1.0, 2.0])),
                      seal_check=bool(rng.random() < 0.5),
                      shortest_first=bool(rng.random() < 0.5),
                      time_limit=max(1.0, phase_end - time.time()))
        if current["reverse"] is not None and rng.random() < reverse_share:
            base, direction = current["reverse"], "reverse"
            params.update(rank_mode="grow", neutral_kicks=0.3, max_kicks=3000)
        else:
            base, direction = current["commands"], "forward"
            params.update({k: v for k, v in (fixed_params or {}).items()
                           if k in ("rare_priority", "vacancy_routing", "vacancy_time",
                                    "rank_mode", "neutral_kicks", "max_kicks")})
        if lns_partner:  # follow a globally optimal (Hungarian) assignment, with some slack
            slack = [None, 0, 1, 2, 4][int(rng.integers(5))]
            if slack is not None:
                params["partner_slack"] = slack
            elif rng.random() < 0.25:
                params["assignment"] = True
        cuts = block_starts(base)
        if not cuts:
            return None
        if rng.random() < tail_bias:  # re-plan only the last third more often (short, fast steps)
            cuts = cuts[2 * len(cuts) // 3:]
        cut = cuts[int(rng.integers(len(cuts)))]
        return dict(direction=direction, seed=int(rng.integers(1 << 30)), params=params, prefix=base[:cut],
                    shorten=shorten_reverse if direction == "reverse" else shorten_forward, polish=polish,
                    lns=True, label=f"LNS {counts['lns']:4d} ({direction}, cut {cut})")

    def run_phase(pool, make_task, phase_end):
        """Keep `workers` planner runs busy until phase_end; consider every result."""
        pending = []

        def submit():
            task = make_task(phase_end)
            if task is not None:
                task["deadline"] = phase_end  # bridge and shortening must also stop in time
                pending.append((task, pool.apply_async(_run_task, (task,))))

        for _ in range(workers):
            submit()
        while pending:
            finished = [item for item in pending if item[1].ready()]
            if not finished:
                time.sleep(0.05)
                continue
            for item in finished:
                pending.remove(item)
                task, result = item
                forward, rev = result.get()
                info = dict(direction=task["direction"], seed=task["seed"], **task["params"])
                consider(forward, info, reverse=rev, label=task["label"], lns=task.get("lns", False))
                if time.time() < phase_end:
                    submit()

    if workers > 1:
        context = multiprocessing.get_context("spawn")
        pool = context.Pool(workers, initializer=_init_worker,
                            initargs=(init_pos, init_types, tgt, tgt_types, max_cmds))
    else:
        _init_worker(init_pos, init_types, tgt, tgt_types, max_cmds)
        pool = _InlinePool()
    log(f"  using {workers} parallel worker(s)")
    try:
        run_phase(pool, multistart_task, multistart_end)
        if not best["commands"]:  # keep searching until there is at least one plan
            run_phase(pool, multistart_task, lns_end)
        if best["commands"]:
            run_phase(pool, lns_task, lns_end)
    finally:
        pool.terminate()

    # 3. Shorten
    if best["commands"]:
        left = max(0.1, (deadline - time.time()) / 60)
        commands = reroute(init_pos, tgt, best["commands"])
        commands = consolidate(init_pos, tgt, commands, count_correct, minutes=left / 4)
        commands = prune(init_pos, tgt, commands, count_correct, minutes=left / 4)
        commands = reroute(init_pos, tgt, commands)
        commands = retarget(init_pos, tgt, commands, init_types, count_correct, minutes=left / 4)
        commands = retime(init_pos, tgt, commands, count_correct, minutes=left / 4)
        commands = reroute(init_pos, tgt, commands)
        consider(commands, best["run"], reverse=None, label="consolidate + prune")
    if anneal_start > 0:
        log(f"  annealing: {anneal['accepted_worse']} worse plans accepted during the LNS")
    best["runs"] = counts["runs"]
    best["lns_steps"] = counts["lns"]
    best["trace"] = trace
    return best
