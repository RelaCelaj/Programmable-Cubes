"""
Remove wasted commands from a complete plan.

An "excursion" is a stretch of moves of one cube that starts and ends on the
same cell. Such moves look useless, but other cubes may have used the cube
as support while it was away, so every removal is verified by replaying the
whole plan with the fast simulator: all moves must stay legal and the final
number of correct cubes must not drop.

To keep the number of replays small, many excursions are removed at once and
the set is split in halves only when the replay fails.
"""
import time

import numpy as np

from solver_algorithms.planning_methods.fast_cubes import FastCubes


def replay(init_pos, frame, commands):
    """Final positions after the plan, or None if a move is illegal."""
    sim = FastCubes(init_pos, frame_points=frame)
    for c, m in commands:
        if not sim.move(c, m):
            return None
    return sim.positions()


def excursions(init_pos, frame, commands):
    """Groups of command indices; each group is one cube leaving a cell and coming back to it."""
    sim = FastCubes(init_pos, frame_points=frame)
    by_cube = {}
    for i, (c, m) in enumerate(commands):
        before = tuple(int(v) for v in sim.pos[c])
        sim.move(c, m)
        after = tuple(int(v) for v in sim.pos[c])
        by_cube.setdefault(c, []).append((i, before, after))
    groups = []
    for steps in by_cube.values():
        last_seen = {steps[0][1]: -1}
        for k, (_, _, after) in enumerate(steps):
            if after in last_seen:
                start = last_seen[after]
                groups.append([steps[j][0] for j in range(start + 1, k + 1)])
                last_seen = {after: k}
            else:
                last_seen[after] = k
    return groups


def consolidate(init_pos, frame, commands, count_correct, minutes=2.0, log=None):
    """
    For every cube that moves in several separate blocks (for example because it
    was parked out of the way and later moved again), drop all of its moves and
    instead send it along one shortest path, at the time of its last block,
    from where it stands to where the original plan finally puts it.
    Each change is verified by a full replay.
    """
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)

    def blocks_of(cmds):
        blocks = {}
        for i, (c, _) in enumerate(cmds):
            if i == 0 or cmds[i - 1][0] != c:
                blocks.setdefault(c, []).append(i)
        return blocks

    def block_end(cmds, start):
        end = start
        while end < len(cmds) and cmds[end][0] == cmds[start][0]:
            end += 1
        return end

    improved = True
    while improved and time.time() < deadline:
        improved = False
        blocks = blocks_of(commands)
        pairs = [(c, k) for c, b in blocks.items() for k in range(len(b) - 1)]
        for c, k in sorted(pairs, key=lambda ck: -len(blocks[ck[0]])):
            if time.time() > deadline:
                break
            b = blocks_of(commands).get(c, [])
            if k + 1 >= len(b):
                continue
            first, second = b[k], b[k + 1]
            second_end = block_end(commands, second)
            # Drop block k of this cube, replay up to block k+1 ...
            head = commands[:first] + commands[block_end(commands, first):second]
            sim = FastCubes(init_pos, frame_points=frame)
            if not all(sim.move(x, m) for x, m in head):
                continue
            # ... and send the cube in one go to where block k+1 would have left it.
            ref = FastCubes(init_pos, frame_points=frame)
            for x, m in commands[:second_end]:
                ref.move(x, m)
            goal_pos = ref.positions()[c]
            goal = np.zeros(sim.grid.shape, dtype=np.uint8)
            goal[sim.cell(goal_pos)] = 1
            if np.array_equal(sim.positions()[c], goal_pos):
                path = []
            else:
                path = sim.path_to(c, goal)
                if path is None:
                    continue
            candidate = head + [(c, int(m)) for m in path] + commands[second_end:]
            if len(candidate) >= len(commands):
                continue
            result = replay(init_pos, frame, candidate)
            if result is not None and count_correct(result) >= need:
                if log:
                    log(f"  consolidate cube {c}: {len(commands)} -> {len(candidate)} commands")
                commands = candidate
                improved = True
    return commands


def reroute(init_pos, frame, commands, max_states=200000, log=None):
    """
    Replace every block (consecutive moves of one cube) by a shortest path,
    computed in the state at the time of the block, to the same end cell.

    The cube ends where it ended before and no other cube moved meanwhile, so
    the rest of the plan stays exactly as legal as it was: no replay needed.
    Blocks become longer than necessary when earlier commands are removed by
    pruning, or when a cube was moved by several planner steps in a row.
    """
    sim = FastCubes(init_pos, frame_points=frame)
    result = []
    i = 0
    while i < len(commands):
        c = commands[i][0]
        j = i
        while j < len(commands) and commands[j][0] == c:
            j += 1
        block = commands[i:j]
        state = sim.snapshot()
        start = sim.positions()[c].copy()
        if not all(sim.move(c, m) for _, m in block):
            return commands  # the input plan is not legal; leave it alone
        end = sim.positions()[c].copy()
        if np.array_equal(start, end):
            pass  # the block brings the cube back where it was: drop it
        elif len(block) > 1:
            sim.restore(state)
            goal = np.zeros(sim.grid.shape, dtype=np.uint8)
            goal[sim.cell(end)] = 1
            path = sim.path_to(c, goal, max_states=max_states)
            if path is not None and len(path) < len(block):
                sim.follow(c, path)
                result.extend((c, int(m)) for m in path)
            else:
                sim.restore(state)
                for _, m in block:
                    sim.move(c, m)
                result.extend(block)
        else:
            result.extend(block)
        i = j
    if log and len(result) < len(commands):
        log(f"  reroute: {len(commands)} -> {len(result)} commands")
    return result


def _blocks(commands):
    """(start, end, cube) for every run of consecutive moves of one cube."""
    out, i = [], 0
    while i < len(commands):
        j = i
        while j < len(commands) and commands[j][0] == commands[i][0]:
            j += 1
        out.append((i, j, commands[i][0]))
        i = j
    return out


def retime(init_pos, frame, commands, count_correct, minutes=2.0, min_gain=2,
           max_times=400, max_states=200000, log=None):
    """
    Move a cube's block of moves to another moment of the plan where its path
    is shorter.

    A cube that moves while the structure around it is in the way may need a
    long walk around it; a little earlier or later the direct way can be free.
    For the most wasteful blocks (many more moves than the distance between
    start and end cell) the plan is replayed without the block, and at every
    block boundary where the cube still stands on its start cell the shortest
    path to the same end cell is computed. The shortest candidates are tried,
    each verified by a full replay (all moves legal, no correct cube lost).
    """
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)
    tried = set()
    improved = True
    while improved and time.time() < deadline:
        improved = False
        sim = FastCubes(init_pos, frame_points=frame)
        info = []
        for s, e, c in _blocks(commands):
            a = sim.positions()[c].copy()
            for x, m in commands[s:e]:
                sim.move(x, m)
            b = sim.positions()[c].copy()
            waste = (e - s) - int(np.abs(b - a).max())
            if waste >= min_gain and (c, tuple(a), tuple(b), e - s) not in tried:
                info.append((waste, s, e, c, a, b))
        info.sort(key=lambda t: -t[0])
        for waste, s, e, c, a, b in info:
            if time.time() > deadline:
                break
            tried.add((c, tuple(a), tuple(b), e - s))
            rest = commands[:s] + commands[e:]
            # the cube may wait on its start cell only between its other blocks
            lo = max([i + 1 for i in range(s) if commands[i][0] == c], default=0)
            hi = min([i for i in range(s, len(rest)) if rest[i][0] == c], default=len(rest))
            bounds = [t for t in range(lo, hi + 1)
                      if t == lo or t == hi or rest[t - 1][0] != rest[t][0]]
            if len(bounds) > max_times:
                step = len(bounds) / max_times
                bounds = sorted({bounds[int(k * step)] for k in range(max_times)} | {s})
            bset = set(bounds)
            sim = FastCubes(init_pos, frame_points=frame)
            goal = np.zeros(sim.grid.shape, dtype=np.uint8)
            goal[sim.cell(b)] = 1
            options = []
            for t in range(hi + 1):
                if time.time() > deadline:
                    break
                if t in bset and sim.grid[sim.cell(b)] == -1:
                    path = sim.path_to(c, goal, max_states=max_states)
                    if path is not None and len(path) <= (e - s) - min_gain:
                        options.append((len(path), t, [int(m) for m in path]))
                if t < len(rest) and not sim.move(*rest[t]) and t < hi:
                    break  # later moments need the cube to have left its start cell
            options.sort(key=lambda o: (o[0], abs(o[1] - s)))
            for length, t, path in options[:5]:
                if time.time() > deadline:
                    break
                candidate = rest[:t] + [(c, m) for m in path] + rest[t:]
                result = replay(init_pos, frame, candidate)
                if result is not None and count_correct(result) >= need:
                    if log:
                        log(f"  retime cube {c}: block of {e - s} moves -> {length} moves "
                            f"(moved by {t - s:+d}); {len(commands)} -> {len(candidate)} commands")
                    commands = candidate
                    improved = True
                    break
            if improved:
                break  # block positions changed: recompute the list
    return commands


def retarget(init_pos, frame, commands, types, count_correct, minutes=2.0, max_states=200000, log=None):
    """
    Swap the final targets of two cubes of the same type.

    Cubes of one type are interchangeable, so cube a may just as well end where
    cube b ends and the other way round. For each cube its last block (the moves
    that bring it to its final cell) is replaced: the cube that moves first goes,
    at the same moment, along a shortest path to the other cube's final cell, and
    the other cube later goes to the freed cell. Pairs are tried in the order of
    the estimated saving (straight-line distances); every candidate plan is
    verified by a full replay (all moves legal, no correct cube lost).
    """
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)
    types = np.asarray(types)
    tried = set()
    improved = True
    while improved and time.time() < deadline:
        improved = False
        sim = FastCubes(init_pos, frame_points=frame)
        last = {}  # cube -> (start, end, cell before the block, cell after)
        for s, e, c in _blocks(commands):
            a = sim.positions()[c].copy()
            for x, m in commands[s:e]:
                sim.move(x, m)
            last[c] = (s, e, a, sim.positions()[c].copy())
        pairs = []
        cubes = sorted(last)
        for i, a in enumerate(cubes):
            if time.time() > deadline:
                break
            sa, ea, pa, fa = last[a]
            for b in cubes[i + 1:]:
                if types[a] != types[b]:
                    continue
                sb, eb, pb, fb = last[b]
                old = (ea - sa) + (eb - sb)
                new = int(np.abs(pa - fb).max() + np.abs(pb - fa).max())
                if new < old and (a, b, old) not in tried:
                    pairs.append((new - old, a, b, old))
        pairs.sort()
        for _, a, b, old in pairs:
            if time.time() > deadline:
                break
            tried.add((a, b, old))
            if last[a][0] > last[b][0]:
                a, b = b, a  # a moves first
            sa, ea, _, fa = last[a]
            sb, eb, _, fb = last[b]
            rest = commands[:sa] + commands[ea:sb] + commands[eb:]
            tb = sb - (ea - sa)  # where b's block was, in `rest`
            sim = FastCubes(init_pos, frame_points=frame)
            for x, m in rest[:sa]:
                sim.move(x, m)
            goal = np.zeros(sim.grid.shape, dtype=np.uint8)
            goal[sim.cell(fb)] = 1
            path_a = sim.path_to(a, goal, max_states=max_states)
            if path_a is None:
                continue
            sim.follow(a, path_a)
            ok = True
            for x, m in rest[sa:tb]:
                if not sim.move(x, m):
                    ok = False
                    break
            if not ok:
                continue
            goal = np.zeros(sim.grid.shape, dtype=np.uint8)
            goal[sim.cell(fa)] = 1
            path_b = sim.path_to(b, goal, max_states=max_states)
            if path_b is None or len(path_a) + len(path_b) >= old:
                continue
            candidate = (rest[:sa] + [(a, int(m)) for m in path_a] + rest[sa:tb]
                         + [(b, int(m)) for m in path_b] + rest[tb:])
            result = replay(init_pos, frame, candidate)
            if result is not None and count_correct(result) >= need:
                if log:
                    log(f"  retarget cubes {a} and {b}: {old} -> {len(path_a) + len(path_b)} moves; "
                        f"{len(commands)} -> {len(candidate)} commands")
                commands = candidate
                improved = True
                break
    return commands


def retarget_cycles(init_pos, frame, commands, types, count_correct, minutes=2.0, near=8,
                    max_states=200000, log=None):
    """
    Like `retarget`, but for cycles of three cubes of one type: a takes the final
    cell of b, b the one of c and c the one of a. Pair swaps miss these when no
    single swap helps. Candidates are built from the `near` cubes whose final cell
    is closest to where a cube starts its last block, ordered by the estimated
    saving, and every candidate is verified by a full replay.
    """
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)
    types = np.asarray(types)
    tried = set()
    improved = True
    while improved and time.time() < deadline:
        improved = False
        sim = FastCubes(init_pos, frame_points=frame)
        last = {}
        for s, e, c in _blocks(commands):
            a = sim.positions()[c].copy()
            for x, m in commands[s:e]:
                sim.move(x, m)
            last[c] = (s, e, a, sim.positions()[c].copy())
        cubes = sorted(last)
        by_type = {}
        for c in cubes:
            by_type.setdefault(int(types[c]), []).append(c)
        closest = {}  # cube -> cubes whose final cell is closest to its start cell
        for group in by_type.values():
            if len(group) < 3:
                continue
            starts = np.array([last[c][2] for c in group])
            finals = np.array([last[c][3] for c in group])
            dist = np.abs(starts[:, None, :] - finals[None, :, :]).max(axis=2)
            for i, c in enumerate(group):
                order = np.argsort(dist[i])[:near + 1]
                closest[c] = [group[j] for j in order if group[j] != c][:near]
        length = {c: last[c][1] - last[c][0] for c in cubes}
        linf = lambda c, d: int(np.abs(last[c][2] - last[d][3]).max())
        cands = []
        for a in closest:
            for b in closest[a]:
                for c in closest.get(b, []):
                    if c == a or a not in closest.get(c, []) and linf(c, a) > length[c]:
                        continue
                    if not (a < b and a < c):
                        continue  # each cycle once (rotations)
                    old = length[a] + length[b] + length[c]
                    new = linf(a, b) + linf(b, c) + linf(c, a)
                    if new < old and (a, b, c, old) not in tried:
                        cands.append((new - old, a, b, c, old))
        cands.sort()
        for _, a, b, c, old in cands:
            if time.time() > deadline:
                break
            tried.add((a, b, c, old))
            goal_of = {a: last[b][3], b: last[c][3], c: last[a][3]}
            order = sorted((a, b, c), key=lambda x: last[x][0])
            removed = set()
            for x in order:
                removed.update(range(last[x][0], last[x][1]))
            # rest of the plan, and where each removed block was in it
            rest, slot = [], {}
            for i, cmd in enumerate(commands):
                for x in order:
                    if i == last[x][0]:
                        slot[x] = len(rest)
                if i not in removed:
                    rest.append(cmd)
            sim = FastCubes(init_pos, frame_points=frame)
            pos, new_cmds, ok, total = 0, [], True, 0
            for x in order:
                for cmd in rest[pos:slot[x]]:
                    if not sim.move(*cmd):
                        ok = False
                        break
                    new_cmds.append(cmd)
                if not ok:
                    break
                pos = slot[x]
                goal = np.zeros(sim.grid.shape, dtype=np.uint8)
                goal[sim.cell(goal_of[x])] = 1
                path = sim.path_to(x, goal, max_states=max_states)
                if path is None:
                    ok = False
                    break
                sim.follow(x, path)
                new_cmds.extend((x, int(m)) for m in path)
                total += len(path)
                if total >= old:
                    ok = False
                    break
            if not ok:
                continue
            candidate = new_cmds + rest[pos:]
            result = replay(init_pos, frame, candidate)
            if result is not None and count_correct(result) >= need and len(candidate) < len(commands):
                if log:
                    log(f"  retarget cycle {a}->{b}->{c}: {old} -> {total} moves; "
                        f"{len(commands)} -> {len(candidate)} commands")
                commands = candidate
                improved = True
                break
    return commands


def _last_blocks(init_pos, frame, commands):
    """cube -> (start, end, cell before, cell after) of its last block of moves."""
    sim = FastCubes(init_pos, frame_points=frame)
    last = {}
    for s, e, c in _blocks(commands):
        a = sim.positions()[c].copy()
        for x, m in commands[s:e]:
            sim.move(x, m)
        last[c] = (s, e, a, sim.positions()[c].copy())
    return last


def _reassign(init_pos, frame, commands, last, goal_of, max_states):
    """
    Plan in which every cube x in goal_of does its last block at the same moment
    as before, but along a shortest path to goal_of[x]. None if a move fails.
    """
    order = sorted(goal_of, key=lambda x: last[x][0])
    removed, starts = set(), {}
    for x in order:
        removed.update(range(last[x][0], last[x][1]))
        starts[last[x][0]] = x
    rest, slot = [], {}
    for i, cmd in enumerate(commands):
        if i in starts:
            slot[starts[i]] = len(rest)
        if i not in removed:
            rest.append(cmd)
    sim = FastCubes(init_pos, frame_points=frame)
    pos, new_cmds = 0, []
    for x in order:
        for cmd in rest[pos:slot[x]]:
            if not sim.move(*cmd):
                return None
            new_cmds.append(cmd)
        pos = slot[x]
        goal = np.zeros(sim.grid.shape, dtype=np.uint8)
        goal[sim.cell(goal_of[x])] = 1
        path = sim.path_to(x, goal, max_states=max_states)
        if path is None:
            return None
        sim.follow(x, path)
        new_cmds.extend((x, int(m)) for m in path)
    return new_cmds + rest[pos:]


def retarget_assignment(init_pos, frame, commands, types, count_correct, minutes=2.0,
                        max_states=200000, log=None):
    """
    Use the globally optimal assignment as a guide for target swaps.

    For the last blocks of all cubes of one type, the Hungarian algorithm finds
    which cube should end on which of their final cells to minimise the total
    (L1) distance. The difference to the current assignment splits into cycles
    (a takes b's cell, b takes c's, ..., back to a). Each cycle is tried as one
    change, largest estimated saving first, and kept if the replayed plan is
    legal, keeps every correct cube and is shorter. Long cycles that fail are
    also tried in pieces (consecutive pairs).
    """
    from scipy.optimize import linear_sum_assignment

    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)
    types = np.asarray(types)
    tried = set()
    improved = True
    while improved and time.time() < deadline:
        improved = False
        last = _last_blocks(init_pos, frame, commands)
        cycles = []
        for t in np.unique(types):
            group = [c for c in sorted(last) if types[c] == t]
            if len(group) < 2:
                continue
            starts = np.array([last[c][2] for c in group])
            finals = np.array([last[c][3] for c in group])
            cost = np.abs(starts[:, None, :] - finals[None, :, :]).sum(axis=2)
            _, cols = linear_sum_assignment(cost)
            seen = set()
            for i in range(len(group)):
                if i in seen or cols[i] == i:
                    continue
                cyc, j = [], i
                while j not in seen:
                    seen.add(j)
                    cyc.append(j)
                    j = cols[j]
                gain = sum(cost[k, k] - cost[k, cols[k]] for k in cyc)
                cycles.append((-gain, [(group[k], group[cols[k]]) for k in cyc]))
        cycles.sort(key=lambda g: g[0])
        candidates = []
        for neg_gain, cyc in cycles:
            candidates.append(cyc)
            if len(cyc) > 2:  # pieces: swap two neighbours of the cycle
                for (x, y), (y2, _) in zip(cyc, cyc[1:] + cyc[:1]):
                    candidates.append([(x, y), (y, x)])
        for cyc in candidates:
            if time.time() > deadline:
                break
            key = tuple(sorted(cyc)) + (len(commands),)
            if key in tried:
                continue
            tried.add(key)
            goal_of = {x: last[y][3] for x, y in cyc}
            old = sum(last[x][1] - last[x][0] for x in goal_of)
            candidate = _reassign(init_pos, frame, commands, last, goal_of, max_states)
            if candidate is None or len(candidate) >= len(commands):
                continue
            result = replay(init_pos, frame, candidate)
            if result is not None and count_correct(result) >= need:
                if log:
                    log(f"  assignment cycle of {len(cyc)} cubes: {old} -> "
                        f"{old - (len(commands) - len(candidate))} moves; "
                        f"{len(commands)} -> {len(candidate)} commands")
                commands = candidate
                improved = True
                break
    return commands


def _best_insertion(init_pos, frame, rest, cube, targets, max_times, max_states, t_min=0, t_max=None):
    """
    Scan the plan `rest` (in which `cube` does not move after t_min) and find the
    moment (>= t_min) and the target of `targets` with the shortest path for `cube`.
    Returns (length, time, target, path) or None.
    """
    sim = FastCubes(init_pos, frame_points=frame)
    cells = [sim.cell(g) for g in targets]
    t_max = len(rest) if t_max is None else min(t_max, len(rest))
    bounds = [t for t in range(t_min, t_max + 1)
              if t == t_min or t == t_max or rest[t - 1][0] != rest[t][0]]
    if len(bounds) > max_times:
        step = len(bounds) / max_times
        bounds = sorted({bounds[int(k * step)] for k in range(max_times)})
    bset = set(bounds)
    best = None
    for t in range(t_max + 1):
        if t in bset:
            dist = sim.distances_from(cube, max_states=max_states)
            if dist is not None:
                for g, cell in zip(targets, cells):
                    d = int(dist[cell])
                    if d > 0 and (best is None or d < best[0]):
                        best = (d, t, g)
        if t < len(rest) and not sim.move(*rest[t]):
            break  # from here on the plan needs the cube to have moved already
    if best is None:
        return None
    d, t, g = best
    sim = FastCubes(init_pos, frame_points=frame)
    for x, m in rest[:t]:
        sim.move(x, m)
    goal = np.zeros(sim.grid.shape, dtype=np.uint8)
    goal[sim.cell(g)] = 1
    path = sim.path_to(cube, goal, max_states=max_states)
    return None if path is None else (len(path), t, g, [int(m) for m in path])


def _end_cells(init_pos, frame, commands):
    """Grid cell of the moving cube after each command (None if the plan is illegal)."""
    sim = FastCubes(init_pos, frame_points=frame)
    ends = []
    for c, m in commands:
        if not sim.move(c, m):
            return None
        ends.append(tuple(int(v) for v in sim.pos[c]))
    return ends


def _repair(init_pos, frame, commands, ends, max_states=200000, max_repairs=60):
    """
    Replay the plan block by block (a block = consecutive moves of one cube).
    Every block must bring its cube to the cell ends[last command of the block].
    A block that has become illegal (because the plan around it was changed) is
    replaced by a shortest path to the same cell at the same moment.
    Returns (commands, ends) or None if some block cannot be repaired.
    """
    sim = FastCubes(init_pos, frame_points=frame)
    out, out_ends = [], []
    repairs = 0
    i = 0
    while i < len(commands):
        c = commands[i][0]
        j = i
        while j < len(commands) and commands[j][0] == c:
            j += 1
        goal_cell = ends[j - 1]
        start = tuple(int(v) for v in sim.pos[c])
        ok = True
        for k in range(i, j):
            if not sim.move(c, commands[k][1]):
                ok = False
                break
        if ok and tuple(int(v) for v in sim.pos[c]) == goal_cell:
            out.extend(commands[i:j])
            out_ends.extend(ends[i:j])
        else:
            repairs += 1
            if repairs > max_repairs:
                return None
            sim.teleport(c, start)
            if start != goal_cell:
                goal = np.zeros(sim.grid.shape, dtype=np.uint8)
                goal[goal_cell] = 1
                path = sim.path_to(c, goal, max_states=max_states)
                if path is None:
                    return None
                sim.follow(c, path)
                out.extend((c, int(m)) for m in path)
                out_ends.extend([goal_cell] * len(path))
        i = j
    return out, out_ends


def keep_in_place(init_pos, frame, commands, types, count_correct, minutes=2.0, max_times=400,
                  max_states=200000, log=None):
    """
    Remove all moves of a cube c whose start cell is, at the end of the plan,
    taken by a cube d of the same type (typically a cube that already starts
    on a correct target cell but is moved anyway). c simply stays where it is
    and d goes instead to the cell where c would have ended, at the moment with
    the shortest path. Blocks of other cubes that become illegal because c no
    longer moves out of the way are repaired with shortest paths (_repair).
    Kept if the replay is legal, no correct cube is lost and the plan is shorter.
    """
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)
    types = np.asarray(types)
    tried = set()
    improved = True
    while improved and time.time() < deadline:
        improved = False
        ends = _end_cells(init_pos, frame, commands)
        sim0 = FastCubes(init_pos, frame_points=frame)
        start_cell = [tuple(int(v) for v in p) for p in sim0.pos]
        final_cell = {}
        for (c, _), e in zip(commands, ends):
            final_cell[c] = e
        final_at = {}
        for c in range(len(start_cell)):
            final_at[final_cell.get(c, start_cell[c])] = c
        for c in sorted(final_cell):
            if time.time() > deadline:
                break
            key = (c, len(commands))
            if key in tried or start_cell[c] not in final_at:
                continue
            d = final_at[start_cell[c]]
            if types[d] != types[c]:
                continue
            tried.add(key)
            keep = [i for i, cmd in enumerate(commands) if cmd[0] != c]
            new_ends = list(ends)
            options = []
            if d == c:
                options.append(([commands[i] for i in keep], [ends[i] for i in keep]))
            else:
                target = final_cell[c]
                last = max(i for i in keep if commands[i][0] == d)
                first = last
                while first - 1 >= 0 and commands[first - 1][0] in (d, c):
                    first -= 1
                block = [i for i in keep if i >= first and commands[i][0] == d]
                # (a) d's last block goes to c's goal instead, at the same moment
                for i in block:
                    new_ends[i] = target
                options.append(([commands[i] for i in keep], [new_ends[i] for i in keep]))
                # (b) d's last block is removed and inserted again at the best moment
                options.append(("insert", [i for i in keep if i not in set(block)], target))
            best_rest = None
            for opt in options:
                if time.time() > deadline:
                    break
                if opt[0] == "insert":
                    _, idx, target = opt
                    fixed = _repair(init_pos, frame, [commands[i] for i in idx], [ends[i] for i in idx], max_states)
                    if fixed is None:
                        continue
                    rest, rest_ends = fixed
                    t_min = max([i + 1 for i, (x, _) in enumerate(rest) if x == d], default=0)
                    goal_point = np.array(target) + FastCubes(init_pos, frame_points=frame).origin
                    found = _best_insertion(init_pos, frame, rest, d, [goal_point], max_times, max_states, t_min)
                    if found is None:
                        continue
                    _, t, _, path = found
                    rest = rest[:t] + [(d, m) for m in path] + rest[t:]
                    rest_ends = rest_ends[:t] + [target] * len(path) + rest_ends[t:]
                    fixed = _repair(init_pos, frame, rest, rest_ends, max_states)
                else:
                    fixed = _repair(init_pos, frame, opt[0], opt[1], max_states)
                if fixed is not None and (best_rest is None or len(fixed[0]) < len(best_rest)):
                    best_rest = fixed[0]
            if best_rest is None:
                continue
            rest = best_rest
            if len(rest) >= len(commands):
                continue
            result = replay(init_pos, frame, rest)
            if result is not None and count_correct(result) >= need:
                if log:
                    log(f"  keep cube {c} in place (cube {d} takes its goal): "
                        f"{len(commands)} -> {len(rest)} commands")
                commands = rest
                improved = True
                break
    return commands


def _check(init_pos, frame, candidate, need, count_correct):
    result = replay(init_pos, frame, candidate)
    return result is not None and count_correct(result) >= need


def drop_blocks(init_pos, frame, commands, count_correct, minutes=2.0, max_states=200000, log=None):
    """
    Remove one block (consecutive moves of one cube) completely. The cube's
    next block then starts from where the cube still is, and every block that
    becomes illegal is replaced by a shortest path to its old end cell
    (_repair). Longest blocks are tried first; kept if the plan gets shorter.
    """
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)
    tried = set()
    improved = True
    while improved and time.time() < deadline:
        improved = False
        ends = _end_cells(init_pos, frame, commands)
        blocks = _blocks(commands)
        last_of = {}
        for k, (s0, e0, c) in enumerate(blocks):
            last_of[c] = k
        # a cube's last block decides where it ends: only earlier blocks are dropped
        order = sorted((k for k, (s0, e0, c) in enumerate(blocks) if last_of[c] != k),
                       key=lambda k: blocks[k][0] - blocks[k][1])
        for k in order:
            if time.time() > deadline:
                break
            s0, e0, c = blocks[k]
            key = (c, tuple(commands[s0:e0]), ends[e0 - 1])
            if key in tried:
                continue
            tried.add(key)
            idx = [i for i in range(len(commands)) if not s0 <= i < e0]
            fixed = _repair(init_pos, frame, [commands[i] for i in idx], [ends[i] for i in idx], max_states)
            if fixed is None or len(fixed[0]) >= len(commands):
                continue
            if _check(init_pos, frame, fixed[0], need, count_correct):
                if log:
                    log(f"  drop block of cube {c} ({e0 - s0} moves): {len(commands)} -> {len(fixed[0])} commands")
                commands = fixed[0]
                improved = True
                break
    return commands


def swap_goals(init_pos, frame, commands, types, count_correct, minutes=2.0, max_pairs=20000,
               max_states=200000, min_est=1, log=None):
    """
    Two cubes of the same type exchange the end cells of their last blocks
    (each block keeps its moment); blocks that become illegal are repaired
    with shortest paths. Pairs are tried in the order of the estimated gain
    (L1 distances); kept if the plan gets shorter.
    """
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)
    types = np.asarray(types)
    improved = True
    while improved and time.time() < deadline:
        improved = False
        ends = _end_cells(init_pos, frame, commands)
        blocks = _blocks(commands)
        last = {}
        for s0, e0, c in blocks:
            last[c] = (s0, e0)
        sim = FastCubes(init_pos, frame_points=frame)
        start_of = {}
        for i, (c, m) in enumerate(commands):
            if c in last and i == last[c][0]:
                start_of[c] = np.array(sim.pos[c])
            sim.move(c, m)
        cubes = sorted(last)
        pairs = []
        for t in set(int(types[c]) for c in cubes):
            group = [c for c in cubes if int(types[c]) == t]
            if len(group) < 2:
                continue
            st = np.array([start_of[c] for c in group])
            en = np.array([ends[last[c][1] - 1] for c in group])
            cost = np.array([last[c][1] - last[c][0] for c in group])
            cross = np.abs(st[:, None, :] - en[None, :, :]).sum(axis=2)  # a's start -> b's end
            gain = cost[:, None] + cost[None, :] - cross - cross.T
            iu = np.triu_indices(len(group), 1)
            for a, b_, g in zip(iu[0], iu[1], gain[iu]):
                if g >= min_est:
                    pairs.append((-int(g), group[a], group[b_]))
        pairs.sort()
        for _, a, b_ in pairs[:max_pairs]:
            if time.time() > deadline:
                break
            if a not in last or b_ not in last:
                continue  # after an earlier repair this cube does not move any more
            new_ends = list(ends)
            ea, eb = ends[last[a][1] - 1], ends[last[b_][1] - 1]
            for i in range(*last[a]):
                new_ends[i] = eb
            for i in range(*last[b_]):
                new_ends[i] = ea
            fixed = _repair(init_pos, frame, commands, new_ends, max_states)
            if fixed is None or len(fixed[0]) >= len(commands):
                continue
            if _check(init_pos, frame, fixed[0], need, count_correct):
                if log:
                    log(f"  swap goals of cubes {a} and {b_}: {len(commands)} -> {len(fixed[0])} commands")
                commands, ends = fixed
                last = {}
                for s0, e0, c in _blocks(commands):
                    last[c] = (s0, e0)
                improved = True  # go on with the remaining pairs, then start a new pass
    return commands


def cycle_goals(init_pos, frame, commands, types, count_correct, minutes=2.0, near=10,
                max_cycles=20000, max_states=200000, min_est=1, log=None):
    """
    Like swap_goals, but three cubes of one type pass the end cells of their
    last blocks around in a cycle (a takes b's cell, b takes c's, c takes a's).
    Candidates: b among the `near` cells closest to a's start, c among those
    closest to b's start, ordered by the estimated gain.
    """
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)
    types = np.asarray(types)
    improved = True
    while improved and time.time() < deadline:
        improved = False
        ends = _end_cells(init_pos, frame, commands)
        last = {}
        for s0, e0, c in _blocks(commands):
            last[c] = (s0, e0)
        sim = FastCubes(init_pos, frame_points=frame)
        start_of = {}
        for i, (c, m) in enumerate(commands):
            if i == last[c][0]:
                start_of[c] = np.array(sim.pos[c])
            sim.move(c, m)
        cycles = []
        for t in set(int(types[c]) for c in last):
            group = [c for c in sorted(last) if int(types[c]) == t]
            if len(group) < 3:
                continue
            st = np.array([start_of[c] for c in group])
            en = np.array([ends[last[c][1] - 1] for c in group])
            cost = np.array([last[c][1] - last[c][0] for c in group])
            cross = np.abs(st[:, None, :] - en[None, :, :]).sum(axis=2)
            close = np.argsort(cross, axis=1)[:, :near + 1]
            for a in range(len(group)):
                for b_ in close[a]:
                    if b_ == a:
                        continue
                    for c in close[b_]:
                        if c == a or c == b_ or not (a < b_ and a < c):
                            continue
                        g = cost[a] + cost[b_] + cost[c] - cross[a, b_] - cross[b_, c] - cross[c, a]
                        if g >= min_est:
                            cycles.append((-int(g), group[a], group[b_], group[c]))
        cycles.sort()
        for _, a, b_, c in cycles[:max_cycles]:
            if time.time() > deadline:
                break
            if a not in last or b_ not in last or c not in last:
                continue
            new_ends = list(ends)
            ea, eb, ec = (ends[last[x][1] - 1] for x in (a, b_, c))
            for x, e in ((a, eb), (b_, ec), (c, ea)):
                for i in range(*last[x]):
                    new_ends[i] = e
            fixed = _repair(init_pos, frame, commands, new_ends, max_states)
            if fixed is None or len(fixed[0]) >= len(commands):
                continue
            if _check(init_pos, frame, fixed[0], need, count_correct):
                if log:
                    log(f"  cycle goals of cubes {a}, {b_}, {c}: {len(commands)} -> {len(fixed[0])} commands")
                commands, ends = fixed
                last = {}
                for s0, e0, x in _blocks(commands):
                    last[x] = (s0, e0)
                improved = True
    return commands


def reinsert_blocks(init_pos, frame, commands, count_correct, minutes=2.0, max_times=300,
                    max_states=200000, log=None):
    """
    Take one block out of the plan and put it back at the moment (between the
    cube's previous and next block) where its shortest path is shortest;
    blocks that become illegal are repaired. Blocks that are much longer than
    the L1 distance they cover are tried first.
    """
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)
    origin = FastCubes(init_pos, frame_points=frame).origin
    tried = set()
    improved = True
    while improved and time.time() < deadline:
        improved = False
        ends = _end_cells(init_pos, frame, commands)
        blocks = _blocks(commands)
        sim = FastCubes(init_pos, frame_points=frame)
        cand = []
        for s0, e0, c in blocks:
            st = np.array(sim.pos[c])
            for i in range(s0, e0):
                sim.move(*commands[i])
            waste = (e0 - s0) - int(np.abs(np.array(ends[e0 - 1]) - st).sum())
            if waste > 0:
                cand.append((-waste, s0, e0, c))
        cand.sort()
        for _, s0, e0, c in cand:
            if time.time() > deadline:
                break
            key = (c, ends[e0 - 1], tuple(commands[s0:e0]))
            if key in tried:
                continue
            tried.add(key)
            idx = [i for i in range(len(commands)) if not s0 <= i < e0]
            fixed = _repair(init_pos, frame, [commands[i] for i in idx], [ends[i] for i in idx], max_states)
            if fixed is None:
                continue
            rest, rest_ends = fixed
            mine = [i for i, (x, _) in enumerate(rest) if x == c]
            # previous / next block of the same cube in the repaired plan
            n_before = sum(1 for i in range(s0) if commands[i][0] == c)
            t_min = mine[n_before - 1] + 1 if n_before > 0 else 0
            t_max = mine[n_before] if n_before < len(mine) else len(rest)
            found = _best_insertion(init_pos, frame, rest, c, [np.array(ends[e0 - 1]) + origin],
                                    max_times, max_states, t_min, t_max)
            if found is None:
                continue
            _, t, _, path = found
            cand_cmds = rest[:t] + [(c, m) for m in path] + rest[t:]
            cand_ends = rest_ends[:t] + [ends[e0 - 1]] * len(path) + rest_ends[t:]
            fixed = _repair(init_pos, frame, cand_cmds, cand_ends, max_states)
            if fixed is None or len(fixed[0]) >= len(commands):
                continue
            if _check(init_pos, frame, fixed[0], need, count_correct):
                if log:
                    log(f"  reinsert block of cube {c} ({e0 - s0} moves): {len(commands)} -> {len(fixed[0])} commands")
                commands = fixed[0]
                improved = True
                break
    return commands


def assign_goals(init_pos, frame, commands, types, count_correct, minutes=2.0, max_len=12,
                 max_states=200000, log=None):
    """
    Optimal (Hungarian) reassignment of the end cells of the last blocks, per
    cube type, on the L1 distance from where each cube stands when its last
    block starts. The permutation splits into cycles; each cycle (of any
    length up to max_len) is applied at once with block repair and kept if
    the plan gets shorter.
    """
    from scipy.optimize import linear_sum_assignment
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)
    types = np.asarray(types)
    tried = set()
    improved = True
    while improved and time.time() < deadline:
        improved = False
        ends = _end_cells(init_pos, frame, commands)
        last = {}
        for s0, e0, c in _blocks(commands):
            last[c] = (s0, e0)
        sim = FastCubes(init_pos, frame_points=frame)
        start_of = {}
        for i, (c, m) in enumerate(commands):
            if i == last[c][0]:
                start_of[c] = np.array(sim.pos[c])
            sim.move(c, m)
        cycles = []
        for t in set(int(types[c]) for c in last):
            group = [c for c in sorted(last) if int(types[c]) == t]
            st = np.array([start_of[c] for c in group])
            en = np.array([ends[last[c][1] - 1] for c in group])
            cost = np.array([last[c][1] - last[c][0] for c in group])
            cross = np.abs(st[:, None, :] - en[None, :, :]).sum(axis=2)
            # moves already spent are the cost of keeping the own goal
            m = cross.copy()
            m[np.arange(len(group)), np.arange(len(group))] = np.minimum(cost, cross.diagonal())
            _, perm = linear_sum_assignment(m)
            seen = set()
            for a in range(len(group)):
                if a in seen or perm[a] == a:
                    continue
                cyc = [a]
                seen.add(a)
                x = perm[a]
                while x != a:
                    cyc.append(x)
                    seen.add(x)
                    x = perm[x]
                if len(cyc) <= max_len:
                    gain = sum(cost[x] - cross[x, perm[x]] for x in cyc)
                    cycles.append((-int(gain), [(group[x], group[perm[x]]) for x in cyc]))
                    continue
                # long cycle: windows of it, closed by the last cube taking the first cube's cell
                for i in range(len(cyc)):
                    for L in range(2, max_len + 1):
                        w = [cyc[(i + k) % len(cyc)] for k in range(L)]
                        pairs = [(w[k], w[k + 1]) for k in range(L - 1)] + [(w[-1], w[0])]
                        gain = sum(cost[x] - cross[x, y] for x, y in pairs)
                        if gain > 0:
                            cycles.append((-int(gain), [(group[x], group[y]) for x, y in pairs]))
        cycles.sort(key=lambda z: z[0])
        for gain, cyc in cycles:
            if time.time() > deadline:
                break
            key = tuple(sorted(cyc))
            if key in tried or any(a not in last or b_ not in last for a, b_ in cyc):
                continue
            tried.add(key)
            new_ends = list(ends)
            for a, b_ in cyc:  # a takes b's end cell
                for i in range(*last[a]):
                    new_ends[i] = ends[last[b_][1] - 1]
            fixed = _repair(init_pos, frame, commands, new_ends, max_states)
            if fixed is None or len(fixed[0]) >= len(commands):
                continue
            if _check(init_pos, frame, fixed[0], need, count_correct):
                if log:
                    log(f"  assignment cycle of {len(cyc)} cubes (estimated gain {-gain}): "
                        f"{len(commands)} -> {len(fixed[0])} commands")
                commands = fixed[0]
                improved = True
                break
    return commands


def ruin_recreate(init_pos, frame, commands, types, count_correct, minutes=2.0, group=4,
                  max_times=300, seed=0, max_states=200000, log=None):
    """
    Large neighbourhood search on a finished plan ("ruin and recreate").

    A group of cubes of one type, each moving in a single block, with final
    cells close to each other, is taken out of the plan completely (they stay
    on their start cells). Then they are put back one by one: every cube may
    take any of the freed final cells, at any moment of the plan, whichever
    gives the shortest path. This combines retargeting (which cell) and
    retiming (when) for several cubes at once. The new plan is verified by a
    full replay and kept if it is legal, keeps every correct cube and is shorter.
    """
    rng = np.random.default_rng(seed)
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)
    types = np.asarray(types)
    steps = accepted = 0
    blocks = _blocks(commands)
    while time.time() < deadline:
        count = {}
        for s, e, c in blocks:
            count[c] = count.get(c, 0) + 1
        single = {}
        sim = FastCubes(init_pos, frame_points=frame)
        for s, e, c in blocks:
            a = sim.positions()[c].copy()
            for x, m in commands[s:e]:
                sim.move(x, m)
            if count[c] == 1:
                single[c] = (s, e, a, sim.positions()[c].copy())
        cubes = list(single)
        changed = False
        while time.time() < deadline and not changed:
            steps += 1
            a = cubes[int(rng.integers(len(cubes)))]
            same = [c for c in cubes if types[c] == types[a]]
            fa = single[a][3]
            same.sort(key=lambda c: np.abs(single[c][3] - fa).sum() + rng.random())
            chosen = same[:group]
            if len(chosen) < 2:
                continue
            old = sum(single[c][1] - single[c][0] for c in chosen)
            removed = set()
            for c in chosen:
                removed.update(range(single[c][0], single[c][1]))
            rest = [cmd for i, cmd in enumerate(commands) if i not in removed]
            targets = [single[c][3] for c in chosen]
            order = sorted(chosen, key=lambda c: single[c][0] + rng.integers(-50, 51))
            total, ok = 0, True
            for c in order:
                found = _best_insertion(init_pos, frame, rest, c, targets, max_times, max_states)
                if found is None:
                    ok = False
                    break
                length, t, g, path = found
                total += length
                if total >= old:
                    ok = False
                    break
                rest = rest[:t] + [(c, m) for m in path] + rest[t:]
                targets = [x for x in targets if not np.array_equal(x, g)]
            if not ok:
                continue
            result = replay(init_pos, frame, rest)
            if result is not None and count_correct(result) >= need and len(rest) < len(commands):
                accepted += 1
                if log:
                    log(f"  ruin & recreate {len(chosen)} cubes: {old} -> {total} moves; "
                        f"{len(commands)} -> {len(rest)} commands")
                commands = rest
                blocks = _blocks(commands)
                changed = True
    if log:
        log(f"  ruin & recreate: {steps} steps, {accepted} accepted")
    return commands


def prune(init_pos, frame, commands, count_correct, minutes=2.0, log=None):
    """Return a shorter plan with at least as many correct cubes as the input plan."""
    deadline = time.time() + minutes * 60
    final = replay(init_pos, frame, commands)
    if final is None:
        return commands
    need = count_correct(final)

    def still_good(candidate):
        result = replay(init_pos, frame, candidate)
        return result is not None and count_correct(result) >= need

    while time.time() < deadline:
        groups = sorted(excursions(init_pos, frame, commands), key=len)
        if not groups:
            break
        removed = set()
        stack = [groups]
        while stack and time.time() < deadline:
            part = stack.pop()
            trial = removed | {i for g in part for i in g}
            candidate = [cmd for i, cmd in enumerate(commands) if i not in trial]
            if still_good(candidate):
                removed = trial
            elif len(part) > 1:
                mid = len(part) // 2
                stack.append(part[mid:])
                stack.append(part[:mid])
        if not removed:
            break
        commands = [cmd for i, cmd in enumerate(commands) if i not in removed]
        if log:
            log(f"  prune: removed {len(removed)} commands -> {len(commands)}")
    return commands
