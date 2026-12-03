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
