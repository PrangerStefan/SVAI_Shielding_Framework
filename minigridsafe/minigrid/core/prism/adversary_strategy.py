"""
Strategy mode (MDP): the adversary executes its complete task plan.

The module mirrors ``Adversary.step`` / ``TaskManager.get_best_action``:

* ``taskAdv<Name>`` is the index of the plan's front task (for a repeating
  plan the original index of the task at the front of the rotation; for a
  non-repeating plan ``len(plan)`` means "plan finished, stay put").
* ``stepsAdv<Name>`` counts the steps spent on the front task, for tasks with
  a ``duration`` (DoNothing, FollowPlayer, DoRandom).
* One PRISM transition is one adversary step: tasks that are already complete
  (GoTo at its goal, durations elapsed) are skipped, then the first incomplete
  task acts.  GoTo / FollowPlayer pick the greedy BFS direction (same tie
  breaking as ``CardinalPlanner.next_action``), DoRandom picks one of the four
  moves uniformly, DoNothing stays.  The chosen move is executed with the same
  semantics as a free adversary (slipping, walls, lava, other adversaries).

Known approximation: ``CardinalPlanner`` avoids cells occupied by *other*
adversaries when planning; that dynamic dependency is not encoded (a warning
is emitted when several adversaries plan with GoTo/FollowPlayer).
"""
from __future__ import annotations

import warnings

import numpy as np

from .adversary_module import (
    _adversary_blocked,
    _move_update,
    _other_adversary_at_target,
    _turn_of,
    fold_blocked,
)
from .formulas import cell_disjunction
from .ir import AdversarySpec, GridPos, GridSpec, InitialStates, PlanTask, var_init
from .restrictions import DIR_TO_DELTA
from .slippery_module import _action_values, _format_prob

# (dx, dy) for east / south / west / north: the tie-breaking order of CardinalPlanner
_DIRS: list[tuple[int, int]] = [(1, 0), (0, 1), (-1, 0), (0, -1)]
_DELTA_TO_DIR = {delta: name for name, delta in DIR_TO_DELTA.items()}
_STAY = ((0, 0), 1.0)


def _counts_steps(task: PlanTask) -> bool:
    """Does the task keep a step counter (and complete when it elapses)?"""
    return task.kind != "GoTo" and task.duration > 0


def _best_step(planner, goal: tuple[int, int], pos: tuple[int, int]):
    """Greedy BFS step from ``pos`` towards ``goal`` (mirrors CardinalPlanner.next_action)."""
    if pos == goal:
        return None
    dist = planner._distances_to_goal(goal)
    cur = dist[planner._cell_index(*pos)]
    if not np.isfinite(cur):
        return None
    best, delta = cur, None
    for dx, dy in _DIRS:
        nx, ny = pos[0] + dx, pos[1] + dy
        if 0 <= nx < planner.width and 0 <= ny < planner.height and planner.walkable[nx, ny]:
            nd = dist[planner._cell_index(nx, ny)]
            if np.isfinite(nd) and nd < best:
                best, delta = nd, (dx, dy)
    return None if delta is None else _DELTA_TO_DIR[delta]


def _key(dist: dict) -> tuple:
    return tuple(sorted((k, round(float(v), 12)) for k, v in dist.items()))


def build_adversary_module_strategy(
    spec: GridSpec,
    adv_spec: AdversarySpec,
    *,
    agent_name: str = "Agent",
    initial_states: InitialStates = "all",
) -> str:
    from minigrid.core.cardinal_task_manager import CardinalPlanner

    name = adv_spec.name
    turn = _turn_of(spec, adv_spec)
    plan = adv_spec.plan
    n_tasks = len(plan)
    repeating = adv_spec.repeating
    terminal = f"{agent_name}IsTerminal"
    ag_x, ag_y = f"x{agent_name}", f"y{agent_name}"
    task_var, steps_var = f"taskAdv{name}", f"stepsAdv{name}"
    action = f"Adv{name}_Step"

    if any(t.kind == "unknown" for t in plan):
        warnings.warn(
            f"Adversary '{name}' has custom tasks that cannot be encoded; "
            "they are exported as 'stay in place, never complete'.",
            stacklevel=3,
        )
    if len(spec.adversaries) > 1 and any(t.kind in ("GoTo", "FollowPlayer") for t in plan):
        warnings.warn(
            f"Strategy-mode adversary '{name}': planning around other adversaries "
            "(CardinalPlanner occupancy) is not encoded.",
            stacklevel=3,
        )

    planner = CardinalPlanner(spec.env.grid)
    x_min, x_max, y_min, y_max = spec.walkable_bounds
    cells = [(x, y) for x in range(x_min, x_max + 1) for y in range(y_min, y_max + 1)]
    slippery = spec.all_slippery
    action_values = _action_values(spec.env.actions)
    max_duration = max((t.duration for t in plan if _counts_steps(t)), default=0)
    use_steps = max_duration > 0
    task_hi = n_tasks - 1 if repeating else n_tasks  # non-repeating: n_tasks == finished

    # ---- movement distributions (same semantics as a free adversary) --------
    move_cache: dict[tuple, dict] = {}

    def move_dist(pos: tuple[int, int], direction: str) -> dict:
        ck = (pos, direction)
        if ck not in move_cache:
            if GridPos(*pos) in slippery:
                tile = spec.pos_to_tile[GridPos(*pos)]
                raw = tile.transition_distribution(
                    action_values[direction], env=spec.env, pos=pos, mode="move"
                )
                move_cache[ck] = fold_blocked(spec, GridPos(*pos), raw)
            else:
                dx, dy = DIR_TO_DELTA[direction]
                blocked = _adversary_blocked(spec, pos[0] + dx, pos[1] + dy)
                move_cache[ck] = {(0, 0): 1.0} if blocked else {(dx, dy): 1.0}
        return move_cache[ck]

    def random_dist(pos: tuple[int, int]) -> dict:
        out: dict = {}
        for direction in DIR_TO_DELTA:
            for delta, p in move_dist(pos, direction).items():
                out[delta] = out.get(delta, 0.0) + 0.25 * p
        return out

    # ---- Python's "skip completed tasks, then act" loop ---------------------
    def resolve(i: int, steps: int, pos: tuple[int, int]):
        """Returns ("exhausted",), ("loop",) or ("act", task index, steps)."""
        skipped = 0
        while True:
            if i >= n_tasks:
                return ("exhausted",)
            task = plan[i]
            if task.kind == "GoTo":
                completed = pos == (task.goal.x, task.goal.y)
            else:
                completed = task.duration > 0 and steps >= task.duration
            if not completed:
                return ("act", i, steps)
            skipped += 1
            if repeating:
                if skipped > n_tasks:
                    return ("loop",)  # every task complete: Python would spin forever
                i = (i + 1) % n_tasks
            else:
                i += 1
            steps = 0

    def step_classes(i: int):
        """(guard, representative steps, known steps value or None)."""
        if not use_steps or i >= n_tasks or not _counts_steps(plan[i]):
            return [(None, 0, 0)]
        d = plan[i].duration
        return [(f"{steps_var}={s}", s, s) for s in range(d)] + [(f"{steps_var}>={d}", d, None)]

    lines = [
        f"module Adv{name}",
        f"    xAdv{name} : [{x_min}..{x_max}]{var_init(adv_spec.start.x, initial_states)};",
        f"    yAdv{name} : [{y_min}..{y_max}]{var_init(adv_spec.start.y, initial_states)};",
        f"    {task_var} : [0..{task_hi}]{var_init(0, initial_states)};",
    ]
    if use_steps:
        lines.append(f"    {steps_var} : [0..{max_duration}]{var_init(0, initial_states)};")
    lines.append("")

    def emit(i, guard_steps, known, groups):
        for (dist_key, new_task, new_steps, agent), cell_set in sorted(
            groups.items(), key=lambda kv: (min(kv[1]), kv[0][3] or (-1, -1))
        ):
            guard = [f"turn={turn}", f"!{terminal}", f"{task_var}={i}"]
            if guard_steps:
                guard.append(guard_steps)
            guard.append(f"({cell_disjunction({GridPos(*c) for c in cell_set}, x_var=f'xAdv{name}', y_var=f'yAdv{name}')})")
            if agent is not None:
                guard.append(f"{ag_x}={agent[0]} & {ag_y}={agent[1]}")
            assigns = []
            if new_task != i:
                assigns.append(f"({task_var}'={new_task})")
            if use_steps and new_steps is not None and new_steps != known:
                assigns.append(f"({steps_var}'={new_steps})")
            branches = []
            for (dx, dy), p in dist_key:
                parts = []
                if (dx, dy) != (0, 0):
                    other = _other_adversary_at_target(spec, name, dx, dy)
                    parts.append(_move_update(name, dx, dy, other))
                parts.extend(assigns)
                branches.append((p, " & ".join(parts) if parts else "true"))
            if len(branches) == 1:
                update = branches[0][1]
            else:
                update = " +\n        ".join(f"{_format_prob(p)} : {u}" for p, u in branches)
            lines.append(f"    [{action}] {' & '.join(guard)} ->\n        {update};")

    stay_key = _key({(0, 0): 1.0})
    for i in range(n_tasks + (0 if repeating else 1)):
        for guard_steps, s_repr, known in step_classes(i):
            groups: dict = {}
            for pos in cells:
                res = resolve(i, s_repr, pos)
                if res[0] == "exhausted":
                    key = (stay_key, n_tasks, 0, None)
                    groups.setdefault(key, set()).add(pos)
                    continue
                if res[0] == "loop":
                    groups.setdefault((stay_key, i, None, None), set()).add(pos)
                    continue
                _, ei, es = res
                task = plan[ei]
                new_steps = es + 1 if _counts_steps(task) else 0
                if task.kind == "GoTo":
                    direction = _best_step(planner, (task.goal.x, task.goal.y), pos)
                    dist = move_dist(pos, direction) if direction else {(0, 0): 1.0}
                    groups.setdefault((_key(dist), ei, new_steps, None), set()).add(pos)
                elif task.kind == "FollowPlayer":
                    for agent in cells:
                        direction = _best_step(planner, agent, pos)
                        dist = move_dist(pos, direction) if direction else {(0, 0): 1.0}
                        groups.setdefault((_key(dist), ei, new_steps, agent), set()).add(pos)
                elif task.kind == "DoRandom":
                    groups.setdefault((_key(random_dist(pos)), ei, new_steps, None), set()).add(pos)
                else:  # DoNothing / unknown: stay (and keep counting)
                    groups.setdefault((stay_key, ei, new_steps, None), set()).add(pos)
            emit(i, guard_steps, known, groups)

    # Game over: keep the turn cycle alive with a self-loop
    lines.append(f"    [{action}] turn={turn} & {terminal} -> true;")
    lines.append("endmodule")
    return "\n".join(lines)
