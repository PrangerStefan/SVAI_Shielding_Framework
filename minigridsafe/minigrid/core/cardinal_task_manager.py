from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import Iterable

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import shortest_path

from minigrid.core.constants import DIR_TO_VEC
from minigrid.core.world_object import Lava


_CARDINAL_ACTION_NAMES = ("east", "south", "west", "north")


def _iter_adversaries(env):
    adversaries = getattr(env, "adversaries", [])
    if isinstance(adversaries, dict):
        return adversaries.values()
    return adversaries


class CardinalPlanner:
    """
    Static shortest-path planner for cardinal movement.

    Nodes are grid cells (x, y).
    Edges are the four cardinal moves on statically traversable cells.
    Dynamic blockers (agent / adversaries) are handled when selecting
    the next action, not in the cached graph.
    """

    def __init__(self, grid):
        self.grid = grid
        self.width = grid.width
        self.height = grid.height
        self.num_cells = self.width * self.height

        self.walkable = np.zeros((self.width, self.height), dtype=bool)
        for x in range(self.width):
            for y in range(self.height):
                self.walkable[x, y] = self._is_walkable_static(x, y)

        self.graph = self._build_graph()
        self.graph_rev = self.graph.transpose().tocsr()

        self._distance_cache: dict[tuple[int, int], np.ndarray] = {}

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def _is_walkable_static(self, x: int, y: int) -> bool:
        if not self._in_bounds(x, y):
            return False

        tile = self.grid.get(x, y)
        return tile is None or (tile.can_overlap() and not isinstance(tile, Lava))

    def _cell_index(self, x: int, y: int) -> int:
        return y * self.width + x

    def _build_graph(self) -> csr_array:
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []

        for x in range(self.width):
            for y in range(self.height):
                if not self.walkable[x, y]:
                    continue

                src = self._cell_index(x, y)

                for dx, dy in DIR_TO_VEC:
                    nx, ny = x + int(dx), y + int(dy)
                    if self._in_bounds(nx, ny) and self.walkable[nx, ny]:
                        rows.append(src)
                        cols.append(self._cell_index(nx, ny))
                        data.append(1.0)

        return csr_array((data, (rows, cols)), shape=(self.num_cells, self.num_cells))

    def _distances_to_goal(self, goal_pos: tuple[int, int]) -> np.ndarray:
        goal_pos = tuple(goal_pos)

        if goal_pos not in self._distance_cache:
            gx, gy = goal_pos

            if not self._is_walkable_static(gx, gy):
                self._distance_cache[goal_pos] = np.full(self.num_cells, np.inf)
            else:
                goal_idx = self._cell_index(gx, gy)
                dist = shortest_path(
                    self.graph_rev,
                    directed=True,
                    indices=goal_idx,
                    return_predecessors=False,
                )
                self._distance_cache[goal_pos] = np.asarray(dist, dtype=float).reshape(-1)

        return self._distance_cache[goal_pos]

    def _occupied_positions(
        self,
        env,
        self_pos: tuple[int, int],
        goal_pos: tuple[int, int],
        allow_goal_occupied: bool,
    ) -> set[tuple[int, int]]:
        occupied: set[tuple[int, int]] = set()

        # Agent is not treated as an obstacle — adversaries can move into the
        # agent's cell (collision is detected after the step).

        for adversary in _iter_adversaries(env):
            pos = tuple(getattr(adversary, "adversary_pos", (-1, -1)))
            if pos != tuple(self_pos):
                occupied.add(pos)

        if allow_goal_occupied:
            occupied.discard(tuple(goal_pos))

        return occupied

    def next_action(
        self,
        pos: tuple[int, int],
        goal_pos: tuple[int, int],
        env,
        *,
        allow_goal_occupied: bool = False,
    ):
        pos = tuple(int(v) for v in pos)
        goal_pos = tuple(int(v) for v in goal_pos)

        if pos == goal_pos:
            return None

        dist = self._distances_to_goal(goal_pos)
        current_idx = self._cell_index(*pos)
        current_dist = dist[current_idx]

        if not np.isfinite(current_dist):
            return None

        occupied = self._occupied_positions(
            env,
            self_pos=pos,
            goal_pos=goal_pos,
            allow_goal_occupied=allow_goal_occupied,
        )

        best_action = None
        best_dist = current_dist

        for action_idx, action_name in enumerate(_CARDINAL_ACTION_NAMES):
            dx, dy = DIR_TO_VEC[action_idx]
            nx, ny = pos[0] + int(dx), pos[1] + int(dy)

            if not self._in_bounds(nx, ny):
                continue
            if not self.walkable[nx, ny]:
                continue
            if (nx, ny) in occupied:
                continue

            next_dist = dist[self._cell_index(nx, ny)]
            if np.isfinite(next_dist) and next_dist < best_dist:
                best_dist = next_dist
                best_action = getattr(env.actions, action_name)

        return best_action


class Task(ABC):
    @abstractmethod
    def completed(self, pos, direction, carrying, env) -> bool:
        raise NotImplementedError

    @abstractmethod
    def get_best_action(self, pos, direction, carrying, env, planner: CardinalPlanner):
        raise NotImplementedError

    @abstractmethod
    def __repr__(self) -> str:
        raise NotImplementedError


class GoTo(Task):
    def __init__(self, goal_position: tuple[int, int]):
        self.goal_position = tuple(goal_position)

    def completed(self, pos, direction, carrying, env) -> bool:
        return tuple(pos) == self.goal_position

    def get_best_action(self, pos, direction, carrying, env, planner: CardinalPlanner):
        if self.completed(pos, direction, carrying, env):
            return None
        return planner.next_action(tuple(pos), self.goal_position, env)

    def __repr__(self) -> str:
        return f"Task: GoTo(goal_position={self.goal_position})"


class FollowPlayer(Task):
    def __init__(self, duration: int = 0):
        self.duration = duration
        self.steps = 0

    def completed(self, pos, direction, carrying, env) -> bool:
        if self.duration == 0:
            return False
        return self.steps >= self.duration

    def reset_steps(self) -> None:
        self.steps = 0

    def get_best_action(self, pos, direction, carrying, env, planner: CardinalPlanner):
        if self.duration != 0:
            self.steps += 1

        return planner.next_action(
            tuple(pos),
            tuple(env.agent_pos),
            env,
            allow_goal_occupied=True,
        )

    def __repr__(self) -> str:
        return f"Task: FollowPlayer(duration={self.duration})"


class DoNothing(Task):
    def __init__(self, duration: int = 0):
        self.duration = duration
        self.steps = 0

    def completed(self, pos, direction, carrying, env) -> bool:
        if self.duration == 0:
            return False
        return self.steps >= self.duration

    def reset_steps(self) -> None:
        self.steps = 0

    def get_best_action(self, pos, direction, carrying, env, planner: CardinalPlanner):
        if self.duration != 0:
            self.steps += 1
        return None

    def __repr__(self) -> str:
        return f"Task: DoNothing(duration={self.duration})"


class DoRandom(Task):
    def __init__(self, duration: int = 0):
        self.duration = duration
        self.steps = 0

    def completed(self, pos, direction, carrying, env) -> bool:
        if self.duration == 0:
            return False
        return self.steps >= self.duration

    def reset_steps(self) -> None:
        self.steps = 0

    def get_best_action(self, pos, direction, carrying, env, planner: CardinalPlanner):
        if self.duration != 0:
            self.steps += 1

        choices = [
            env.actions.east,
            env.actions.south,
            env.actions.west,
            env.actions.north,
        ]
        return choices[np.random.randint(len(choices))]

    def __repr__(self) -> str:
        return f"Task: DoRandom(duration={self.duration})"


class TaskManager:
    def __init__(self, tasks: Iterable[Task], repeating: bool = False):
        self.repeating = repeating
        self.tasks = deque(tasks) if repeating else list(tasks)

        self._planner: CardinalPlanner | None = None
        self._planner_key: tuple[int, int, int] | None = None

    def _ensure_planner(self, env) -> CardinalPlanner:
        key = (id(env.grid), env.grid.width, env.grid.height)
        if self._planner is None or self._planner_key != key:
            self._planner = CardinalPlanner(env.grid)
            self._planner_key = key
        return self._planner

    def _reset_task_if_needed(self, task: Task) -> None:
        if hasattr(task, "reset_steps"):
            task.reset_steps()

    def append_task(self, task: Task) -> None:
        self.tasks.append(task)

    def insert_task(self, task: Task, position: int) -> None:
        if isinstance(self.tasks, deque):
            items = list(self.tasks)
            items.insert(position, task)
            self.tasks = deque(items)
        else:
            self.tasks.insert(position, task)

    def get_best_action(self, pos, direction, carrying, env):
        planner = self._ensure_planner(env)

        while self.tasks and self.tasks[0].completed(pos, direction, carrying, env):
            if self.repeating:
                done_task = self.tasks.popleft()
                self._reset_task_if_needed(done_task)
                self.tasks.append(done_task)
            else:
                self.tasks.pop(0)

        if not self.tasks:
            return None

        return self.tasks[0].get_best_action(
            pos,
            direction,
            carrying,
            env,
            planner,
        )
