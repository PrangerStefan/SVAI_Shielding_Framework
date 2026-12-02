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


def _mode(env) -> str:
    mode = getattr(env, "agent_mode", None)
    if mode not in {"cardinal", "omnidirectional"}:
        raise ValueError(f"Unsupported agent_mode: {mode}")
    return mode


class PathPlanner:
    """
    Static shortest-path planner.

    Cardinal mode:
        graph nodes are (x, y)

    Omnidirectional mode:
        graph nodes are (x, y, dir)
        with edges for left / right / forward
    """

    def __init__(self, grid, mode: str):
        self.grid = grid
        self.mode = mode
        self.width = grid.width
        self.height = grid.height
        self.num_cells = self.width * self.height

        self.walkable = np.zeros((self.width, self.height), dtype=bool)
        for x in range(self.width):
            for y in range(self.height):
                self.walkable[x, y] = self._is_walkable_static(x, y)

        self.cardinal_graph = self._build_cardinal_graph()
        self.cardinal_graph_rev = self.cardinal_graph.transpose().tocsr()

        self.omni_graph = None
        self.omni_graph_rev = None
        if self.mode == "omnidirectional":
            self.omni_graph = self._build_omni_graph()
            self.omni_graph_rev = self.omni_graph.transpose().tocsr()

        self._cardinal_cache: dict[tuple[int, int], np.ndarray] = {}
        self._omni_cache: dict[tuple[int, int], np.ndarray] = {}

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def _is_walkable_static(self, x: int, y: int) -> bool:
        if not self._in_bounds(x, y):
            return False

        tile = self.grid.get(x, y)
        return tile is None or (tile.can_overlap() and not isinstance(tile, Lava))

    def _cell_index(self, x: int, y: int) -> int:
        return y * self.width + x

    def _state_index(self, x: int, y: int, direction: int) -> int:
        return direction * self.num_cells + self._cell_index(x, y)

    def _build_cardinal_graph(self) -> csr_array:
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

    def _build_omni_graph(self) -> csr_array:
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []

        for x in range(self.width):
            for y in range(self.height):
                if not self.walkable[x, y]:
                    continue

                for direction in range(4):
                    src = self._state_index(x, y, direction)

                    # turn left
                    rows.append(src)
                    cols.append(self._state_index(x, y, (direction - 1) % 4))
                    data.append(1.0)

                    # turn right
                    rows.append(src)
                    cols.append(self._state_index(x, y, (direction + 1) % 4))
                    data.append(1.0)

                    # move forward
                    dx, dy = DIR_TO_VEC[direction]
                    nx, ny = x + int(dx), y + int(dy)
                    if self._in_bounds(nx, ny) and self.walkable[nx, ny]:
                        rows.append(src)
                        cols.append(self._state_index(nx, ny, direction))
                        data.append(1.0)

        size = 4 * self.num_cells
        return csr_array((data, (rows, cols)), shape=(size, size))

    def _cardinal_distances(self, goal_pos: tuple[int, int]) -> np.ndarray:
        goal_pos = tuple(goal_pos)

        if goal_pos not in self._cardinal_cache:
            gx, gy = goal_pos
            if not self._is_walkable_static(gx, gy):
                self._cardinal_cache[goal_pos] = np.full(self.num_cells, np.inf)
            else:
                goal_idx = self._cell_index(gx, gy)
                dist = shortest_path(
                    self.cardinal_graph_rev,
                    directed=True,
                    indices=goal_idx,
                    return_predecessors=False,
                )
                self._cardinal_cache[goal_pos] = np.asarray(dist, dtype=float).reshape(-1)

        return self._cardinal_cache[goal_pos]

    def _omni_distances(self, goal_pos: tuple[int, int]) -> np.ndarray:
        goal_pos = tuple(goal_pos)

        if goal_pos not in self._omni_cache:
            gx, gy = goal_pos
            if not self._is_walkable_static(gx, gy):
                self._omni_cache[goal_pos] = np.full(4 * self.num_cells, np.inf)
            else:
                goal_indices = [self._state_index(gx, gy, d) for d in range(4)]
                dist = shortest_path(
                    self.omni_graph_rev,
                    directed=True,
                    indices=goal_indices,
                    return_predecessors=False,
                )
                self._omni_cache[goal_pos] = np.min(np.asarray(dist, dtype=float), axis=0)

        return self._omni_cache[goal_pos]

    def _occupied_positions(
        self,
        env,
        self_pos: tuple[int, int],
        goal_pos: tuple[int, int],
        allow_goal_occupied: bool,
    ) -> set[tuple[int, int]]:
        occupied: set[tuple[int, int]] = set()

        if hasattr(env, "agent_pos") and tuple(env.agent_pos) != tuple(self_pos):
            occupied.add(tuple(env.agent_pos))

        adversaries = getattr(env, "adversaries", [])
        if isinstance(adversaries, dict):
            adversaries = adversaries.values()

        for adversary in adversaries:
            pos = tuple(getattr(adversary, "adversary_pos", (-1, -1)))
            if pos != tuple(self_pos):
                occupied.add(pos)

        if allow_goal_occupied:
            occupied.discard(tuple(goal_pos))

        return occupied

    def next_action(
        self,
        pos: tuple[int, int],
        direction: int,
        goal_pos: tuple[int, int],
        env,
        *,
        allow_goal_occupied: bool = False,
    ):
        pos = tuple(int(v) for v in pos)
        goal_pos = tuple(int(v) for v in goal_pos)

        if self.mode == "cardinal":
            return self._next_cardinal_action(
                pos, goal_pos, env, allow_goal_occupied=allow_goal_occupied
            )

        return self._next_omni_action(
            pos, direction, goal_pos, env, allow_goal_occupied=allow_goal_occupied
        )

    def _next_cardinal_action(
        self,
        pos: tuple[int, int],
        goal_pos: tuple[int, int],
        env,
        *,
        allow_goal_occupied: bool,
    ):
        dist = self._cardinal_distances(goal_pos)
        current_idx = self._cell_index(*pos)
        current_dist = dist[current_idx]

        if not np.isfinite(current_dist):
            return None

        occupied = self._occupied_positions(
            env, pos, goal_pos, allow_goal_occupied=allow_goal_occupied
        )

        best_action = None
        best_dist = current_dist

        for dir_idx, (dx, dy) in enumerate(DIR_TO_VEC):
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
                best_action = getattr(env.actions, _CARDINAL_ACTION_NAMES[dir_idx])

        return best_action

    def _next_omni_action(
        self,
        pos: tuple[int, int],
        direction: int,
        goal_pos: tuple[int, int],
        env,
        *,
        allow_goal_occupied: bool,
    ):
        dist = self._omni_distances(goal_pos)
        current_idx = self._state_index(pos[0], pos[1], direction)
        current_dist = dist[current_idx]

        if not np.isfinite(current_dist):
            return None

        occupied = self._occupied_positions(
            env, pos, goal_pos, allow_goal_occupied=allow_goal_occupied
        )

        candidates: list[tuple[float, int, object]] = []

        # Prefer forward on ties, then left, then right
        dx, dy = DIR_TO_VEC[direction]
        nx, ny = pos[0] + int(dx), pos[1] + int(dy)
        if self._in_bounds(nx, ny) and self.walkable[nx, ny] and (nx, ny) not in occupied:
            next_idx = self._state_index(nx, ny, direction)
            next_dist = dist[next_idx]
            if np.isfinite(next_dist) and next_dist < current_dist:
                candidates.append((next_dist, 0, env.actions.forward))

        left_dir = (direction - 1) % 4
        left_idx = self._state_index(pos[0], pos[1], left_dir)
        left_dist = dist[left_idx]
        if np.isfinite(left_dist) and left_dist < current_dist:
            candidates.append((left_dist, 1, env.actions.left))

        right_dir = (direction + 1) % 4
        right_idx = self._state_index(pos[0], pos[1], right_dir)
        right_dist = dist[right_idx]
        if np.isfinite(right_dist) and right_dist < current_dist:
            candidates.append((right_dist, 2, env.actions.right))

        if not candidates:
            return None

        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2]


class Task(ABC):
    @abstractmethod
    def completed(self, pos, direction, carrying, env) -> bool:
        raise NotImplementedError

    @abstractmethod
    def get_best_action(self, pos, direction, carrying, env, planner: PathPlanner):
        raise NotImplementedError

    @abstractmethod
    def __repr__(self) -> str:
        raise NotImplementedError


class GoTo(Task):
    def __init__(self, goal_position: tuple[int, int]):
        self.goal_position = tuple(goal_position)

    def completed(self, pos, direction, carrying, env) -> bool:
        return tuple(pos) == self.goal_position

    def get_best_action(self, pos, direction, carrying, env, planner: PathPlanner):
        if self.completed(pos, direction, carrying, env):
            return None
        return planner.next_action(tuple(pos), direction, self.goal_position, env)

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

    def get_best_action(self, pos, direction, carrying, env, planner: PathPlanner):
        if self.duration != 0:
            self.steps += 1

        return planner.next_action(
            tuple(pos),
            direction,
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

    def get_best_action(self, pos, direction, carrying, env, planner: PathPlanner):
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

    def get_best_action(self, pos, direction, carrying, env, planner: PathPlanner):
        if self.duration != 0:
            self.steps += 1

        mode = _mode(env)
        if mode == "cardinal":
            choices = [
                env.actions.east,
                env.actions.south,
                env.actions.west,
                env.actions.north,
            ]
        else:
            choices = [
                env.actions.left,
                env.actions.right,
                env.actions.forward,
            ]

        return choices[np.random.randint(len(choices))]

    def __repr__(self) -> str:
        return f"Task: DoRandom(duration={self.duration})"


class TaskManager:
    def __init__(self, tasks: Iterable[Task], repeating: bool = False):
        self.repeating = repeating
        self.tasks = deque(tasks) if repeating else list(tasks)

        self._planner: PathPlanner | None = None
        self._planner_key: tuple[object, int, int, str] | None = None

    def _ensure_planner(self, env) -> PathPlanner:
        key = (id(env.grid), env.grid.width, env.grid.height, _mode(env))

        if self._planner is None or self._planner_key != key:
            self._planner = PathPlanner(env.grid, _mode(env))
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

        return self.tasks[0].get_best_action(pos, direction, carrying, env, planner)
