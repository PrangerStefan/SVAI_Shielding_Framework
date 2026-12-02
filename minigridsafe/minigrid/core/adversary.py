from __future__ import annotations

import math

import numpy as np

import minigrid.core.cardinal_task_manager as cardinal_tm
import minigrid.core.omnidirectional_task_manager as omni_tm

from minigrid.core.adversary_tasks import (
    DoNothing,
    DoRandom,
    FollowPlayer,
    GoTo,
    materialize_task,
    normalize_task,
)
from minigrid.core.constants import COLOR_TO_IDX, COLORS, DIR_TO_VEC, OBJECT_TO_IDX
from minigrid.core.slippery import isSlippery
from minigrid.core.world_object import Lava, WorldObj
from minigrid.utils.rendering import (
    fill_coords,
    point_in_circle,
    point_in_triangle,
    rotate_fn,
)

__all__ = ["Adversary", "GoTo", "FollowPlayer", "DoNothing", "DoRandom"]


VIEW_TO_STATE_IDX = {
    0: 3,
    1: 4,
    2: 5,
    3: 6,
}


def _iter_adversaries(env):
    adversaries = getattr(env, "adversaries", [])
    if isinstance(adversaries, dict):
        return adversaries.values()
    return adversaries


class Adversary(WorldObj):
    def __init__(
        self,
        adversary_pos: tuple[int, int],
        adversary_dir: int | None = None,
        color: str = "blue",
        tasks=None,
        repeating: bool = False,
    ):
        super().__init__("adversary", color)

        self._initial_pos = tuple(adversary_pos)
        self._initial_dir = adversary_dir
        self.adversary_pos = tuple(adversary_pos)
        self.adversary_dir = adversary_dir
        self.color = color
        self.rgb = COLORS[self.color]
        self.carrying = None
        self.name = color.capitalize()

        self._tasks = [normalize_task(task) for task in tasks] if tasks is not None else None
        self._repeating = repeating

        self._task_module = None
        self.task_manager = None
        self._plan_tasks = None

    def reset(self) -> None:
        self.adversary_pos = self._initial_pos
        self.adversary_dir = self._initial_dir
        self.carrying = None
        self.task_manager = None

    def _target_task_module(self, env):
        return omni_tm if env.omnidirectional else cardinal_tm

    def _ensure_task_manager(self, env):
        if self.task_manager is not None:
            return

        self._task_module = self._target_task_module(env)

        if self._tasks is None:
            self._tasks = [DoRandom()]

        tasks = [materialize_task(task, self._task_module) for task in self._tasks]
        self._plan_tasks = tasks  # original order (the manager rotates its own copy)

        if self._task_module is omni_tm:
            if self.adversary_dir is None:
                self.adversary_dir = 0
            self.task_manager = omni_tm.TaskManager(tasks, repeating=self._repeating)
        else:
            self.adversary_dir = None
            self.task_manager = cardinal_tm.TaskManager(tasks, repeating=self._repeating)

    def render(self, img):
        if self.adversary_dir is None:
            circ_fn = point_in_circle(0.5, 0.5, 0.42)
            fill_coords(img, circ_fn, COLORS[self.color])
            return

        tri_fn = point_in_triangle(
            (0.12, 0.19),
            (0.87, 0.50),
            (0.12, 0.81),
        )
        tri_fn = rotate_fn(
            tri_fn,
            cx=0.5,
            cy=0.5,
            theta=0.5 * math.pi * self.adversary_dir,
        )
        fill_coords(img, tri_fn, COLORS[self.color])

    def dir_vec(self):
        assert self.adversary_dir is not None
        assert 0 <= self.adversary_dir < 4
        return DIR_TO_VEC[self.adversary_dir]

    def can_overlap(self):
        return True

    def encode(self):
        dir_state = (
            VIEW_TO_STATE_IDX[0]
            if self.adversary_dir is None
            else VIEW_TO_STATE_IDX[self.adversary_dir]
        )
        return (
            OBJECT_TO_IDX[self.type],
            COLOR_TO_IDX[self.color],
            dir_state,
        )

    def append_task(self, task):
        task = normalize_task(task)

        if self._tasks is None:
            self._tasks = []
        self._tasks.append(task)

        if self.task_manager is not None:
            assert self._task_module is not None
            self.task_manager.append_task(materialize_task(task, self._task_module))

    def insert_task(self, task, position: int):
        task = normalize_task(task)

        if self._tasks is None:
            self._tasks = []
        self._tasks.insert(position, task)

        if self.task_manager is not None:
            assert self._task_module is not None
            self.task_manager.insert_task(
                materialize_task(task, self._task_module),
                position,
            )

    def get_action(self, env):
        self._ensure_task_manager(env)
        return self.task_manager.get_best_action(
            self.adversary_pos,
            self.adversary_dir,
            self.carrying,
            env,
        )

    def _in_bounds(self, x: int, y: int, env) -> bool:
        return 0 <= x < env.grid.width and 0 <= y < env.grid.height

    def _can_enter(
        self,
        target: tuple[int, int],
        env,
        *,
        allow_agent: bool = True,
    ) -> bool:
        x, y = target

        if not self._in_bounds(x, y, env):
            return False

        tile = env.grid.get(x, y)
        if tile is not None and (not tile.can_overlap() or isinstance(tile, Lava)):
            return False

        if not allow_agent and tuple(env.agent_pos) == (x, y):
            return False

        for other in _iter_adversaries(env):
            if other is self:
                continue
            if tuple(other.adversary_pos) == (x, y):
                return False

        return True

    def _move_if_possible(
        self,
        target: tuple[int, int],
        env,
        *,
        allow_agent: bool = True,
    ):
        if self._can_enter(target, env, allow_agent=allow_agent):
            self.adversary_pos = tuple(target)

    def _get_cardinal_target(self, action, env) -> tuple[int, int]:
        current_cell = env.grid.get(*self.adversary_pos)
        direction = np.array(DIR_TO_VEC[int(action)])

        if isSlippery(current_cell):
            delta = np.array(
                current_cell.sample_move(
                    action,
                    direction,
                    env=env,
                    pos=self.adversary_pos,
                )
            )
        else:
            delta = direction

        return tuple(np.array(self.adversary_pos) + delta)

    def _get_omni_forward_target(self, env) -> tuple[int, int]:
        assert self.adversary_dir is not None

        current_cell = env.grid.get(*self.adversary_pos)
        direction = np.array(DIR_TO_VEC[self.adversary_dir])

        if isSlippery(current_cell):
            delta = np.array(
                current_cell.sample_move(
                    env.actions.forward,
                    direction,
                    env=env,
                    pos=self.adversary_pos,
                )
            )
        else:
            delta = direction

        return tuple(np.array(self.adversary_pos) + delta)

    def _step_cardinal(self, action, env):
        actions = env.actions

        if action not in (
            actions.east,
            actions.south,
            actions.west,
            actions.north,
        ):
            return

        target = self._get_cardinal_target(action, env)
        self._move_if_possible(target, env, allow_agent=True)

    def _step_omnidirectional(self, action, env):
        actions = env.actions

        if self.adversary_dir is None:
            self.adversary_dir = 0

        if action == actions.left:
            self.adversary_dir = (self.adversary_dir - 1) % 4
            return

        if action == actions.right:
            self.adversary_dir = (self.adversary_dir + 1) % 4
            return

        if action == actions.forward:
            target = self._get_omni_forward_target(env)
            self._move_if_possible(target, env, allow_agent=True)
            return

        # movement-only first pass:
        # pickup / drop / toggle intentionally ignored here

    def step(self, env):
        if env.omnidirectional:
            if self.adversary_dir is None:
                self.adversary_dir = 0
        else:
            self.adversary_dir = None

        action = self.get_action(env)
        if action is None:
            return None

        if env.omnidirectional:
            self._step_omnidirectional(action, env)
        else:
            self._step_cardinal(action, env)

        return action

    def __str__(self):
        return f"({self.adversary_pos}, {self.adversary_dir})"
