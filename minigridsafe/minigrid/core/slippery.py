from __future__ import annotations

import math
from typing import TYPE_CHECKING, Mapping, Tuple

import numpy as np

from minigrid.core.constants import DIR_TO_VEC
from minigrid.core.world_object import WorldObj
from minigrid.utils.rendering import (
    fill_coords,
    point_in_line,
    point_in_rect,
    rotate_fn,
)

if TYPE_CHECKING:
    from minigrid.minigrid_env import MiniGridEnv

Point = Tuple[int, int]

ACTION_TO_VEC: dict[int, Point] = {
    i: (int(vec[0]), int(vec[1])) for i, vec in enumerate(DIR_TO_VEC)
}

def _normalize_distribution(dist: Mapping[Point, float]) -> dict[Point, float]:
    cleaned = {
        (int(dx), int(dy)): float(p) for (dx, dy), p in dist.items() if float(p) > 0.0
    }
    total = sum(cleaned.values())
    if total <= 0.0:
        return {(0, 0): 1.0}
    return {offset: p / total for offset, p in cleaned.items()}


def _sample_distribution(
    dist: Mapping[Point, float],
    rng: np.random.Generator | None = None,
) -> Point:
    items = list(dist.items())
    offsets = [offset for offset, _ in items]
    probs = np.asarray([p for _, p in items], dtype=np.float64)
    probs = probs / probs.sum()

    rng = rng if rng is not None else np.random.default_rng()
    idx = int(rng.choice(len(offsets), p=probs))
    return offsets[idx]


class SlipperyTile(WorldObj):
    """
    Generic action-conditioned slippery tile.

    move_distributions:
        action_idx -> { (dx, dy): prob }

    turn_distributions:
        mode_name -> { (dx, dy): prob }
        e.g. "turn_left", "turn_right"

    `sample_move()` remains compatible with the old env call pattern:
        sample_move(action, intended_dir)

    If env and pos are provided, blocked and out-of-bounds outcomes are folded
    into stay-put and the distribution is re-normalized.
    """

    def __init__(
        self,
        type_name: str,
        color: str = "blue",
        *,
        move_distributions: dict[int, dict[Point, float]] | None = None,
        turn_distributions: dict[str, dict[Point, float]] | None = None,
        render_theta: float = 0.0,
    ):
        super().__init__(type_name, color)

        self.move_distributions = {
            int(action): _normalize_distribution(dist)
            for action, dist in (move_distributions or {}).items()
        }
        self.turn_distributions = {
            str(mode): _normalize_distribution(dist)
            for mode, dist in (turn_distributions or {}).items()
        }
        self.render_theta = float(render_theta)

    def can_overlap(self) -> bool:
        return True

    def encode(self) -> tuple[int, int, int]:
        type_idx, color_idx, _ = super().encode()
        theta_byte = (
            int(round((self.render_theta % (2 * math.pi)) / (2 * math.pi) * 255)) & 0xFF
        )
        return (type_idx, color_idx, theta_byte)

    def _default_move_distribution(self, action: int) -> dict[Point, float]:
        return {ACTION_TO_VEC[int(action)]: 1.0}

    def _default_turn_distribution(self, mode: str) -> dict[Point, float]:
        return {(0, 0): 1.0}

    def _base_distribution(self, action: int, mode: str) -> dict[Point, float]:
        action = int(action)

        if mode == "move":
            return dict(
                self.move_distributions.get(
                    action, self._default_move_distribution(action)
                )
            )

        return dict(
            self.turn_distributions.get(mode, self._default_turn_distribution(mode))
        )

    def modify_distribution(
        self,
        dist: dict[Point, float],
        *,
        action: int,
        mode: str,
        env: MiniGridEnv | None,
        pos: Point | None,
    ) -> dict[Point, float]:
        """
        Hook for subclasses.

        Override this if you want context-dependent behavior, e.g.
        - view-dependent slipping
        - stronger slipping when moving with the tilt
        - different slip modes on turn actions
        """
        return dist

    def _resolve_blocked(
        self,
        dist: Mapping[Point, float],
        *,
        env: MiniGridEnv | None,
        pos: Point | None,
    ) -> dict[Point, float]:
        if env is None or pos is None:
            return _normalize_distribution(dist)

        px, py = pos
        resolved: dict[Point, float] = {}
        stay_mass = 0.0

        for (dx, dy), prob in dist.items():
            nx, ny = px + dx, py + dy

            if not (0 <= nx < env.width and 0 <= ny < env.height):
                stay_mass += prob
                continue

            cell = env.grid.get(nx, ny)
            if cell is not None and not cell.can_overlap():
                stay_mass += prob
                continue

            resolved[(dx, dy)] = resolved.get((dx, dy), 0.0) + prob

        resolved[(0, 0)] = resolved.get((0, 0), 0.0) + stay_mass
        return _normalize_distribution(resolved)

    def transition_distribution(
        self,
        action: int,
        *,
        env: MiniGridEnv | None = None,
        pos: Point | None = None,
        mode: str = "move",
    ) -> dict[Point, float]:
        dist = self._base_distribution(action, mode)
        dist = self.modify_distribution(
            dist,
            action=int(action),
            mode=mode,
            env=env,
            pos=pos,
        )
        return self._resolve_blocked(dist, env=env, pos=pos)

    def sample_move(
        self,
        action: int,
        intended_dir: np.ndarray | None = None,  # kept for compatibility
        *,
        env: MiniGridEnv | None = None,
        pos: Point | None = None,
        mode: str = "move",
    ) -> Point:
        rng = getattr(env, "np_random", None) if env is not None else None
        dist = self.transition_distribution(action, env=env, pos=pos, mode=mode)
        return _sample_distribution(dist, rng=rng)

    def render(self, img):
        c = (100, 100, 200)
        fill_coords(img, point_in_rect(0, 1, 0, 1), c)

        thetas = (
            [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]
            if self.type == "slippery"
            else [self.render_theta]
        )
        for _theta in thetas:
            fill_coords(
                img,
                rotate_fn(
                    point_in_line(0.5, 0.88, 0.5, 0.12, r=0.04),
                    cx=0.5,
                    cy=0.5,
                    theta=_theta,
                ),
                (255, 255, 255),
            )
            fill_coords(
                img,
                rotate_fn(
                    point_in_line(0.5, 0.12, 0.40, 0.22, r=0.04),
                    cx=0.5,
                    cy=0.5,
                    theta=_theta,
                ),
                (255, 255, 255),
            )
            fill_coords(
                img,
                rotate_fn(
                    point_in_line(0.5, 0.12, 0.60, 0.22, r=0.04),
                    cx=0.5,
                    cy=0.5,
                    theta=_theta,
                ),
                (255, 255, 255),
            )


def _make_tilted_distributions(
    tilt: Point,
    *,
    forward_prob: float,
    left_prob: float,
    right_prob: float,
    backward_prob: float,
    action_stuck_prob: float,
    tilt_bonus: float,
) -> dict[int, dict[Point, float]]:
    """Build per-action slip distributions with an optional tilt bias."""

    def _left(a: int) -> int:
        return (a - 1) % 4

    def _right(a: int) -> int:
        return (a + 1) % 4

    def _back(a: int) -> int:
        return (a + 2) % 4

    out: dict[int, dict[Point, float]] = {}
    for action, forward_vec in ACTION_TO_VEC.items():
        dist: dict[Point, float] = {
            forward_vec: forward_prob,
            ACTION_TO_VEC[_left(action)]: left_prob,
            ACTION_TO_VEC[_right(action)]: right_prob,
        }
        if backward_prob > 0.0:
            dist[ACTION_TO_VEC[_back(action)]] = backward_prob
        if action_stuck_prob > 0.0:
            dist[(0, 0)] = action_stuck_prob
        if tilt_bonus > 0.0:
            dist[tilt] = dist.get(tilt, 0.0) + tilt_bonus
        out[action] = _normalize_distribution(dist)
    return out


class SlipperyNorth(SlipperyTile):
    def __init__(
        self,
        color: str = "blue",
        *,
        forward_prob: float,
        left_prob: float,
        right_prob: float,
        backward_prob: float,
        action_stuck_prob: float,
        tilt_bonus: float,
    ):
        super().__init__(
            "slipperynorth",
            color=color,
            move_distributions=_make_tilted_distributions(
                (0, -1),
                forward_prob=forward_prob,
                left_prob=left_prob,
                right_prob=right_prob,
                backward_prob=backward_prob,
                action_stuck_prob=action_stuck_prob,
                tilt_bonus=tilt_bonus,
            ),
            render_theta=math.pi,
        )


class SlipperySouth(SlipperyTile):
    def __init__(
        self,
        color: str = "blue",
        *,
        forward_prob: float,
        left_prob: float,
        right_prob: float,
        backward_prob: float,
        action_stuck_prob: float,
        tilt_bonus: float,
    ):
        super().__init__(
            "slipperysouth",
            color=color,
            move_distributions=_make_tilted_distributions(
                (0, 1),
                forward_prob=forward_prob,
                left_prob=left_prob,
                right_prob=right_prob,
                backward_prob=backward_prob,
                action_stuck_prob=action_stuck_prob,
                tilt_bonus=tilt_bonus,
            ),
            render_theta=0.0,
        )


class SlipperyEast(SlipperyTile):
    def __init__(
        self,
        color: str = "blue",
        *,
        forward_prob: float,
        left_prob: float,
        right_prob: float,
        backward_prob: float,
        action_stuck_prob: float,
        tilt_bonus: float,
    ):
        super().__init__(
            "slipperyeast",
            color=color,
            move_distributions=_make_tilted_distributions(
                (1, 0),
                forward_prob=forward_prob,
                left_prob=left_prob,
                right_prob=right_prob,
                backward_prob=backward_prob,
                action_stuck_prob=action_stuck_prob,
                tilt_bonus=tilt_bonus,
            ),
            render_theta=-0.5 * math.pi,
        )


class SlipperyWest(SlipperyTile):
    def __init__(
        self,
        color: str = "blue",
        *,
        forward_prob: float,
        left_prob: float,
        right_prob: float,
        backward_prob: float,
        action_stuck_prob: float,
        tilt_bonus: float,
    ):
        super().__init__(
            "slipperywest",
            color=color,
            move_distributions=_make_tilted_distributions(
                (-1, 0),
                forward_prob=forward_prob,
                left_prob=left_prob,
                right_prob=right_prob,
                backward_prob=backward_prob,
                action_stuck_prob=action_stuck_prob,
                tilt_bonus=tilt_bonus,
            ),
            render_theta=0.5 * math.pi,
        )


def isSlippery(cell):
    return isinstance(cell, SlipperyTile)


__all__ = [
    "SlipperyTile",
    "SlipperyNorth",
    "SlipperySouth",
    "SlipperyEast",
    "SlipperyWest",
]
