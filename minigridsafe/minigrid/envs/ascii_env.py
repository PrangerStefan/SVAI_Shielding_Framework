from __future__ import annotations

from typing import ClassVar, Optional, Sequence

from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.slippery import (
    SlipperyTile,
    SlipperyNorth,
    SlipperySouth,
    SlipperyEast,
    SlipperyWest,
)
from minigrid.core.world_object import Floor, Goal, Lava, Wall, WorldObj
from minigrid.minigrid_env import MiniGridEnv


_TILT_TO_CLASS: dict[tuple[int, int], type[SlipperyTile]] = {
    (0, -1): SlipperyNorth,
    (0, 1): SlipperySouth,
    (1, 0): SlipperyEast,
    (-1, 0): SlipperyWest,
}

_TILT_FOR_CHAR: dict[str, tuple[int, int]] = {
    "d": (0, 1),
    "u": (0, -1),
    "r": (1, 0),
    "l": (-1, 0),
}


class AsciiEnv(MiniGridEnv):
    """
    MiniGrid environment built from an ASCII layout.

    Legend:
      # = Wall
      . or ' ' = empty traversable cell
      A = Agent start
      G = Goal
      X = explicit Floor tile
      V = Lava
      S = undirected slippery tile
      d = slippery south (tilted)
      u = slippery north (tilted)
      l = slippery west  (tilted)
      r = slippery east  (tilted)

    Slip parameters (apply to both S and directional tiles):
      slip_forward / slip_left / slip_right / slip_backward / action_stuck_prob
    Tilt bias (only active for d/u/l/r tiles):
      tilt_bonus  -- extra probability mass added in the tile's tilt direction
    """

    STATIC_CHAR_TO_OBJECT: ClassVar[dict[str, type[WorldObj]]] = {
        "#": Wall,
        "G": Goal,
        "V": Lava,
        "X": Floor,
    }

    def __init__(
        self,
        layout: Optional[Sequence[str]] = None,
        *,
        agent_start_dir: int = 0,
        random_start: bool = False,
        explicit_floor: bool = True,
        max_steps: Optional[int] = None,
        slip_forward: float = 1.0,
        slip_left: float = 0.0,
        slip_right: float = 0.0,
        slip_backward: float = 0.0,
        action_stuck_prob: float = 0.0,
        agent_stuck_prob: float = 0.0,
        tilt_bonus: float = 0.0,
        slip_color: str = "blue",
        **kwargs,
    ) -> None:
        self._layout_override = list(layout) if layout is not None else None
        self.agent_start_dir = agent_start_dir
        self.random_start = random_start
        self.explicit_floor = explicit_floor
        self.slip_forward = slip_forward
        self.slip_left = slip_left
        self.slip_right = slip_right
        self.slip_backward = slip_backward
        self.action_stuck_prob = action_stuck_prob
        self.agent_stuck_prob = agent_stuck_prob
        self.tilt_bonus = tilt_bonus
        self.slip_color = slip_color

        # Optional explicit spawn points (subclasses may fill this); when empty,
        # the walkable cells of the layout are used for ``random_start``.
        self.spawn_points: list[tuple[int, int]] = []
        self._layout_spawn_points: list[tuple[int, int]] = []
        self.agent_start_pos: Optional[tuple[int, int]] = None
        self.goal_pos: Optional[tuple[int, int]] = None

        lay = self.get_layout()
        if not lay:
            raise ValueError("Layout must not be empty")

        width = len(lay[0])
        height = len(lay)

        if not all(len(row) == width for row in lay):
            raise ValueError("All layout rows must have the same length")

        if max_steps is None:
            max_steps = 4 * width * height

        super().__init__(
            mission_space=MissionSpace(mission_func=self._gen_mission),
            width=width,
            height=height,
            max_steps=max_steps,
            **kwargs,
        )

    @staticmethod
    def _gen_mission() -> str:
        return "reach the goal"

    def layout(self) -> list[str]:
        raise NotImplementedError

    def get_layout(self) -> list[str]:
        if self._layout_override is not None:
            return list(self._layout_override)
        return list(self.layout())

    def _slip_kwargs(self) -> dict:
        return dict(
            forward_prob=self.slip_forward,
            left_prob=self.slip_left,
            right_prob=self.slip_right,
            backward_prob=self.slip_backward,
            action_stuck_prob=self.action_stuck_prob,
        )

    def make_generic_slippery(self) -> SlipperyTile:
        return SlipperyTile(
            "slippery",
            color=self.slip_color,
        )

    def make_tilted_slippery(self, tilt: tuple[int, int]) -> SlipperyTile:
        cls = _TILT_TO_CLASS[tilt]
        return cls(
            color=self.slip_color, tilt_bonus=self.tilt_bonus, **self._slip_kwargs()
        )

    def _maybe_floor(self, x: int, y: int) -> None:
        if self.explicit_floor:
            self.put_obj(Floor(), x, y)

    def _mark_walkable(self, x: int, y: int) -> None:
        self._maybe_floor(x, y)
        self._layout_spawn_points.append((x, y))

    def _put_from_char(self, ch: str, x: int, y: int) -> None:
        if ch in {".", " "}:
            self._mark_walkable(x, y)
            return

        if ch == "A":
            self._mark_walkable(x, y)
            self.agent_start_pos = (x, y)
            return

        if ch == "S":
            self.put_obj(self.make_generic_slippery(), x, y)
            return

        tilt = _TILT_FOR_CHAR.get(ch)
        if tilt is not None:
            self.put_obj(self.make_tilted_slippery(tilt), x, y)
            return

        obj_type = self.STATIC_CHAR_TO_OBJECT.get(ch)
        if obj_type is not None:
            self.put_obj(obj_type(), x, y)
            if ch == "G":
                self.goal_pos = (x, y)
            return

        raise ValueError(f"Unknown layout char {ch!r} at {(x, y)}")

    def _gen_grid(self, width: int, height: int) -> None:
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        self.agent_start_pos = None
        self.goal_pos = None
        self._layout_spawn_points = []

        for y, row in enumerate(self.get_layout()):
            for x, ch in enumerate(row):
                self._put_from_char(ch, x, y)

        if self.goal_pos is None:
            raise ValueError("Layout must contain a 'G' tile")
        if self.random_start:
            pool = self.spawn_points or self._layout_spawn_points
            if not pool:
                raise ValueError(
                    "random_start=True but no walkable spawn points were found"
                )
            # Use the env RNG so that seeding makes resets reproducible
            self.agent_pos = pool[int(self.np_random.integers(len(pool)))]
        else:
            if self.agent_start_pos is None:
                raise ValueError(
                    "Layout must contain an 'A' tile when random_start=False"
                )
            self.agent_pos = self.agent_start_pos

        self.agent_dir = self.agent_start_dir
        self.mission = self._gen_mission()
