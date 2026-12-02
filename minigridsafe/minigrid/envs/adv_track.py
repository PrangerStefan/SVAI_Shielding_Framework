from __future__ import annotations

from minigrid.envs.ascii_env import AsciiEnv
from minigrid.envs.slippery_ascii import _empty_grid, _grid_to_rows
from minigrid.core.adversary import Adversary, GoTo


_TRACK_POINTS = [
    (2, 1),
    (16, 1),
    (16, 2),
    (17, 2),
    (17, 7),
    (3, 7),
    (3, 8),
    (17, 8),
    (17, 10),
    (3, 10),
    (3, 13),
    (9, 13),
    (9, 14),
    (16, 14),
    (16, 16),
    (12, 16),
    (12, 17),
    (1, 17),
    (1, 14),
    (2, 14),
    (2, 9),
    (1, 9),
    (1, 6),
    (16, 6),
    (16, 3),
    (4, 3),
    (4, 2),
    (2, 2),
]

# (color, start_index into _TRACK_POINTS)
_ADV_SPECS = [
    ("yellow", 0),
    ("green", 2),
    ("blue", 5),
    ("grey", 7),
    ("purple", 9),
    ("red", 12),
    ("lightblue", 14),
    ("white", 16),
]

_WALL_CELLS: set[tuple[int, int]] = (
    {(x, 4) for x in range(1, 15)}
    | {(x, 5) for x in range(1, 15)}
    | {(x, 11) for x in range(4, 18)}
    | {(x, 12) for x in range(4, 18)}
)


class AdvTrack19x19(AsciiEnv):
    """19×19 adversary racetrack. 8 adversaries."""

    def __init__(
        self,
        *,
        randomize_start: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(random_start=randomize_start, **kwargs)
        n = len(_TRACK_POINTS)
        for color, start_idx in _ADV_SPECS:
            pts = _TRACK_POINTS[start_idx:] + _TRACK_POINTS[:start_idx]
            self.add_adversary(
                Adversary(
                    adversary_pos=_TRACK_POINTS[start_idx],
                    adversary_dir=None,
                    color=color,
                    tasks=[GoTo(pt) for pt in pts],
                    repeating=True,
                )
            )

    def layout(self) -> list[str]:
        width, height = 19, 19
        grid = _empty_grid(width, height)
        grid[1][1] = "A"
        grid[17][17] = "G"
        for x, y in _WALL_CELLS:
            if 0 < x < width - 1 and 0 < y < height - 1:
                grid[y][x] = "#"
        return _grid_to_rows(grid)
