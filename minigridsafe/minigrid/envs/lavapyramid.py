from __future__ import annotations

from minigrid.envs.ascii_env import AsciiEnv
from minigrid.envs.slippery_ascii import _empty_grid, _grid_to_rows


# Lava walls: vert_wall(col, y_start, length) for size=11
_LAVA_PYRAMID11: set[tuple[int, int]] = (
    {(2, 1)}
    | {(3, y) for y in range(1, 3)}
    | {(4, y) for y in range(1, 4)}
    | {(5, y) for y in range(1, 5)}
    | {(6, y) for y in range(1, 6)}
    | {(7, y) for y in range(1, 7)}
    | {(8, y) for y in range(1, 8)}
)


class LavaPyramidS11(AsciiEnv):
    """11×11 LavaPyramid. No slippery tiles. Goal (9,1), Agent (9,3)."""

    def __init__(
        self,
        *,
        randomize_start: bool = False,
        **kwargs,
    ):
        super().__init__(random_start=randomize_start, **kwargs)

    def layout(self) -> list[str]:
        width, height = 11, 11
        grid = _empty_grid(width, height)
        grid[3][9] = "A"
        grid[1][9] = "G"
        for x, y in _LAVA_PYRAMID11:
            if 0 < x < width - 1 and 0 < y < height - 1:
                grid[y][x] = "V"
        return _grid_to_rows(grid)
