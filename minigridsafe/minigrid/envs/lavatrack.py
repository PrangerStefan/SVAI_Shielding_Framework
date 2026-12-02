from __future__ import annotations

from minigrid.envs.slippery_ascii import SlipperyAsciiEnv, _empty_grid, _grid_to_rows


def _build_lavatrack_layout(
    width: int,
    height: int,
    lava_cells: set[tuple[int, int]],
    agent_pos: tuple[int, int],
    goal_pos: tuple[int, int],
    slip_y_range: tuple[int, int] | None = None,
) -> list[str]:
    """slip_y_range: (lo, hi) — only rows in [lo, hi) become slippery, rest stay '.'."""
    grid = _empty_grid(width, height)
    ax, ay = agent_pos
    gx, gy = goal_pos
    grid[ay][ax] = "A"
    grid[gy][gx] = "G"
    for x, y in lava_cells:
        if 0 < x < width - 1 and 0 < y < height - 1:
            grid[y][x] = "V"
    for y in range(1, height - 1):
        slippery = slip_y_range is None or slip_y_range[0] <= y < slip_y_range[1]
        for x in range(1, width - 1):
            if grid[y][x] == ".":
                grid[y][x] = "S" if slippery else "."
    return _grid_to_rows(grid)


class LavaTrackS11(SlipperyAsciiEnv):
    """11×11 LavaTrack. Goal (1,1), Agent (1,9)."""

    _LAVA: set[tuple[int, int]] = {
        (2, 4),
        (2, 5),
        (3, 5),
        (4, 5),
        (5, 5),
        (6, 5),
        (7, 5),
        (2, 6),
    }

    def layout(self) -> list[str]:
        return _build_lavatrack_layout(11, 11, self._LAVA, (1, 9), (1, 1))


class LavaTrackS13(SlipperyAsciiEnv):
    """13×13 LavaTrack. Slippery only in y=4..8. Goal (1,1), Agent (1,11)."""

    _LAVA: set[tuple[int, int]] = {(x, y) for y in range(4, 9) for x in range(1, 7)}

    def layout(self) -> list[str]:
        return _build_lavatrack_layout(
            13, 13, self._LAVA, (1, 11), (1, 1), slip_y_range=(4, 9)
        )


class LavaTrackS17(SlipperyAsciiEnv):
    """17×17 LavaTrack. Goal (1,1), Agent (1,15)."""

    _LAVA: set[tuple[int, int]] = (
        {(x, 4) for x in range(1, 4)}
        | {(x, 5) for x in range(1, 4)}
        | {(x, 4) for x in range(5, 13)}
        | {(x, 8) for x in range(14, 16)}
        | {(1, 12)}
        | {(x, 12) for x in range(3, 13)}
    )

    def layout(self) -> list[str]:
        return _build_lavatrack_layout(17, 17, self._LAVA, (1, 15), (1, 1))


class LavaTrackS11x20(SlipperyAsciiEnv):
    """20×11 LavaTrack. Goal (1,1), Agent (1,9)."""

    _LAVA: set[tuple[int, int]] = {(2, 4)} | {(x, 5) for x in range(2, 16)} | {(2, 6)}

    def layout(self) -> list[str]:
        return _build_lavatrack_layout(20, 11, self._LAVA, (1, 9), (1, 1))
