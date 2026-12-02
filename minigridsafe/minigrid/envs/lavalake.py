from __future__ import annotations

from minigrid.envs.slippery_ascii import SlipperyAsciiEnv, _empty_grid, _grid_to_rows


# Lava positions from add_lava17(offset_x=0, offset_y=0)
_LAVA17: set[tuple[int, int]] = {
    (6, 1),
    (7, 1),
    (8, 1),
    (9, 1),
    (6, 2),
    (9, 2),
    (6, 3),
    (15, 3),
    (1, 4),
    (1, 5),
    (12, 6),
    (14, 6),
    (15, 6),
    (9, 7),
    (10, 7),
    (3, 9),
    (4, 9),
    (9, 9),
    (1, 11),
    (6, 13),
    (7, 13),
    (8, 13),
    (9, 13),
    (11, 13),
    (15, 13),
    (1, 15),
    (9, 15),
}


def _build_lavalake_layout(
    width: int,
    height: int,
    lava_cells: set[tuple[int, int]],
    agent_pos: tuple[int, int],
    goal_pos: tuple[int, int],
) -> list[str]:
    grid = _empty_grid(width, height)
    ax, ay = agent_pos
    gx, gy = goal_pos
    grid[ay][ax] = "A"
    grid[gy][gx] = "G"
    for x, y in lava_cells:
        if 0 < x < width - 1 and 0 < y < height - 1:
            grid[y][x] = "V"
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            if grid[y][x] == ".":
                grid[y][x] = "S"
    return _grid_to_rows(grid)


class LavaLakeS17(SlipperyAsciiEnv):
    """17×17 LavaLake: slippery grid with scattered lava holes."""

    def layout(self) -> list[str]:
        return _build_lavalake_layout(17, 17, _LAVA17, (1, 1), (15, 1))


class LavaLakeS34(SlipperyAsciiEnv):
    """34×34 LavaLake: 2×2 tiling of the 17×17 lava pattern."""

    def layout(self) -> list[str]:
        lava_cells: set[tuple[int, int]] = set()
        for x, y in _LAVA17:
            for ox, oy in [(0, 0), (17, 0), (0, 17), (17, 17)]:
                lava_cells.add((x + ox, y + oy))
        return _build_lavalake_layout(34, 34, lava_cells, (1, 1), (32, 1))
