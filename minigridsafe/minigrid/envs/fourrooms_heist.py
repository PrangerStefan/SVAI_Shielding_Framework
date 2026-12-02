from __future__ import annotations


from minigrid.envs.ascii_env import AsciiEnv
from minigrid.envs.slippery_ascii import _empty_grid, _grid_to_rows
from minigrid.core.adversary import Adversary, GoTo


def _circle_corners(
    room_bounds: tuple[int, int, int, int],
    start_pos: tuple[int, int],
    clockwise: bool,
) -> list[tuple[int, int]]:
    """Four waypoint corners approximating a CircleWalk in a room."""
    min_x, max_x, min_y, max_y = room_bounds
    x, y = start_pos
    margin = min(x - min_x, max_x - x, y - min_y, max_y - y)
    tx0, tx1 = min_x + margin, max_x - margin
    ty0, ty1 = min_y + margin, max_y - margin
    if clockwise:
        corners = [(tx0, ty0), (tx1, ty0), (tx1, ty1), (tx0, ty1)]
    else:
        corners = [(tx0, ty0), (tx0, ty1), (tx1, ty1), (tx1, ty0)]
    # Rotate so the first waypoint is the corner after the nearest one to
    # start_pos — the adversary then immediately heads in the right direction.
    nearest = min(range(len(corners)), key=lambda i: (corners[i][0] - x) ** 2 + (corners[i][1] - y) ** 2)
    start_idx = (nearest + 1) % len(corners)
    return corners[start_idx:] + corners[:start_idx]


def _build_layout() -> list[str]:
    width, height = 25, 25
    room_w = width // 2  # 12
    room_h = height // 2  # 12

    grid = _empty_grid(width, height)

    # Four-rooms dividers with doorways
    for j in range(2):
        for i in range(2):
            xL, yT = i * room_w, j * room_h
            xR, yB = xL + room_w, yT + room_h

            if i + 1 < 2:  # vertical divider
                for wy in range(yT, yT + room_h):
                    grid[wy][xR] = "#"
                grid[(yT + yB) // 2][xR] = "."  # door

            if j + 1 < 2:  # horizontal divider
                for wx in range(xL, xL + room_w):
                    grid[yB][wx] = "#"
                grid[yB][(xL + xR) // 2] = "."  # door

    # Re-close the (12,6) door that the original code set back to Wall
    grid[6][12] = "#"

    # Extra obstacles (matching the original _gen_grid)
    for wx, wy in [(4, 4), (8, 4), (4, 8), (8, 8)]:
        grid[wy][wx] = "#"
    for wx in range(16, 21):
        grid[4][wx] = "#"
        grid[8][wx] = "#"
    for wy in range(16, 21):
        grid[wy][16] = "#"
        grid[wy][20] = "#"
        for wx in range(4, 9):
            grid[wy][wx] = "#"

    grid[1][1] = "A"
    grid[1][23] = "G"
    return _grid_to_rows(grid)


# (color, start_pos, room_bounds, clockwise)
_ADV_SPECS = [
    ("purple", (6, 11), (1, 11, 1, 11), False),
    ("green", (23, 3), (13, 23, 1, 11), True),
    ("blue", (9, 23), (1, 11, 13, 23), True),
    ("yellow", (23, 15), (13, 23, 13, 23), True),
    ("lightblue", (2, 14), (1, 11, 13, 23), False),
    ("grey", (14, 22), (13, 23, 13, 23), False),
]


class FourRoomsHeist(AsciiEnv):
    """25×25 FourRoomsHeist with 6 adversaries cycling room perimeters."""

    def __init__(
        self,
        *,
        randomize_start: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(random_start=randomize_start, **kwargs)
        for color, start_pos, bounds, cw in _ADV_SPECS:
            corners = _circle_corners(bounds, start_pos, cw)
            self.add_adversary(
                Adversary(
                    adversary_pos=start_pos,
                    adversary_dir=None,
                    color=color,
                    tasks=[GoTo(pt) for pt in corners],
                    repeating=True,
                )
            )

    def layout(self) -> list[str]:
        return _build_layout()
