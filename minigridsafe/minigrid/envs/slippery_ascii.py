from __future__ import annotations

from minigrid.envs.ascii_env import AsciiEnv
from minigrid.core.slippery import SlipperyTile, _make_tilted_distributions


class SlipperyAsciiEnv(AsciiEnv):
    """AsciiEnv with action-conditioned generic slippery tiles."""

    def __init__(self, layout=None, *, randomize_start: bool = False, agent_mode: str = "cardinal", **kwargs):
        super().__init__(layout=layout, random_start=randomize_start, agent_mode=agent_mode, **kwargs)

    def make_generic_slippery(self) -> SlipperyTile:
        return SlipperyTile(
            "slippery",
            color=self.slip_color,
            move_distributions=_make_tilted_distributions(
                (0, 0),
                forward_prob=self.slip_forward,
                left_prob=self.slip_left,
                right_prob=self.slip_right,
                backward_prob=self.slip_backward,
                action_stuck_prob=self.action_stuck_prob,
                tilt_bonus=0.0,
            ),
        )


def _empty_grid(width: int, height: int) -> list[list[str]]:
    """Border walls ('#'), all interior cells as '.'."""
    grid = [["." for _ in range(width)] for _ in range(height)]
    for x in range(width):
        grid[0][x] = "#"
        grid[height - 1][x] = "#"
    for y in range(height):
        grid[y][0] = "#"
        grid[y][width - 1] = "#"
    return grid


def _grid_to_rows(grid: list[list[str]]) -> list[str]:
    return ["".join(row) for row in grid]
