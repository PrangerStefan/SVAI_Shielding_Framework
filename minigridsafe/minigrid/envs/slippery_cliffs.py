from __future__ import annotations

from typing import ClassVar, Optional, Sequence

from minigrid.envs.ascii_env import AsciiEnv

class Cliff0(AsciiEnv):
    def layout(self) -> list[str]:
        return [
            "#########",
            "#A.VVV.G#",
            "#..VVV..#",
            "#..SSS..#",
            "#..SSS..#",
            "#..SSS..#",
            "#..SSS..#",
            "#..SSS..#",
            "#########",
        ]

class Cliff1(AsciiEnv):
    def layout(self) -> list[str]:
        return [
            "###########",
            "#A.VVVVV.G#",
            "#..VVVVV..#",
            "#..SSSSS..#",
            "#..SSSSS..#",
            "#..SSSSS..#",
            "#..SSSSS..#",
            "#..SSSSS..#",
            "###########",
        ]

class CliffNNN(AsciiEnv):
    def __init__(self, layout: Optional[Sequence[str]] = None, *, agent_start_dir: int = 0, random_start: bool = False, explicit_floor: bool = True, max_steps: Optional[int] = None, slip_forward: float = 0.7, slip_left: float = 0.15, slip_right: float = 0.15, slip_backward: float = 0, action_stuck_prob: float = 0, tilt_bonus: float = 0, slip_color: str = "blue", **kwargs) -> None:
        self.spawn_points = []
        super().__init__(layout, agent_start_dir=agent_start_dir, random_start=random_start, explicit_floor=explicit_floor, max_steps=max_steps, slip_forward=slip_forward, slip_left=slip_left, slip_right=slip_right, slip_backward=slip_backward, action_stuck_prob=action_stuck_prob, tilt_bonus=tilt_bonus, slip_color=slip_color, **kwargs)

        for y in range(1,10):
            self.spawn_points.append((1, y))
        for y in range(1,10):
            self.spawn_points.append((14, y))
        for y in range(8,10):
            for x in range(1,14):
                self.spawn_points.append((x, y))

    def layout(self) -> list[str]:
        return [
            "################",
            "#uuVVVVVVVVVVuG#",
            "#uuVVVVVVVVVVuu#",
            "#uuuuuuuuuuuuuu#",
            "#uuuuuuuuuuuuuu#",
            "#uuuuuuuuuuuuuu#",
            "#uuuuuuuuuuuuuu#",
            "#uuuuuuuuuuuuuu#",
            "#uuuuuuuuuuuuuu#",
            "#uuuuuuuuuuuuuu#",
            "################",
        ]


class Cliff2(AsciiEnv):
    def __init__(self, **kwargs) -> None:
        # The layout has no 'A' tile: the agent always starts at a random spawn point
        kwargs.setdefault("random_start", True)
        super().__init__(**kwargs)
        for y in range(3, 7):
            for x in range(1, 15):
                self.spawn_points.append((x, y))

    def layout(self) -> list[str]:
        return [
            "#################",
            "#VVVVVVVVVVVVVVV#",
            "#uuuuuuuuuuuuuuu#",
            "#uuuuuuuuuuuuuuu#",
            "#uuuuuuuuuuuuuuu#",
            "#ddddddddddddddd#",
            "#ddddddddddddddd#",
            "#ddddddddddddddd#",
            "#ddddddddddddddd#",
            "#VVVVVVVVVVddddG#",
            "#################",
        ]
