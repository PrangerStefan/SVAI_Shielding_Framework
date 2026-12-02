from __future__ import annotations

from typing import Optional, Sequence

from minigrid.envs.ascii_env import AsciiEnv
from minigrid.core.adversary import Adversary, GoTo, DoRandom

class CircleAdversariesEnv(AsciiEnv):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        bound_blue = 5
        self.add_adversary(
            Adversary(
                adversary_pos=(1, 2),
                adversary_dir=0 if self.omnidirectional else None,
                color="blue",
                tasks=[GoTo((1, bound_blue+1)),
                       GoTo((bound_blue, bound_blue+1)),
                       GoTo((bound_blue,2)),
                       GoTo((1,2))],
                repeating=True,
            )
        )
        self.add_adversary(
            Adversary(
                adversary_pos=(self.width-2, self.height-7),
                adversary_dir=0 if self.omnidirectional else None,
                color="yellow",
                tasks=[GoTo((self.width-6, self.height-7)),   # left
                       GoTo((self.width-6, self.height-3)),    # up
                       GoTo((self.width-2, self.height-3)),    # right  ← was missing
                       GoTo((self.width-2, self.height-7))],   # down back to start
                repeating=True,
            )
        )

    def layout(self) -> list[str]:
        return [
            "###########",
            "#A........#",
            "#.........#",
            "#.........#",
            "#.........#",
            "#.........#",
            "#.........#",
            "#.........#",
            "#.........#",
            "#........G#",
            "###########",
        ]
