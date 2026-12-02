from __future__ import annotations

from typing import Optional, Sequence

from minigrid.envs.ascii_env import AsciiEnv
from minigrid.core.adversary import Adversary, GoTo, DoNothing

class AdversaryEnv(AsciiEnv):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.add_adversary(
            Adversary(
                adversary_pos=(6, 6),
                adversary_dir=0 if self.omnidirectional else None,
                color="blue",
                tasks=[GoTo((2, 6)),
                       DoNothing(2),
                       GoTo((2, 2)),
                       DoNothing(2),
                       GoTo((6, 2)),
                       DoNothing(2)],
                repeating=True,
            )
        )

    def layout(self) -> list[str]:
        return [
            "#########",
            "#A......#",
            "#.......#",
            "#.......#",
            "#.......#",
            "#.......#",
            "#.......#",
            "#......G#",
            "#########",
        ]
