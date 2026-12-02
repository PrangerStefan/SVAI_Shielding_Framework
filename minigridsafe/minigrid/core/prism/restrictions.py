from __future__ import annotations

from .ir import DirectionName, GridPos, GridSpec

DIR_TO_DELTA: dict[DirectionName, tuple[int, int]] = {
    "north": (0, -1),
    "east": (1, 0),
    "south": (0, 1),
    "west": (-1, 0),
}


def is_blocked_env(spec: GridSpec, x: int, y: int) -> bool:
    tile = spec.pos_to_tile.get(GridPos(x=x, y=y))
    if tile is None:
        return False
    return not bool(tile.can_overlap())


def build_cardinal_restrictions(spec: GridSpec) -> dict[DirectionName, set[GridPos]]:
    restrictions: dict[DirectionName, set[GridPos]] = {
        "north": set(),
        "east": set(),
        "south": set(),
        "west": set(),
    }

    for y in range(spec.height):
        for x in range(spec.width):
            if is_blocked_env(spec, x, y):
                continue

            here = GridPos(x=x, y=y)
            for direction, (dx, dy) in DIR_TO_DELTA.items():
                if is_blocked_env(spec, x + dx, y + dy):
                    restrictions[direction].add(here)

    return restrictions
