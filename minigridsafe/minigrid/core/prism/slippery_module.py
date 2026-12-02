from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .formulas import cell_disjunction
from .ir import GridPos, GridSpec

_CARDINAL_ACTION_NAMES = {
    "north": "Move_North",
    "east": "Move_East",
    "south": "Move_South",
    "west": "Move_West",
}

_CARDINAL_MEMBER_NAMES = {
    "east": "east",
    "south": "south",
    "west": "west",
    "north": "north",
}

_TILE_TYPE_TO_FORMULA_SUFFIX = {
    "slipperynorth": "IsOnSlipperyNorth",
    "slipperyeast": "IsOnSlipperyEast",
    "slipperysouth": "IsOnSlipperySouth",
    "slipperywest": "IsOnSlipperyWest",
    "slippery": "IsOnPlainSlippery",
}


def _format_prob(prob: float) -> str:
    text = f"{prob:.12g}"
    return text if "." in text or "e" in text.lower() else f"{text}.0"


def _action_values(actions_enum: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for direction, member_name in _CARDINAL_MEMBER_NAMES.items():
        member = getattr(actions_enum, member_name, None)
        if member is None:
            raise AttributeError(f"Cardinal action enum is missing '{member_name}'")
        out[direction] = int(member)
    return out


@dataclass(frozen=True, slots=True)
class SlipGroup:
    """Slippery cells of one tile type that share one exact move distribution."""

    tile_type: str
    direction: str
    dist: tuple  # sorted ((dx, dy), prob) pairs
    cells: frozenset  # frozenset[GridPos]
    covers_type: bool  # group covers every cell of this tile type


def slippery_groups(spec: GridSpec, *, fold=None) -> list[SlipGroup]:
    """Group slippery cells by (tile type, direction, resolved distribution).

    ``transition_distribution`` folds blocked/out-of-grid outcomes into
    staying put, so the distribution depends on the position (e.g. next to a
    wall). Grouping by the *exact* per-cell distribution avoids assuming one
    representative cell per tile type.
    """
    action_values = _action_values(spec.env.actions)
    by_type: dict[str, set[GridPos]] = {}
    grouped: dict[tuple[str, str, tuple], set[GridPos]] = {}

    for pos in sorted(spec.all_slippery, key=lambda p: (p.y, p.x)):
        tile = spec.pos_to_tile[pos]
        tile_type = getattr(tile, "type", "slippery")
        if tile_type not in _TILE_TYPE_TO_FORMULA_SUFFIX:
            raise ValueError(f"No formula mapping for tile type {tile_type!r}")
        by_type.setdefault(tile_type, set()).add(pos)
        for direction in ("north", "east", "south", "west"):
            dist = tile.transition_distribution(
                action_values[direction], env=spec.env, pos=(pos.x, pos.y), mode="move"
            )
            if fold is not None:
                dist = fold(pos, dist)
            key = (
                tile_type,
                direction,
                tuple(sorted((k, float(v)) for k, v in dist.items())),
            )
            grouped.setdefault(key, set()).add(pos)

    groups = [
        SlipGroup(t, d, dist, frozenset(cells), cells == by_type[t])
        for (t, d, dist), cells in grouped.items()
    ]
    groups.sort(key=lambda g: (g.tile_type, g.direction, min((c.y, c.x) for c in g.cells)))
    return groups


def slip_branches(group: SlipGroup, x_var: str, y_var: str, *, stuck_prob: float = 0.0) -> str:
    """Render the probabilistic update of a group using exact displacements.

    With ``stuck_prob`` > 0 the agent first stays put with that probability
    (``agent_stuck_prob`` of the environment) and otherwise slips as usual.
    """
    dist = {k: p * (1.0 - stuck_prob) for k, p in group.dist}
    if stuck_prob > 0.0:
        dist[(0, 0)] = dist.get((0, 0), 0.0) + stuck_prob
    branches = []
    for (dx, dy), prob in sorted(dist.items(), key=lambda item: (item[0][1], item[0][0])):
        x_expr = x_var if dx == 0 else f"{x_var}{dx:+d}"
        y_expr = y_var if dy == 0 else f"{y_var}{dy:+d}"
        branches.append(
            f"{_format_prob(prob)} : ({x_var}'={x_expr}) & ({y_var}'={y_expr})"
        )
    return " +\n    ".join(branches)


def build_slippery_commands(
    spec: GridSpec,
    *,
    guard_prefix: str = "",
    use_terminal_guard: bool = False,
) -> list[str]:
    if spec.agent.mode != "cardinal" or not spec.all_slippery:
        return []

    agent = spec.agent.name
    x_var, y_var = f"x{agent}", f"y{agent}"
    live_guard = (
        f"!{agent}IsTerminal"
        if use_terminal_guard
        else f"!{agent}Done & !{agent}IsInGoal & !{agent}IsInLava"
    )
    commands: list[str] = []

    for group in slippery_groups(spec):
        if group.covers_type:
            where = f"{agent}{_TILE_TYPE_TO_FORMULA_SUFFIX[group.tile_type]}"
        else:
            where = f"({cell_disjunction(set(group.cells), x_var=x_var, y_var=y_var)})"
        action = f"{agent}_{_CARDINAL_ACTION_NAMES[group.direction]}"
        commands.append(
            f"[{action}] {guard_prefix}{live_guard} & {where} ->\n    "
            + slip_branches(group, x_var, y_var, stuck_prob=spec.agent.stuck_prob)
            + ";"
        )

    return commands
