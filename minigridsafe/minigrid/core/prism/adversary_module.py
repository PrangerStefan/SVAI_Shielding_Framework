"""
Build PRISM modules for adversaries.

Adversarial mode (SMG): adversary has 4 free cardinal move actions, modelled
as a second player.  Adversary i (1-based) acts on turn=i (agent on turn=0).

Strategy mode (MDP, see ``adversary_strategy``): the adversary executes its
complete task plan, so only the agent introduces non-determinism.
"""
from __future__ import annotations

from .formulas import cell_disjunction
from .ir import AdversarySpec, Formula, GridPos, GridSpec, InitialStates, var_init
from .restrictions import DIR_TO_DELTA, is_blocked_env
from .slippery_module import _CARDINAL_ACTION_NAMES, _format_prob, slippery_groups

# ---------------------------------------------------------------------------
# Movement semantics of a free (SMG) adversary
#
# These mirror ``Adversary._move_if_possible``: a move into a wall, the grid
# border, lava or a cell occupied by another adversary is a no-op (stay put),
# and slippery cells resample the move via the tile distribution.
# ---------------------------------------------------------------------------

def _adversary_blocked(spec: GridSpec, x: int, y: int) -> bool:
    if not (0 <= x < spec.width and 0 <= y < spec.height):
        return True
    tile = spec.pos_to_tile.get(GridPos(x=x, y=y))
    return tile is not None and (not tile.can_overlap() or tile.type == "lava")


def fold_blocked(spec: GridSpec, pos: GridPos, dist: dict) -> dict:
    """Fold slip outcomes into blocked cells (lava) into staying put."""
    out: dict = {}
    for (dx, dy), prob in dist.items():
        if (dx, dy) != (0, 0) and _adversary_blocked(spec, pos.x + dx, pos.y + dy):
            dx, dy = 0, 0
        out[(dx, dy)] = out.get((dx, dy), 0.0) + prob
    return out


def build_adversary_restriction_formulas(
    spec: GridSpec,
    adv_spec: AdversarySpec,
) -> list[Formula]:
    """
    Return four Formula objects: Adv<Name>CannotMove{North,East,South,West}.

    True in cells from which a move in that direction is a no-op for an
    adversary because of the static layout (walls, border, lava).
    """
    name = adv_spec.name
    x_var = f"xAdv{name}"
    y_var = f"yAdv{name}"

    restrictions: dict[str, set[GridPos]] = {d: set() for d in DIR_TO_DELTA}
    for y in range(spec.height):
        for x in range(spec.width):
            if is_blocked_env(spec, x, y):
                continue
            for direction, (dx, dy) in DIR_TO_DELTA.items():
                if _adversary_blocked(spec, x + dx, y + dy):
                    restrictions[direction].add(GridPos(x=x, y=y))

    return [
        Formula(
            f"Adv{name}CannotMove{direction.capitalize()}",
            cell_disjunction(restrictions[direction], x_var=x_var, y_var=y_var),
        )
        for direction in ("north", "east", "south", "west")
    ]


def _turn_of(spec: GridSpec, adv_spec: AdversarySpec) -> int:
    """Turn value on which this adversary acts (the agent owns turn 0)."""
    return [a.name for a in spec.adversaries].index(adv_spec.name) + 1


def _offset(var: str, delta: int) -> str:
    return var if delta == 0 else f"{var}{delta:+d}"


def _other_adversary_at_target(spec: GridSpec, name: str, dx: int, dy: int) -> str | None:
    terms = [
        f"(xAdv{o.name}={_offset(f'xAdv{name}', dx)} & yAdv{o.name}={_offset(f'yAdv{name}', dy)})"
        for o in spec.adversaries
        if o.name != name
    ]
    return " | ".join(terms) if terms else None


def _move_update(name: str, dx: int, dy: int, blocked: str | None) -> str:
    """Update moving by (dx, dy) unless ``blocked`` holds (then stay put)."""
    x_var, y_var = f"xAdv{name}", f"yAdv{name}"
    if blocked is None:
        x_expr, y_expr = _offset(x_var, dx), _offset(y_var, dy)
    else:
        x_expr = x_var if dx == 0 else f"(({blocked}) ? {x_var} : {_offset(x_var, dx)})"
        y_expr = y_var if dy == 0 else f"(({blocked}) ? {y_var} : {_offset(y_var, dy)})"
    return f"({x_var}'={x_expr}) & ({y_var}'={y_expr})"


# ---------------------------------------------------------------------------
# Slippery commands for the adversary
# ---------------------------------------------------------------------------

def _adv_slippery_commands(spec: GridSpec, adv_spec: AdversarySpec) -> list[str]:
    """
    Probabilistic slippery-tile commands for the adversary (turn=<index+1>).

    Uses the exact per-cell distribution of the agent's tiles, with outcomes
    landing in lava folded into staying put (the adversary never enters lava).
    """
    if not spec.all_slippery:
        return []

    name = adv_spec.name
    agent = spec.agent.name
    turn = _turn_of(spec, adv_spec)
    x_var, y_var = f"xAdv{name}", f"yAdv{name}"
    commands: list[str] = []

    for group in slippery_groups(spec, fold=lambda pos, dist: fold_blocked(spec, pos, dist)):
        cells = cell_disjunction(set(group.cells), x_var=x_var, y_var=y_var)
        guard = f"turn={turn} & !{agent}IsTerminal & ({cells})"
        action = f"Adv{name}_{_CARDINAL_ACTION_NAMES[group.direction]}"
        branches = []
        for (dx, dy), prob in sorted(group.dist, key=lambda item: (item[0][1], item[0][0])):
            blocked = _other_adversary_at_target(spec, name, dx, dy) if (dx, dy) != (0, 0) else None
            branches.append(f"{_format_prob(prob)} : {_move_update(name, dx, dy, blocked)}")
        commands.append(f"[{action}] {guard} ->\n    " + " +\n    ".join(branches) + ";")

    return commands


# ---------------------------------------------------------------------------
# Main adversary module builder
# ---------------------------------------------------------------------------

def build_adversary_module(
    spec: GridSpec,
    adv_spec: AdversarySpec,
    *,
    initial_states: InitialStates = "all",
) -> str:
    """
    Build a PRISM module for a single adversary that moves like the agent.

    The adversary:
    - acts on turn=<its 1-based index> (agent acts on turn=0)
    - has 4 cardinal move actions that are always enabled while the game is
      live; blocked moves (wall, lava, another adversary) leave it in place
    - has slippery-tile probabilistic transitions (if slippery tiles exist)
    - once the game is over every adversary action is a self-loop so the turn
      cycle never deadlocks
    """
    name = adv_spec.name
    agent = spec.agent.name
    turn = _turn_of(spec, adv_spec)
    x0 = adv_spec.start.x
    y0 = adv_spec.start.y

    # Build the !IsOnSlippery guard inline (no separate global formula needed)
    if spec.all_slippery:
        on_slip = cell_disjunction(spec.all_slippery, x_var=f"xAdv{name}", y_var=f"yAdv{name}")
        not_on_slippery = f"!({on_slip})"
    else:
        not_on_slippery = "true"

    x_min, x_max, y_min, y_max = spec.walkable_bounds
    lines = [
        f"module Adv{name}",
        f"    xAdv{name} : [{x_min}..{x_max}]{var_init(x0, initial_states)};",
        f"    yAdv{name} : [{y_min}..{y_max}]{var_init(y0, initial_states)};",
        "",
    ]

    for direction in ("North", "East", "South", "West"):
        dx, dy = DIR_TO_DELTA[direction.lower()]
        blocked = f"Adv{name}CannotMove{direction}"
        other = _other_adversary_at_target(spec, name, dx, dy)
        if other:
            blocked = f"{blocked} | {other}"
        guard = f"turn={turn} & !{agent}IsTerminal & {not_on_slippery}"
        lines.append(
            f"    [Adv{name}_Move_{direction}] {guard} -> {_move_update(name, dx, dy, blocked)};"
        )

    slippery_cmds = _adv_slippery_commands(spec, adv_spec)
    if slippery_cmds:
        lines.append("")
        lines.extend(f"    {cmd}" for cmd in slippery_cmds)

    # Game over: keep the turn cycle alive with self-loops
    lines.append("")
    for direction in ("North", "East", "South", "West"):
        lines.append(f"    [Adv{name}_Move_{direction}] turn={turn} & {agent}IsTerminal -> true;")

    lines.append("endmodule")
    return "\n".join(lines)
