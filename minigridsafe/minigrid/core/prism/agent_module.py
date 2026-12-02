from __future__ import annotations

from .ir import GridSpec, InitialStates, var_init
from .slippery_module import _format_prob

AGENT_TURN = 0

def build_agent_module(
    spec: GridSpec,
    *,
    slippery_commands: list[str] | None = None,
    turn_based: bool = False,
    initial_states: InitialStates = "all",
) -> str:
    slippery_commands = slippery_commands or []
    if spec.agent.mode == "cardinal":
        return _build_cardinal_agent_module(
            spec, slippery_commands, turn_based=turn_based, initial_states=initial_states
        )
    if turn_based:
        raise NotImplementedError(
            "Turn-based (adversary) PRISM export is only supported for cardinal agents."
        )
    return _build_omnidirectional_agent_module(spec, initial_states=initial_states)


def _plain_move(agent: str, suffix: str, p_stuck: float) -> str:
    """Deterministic move via the ``x<agent><suffix>`` formulas, optionally stuck."""
    move = f"(x{agent}'=x{agent}{suffix}) & (y{agent}'=y{agent}{suffix})"
    if p_stuck <= 0.0:
        return move
    stay = f"(x{agent}'=x{agent}) & (y{agent}'=y{agent})"
    return f"{_format_prob(p_stuck)} : {stay} + {_format_prob(1.0 - p_stuck)} : {move}"


def _build_cardinal_agent_module(
    spec: GridSpec,
    slippery_commands: list[str],
    *,
    turn_based: bool = False,
    initial_states: InitialStates = "all",
) -> str:
    agent = spec.agent.name
    x0 = spec.agent.start.x
    y0 = spec.agent.start.y

    # In turn-based mode the agent acts on turn=0; terminal condition also
    # includes AgentCaught so we use !AgentIsTerminal as the live guard.
    if turn_based:
        # !AgentIsTerminal already covers !AgentDone, !IsInGoal, !IsInLava, !AgentCaught
        move_guard = f"turn={AGENT_TURN} & !{agent}IsTerminal & !{agent}IsOnSlippery"
    else:
        move_guard = f"!{agent}Done & !{agent}IsOnSlippery & !{agent}IsInLava & !{agent}IsInGoal"

    p_stuck = spec.agent.stuck_prob
    x_min, x_max, y_min, y_max = spec.walkable_bounds
    lines = [
        f"module {agent}",
        f"    x{agent} : [{x_min}..{x_max}]{var_init(x0, initial_states)};",
        f"    y{agent} : [{y_min}..{y_max}]{var_init(y0, initial_states)};",
        f"    {agent}Done : bool{var_init(False, initial_states)};",
        "",
        f"    [{agent}_Move_North] {move_guard} -> {_plain_move(agent, 'N', p_stuck)};",
        f"    [{agent}_Move_East]  {move_guard} -> {_plain_move(agent, 'E', p_stuck)};",
        f"    [{agent}_Move_South] {move_guard} -> {_plain_move(agent, 'S', p_stuck)};",
        f"    [{agent}_Move_West]  {move_guard} -> {_plain_move(agent, 'W', p_stuck)};",
    ]

    if slippery_commands:
        lines.append("")
        lines.extend(f"    {command}" for command in slippery_commands)

    if turn_based:
        done_trigger = f"{agent}IsTerminal"
    else:
        done_trigger = f"({agent}IsInGoal | {agent}IsInLava)"

    lines.extend(
        [
            "",
            f"    [{agent}_done] !{agent}Done & {done_trigger} -> ({agent}Done'=true);",
            f"    [{agent}_done] {agent}Done -> true;",
            "endmodule",
        ]
    )
    return "\n".join(lines)


def _build_omnidirectional_agent_module(
    spec: GridSpec, *, initial_states: InitialStates = "all"
) -> str:
    agent = spec.agent.name
    x0 = spec.agent.start.x
    y0 = spec.agent.start.y
    view0 = 0 if spec.agent.direction is None else spec.agent.direction

    x_min, x_max, y_min, y_max = spec.walkable_bounds
    lines = [
        f"module {agent}",
        f"    x{agent} : [{x_min}..{x_max}]{var_init(x0, initial_states)};",
        f"    y{agent} : [{y_min}..{y_max}]{var_init(y0, initial_states)};",
        f"    view{agent} : [0..3]{var_init(view0, initial_states)};",
        f"    {agent}Done : bool{var_init(False, initial_states)};",
        "",
        f"    [{agent}_Turn_Right] !{agent}Done & !{agent}IsInGoal & !{agent}IsInLava -> (view{agent}'=mod(view{agent} + 1, 4));",
        f"    [{agent}_Turn_Left]  !{agent}Done & !{agent}IsInGoal & !{agent}IsInLava & view{agent}>0 -> (view{agent}'=view{agent} - 1);",
        f"    [{agent}_Turn_Left]  !{agent}Done & !{agent}IsInGoal & !{agent}IsInLava & view{agent}=0 -> (view{agent}'=3);",
        "",
        f"    [{agent}_Forward] !{agent}Done & !{agent}IsInGoal & !{agent}IsInLava & view{agent}=0 & !{agent}CannotMoveEast  -> (x{agent}'=x{agent}E) & (y{agent}'=y{agent}E);",
        f"    [{agent}_Forward] !{agent}Done & !{agent}IsInGoal & !{agent}IsInLava & view{agent}=1 & !{agent}CannotMoveSouth -> (x{agent}'=x{agent}S) & (y{agent}'=y{agent}S);",
        f"    [{agent}_Forward] !{agent}Done & !{agent}IsInGoal & !{agent}IsInLava & view{agent}=2 & !{agent}CannotMoveWest  -> (x{agent}'=x{agent}W) & (y{agent}'=y{agent}W);",
        f"    [{agent}_Forward] !{agent}Done & !{agent}IsInGoal & !{agent}IsInLava & view{agent}=3 & !{agent}CannotMoveNorth -> (x{agent}'=x{agent}N) & (y{agent}'=y{agent}N);",
        "",
        f"    [{agent}_done] !{agent}Done & ({agent}IsInGoal | {agent}IsInLava) -> ({agent}Done'=true);",
        f"    [{agent}_done] {agent}Done -> true;",
        "endmodule",
    ]
    return "\n".join(lines)
