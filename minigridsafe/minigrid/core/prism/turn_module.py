"""
Build the TurnModule for turn-based (SMG) PRISM models.

Turn 0 = agent's turn.
Turn i = adversary i's turn (1-indexed).

Turn enforcement is via action label synchronization: the TurnModule only lets
a label fire on its owner's turn, and PRISM's parallel composition requires all
modules sharing a label to agree.  The agent/adversary modules additionally
repeat a ``turn=`` guard in their own commands (redundant but harmless).
"""
from __future__ import annotations

from .ir import InitialStates, var_init


def build_turn_module(
    agent_labels: list[str],
    adversary_label_groups: list[list[str]],
    *,
    initial_states: InitialStates = "all",
) -> str:
    """
    Build the TurnModule.

    agent_labels: action labels owned by the agent (all fire on turn=0).
    adversary_label_groups: one list of labels per adversary, in order.
        Adversary i fires on turn=i+1 and advances turn to (i+2) % (N+1),
        where N = len(adversary_label_groups).
    """
    for group in adversary_label_groups:
        if isinstance(group, str):
            raise TypeError(
                "adversary_label_groups must be a list of label lists, got a bare string "
                f"{group!r}"
            )
    n = len(adversary_label_groups)
    lines = [
        "module TurnModule",
        f"    turn : [0..{n}]{var_init(0, initial_states)};",
        "",
    ]

    for label in agent_labels:
        lines.append(f"    [{label}] turn=0 -> (turn'=1);")

    for i, labels in enumerate(adversary_label_groups):
        turn_val = i + 1
        next_turn = (turn_val + 1) % (n + 1)
        lines.append("")
        for label in labels:
            lines.append(f"    [{label}] turn={turn_val} -> (turn'={next_turn});")

    lines.append("endmodule")
    return "\n".join(lines)
