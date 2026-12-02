from __future__ import annotations

from typing import get_args

from .adversary_module import build_adversary_module, build_adversary_restriction_formulas
from .adversary_strategy import build_adversary_module_strategy
from .agent_module import build_agent_module
from .formulas import build_formulas
from .inspector import inspect_env
from .ir import AdversaryMode, InitialStates, ModelType, PrismModel
from .renderer import render_model
from .restrictions import build_cardinal_restrictions
from .slippery_module import build_slippery_commands
from .turn_module import build_turn_module

# Single source of truth: the Literal types in ir.py.
_ADVERSARY_MODES = get_args(AdversaryMode)
_MODEL_TYPES = get_args(ModelType)
_INITIAL_STATES = get_args(InitialStates)
_DIRECTIONS = ("North", "East", "South", "West")


def build_prism_model(
    env,
    *,
    model_type: ModelType | None = None,
    adversary_mode: AdversaryMode = "none",
    initial_states: InitialStates = "all",
) -> PrismModel:
    """Build the PRISM intermediate model for ``env``.

    adversary_mode:
        "none":        adversaries (if any) are ignored; single-agent model.
        "strategy":    MDP; adversaries follow their baked-in deterministic policy.
        "adversarial": SMG; every adversary is a free player.
    model_type:
        Optional. The model type follows from ``adversary_mode`` ("smg" for
        "adversarial" on an env with adversaries, "mdp" otherwise), so this
        only acts as an assertion: passing a value that contradicts the
        derived type raises ``ValueError``.
    initial_states:
        "all":   every state of the variable ranges is initial (``init`` block;
                 with adversaries, only states where the agent is to move).
        "start": only the environment's current start state is initial.
    """
    if model_type is not None and model_type not in _MODEL_TYPES:
        raise ValueError(f"model_type must be one of {_MODEL_TYPES}, got {model_type!r}")
    if adversary_mode not in _ADVERSARY_MODES:
        raise ValueError(
            f"adversary_mode must be one of {_ADVERSARY_MODES}, got {adversary_mode!r}"
        )
    if initial_states not in _INITIAL_STATES:
        raise ValueError(
            f"initial_states must be one of {_INITIAL_STATES}, got {initial_states!r}"
        )

    spec = inspect_env(env)

    has_adversaries = bool(spec.adversaries) and adversary_mode != "none"
    if has_adversaries and spec.agent.mode != "cardinal":
        raise NotImplementedError(
            "PRISM export with adversaries is only supported for cardinal agents."
        )

    derived_type: ModelType = (
        "smg" if has_adversaries and adversary_mode == "adversarial" else "mdp"
    )
    if model_type is not None and model_type != derived_type:
        raise ValueError(
            f"model_type={model_type!r} contradicts adversary_mode={adversary_mode!r} "
            f"(which yields an {derived_type.upper()} for this environment); "
            "omit model_type or change adversary_mode."
        )

    restrictions = build_cardinal_restrictions(spec)

    if not has_adversaries:
        formulas, labels = build_formulas(spec, restrictions)
        slippery_commands = build_slippery_commands(spec)
        agent_module = build_agent_module(
            spec, slippery_commands=slippery_commands, initial_states=initial_states
        )
        return PrismModel(
            model_type=derived_type,
            formulas=formulas,
            labels=labels,
            modules=[agent_module],
            init_expr="true" if initial_states == "all" else None,
        )

    names = [adv.name for adv in spec.adversaries]
    if len(set(names)) != len(names):
        raise ValueError(f"Adversary names must be unique for PRISM export, got {names}")

    # Formulas always include AgentCaught when adversaries are present
    formulas, labels = build_formulas(spec, restrictions, adversary_specs=spec.adversaries)

    agent_labels = [
        f"{spec.agent.name}_Move_North",
        f"{spec.agent.name}_Move_East",
        f"{spec.agent.name}_Move_South",
        f"{spec.agent.name}_Move_West",
        f"{spec.agent.name}_done",
    ]

    slippery_commands = build_slippery_commands(
        spec, guard_prefix="turn=0 & ", use_terminal_guard=True
    )
    agent_module = build_agent_module(
        spec,
        slippery_commands=slippery_commands,
        turn_based=True,
        initial_states=initial_states,
    )
    init_expr = "turn=0" if initial_states == "all" else None

    if adversary_mode == "strategy":
        # --- MDP: adversary follows baked-in A* policy ---
        adv_modules = [
            build_adversary_module_strategy(spec, adv_spec, initial_states=initial_states)
            for adv_spec in spec.adversaries
        ]
        adv_label_groups = [[f"Adv{adv_spec.name}_Step"] for adv_spec in spec.adversaries]
        turn_mod = build_turn_module(
            agent_labels, adv_label_groups, initial_states=initial_states
        )

        return PrismModel(
            model_type="mdp",
            formulas=formulas,
            labels=labels,
            modules=[agent_module, turn_mod] + adv_modules,
            init_expr=init_expr,
        )

    # --- SMG: adversary is a free second player ---
    for adv_spec in spec.adversaries:
        formulas.extend(build_adversary_restriction_formulas(spec, adv_spec))

    adv_modules = [
        build_adversary_module(spec, adv_spec, initial_states=initial_states)
        for adv_spec in spec.adversaries
    ]
    adv_label_groups = [
        [f"Adv{adv_spec.name}_Move_{d}" for d in _DIRECTIONS] for adv_spec in spec.adversaries
    ]
    turn_mod = build_turn_module(agent_labels, adv_label_groups, initial_states=initial_states)

    p1_labels = ", ".join(f"[{lbl}]" for lbl in agent_labels)
    player_blocks = [f"player p1\n    {p1_labels}\nendplayer"]
    for i, group in enumerate(adv_label_groups):
        labels_str = ", ".join(f"[{lbl}]" for lbl in group)
        player_blocks.append(f"player p{i + 2}\n    {labels_str}\nendplayer")

    return PrismModel(
        model_type="smg",
        formulas=formulas,
        labels=labels,
        modules=[agent_module, turn_mod] + adv_modules,
        player_blocks=player_blocks,
        init_expr=init_expr,
    )


def export_prism(
    env,
    *,
    model_type: ModelType | None = None,
    adversary_mode: AdversaryMode = "none",
    initial_states: InitialStates = "all",
) -> str:
    return render_model(
        build_prism_model(
            env,
            model_type=model_type,
            adversary_mode=adversary_mode,
            initial_states=initial_states,
        )
    )


def write_prism(
    env,
    path: str,
    *,
    model_type: ModelType | None = None,
    adversary_mode: AdversaryMode = "none",
    initial_states: InitialStates = "all",
) -> str:
    text = export_prism(
        env,
        model_type=model_type,
        adversary_mode=adversary_mode,
        initial_states=initial_states,
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path
