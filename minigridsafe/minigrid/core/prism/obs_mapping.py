from __future__ import annotations

from typing import Any, Mapping, Optional

import gymnasium as gym


def adversary_plan_state(adv) -> tuple[int, int]:
    """(index of the front task, steps spent on it) of an adversary's plan."""
    plan = adv._plan_tasks
    manager = adv.task_manager
    if manager is None or plan is None:  # not stepped yet: fresh plan
        return 0, 0
    # A completed front task is only popped at the start of the next step, which
    # matches the PRISM variables (they also advance lazily).
    front = manager.tasks[0] if manager.tasks else None
    if front is None:
        return len(plan), 0
    return next(i for i, task in enumerate(plan) if task is front), int(getattr(front, "steps", 0))


def make_obs_to_values(base_env: gym.Env, *, include_plan_state: bool = False):
    """Return a closure that maps an observation to PRISM variable values.

    Variable names match those produced by the minigridsafe PRISM exporter:
    xAgent/yAgent for the agent position, xAdvColor/yAdvColor for each
    adversary, AgentDone (always False for active states), and turn=0 when
    adversaries are present.

    With ``include_plan_state`` the adversary plan variables of the
    ``adversary_mode="strategy"`` export are added too: ``taskAdv<Color>`` (index
    of the plan's front task, ``len(plan)`` once a non-repeating plan has
    finished) and ``stepsAdv<Color>`` (steps spent on it; only for models whose
    plan has durations).
    """
    def obs_to_values(obs: Any, info: Optional[dict]) -> Mapping[str, Any]:
        x, y = base_env.unwrapped.agent_pos
        symbolic_state: dict[str, Any] = {
            "xAgent": x,
            "yAgent": y,
            "AgentDone": False,
        }
        for adv in base_env.unwrapped.adversaries:
            color = adv.color.capitalize()
            ax, ay = adv.adversary_pos
            symbolic_state[f"xAdv{color}"] = ax
            symbolic_state[f"yAdv{color}"] = ay
            if include_plan_state:
                task, steps = adversary_plan_state(adv)
                symbolic_state[f"taskAdv{color}"] = task
                symbolic_state[f"stepsAdv{color}"] = steps
        if base_env.unwrapped.adversaries:
            symbolic_state["turn"] = 0
        return symbolic_state

    return obs_to_values
