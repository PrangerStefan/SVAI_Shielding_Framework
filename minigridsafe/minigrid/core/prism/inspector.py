from __future__ import annotations

from typing import Any

from minigrid.core.adversary_tasks import DoRandom

from .ir import AdversarySpec, AgentSpec, GridPos, GridSpec, PlanTask


_TILE_GROUPS: dict[str, str] = {
    "wall": "walls",
    "goal": "goals",
    "lava": "lava",
    "slippery": "slippery",
    "slipperynorth": "slippery_north",
    "slipperyeast": "slippery_east",
    "slipperysouth": "slippery_south",
    "slipperywest": "slippery_west",
}


def grid_pos(x: int, y: int) -> GridPos:
    return GridPos(x=x, y=y)


def inspect_env(env: Any, *, agent_name: str = "Agent") -> GridSpec:
    mode = getattr(env, "agent_mode", "omnidirectional")
    agent_xy = tuple(int(v) for v in env.agent_pos)
    agent = AgentSpec(
        name=agent_name,
        mode=mode,
        start=grid_pos(*agent_xy),
        direction=None if mode == "cardinal" else int(env.agent_dir),
        stuck_prob=float(getattr(env, "agent_stuck_prob", 0.0) or 0.0),
    )

    spec = GridSpec(
        width=int(env.width),
        height=int(env.height),
        env=env,
        agent=agent,
    )

    for y in range(env.height):
        for x in range(env.width):
            tile = env.grid.get(x, y)
            pos = grid_pos(x, y)
            if tile is None:
                continue
            spec.pos_to_tile[pos] = tile
            bucket = _TILE_GROUPS.get(getattr(tile, "type", ""))
            if bucket is not None:
                getattr(spec, bucket).add(pos)

    # Collect adversary specs
    raw_adversaries = getattr(env, "adversaries", [])
    if isinstance(raw_adversaries, dict):
        raw_adversaries = list(raw_adversaries.values())

    for adv in raw_adversaries:
        ax, ay = int(adv.adversary_pos[0]), int(adv.adversary_pos[1])

        # An adversary without tasks defaults to DoRandom (see Adversary)
        raw_tasks = getattr(adv, "_tasks", None) or [DoRandom()]
        plan = []
        for task in raw_tasks:
            kind = type(task).__name__
            if kind == "GoTo":
                gx, gy = int(task.goal_position[0]), int(task.goal_position[1])
                plan.append(PlanTask("GoTo", goal=grid_pos(gx, gy)))
            elif kind in ("FollowPlayer", "DoNothing", "DoRandom"):
                plan.append(PlanTask(kind, duration=int(getattr(task, "duration", 0))))
            else:
                plan.append(PlanTask("unknown"))

        spec.adversaries.append(
            AdversarySpec(
                name=adv.name,
                start=grid_pos(ax, ay),
                plan=plan,
                repeating=bool(getattr(adv, "_repeating", False)),
            )
        )

    return spec
