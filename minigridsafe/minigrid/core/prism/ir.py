from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ModelType = Literal["mdp", "smg"]
AgentMode = Literal["cardinal", "omnidirectional"]
DirectionName = Literal["north", "east", "south", "west"]
AdversaryMode = Literal["none", "strategy", "adversarial"]
# "all":   every state of the declared variable ranges is initial
#          (`init ... endinit`, no inline variable initialisers).
# "start": only the environment's start state is initial (inline `init` values).
InitialStates = Literal["all", "start"]


def var_init(value: int | bool, initial_states: InitialStates) -> str:
    """Inline variable initialiser; empty unless exporting from the start state."""
    if initial_states != "start":
        return ""
    return f" init {str(value).lower() if isinstance(value, bool) else value}"


@dataclass(frozen=True, slots=True)
class GridPos:
    """Grid coordinate (0-based)."""

    x: int
    y: int


@dataclass(frozen=True, slots=True)
class PlanTask:
    """One task of an adversary plan.

    kind: "GoTo", "FollowPlayer", "DoNothing", "DoRandom" or "unknown".
    goal: target cell (GoTo only).
    duration: number of steps after which the task completes (0 = never;
        GoTo completes on arrival instead).
    """

    kind: str
    goal: GridPos | None = None
    duration: int = 0


@dataclass(slots=True)
class AdversarySpec:
    """Specification for an adversary extracted from the environment.

    plan: the adversary's task list; ``repeating`` tells whether the plan
    cycles (otherwise the adversary stays put once all tasks are completed).
    """

    name: str
    start: GridPos
    plan: list[PlanTask] = field(default_factory=list)
    repeating: bool = False


@dataclass(slots=True)
class AgentSpec:
    name: str
    mode: AgentMode
    start: GridPos
    direction: int | None = None
    stuck_prob: float = 0.0  # env.agent_stuck_prob: chance a move is a no-op


@dataclass(slots=True)
class GridSpec:
    width: int
    height: int
    env: Any
    agent: AgentSpec
    walls: set[GridPos] = field(default_factory=set)
    goals: set[GridPos] = field(default_factory=set)
    lava: set[GridPos] = field(default_factory=set)
    slippery: set[GridPos] = field(default_factory=set)
    slippery_north: set[GridPos] = field(default_factory=set)
    slippery_east: set[GridPos] = field(default_factory=set)
    slippery_south: set[GridPos] = field(default_factory=set)
    slippery_west: set[GridPos] = field(default_factory=set)
    pos_to_tile: dict[GridPos, Any] = field(default_factory=dict)
    adversaries: list[AdversarySpec] = field(default_factory=list)

    @property
    def all_slippery(self) -> set[GridPos]:
        return (
            set(self.slippery)
            | set(self.slippery_north)
            | set(self.slippery_east)
            | set(self.slippery_south)
            | set(self.slippery_west)
        )

    @property
    def walkable_bounds(self) -> tuple[int, int, int, int]:
        """(x_min, x_max, y_min, y_max) of non-wall cells."""
        all_positions = {GridPos(x, y) for x in range(self.width) for y in range(self.height)}
        walkable = all_positions - self.walls
        if not walkable:
            return (0, self.width - 1, 0, self.height - 1)
        return (
            min(p.x for p in walkable),
            max(p.x for p in walkable),
            min(p.y for p in walkable),
            max(p.y for p in walkable),
        )


@dataclass(frozen=True, slots=True)
class Formula:
    name: str
    expr: str


@dataclass(frozen=True, slots=True)
class Label:
    name: str
    expr: str


@dataclass(frozen=True, slots=True)
class Command:
    action: str
    guard: str
    update: str

    def render(self) -> str:
        return f"[{self.action}] {self.guard} -> {self.update};"


@dataclass(slots=True)
class PrismModel:
    model_type: ModelType
    formulas: list[Formula] = field(default_factory=list)
    labels: list[Label] = field(default_factory=list)
    modules: list[str] = field(default_factory=list)
    player_blocks: list[str] = field(default_factory=list)
    init_expr: str | None = field(default=None)
