# Minigrid PRISM exporter

This package exports a live Minigrid environment instance directly to PRISM text.

## Current scope

- one agent (cardinal or omnidirectional)
- walls, goals, lava
- plain and directional slippery tiles (cardinal mode)
- formulas + `module Agent`
- adversaries (cardinal mode only), see below

## Not included yet

- keys, locked doors, boxes
- one-way tiles
- rewards
- adversaries with omnidirectional agents (raises `NotImplementedError`)

## Usage

```python
from minigrid.core.prism import export_prism

text = export_prism(env)                                    # single agent MDP
text = export_prism(env, adversary_mode="strategy")        # MDP, adversaries follow baked-in policy
text = export_prism(env, adversary_mode="adversarial")     # SMG, adversaries are free players
text = export_prism(env, initial_states="start")           # only the env's start state is initial
```

`env.to_prism(...)` / `env.write_prism(path, ...)` accept the same arguments.

### Options

| argument | values | meaning |
|---|---|---|
| `model_type` | `None` (default), `"mdp"`, `"smg"` | Optional; derived from `adversary_mode` (SMG for `"adversarial"` on an env with adversaries, MDP otherwise). Passing a contradicting value raises `ValueError` |
| `adversary_mode` | `"none"`, `"strategy"`, `"adversarial"` | `"none"` ignores adversaries; `"strategy"` bakes each adversary's GoTo/FollowPlayer/DoNothing policy into an MDP; `"adversarial"` makes every adversary a player of a stochastic multiplayer game |
| `initial_states` | `"all"`, `"start"` | `"all"` (default): every state in the variable ranges is initial (`init true endinit`, or `init turn=0 endinit` with adversaries, i.e. agent to move). `"start"`: inline `init` values for the environment's start state |

Invalid combinations raise `ValueError`.

## Design notes

- Coordinates are the environment's grid coordinates (0-based, the wall border
  included). Variable ranges are the bounding box of the non-wall cells.
- Deterministic movement commands are generated from grid geometry.
- Cardinal slippery commands are generated from the Python tile objects via
  `transition_distribution(...)`. That distribution is position dependent
  (blocked outcomes are folded into staying put), so cells are grouped by their
  exact distribution rather than assuming one representative per tile type.
- With adversaries the model is turn based: agent on `turn=0`, adversary *i* on
  `turn=i+1`. Once the agent is terminal (goal, lava, done, caught) adversary
  actions are self-loops so the model has no deadlocks.
- `agent_stuck_prob` of the environment is exported: with that probability a
  cardinal move is a no-op (before slipping is applied), like in `step()`.
- Free (SMG) adversaries mirror `Adversary._move_if_possible`: all four moves
  are always enabled; a move into a wall, lava or a cell occupied by another
  adversary leaves the adversary in place.
- Strategy mode encodes the adversary's *complete plan* (all tasks, `repeating`,
  durations): variables `taskAdv<Name>` (front task) and `stepsAdv<Name>` (steps on
  it) are added, and one PRISM step equals one `Adversary.step` (completed tasks are
  skipped, then the first incomplete one acts). GoTo/FollowPlayer use the same greedy
  BFS direction and tie-breaking as `CardinalPlanner`, DoRandom is a uniform choice
  over the four moves, and moves slip / get blocked like a free adversary's.
  Limitation: the planner's avoidance of cells occupied by *other* adversaries is
  not encoded (a warning is emitted for several GoTo/FollowPlayer adversaries).
  `make_obs_to_values(env, include_plan_state=True)` maps the runtime state to these
  variables. With `initial_states="all"` the state space grows with
  plan length x durations; prefer `"start"` for large plans.
- Omnidirectional mode exports deterministic turning and forward motion.
  Slippery dynamics are only emitted for cardinal motion, matching the Python step logic.
- Variable-free formulas use a rectangle decomposition of cell sets to keep the
  generated text small.

## Tests

`tests/test_prism.py` checks the structure of the output; `tests/test_prism_semantics.py`
builds the explicit model with Tempest and compares every transition with the real
environment (`env.step`, `Adversary._step_cardinal`, `Adversary.step`), enumerating
slippery/stuck outcomes exactly. Both need `TEMPEST_DIR` (default
`~/research/tempest/build/release`) and are skipped without a Tempest binary.

## Checking an export

With a Storm/Tempest binary: `tempest --prism model.prism --prop 'Pmax=? [F "AgentGoal"]'`
(for SMGs `'<<p1>> Pmax=? [F "AgentGoal"]'`).
