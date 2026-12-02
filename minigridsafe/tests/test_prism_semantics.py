"""Semantic (1:1) tests of the PRISM translation.

The exported PRISM program is built into an explicit model with Tempest
(``--exportbuild model.drn``) and every (state, action) transition is compared
with the *actual* Python environment:

* the agent half of a step is obtained by running ``env.step`` (adversaries
  frozen) in the same state, enumerating the outcomes of slippery tiles and
  agent stuck-probabilities exactly (no sampling);
* the adversary half of an SMG is obtained from ``Adversary._step_cardinal``;
* strategy-mode adversaries are compared with ``Adversary.step`` of a fresh
  task manager.

Skipped when the Tempest binary is not available (set ``TEMPEST_DIR``).
"""
from __future__ import annotations

import itertools
import os
import random
import re
import subprocess
import warnings

import pytest

from collections import deque

import numpy as np

from minigrid.core.adversary import Adversary, DoNothing, DoRandom, FollowPlayer, GoTo
from minigrid.core.prism import export_prism
from minigrid.core.slippery import SlipperyTile, isSlippery
from minigrid.envs.ascii_env import AsciiEnv

TEMPEST_DIR = os.environ.get(
    "TEMPEST_DIR", os.path.expanduser("~/research/tempest/build/release")
)
TEMPEST = os.path.join(TEMPEST_DIR, "bin", "tempest")

pytestmark = pytest.mark.skipif(
    not os.path.exists(TEMPEST), reason="tempest binary not available"
)

MAX_STATES = 400  # per test, sampled with a fixed seed


# ---------------------------------------------------------------------------
# Test environments
# ---------------------------------------------------------------------------

SLIP_LAYOUT = [
    "#######",
    "#A.V..#",
    "#.uSd.#",
    "#lSSSr#",
    "#.dSu.#",
    "#...G.#",
    "#######",
]

ADV_LAYOUT = [
    "######",
    "#A..V#",
    "#.S..#",
    "#..uG#",
    "######",
]

PLAIN_LAYOUT = [
    "#######",
    "#A....#",
    "#.##V.#",
    "#.....#",
    "#....G#",
    "#######",
]


class _SlipEnv(AsciiEnv):
    def layout(self):
        return SLIP_LAYOUT


class _AdvEnv(AsciiEnv):
    """Optionally slippery arena with adversaries given as (color, pos, tasks)."""

    def __init__(self, adversaries=(), layout=None, **kwargs):
        self._arena = layout or ADV_LAYOUT
        super().__init__(**kwargs)
        for color, pos, tasks, *rest in adversaries:
            self.add_adversary(
                Adversary(
                    adversary_pos=pos,
                    color=color,
                    tasks=tasks,
                    repeating=bool(rest and rest[0]),
                )
            )

    def layout(self):
        return self._arena


def _make(cls, **kwargs):
    env = cls(agent_mode="cardinal", render_mode=None, **kwargs)
    env.reset(seed=0)
    env.max_steps = 10**9
    return env


# ---------------------------------------------------------------------------
# PRISM side: build the explicit model with Tempest and parse the DRN export
# ---------------------------------------------------------------------------

_VAL = re.compile(r"^//\[(.*)\]$")


def _parse_valuation(text: str) -> tuple:
    items = {}
    for token in text.split("&"):
        token = token.strip()
        if "=" in token:
            name, value = token.split("=")
            items[name.strip()] = int(value)
        elif token.startswith("!"):
            items[token[1:]] = False
        elif token:
            items[token] = True
    return tuple(sorted(items.items()))


def build_explicit_model(env, tmp_path, **export_kwargs):
    """Return {state: {action_label: {successor: probability}}}; states are
    sorted tuples of (variable, value) pairs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        text = export_prism(env, **export_kwargs)
    prism = tmp_path / "model.prism"
    drn = tmp_path / "model.drn"
    prism.write_text(text)
    result = subprocess.run(
        [
            "nice", "-n", "19", TEMPEST, "--prism", str(prism),
            "--buildchoicelab", "--buildstateval", "--exportbuild", str(drn), "drn",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "LD_LIBRARY_PATH": os.path.join(TEMPEST_DIR, "lib")},
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    states: dict[int, tuple] = {}
    raw: dict[int, dict[str, dict[int, float]]] = {}
    current = None
    action = None
    for line in drn.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("state "):
            current = int(stripped.split()[1])
            raw[current] = {}
            action = None
        elif current is not None and (m := _VAL.match(stripped)):
            states[current] = _parse_valuation(m.group(1))
        elif stripped.startswith("action "):
            action = stripped.split(None, 1)[1]
            assert action not in raw[current], f"duplicate enabled action {action} in {states.get(current)}"
            raw[current][action] = {}
        elif current is not None and action is not None and ":" in stripped and not stripped.startswith("//"):
            succ, prob = stripped.split(":")
            raw[current][action][int(succ)] = float(prob)

    model = {}
    for sid, actions in raw.items():
        model[states[sid]] = {
            label: {states[s]: p for s, p in succs.items()} for label, succs in actions.items()
        }
    return model


def _val(state: tuple) -> dict:
    return dict(state)


def _with_turn(state: tuple, turn: int) -> tuple:
    return tuple(sorted({**dict(state), "turn": turn}.items()))


def _project(dist: dict, keys: tuple[str, ...]) -> dict:
    out: dict = {}
    for state, prob in dist.items():
        v = _val(state)
        k = tuple(v[name] for name in keys)
        out[k] = out.get(k, 0.0) + prob
    return out


def _assert_dist_equal(got: dict, expected: dict, context: str):
    keys = set(got) | set(expected)
    for key in keys:
        assert got.get(key, 0.0) == pytest.approx(expected.get(key, 0.0), abs=1e-9), (
            f"{context}: outcome {key}: prism={got.get(key, 0.0)} python={expected.get(key, 0.0)}\n"
            f"prism={got}\npython={expected}"
        )


# ---------------------------------------------------------------------------
# Python side: exact outcome enumeration of the real environment code
# ---------------------------------------------------------------------------

class _ForcedRng:
    """Stand-in for env.np_random: ``random()`` returns a forced value."""

    def __init__(self, value: float):
        self.value = value

    def random(self):
        return self.value


def _free(env, pos) -> bool:
    """Cell that an agent/adversary can actually occupy (not a wall)."""
    cell = env.grid.get(*pos)
    return cell is None or cell.can_overlap()


def _terminal_in_python(env, agent_pos, adv_positions, done=False) -> bool:
    cell = env.grid.get(*agent_pos)
    if done or (cell is not None and cell.type in ("goal", "lava")):
        return True
    return any(tuple(p) == tuple(agent_pos) for p in adv_positions)


@pytest.fixture
def force_slip(monkeypatch):
    """Patch SlipperyTile.sample_move to return ``force.delta``."""

    class Box:
        delta = None

    def sample_move(self, action, intended_dir=None, *, env=None, pos=None, mode="move"):
        assert Box.delta is not None
        return Box.delta

    monkeypatch.setattr(SlipperyTile, "sample_move", sample_move)
    monkeypatch.setattr(Adversary, "step", lambda self, env: None)  # frozen unless overridden
    return Box


def _slip_branches(env, cell, action, pos):
    if isSlippery(cell):
        return list(cell.transition_distribution(int(action), env=env, pos=tuple(pos)).items())
    return [(None, 1.0)]


def agent_half(env, force, pos, action, adv_positions):
    """Distribution over (agent_pos, terminated) of one agent move (adversaries frozen)."""
    stuck = float(getattr(env, "agent_stuck_prob", 0.0))
    stuck_branches = [(1.0, 1.0)] if stuck == 0.0 else [(0.0, stuck), (1.0, 1.0 - stuck)]
    out: dict = {}
    cell = env.grid.get(*pos)
    for rng_value, p_stuck in stuck_branches:
        slip = _slip_branches(env, cell, action, pos) if rng_value == 1.0 else [(None, 1.0)]
        for delta, p_slip in slip:
            env.agent_pos = tuple(pos)
            env.step_count = 0
            env._np_random = _ForcedRng(rng_value)
            for adv, apos in zip(env.adversaries, adv_positions):
                adv.adversary_pos = tuple(apos)
            force.delta = delta
            _, _, terminated, _, _ = env.step(int(action))
            key = (tuple(int(v) for v in env.agent_pos), bool(terminated))
            out[key] = out.get(key, 0.0) + p_stuck * p_slip
    return out


def _sample(items, seed=0, k=MAX_STATES):
    items = sorted(items)
    if len(items) <= k:
        return items
    return random.Random(seed).sample(items, k)


ACTIONS = {"North": "north", "East": "east", "South": "south", "West": "west"}


# ---------------------------------------------------------------------------
# Single agent (MDP)
# ---------------------------------------------------------------------------

SINGLE_AGENT_CASES = {
    "plain": (_SlipEnv, {"layout": PLAIN_LAYOUT}),
    "slippery": (_SlipEnv, {"slip_forward": 0.5, "slip_left": 0.2, "slip_right": 0.2, "slip_backward": 0.1}),
    "slippery_tilt_stuck": (
        _SlipEnv,
        {
            "slip_forward": 0.6, "slip_left": 0.15, "slip_right": 0.15,
            "tilt_bonus": 0.1, "action_stuck_prob": 0.1,
        },
    ),
    "agent_stuck": (_SlipEnv, {"slip_forward": 0.7, "slip_left": 0.15, "slip_right": 0.15, "agent_stuck_prob": 0.2}),
}


@pytest.mark.parametrize("case", SINGLE_AGENT_CASES)
def test_single_agent_transitions_match_environment(case, tmp_path, force_slip):
    cls, kwargs = SINGLE_AGENT_CASES[case]
    env = _make(cls, **kwargs)
    model = build_explicit_model(env, tmp_path)

    live = []
    for state, actions in model.items():
        v = _val(state)
        pos = (v["xAgent"], v["yAgent"])
        if not _free(env, pos):
            continue  # unreachable: `init all` also covers interior wall cells
        terminal = _terminal_in_python(env, pos, [], v["AgentDone"])
        if terminal:
            # Only the absorbing `done` action; never a move.
            assert set(actions) == {"Agent_done"}, (state, actions)
            (succ,) = actions["Agent_done"]
            assert dict(succ)["xAgent"] == pos[0] and dict(succ)["yAgent"] == pos[1]
            assert dict(succ)["AgentDone"] is True
        else:
            assert set(actions) == {f"Agent_Move_{d}" for d in ACTIONS}, (state, actions)
            live.append((state, pos))

    assert live
    for state, pos in _sample(live):
        for direction, member in ACTIONS.items():
            expected = agent_half(env, force_slip, pos, getattr(env.actions, member), [])
            expected = {k[0]: p for k, p in _merge_terminal(expected).items()}
            got = _project(model[state][f"Agent_Move_{direction}"], ("xAgent", "yAgent"))
            _assert_dist_equal(got, expected, f"{case} {dict(state)} {direction}")
            for succ in model[state][f"Agent_Move_{direction}"]:
                assert dict(succ)["AgentDone"] is False


def _merge_terminal(dist):
    out = {}
    for (pos, terminated), p in dist.items():
        out[(pos, terminated)] = out.get((pos, terminated), 0.0) + p
    return out


# ---------------------------------------------------------------------------
# Adversarial SMG (free adversaries)
# ---------------------------------------------------------------------------

SMG_CASES = {
    "one_adversary_slippery": dict(
        adversaries=[("blue", (3, 1), [GoTo((1, 3))])],
        kwargs={"slip_forward": 0.6, "slip_left": 0.2, "slip_right": 0.2},
    ),
    "two_adversaries": dict(
        adversaries=[("blue", (3, 1), [GoTo((1, 3))]), ("yellow", (2, 2), [GoTo((4, 2))])],
        kwargs={"slip_forward": 0.6, "slip_left": 0.2, "slip_right": 0.2, "agent_stuck_prob": 0.1},
    ),
}


@pytest.mark.parametrize("case", SMG_CASES)
def test_smg_transitions_match_environment(case, tmp_path, force_slip, monkeypatch):
    cfg = SMG_CASES[case]
    env = _make(_AdvEnv, adversaries=cfg["adversaries"], **cfg["kwargs"])
    model = build_explicit_model(env, tmp_path, adversary_mode="adversarial")
    advs = env.adversaries
    n = len(advs)
    adv_vars = [(f"xAdv{a.name}", f"yAdv{a.name}") for a in advs]

    def adv_positions(v):
        return [(v[x], v[y]) for x, y in adv_vars]

    by_turn = {t: [] for t in range(n + 1)}
    for state in model:
        v = _val(state)
        if all(_free(env, p) for p in [(v["xAgent"], v["yAgent"])] + adv_positions(v)):
            by_turn[v["turn"]].append(state)

    # --- agent turn (turn=0) -------------------------------------------------
    live = []
    for state in by_turn[0]:
        v = _val(state)
        pos = (v["xAgent"], v["yAgent"])
        if _terminal_in_python(env, pos, adv_positions(v), v["AgentDone"]):
            assert set(model[state]) == {"Agent_done"}, (state, model[state])
        else:
            assert set(model[state]) == {f"Agent_Move_{d}" for d in ACTIONS}
            live.append(state)
    assert live

    for state in _sample(live):
        v = _val(state)
        pos = (v["xAgent"], v["yAgent"])
        for direction, member in ACTIONS.items():
            expected = agent_half(env, force_slip, pos, getattr(env.actions, member), adv_positions(v))
            succs = model[state][f"Agent_Move_{direction}"]
            got = {}
            for succ, p in succs.items():
                s = _val(succ)
                assert s["turn"] == 1 and adv_positions(s) == adv_positions(v)
                terminal = _terminal_in_python(env, (s["xAgent"], s["yAgent"]), adv_positions(s))
                key = ((s["xAgent"], s["yAgent"]), terminal)
                got[key] = got.get(key, 0.0) + p
            _assert_dist_equal(got, expected, f"{case} agent {dict(state)} {direction}")

    # --- adversary turns -----------------------------------------------------
    for i, adv in enumerate(advs):
        turn = i + 1
        next_turn = (turn + 1) % (n + 1)
        live_adv = []
        for state in by_turn[turn]:
            v = _val(state)
            pos = (v["xAgent"], v["yAgent"])
            if _terminal_in_python(env, pos, adv_positions(v), v["AgentDone"]):
                # game over: adversary actions are self loops
                for label, succs in model[state].items():
                    assert label.startswith(f"Adv{adv.name}_Move_")
                    assert set(succs) == {_with_turn(state, next_turn)}, (state, label, succs)
            else:
                assert set(model[state]) == {f"Adv{adv.name}_Move_{d}" for d in ACTIONS}
                live_adv.append(state)
        assert live_adv

        for state in _sample(live_adv, seed=turn):
            v = _val(state)
            for direction, member in ACTIONS.items():
                expected = _adversary_half(env, force_slip, adv, getattr(env.actions, member), v, adv_vars, advs)
                got = {}
                for succ, p in model[state][f"Adv{adv.name}_Move_{direction}"].items():
                    s = _val(succ)
                    assert s["turn"] == next_turn
                    assert (s["xAgent"], s["yAgent"]) == (v["xAgent"], v["yAgent"])
                    key = tuple(adv_positions(s))
                    got[key] = got.get(key, 0.0) + p
                _assert_dist_equal(got, expected, f"{case} {adv.name} {dict(state)} {direction}")


def _adversary_half(env, force, adv, action, v, adv_vars, advs):
    """Exact distribution of all adversary positions after ``adv`` takes ``action``."""
    out: dict = {}
    pos = (v[adv_vars[advs.index(adv)][0]], v[adv_vars[advs.index(adv)][1]])
    cell = env.grid.get(*pos)
    for delta, p in _slip_branches(env, cell, action, pos):
        env.agent_pos = (v["xAgent"], v["yAgent"])
        for a, (xv, yv) in zip(advs, adv_vars):
            a.adversary_pos = (v[xv], v[yv])
        force.delta = delta
        adv._step_cardinal(action, env)
        key = tuple(tuple(int(c) for c in a.adversary_pos) for a in advs)
        out[key] = out.get(key, 0.0) + p
    return out


# ---------------------------------------------------------------------------
# Strategy mode (adversary executes its complete task plan)
# ---------------------------------------------------------------------------

class _Need(Exception):
    def __init__(self, probs):
        self.probs = probs


_CHOOSE = [None]


@pytest.fixture
def scripted(monkeypatch):
    """Route every random choice of the environment through ``_CHOOSE[0]``."""

    def randint(n, *args, **kwargs):
        return _CHOOSE[0]([(k, 1.0 / n) for k in range(n)])

    def sample_move(self, action, intended_dir=None, *, env=None, pos=None, mode="move"):
        dist = self.transition_distribution(int(action), env=env, pos=tuple(pos), mode=mode)
        return _CHOOSE[0](list(dist.items()))

    monkeypatch.setattr(np.random, "randint", randint)
    monkeypatch.setattr(SlipperyTile, "sample_move", sample_move)


def enumerate_outcomes(run) -> dict:
    """Exhaustively explore all random choices made by ``run(...)``.

    ``run()`` must (re)initialise the state, execute one adversary step and
    return a hashable observation.  Returns {observation: probability}.
    """
    results: dict = {}

    def explore(script):
        state = {"k": 0, "w": 1.0}

        def choose(options):
            k = state["k"]
            state["k"] += 1
            if k < len(script):
                value, prob = options[script[k]]
                state["w"] *= prob
                return value
            raise _Need([p for _, p in options])

        _CHOOSE[0] = choose
        try:
            outcome = run()
        except _Need as need:
            for index in range(len(need.probs)):
                explore(script + (index,))
            return
        results[outcome] = results.get(outcome, 0.0) + state["w"]

    explore(())
    return results


def plan_step_outcomes(env, adv, i, steps, agent, pos):
    """Distribution over (adversary pos, task index, steps) after one adversary step
    when the plan's front task is ``i`` with ``steps`` steps spent on it."""

    def run():
        env.agent_pos = tuple(agent)
        adv.adversary_pos = tuple(pos)
        adv.task_manager = None
        adv._ensure_task_manager(env)
        manager = adv.task_manager
        tasks = list(adv._plan_tasks)
        for task in tasks:
            if hasattr(task, "steps"):
                task.steps = 0
        if manager.repeating:
            manager.tasks = deque(tasks[i:] + tasks[:i])
        else:
            manager.tasks = list(tasks[i:])
        if i < len(tasks) and hasattr(tasks[i], "steps"):
            tasks[i].steps = steps
        adv.step(env)
        front = manager.tasks[0] if manager.tasks else None
        index = next(j for j, t in enumerate(tasks) if t is front) if front is not None else len(tasks)
        spent = getattr(front, "steps", 0) if front is not None else 0
        return (tuple(int(c) for c in adv.adversary_pos), index, spent)

    return enumerate_outcomes(run)


PLAN_SLIP = {"slip_forward": 0.6, "slip_left": 0.2, "slip_right": 0.2}
PLAN_CASES = {
    "goto": dict(plan=[GoTo((4, 3))], layout=PLAIN_LAYOUT),
    "goto_then_stay": dict(plan=[GoTo((4, 3)), DoNothing(2)], layout=PLAIN_LAYOUT),
    "patrol_repeating": dict(
        plan=[GoTo((4, 3)), DoNothing(2), GoTo((1, 3)), DoNothing(1)], layout=PLAIN_LAYOUT, repeating=True
    ),
    "follow": dict(plan=[FollowPlayer()], layout=PLAIN_LAYOUT),
    "follow_random_nothing": dict(
        plan=[FollowPlayer(2), DoRandom(2), DoNothing(1)], layout=PLAIN_LAYOUT
    ),
    "donothing": dict(plan=[DoNothing()], layout=PLAIN_LAYOUT),
    "slippery_random_goto": dict(
        plan=[GoTo((1, 3)), DoRandom(2)], layout=ADV_LAYOUT, repeating=True, kwargs=PLAN_SLIP
    ),
}


def _canonical_plan_state(v, plan, use_steps) -> bool:
    """Reachable combinations of (task, steps) only (junk values exist under `init all`)."""
    i, s = v["taskAdvBlue"], v.get("stepsAdvBlue", 0)
    if i >= len(plan) or not (plan[i].__class__ is not GoTo and getattr(plan[i], "duration", 0) > 0):
        return s == 0
    return s <= plan[i].duration


@pytest.mark.parametrize("case", PLAN_CASES)
def test_strategy_plan_matches_environment(case, tmp_path, scripted):
    cfg = PLAN_CASES[case]
    env = _make(
        _AdvEnv,
        adversaries=[("blue", (4, 1), cfg["plan"], cfg.get("repeating", False))],
        layout=cfg["layout"],
        **cfg.get("kwargs", {}),
    )
    adv = env.adversaries[0]
    model = build_explicit_model(env, tmp_path, adversary_mode="strategy")
    plan = cfg["plan"]

    live = []
    for state in model:
        v = _val(state)
        agent, apos = (v["xAgent"], v["yAgent"]), (v["xAdvBlue"], v["yAdvBlue"])
        if v["turn"] != 1 or not (_free(env, agent) and _free(env, apos)):
            continue
        if _terminal_in_python(env, agent, [apos], v["AgentDone"]):
            assert set(model[state]) == {"AdvBlue_Step"}
            assert set(model[state]["AdvBlue_Step"]) == {_with_turn(state, 0)}
        elif _canonical_plan_state(v, plan, True):
            live.append(state)
    assert live

    for state in _sample(live, k=300):
        v = _val(state)
        expected = plan_step_outcomes(
            env, adv, v["taskAdvBlue"], v.get("stepsAdvBlue", 0),
            (v["xAgent"], v["yAgent"]), (v["xAdvBlue"], v["yAdvBlue"]),
        )
        got = _project(
            model[state]["AdvBlue_Step"], ("xAdvBlue", "yAdvBlue", "taskAdvBlue")
        )
        got_full = {}
        for succ, p in model[state]["AdvBlue_Step"].items():
            s = _val(succ)
            assert s["turn"] == 0
            key = ((s["xAdvBlue"], s["yAdvBlue"]), s["taskAdvBlue"], s.get("stepsAdvBlue", 0))
            got_full[key] = got_full.get(key, 0.0) + p
        _assert_dist_equal(got_full, expected, f"{case} {dict(state)}")


def _walkable(env):
    from minigrid.core.cardinal_task_manager import CardinalPlanner

    planner = CardinalPlanner(env.grid)
    return {(x, y) for x in range(env.width) for y in range(env.height) if planner.walkable[x, y]}


# ---------------------------------------------------------------------------
# Whole-model sanity: no deadlocks and well-formed distributions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_adv", [0, 1, 2])
@pytest.mark.parametrize("mode", ["strategy", "adversarial"])
def test_models_have_no_deadlocks_and_proper_distributions(n_adv, mode, tmp_path):
    adversaries = [("blue", (3, 1), [GoTo((1, 3))]), ("yellow", (2, 2), [GoTo((4, 2))])][:n_adv]
    env = _make(_AdvEnv, adversaries=adversaries, slip_forward=0.6, slip_left=0.2, slip_right=0.2)
    model = build_explicit_model(env, tmp_path, adversary_mode=mode)
    for state, actions in model.items():
        assert actions, f"deadlock in {dict(state)}"
        for label, succs in actions.items():
            assert label != "__NOLABEL__", (dict(state), succs)
            assert sum(succs.values()) == pytest.approx(1.0), (state, label)


# ---------------------------------------------------------------------------
# Lockstep: real environment rollout vs. the PRISM model (incl. plan state)
# ---------------------------------------------------------------------------

def test_rollout_follows_prism_model_in_lockstep(tmp_path):
    from minigrid.core.prism import make_obs_to_values

    plan = [GoTo((4, 3)), DoNothing(2), GoTo((1, 3)), DoNothing(1)]
    env = _make(_AdvEnv, adversaries=[("blue", (4, 1), plan, True)], layout=PLAIN_LAYOUT)
    model = build_explicit_model(env, tmp_path, adversary_mode="strategy")
    to_values = make_obs_to_values(env, include_plan_state=True)

    def state_key(values):
        return tuple(sorted(values.items()))

    rng = random.Random(0)
    for episode in range(20):
        env.reset(seed=episode)
        for _ in range(40):
            before = dict(to_values(None, None))
            assert state_key(before) in model, before
            action = rng.choice(list(ACTIONS))
            _, _, terminated, _, _ = env.step(int(getattr(env.actions, ACTIONS[action])))
            after = dict(to_values(None, None))
            if terminated:
                # PRISM: the agent move may already end the game; the adversary
                # only moves while the game is live, so compare the agent part.
                assert any(
                    (dict(s)["xAgent"], dict(s)["yAgent"]) == (after["xAgent"], after["yAgent"])
                    for s in model[state_key(before)][f"Agent_Move_{action}"]
                )
                break
            mid = model[state_key(before)][f"Agent_Move_{action}"]
            reachable = {
                succ2
                for s1 in mid
                for succ2 in model[s1]["AdvBlue_Step"]
            }
            assert state_key(after) in reachable, (before, action, after)
