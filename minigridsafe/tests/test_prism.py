"""Tests for the PRISM exporter (cheap: a handful of tiny cardinal envs)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import warnings

import gymnasium as gym
import pytest

import minigrid  # noqa: F401
from minigrid.core.prism import build_prism_model, export_prism
from minigrid.core.prism.inspector import inspect_env
from minigrid.core.prism.slippery_module import slippery_groups

TEMPEST_DIR = os.environ.get(
    "TEMPEST_DIR", os.path.expanduser("~/research/tempest/build/release")
)
TEMPEST = os.path.join(TEMPEST_DIR, "bin", "tempest")


def _make(env_id):
    env = gym.make(env_id, agent_mode="cardinal", render_mode=None)
    env.reset(seed=0)
    return env.unwrapped


@pytest.fixture(scope="module")
def cliff():
    return _make("HighSlipCliff-v0")


@pytest.fixture(scope="module")
def adv():
    return _make("AdversaryEnv-v0")


def _export(env, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return export_prism(env, **kwargs)


def _tempest(path, prop):
    r = subprocess.run(
        ["nice", "-n", "19", TEMPEST, "--prism", path, "--prop", prop],
        capture_output=True,
        text=True,
        env={**os.environ, "LD_LIBRARY_PATH": os.path.join(TEMPEST_DIR, "lib")},
        timeout=120,
    )
    return r.returncode, r.stdout + r.stderr


def test_all_initial_states_single_agent(cliff):
    text = _export(cliff, initial_states="all")
    assert "init\n  true\nendinit" in text
    assert not re.search(r"\]\s+init\s", text)


def test_start_initial_states_single_agent(cliff):
    text = _export(cliff, initial_states="start")
    x, y = (int(v) for v in cliff.agent_pos)
    assert re.search(rf"xAgent : \[\d+\.\.\d+\] init {x};", text)
    assert re.search(rf"yAgent : \[\d+\.\.\d+\] init {y};", text)
    assert "AgentDone : bool init false;" in text
    assert "endinit" not in text


@pytest.mark.parametrize("mode", ["strategy", "adversarial"])
@pytest.mark.parametrize("initial", ["all", "start"])
def test_init_style_is_never_mixed(adv, mode, initial):
    text = _export(adv, adversary_mode=mode, initial_states=initial)
    has_block = "endinit" in text
    has_inline = bool(re.search(r"\]\s+init\s", text)) or "bool init" in text
    assert has_block == (initial == "all")
    assert has_inline == (initial == "start")
    if initial == "start":
        for var in ("xAdvBlue", "yAdvBlue", "turn"):
            assert re.search(rf"{var} : \[\d+\.\.\d+\] init \d+;", text)


@pytest.mark.parametrize("mode", ["strategy", "adversarial"])
def test_turn_module_labels_are_whole_names(adv, mode):
    text = _export(adv, adversary_mode=mode)
    turn = text.split("module TurnModule")[1].split("endmodule")[0]
    labels = re.findall(r"\[(\w+)\]", turn)
    assert all(len(label) > 2 for label in labels), labels
    if mode == "strategy":
        assert "AdvBlue_Step" in labels
        assert "turn : [0..1]" in turn
    else:
        assert {f"AdvBlue_Move_{d}" for d in ("North", "East", "South", "West")} <= set(labels)
        assert text.count("player p") == 2


def test_adversary_ranges_follow_walkable_bounds(adv):
    spec = inspect_env(adv)
    x_min, x_max, y_min, y_max = spec.walkable_bounds
    text = _export(adv, adversary_mode="adversarial")
    assert f"xAdvBlue : [{x_min}..{x_max}]" in text
    assert f"yAdvBlue : [{y_min}..{y_max}]" in text


def test_adversary_actions_do_not_deadlock_after_game_over(adv):
    text = _export(adv, adversary_mode="adversarial")
    assert "[AdvBlue_Move_North] turn=1 & AgentIsTerminal -> true;" in text
    text = _export(adv, adversary_mode="strategy")
    assert "[AdvBlue_Step] turn=1 & AgentIsTerminal -> true;" in text


def test_slippery_groups_match_per_cell_distribution(cliff):
    """Every slippery cell must get exactly its own resolved distribution."""
    spec = inspect_env(cliff)
    from minigrid.core.prism.slippery_module import _action_values

    values = _action_values(cliff.actions)
    assert spec.all_slippery
    by_cell_dir = {}
    for group in slippery_groups(spec):
        for cell in group.cells:
            by_cell_dir[(cell, group.direction)] = dict(group.dist)
    for cell in spec.all_slippery:
        tile = spec.pos_to_tile[cell]
        for direction, action in values.items():
            expected = tile.transition_distribution(
                action, env=cliff, pos=(cell.x, cell.y), mode="move"
            )
            got = by_cell_dir[(cell, direction)]
            assert got.keys() == expected.keys()
            for k in expected:
                assert got[k] == pytest.approx(expected[k])


def test_slippery_probabilities_sum_to_one(cliff):
    text = _export(cliff)
    for command in re.findall(r"\[Agent_Move_\w+\][^;]*?->\s*([^;]*);", text):
        probs = re.findall(r"(?:^|\+)\s*([0-9.e-]+)\s*:", command)
        if probs:
            assert sum(float(p) for p in probs) == pytest.approx(1.0)


def test_invalid_arguments(adv, cliff):
    with pytest.raises(ValueError):
        build_prism_model(adv, adversary_mode="bogus")
    with pytest.raises(ValueError):
        build_prism_model(adv, model_type="bogus")
    with pytest.raises(ValueError):
        build_prism_model(adv, initial_states="bogus")
    with pytest.raises(ValueError):  # SMG needs players
        build_prism_model(cliff, model_type="smg")
    with pytest.raises(ValueError):  # strategy mode yields an MDP
        build_prism_model(adv, model_type="smg", adversary_mode="strategy")
    with pytest.raises(ValueError):  # adversarial yields an SMG
        build_prism_model(adv, model_type="mdp", adversary_mode="adversarial")


def test_model_type_is_derived_from_adversary_mode(adv, cliff):
    assert build_prism_model(cliff).model_type == "mdp"
    assert build_prism_model(adv).model_type == "mdp"
    assert build_prism_model(adv, adversary_mode="strategy").model_type == "mdp"
    assert build_prism_model(adv, adversary_mode="adversarial").model_type == "smg"
    # an explicit, consistent model_type is accepted
    assert build_prism_model(adv, model_type="smg", adversary_mode="adversarial").model_type == "smg"
    assert build_prism_model(adv, model_type="mdp", adversary_mode="strategy").model_type == "mdp"
    # adversarial on an env without adversaries is a plain MDP
    assert build_prism_model(cliff, adversary_mode="adversarial").model_type == "mdp"


@pytest.mark.skipif(not os.path.exists(TEMPEST), reason="tempest binary not available")
@pytest.mark.parametrize(
    "env_fixture, kwargs, prop",
    [
        ("cliff", {}, 'Pmax=? [F "AgentGoal"]'),
        ("cliff", {"initial_states": "start"}, 'Pmax=? [F "AgentGoal"]'),
        ("adv", {"adversary_mode": "strategy", "initial_states": "start"}, 'Pmax=? [F "AgentGoal"]'),
        ("adv", {"adversary_mode": "adversarial"}, '<<p1>> Pmax=? [F "AgentGoal"]'),
        (
            "adv",
            {"adversary_mode": "adversarial", "initial_states": "start"},
            '<<p1>> Pmax=? [F "AgentGoal"]',
        ),
    ],
)
def test_exports_parse_and_check_with_tempest(request, tmp_path, env_fixture, kwargs, prop):
    env = request.getfixturevalue(env_fixture)
    path = tmp_path / "model.prism"
    path.write_text(_export(env, **kwargs))
    code, out = _tempest(str(path), prop)
    assert code == 0, out
    assert "Result" in out
