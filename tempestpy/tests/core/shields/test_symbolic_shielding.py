import pytest

from tempestpy.shielding import ShieldConfig, ShieldFactory

from helpers.helper import get_example_path


def _write_known_shield_mdp(tmp_path):
    path = tmp_path / "known_symbolic_shield.nm"
    path.write_text(
        """
mdp

module known_symbolic_shield
    s : [0..4] init 0;

    [to_goal] s=0 -> (s'=3);
    [to_bad]  s=0 -> (s'=4);
    [to_mid]  s=0 -> (s'=1);

    [finish]  s=1 -> (s'=3);
    [fail]    s=1 -> (s'=4);

    [stay_goal] s=3 -> (s'=3);
    [stay_bad]  s=4 -> (s'=4);
endmodule

label "goal" = s=3;
""",
        encoding="utf-8",
    )
    return path


def _symbolic_action_labels(prism_program) -> list[str]:
    return [prism_program.get_action_name(action_index) for action_index in range(1, len(prism_program.actions))]


def _sparse_allowed_labels(factory: ShieldFactory, shield, sid: int) -> set[str]:
    mask = int(shield.bitmask_by_state[sid])
    labels: set[str] = set()
    for local_index, action in enumerate(factory.model.states[sid].actions):
        if mask & (1 << local_index):
            labels.update(action.labels)
    return labels


def _symbolic_allowed_labels(factory: ShieldFactory, shield, valuation: dict[str, int]) -> set[str]:
    mask = int(shield.bitmask_by_state.query(valuation))
    action_labels = _symbolic_action_labels(factory.prism_program)
    labels: set[str] = set()
    for bit, label in enumerate(action_labels):
        if mask & (1 << bit):
            labels.add(label)

    unknown_bits = mask >> len(action_labels)
    assert unknown_bits == 0, f"Symbolic mask contains bits without action labels: {bin(mask)}"
    return labels


class TestSymbolicActionLookup:
    def _factory(self, tmp_path):
        return ShieldFactory(
            str(_write_known_shield_mdp(tmp_path)),
            property='Pmax=? [X "goal"]',
            engine="dd",
        )

    def test_global_indices_remap_bits(self, tmp_path):
        from tempestpy.shielding.action_lookup import ActionLookup

        lookup = ActionLookup.from_dict({
            "stay_bad": 0, "stay_goal": 1, "fail": 2, "finish": 3,
            "to_mid": 4, "to_bad": 5, "to_goal": 6,
        })
        shield = self._factory(tmp_path).build(ShieldConfig(threshold=1.0, action_lookup=lookup))
        assert shield.nr_actions == 7
        assert int(shield.bitmask_by_state.query({"s": 0})) == 1 << lookup.index("to_goal")
        assert int(shield.bitmask_by_state.query({"s": 1})) == 1 << lookup.index("finish")
        assert int(shield.bitmask_by_state.query({"s": 4})) == 0

    def test_shared_global_index(self, tmp_path):
        from tempestpy.shielding.action_lookup import ActionLookup

        lookup = ActionLookup.from_dict({
            "to_goal": 0, "to_mid": 0, "to_bad": 1, "finish": 0, "fail": 1,
            "stay_goal": 2, "stay_bad": 2,
        })
        shield = self._factory(tmp_path).build(ShieldConfig(threshold=0.0, action_lookup=lookup))
        assert int(shield.bitmask_by_state.query({"s": 0})) == 0b011
        assert int(shield.bitmask_by_state.query({"s": 1})) == 0b011
        assert int(shield.bitmask_by_state.query({"s": 3})) == 0b100

    def test_ignored_labels_are_dropped_from_agent_bits(self, tmp_path):
        from tempestpy.shielding.action_lookup import ActionLookup

        lookup = ActionLookup.from_dict(
            {"to_goal": 0, "to_mid": 1, "finish": 2},
            ignore=["to_bad", "fail", "stay_goal", "stay_bad"],
        )
        shield = self._factory(tmp_path).build(ShieldConfig(threshold=0.0, action_lookup=lookup))
        assert shield.nr_actions == 3
        assert shield._get_bitmask({"s": 0}) == 0b011
        assert shield._get_bitmask({"s": 1}) == 0b100
        assert shield._get_bitmask({"s": 3}) == 0
        assert not shield.is_action_allowed({"s": 3}, 3)
        raw = int(shield.bitmask_by_state.query({"s": 3}))
        assert raw == 1 << 3

    def test_unknown_label_raises(self, tmp_path):
        from tempestpy.shielding.action_lookup import ActionLookup

        lookup = ActionLookup.from_dict({"to_goal": 0, "to_mid": 1})
        with pytest.raises(ValueError):
            self._factory(tmp_path).build(ShieldConfig(threshold=0.0, action_lookup=lookup))


class TestSymbolicFormulaLabels:
    @pytest.mark.parametrize("prop", [
        'Pmin=? [F "lava"]',
        'Pmin=? [F<=3 "lava"]',
        'Pmin=? [F "lava" | "caught"]',
    ])
    def test_labels_defined_through_formulas(self, tmp_path, prop):
        path = tmp_path / "formula_labels.nm"
        path.write_text(
            """
mdp

formula InLava = s=2;
formula Caught = s=3;

module m
    s : [0..3] init 0;

    [a] s=0 -> 0.5:(s'=1) + 0.5:(s'=2);
    [b] s=0 -> (s'=3);
    [c] s>0 -> (s'=s);
endmodule

label "lava" = InLava;
label "caught" = Caught;
""",
            encoding="utf-8",
        )
        config = ShieldConfig(threshold=0.5)
        symbolic = ShieldFactory(str(path), property=prop, engine="dd")
        sparse = ShieldFactory(str(path), property=prop, engine="sparse")
        shield_symbolic = symbolic.build(config)
        shield_sparse = sparse.build(config)
        for state in range(4):
            sparse_sid = sparse.get_state_id({"s": state})
            assert _symbolic_allowed_labels(symbolic, shield_symbolic, {"s": state}) == _sparse_allowed_labels(
                sparse, shield_sparse, sparse_sid
            )


class TestSymbolicShielding:
    def test_symbolic_shielding_until_known_model(self, tmp_path):
        model_path = _write_known_shield_mdp(tmp_path)
        factory = ShieldFactory(
            str(model_path),
            property='Pmax=? [true U "goal"]',
            engine="dd",
        )
        shield = factory.build(ShieldConfig(threshold=1.0))

        expected = {
            0: {"to_goal", "to_mid"},
            1: {"finish"},
            4: set(),
        }

        for state, expected_labels in expected.items():
            assert _symbolic_allowed_labels(factory, shield, {"s": state}) == expected_labels

    def test_symbolic_shielding_next_known_model(self, tmp_path):
        model_path = _write_known_shield_mdp(tmp_path)
        factory = ShieldFactory(
            str(model_path),
            property='Pmax=? [X "goal"]',
            engine="dd",
        )
        shield = factory.build(ShieldConfig(threshold=1.0))

        expected = {
            0: {"to_goal"},
            1: {"finish"},
            4: set(),
        }

        for state, expected_labels in expected.items():
            assert _symbolic_allowed_labels(factory, shield, {"s": state}) == expected_labels

    def test_symbolic_shielding_bounded_until_known_model(self, tmp_path):
        model_path = _write_known_shield_mdp(tmp_path)
        factory = ShieldFactory(
            str(model_path),
            property='Pmax=? [true U<=1 "goal"]',
            engine="dd",
        )
        shield = factory.build(ShieldConfig(threshold=1.0))

        expected = {
            0: {"to_goal"},
            1: {"finish"},
            4: set(),
        }

        for state, expected_labels in expected.items():
            assert _symbolic_allowed_labels(factory, shield, {"s": state}) == expected_labels

    def test_symbolic_shielding_until_simple_model(self):
        example_mdp = get_example_path("mdp", "maze_2.nm")
        prop = 'Pmax=? [true U "goal"]'
        config = ShieldConfig(threshold=0.5)

        factory_sparse = ShieldFactory(example_mdp, property=prop, engine="sparse")
        shield_sparse = factory_sparse.build(config)
        factory_symbolic = ShieldFactory(example_mdp, property=prop, engine="dd")
        shield_symbolic = factory_symbolic.build(config)

        valuations: list[dict[str, int]] = [
            {"s": 0},
            {"s": 1},
            {"s": 6},
            {"s": 9},
            {"s": 13},
        ]

        for valuation in valuations:
            sparse_sid = factory_sparse.get_state_id(valuation)
            sparse_labels = _sparse_allowed_labels(factory_sparse, shield_sparse, sparse_sid)
            symbolic_labels = _symbolic_allowed_labels(factory_symbolic, shield_symbolic, valuation)
            assert sparse_labels == symbolic_labels

    def test_symbolic_shielding_next_coin2(self):
        example_mdp = get_example_path("mdp", "coin2-2.nm")
        prop = 'Pmin=? [ X "all_coins_equal_1"]'
        config = ShieldConfig(threshold=0.5)

        factory_symbolic = ShieldFactory(example_mdp,
                                         property=prop,
                                         engine="dd")
        shield_symbolic = factory_symbolic.build(config)
        factory_sparse = ShieldFactory(example_mdp,
                                       property=prop,
                                       engine="sparse",)
        shield_sparse = factory_sparse.build(config)

        valuations = [
            factory_sparse.state_lookup.values_for_state_id(sid)
            for sid in range(min(100, factory_sparse.model.nr_states))
        ]

        for valuation in valuations:
            sparse_sid = factory_sparse.get_state_id(valuation)
            sparse_labels = _sparse_allowed_labels(factory_sparse, shield_sparse, sparse_sid)
            symbolic_labels = _symbolic_allowed_labels(factory_symbolic, shield_symbolic, valuation)
            assert sparse_labels == symbolic_labels

    def test_symbolic_shielding_bounded_until_coin2(self):
        example_mdp = get_example_path("mdp", "coin2-2.nm")
        prop = 'Pmin=? [ true U<=8 "all_coins_equal_1"]'
        config = ShieldConfig(threshold=0.5)

        factory_symbolic = ShieldFactory(example_mdp,
                                         property=prop,
                                         engine="dd")
        shield_symbolic = factory_symbolic.build(config)
        factory_sparse = ShieldFactory(example_mdp,
                                       property=prop,
                                       engine="sparse",)
        shield_sparse = factory_sparse.build(config)

        valuations = [
            factory_sparse.state_lookup.values_for_state_id(sid)
            for sid in range(min(100, factory_sparse.model.nr_states))
        ]

        for valuation in valuations:
            sparse_sid = factory_sparse.get_state_id(valuation)
            sparse_labels = _sparse_allowed_labels(factory_sparse, shield_sparse, sparse_sid)
            symbolic_labels = _symbolic_allowed_labels(factory_symbolic, shield_symbolic, valuation)
            assert sparse_labels == symbolic_labels
