import pytest
import stormpy
from helpers.helper import get_example_path

# Set to False (or delete the marker) once the compiled extensions are built against a Tempest with symbolic SMGs.
SYMBOLIC_SMG_EXTENSION_MISSING = not hasattr(stormpy, "SymbolicSylvanSmg")

pytestmark = pytest.mark.skipif(
    SYMBOLIC_SMG_EXTENSION_MISSING,
    reason="the compiled extensions were built against a Tempest without symbolic SMGs",
)

SMG_PATH = get_example_path("smg", "example_smg.nm")
SYNC_PLAYERS_PATH = get_example_path("smg", "sync_players.nm")
GOAL_PROPERTY = '<<maxP>> Pmax=? [ F "goal" ]'


def build_sparse(program):
    formulas = stormpy.parse_properties_for_prism_program(GOAL_PROPERTY, program)
    return stormpy.build_model(program, formulas)


def build_symbolic(program):
    formulas = stormpy.parse_properties_for_prism_program(GOAL_PROPERTY, program)
    return stormpy.build_symbolic_model(program, formulas)


class TestSymbolicSmgBuild:
    def test_build_smg_from_prism_program(self):
        program = stormpy.parse_prism_program(SMG_PATH)
        model = build_symbolic(program)
        assert model.model_type == stormpy.ModelType.SMG
        assert type(model) is stormpy.SymbolicSylvanSmg
        assert model.is_symbolic_model
        assert not model.supports_parameters

    def test_same_size_as_sparse_smg(self):
        program = stormpy.parse_prism_program(SMG_PATH)
        symbolic = build_symbolic(program)
        sparse = build_sparse(program)
        assert symbolic.nr_states == sparse.nr_states
        assert symbolic.nr_transitions == sparse.nr_transitions

    def test_build_exact_smg_from_prism_program(self):
        program = stormpy.parse_prism_program(SMG_PATH)
        formulas = stormpy.parse_properties_for_prism_program(GOAL_PROPERTY, program)
        model = stormpy.build_symbolic_exact_model(program, formulas)
        assert model.model_type == stormpy.ModelType.SMG
        assert type(model) is stormpy.SymbolicSylvanExactSmg

    def test_parametric_smg_class_is_registered(self):
        assert hasattr(stormpy, "SymbolicSylvanParametricSmg")

    def test_prism_model_type_is_smg(self):
        program = stormpy.parse_prism_program(SMG_PATH)
        assert program.model_type == stormpy.PrismModelType.SMG


class TestSymbolicSmgPlayers:
    @pytest.fixture
    def program(self):
        return stormpy.parse_prism_program(SMG_PATH)

    def test_players_match_sparse_smg(self, program):
        symbolic = build_symbolic(program)
        sparse = build_sparse(program)
        assert symbolic.number_of_players == sparse.number_of_players
        assert symbolic.get_player_names_to_index() == sparse.get_player_names_to_index()
        for name, index in sparse.get_player_names_to_index().items():
            assert symbolic.get_player_index(name) == index

    def test_unknown_player_name_raises(self, program):
        symbolic = build_symbolic(program)
        with pytest.raises(Exception):
            symbolic.get_player_index("nobody")

    def test_states_of_player_match_sparse_smg(self, program):
        symbolic = build_symbolic(program)
        sparse = build_sparse(program)
        owners = sparse.get_state_player_indications()
        for name, index in sparse.get_player_names_to_index().items():
            expected = sum(1 for owner in owners if owner == index)
            by_index = symbolic.get_states_of_player(index)
            by_name = symbolic.get_states_of_player(name)
            assert by_index.non_zero_count == expected
            assert by_name.non_zero_count == expected

    def test_players_partition_the_reachable_states(self, program):
        symbolic = build_symbolic(program)
        player_map = symbolic.get_player_to_states_map()
        total = 0
        for index, states in player_map.items():
            total += states.non_zero_count
            for other, other_states in player_map.items():
                if other != index:
                    assert (states & other_states).is_zero
        assert total == symbolic.nr_states

    def test_states_of_coalition_is_union_of_players(self, program):
        symbolic = build_symbolic(program)
        names = list(symbolic.get_player_names_to_index())
        coalition = stormpy.logic.PlayerCoalition(names[:2])
        union = symbolic.get_states_of_player(names[0]) | symbolic.get_states_of_player(names[1])
        assert symbolic.get_states_of_coalition(coalition).non_zero_count == union.non_zero_count

    def test_coalition_by_index_equals_coalition_by_name(self, program):
        symbolic = build_symbolic(program)
        by_name = stormpy.logic.PlayerCoalition(["maxP"])
        by_index = stormpy.logic.PlayerCoalition([symbolic.get_player_index("maxP")])
        assert (
            symbolic.get_states_of_coalition(by_name).non_zero_count
            == symbolic.get_states_of_coalition(by_index).non_zero_count
        )

    def test_synchronised_players_build(self):
        program = stormpy.parse_prism_program(SYNC_PLAYERS_PATH)
        symbolic = stormpy.build_symbolic_model(program)
        assert symbolic.model_type == stormpy.ModelType.SMG
        assert symbolic.number_of_players == len(symbolic.get_player_names_to_index())


class TestSymbolicSmgShieldGuard:
    def test_dd_shield_factory_rejects_symbolic_smg(self):
        from tempestpy.shielding import ShieldFactory

        program = stormpy.parse_prism_program(SMG_PATH)
        model = build_symbolic(program)
        with pytest.raises(NotImplementedError, match="symbolic SMG shields"):
            ShieldFactory(model, property=GOAL_PROPERTY, prism_program=program, engine="dd")
