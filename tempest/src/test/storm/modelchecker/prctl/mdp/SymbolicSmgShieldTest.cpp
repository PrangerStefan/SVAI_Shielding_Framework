#include "storm-config.h"
#include "test/storm_gtest.h"

#include "storm-parsers/parser/PrismParser.h"
#include "storm/builder/DdPrismModelBuilder.h"
#include "storm/environment/Environment.h"
#include "storm/logic/PlayerCoalition.h"
#include "storm/modelchecker/results/SymbolicQuantitativeCheckResult.h"
#include "storm/models/symbolic/Smg.h"
#include "storm/solver/OptimizationDirection.h"
#include "storm/storage/dd/DdManager.h"

#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <variant>
#include <vector>

namespace {

class ShieldCudd {
   public:
    static void checkLibraryAvailable() {
#ifndef STORM_HAVE_CUDD
        GTEST_SKIP() << "Library CUDD not available.";
#endif
    }
    static const storm::dd::DdType DdType = storm::dd::DdType::CUDD;
};

class ShieldSylvan {
   public:
    static void checkLibraryAvailable() {
#ifndef STORM_HAVE_SYLVAN
        GTEST_SKIP() << "Library Sylvan not available.";
#endif
    }
    static const storm::dd::DdType DdType = storm::dd::DdType::Sylvan;
};

using Labels = std::set<std::string>;
using Direction = storm::OptimizationDirection;

// The expected shield of one coalition state: the allowed actions (mask) and the fallback actions (only non-empty if no action is allowed).
struct Expected {
    Labels allowed;
    Labels fallback;
};

Expected ok(Labels const& allowed) {
    return {allowed, {}};
}

Expected blocked(Labels const& fallback) {
    return {{}, fallback};
}

// Choice values per state (value of s) and action label.
using ChoiceValueTable = std::map<int, std::map<std::string, double>>;

struct Case {
    Direction direction;
    double threshold;
    bool relative;
    std::map<int, Expected> expected;
};

// The expectations are those of the sparse SMG shield tests in tempestpy (tests/shielding/test_smg_shield_values.py).
std::vector<Case> nextOwnerP0Cases() {
    Direction const max = Direction::Maximize;
    Direction const min = Direction::Minimize;
    return {
        {max, 1.0, false, {{0, ok({"a"})}, {2, ok({"g"})}, {3, blocked({"h"})}}},
        {max, 0.5, false, {{0, ok({"a", "b"})}, {2, ok({"g"})}, {3, blocked({"h"})}}},
        {max, 0.75, false, {{0, ok({"a"})}, {2, ok({"g"})}, {3, blocked({"h"})}}},
        {max, 0.0, false, {{0, ok({"a", "b"})}, {2, ok({"g"})}, {3, ok({"h"})}}},
        {max, 0.5, true, {{0, ok({"a", "b"})}, {2, ok({"g"})}, {3, ok({"h"})}}},
        {max, 1.0, true, {{0, ok({"a"})}, {2, ok({"g"})}, {3, ok({"h"})}}},
        {min, 0.5, false, {{0, ok({"b"})}, {2, blocked({"g"})}, {3, ok({"h"})}}},
        {min, 1.0, false, {{0, ok({"a", "b"})}, {2, ok({"g"})}, {3, ok({"h"})}}},
        {min, 0.0, false, {{0, blocked({"b"})}, {2, blocked({"g"})}, {3, ok({"h"})}}},
        {min, 1.0, true, {{0, ok({"b"})}, {2, ok({"g"})}, {3, ok({"h"})}}},
        {min, 0.5, true, {{0, blocked({"b"})}, {2, blocked({"g"})}, {3, ok({"h"})}}},
    };
}

std::vector<Case> nextOwnerP1Cases() {
    Direction const max = Direction::Maximize;
    Direction const min = Direction::Minimize;
    return {
        {max, 1.0, false, {{1, ok({"c"})}}},        {max, 0.5, false, {{1, ok({"c"})}}},        {max, 0.25, false, {{1, ok({"c", "d"})}}},
        {min, 0.25, false, {{1, ok({"d"})}}},       {min, 0.5, false, {{1, ok({"d"})}}},        {min, 1.0, false, {{1, ok({"c", "d"})}}},
        {min, 0.0, false, {{1, blocked({"d"})}}},
    };
}

std::vector<Case> chainP1Cases() {
    Direction const max = Direction::Maximize;
    Direction const min = Direction::Minimize;
    return {
        {max, 1.0, false, {{1, ok({"c"})}}},  {max, 0.5, false, {{1, ok({"c", "d"})}}}, {min, 0.5, false, {{1, ok({"d"})}}},
        {min, 0.25, false, {{1, blocked({"d"})}}}, {min, 1.0, false, {{1, ok({"c", "d"})}}},
    };
}

std::vector<Case> chainP0MaxCases() {
    Direction const max = Direction::Maximize;
    return {
        {max, 0.5, false, {{0, ok({"a"})}, {2, ok({"g"})}, {3, blocked({"h"})}}},
        {max, 0.0, false, {{0, ok({"a", "b"})}, {2, ok({"g"})}, {3, ok({"h"})}}},
        {max, 1.0, false, {{0, blocked({"a"})}, {2, ok({"g"})}, {3, blocked({"h"})}}},
        {max, 1.0, true, {{0, ok({"a"})}, {2, ok({"g"})}, {3, ok({"h"})}}},
        {max, 0.0, true, {{0, ok({"a", "b"})}, {2, ok({"g"})}, {3, ok({"h"})}}},
    };
}

std::vector<Case> chainP0MinCases() {
    Direction const min = Direction::Minimize;
    return {
        {min, 0.0, false, {{0, ok({"b"})}, {2, blocked({"g"})}, {3, ok({"h"})}}},
        {min, 0.5, false, {{0, ok({"b"})}, {2, blocked({"g"})}, {3, ok({"h"})}}},
        {min, 1.0, false, {{0, ok({"a", "b"})}, {2, ok({"g"})}, {3, ok({"h"})}}},
    };
}

std::vector<Case> leaveFinallyCases() {
    Direction const max = Direction::Maximize;
    Direction const min = Direction::Minimize;
    return {
        {max, 0.9, false, {{0, ok({"a"})}, {1, ok({"c"})}, {2, blocked({"d"})}}},
        {max, 0.4, false, {{0, ok({"a", "b"})}, {1, ok({"c"})}, {2, ok({"d"})}}},
        {max, 0.75, false, {{0, ok({"a"})}, {1, ok({"c"})}, {2, blocked({"d"})}}},
        {min, 0.75, false, {{0, ok({"b"})}, {1, blocked({"c"})}, {2, ok({"d"})}}},
        {min, 1.0, false, {{0, ok({"a", "b"})}, {1, ok({"c"})}, {2, ok({"d"})}}},
    };
}

std::vector<Case> leaveGloballyCases() {
    Direction const max = Direction::Maximize;
    Direction const min = Direction::Minimize;
    return {
        {max, 0.25, false, {{0, ok({"b"})}, {1, blocked({"c"})}, {2, ok({"d"})}}},
        {max, 0.0, false, {{0, ok({"a", "b"})}, {1, ok({"c"})}, {2, ok({"d"})}}},
        {min, 0.25, false, {{0, ok({"a"})}, {1, ok({"c"})}, {2, blocked({"d"})}}},
        {min, 0.75, false, {{0, ok({"a", "b"})}, {1, ok({"c"})}, {2, ok({"d"})}}},
    };
}

template<storm::dd::DdType DdType>
class ShieldFixture {
   public:
    using Model = storm::models::symbolic::Smg<DdType, double>;
    using Result = storm::modelchecker::SymbolicQuantitativeCheckResult<DdType, double>;

    ShieldFixture(std::string const& file) {
        storm::prism::Program program = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/smg/" + file).preprocess("start=0");
        storm::Environment env;
        model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program)->template as<Model>();
        stateVariable = model->getManager().getMetaVariable("s");
        labelNames = Result::getOrderedActionLabelVariableNames(*model);
        labelVariables = Result::getOrderedActionLabelVariables(*model);
    }

    // Choice values are given as the value of the choice with the given label in the state s=state. The choice encoding is the
    // one-hot encoding of the action label variables; the remaining nondeterminism variables (choice index) are don't cares.
    storm::dd::Add<DdType, double> buildChoiceValues(ChoiceValueTable const& table) const {
        auto& manager = model->getManager();
        storm::dd::Add<DdType, double> result = manager.template getAddZero<double>();
        for (auto const& stateEntry : table) {
            for (auto const& labelEntry : stateEntry.second) {
                storm::dd::Bdd<DdType> encoding = manager.getEncoding(stateVariable, stateEntry.first);
                for (uint64_t i = 0; i < labelNames.size(); ++i) {
                    encoding &= manager.getEncoding(labelVariables[i], labelNames[i] == labelEntry.first ? 1 : 0);
                }
                EXPECT_TRUE(std::find(labelNames.begin(), labelNames.end(), labelEntry.first) != labelNames.end()) << "unknown label " << labelEntry.first;
                result += encoding.template toAdd<double>() * manager.getConstant(labelEntry.second);
            }
        }
        result.addMetaVariables(model->getNondeterminismVariables());
        return result;
    }

    uint64_t bitsOf(Labels const& labels) const {
        uint64_t result = 0;
        for (uint64_t i = 0; i < labelNames.size(); ++i) {
            if (labels.count(labelNames[i])) {
                result |= (1ull << i);
            }
        }
        return result;
    }

    uint64_t maskAt(storm::dd::Add<DdType, double> const& mask, int64_t state) const {
        return static_cast<uint64_t>(mask.getValue({{stateVariable, state}}));
    }

    // Checks mask and fallback of the given coalition against the expectations. States of the coalition that are not listed in
    // expected are not checked; all states that are not owned by the coalition must have the empty mask and fallback.
    void checkCase(storm::logic::PlayerCoalition const& coalition, std::set<int> const& owned, ChoiceValueTable const& table, Case const& testCase,
                   std::string const& description) const {
        auto choiceValues = buildChoiceValues(table);
        auto mask = Result::computeCoalitionMaskAdd(*model, coalition, choiceValues, testCase.threshold, testCase.direction, testCase.relative);
        auto fallback = Result::computeCoalitionFallbackAdd(*model, coalition, choiceValues, testCase.threshold, testCase.direction, testCase.relative);

        std::string const what = description + (testCase.direction == Direction::Minimize ? " min" : " max") + " threshold " +
                                 std::to_string(testCase.threshold) + (testCase.relative ? " relative" : " absolute");
        for (int state = 0; state < static_cast<int>(model->getNumberOfStates()); ++state) {
            if (!owned.count(state)) {
                EXPECT_EQ(0ull, maskAt(mask, state)) << what << ": mask of non-coalition state " << state;
                EXPECT_EQ(0ull, maskAt(fallback, state)) << what << ": fallback of non-coalition state " << state;
            } else if (testCase.expected.count(state)) {
                auto const& expected = testCase.expected.at(state);
                EXPECT_EQ(bitsOf(expected.allowed), maskAt(mask, state)) << what << ": mask of state " << state;
                EXPECT_EQ(bitsOf(expected.fallback), maskAt(fallback, state)) << what << ": fallback of state " << state;
            }
        }
    }

    void checkCases(storm::logic::PlayerCoalition const& coalition, std::set<int> const& owned, ChoiceValueTable const& table,
                    std::vector<Case> const& cases, std::string const& description) const {
        model->getManager().execute([&]() {
            for (auto const& testCase : cases) {
                checkCase(coalition, owned, table, testCase, description);
            }
        });
    }

    std::shared_ptr<Model> model;
    storm::expressions::Variable stateVariable;
    std::vector<std::string> labelNames;
    std::vector<storm::expressions::Variable> labelVariables;
};

}  // namespace

template<typename TestType>
class SymbolicSmgShieldTest : public ::testing::Test {
   public:
    void SetUp() override {
        TestType::checkLibraryAvailable();
    }

    static const storm::dd::DdType DdType = TestType::DdType;
};

typedef ::testing::Types<ShieldCudd, ShieldSylvan> ShieldTestingTypes;
TYPED_TEST_SUITE(SymbolicSmgShieldTest, ShieldTestingTypes, );

namespace {
ChoiceValueTable const nextOwnerValues = {{0, {{"a", 1.0}, {"b", 0.5}}}, {1, {{"c", 1.0}, {"d", 0.25}}}, {2, {{"g", 1.0}}}, {3, {{"h", 0.0}}}};
ChoiceValueTable const chainMaxValues = {{0, {{"a", 0.5}, {"b", 0.0}}}, {1, {{"c", 1.0}, {"d", 0.5}}}, {2, {{"g", 1.0}}}, {3, {{"h", 0.0}}}};
ChoiceValueTable const chainMinValues = {{0, {{"a", 1.0}, {"b", 0.0}}}, {1, {{"c", 1.0}, {"d", 0.5}}}, {2, {{"g", 1.0}}}, {3, {{"h", 0.0}}}};
ChoiceValueTable const leaveFinallyValues = {{0, {{"a", 1.0}, {"b", 0.5}}}, {1, {{"c", 1.0}}}, {2, {{"d", 0.5}}}, {3, {{"g", 1.0}}}, {4, {{"h", 0.0}}}};
ChoiceValueTable const leaveGloballyValues = {{0, {{"a", 0.0}, {"b", 0.5}}}, {1, {{"c", 0.0}}}, {2, {{"d", 0.5}}}, {3, {{"g", 0.0}}}, {4, {{"h", 1.0}}}};
}  // namespace

TYPED_TEST(SymbolicSmgShieldTest, NextOwnerCoalitionP0) {
    ShieldFixture<TestFixture::DdType> fixture("next_owner.nm");
    fixture.checkCases(storm::logic::PlayerCoalition({"P0"}), {0, 2, 3}, nextOwnerValues, nextOwnerP0Cases(), "next_owner P0");
}

TYPED_TEST(SymbolicSmgShieldTest, NextOwnerCoalitionP1) {
    ShieldFixture<TestFixture::DdType> fixture("next_owner.nm");
    fixture.checkCases(storm::logic::PlayerCoalition({"P1"}), {1}, nextOwnerValues, nextOwnerP1Cases(), "next_owner P1");
}

TYPED_TEST(SymbolicSmgShieldTest, NextOwnerBothPlayersShieldEverything) {
    using Result = typename ShieldFixture<TestFixture::DdType>::Result;
    ShieldFixture<TestFixture::DdType> fixture("next_owner.nm");
    fixture.model->getManager().execute([&]() {
        auto choiceValues = fixture.buildChoiceValues(nextOwnerValues);
        auto mask = Result::computeCoalitionMaskAdd(*fixture.model, storm::logic::PlayerCoalition({"P0", "P1"}), choiceValues, 0.5, Direction::Maximize);
        EXPECT_EQ(fixture.bitsOf({"a", "b"}), fixture.maskAt(mask, 0));
        EXPECT_EQ(fixture.bitsOf({"c"}), fixture.maskAt(mask, 1));
        EXPECT_EQ(fixture.bitsOf({"g"}), fixture.maskAt(mask, 2));
        EXPECT_EQ(0ull, fixture.maskAt(mask, 3));
    });
}

TYPED_TEST(SymbolicSmgShieldTest, EmptyCoalitionHasEmptyMaskAndFallback) {
    using Result = typename ShieldFixture<TestFixture::DdType>::Result;
    ShieldFixture<TestFixture::DdType> fixture("next_owner.nm");
    fixture.model->getManager().execute([&]() {
        auto choiceValues = fixture.buildChoiceValues(nextOwnerValues);
        auto mask = Result::computeCoalitionMaskAdd(*fixture.model, storm::logic::PlayerCoalition(), choiceValues, 0.5, Direction::Maximize);
        auto fallback = Result::computeCoalitionFallbackAdd(*fixture.model, storm::logic::PlayerCoalition(), choiceValues, 1.1, Direction::Maximize);
        EXPECT_TRUE(mask.isZero());
        EXPECT_TRUE(fallback.isZero());
    });
}

TYPED_TEST(SymbolicSmgShieldTest, OwnerRestrictionIsWhatSeparatesItFromTheMdpMask) {
    using Result = typename ShieldFixture<TestFixture::DdType>::Result;
    ShieldFixture<TestFixture::DdType> fixture("next_owner.nm");
    fixture.model->getManager().execute([&]() {
        auto choiceValues = fixture.buildChoiceValues(nextOwnerValues);
        auto unrestricted = Result::computeMaskAdd(*fixture.model, fixture.model->getTransitionMatrix(), choiceValues, 0.5, Direction::Maximize);
        EXPECT_EQ(fixture.bitsOf({"c"}), fixture.maskAt(unrestricted, 1));

        auto restricted = Result::computeCoalitionMaskAdd(*fixture.model, storm::logic::PlayerCoalition({"P0"}), choiceValues, 0.5, Direction::Maximize);
        EXPECT_EQ(0ull, fixture.maskAt(restricted, 1));
        for (int state : {0, 2, 3}) {
            EXPECT_EQ(fixture.maskAt(unrestricted, state), fixture.maskAt(restricted, state)) << "state " << state;
        }
    });
}

TYPED_TEST(SymbolicSmgShieldTest, BoundedChainCoalitionP0) {
    ShieldFixture<TestFixture::DdType> fixture("bounded_chain.nm");
    fixture.checkCases(storm::logic::PlayerCoalition({"P0"}), {0, 2, 3}, chainMaxValues, chainP0MaxCases(), "bounded_chain P0");
    fixture.checkCases(storm::logic::PlayerCoalition({"P0"}), {0, 2, 3}, chainMinValues, chainP0MinCases(), "bounded_chain P0");
}

TYPED_TEST(SymbolicSmgShieldTest, BoundedChainCoalitionP1) {
    ShieldFixture<TestFixture::DdType> fixture("bounded_chain.nm");
    fixture.checkCases(storm::logic::PlayerCoalition({"P1"}), {1}, chainMaxValues, chainP1Cases(), "bounded_chain P1");
}

TYPED_TEST(SymbolicSmgShieldTest, EnvironmentStateGetsEmptyShield) {
    ShieldFixture<TestFixture::DdType> fixture("bounded_leave.nm");
    fixture.checkCases(storm::logic::PlayerCoalition({"P0"}), {0, 1, 2, 3}, leaveFinallyValues, leaveFinallyCases(), "bounded_leave P0 F");
    fixture.checkCases(storm::logic::PlayerCoalition({"P0"}), {0, 1, 2, 3}, leaveGloballyValues, leaveGloballyCases(), "bounded_leave P0 G");
}

TYPED_TEST(SymbolicSmgShieldTest, EnvironmentCoalitionOwnsOnlyItsState) {
    Direction const max = Direction::Maximize;
    std::vector<Case> cases = {
        {max, 0.5, false, {{4, blocked({"h"})}}},
        {max, 0.0, false, {{4, ok({"h"})}}},
    };
    ShieldFixture<TestFixture::DdType> fixture("bounded_leave.nm");
    fixture.checkCases(storm::logic::PlayerCoalition({"P1"}), {4}, leaveFinallyValues, cases, "bounded_leave P1");
}

TYPED_TEST(SymbolicSmgShieldTest, CoalitionCanBeGivenByPlayerIndex) {
    using Result = typename ShieldFixture<TestFixture::DdType>::Result;
    ShieldFixture<TestFixture::DdType> fixture("next_owner.nm");
    fixture.model->getManager().execute([&]() {
        auto choiceValues = fixture.buildChoiceValues(nextOwnerValues);
        storm::storage::PlayerIndex p1 = fixture.model->getPlayerIndex("P1");
        auto byName = Result::computeCoalitionMaskAdd(*fixture.model, storm::logic::PlayerCoalition({"P1"}), choiceValues, 0.25, Direction::Maximize);
        auto byIndex = Result::computeCoalitionMaskAdd(*fixture.model, storm::logic::PlayerCoalition(std::vector<std::variant<std::string, storm::storage::PlayerIndex>>{p1}), choiceValues, 0.25, Direction::Maximize);
        EXPECT_TRUE(byName == byIndex);
        EXPECT_FALSE(byName.isZero());
    });
}
