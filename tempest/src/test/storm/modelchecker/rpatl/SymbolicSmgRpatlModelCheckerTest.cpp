#include "storm-config.h"
#include "test/storm_gtest.h"

#include <algorithm>
#include <random>
#include <string>
#include <vector>

#include "storm-parsers/api/properties.h"
#include "storm-parsers/parser/PrismParser.h"
#include "storm/adapters/RationalNumberAdapter.h"
#include "storm/api/builder.h"
#include "storm/api/properties.h"
#include "storm/api/verification.h"
#include "storm/environment/Environment.h"
#include "storm/environment/modelchecker/ModelCheckerEnvironment.h"
#include "storm/environment/solver/MinMaxSolverEnvironment.h"
#include "storm/environment/solver/SolverEnvironment.h"
#include "storm/exceptions/InvalidPropertyException.h"
#include "storm/exceptions/NotSupportedException.h"
#include "storm/exceptions/PrecisionExceededException.h"
#include "storm/modelchecker/CheckTask.h"
#include "storm/modelchecker/results/ExplicitQuantitativeCheckResult.h"
#include "storm/modelchecker/results/SymbolicQualitativeCheckResult.h"
#include "storm/modelchecker/results/SymbolicQuantitativeCheckResult.h"
#include "storm/modelchecker/rpatl/SparseSmgRpatlModelChecker.h"
#include "storm/modelchecker/rpatl/SymbolicSmgRpatlModelChecker.h"
#include "storm/models/sparse/Smg.h"
#include "storm/models/symbolic/Smg.h"
#include "storm/storage/SymbolicModelDescription.h"
#include "storm/storage/dd/DdManager.h"
#include "storm/utility/Engine.h"
#include "storm/utility/constants.h"
#include "storm/utility/graph.h"

namespace {

template<storm::dd::DdType Dd, typename Value>
struct TypeCombination {
    static const storm::dd::DdType DdType = Dd;
    typedef Value ValueType;

    static void checkLibraryAvailable() {
        if constexpr (Dd == storm::dd::DdType::CUDD) {
#ifndef STORM_HAVE_CUDD
            GTEST_SKIP() << "Library CUDD not available.";
#endif
        } else {
#ifndef STORM_HAVE_SYLVAN
            GTEST_SKIP() << "Library Sylvan not available.";
#endif
        }
    }
};

typedef TypeCombination<storm::dd::DdType::CUDD, double> CuddDouble;
typedef TypeCombination<storm::dd::DdType::Sylvan, double> SylvanDouble;
typedef TypeCombination<storm::dd::DdType::Sylvan, storm::RationalNumber> SylvanRational;

template<typename TestType>
class SymbolicSmgRpatlModelCheckerTest : public ::testing::Test {
   public:
    static const storm::dd::DdType DdType = TestType::DdType;
    typedef typename TestType::ValueType ValueType;
    typedef storm::models::symbolic::Smg<DdType, ValueType> ModelType;

    struct CheckedModel {
        std::shared_ptr<ModelType> smg;
        std::unique_ptr<storm::modelchecker::CheckResult> result;
    };

    CheckedModel checkModel(std::string const& file, std::string const& constants, std::string const& property, bool produceChoiceValues = false) {
        storm::storage::SymbolicModelDescription description = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/smg/" + file);
        return checkDescription(description.preprocess(constants), property, produceChoiceValues);
    }

    CheckedModel checkDescription(storm::storage::SymbolicModelDescription const& description, std::string const& property, bool produceChoiceValues = false) {
        auto properties = storm::api::parsePropertiesForPrismProgram(property, description.asPrismProgram());
        auto formulas = storm::api::extractFormulasFromProperties(properties);
        CheckedModel checked;
        checked.smg = storm::api::buildSymbolicModel<DdType, ValueType>(env, description, formulas)->template as<ModelType>();
        env.modelchecker().setProduceChoiceValues(produceChoiceValues);
        checked.smg->getManager().execute([&]() {
            storm::modelchecker::SymbolicSmgRpatlModelChecker<ModelType> checker(*checked.smg);
            checked.result = checker.check(env, storm::modelchecker::CheckTask<storm::logic::Formula, ValueType>(*formulas.front()));
        });
        return checked;
    }

    double initialValue(CheckedModel& checked) {
        checked.result->filter(storm::modelchecker::SymbolicQualitativeCheckResult<DdType>(checked.smg->getReachableStates(), checked.smg->getInitialStates()));
        return storm::utility::convertNumber<double>(checked.result->template asQuantitativeCheckResult<ValueType>().getMin());
    }

    double initialValue(std::string const& file, std::string const& constants, std::string const& property) {
        auto checked = checkModel(file, constants, property);
        return initialValue(checked);
    }

    storm::Environment env;

   protected:
    void SetUp() override {
#ifndef STORM_HAVE_Z3
        GTEST_SKIP() << "Library Z3 not available.";
#endif
        TestType::checkLibraryAvailable();
    }
};

struct PropertyCase {
    std::string file;
    std::string constants;
    std::string property;
    double expected;
    double tolerance;
};

PropertyCase nextCase(std::string const& property, uint64_t start, double expected) {
    return PropertyCase{"next_owner.nm", "start=" + std::to_string(start), property, expected, 1e-9};
}

PropertyCase boundedCase(std::string const& property, uint64_t start, double expected) {
    return PropertyCase{"bounded_chain.nm", "start=" + std::to_string(start), property, expected, 1e-9};
}

PropertyCase leaveCase(std::string const& property, double expected) {
    return PropertyCase{"bounded_leave.nm", "start=0", property, expected, 1e-9};
}

std::vector<PropertyCase> nextCases() {
    return {nextCase("<<P0>> Pmax=? [X \"goal\"]", 0, 1.0),
            nextCase("<<P0>> Pmax=? [X \"goal\"]", 1, 0.25),
            nextCase("<<P0>> Pmin=? [X \"goal\"]", 0, 0.5),
            nextCase("<<P0>> Pmin=? [X \"goal\"]", 1, 1.0),
            nextCase("<<P1>> Pmax=? [X \"goal\"]", 0, 0.5),
            nextCase("<<P1>> Pmax=? [X \"goal\"]", 1, 1.0),
            nextCase("<<P1>> Pmin=? [X \"goal\"]", 0, 1.0),
            nextCase("<<P1>> Pmin=? [X \"goal\"]", 1, 0.25),
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [X \"phi\"]", 1.0, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [X \"phi\"]", 0.0, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P1>> Pmax=? [X \"phi\"]", 0.0, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P1>> Pmin=? [X \"phi\"]", 1.0, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [X !\"phi\"]", 1.0, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [X !\"phi\"]", 0.0, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [X (\"phi\" & !\"goal\")]", 1.0, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [X (\"phi\" & !\"goal\")]", 0.0, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=2", "<<P0>> Pmax=? [X \"goal\"]", 0.5, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=2", "<<P0>> Pmin=? [X \"goal\"]", 0.5, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=3", "<<P0>> Pmax=? [X \"goal\"]", 0.0, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=3", "<<P1>> Pmin=? [X !\"goal\"]", 1.0, 1e-9},
            PropertyCase{"bounded_leave.nm", "start=4", "<<P0>> Pmax=? [X \"goal\"]", 0.0, 1e-9}};
}

std::vector<PropertyCase> unboundedCases() {
    return {PropertyCase{"loop_goal.nm", "", "<<P0>> Pmax=? [F \"goal\"]", 1.0, 1e-4},
            PropertyCase{"loop_goal.nm", "", "<<P0>> Pmin=? [F \"goal\"]", 1.0, 1e-4},
            PropertyCase{"loop_goal.nm", "", "<<P0>> Pmax=? [\"phi\" U \"goal\"]", 1.0, 1e-4},
            PropertyCase{"loop_goal.nm", "", "<<P0>> Pmax=? [G !\"goal\"]", 0.0, 1e-4},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [F \"goal\"]", 1.0, 1e-5},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [F \"goal\"]", 0.5, 1e-5},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [\"phi\" U \"goal\"]", 0.5, 1e-5},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [\"phi\" U \"goal\"]", 0.0, 1e-5},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [\"phi2\" U \"goal\"]", 0.5, 1e-5},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [\"phi2\" U \"goal\"]", 0.0, 1e-5},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P1>> Pmin=? [\"phi2\" U \"goal\"]", 0.5, 1e-5},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [G !\"goal\"]", 0.5, 1e-5},
            PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [G !\"goal\"]", 0.0, 1e-5}};
}

std::vector<PropertyCase> endComponentCases() {
    auto loop = [](std::string const& property, double expected) { return PropertyCase{"ec_minimizer_loop.nm", "", property, expected, 1e-5}; };
    auto mixed = [](std::string const& property, double expected) { return PropertyCase{"ec_mixed_cycle.nm", "", property, expected, 1e-5}; };
    auto two = [](std::string const& property, double expected) { return PropertyCase{"ec_two_components.nm", "", property, expected, 1e-5}; };
    auto leaking = [](std::string const& property, double expected) { return PropertyCase{"ec_leaking_choice.nm", "", property, expected, 1e-5}; };
    return {loop("<<P0>> Pmax=? [F \"goal\"]", 0.0),       loop("<<P0>> Pmin=? [F \"goal\"]", 0.5),
            loop("<<P1>> Pmax=? [F \"goal\"]", 0.5),       loop("<<P1>> Pmin=? [F \"goal\"]", 0.0),
            loop("<<P0>> Pmax=? [G !\"goal\"]", 0.5),      loop("<<P0>> Pmin=? [G !\"goal\"]", 1.0),
            mixed("<<P0>> Pmax=? [F \"goal\"]", 0.5),      mixed("<<P0>> Pmin=? [F \"goal\"]", 0.0),
            mixed("<<P1>> Pmax=? [F \"goal\"]", 0.0),      mixed("<<P1>> Pmin=? [F \"goal\"]", 0.5),
            two("<<P0>> Pmax=? [F \"goal\"]", 0.25),       two("<<P0>> Pmin=? [F \"goal\"]", 0.375),
            two("<<P1>> Pmax=? [F \"goal\"]", 0.375),      two("<<P1>> Pmin=? [F \"goal\"]", 0.25),
            leaking("<<P0>> Pmax=? [F \"goal\"]", 0.5),    leaking("<<P0>> Pmin=? [F \"goal\"]", 0.5)};
}

std::string randomSmg(std::mt19937& rng, uint64_t numberOfStates) {
    std::vector<std::string> actions[2];
    std::string commands;
    for (uint64_t state = 0; state < numberOfStates; ++state) {
        uint64_t const owner = state < 2 ? state : rng() % 2;
        uint64_t const numberOfChoices = 1 + rng() % 2;
        for (uint64_t choice = 0; choice < numberOfChoices; ++choice) {
            std::string const label = "c" + std::to_string(state) + "_" + std::to_string(choice);
            actions[owner].push_back(label);
            uint64_t const numberOfTargets = 1 + rng() % 3;
            std::vector<uint64_t> targets;
            while (targets.size() < numberOfTargets) {
                uint64_t const target = rng() % numberOfStates;
                if (std::find(targets.begin(), targets.end(), target) == targets.end()) {
                    targets.push_back(target);
                }
            }
            std::vector<std::string> probabilities = {"1"};
            if (numberOfTargets == 2) {
                probabilities = rng() % 2 == 0 ? std::vector<std::string>{"1/2", "1/2"} : std::vector<std::string>{"1/4", "3/4"};
            } else if (numberOfTargets == 3) {
                probabilities = {"1/2", "1/4", "1/4"};
            }
            commands += "  [" + label + "] s=" + std::to_string(state) + " -> ";
            for (uint64_t i = 0; i < numberOfTargets; ++i) {
                commands += (i > 0 ? " + " : "") + probabilities[i] + " : (s'=" + std::to_string(targets[i]) + ")";
            }
            commands += ";\n";
        }
    }
    std::string goal = "s=" + std::to_string(numberOfStates - 1);
    for (uint64_t state = 1; state + 1 < numberOfStates; ++state) {
        if (rng() % 4 == 0) {
            goal += " | s=" + std::to_string(state);
        }
    }
    std::string text = "smg\n";
    for (uint64_t player = 0; player < 2; ++player) {
        text += "\nplayer P" + std::to_string(player) + "\n  ";
        for (uint64_t i = 0; i < actions[player].size(); ++i) {
            text += (i > 0 ? ", [" : "[") + actions[player][i] + "]";
        }
        text += "\nendplayer\n";
    }
    text += "\nmodule m\n  s : [0.." + std::to_string(numberOfStates - 1) + "];\n\n" + commands + "endmodule\n\nlabel \"goal\" = " + goal + ";\n";
    return text;
}

double sparseSoundInitialValue(storm::storage::SymbolicModelDescription const& description, std::string const& property) {
    auto properties = storm::api::parsePropertiesForPrismProgram(property, description.asPrismProgram());
    auto formulas = storm::api::extractFormulasFromProperties(properties);
    auto smg = storm::api::buildSparseModel<double>(description, formulas)->template as<storm::models::sparse::Smg<double>>();
    storm::Environment sparseEnv;
    sparseEnv.solver().setForceSoundness(true);
    storm::modelchecker::SparseSmgRpatlModelChecker<storm::models::sparse::Smg<double>> checker(*smg);
    auto result = checker.check(sparseEnv, storm::modelchecker::CheckTask<storm::logic::Formula, double>(*formulas.front()));
    return result->template asExplicitQuantitativeCheckResult<double>()[*smg->getInitialStates().begin()];
}

std::vector<PropertyCase> boundedCases() {
    return {boundedCase("<<P0>> Pmax=? [F<=1 \"goal\"]", 0, 0.0),      boundedCase("<<P0>> Pmax=? [F<=2 \"goal\"]", 0, 0.5),
            boundedCase("<<P0>> Pmax=? [F<=3 \"goal\"]", 0, 0.5),      boundedCase("<<P0>> Pmin=? [F<=2 \"goal\"]", 0, 0.0),
            boundedCase("<<P1>> Pmax=? [F<=2 \"goal\"]", 0, 0.0),      boundedCase("<<P1>> Pmin=? [F<=1 \"goal\"]", 0, 0.0),
            boundedCase("<<P1>> Pmin=? [F<=2 \"goal\"]", 0, 0.5),      boundedCase("<<P0>> Pmax=? [F<=1 \"goal\"]", 1, 0.5),
            boundedCase("<<P0>> Pmin=? [F<=1 \"goal\"]", 1, 1.0),      boundedCase("<<P1>> Pmax=? [F<=1 \"goal\"]", 1, 1.0),
            boundedCase("<<P1>> Pmin=? [F<=1 \"goal\"]", 1, 0.5),      boundedCase("<<P0>> Pmax=? [F[1,2] \"goal\"]", 0, 0.5),
            boundedCase("<<P0>> Pmax=? [F[2,2] \"goal\"]", 0, 0.5),    boundedCase("<<P0>> Pmax=? [F[3,3] \"goal\"]", 0, 0.5),
            leaveCase("<<P0>> Pmax=? [F<=2 \"goal\"]", 1.0),           leaveCase("<<P0>> Pmin=? [F<=2 \"goal\"]", 0.5),
            leaveCase("<<P0>> Pmax=? [F[2,2] \"goal\"]", 1.0),         leaveCase("<<P0>> Pmin=? [F[2,2] \"goal\"]", 0.5),
            leaveCase("<<P0>> Pmax=? [F[1,2] \"goal\"]", 1.0),         leaveCase("<<P0>> Pmax=? [F[2,3] \"goal\"]", 1.0),
            leaveCase("<<P0>> Pmax=? [F[3,3] \"goal\"]", 0.0),         leaveCase("<<P0>> Pmax=? [F[3,4] \"goal\"]", 0.0),
            leaveCase("<<P0>> Pmax=? [F[0,3] \"goal\"]", 1.0),         leaveCase("<<P1>> Pmax=? [F[2,2] \"goal\"]", 0.5),
            leaveCase("<<P1>> Pmin=? [F[2,2] \"goal\"]", 1.0),         leaveCase("<<P0>> Pmax=? [\"phi\" U<=2 \"goal\"]", 0.5),
            leaveCase("<<P0>> Pmin=? [\"phi\" U<=2 \"goal\"]", 0.0),   leaveCase("<<P0>> Pmax=? [\"phi\" U[2,2] \"goal\"]", 0.5),
            leaveCase("<<P0>> Pmax=? [\"phi\" U[1,2] \"goal\"]", 0.5), leaveCase("<<P0>> Pmax=? [\"phi\" U[0,2] \"goal\"]", 0.5),
            leaveCase("<<P0>> Pmax=? [\"phi\" U[3,3] \"goal\"]", 0.0), leaveCase("<<P1>> Pmin=? [\"phi\" U[2,2] \"goal\"]", 0.5),
            leaveCase("<<P0>> Pmax=? [\"phi2\" U<=2 \"goal\"]", 0.5),  leaveCase("<<P0>> Pmin=? [\"phi2\" U<=2 \"goal\"]", 0.0),
            leaveCase("<<P0>> Pmax=? [\"phi2\" U[2,2] \"goal\"]", 0.5)};
}

typedef ::testing::Types<CuddDouble, SylvanDouble, SylvanRational> TestingTypes;
TYPED_TEST_SUITE(SymbolicSmgRpatlModelCheckerTest, TestingTypes, );

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, Next) {
    for (auto const& testCase : nextCases()) {
        SCOPED_TRACE(testCase.file + " [" + testCase.constants + "] " + testCase.property);
        EXPECT_NEAR(testCase.expected, this->initialValue(testCase.file, testCase.constants, testCase.property), testCase.tolerance);
    }
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, UnboundedUntilAndGlobally) {
    for (auto const& testCase : unboundedCases()) {
        SCOPED_TRACE(testCase.file + " [" + testCase.constants + "] " + testCase.property);
        EXPECT_NEAR(testCase.expected, this->initialValue(testCase.file, testCase.constants, testCase.property), testCase.tolerance);
    }
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, BoundedUntil) {
    for (auto const& testCase : boundedCases()) {
        SCOPED_TRACE(testCase.file + " [" + testCase.constants + "] " + testCase.property);
        EXPECT_NEAR(testCase.expected, this->initialValue(testCase.file, testCase.constants, testCase.property), testCase.tolerance);
    }
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, InvalidBoundsAreRejected) {
    for (std::string const property :
         {"<<P0>> Pmax=? [F[3,2] \"goal\"]", "<<P0>> Pmax=? [F>=2 \"goal\"]", "<<P0>> Pmax=? [F<=2.5 \"goal\"]", "<<P0>> Pmax=? [F[1.5,2] \"goal\"]"}) {
        SCOPED_TRACE(property);
        STORM_SILENT_EXPECT_THROW(this->checkModel("bounded_leave.nm", "start=0", property), storm::exceptions::InvalidPropertyException);
    }
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, SoundUnboundedUntilAndGlobally) {
    this->env.solver().setForceSoundness(true);
    for (auto const& testCase : unboundedCases()) {
        SCOPED_TRACE(testCase.file + " [" + testCase.constants + "] " + testCase.property);
        EXPECT_NEAR(testCase.expected, this->initialValue(testCase.file, testCase.constants, testCase.property), testCase.tolerance);
    }
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, SoundEndComponents) {
    this->env.solver().setForceSoundness(true);
    for (auto const& testCase : endComponentCases()) {
        SCOPED_TRACE(testCase.file + " [" + testCase.constants + "] " + testCase.property);
        EXPECT_NEAR(testCase.expected, this->initialValue(testCase.file, testCase.constants, testCase.property), testCase.tolerance);
    }
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, SoundIterationLimitIsReported) {
    this->env.solver().setForceSoundness(true);
    this->env.solver().minMax().setMaximalNumberOfIterations(1);
    STORM_SILENT_EXPECT_THROW(this->checkModel("ec_two_components.nm", "", "<<P0>> Pmin=? [F \"goal\"]"), storm::exceptions::PrecisionExceededException);
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, EndComponentDecomposition) {
    struct Expectation {
        std::string file;
        bool excludeGoal;
        std::vector<uint64_t> sizes;
    };
    std::vector<Expectation> const expectations = {{"ec_minimizer_loop.nm", false, {1, 1, 1}},
                                                   {"ec_mixed_cycle.nm", false, {1, 1, 2}},
                                                   {"ec_two_components.nm", false, {1, 1, 1, 1}},
                                                   {"ec_two_components.nm", true, {1, 1, 1}},
                                                   {"ec_leaking_choice.nm", false, {1, 1}}};
    for (auto const& expectation : expectations) {
        SCOPED_TRACE(expectation.file + (expectation.excludeGoal ? " without goal" : ""));
        auto checked = this->checkModel(expectation.file, "", "<<P0>> Pmax=? [F \"goal\"]");
        auto& smg = *checked.smg;
        smg.getManager().execute([&]() {
            auto const transitionBdd = smg.getTransitionMatrix().notZero();
            auto states = smg.getReachableStates();
            if (expectation.excludeGoal) {
                states = states && !smg.getStates("goal");
            }
            auto const components = storm::utility::graph::performMaximalEndComponentDecompositionSmg(smg, transitionBdd, states);
            std::vector<uint64_t> sizes;
            auto covered = smg.getManager().getBddZero();
            for (auto const& component : components) {
                sizes.push_back(static_cast<uint64_t>(component.getNonZeroCount()));
                EXPECT_TRUE((covered && component).isZero());
                covered = covered || component;
            }
            std::sort(sizes.begin(), sizes.end());
            EXPECT_EQ(expectation.sizes, sizes);
        });
    }
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, ChoicesStayingInStateSet) {
    auto leaking = this->checkModel("ec_leaking_choice.nm", "", "<<P0>> Pmax=? [F \"goal\"]");
    leaking.smg->getManager().execute([&]() {
        auto const transitionBdd = leaking.smg->getTransitionMatrix().notZero();
        EXPECT_TRUE(storm::utility::graph::computeChoicesStayingInSmg(*leaking.smg, transitionBdd, leaking.smg->getInitialStates()).isZero());
        EXPECT_FALSE(storm::utility::graph::computeChoicesStayingInSmg(*leaking.smg, transitionBdd, leaking.smg->getReachableStates()).isZero());
    });
    auto loop = this->checkModel("ec_minimizer_loop.nm", "", "<<P0>> Pmax=? [F \"goal\"]");
    loop.smg->getManager().execute([&]() {
        auto const transitionBdd = loop.smg->getTransitionMatrix().notZero();
        auto const staying = storm::utility::graph::computeChoicesStayingInSmg(*loop.smg, transitionBdd, loop.smg->getInitialStates());
        EXPECT_FALSE(staying.isZero());
        EXPECT_TRUE(staying.existsAbstract(loop.smg->getNondeterminismVariables()) == loop.smg->getInitialStates());
    });
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, SoundMatchesSparseSoundOnRandomGames) {
    this->env.solver().setForceSoundness(true);
    std::mt19937 rng(42);
    std::vector<std::string> const properties = {"<<P0>> Pmax=? [F \"goal\"]", "<<P0>> Pmin=? [F \"goal\"]", "<<P1>> Pmax=? [F \"goal\"]",
                                                 "<<P1>> Pmin=? [F \"goal\"]", "<<P0>> Pmax=? [G !\"goal\"]", "<<P0>> Pmin=? [G !\"goal\"]"};
    for (uint64_t i = 0; i < 20; ++i) {
        std::string const text = randomSmg(rng, 7);
        SCOPED_TRACE(text);
        storm::storage::SymbolicModelDescription const description(storm::parser::PrismParser::parseFromString(text, "random.nm"));
        for (auto const& property : properties) {
            SCOPED_TRACE(property);
            auto checked = this->checkDescription(description, property);
            EXPECT_NEAR(sparseSoundInitialValue(description, property), this->initialValue(checked), 1e-4);
        }
    }
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, NextChoiceValues) {
    auto checked = this->checkModel("next_owner.nm", "start=0", "<<P0>> Pmax=? [X \"goal\"]", true);
    auto& quantitative = checked.result->template asSymbolicQuantitativeCheckResult<TestFixture::DdType, typename TestFixture::ValueType>();
    ASSERT_TRUE(quantitative.hasChoiceValues());
    auto initialChoices = quantitative.getChoiceValues() * checked.smg->getInitialStates().template toAdd<typename TestFixture::ValueType>();
    EXPECT_NEAR(1.0, storm::utility::convertNumber<double>(initialChoices.getMax()), 1e-9);
    EXPECT_NEAR(1.5, storm::utility::convertNumber<double>(initialChoices.sumAbstract(checked.smg->getNondeterminismVariables()).getMax()), 1e-9);
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, BoundedUntilChoiceValues) {
    auto checked = this->checkModel("bounded_chain.nm", "start=0", "<<P0>> Pmax=? [F<=2 \"goal\"]", true);
    auto& quantitative = checked.result->template asSymbolicQuantitativeCheckResult<TestFixture::DdType, typename TestFixture::ValueType>();
    ASSERT_TRUE(quantitative.hasChoiceValues());
    auto initialChoices = quantitative.getChoiceValues() * checked.smg->getInitialStates().template toAdd<typename TestFixture::ValueType>();
    EXPECT_NEAR(0.5, storm::utility::convertNumber<double>(initialChoices.getMax()), 1e-9);
    EXPECT_NEAR(0.5, storm::utility::convertNumber<double>(initialChoices.sumAbstract(checked.smg->getNondeterminismVariables()).getMax()), 1e-9);
}

TYPED_TEST(SymbolicSmgRpatlModelCheckerTest, FragmentAndEngineSelection) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    typedef typename TestFixture::ValueType ValueType;
    storm::storage::SymbolicModelDescription description = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/smg/bounded_leave.nm");
    description = description.preprocess("start=0");

    auto supported = storm::api::parsePropertiesForPrismProgram(
        "<<P0>> Pmax=? [X \"goal\"]; <<P0>> Pmax=? [F \"goal\"]; <<P0>> Pmin=? [\"phi\" U \"goal\"]; <<P0>> Pmax=? [G \"phi\"]; <<P0>> Pmax=? [F<=2 \"goal\"]; "
        "<<P0>> Pmax=? [F[1,2] \"goal\"]",
        description.asPrismProgram());
    auto unsupported = storm::api::parsePropertiesForPrismProgram("<<P0>> LRAmax=? [\"goal\"]", description.asPrismProgram());
    ASSERT_EQ(6ul, supported.size());
    ASSERT_EQ(1ul, unsupported.size());

    EXPECT_TRUE(storm::utility::canHandle<ValueType>(storm::utility::Engine::Dd, supported, description));
    EXPECT_TRUE(storm::utility::canHandle<ValueType>(storm::utility::Engine::Hybrid, supported, description));
    EXPECT_FALSE(storm::utility::canHandle<ValueType>(storm::utility::Engine::Dd, unsupported, description));
    EXPECT_FALSE(storm::utility::canHandle<ValueType>(storm::utility::Engine::Hybrid, unsupported, description));

    auto supportedFormulas = storm::api::extractFormulasFromProperties(supported);
    auto unsupportedFormulas = storm::api::extractFormulasFromProperties(unsupported);
    auto smg = storm::api::buildSymbolicModel<DdType, ValueType>(this->env, description, supportedFormulas, true)
                   ->template as<storm::models::symbolic::Smg<DdType, ValueType>>();
    {
        // This block is necessary, so the BDDs get disposed before the manager (contained in the model).
        for (bool useHybrid : {false, true}) {
            auto task = storm::modelchecker::CheckTask<storm::logic::Formula, ValueType>(*supportedFormulas[1]);
            auto result = useHybrid ? storm::api::verifyWithHybridEngine<DdType, ValueType>(this->env, smg, task)
                                    : storm::api::verifyWithDdEngine<DdType, ValueType>(this->env, smg, task);
            ASSERT_TRUE(result);
            result->filter(storm::modelchecker::SymbolicQualitativeCheckResult<DdType>(smg->getReachableStates(), smg->getInitialStates()));
            EXPECT_NEAR(1.0, storm::utility::convertNumber<double>(result->template asQuantitativeCheckResult<ValueType>().getMin()), 1e-5);

            auto unsupportedTask = storm::modelchecker::CheckTask<storm::logic::Formula, ValueType>(*unsupportedFormulas[0]);
            STORM_SILENT_EXPECT_THROW((useHybrid ? storm::api::verifyWithHybridEngine<DdType, ValueType>(this->env, smg, unsupportedTask)
                                                 : storm::api::verifyWithDdEngine<DdType, ValueType>(this->env, smg, unsupportedTask)),
                                      storm::exceptions::NotSupportedException);
        }
    }
}

}  // namespace
