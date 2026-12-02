#include "storm-config.h"
#include "test/storm_gtest.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "storm-parsers/api/properties.h"
#include "storm-parsers/parser/PrismParser.h"
#include "storm/api/builder.h"
#include "storm/api/properties.h"
#include "storm/environment/Environment.h"
#include "storm/modelchecker/CheckTask.h"
#include "storm/exceptions/NotImplementedException.h"
#include "storm/environment/modelchecker/ModelCheckerEnvironment.h"
#include "storm/environment/solver/GameSolverEnvironment.h"
#include "storm/environment/solver/SolverEnvironment.h"
#include "storm/modelchecker/results/ExplicitQualitativeCheckResult.h"
#include "storm/modelchecker/results/ExplicitQuantitativeCheckResult.h"
#include "storm/modelchecker/rpatl/SparseSmgRpatlModelChecker.h"
#include "storm/exceptions/InvalidPropertyException.h"
#include "storm/exceptions/PrecisionExceededException.h"
#include "storm/models/sparse/Smg.h"
#include "storm/adapters/RationalNumberAdapter.h"
#include "storm/utility/constants.h"

namespace {

template<typename ValueType = double>
struct CheckedModel {
    std::shared_ptr<storm::models::sparse::Smg<ValueType>> smg;
    std::unique_ptr<storm::modelchecker::CheckResult> result;
};

template<typename ValueType = double>
CheckedModel<ValueType> checkModel(std::string const& file, std::string const& constants, std::string const& property, bool forceSoundness = false,
                                   bool produceChoiceValues = false, bool relativeTermination = true, bool produceScheduler = false,
                                   uint64_t maxIterations = 0) {
    storm::storage::SymbolicModelDescription description = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/smg/" + file);
    description = description.preprocess(constants);
    auto properties = storm::api::parsePropertiesForPrismProgram(property, description.asPrismProgram());
    auto formulas = storm::api::extractFormulasFromProperties(properties);
    CheckedModel<ValueType> checked;
    checked.smg = storm::api::buildSparseModel<ValueType>(description, formulas)->template as<storm::models::sparse::Smg<ValueType>>();
    storm::Environment env;
    env.solver().setForceSoundness(forceSoundness);
    env.modelchecker().setProduceChoiceValues(produceChoiceValues);
    env.solver().game().setRelativeTerminationCriterion(relativeTermination);
    if (maxIterations > 0) {
        env.solver().game().setMaximalNumberOfIterations(maxIterations);
    }
    storm::modelchecker::SparseSmgRpatlModelChecker<storm::models::sparse::Smg<ValueType>> checker(*checked.smg);
    storm::modelchecker::CheckTask<storm::logic::Formula, ValueType> task(*formulas.front());
    task.setProduceSchedulers(produceScheduler);
    checked.result = checker.check(env, task);
    return checked;
}

template<typename ValueType>
double initialValue(CheckedModel<ValueType> const& checked) {
    return storm::utility::convertNumber<double>(
        checked.result->template asExplicitQuantitativeCheckResult<ValueType>()[*checked.smg->getInitialStates().begin()]);
}

struct PropertyCase {
    std::string file;
    std::string constants;
    std::string property;
    double expected;
    double tolerance;
    bool forceSoundness;
};

std::ostream& operator<<(std::ostream& out, PropertyCase const& testCase) {
    return out << testCase.file << " [" << testCase.constants << "] " << testCase.property << (testCase.forceSoundness ? " sound" : "");
}

class SparseSmgPropertyTest : public ::testing::TestWithParam<PropertyCase> {};

TEST_P(SparseSmgPropertyTest, InitialStateValue) {
    PropertyCase const& testCase = GetParam();
    auto checked = checkModel(testCase.file, testCase.constants, testCase.property, testCase.forceSoundness);
    ASSERT_TRUE(checked.result->isExplicitQuantitativeCheckResult());
    EXPECT_NEAR(testCase.expected, initialValue(checked), testCase.tolerance);
}

PropertyCase nextCase(std::string const& property, uint64_t start, double expected) {
    return PropertyCase{"next_owner.nm", "start=" + std::to_string(start), property, expected, 1e-9, false};
}

PropertyCase boundedCase(std::string const& property, uint64_t start, double expected) {
    return PropertyCase{"bounded_chain.nm", "start=" + std::to_string(start), property, expected, 1e-9, false};
}

INSTANTIATE_TEST_SUITE_P(
    Next, SparseSmgPropertyTest,
    ::testing::Values(nextCase("<<P0>> Pmax=? [X \"goal\"]", 0, 1.0), nextCase("<<P0>> Pmax=? [X \"goal\"]", 1, 0.25),
                      nextCase("<<P0>> Pmin=? [X \"goal\"]", 0, 0.5), nextCase("<<P0>> Pmin=? [X \"goal\"]", 1, 1.0),
                      nextCase("<<P1>> Pmax=? [X \"goal\"]", 0, 0.5), nextCase("<<P1>> Pmax=? [X \"goal\"]", 1, 1.0),
                      nextCase("<<P1>> Pmin=? [X \"goal\"]", 0, 1.0), nextCase("<<P1>> Pmin=? [X \"goal\"]", 1, 0.25)));

INSTANTIATE_TEST_SUITE_P(
    UnboundedLoop, SparseSmgPropertyTest,
    ::testing::Values(PropertyCase{"loop_goal.nm", "", "<<P0>> Pmax=? [F \"goal\"]", 1.0, 1e-4, false},
                      PropertyCase{"loop_goal.nm", "", "<<P0>> Pmax=? [F \"goal\"]", 1.0, 1e-5, true},
                      PropertyCase{"loop_goal.nm", "", "<<P0>> Pmin=? [F \"goal\"]", 1.0, 1e-4, false},
                      PropertyCase{"loop_goal.nm", "", "<<P0>> Pmax=? [\"phi\" U \"goal\"]", 1.0, 1e-4, false},
                      PropertyCase{"loop_goal.nm", "", "<<P0>> Pmax=? [\"phi\" U \"goal\"]", 1.0, 1e-5, true},
                      PropertyCase{"loop_goal.nm", "", "<<P0>> Pmax=? [G !\"goal\"]", 0.0, 1e-4, false}));

INSTANTIATE_TEST_SUITE_P(
    Bounded, SparseSmgPropertyTest,
    ::testing::Values(boundedCase("<<P0>> Pmax=? [F<=1 \"goal\"]", 0, 0.0), boundedCase("<<P0>> Pmax=? [F<=2 \"goal\"]", 0, 0.5),
                      boundedCase("<<P0>> Pmax=? [F<=3 \"goal\"]", 0, 0.5), boundedCase("<<P0>> Pmin=? [F<=2 \"goal\"]", 0, 0.0),
                      boundedCase("<<P1>> Pmax=? [F<=2 \"goal\"]", 0, 0.0), boundedCase("<<P1>> Pmin=? [F<=1 \"goal\"]", 0, 0.0),
                      boundedCase("<<P1>> Pmin=? [F<=2 \"goal\"]", 0, 0.5), boundedCase("<<P0>> Pmax=? [F<=1 \"goal\"]", 1, 0.5),
                      boundedCase("<<P0>> Pmin=? [F<=1 \"goal\"]", 1, 1.0), boundedCase("<<P1>> Pmax=? [F<=1 \"goal\"]", 1, 1.0),
                      boundedCase("<<P1>> Pmin=? [F<=1 \"goal\"]", 1, 0.5), boundedCase("<<P0>> Pmax=? [F[1,2] \"goal\"]", 0, 0.5),
                      boundedCase("<<P0>> Pmax=? [F[2,2] \"goal\"]", 0, 0.5), boundedCase("<<P0>> Pmax=? [F[3,3] \"goal\"]", 0, 0.5)));

PropertyCase leaveCase(std::string const& property, double expected) {
    return PropertyCase{"bounded_leave.nm", "start=0", property, expected, 1e-9, false};
}

INSTANTIATE_TEST_SUITE_P(
    BoundedGoalIsLeft, SparseSmgPropertyTest,
    ::testing::Values(leaveCase("<<P0>> Pmax=? [F<=2 \"goal\"]", 1.0), leaveCase("<<P0>> Pmin=? [F<=2 \"goal\"]", 0.5),
                      leaveCase("<<P0>> Pmax=? [F[2,2] \"goal\"]", 1.0), leaveCase("<<P0>> Pmin=? [F[2,2] \"goal\"]", 0.5),
                      leaveCase("<<P0>> Pmax=? [F[1,2] \"goal\"]", 1.0), leaveCase("<<P0>> Pmax=? [F[2,3] \"goal\"]", 1.0),
                      leaveCase("<<P0>> Pmax=? [F[3,3] \"goal\"]", 0.0), leaveCase("<<P0>> Pmax=? [F[3,4] \"goal\"]", 0.0),
                      leaveCase("<<P0>> Pmax=? [F[0,3] \"goal\"]", 1.0), leaveCase("<<P1>> Pmax=? [F[2,2] \"goal\"]", 0.5),
                      leaveCase("<<P1>> Pmin=? [F[2,2] \"goal\"]", 1.0)));

INSTANTIATE_TEST_SUITE_P(
    BoundedPhiRestriction, SparseSmgPropertyTest,
    ::testing::Values(leaveCase("<<P0>> Pmax=? [\"phi\" U<=2 \"goal\"]", 0.5), leaveCase("<<P0>> Pmin=? [\"phi\" U<=2 \"goal\"]", 0.0),
                      leaveCase("<<P0>> Pmax=? [\"phi\" U[2,2] \"goal\"]", 0.5), leaveCase("<<P0>> Pmax=? [\"phi\" U[1,2] \"goal\"]", 0.5),
                      leaveCase("<<P0>> Pmax=? [\"phi\" U[0,2] \"goal\"]", 0.5), leaveCase("<<P0>> Pmax=? [\"phi\" U[3,3] \"goal\"]", 0.0),
                      leaveCase("<<P1>> Pmin=? [\"phi\" U[2,2] \"goal\"]", 0.5)));

INSTANTIATE_TEST_SUITE_P(
    NextWithStateFormulas, SparseSmgPropertyTest,
    ::testing::Values(PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [X \"phi\"]", 1.0, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [X \"phi\"]", 0.0, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P1>> Pmax=? [X \"phi\"]", 0.0, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P1>> Pmin=? [X \"phi\"]", 1.0, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [X !\"phi\"]", 1.0, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [X !\"phi\"]", 0.0, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [X (\"phi\" & !\"goal\")]", 1.0, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [X (\"phi\" & !\"goal\")]", 0.0, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=2", "<<P0>> Pmax=? [X \"goal\"]", 0.5, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=2", "<<P0>> Pmin=? [X \"goal\"]", 0.5, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=3", "<<P0>> Pmax=? [X \"goal\"]", 0.0, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=3", "<<P1>> Pmin=? [X !\"goal\"]", 1.0, 1e-9, false},
                      PropertyCase{"bounded_leave.nm", "start=4", "<<P0>> Pmax=? [X \"goal\"]", 0.0, 1e-9, false}));

INSTANTIATE_TEST_SUITE_P(
    UnboundedUntilPsiOutsidePhi, SparseSmgPropertyTest,
    ::testing::Values(PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [F \"goal\"]", 1.0, 1e-5, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [F \"goal\"]", 1.0, 1e-5, true},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [F \"goal\"]", 0.5, 1e-5, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [F \"goal\"]", 0.5, 1e-5, true},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [\"phi\" U \"goal\"]", 0.5, 1e-5, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [\"phi\" U \"goal\"]", 0.5, 1e-5, true},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [\"phi\" U \"goal\"]", 0.0, 1e-5, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [\"phi\" U \"goal\"]", 0.0, 1e-5, true},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [\"phi2\" U \"goal\"]", 0.5, 1e-5, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [\"phi2\" U \"goal\"]", 0.5, 1e-5, true},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [\"phi2\" U \"goal\"]", 0.0, 1e-5, true},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P1>> Pmin=? [\"phi2\" U \"goal\"]", 0.5, 1e-5, true},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [G !\"goal\"]", 0.5, 1e-5, false},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmax=? [G !\"goal\"]", 0.5, 1e-5, true},
                      PropertyCase{"bounded_leave.nm", "start=0", "<<P0>> Pmin=? [G !\"goal\"]", 0.0, 1e-5, false}));

INSTANTIATE_TEST_SUITE_P(BoundedPsiOutsidePhi, SparseSmgPropertyTest,
                         ::testing::Values(leaveCase("<<P0>> Pmax=? [\"phi2\" U<=2 \"goal\"]", 0.5), leaveCase("<<P0>> Pmin=? [\"phi2\" U<=2 \"goal\"]", 0.0),
                                           leaveCase("<<P0>> Pmax=? [\"phi2\" U[2,2] \"goal\"]", 0.5)));

class SparseSmgInvalidBoundTest : public ::testing::TestWithParam<std::string> {};

TEST_P(SparseSmgInvalidBoundTest, IsRejected) {
    EXPECT_THROW(checkModel("bounded_leave.nm", "start=0", GetParam()), storm::exceptions::InvalidPropertyException);
}

INSTANTIATE_TEST_SUITE_P(Bounded, SparseSmgInvalidBoundTest,
                         ::testing::Values("<<P0>> Pmax=? [F[3,2] \"goal\"]", "<<P0>> Pmax=? [F>=2 \"goal\"]", "<<P0>> Pmax=? [F<=2.5 \"goal\"]",
                                           "<<P0>> Pmax=? [F[1.5,2] \"goal\"]"));

TEST(SparseSmgFragmentTest, StepBoundedUntilIsAccepted) {
    storm::storage::SymbolicModelDescription description = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/smg/bounded_leave.nm");
    description = description.preprocess("start=0");
    auto properties = storm::api::parsePropertiesForPrismProgram("<<P0>> Pmax=? [F<=2 \"goal\"]; <<P0>> Pmax=? [F[1,2] \"goal\"]", description.asPrismProgram());
    auto formulas = storm::api::extractFormulasFromProperties(properties);
    auto smg = storm::api::buildSparseModel<double>(description, formulas)->template as<storm::models::sparse::Smg<double>>();
    storm::modelchecker::SparseSmgRpatlModelChecker<storm::models::sparse::Smg<double>> checker(*smg);
    for (auto const& formula : formulas) {
        EXPECT_TRUE(checker.canHandle(storm::modelchecker::CheckTask<storm::logic::Formula, double>(*formula)));
    }
}

TEST(SparseSmgIterationLimitTest, DefaultModeReturnsNonConvergedValue) {
    auto checked = checkModel("loop_goal.nm", "", "<<P0>> Pmax=? [F \"goal\"]", false, false, true, false, 1);
    EXPECT_LT(initialValue(checked), 1.0 - 1e-3);
}

TEST(SparseSmgIterationLimitTest, SoundModeThrows) {
    STORM_SILENT_EXPECT_THROW(checkModel("loop_goal.nm", "", "<<P0>> Pmax=? [F \"goal\"]", true, false, true, false, 1),
                              storm::exceptions::PrecisionExceededException);
}

TEST(SparseSmgIterationLimitTest, SoundRewardModeThrows) {
    STORM_SILENT_EXPECT_THROW(checkModel("reward_game.nm", "start=0", "<<P0>> R{\"r\"}max=? [F \"goal\"]", true, false, true, false, 1),
                              storm::exceptions::PrecisionExceededException);
}

TEST(SparseSmgIterationLimitTest, DefaultRewardModeReturnsNonConvergedValue) {
    auto checked = checkModel("reward_game.nm", "start=0", "<<P0>> R{\"r\"}max=? [F \"goal\"]", false, false, true, false, 1);
    EXPECT_TRUE(checked.result->isExplicitQuantitativeCheckResult());
}

template<typename ValueType>
class SparseSmgExactTest : public ::testing::Test {};

using ExactTypes = ::testing::Types<double, storm::RationalNumber>;
TYPED_TEST_SUITE(SparseSmgExactTest, ExactTypes, );

TYPED_TEST(SparseSmgExactTest, Next) {
    EXPECT_NEAR(0.25, initialValue(checkModel<TypeParam>("next_owner.nm", "start=1", "<<P0>> Pmax=? [X \"goal\"]")), 1e-9);
    EXPECT_NEAR(0.5, initialValue(checkModel<TypeParam>("next_owner.nm", "start=0", "<<P0>> Pmin=? [X \"goal\"]")), 1e-9);
}

TYPED_TEST(SparseSmgExactTest, BoundedUntil) {
    EXPECT_NEAR(0.5, initialValue(checkModel<TypeParam>("bounded_chain.nm", "start=0", "<<P0>> Pmax=? [F<=2 \"goal\"]")), 1e-9);
    EXPECT_NEAR(0.0, initialValue(checkModel<TypeParam>("bounded_leave.nm", "start=0", "<<P0>> Pmax=? [F[3,3] \"goal\"]")), 1e-9);
    EXPECT_NEAR(0.5, initialValue(checkModel<TypeParam>("bounded_leave.nm", "start=0", "<<P0>> Pmax=? [\"phi\" U[2,2] \"goal\"]")), 1e-9);
}

TYPED_TEST(SparseSmgExactTest, UnboundedUntil) {
    EXPECT_NEAR(1.0, initialValue(checkModel<TypeParam>("loop_goal.nm", "", "<<P0>> Pmax=? [F \"goal\"]")), 1e-4);
    EXPECT_NEAR(0.5, initialValue(checkModel<TypeParam>("bounded_leave.nm", "start=0", "<<P0>> Pmin=? [F \"goal\"]")), 1e-5);
    EXPECT_NEAR(0.5, initialValue(checkModel<TypeParam>("bounded_leave.nm", "start=0", "<<P0>> Pmax=? [\"phi2\" U \"goal\"]", true)), 1e-5);
}

TEST(SparseSmgTerminationTest, AbsoluteTerminationCriterion) {
    auto checked = checkModel("loop_goal.nm", "", "<<P0>> Pmax=? [F \"goal\"]", false, false, false);
    EXPECT_NEAR(1.0, initialValue(checked), 1e-4);
    auto phiUntil = checkModel("loop_goal.nm", "", "<<P0>> Pmax=? [\"phi\" U \"goal\"]", false, false, false);
    EXPECT_NEAR(1.0, initialValue(phiUntil), 1e-4);
}

TEST(SparseSmgSchedulerTest, UnboundedUntilProducesScheduler) {
    auto checked = checkModel("loop_goal.nm", "", "<<P0>> Pmax=? [F \"goal\"]", false, false, true, true);
    EXPECT_TRUE(checked.result->hasScheduler());
}

TEST(SparseSmgSchedulerTest, BoundedUntilProducesNoScheduler) {
    auto checked = checkModel("bounded_chain.nm", "start=0", "<<P0>> Pmax=? [F<=2 \"goal\"]", false, false, true, true);
    EXPECT_FALSE(checked.result->hasScheduler());
    EXPECT_NEAR(0.5, initialValue(checked), 1e-9);
}

PropertyCase rewardCase(std::string const& property, uint64_t start, double expected) {
    return PropertyCase{"reward_game.nm", "start=" + std::to_string(start), property, expected, 1e-6, false};
}

PropertyCase soundRewardCase(std::string const& property, uint64_t start, double expected) {
    return PropertyCase{"reward_game.nm", "start=" + std::to_string(start), property, expected, 1e-5, true};
}

INSTANTIATE_TEST_SUITE_P(
    SoundRewards, SparseSmgPropertyTest,
    ::testing::Values(soundRewardCase("<<P0>> R{\"r\"}max=? [F \"goal\"]", 0, 6.0), soundRewardCase("<<P0>> R{\"r\"}min=? [F \"goal\"]", 0, 5.0),
                      soundRewardCase("<<P1>> R{\"r\"}max=? [F \"goal\"]", 0, 5.0), soundRewardCase("<<P1>> R{\"r\"}min=? [F \"goal\"]", 0, 6.0),
                      soundRewardCase("<<P0>> R{\"r\"}max=? [F \"goal\"]", 1, 1.0), soundRewardCase("<<P0>> R{\"r\"}min=? [F \"goal\"]", 1, 4.0),
                      soundRewardCase("<<P0>> R{\"r\"}max=? [C]", 0, 6.0), soundRewardCase("<<P0>> R{\"r\"}min=? [C]", 0, 5.0),
                      soundRewardCase("<<P1>> R{\"r\"}max=? [C]", 0, 5.0), soundRewardCase("<<P1>> R{\"r\"}min=? [C]", 0, 6.0)));

INSTANTIATE_TEST_SUITE_P(
    Rewards, SparseSmgPropertyTest,
    ::testing::Values(rewardCase("<<P0>> R{\"r\"}max=? [F \"goal\"]", 0, 6.0), rewardCase("<<P0>> R{\"r\"}min=? [F \"goal\"]", 0, 5.0),
                      rewardCase("<<P1>> R{\"r\"}max=? [F \"goal\"]", 0, 5.0), rewardCase("<<P1>> R{\"r\"}min=? [F \"goal\"]", 0, 6.0),
                      rewardCase("<<P0>> R{\"r\"}max=? [F \"goal\"]", 1, 1.0), rewardCase("<<P0>> R{\"r\"}min=? [F \"goal\"]", 1, 4.0),
                      rewardCase("<<P1>> R{\"r\"}max=? [F \"goal\"]", 1, 4.0), rewardCase("<<P1>> R{\"r\"}min=? [F \"goal\"]", 1, 1.0),
                      rewardCase("<<P0>> R{\"r\"}max=? [C]", 0, 6.0), rewardCase("<<P0>> R{\"r\"}min=? [C]", 0, 5.0),
                      rewardCase("<<P1>> R{\"r\"}max=? [C]", 0, 5.0), rewardCase("<<P1>> R{\"r\"}min=? [C]", 0, 6.0),
                      rewardCase("<<P0>> R{\"r\"}min=? [C]", 1, 4.0), rewardCase("<<P1>> R{\"r\"}max=? [C]", 1, 4.0),
                      rewardCase("<<P0>> R{\"r\"}min=? [C<=1]", 0, 1.0), rewardCase("<<P0>> R{\"r\"}max=? [C<=1]", 0, 6.0),
                      rewardCase("<<P0>> R{\"r\"}min=? [C<=2]", 0, 5.0), rewardCase("<<P0>> R{\"r\"}max=? [C<=2]", 0, 6.0),
                      rewardCase("<<P0>> R{\"r\"}min=? [C<=1]", 1, 4.0), rewardCase("<<P0>> R{\"r\"}max=? [C<=1]", 1, 1.0),
                      rewardCase("<<P0>> R{\"r\"}min=? [C<=0]", 0, 0.0)));

PropertyCase lraCase(std::string const& property, uint64_t start, double expected, bool sound) {
    return PropertyCase{"lra_game.nm", "start=" + std::to_string(start), property, expected, 1e-4, sound};
}

INSTANTIATE_TEST_SUITE_P(
    LongRunAverage, SparseSmgPropertyTest,
    ::testing::Values(lraCase("<<P0>> R{\"r\"}max=? [LRA]", 0, 2.5, false), lraCase("<<P0>> R{\"r\"}max=? [LRA]", 1, 2.5, false),
                      lraCase("<<P0>> R{\"r\"}min=? [LRA]", 0, 1.0, false), lraCase("<<P0>> R{\"r\"}min=? [LRA]", 1, 3.0, false),
                      lraCase("<<P1>> R{\"r\"}max=? [LRA]", 0, 1.0, false), lraCase("<<P1>> R{\"r\"}max=? [LRA]", 1, 3.0, false),
                      lraCase("<<P1>> R{\"r\"}min=? [LRA]", 0, 2.5, false), lraCase("<<P0>> R{\"r\"}max=? [LRA]", 0, 2.5, true),
                      lraCase("<<P0>> R{\"r\"}min=? [LRA]", 1, 3.0, true), lraCase("<<P0>> LRAmax=? [\"s1\"]", 0, 0.5, false),
                      lraCase("<<P0>> LRAmin=? [\"s1\"]", 0, 0.0, false), lraCase("<<P0>> LRAmax=? [\"s1\"]", 0, 0.5, true)));

struct OperatorThresholdCase {
    std::string file;
    std::string constants;
    std::string property;
    bool expected;
};

std::ostream& operator<<(std::ostream& out, OperatorThresholdCase const& testCase) {
    return out << testCase.file << " [" << testCase.constants << "] " << testCase.property;
}

class SparseSmgOperatorThresholdTest : public ::testing::TestWithParam<OperatorThresholdCase> {};

TEST_P(SparseSmgOperatorThresholdTest, InitialStateTruthValue) {
    OperatorThresholdCase const& testCase = GetParam();
    auto checked = checkModel(testCase.file, testCase.constants, testCase.property);
    ASSERT_TRUE(checked.result->isExplicitQualitativeCheckResult());
    EXPECT_EQ(testCase.expected, checked.result->asExplicitQualitativeCheckResult<double>().getTruthValuesVector().get(*checked.smg->getInitialStates().begin()));
}

OperatorThresholdCase rewardThreshold(std::string const& property, bool expected) {
    return OperatorThresholdCase{"reward_game.nm", "start=0", property, expected};
}

OperatorThresholdCase lraThreshold(std::string const& property, bool expected) {
    return OperatorThresholdCase{"lra_game.nm", "start=0", property, expected};
}

INSTANTIATE_TEST_SUITE_P(
    RewardThresholds, SparseSmgOperatorThresholdTest,
    ::testing::Values(rewardThreshold("<<P0>> R{\"r\"}>=5.5 [F \"goal\"]", true), rewardThreshold("<<P0>> R{\"r\"}>=6.5 [F \"goal\"]", false),
                      rewardThreshold("<<P0>> R{\"r\"}<=5.5 [F \"goal\"]", true), rewardThreshold("<<P0>> R{\"r\"}<=4.5 [F \"goal\"]", false),
                      rewardThreshold("<<P1>> R{\"r\"}<=6.5 [F \"goal\"]", true), rewardThreshold("<<P1>> R{\"r\"}>=5.5 [F \"goal\"]", false),
                      rewardThreshold("<<P0>> R{\"r\"}>=5.5 [C]", true), rewardThreshold("<<P0>> R{\"r\"}<=4.5 [C]", false),
                      rewardThreshold("<<P0>> R{\"r\"}>=5.5 [C<=1]", true), rewardThreshold("<<P0>> R{\"r\"}<=0.5 [C<=1]", false),
                      lraThreshold("<<P0>> R{\"r\"}>=2.4 [LRA]", true), lraThreshold("<<P0>> R{\"r\"}>=2.6 [LRA]", false),
                      lraThreshold("<<P0>> R{\"r\"}<=1.1 [LRA]", true), lraThreshold("<<P0>> R{\"r\"}<=0.9 [LRA]", false),
                      lraThreshold("<<P0>> LRA>=0.4 [\"s1\"]", true), lraThreshold("<<P0>> LRA>=0.6 [\"s1\"]", false),
                      lraThreshold("<<P0>> LRA<=0.1 [\"s1\"]", true)));

TEST(SparseSmgRewardTest, LongRunAverageProducesScheduler) {
    auto checked = checkModel("lra_game.nm", "start=0", "<<P0>> R{\"r\"}max=? [LRA]", false, false, true, true);
    EXPECT_TRUE(checked.result->hasScheduler());
}

TEST(SparseSmgRewardTest, InfiniteRewardWhenMinimizerCannotForceTarget) {
    auto checked = checkModel("reward_loop.nm", "zeroLoop=1", "<<P0>> R{\"r\"}max=? [F \"goal\"]");
    EXPECT_EQ(std::numeric_limits<double>::infinity(), initialValue(checked));
}

TEST(SparseSmgRewardTest, FiniteRewardWhenMinimizerCanForceTarget) {
    auto checked = checkModel("reward_loop.nm", "zeroLoop=1", "<<P0>> R{\"r\"}min=? [F \"goal\"]");
    EXPECT_NEAR(1.0, initialValue(checked), 1e-6);
}

TEST(SparseSmgRewardTest, ZeroRewardCycleOfMinimizerIsRejected) {
    STORM_SILENT_EXPECT_THROW(checkModel("reward_loop.nm", "zeroLoop=0", "<<P0>> R{\"r\"}min=? [F \"goal\"]"), storm::exceptions::NotImplementedException);
}

TEST(SparseSmgRewardTest, SoundModeHandlesZeroRewardCycleOfMinimizer) {
    auto checked = checkModel("reward_loop.nm", "zeroLoop=0", "<<P0>> R{\"r\"}min=? [F \"goal\"]", true);
    EXPECT_NEAR(1.0, initialValue(checked), 1e-5);
}

TEST(SparseSmgRewardTest, ZeroRewardCycleNeedingBothPlayersIsRejected) {
    STORM_SILENT_EXPECT_THROW(checkModel("mixed_zero_loop.nm", "start=0", "<<P0>> R{\"r\"}min=? [F \"goal\"]"), storm::exceptions::NotImplementedException);
}

TEST(SparseSmgRewardTest, SoundModeHandlesZeroRewardCycleNeedingBothPlayers) {
    for (char const* start : {"start=0", "start=1"}) {
        auto checked = checkModel("mixed_zero_loop.nm", start, "<<P0>> R{\"r\"}min=? [F \"goal\"]", true);
        EXPECT_NEAR(5.0, initialValue(checked), 1e-5);
    }
}

INSTANTIATE_TEST_SUITE_P(
    CumulativeRewardLoop, SparseSmgPropertyTest,
    ::testing::Values(PropertyCase{"reward_loop.nm", "zeroLoop=1", "<<P0>> R{\"r\"}max=? [C<=5]", 5.0, 1e-6, false},
                      PropertyCase{"reward_loop.nm", "zeroLoop=1", "<<P0>> R{\"r\"}min=? [C<=5]", 1.0, 1e-6, false},
                      PropertyCase{"reward_loop.nm", "zeroLoop=0", "<<P0>> R{\"r\"}max=? [C<=5]", 1.0, 1e-6, false},
                      PropertyCase{"reward_loop.nm", "zeroLoop=0", "<<P0>> R{\"r\"}min=? [C<=5]", 0.0, 1e-6, false},
                      PropertyCase{"reward_loop.nm", "zeroLoop=1", "<<P0>> R{\"r\"}max=? [C<=5]", 5.0, 1e-5, true}));

PropertyCase ergodicLraCase(std::string const& property, double expected, bool sound) {
    return PropertyCase{"lra_ergodic.nm", "", property, expected, 1e-4, sound};
}

INSTANTIATE_TEST_SUITE_P(
    LongRunAverageErgodic, SparseSmgPropertyTest,
    ::testing::Values(ergodicLraCase("<<P0>> R{\"r\"}max=? [LRA]", 2.0, false), ergodicLraCase("<<P0>> R{\"r\"}min=? [LRA]", 5.0 / 3.0, false),
                      ergodicLraCase("<<P1>> R{\"r\"}max=? [LRA]", 5.0 / 3.0, false), ergodicLraCase("<<P1>> R{\"r\"}min=? [LRA]", 2.0, false),
                      ergodicLraCase("<<P0>> R{\"r\"}max=? [LRA]", 2.0, true), ergodicLraCase("<<P0>> R{\"r\"}min=? [LRA]", 5.0 / 3.0, true),
                      ergodicLraCase("<<P1>> R{\"r\"}max=? [LRA]", 5.0 / 3.0, true), ergodicLraCase("<<P1>> R{\"r\"}min=? [LRA]", 2.0, true),
                      ergodicLraCase("<<P0>> LRAmax=? [\"s1\"]", 0.5, false), ergodicLraCase("<<P0>> LRAmin=? [\"s1\"]", 1.0 / 3.0, false),
                      ergodicLraCase("<<P0>> LRAmax=? [\"s1\"]", 0.5, true), ergodicLraCase("<<P0>> LRAmin=? [\"s1\"]", 1.0 / 3.0, true)));

TEST(SparseSmgRewardTest, LongRunAverageIterationLimitThrowsInSoundModeOnly) {
    uint64_t thrown = 0;
    for (std::string const direction : {"max", "min"}) {
        std::string const property = "<<P0>> R{\"r\"}" + direction + "=? [LRA]";
        EXPECT_NO_THROW(checkModel("lra_ergodic.nm", "", property, false, false, true, false, 1));
        try {
            checkModel("lra_ergodic.nm", "", property, true, false, true, false, 1);
        } catch (storm::exceptions::PrecisionExceededException const&) {
            ++thrown;
        }
    }
    EXPECT_GE(thrown, 1ul);
}

TEST(SparseSmgChoiceValuesTest, LongRunAverageChoiceValuesAreSuccessorValues) {
    auto checked = checkModel("lra_ergodic.nm", "", "<<P0>> R{\"r\"}max=? [LRA]", false, true);
    auto const& quantitative = checked.result->asExplicitQuantitativeCheckResult<double>();
    ASSERT_TRUE(quantitative.hasChoiceValues());
    ASSERT_EQ(4ul, quantitative.getChoiceValues().size());
    for (double choiceValue : quantitative.getChoiceValues()) {
        EXPECT_NEAR(2.0, choiceValue, 1e-4);
    }
}

TEST(SparseSmgRewardTest, SoundModeKeepsInfiniteValue) {
    auto checked = checkModel("reward_loop.nm", "zeroLoop=1", "<<P0>> R{\"r\"}max=? [F \"goal\"]", true);
    EXPECT_EQ(std::numeric_limits<double>::infinity(), initialValue(checked));
}

TEST(SparseSmgRewardTest, SoundModeConvergesForZeroValueUnderRelativeTermination) {
    auto checked = checkModel("reward_zero_value.nm", "", "<<P0>> R{\"r\"}min=? [F \"goal\"]", true, false, true, false, 200);
    EXPECT_NEAR(0.0, initialValue(checked), 1e-6);
}

TEST(SparseSmgRewardTest, ReachabilityRewardSchedulerAttainsValue) {
    auto checked = checkModel("reward_game.nm", "start=0", "<<P0>> R{\"r\"}min=? [F \"goal\"]", false, true, true, true);
    ASSERT_TRUE(checked.result->hasScheduler());
    auto const& quantitative = checked.result->asExplicitQuantitativeCheckResult<double>();
    uint64_t const initial = *checked.smg->getInitialStates().begin();
    uint64_t const choice = quantitative.getScheduler().getChoice(initial).getDeterministicChoice();
    uint64_t const row = checked.smg->getTransitionMatrix().getRowGroupIndices()[initial] + choice;
    EXPECT_NEAR(5.0, quantitative.getChoiceValues()[row], 1e-6);
}

template<typename ValueType>
uint64_t initialChoiceRow(CheckedModel<ValueType> const& checked) {
    auto const& quantitative = checked.result->template asExplicitQuantitativeCheckResult<ValueType>();
    uint64_t const initial = *checked.smg->getInitialStates().begin();
    return checked.smg->getTransitionMatrix().getRowGroupIndices()[initial] + quantitative.getScheduler().getChoice(initial).getDeterministicChoice();
}

TEST(SparseSmgRewardTest, TotalRewardSchedulerStaysInZeroRewardRegion) {
    for (bool sound : {false, true}) {
        auto checked = checkModel("total_zero_region.nm", "", "<<P0>> R{\"r\"}min=? [C]", sound, true, true, true);
        ASSERT_TRUE(checked.result->hasScheduler());
        EXPECT_NEAR(0.0, initialValue(checked), 1e-6);
        auto const& quantitative = checked.result->asExplicitQuantitativeCheckResult<double>();
        EXPECT_NEAR(0.0, quantitative.getChoiceValues()[initialChoiceRow(checked)], 1e-6);
    }
}

TEST(SparseSmgRewardTest, TotalRewardWithZeroRewardCycleOutsideMinimizerRegionIsRejected) {
    for (bool sound : {false, true}) {
        STORM_SILENT_EXPECT_THROW(checkModel("total_zero_region.nm", "", "<<P0>> R{\"r\"}max=? [C]", sound), storm::exceptions::NotImplementedException);
        STORM_SILENT_EXPECT_THROW(checkModel("total_cooperative_cycle.nm", "", "<<P0>> R{\"r\"}max=? [C]", sound),
                                  storm::exceptions::NotImplementedException);
    }
}

TEST(SparseSmgRewardTest, SoundSchedulerLeavesZeroRewardLoop) {
    auto checked = checkModel("mixed_zero_loop.nm", "start=0", "<<P0>> R{\"r\"}min=? [F \"goal\"]", true, true, true, true);
    ASSERT_TRUE(checked.result->hasScheduler());
    EXPECT_NEAR(5.0, initialValue(checked), 1e-5);
    auto const goal = checked.smg->getStates("goal");
    for (auto const& entry : checked.smg->getTransitionMatrix().getRow(initialChoiceRow(checked))) {
        EXPECT_TRUE(goal.get(entry.getColumn()));
    }
}

TEST(SparseSmgRewardTest, CumulativeRewardSchedulerIsRejected) {
    STORM_SILENT_EXPECT_THROW(checkModel("reward_game.nm", "start=0", "<<P0>> R{\"r\"}min=? [C<=2]", false, false, true, true),
                              storm::exceptions::NotImplementedException);
}

TEST(SparseSmgRewardTest, CumulativeRewardWithStrictZeroBoundIsRejected) {
    STORM_SILENT_EXPECT_THROW(checkModel("reward_game.nm", "start=0", "<<P0>> R{\"r\"}min=? [C<0]"), storm::exceptions::InvalidPropertyException);
}

TEST(SparseSmgRewardTest, CumulativeRewardWithNonIntegerBoundIsRejected) {
    STORM_SILENT_EXPECT_THROW(checkModel("reward_game.nm", "start=0", "<<P0>> R{\"r\"}min=? [C<=2.5]"), storm::exceptions::InvalidPropertyException);
}

template<typename ValueType>
std::vector<double> sortedInitialChoiceValues(CheckedModel<ValueType> const& checked) {
    auto const& quantitative = checked.result->template asExplicitQuantitativeCheckResult<ValueType>();
    auto const& rowGroupIndices = checked.smg->getTransitionMatrix().getRowGroupIndices();
    uint64_t const initial = *checked.smg->getInitialStates().begin();
    std::vector<double> initialChoices(quantitative.getChoiceValues().begin() + rowGroupIndices[initial],
                                       quantitative.getChoiceValues().begin() + rowGroupIndices[initial + 1]);
    std::sort(initialChoices.begin(), initialChoices.end());
    return initialChoices;
}

TEST(SparseSmgChoiceValuesTest, CumulativeRewardChoiceValuesIncludeRewards) {
    auto checked = checkModel("reward_game.nm", "start=0", "<<P0>> R{\"r\"}min=? [C<=2]", false, true);
    ASSERT_TRUE(checked.result->asExplicitQuantitativeCheckResult<double>().hasChoiceValues());
    auto const choices = sortedInitialChoiceValues(checked);
    ASSERT_EQ(2ul, choices.size());
    EXPECT_NEAR(5.0, choices[0], 1e-6);
    EXPECT_NEAR(6.0, choices[1], 1e-6);
}

TEST(SparseSmgChoiceValuesTest, ReachabilityRewardChoiceValuesIncludeRewards) {
    auto checked = checkModel("reward_game.nm", "start=0", "<<P0>> R{\"r\"}min=? [F \"goal\"]", false, true);
    ASSERT_TRUE(checked.result->asExplicitQuantitativeCheckResult<double>().hasChoiceValues());
    auto const choices = sortedInitialChoiceValues(checked);
    ASSERT_EQ(2ul, choices.size());
    EXPECT_NEAR(5.0, choices[0], 1e-6);
    EXPECT_NEAR(6.0, choices[1], 1e-6);
}

TEST(SparseSmgChoiceValuesTest, ReachabilityRewardChoiceValuesThroughSelfLoop) {
    for (bool sound : {false, true}) {
        auto checked = checkModel("reward_loop.nm", "zeroLoop=1", "<<P0>> R{\"r\"}min=? [F \"goal\"]", sound, true);
        ASSERT_TRUE(checked.result->asExplicitQuantitativeCheckResult<double>().hasChoiceValues());
        auto const choices = sortedInitialChoiceValues(checked);
        ASSERT_EQ(2ul, choices.size());
        EXPECT_NEAR(1.0, choices[0], 1e-4);
        EXPECT_NEAR(2.0, choices[1], 1e-4);
    }
}

TEST(SparseSmgChoiceValuesTest, ReachabilityRewardChoiceValuesAreInfiniteTowardsInfiniteStates) {
    for (bool sound : {false, true}) {
        auto checked = checkModel("reward_loop.nm", "zeroLoop=1", "<<P0>> R{\"r\"}max=? [F \"goal\"]", sound, true);
        ASSERT_TRUE(checked.result->asExplicitQuantitativeCheckResult<double>().hasChoiceValues());
        auto const choices = sortedInitialChoiceValues(checked);
        ASSERT_EQ(2ul, choices.size());
        EXPECT_NEAR(1.0, choices[0], 1e-4);
        EXPECT_EQ(std::numeric_limits<double>::infinity(), choices[1]);
    }
}

TEST(SparseSmgChoiceValuesTest, NextUsesOneStepChoiceValues) {
    auto checked = checkModel("next_owner.nm", "start=0", "<<P0>> Pmax=? [X \"goal\"]", false, true);
    auto const& quantitative = checked.result->asExplicitQuantitativeCheckResult<double>();
    ASSERT_TRUE(quantitative.hasChoiceValues());
    auto const& rowGroupIndices = checked.smg->getTransitionMatrix().getRowGroupIndices();
    uint64_t const initial = *checked.smg->getInitialStates().begin();
    std::vector<double> initialChoices(quantitative.getChoiceValues().begin() + rowGroupIndices[initial],
                                       quantitative.getChoiceValues().begin() + rowGroupIndices[initial + 1]);
    std::sort(initialChoices.begin(), initialChoices.end());
    ASSERT_EQ(2ul, initialChoices.size());
    EXPECT_NEAR(0.5, initialChoices[0], 1e-9);
    EXPECT_NEAR(1.0, initialChoices[1], 1e-9);
}

TEST(SparseSmgChoiceValuesTest, BoundedUntilUsesOneStepAheadChoiceValues) {
    auto checked = checkModel("bounded_chain.nm", "start=0", "<<P0>> Pmax=? [F<=2 \"goal\"]", false, true);
    auto const& quantitative = checked.result->asExplicitQuantitativeCheckResult<double>();
    ASSERT_TRUE(quantitative.hasChoiceValues());
    auto const& rowGroupIndices = checked.smg->getTransitionMatrix().getRowGroupIndices();
    uint64_t const initial = *checked.smg->getInitialStates().begin();
    std::vector<double> initialChoices(quantitative.getChoiceValues().begin() + rowGroupIndices[initial],
                                       quantitative.getChoiceValues().begin() + rowGroupIndices[initial + 1]);
    std::sort(initialChoices.begin(), initialChoices.end());
    ASSERT_EQ(2ul, initialChoices.size());
    EXPECT_NEAR(0.0, initialChoices[0], 1e-9);
    EXPECT_NEAR(0.5, initialChoices[1], 1e-9);
}

std::vector<double> initialChoiceValues(CheckedModel<double> const& checked) {
    auto const& quantitative = checked.result->asExplicitQuantitativeCheckResult<double>();
    auto const& rowGroupIndices = checked.smg->getTransitionMatrix().getRowGroupIndices();
    uint64_t const initial = *checked.smg->getInitialStates().begin();
    return std::vector<double>(quantitative.getChoiceValues().begin() + rowGroupIndices[initial],
                               quantitative.getChoiceValues().begin() + rowGroupIndices[initial + 1]);
}

TEST(SparseSmgChoiceValuesTest, BoundedUntilWithZeroBoundMatchesValues) {
    auto psiState = checkModel("bounded_leave.nm", "start=3", "<<P0>> Pmax=? [F<=0 \"goal\"]", false, true);
    EXPECT_NEAR(1.0, initialValue(psiState), 1e-9);
    EXPECT_EQ(std::vector<double>({1.0}), initialChoiceValues(psiState));

    auto otherState = checkModel("bounded_leave.nm", "start=0", "<<P0>> Pmax=? [F<=0 \"goal\"]", false, true);
    EXPECT_NEAR(0.0, initialValue(otherState), 1e-9);
    EXPECT_EQ(std::vector<double>({0.0, 0.0}), initialChoiceValues(otherState));
}

TEST(SparseSmgChoiceValuesTest, BoundedUntilPsiStateChoiceValuesMatchValue) {
    auto checked = checkModel("bounded_leave.nm", "start=3", "<<P0>> Pmax=? [F<=2 \"goal\"]", false, true);
    EXPECT_NEAR(1.0, initialValue(checked), 1e-9);
    EXPECT_EQ(std::vector<double>({1.0}), initialChoiceValues(checked));
}

TEST(SparseSmgChoiceValuesTest, BoundedUntilNonPhiStateChoiceValuesMatchValue) {
    auto checked = checkModel("bounded_leave.nm", "start=1", "<<P0>> Pmax=? [\"phi\" U<=2 \"goal\"]", false, true);
    EXPECT_NEAR(0.0, initialValue(checked), 1e-9);
    EXPECT_EQ(std::vector<double>({0.0}), initialChoiceValues(checked));
}

PropertyCase psiOutsidePhiCase(std::string const& property, double expected, bool forceSoundness) {
    return PropertyCase{"psi_outside_phi.nm", "", property, expected, 1e-5, forceSoundness};
}

INSTANTIATE_TEST_SUITE_P(
    MinimizingCoalitionPsiOutsidePhi, SparseSmgPropertyTest,
    ::testing::Values(psiOutsidePhiCase("<<P0>> Pmin=? [\"phi\" U \"goal\"]", 0.25, false), psiOutsidePhiCase("<<P0>> Pmin=? [\"phi\" U \"goal\"]", 0.25, true),
                      psiOutsidePhiCase("<<P1>> Pmin=? [\"phi\" U \"goal\"]", 1.0 / 3.0, false),
                      psiOutsidePhiCase("<<P1>> Pmin=? [\"phi\" U \"goal\"]", 1.0 / 3.0, true),
                      psiOutsidePhiCase("<<P0>> Pmax=? [\"phi\" U \"goal\"]", 1.0 / 3.0, true),
                      psiOutsidePhiCase("<<P1>> Pmax=? [\"phi\" U \"goal\"]", 0.25, true)));

PropertyCase globallyCase(std::string const& property, double expected, bool forceSoundness) {
    return PropertyCase{"globally_game.nm", "", property, expected, 1e-5, forceSoundness};
}

INSTANTIATE_TEST_SUITE_P(Globally, SparseSmgPropertyTest,
                         ::testing::Values(globallyCase("<<P0>> Pmax=? [G \"safe\"]", 0.5, false), globallyCase("<<P0>> Pmax=? [G \"safe\"]", 0.5, true),
                                           globallyCase("<<P0>> Pmin=? [G \"safe\"]", 0.375, false), globallyCase("<<P0>> Pmin=? [G \"safe\"]", 0.375, true),
                                           globallyCase("<<P1>> Pmax=? [G \"safe\"]", 0.375, false), globallyCase("<<P1>> Pmax=? [G \"safe\"]", 0.375, true),
                                           globallyCase("<<P1>> Pmin=? [G \"safe\"]", 0.5, false), globallyCase("<<P1>> Pmin=? [G \"safe\"]", 0.5, true)));

struct GloballySchedulerCase {
    std::string property;
    bool schedulerPicksLargestChoiceValue;
};

class SparseSmgGloballySchedulerTest : public ::testing::TestWithParam<GloballySchedulerCase> {};

TEST_P(SparseSmgGloballySchedulerTest, InitialStateChoiceIsBestForItsOwner) {
    auto checked = checkModel("globally_game.nm", "", GetParam().property, false, true, true, true);
    auto const& quantitative = checked.result->asExplicitQuantitativeCheckResult<double>();
    ASSERT_TRUE(quantitative.hasScheduler());
    ASSERT_TRUE(quantitative.hasChoiceValues());
    std::vector<double> choices = initialChoiceValues(checked);
    ASSERT_EQ(2ul, choices.size());
    uint64_t const initial = *checked.smg->getInitialStates().begin();
    uint64_t const chosen = quantitative.getScheduler().getChoice(initial).getDeterministicChoice();
    uint64_t const expected = (choices[0] < choices[1]) == GetParam().schedulerPicksLargestChoiceValue ? 1 : 0;
    EXPECT_NE(choices[0], choices[1]);
    EXPECT_EQ(expected, chosen);
}

INSTANTIATE_TEST_SUITE_P(Globally, SparseSmgGloballySchedulerTest,
                         ::testing::Values(GloballySchedulerCase{"<<P0>> Pmax=? [G \"safe\"]", true}, GloballySchedulerCase{"<<P0>> Pmin=? [G \"safe\"]", false},
                                           GloballySchedulerCase{"<<P1>> Pmax=? [G \"safe\"]", false},
                                           GloballySchedulerCase{"<<P1>> Pmin=? [G \"safe\"]", true}));

TEST(SparseSmgSlowConvergenceTest, SoundModeOnSlowChain) {
    auto checked = checkModel("slow_chain.nm", "", "<<P0>> Pmax=? [F \"goal\"]", true);
    EXPECT_NEAR(1.0, initialValue(checked), 1e-5);
}

struct ThresholdCase {
    std::string property;
    bool expected;
    bool forceSoundness;
};

class SparseSmgGloballyThresholdTest : public ::testing::TestWithParam<ThresholdCase> {};

TEST_P(SparseSmgGloballyThresholdTest, InitialStateTruthValue) {
    auto checked = checkModel("globally_game.nm", "", GetParam().property, GetParam().forceSoundness);
    ASSERT_TRUE(checked.result->isExplicitQualitativeCheckResult());
    EXPECT_EQ(GetParam().expected, checked.result->asExplicitQualitativeCheckResult<double>().getTruthValuesVector().get(*checked.smg->getInitialStates().begin()));
}

std::vector<ThresholdCase> thresholdCases() {
    std::vector<ThresholdCase> cases;
    for (bool sound : {false, true}) {
        cases.push_back({"<<P0>> P>=0.5 [G \"safe\"]", true, sound});
        cases.push_back({"<<P0>> P>0.5 [G \"safe\"]", false, sound});
        cases.push_back({"<<P0>> P<=0.375 [G \"safe\"]", true, sound});
        cases.push_back({"<<P0>> P<0.375 [G \"safe\"]", false, sound});
        cases.push_back({"<<P1>> P>=0.375 [G \"safe\"]", true, sound});
        cases.push_back({"<<P1>> P>0.375 [G \"safe\"]", false, sound});
        cases.push_back({"<<P1>> P<=0.5 [G \"safe\"]", true, sound});
        cases.push_back({"<<P1>> P<0.5 [G \"safe\"]", false, sound});
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Globally, SparseSmgGloballyThresholdTest, ::testing::ValuesIn(thresholdCases()));

INSTANTIATE_TEST_SUITE_P(
    CoalitionRewards, SparseSmgPropertyTest,
    ::testing::Values(rewardCase("<<P0,P1>> R{\"r\"}max=? [F \"goal\"]", 0, 6.0), rewardCase("<<P0,P1>> R{\"r\"}min=? [F \"goal\"]", 0, 2.0),
                      rewardCase("<<P0,P1>> R{\"r\"}max=? [F \"goal\"]", 1, 4.0), rewardCase("<<P0,P1>> R{\"r\"}min=? [F \"goal\"]", 1, 1.0),
                      rewardCase("<<P0,P1>> R{\"r\"}max=? [C]", 0, 6.0), rewardCase("<<P0,P1>> R{\"r\"}min=? [C]", 0, 2.0),
                      rewardCase("<<P0,P1>> R{\"r\"}max=? [C<=2]", 0, 6.0), rewardCase("<<P0,P1>> R{\"r\"}min=? [C<=2]", 0, 2.0),
                      rewardCase("<<0>> R{\"r\"}max=? [F \"goal\"]", 0, 6.0), rewardCase("<<0>> R{\"r\"}min=? [F \"goal\"]", 0, 5.0),
                      rewardCase("<<1>> R{\"r\"}max=? [F \"goal\"]", 0, 5.0), rewardCase("<<1>> R{\"r\"}min=? [F \"goal\"]", 0, 6.0),
                      soundRewardCase("<<P0,P1>> R{\"r\"}max=? [F \"goal\"]", 0, 6.0), soundRewardCase("<<P0,P1>> R{\"r\"}min=? [F \"goal\"]", 0, 2.0),
                      soundRewardCase("<<P0,P1>> R{\"r\"}max=? [C]", 0, 6.0), soundRewardCase("<<P0,P1>> R{\"r\"}min=? [C]", 0, 2.0),
                      soundRewardCase("<<P1>> R{\"r\"}max=? [F \"goal\"]", 1, 4.0), soundRewardCase("<<P1>> R{\"r\"}min=? [F \"goal\"]", 1, 1.0)));

INSTANTIATE_TEST_SUITE_P(
    SoundStepBoundedRewards, SparseSmgPropertyTest,
    ::testing::Values(soundRewardCase("<<P0>> R{\"r\"}min=? [C<=1]", 0, 1.0), soundRewardCase("<<P0>> R{\"r\"}max=? [C<=1]", 0, 6.0),
                      soundRewardCase("<<P0>> R{\"r\"}min=? [C<=2]", 0, 5.0), soundRewardCase("<<P0>> R{\"r\"}max=? [C<=2]", 0, 6.0),
                      soundRewardCase("<<P0>> R{\"r\"}min=? [C<=1]", 1, 4.0), soundRewardCase("<<P0>> R{\"r\"}max=? [C<=1]", 1, 1.0),
                      soundRewardCase("<<P0>> R{\"r\"}min=? [C<=0]", 0, 0.0)));

INSTANTIATE_TEST_SUITE_P(
    CoalitionLongRunAverage, SparseSmgPropertyTest,
    ::testing::Values(lraCase("<<P0,P1>> R{\"r\"}max=? [LRA]", 0, 3.0, false), lraCase("<<P0,P1>> R{\"r\"}min=? [LRA]", 0, 1.0, false),
                      lraCase("<<P0,P1>> R{\"r\"}max=? [LRA]", 1, 3.0, false), lraCase("<<P0,P1>> R{\"r\"}min=? [LRA]", 1, 1.0, false),
                      lraCase("<<P0,P1>> R{\"r\"}max=? [LRA]", 0, 3.0, true), lraCase("<<P0,P1>> R{\"r\"}min=? [LRA]", 0, 1.0, true),
                      lraCase("<<P0,P1>> LRAmax=? [\"s1\"]", 0, 1.0, false), lraCase("<<P0,P1>> LRAmin=? [\"s1\"]", 0, 0.0, false),
                      lraCase("<<P1>> LRAmax=? [\"s1\"]", 0, 0.0, false), lraCase("<<P1>> LRAmin=? [\"s1\"]", 0, 0.5, false)));

INSTANTIATE_TEST_SUITE_P(
    CoalitionThresholds, SparseSmgOperatorThresholdTest,
    ::testing::Values(rewardThreshold("<<P0,P1>> R{\"r\"}>=5.5 [F \"goal\"]", true), rewardThreshold("<<P0,P1>> R{\"r\"}>=6.5 [F \"goal\"]", false),
                      rewardThreshold("<<P0,P1>> R{\"r\"}<=2.5 [F \"goal\"]", true), rewardThreshold("<<P0,P1>> R{\"r\"}<=1.5 [F \"goal\"]", false),
                      rewardThreshold("<<P0>> R{\"r\"}<=2.5 [F \"goal\"]", false), rewardThreshold("<<P0>> R{\"r\"}<=5.5 [F \"goal\"]", true),
                      rewardThreshold("<<P1>> R{\"r\"}>=5.5 [F \"goal\"]", false), rewardThreshold("<<P1>> R{\"r\"}>=4.5 [F \"goal\"]", true),
                      rewardThreshold("<<P1>> R{\"r\"}<=2.5 [F \"goal\"]", false), rewardThreshold("<<P1>> R{\"r\"}<=6.5 [F \"goal\"]", true),
                      lraThreshold("<<P0,P1>> R{\"r\"}>=2.9 [LRA]", true), lraThreshold("<<P0,P1>> R{\"r\"}>=3.1 [LRA]", false),
                      lraThreshold("<<P0,P1>> R{\"r\"}<=1.1 [LRA]", true), lraThreshold("<<P0,P1>> R{\"r\"}<=0.9 [LRA]", false),
                      lraThreshold("<<P0,P1>> LRA>=0.9 [\"s1\"]", true), lraThreshold("<<P1>> LRA>=0.1 [\"s1\"]", false)));

PropertyCase trCase(std::string const& property, uint64_t start, double expected) {
    return PropertyCase{"tr_infinity_games.nm", "start=" + std::to_string(start), property, expected, 1e-4, true};
}

INSTANTIATE_TEST_SUITE_P(
    SoundReachabilityRewardGames, SparseSmgPropertyTest,
    ::testing::Values(trCase("<<P0>> R{\"r\"}max=? [F \"goal\"]", 0, 5.0), trCase("<<P1>> R{\"r\"}min=? [F \"goal\"]", 0, 5.0),
                      trCase("<<P0>> R{\"r\"}max=? [F \"goal\"]", 1, 7.0), trCase("<<P1>> R{\"r\"}min=? [F \"goal\"]", 1, 7.0),
                      trCase("<<P0>> R{\"r\"}max=? [F \"goal\"]", 4, 10.0), trCase("<<P0>> R{\"r\"}min=? [F \"goal\"]", 4, 10.0),
                      trCase("<<P0>> R{\"r\"}max=? [F \"goal\"]", 5, 10.0), trCase("<<P0>> R{\"r\"}min=? [F \"goal\"]", 5, 4.0),
                      trCase("<<P1>> R{\"r\"}min=? [F \"goal\"]", 4, 10.0), trCase("<<P1>> R{\"r\"}max=? [F \"goal\"]", 5, 4.0),
                      PropertyCase{"long_chain_reward.nm", "N=1100", "<<P0>> R{\"r\"}max=? [F \"goal\"]", 2200.0, 1e-2, true},
                      PropertyCase{"long_chain_reward.nm", "N=1100", "<<P0>> R{\"r\"}min=? [F \"goal\"]", 2200.0, 1e-2, true},
                      PropertyCase{"long_chain_choice.nm", "N=1000", "<<P0,P1>> R{\"r\"}max=? [F \"goal\"]", 2000.0, 1e-2, true},
                      PropertyCase{"long_chain_choice.nm", "N=1000", "<<P0,P1>> R{\"r\"}min=? [F \"goal\"]", 1250.0, 1e-2, true},
                      PropertyCase{"long_chain_choice.nm", "N=1000", "<<P0>> R{\"r\"}max=? [F \"goal\"]", 1437.5, 1e-2, true},
                      PropertyCase{"long_chain_choice.nm", "N=1000", "<<P1>> R{\"r\"}max=? [F \"goal\"]", 1812.5, 1e-2, true}));

class SparseSmgInfiniteRewardTest : public ::testing::TestWithParam<PropertyCase> {};

TEST_P(SparseSmgInfiniteRewardTest, MinimizerCannotForceTarget) {
    auto checked = checkModel(GetParam().file, GetParam().constants, GetParam().property, true);
    EXPECT_EQ(std::numeric_limits<double>::infinity(), initialValue(checked));
}

INSTANTIATE_TEST_SUITE_P(
    SoundInfiniteRewardGames, SparseSmgInfiniteRewardTest,
    ::testing::Values(PropertyCase{"tr_infinity_games.nm", "start=0", "<<P0>> R{\"r\"}min=? [F \"goal\"]", 0, 0, true},
                      PropertyCase{"tr_infinity_games.nm", "start=0", "<<P1>> R{\"r\"}max=? [F \"goal\"]", 0, 0, true},
                      PropertyCase{"tr_infinity_games.nm", "start=1", "<<P0>> R{\"r\"}min=? [F \"goal\"]", 0, 0, true},
                      PropertyCase{"tr_infinity_games.nm", "start=1", "<<P1>> R{\"r\"}max=? [F \"goal\"]", 0, 0, true}));

}  // namespace
