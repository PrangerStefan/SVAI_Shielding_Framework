#include "storm/modelchecker/rpatl/SparseSmgRpatlModelChecker.h"

#include <algorithm>
#include <memory>
#include <vector>

#include "storm/adapters/RationalNumberAdapter.h"
#include "storm/environment/modelchecker/ModelCheckerEnvironment.h"
#include "storm/exceptions/InvalidArgumentException.h"
#include "storm/exceptions/InvalidOperationException.h"
#include "storm/exceptions/InvalidPropertyException.h"
#include "storm/exceptions/NotImplementedException.h"
#include "storm/logic/FragmentSpecification.h"
#include "storm/logic/PlayerCoalition.h"
#include "storm/modelchecker/helper/utility/SetInformationFromCheckTask.h"
#include "storm/modelchecker/results/ExplicitQualitativeCheckResult.h"
#include "storm/modelchecker/results/ExplicitQuantitativeCheckResult.h"
#include "storm/modelchecker/rpatl/helper/SparseSmgRpatlHelper.h"
#include "storm/models/sparse/StandardRewardModel.h"
#include "storm/solver/multiplier/Multiplier.h"
#include "storm/storage/BitVector.h"
#include "storm/utility/FilteredRewardModel.h"
#include "storm/utility/macros.h"
#include "storm/environment/solver/SolverEnvironment.h"

namespace storm {
namespace modelchecker {

template<typename SparseSmgModelType>
SparseSmgRpatlModelChecker<SparseSmgModelType>::SparseSmgRpatlModelChecker(SparseSmgModelType const& model)
    : SparsePropositionalModelChecker<SparseSmgModelType>(model) {}

template<typename SparseSmgModelType>
bool SparseSmgRpatlModelChecker<SparseSmgModelType>::canHandleStatic(CheckTask<storm::logic::Formula, ValueType> const& checkTask,
                                                                     bool* requiresSingleInitialState) {
    storm::logic::Formula const& formula = checkTask.getFormula();
    return formula.isInFragment(storm::logic::rpatl());
}

template<typename SparseSmgModelType>
bool SparseSmgRpatlModelChecker<SparseSmgModelType>::canHandle(CheckTask<storm::logic::Formula, ValueType> const& checkTask) const {
    bool requiresSingleInitialState = false;
    if (canHandleStatic(checkTask, &requiresSingleInitialState)) {
        return !requiresSingleInitialState || this->getModel().getInitialStates().getNumberOfSetBits() == 1;
    }
    return false;
}

template<typename SparseSmgModelType>
std::unique_ptr<CheckResult> SparseSmgRpatlModelChecker<SparseSmgModelType>::checkGameFormula(
    Environment const& env, CheckTask<storm::logic::GameFormula, ValueType> const& checkTask) {
    Environment solverEnv = env;
    storm::logic::GameFormula const& gameFormula = checkTask.getFormula();
    storm::logic::Formula const& subFormula = gameFormula.getSubformula();

    statesOfCoalition = this->getModel().computeStatesOfCoalition(gameFormula.getCoalition());
    STORM_LOG_INFO("Found " << statesOfCoalition.getNumberOfSetBits() << " states in coalition.");

    auto coalitionTask = [&](auto const& operatorFormula) {
        auto task = checkTask.substituteFormula(operatorFormula);
        if (operatorFormula.hasBound() && !operatorFormula.hasOptimalityType()) {
            task.setOptimizationDirection(storm::solver::invert(task.getOptimizationDirection()));
        }
        return task;
    };

    if (subFormula.isRewardOperatorFormula()) {
        return this->checkRewardOperatorFormula(solverEnv, coalitionTask(subFormula.asRewardOperatorFormula()));
    } else if (subFormula.isLongRunAverageOperatorFormula()) {
        return this->checkLongRunAverageOperatorFormula(solverEnv, coalitionTask(subFormula.asLongRunAverageOperatorFormula()));
    } else if (subFormula.isProbabilityOperatorFormula()) {
        return this->checkProbabilityOperatorFormula(solverEnv, coalitionTask(subFormula.asProbabilityOperatorFormula()));
    }
    STORM_LOG_THROW(false, storm::exceptions::NotImplementedException, "Cannot check this property (yet).");
}

template<typename ModelType>
std::unique_ptr<CheckResult> SparseSmgRpatlModelChecker<ModelType>::computeProbabilities(Environment const& env,
                                                                                          CheckTask<storm::logic::Formula, ValueType> const& checkTask) {
    storm::logic::Formula const& formula = checkTask.getFormula();
    if (formula.isReachabilityProbabilityFormula()) {
        return this->computeReachabilityProbabilities(env, checkTask.substituteFormula(formula.asReachabilityProbabilityFormula()));
    } else if (formula.isUntilFormula()) {
        return this->computeUntilProbabilities(env, checkTask.substituteFormula(formula.asUntilFormula()));
    } else if (formula.isGloballyFormula()) {
        return this->computeGloballyProbabilities(env, checkTask.substituteFormula(formula.asGloballyFormula()));
    } else if (formula.isNextFormula()) {
        return this->computeNextProbabilities(env, checkTask.substituteFormula(formula.asNextFormula()));
    } else if (formula.isBoundedUntilFormula()) {
        return this->computeBoundedUntilProbabilities(env, checkTask.substituteFormula(formula.asBoundedUntilFormula()));
    }
    STORM_LOG_THROW(false, storm::exceptions::InvalidArgumentException, "The given formula '" << formula << "' is invalid.");
}

namespace {

template<typename FormulaType, typename ValueType>
void requireOptimizationDirection(CheckTask<FormulaType, ValueType> const& checkTask) {
    STORM_LOG_THROW(checkTask.isOptimizationDirectionSet(), storm::exceptions::InvalidPropertyException,
                    "Formula needs to specify whether minimal or maximal values are to be computed on nondeterministic model.");
}

template<typename ValueType>
std::unique_ptr<CheckResult> createRewardResult(Environment const& env, helper::SMGSparseModelCheckingHelperReturnType<ValueType>&& ret,
                                                bool produceScheduler) {
    std::unique_ptr<CheckResult> result(new ExplicitQuantitativeCheckResult<ValueType>(std::move(ret.values)));
    if (env.modelchecker().getProduceChoiceValues()) {
        result->asExplicitQuantitativeCheckResult<ValueType>().setChoiceValues(std::move(ret.choiceValues));
    }
    if (produceScheduler && ret.scheduler) {
        result->asExplicitQuantitativeCheckResult<ValueType>().setScheduler(std::move(ret.scheduler));
    }
    return result;
}

}  // namespace

template<typename ModelType>
std::unique_ptr<CheckResult> SparseSmgRpatlModelChecker<ModelType>::computeReachabilityRewards(
    Environment const& env, CheckTask<storm::logic::EventuallyFormula, ValueType> const& checkTask) {
    storm::logic::EventuallyFormula const& eventuallyFormula = checkTask.getFormula();
    requireOptimizationDirection(checkTask);
    std::unique_ptr<CheckResult> subResultPointer = this->check(env, eventuallyFormula.getSubformula());
    ExplicitQualitativeCheckResult<ValueType> const& subResult = subResultPointer->template asExplicitQualitativeCheckResult<ValueType>();
    auto rewardModel = storm::utility::createFilteredRewardModel(this->getModel(), checkTask);
    auto ret = storm::modelchecker::helper::SparseSmgRpatlHelper<ValueType>::computeReachabilityRewards(
        env, storm::solver::SolveGoal<ValueType>(this->getModel(), checkTask), this->getModel().getTransitionMatrix(), rewardModel.get(),
        subResult.getTruthValuesVector(), statesOfCoalition,
        checkTask.isProduceSchedulersSet());
    return createRewardResult<ValueType>(env, std::move(ret), checkTask.isProduceSchedulersSet());
}

template<typename ModelType>
std::unique_ptr<CheckResult> SparseSmgRpatlModelChecker<ModelType>::computeTotalRewards(Environment const& env,
                                                                                         CheckTask<storm::logic::TotalRewardFormula, ValueType> const& checkTask) {
    requireOptimizationDirection(checkTask);
    auto rewardModel = storm::utility::createFilteredRewardModel(this->getModel(), checkTask);
    auto ret = storm::modelchecker::helper::SparseSmgRpatlHelper<ValueType>::computeTotalRewards(
        env, storm::solver::SolveGoal<ValueType>(this->getModel(), checkTask), this->getModel().getTransitionMatrix(), rewardModel.get(), statesOfCoalition,
        checkTask.isProduceSchedulersSet());
    return createRewardResult<ValueType>(env, std::move(ret), checkTask.isProduceSchedulersSet());
}

template<typename ModelType>
std::unique_ptr<CheckResult> SparseSmgRpatlModelChecker<ModelType>::computeCumulativeRewards(
    Environment const& env, CheckTask<storm::logic::CumulativeRewardFormula, ValueType> const& checkTask) {
    storm::logic::CumulativeRewardFormula const& rewardPathFormula = checkTask.getFormula();
    requireOptimizationDirection(checkTask);
    STORM_LOG_THROW(!rewardPathFormula.isMultiDimensional() && !rewardPathFormula.getTimeBoundReference().isRewardBound(),
                    storm::exceptions::NotImplementedException, "Only step-bounded cumulative reward formulas with a single bound are supported on SMGs.");
    STORM_LOG_THROW(rewardPathFormula.hasIntegerBound(), storm::exceptions::InvalidPropertyException, "Formula needs to have a discrete time bound.");
    auto rewardModel = storm::utility::createFilteredRewardModel(this->getModel(), checkTask);
    auto ret = storm::modelchecker::helper::SparseSmgRpatlHelper<ValueType>::computeCumulativeRewards(
        env, storm::solver::SolveGoal<ValueType>(this->getModel(), checkTask), this->getModel().getTransitionMatrix(), rewardModel.get(), statesOfCoalition,
        rewardPathFormula.getNonStrictBound<uint64_t>(), checkTask.isProduceSchedulersSet());
    return createRewardResult<ValueType>(env, std::move(ret), checkTask.isProduceSchedulersSet());
}

// Helper: compute per-action choice values from converged state values using the full transition matrix.
template<typename ModelType>
void SparseSmgRpatlModelChecker<ModelType>::computeAndSetChoiceValues(Environment const& env, std::unique_ptr<CheckResult>& result) const {
    auto const& stateValues = result->asExplicitQuantitativeCheckResult<ValueType>().getValueVector();
    auto multiplier = storm::solver::MultiplierFactory<ValueType>().create(env, this->getModel().getTransitionMatrix());
    std::vector<ValueType> choiceValues(this->getModel().getTransitionMatrix().getRowCount(), storm::utility::zero<ValueType>());
    multiplier->multiply(env, stateValues, nullptr, choiceValues);
    result->asExplicitQuantitativeCheckResult<ValueType>().setChoiceValues(std::move(choiceValues));
}

template<typename ModelType>
std::unique_ptr<CheckResult> SparseSmgRpatlModelChecker<ModelType>::computeUntilProbabilities(
    Environment const& env, CheckTask<storm::logic::UntilFormula, ValueType> const& checkTask) {
    storm::logic::UntilFormula const& pathFormula = checkTask.getFormula();
    requireOptimizationDirection(checkTask);
    std::unique_ptr<CheckResult> leftResultPointer = this->check(env, pathFormula.getLeftSubformula());
    std::unique_ptr<CheckResult> rightResultPointer = this->check(env, pathFormula.getRightSubformula());
    ExplicitQualitativeCheckResult<ValueType> const&leftResult = leftResultPointer->template asExplicitQualitativeCheckResult<ValueType>();
    ExplicitQualitativeCheckResult<ValueType> const&rightResult = rightResultPointer->template asExplicitQualitativeCheckResult<ValueType>();

    if (env.solver().isForceSoundness()) {
        auto ret = storm::modelchecker::helper::SparseSmgRpatlHelper<ValueType>::computeUntilProbabilitiesSound(
            env, storm::solver::SolveGoal<ValueType>(this->getModel(), checkTask), this->getModel().getTransitionMatrix(),
            this->getModel().getBackwardTransitions(), leftResult.getTruthValuesVector(), rightResult.getTruthValuesVector(), checkTask.isQualitativeSet(),
            statesOfCoalition, checkTask.isProduceSchedulersSet(), checkTask.getHint());
        std::unique_ptr<CheckResult> result(new ExplicitQuantitativeCheckResult<ValueType>(std::move(ret.values)));
        if (checkTask.isProduceSchedulersSet() && ret.scheduler) {
            result->asExplicitQuantitativeCheckResult<ValueType>().setScheduler(std::move(ret.scheduler));
        }
        if (env.modelchecker().getProduceChoiceValues()) {
            computeAndSetChoiceValues(env, result);
        }
        return result;
    }

    auto ret = storm::modelchecker::helper::SparseSmgRpatlHelper<ValueType>::computeUntilProbabilities(
        env, storm::solver::SolveGoal<ValueType>(this->getModel(), checkTask), this->getModel().getTransitionMatrix(),
        this->getModel().getBackwardTransitions(), leftResult.getTruthValuesVector(), rightResult.getTruthValuesVector(), checkTask.isQualitativeSet(),
        statesOfCoalition, checkTask.isProduceSchedulersSet(), checkTask.getHint());
    std::unique_ptr<CheckResult> result(new ExplicitQuantitativeCheckResult<ValueType>(std::move(ret.values)));
    if (checkTask.isProduceSchedulersSet() && ret.scheduler) {
        result->asExplicitQuantitativeCheckResult<ValueType>().setScheduler(std::move(ret.scheduler));
    }
    if (env.modelchecker().getProduceChoiceValues()) {
        computeAndSetChoiceValues(env, result);
    }
    return result;
}

template<typename ModelType>
std::unique_ptr<CheckResult> SparseSmgRpatlModelChecker<ModelType>::computeGloballyProbabilities(
    Environment const& env, CheckTask<storm::logic::GloballyFormula, ValueType> const& checkTask) {
    storm::logic::GloballyFormula const& pathFormula = checkTask.getFormula();
    std::unique_ptr<CheckResult> subResultPointer = this->check(env, pathFormula.getSubformula());
    ExplicitQualitativeCheckResult<ValueType> const&subResult = subResultPointer->template asExplicitQualitativeCheckResult<ValueType>();

    auto ret = storm::modelchecker::helper::SparseSmgRpatlHelper<ValueType>::computeGloballyProbabilities(
        env, storm::solver::SolveGoal<ValueType>(this->getModel(), checkTask), this->getModel().getTransitionMatrix(),
        this->getModel().getBackwardTransitions(), subResult.getTruthValuesVector(), checkTask.isQualitativeSet(), statesOfCoalition,
        checkTask.isProduceSchedulersSet(), checkTask.getHint());
    std::unique_ptr<CheckResult> result(new ExplicitQuantitativeCheckResult<ValueType>(std::move(ret.values)));
    if (checkTask.isProduceSchedulersSet() && ret.scheduler) {
        result->asExplicitQuantitativeCheckResult<ValueType>().setScheduler(std::move(ret.scheduler));
    }
    if (env.modelchecker().getProduceChoiceValues()) {
        computeAndSetChoiceValues(env, result);
    }
    return result;
}

template<typename ModelType>
std::unique_ptr<CheckResult> SparseSmgRpatlModelChecker<ModelType>::computeNextProbabilities(
    Environment const& env, CheckTask<storm::logic::NextFormula, ValueType> const& checkTask) {
    storm::logic::NextFormula const& pathFormula = checkTask.getFormula();
    requireOptimizationDirection(checkTask);
    std::unique_ptr<CheckResult> subResultPointer = this->check(env, pathFormula.getSubformula());
    ExplicitQualitativeCheckResult<ValueType> const&subResult = subResultPointer->template asExplicitQualitativeCheckResult<ValueType>();

    auto ret = storm::modelchecker::helper::SparseSmgRpatlHelper<ValueType>::computeNextProbabilities(
        env, storm::solver::SolveGoal<ValueType>(this->getModel(), checkTask), this->getModel().getTransitionMatrix(),
        this->getModel().getBackwardTransitions(), subResult.getTruthValuesVector(), checkTask.isQualitativeSet(), statesOfCoalition,
        checkTask.isProduceSchedulersSet(), checkTask.getHint());
    std::unique_ptr<CheckResult> result(new ExplicitQuantitativeCheckResult<ValueType>(std::move(ret.values)));
    if (env.modelchecker().getProduceChoiceValues()) {
        result->asExplicitQuantitativeCheckResult<ValueType>().setChoiceValues(std::move(ret.choiceValues));
    }
    return result;
}

template<typename ModelType>
std::unique_ptr<CheckResult> SparseSmgRpatlModelChecker<ModelType>::computeBoundedUntilProbabilities(
    Environment const& env, CheckTask<storm::logic::BoundedUntilFormula, ValueType> const& checkTask) {
    storm::logic::BoundedUntilFormula const& pathFormula = checkTask.getFormula();
    requireOptimizationDirection(checkTask);
    STORM_LOG_THROW(pathFormula.hasUpperBound(), storm::exceptions::InvalidPropertyException, "Formula needs to have (a single) upper step bound.");
    STORM_LOG_THROW(pathFormula.hasIntegerLowerBound(), storm::exceptions::InvalidPropertyException, "Formula lower step bound must be discrete.");
    STORM_LOG_THROW(pathFormula.hasIntegerUpperBound(), storm::exceptions::InvalidPropertyException, "Formula upper step bound must be discrete.");

    std::unique_ptr<CheckResult> leftResultPointer = this->check(env, pathFormula.getLeftSubformula());
    std::unique_ptr<CheckResult> rightResultPointer = this->check(env, pathFormula.getRightSubformula());
    ExplicitQualitativeCheckResult<ValueType> const&leftResult = leftResultPointer->template asExplicitQualitativeCheckResult<ValueType>();
    ExplicitQualitativeCheckResult<ValueType> const&rightResult = rightResultPointer->template asExplicitQualitativeCheckResult<ValueType>();

    auto ret = storm::modelchecker::helper::SparseSmgRpatlHelper<ValueType>::computeBoundedUntilProbabilities(
        env, storm::solver::SolveGoal<ValueType>(this->getModel(), checkTask), this->getModel().getTransitionMatrix(),
        this->getModel().getBackwardTransitions(), leftResult.getTruthValuesVector(), rightResult.getTruthValuesVector(), checkTask.isQualitativeSet(),
        statesOfCoalition, checkTask.isProduceSchedulersSet(), checkTask.getHint(), pathFormula.getNonStrictLowerBound<uint64_t>(),
        pathFormula.getNonStrictUpperBound<uint64_t>());
    std::unique_ptr<CheckResult> result(new ExplicitQuantitativeCheckResult<ValueType>(std::move(ret.values)));
    if (env.modelchecker().getProduceChoiceValues()) {
        result->asExplicitQuantitativeCheckResult<ValueType>().setChoiceValues(std::move(ret.choiceValues));
    }
    return result;
}

template<typename SparseSmgModelType>
std::unique_ptr<CheckResult> SparseSmgRpatlModelChecker<SparseSmgModelType>::computeLongRunAverageProbabilities(
    Environment const& env, CheckTask<storm::logic::StateFormula, ValueType> const& checkTask) {
    requireOptimizationDirection(checkTask);
    std::unique_ptr<CheckResult> subResultPointer = this->check(env, checkTask.getFormula());
    ExplicitQualitativeCheckResult<ValueType> const& subResult = subResultPointer->template asExplicitQualitativeCheckResult<ValueType>();
    auto ret = storm::modelchecker::helper::SparseSmgRpatlHelper<ValueType>::computeLongRunAverageProbabilities(
        env, storm::solver::SolveGoal<ValueType>(this->getModel(), checkTask), this->getModel().getTransitionMatrix(), subResult.getTruthValuesVector(),
        statesOfCoalition, checkTask.isProduceSchedulersSet());
    return createRewardResult<ValueType>(env, std::move(ret), checkTask.isProduceSchedulersSet());
}

template<typename SparseSmgModelType>
std::unique_ptr<CheckResult> SparseSmgRpatlModelChecker<SparseSmgModelType>::computeLongRunAverageRewards(
    Environment const& env, CheckTask<storm::logic::LongRunAverageRewardFormula, ValueType> const& checkTask) {
    requireOptimizationDirection(checkTask);
    auto rewardModel = storm::utility::createFilteredRewardModel(this->getModel(), checkTask);
    auto ret = storm::modelchecker::helper::SparseSmgRpatlHelper<ValueType>::computeLongRunAverageRewards(
        env, storm::solver::SolveGoal<ValueType>(this->getModel(), checkTask), this->getModel().getTransitionMatrix(), rewardModel.get(), statesOfCoalition,
        checkTask.isProduceSchedulersSet());
    return createRewardResult<ValueType>(env, std::move(ret), checkTask.isProduceSchedulersSet());
}

template class SparseSmgRpatlModelChecker<storm::models::sparse::Smg<double>>;
template class SparseSmgRpatlModelChecker<storm::models::sparse::Smg<storm::RationalNumber>>;

}  // namespace modelchecker
}  // namespace storm
