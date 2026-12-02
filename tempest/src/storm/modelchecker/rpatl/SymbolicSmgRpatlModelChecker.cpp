#include "storm/modelchecker/rpatl/SymbolicSmgRpatlModelChecker.h"

#include "storm/adapters/RationalNumberAdapter.h"
#include "storm/exceptions/InvalidOperationException.h"
#include "storm/exceptions/InvalidPropertyException.h"
#include "storm/exceptions/NotImplementedException.h"
#include "storm/logic/FragmentSpecification.h"
#include "storm/logic/GameFormula.h"
#include "storm/modelchecker/results/SymbolicQualitativeCheckResult.h"
#include "storm/modelchecker/rpatl/helper/SymbolicSmgRpatlHelper.h"
#include "storm/utility/macros.h"

namespace storm {
namespace modelchecker {

template<typename SymbolicSmgModelType>
SymbolicSmgRpatlModelChecker<SymbolicSmgModelType>::SymbolicSmgRpatlModelChecker(SymbolicSmgModelType const& model)
    : SymbolicPropositionalModelChecker<SymbolicSmgModelType>(model) {
    // Intentionally left empty.
}

template<typename SymbolicSmgModelType>
bool SymbolicSmgRpatlModelChecker<SymbolicSmgModelType>::canHandleStatic(CheckTask<storm::logic::Formula, ValueType> const& checkTask) {
    return checkTask.getFormula().isInFragment(
        storm::logic::rpatl().setRewardOperatorsAllowed(false).setLongRunAverageOperatorsAllowed(false).setLongRunAverageRewardFormulasAllowed(false));
}

template<typename SymbolicSmgModelType>
bool SymbolicSmgRpatlModelChecker<SymbolicSmgModelType>::canHandle(CheckTask<storm::logic::Formula, ValueType> const& checkTask) const {
    return canHandleStatic(checkTask);
}

template<typename SymbolicSmgModelType>
std::unique_ptr<CheckResult> SymbolicSmgRpatlModelChecker<SymbolicSmgModelType>::checkGameFormula(
    Environment const& env, CheckTask<storm::logic::GameFormula, ValueType> const& checkTask) {
    storm::logic::GameFormula const& gameFormula = checkTask.getFormula();
    storm::logic::Formula const& subFormula = gameFormula.getSubformula();
    STORM_LOG_THROW(subFormula.isProbabilityOperatorFormula(), storm::exceptions::NotImplementedException,
                    "The symbolic RPATL model checker only supports probability operators, but got '" << subFormula << "'.");

    coalitionStates = this->getModel().getStatesOfCoalition(gameFormula.getCoalition());
    STORM_LOG_INFO("Found " << coalitionStates->getNonZeroCount() << " states in coalition.");
    return this->checkProbabilityOperatorFormula(env, checkTask.substituteFormula(subFormula.asProbabilityOperatorFormula()));
}

template<typename SymbolicSmgModelType>
storm::dd::Bdd<SymbolicSmgRpatlModelChecker<SymbolicSmgModelType>::DdType> SymbolicSmgRpatlModelChecker<SymbolicSmgModelType>::getMaximizerStates(
    storm::solver::OptimizationDirection dir) const {
    STORM_LOG_THROW(coalitionStates.has_value(), storm::exceptions::InvalidOperationException,
                    "Path formulas of an SMG can only be checked within a coalition operator <<C>>.");
    if (storm::solver::maximize(dir)) {
        return coalitionStates.value();
    }
    return this->getModel().getReachableStates() && !coalitionStates.value();
}

template<typename SymbolicSmgModelType>
std::unique_ptr<CheckResult> SymbolicSmgRpatlModelChecker<SymbolicSmgModelType>::computeUntilProbabilities(
    Environment const& env, CheckTask<storm::logic::UntilFormula, ValueType> const& checkTask) {
    storm::logic::UntilFormula const& pathFormula = checkTask.getFormula();
    STORM_LOG_THROW(checkTask.isOptimizationDirectionSet(), storm::exceptions::InvalidPropertyException,
                    "Formula needs to specify whether minimal or maximal values are to be computed on nondeterministic model.");
    std::unique_ptr<CheckResult> leftResultPointer = this->check(env, pathFormula.getLeftSubformula());
    std::unique_ptr<CheckResult> rightResultPointer = this->check(env, pathFormula.getRightSubformula());
    SymbolicQualitativeCheckResult<DdType> const& leftResult = leftResultPointer->asSymbolicQualitativeCheckResult<DdType>();
    SymbolicQualitativeCheckResult<DdType> const& rightResult = rightResultPointer->asSymbolicQualitativeCheckResult<DdType>();
    return storm::modelchecker::helper::SymbolicSmgRpatlHelper<DdType, ValueType>::computeUntilProbabilities(
        env, this->getModel(), getMaximizerStates(checkTask.getOptimizationDirection()), leftResult.getTruthValuesVector(), rightResult.getTruthValuesVector());
}

template<typename SymbolicSmgModelType>
std::unique_ptr<CheckResult> SymbolicSmgRpatlModelChecker<SymbolicSmgModelType>::computeGloballyProbabilities(
    Environment const& env, CheckTask<storm::logic::GloballyFormula, ValueType> const& checkTask) {
    storm::logic::GloballyFormula const& pathFormula = checkTask.getFormula();
    STORM_LOG_THROW(checkTask.isOptimizationDirectionSet(), storm::exceptions::InvalidPropertyException,
                    "Formula needs to specify whether minimal or maximal values are to be computed on nondeterministic model.");
    std::unique_ptr<CheckResult> subResultPointer = this->check(env, pathFormula.getSubformula());
    SymbolicQualitativeCheckResult<DdType> const& subResult = subResultPointer->asSymbolicQualitativeCheckResult<DdType>();
    return storm::modelchecker::helper::SymbolicSmgRpatlHelper<DdType, ValueType>::computeGloballyProbabilities(
        env, this->getModel(), getMaximizerStates(checkTask.getOptimizationDirection()), subResult.getTruthValuesVector());
}

template<typename SymbolicSmgModelType>
std::unique_ptr<CheckResult> SymbolicSmgRpatlModelChecker<SymbolicSmgModelType>::computeNextProbabilities(
    Environment const& env, CheckTask<storm::logic::NextFormula, ValueType> const& checkTask) {
    storm::logic::NextFormula const& pathFormula = checkTask.getFormula();
    STORM_LOG_THROW(checkTask.isOptimizationDirectionSet(), storm::exceptions::InvalidPropertyException,
                    "Formula needs to specify whether minimal or maximal values are to be computed on nondeterministic model.");
    std::unique_ptr<CheckResult> subResultPointer = this->check(env, pathFormula.getSubformula());
    SymbolicQualitativeCheckResult<DdType> const& subResult = subResultPointer->asSymbolicQualitativeCheckResult<DdType>();
    return storm::modelchecker::helper::SymbolicSmgRpatlHelper<DdType, ValueType>::computeNextProbabilities(
        env, this->getModel(), getMaximizerStates(checkTask.getOptimizationDirection()), subResult.getTruthValuesVector());
}

template<typename SymbolicSmgModelType>
std::unique_ptr<CheckResult> SymbolicSmgRpatlModelChecker<SymbolicSmgModelType>::computeBoundedUntilProbabilities(
    Environment const& env, CheckTask<storm::logic::BoundedUntilFormula, ValueType> const& checkTask) {
    storm::logic::BoundedUntilFormula const& pathFormula = checkTask.getFormula();
    STORM_LOG_THROW(checkTask.isOptimizationDirectionSet(), storm::exceptions::InvalidPropertyException,
                    "Formula needs to specify whether minimal or maximal values are to be computed on nondeterministic model.");
    STORM_LOG_THROW(pathFormula.hasUpperBound(), storm::exceptions::InvalidPropertyException, "Formula needs to have (a single) upper step bound.");
    STORM_LOG_THROW(pathFormula.hasIntegerLowerBound(), storm::exceptions::InvalidPropertyException, "Formula lower step bound must be discrete.");
    STORM_LOG_THROW(pathFormula.hasIntegerUpperBound(), storm::exceptions::InvalidPropertyException, "Formula upper step bound must be discrete.");

    std::unique_ptr<CheckResult> leftResultPointer = this->check(env, pathFormula.getLeftSubformula());
    std::unique_ptr<CheckResult> rightResultPointer = this->check(env, pathFormula.getRightSubformula());
    SymbolicQualitativeCheckResult<DdType> const& leftResult = leftResultPointer->asSymbolicQualitativeCheckResult<DdType>();
    SymbolicQualitativeCheckResult<DdType> const& rightResult = rightResultPointer->asSymbolicQualitativeCheckResult<DdType>();
    return storm::modelchecker::helper::SymbolicSmgRpatlHelper<DdType, ValueType>::computeBoundedUntilProbabilities(
        env, this->getModel(), getMaximizerStates(checkTask.getOptimizationDirection()), leftResult.getTruthValuesVector(), rightResult.getTruthValuesVector(),
        pathFormula.getNonStrictLowerBound<uint64_t>(), pathFormula.getNonStrictUpperBound<uint64_t>());
}

template class SymbolicSmgRpatlModelChecker<storm::models::symbolic::Smg<storm::dd::DdType::CUDD, double>>;
template class SymbolicSmgRpatlModelChecker<storm::models::symbolic::Smg<storm::dd::DdType::Sylvan, double>>;
template class SymbolicSmgRpatlModelChecker<storm::models::symbolic::Smg<storm::dd::DdType::Sylvan, storm::RationalNumber>>;

}  // namespace modelchecker
}  // namespace storm
