#include "storm/modelchecker/rpatl/helper/SymbolicSmgRpatlHelper.h"

#include <type_traits>

#include "storm/adapters/RationalNumberAdapter.h"
#include "storm/environment/Environment.h"
#include "storm/environment/modelchecker/ModelCheckerEnvironment.h"
#include "storm/environment/solver/MinMaxSolverEnvironment.h"
#include "storm/environment/solver/SolverEnvironment.h"
#include "storm/exceptions/InvalidPropertyException.h"
#include "storm/exceptions/NotSupportedException.h"
#include "storm/exceptions/PrecisionExceededException.h"
#include "storm/modelchecker/results/SymbolicQuantitativeCheckResult.h"
#include "storm/storage/dd/DdManager.h"
#include "storm/utility/SignalHandler.h"
#include "storm/utility/constants.h"
#include "storm/utility/graph.h"
#include "storm/utility/macros.h"

namespace storm {
namespace modelchecker {
namespace helper {

template<storm::dd::DdType DdType, typename ValueType>
storm::dd::Add<DdType, ValueType> SymbolicSmgRpatlHelper<DdType, ValueType>::computeChoiceValues(ModelType const& model,
                                                                                                 storm::dd::Add<DdType, ValueType> const& stateValues) {
    return model.getTransitionMatrix().multiplyMatrix(stateValues.swapVariables(model.getRowColumnMetaVariablePairs()), model.getColumnVariables());
}

template<storm::dd::DdType DdType, typename ValueType>
storm::dd::Add<DdType, ValueType> SymbolicSmgRpatlHelper<DdType, ValueType>::reduceChoiceValues(ModelType const& model,
                                                                                                storm::dd::Bdd<DdType> const& maximizerStates,
                                                                                                storm::dd::Add<DdType, ValueType> const& choiceValues) {
    // Illegal choices have value 0 and thus cannot win a maximization. For the minimization they are shifted by 1,
    // which is never smaller than a legal choice value as all values are probabilities.
    storm::dd::Add<DdType, ValueType> maximized = choiceValues.maxAbstract(model.getNondeterminismVariables());
    storm::dd::Add<DdType, ValueType> minimized =
        (choiceValues + model.getIllegalMask().template toAdd<ValueType>()).minAbstract(model.getNondeterminismVariables());
    return maximizerStates.ite(maximized, minimized);
}

template<storm::dd::DdType DdType, typename ValueType>
std::unique_ptr<CheckResult> SymbolicSmgRpatlHelper<DdType, ValueType>::createResult(Environment const& env, ModelType const& model,
                                                                                     storm::dd::Add<DdType, ValueType> const& values) {
    auto result = std::make_unique<SymbolicQuantitativeCheckResult<DdType, ValueType>>(model.getReachableStates(), values);
    if (env.modelchecker().getProduceChoiceValues()) {
        result->setChoiceValues(computeChoiceValues(model, values));
    }
    return result;
}

template<storm::dd::DdType DdType, typename ValueType>
std::unique_ptr<CheckResult> SymbolicSmgRpatlHelper<DdType, ValueType>::computeNextProbabilities(Environment const& env, ModelType const& model,
                                                                                                 storm::dd::Bdd<DdType> const& maximizerStates,
                                                                                                 storm::dd::Bdd<DdType> const& nextStates) {
    storm::dd::Add<DdType, ValueType> choiceValues = computeChoiceValues(model, nextStates.template toAdd<ValueType>());
    auto result = std::make_unique<SymbolicQuantitativeCheckResult<DdType, ValueType>>(
        model.getReachableStates(), model.getReachableStates().template toAdd<ValueType>() * reduceChoiceValues(model, maximizerStates, choiceValues));
    if (env.modelchecker().getProduceChoiceValues()) {
        result->setChoiceValues(std::move(choiceValues));
    }
    return result;
}

template<storm::dd::DdType DdType, typename ValueType>
storm::dd::Bdd<DdType> SymbolicSmgRpatlHelper<DdType, ValueType>::restrictToOptimalMinimizerChoices(ModelType const& model,
                                                                                                    storm::dd::Bdd<DdType> const& maximizerStates,
                                                                                                    storm::dd::Bdd<DdType> const& transitionBdd,
                                                                                                    storm::dd::Add<DdType, ValueType> const& choiceValues) {
    storm::dd::Add<DdType, ValueType> const shifted = choiceValues + model.getIllegalMask().template toAdd<ValueType>();
    storm::dd::Add<DdType, ValueType> minimum = shifted.minAbstract(model.getNondeterminismVariables());
    if constexpr (std::is_same_v<ValueType, double>) {
        minimum = minimum + model.getManager().getConstant(1e-12);
    }
    storm::dd::Bdd<DdType> const optimalChoices = shifted.lessOrEqual(minimum);
    return transitionBdd && (maximizerStates || optimalChoices);
}

template<storm::dd::DdType DdType, typename ValueType>
storm::dd::Bdd<DdType> SymbolicSmgRpatlHelper<DdType, ValueType>::computeExitingChoices(ModelType const& model, storm::dd::Bdd<DdType> const& maximizerStates,
                                                                                        storm::dd::Bdd<DdType> const& transitionBdd,
                                                                                        std::vector<storm::dd::Bdd<DdType>> const& endComponents) {
    auto const& manager = model.getManager();
    storm::dd::Add<DdType, ValueType> labels = manager.template getAddZero<ValueType>();
    uint64_t index = 1;
    for (auto const& endComponent : endComponents) {
        labels = labels + endComponent.template toAdd<ValueType>() * manager.getConstant(storm::utility::convertNumber<ValueType>(index));
        ++index;
    }
    storm::dd::Bdd<DdType> const inEndComponent = labels.notZero();
    storm::dd::Bdd<DdType> const sameComponent = labels.equals(labels.swapVariables(model.getRowColumnMetaVariablePairs()));
    storm::dd::Bdd<DdType> const stayingChoices = transitionBdd.implies(sameComponent).universalAbstract(model.getColumnVariables());
    storm::dd::Bdd<DdType> const legalChoices = transitionBdd.existsAbstract(model.getColumnVariables());
    return inEndComponent && maximizerStates && legalChoices && !stayingChoices;
}

template<storm::dd::DdType DdType, typename ValueType>
storm::dd::Add<DdType, ValueType> SymbolicSmgRpatlHelper<DdType, ValueType>::deflate(ModelType const& model,
                                                                                    std::vector<storm::dd::Bdd<DdType>> const& endComponents,
                                                                                    storm::dd::Bdd<DdType> const& exitingChoices,
                                                                                    storm::dd::Add<DdType, ValueType> const& choiceValues,
                                                                                    storm::dd::Add<DdType, ValueType> const& upperValues) {
    if (endComponents.empty()) {
        return upperValues;
    }
    auto const& manager = model.getManager();
    storm::dd::Add<DdType, ValueType> const zero = manager.template getAddZero<ValueType>();
    storm::dd::Add<DdType, ValueType> const exitValues = exitingChoices.ite(choiceValues, zero).maxAbstract(model.getNondeterminismVariables());
    storm::dd::Add<DdType, ValueType> caps = zero;
    storm::dd::Bdd<DdType> inEndComponent = manager.getBddZero();
    for (auto const& endComponent : endComponents) {
        ValueType const bestExit = endComponent.ite(exitValues, zero).getMax();
        caps = endComponent.ite(manager.getConstant(bestExit), caps);
        inEndComponent = inEndComponent || endComponent;
    }
    return inEndComponent.ite(upperValues.minimum(caps), upperValues);
}

template<storm::dd::DdType DdType, typename ValueType>
storm::dd::Add<DdType, ValueType> SymbolicSmgRpatlHelper<DdType, ValueType>::computeSoundUntilValues(
    Environment const& env, ModelType const& model, storm::dd::Bdd<DdType> const& maximizerStates, storm::dd::Bdd<DdType> const& transitionBdd,
    storm::dd::Bdd<DdType> const& maybeStates, storm::dd::Add<DdType, ValueType> const& prob1Values) {
    auto const& manager = model.getManager();
    storm::dd::Add<DdType, ValueType> const zero = manager.template getAddZero<ValueType>();
    storm::dd::Add<DdType, ValueType> const one = manager.getConstant(storm::utility::one<ValueType>());
    ValueType const precision = storm::utility::convertNumber<ValueType>(env.solver().minMax().getPrecision());
    uint64_t const maxIterations = env.solver().minMax().getMaximalNumberOfIterations();

    storm::dd::Add<DdType, ValueType> lower = prob1Values;
    storm::dd::Add<DdType, ValueType> upper = prob1Values + maybeStates.ite(one, zero);

    std::vector<storm::dd::Bdd<DdType>> endComponents;
    storm::dd::Bdd<DdType> exitingChoices = manager.getBddZero();
    storm::dd::Bdd<DdType> restrictedChoices = manager.getBddZero();
    bool endComponentsKnown = false;

    uint64_t iteration = 0;
    bool converged = false;
    while (iteration < maxIterations) {
        storm::dd::Add<DdType, ValueType> const lowerChoiceValues = computeChoiceValues(model, lower);
        storm::dd::Add<DdType, ValueType> const upperChoiceValues = computeChoiceValues(model, upper);
        storm::dd::Add<DdType, ValueType> const newLower =
            prob1Values + maybeStates.ite(reduceChoiceValues(model, maximizerStates, lowerChoiceValues), zero);
        storm::dd::Add<DdType, ValueType> newUpper =
            prob1Values + maybeStates.ite(reduceChoiceValues(model, maximizerStates, upperChoiceValues), zero);

        storm::dd::Bdd<DdType> const currentRestrictedChoices = restrictToOptimalMinimizerChoices(model, maximizerStates, transitionBdd, lowerChoiceValues);
        if (!endComponentsKnown || currentRestrictedChoices != restrictedChoices) {
            restrictedChoices = currentRestrictedChoices;
            endComponents = storm::utility::graph::performMaximalEndComponentDecompositionSmg(model, restrictedChoices, maybeStates);
            exitingChoices = computeExitingChoices(model, maximizerStates, transitionBdd, endComponents);
            endComponentsKnown = true;
        }
        newUpper = deflate(model, endComponents, exitingChoices, upperChoiceValues, newUpper);

        lower = newLower;
        upper = newUpper;
        converged = (upper - lower).getMax() <= precision;
        if (converged || storm::utility::resources::isTerminate()) {
            break;
        }
        ++iteration;
    }
    STORM_LOG_THROW(converged || storm::utility::resources::isTerminate(), storm::exceptions::PrecisionExceededException,
                    "Sound game value iteration did not converge within " << maxIterations << " iterations. The requested precision was not reached.");
    STORM_LOG_WARN_COND(converged, "Sound game value iteration was aborted before reaching the requested precision. The result is not guaranteed to be within the requested precision.");
    return lower;
}

template<storm::dd::DdType DdType, typename ValueType>
storm::dd::Add<DdType, ValueType> SymbolicSmgRpatlHelper<DdType, ValueType>::computeUntilValues(Environment const& env, ModelType const& model,
                                                                                                storm::dd::Bdd<DdType> const& maximizerStates,
                                                                                                storm::dd::Bdd<DdType> const& phiStates,
                                                                                                storm::dd::Bdd<DdType> const& psiStates) {
    auto const& manager = model.getManager();
    storm::dd::Bdd<DdType> const transitionBdd = model.getTransitionMatrix().notZero();
    auto prob01 = storm::utility::graph::performProb01Smg(model, transitionBdd, maximizerStates, phiStates, psiStates);
    storm::dd::Bdd<DdType> const maybeStates = model.getReachableStates() && !prob01.first && !prob01.second;
    storm::dd::Add<DdType, ValueType> const prob1Values = prob01.second.template toAdd<ValueType>();
    STORM_LOG_INFO("Preprocessing: " << prob01.first.getNonZeroCount() << " states with probability 0, " << prob01.second.getNonZeroCount()
                                     << " with probability 1 (" << maybeStates.getNonZeroCount() << " states remaining).");

    storm::dd::Add<DdType, ValueType> values = prob1Values;
    if (maybeStates.isZero()) {
        return values;
    }
    if (env.solver().isForceSoundness()) {
        return computeSoundUntilValues(env, model, maximizerStates, transitionBdd, maybeStates, prob1Values);
    }

    ValueType const precision = storm::utility::convertNumber<ValueType>(env.solver().minMax().getPrecision());
    uint64_t const maxIterations = env.solver().minMax().getMaximalNumberOfIterations();
    bool const relative = env.solver().minMax().getRelativeTerminationCriterion();
    storm::dd::Add<DdType, ValueType> const zero = manager.template getAddZero<ValueType>();

    uint64_t iteration = 0;
    bool converged = false;
    while (iteration < maxIterations) {
        storm::dd::Add<DdType, ValueType> updated =
            prob1Values + maybeStates.ite(reduceChoiceValues(model, maximizerStates, computeChoiceValues(model, values)), zero);
        converged = updated.equalModuloPrecision(values, precision, relative);
        values = updated;
        if (converged || storm::utility::resources::isTerminate()) {
            break;
        }
        ++iteration;
    }
    STORM_LOG_WARN_COND(converged || storm::utility::resources::isTerminate(),
                        "Game value iteration did not converge within " << maxIterations << " iterations. The result is not guaranteed to be precise.");
    return values;
}

template<storm::dd::DdType DdType, typename ValueType>
std::unique_ptr<CheckResult> SymbolicSmgRpatlHelper<DdType, ValueType>::computeUntilProbabilities(Environment const& env, ModelType const& model,
                                                                                                  storm::dd::Bdd<DdType> const& maximizerStates,
                                                                                                  storm::dd::Bdd<DdType> const& phiStates,
                                                                                                  storm::dd::Bdd<DdType> const& psiStates) {
    return createResult(env, model, computeUntilValues(env, model, maximizerStates, phiStates, psiStates));
}

template<storm::dd::DdType DdType, typename ValueType>
std::unique_ptr<CheckResult> SymbolicSmgRpatlHelper<DdType, ValueType>::computeGloballyProbabilities(Environment const& env, ModelType const& model,
                                                                                                     storm::dd::Bdd<DdType> const& maximizerStates,
                                                                                                     storm::dd::Bdd<DdType> const& psiStates) {
    // G psi = 1 - (true U !psi) where the roles of maximizer and minimizer are swapped.
    storm::dd::Bdd<DdType> const swappedMaximizerStates = model.getReachableStates() && !maximizerStates;
    storm::dd::Add<DdType, ValueType> const untilValues =
        computeUntilValues(env, model, swappedMaximizerStates, model.getReachableStates(), model.getReachableStates() && !psiStates);
    storm::dd::Add<DdType, ValueType> const one = model.getManager().getConstant(storm::utility::one<ValueType>());
    return createResult(env, model, model.getReachableStates().template toAdd<ValueType>() * (one - untilValues));
}

template<storm::dd::DdType DdType, typename ValueType>
std::unique_ptr<CheckResult> SymbolicSmgRpatlHelper<DdType, ValueType>::computeBoundedUntilProbabilities(Environment const& env, ModelType const& model,
                                                                                                         storm::dd::Bdd<DdType> const& maximizerStates,
                                                                                                         storm::dd::Bdd<DdType> const& phiStates,
                                                                                                         storm::dd::Bdd<DdType> const& psiStates,
                                                                                                         uint64_t lowerBound, uint64_t upperBound) {
    STORM_LOG_THROW(lowerBound <= upperBound, storm::exceptions::InvalidPropertyException, "The lower step bound must not exceed the upper step bound.");

    auto const& manager = model.getManager();
    storm::dd::Add<DdType, ValueType> const zero = manager.template getAddZero<ValueType>();
    storm::dd::Add<DdType, ValueType> const one = manager.getConstant(storm::utility::one<ValueType>());

    storm::dd::Add<DdType, ValueType> values = (psiStates && model.getReachableStates()).template toAdd<ValueType>();
    storm::dd::Add<DdType, ValueType> lastChoiceValues = zero;

    // In the first (upper - lower) steps, psi states are absorbing with value 1; afterwards psi states only count if
    // they are reached after exactly the remaining steps and are treated like any other phi state.
    auto performStep = [&](bool psiIsAbsorbing) {
        lastChoiceValues = computeChoiceValues(model, values);
        values = phiStates.ite(reduceChoiceValues(model, maximizerStates, lastChoiceValues), zero);
        if (psiIsAbsorbing) {
            values = psiStates.ite(one, values);
        }
        values = model.getReachableStates().template toAdd<ValueType>() * values;
    };
    for (uint64_t step = 0; step < upperBound - lowerBound && !storm::utility::resources::isTerminate(); ++step) {
        performStep(true);
    }
    for (uint64_t step = 0; step < lowerBound && !storm::utility::resources::isTerminate(); ++step) {
        performStep(false);
    }

    auto result = std::make_unique<SymbolicQuantitativeCheckResult<DdType, ValueType>>(model.getReachableStates(), values);
    if (env.modelchecker().getProduceChoiceValues()) {
        result->setChoiceValues(std::move(lastChoiceValues));
    }
    return result;
}

template class SymbolicSmgRpatlHelper<storm::dd::DdType::CUDD, double>;
template class SymbolicSmgRpatlHelper<storm::dd::DdType::Sylvan, double>;
template class SymbolicSmgRpatlHelper<storm::dd::DdType::Sylvan, storm::RationalNumber>;

}  // namespace helper
}  // namespace modelchecker
}  // namespace storm
