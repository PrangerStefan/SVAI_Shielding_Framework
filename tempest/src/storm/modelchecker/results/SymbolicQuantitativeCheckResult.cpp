#include "storm/modelchecker/results/SymbolicQuantitativeCheckResult.h"

#include "storm/adapters/RationalFunctionAdapter.h"
#include "storm/exceptions/InvalidArgumentException.h"
#include "storm/exceptions/InvalidOperationException.h"
#include "storm/modelchecker/results/SymbolicQualitativeCheckResult.h"
#include "storm/models/symbolic/NondeterministicModel.h"
#include "storm/models/symbolic/Smg.h"
#include "storm/storage/dd/DdManager.h"
#include "storm/utility/constants.h"
#include "storm/utility/macros.h"

namespace storm {
namespace modelchecker {
template<storm::dd::DdType Type, typename ValueType>
SymbolicQuantitativeCheckResult<Type, ValueType>::SymbolicQuantitativeCheckResult(storm::dd::Bdd<Type> const& reachableStates,
                                                                                  storm::dd::Add<Type, ValueType> const& values)
    : reachableStates(reachableStates), states(reachableStates), values(values) {
    // Intentionally left empty.
}

template<storm::dd::DdType Type, typename ValueType>
SymbolicQuantitativeCheckResult<Type, ValueType>::SymbolicQuantitativeCheckResult(storm::dd::Bdd<Type> const& reachableStates,
                                                                                  storm::dd::Bdd<Type> const& states,
                                                                                  storm::dd::Add<Type, ValueType> const& values)
    : reachableStates(reachableStates), states(states), values(values) {
    // Intentionally left empty.
}

template<storm::dd::DdType Type, typename ValueType>
SymbolicQuantitativeCheckResult<Type, ValueType>::SymbolicQuantitativeCheckResult(SymbolicQualitativeCheckResult<Type> const& other)
    : reachableStates(other.getReachableStates()), states(other.getStates()), values(other.getTruthValuesVector().template toAdd<ValueType>()) {
    // Intentionally left empty.
}

template<storm::dd::DdType Type, typename ValueType>
std::set<storm::expressions::Variable> SymbolicQuantitativeCheckResult<Type, ValueType>::getActionLabelVariables(
    storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model) {
    std::set<storm::expressions::Variable> result;
    for (auto const& variable : model.getNondeterminismVariables()) {
        if (variable.getName().find("nondet") != 0) {
            result.insert(variable);
        }
    }
    return result;
}

template<storm::dd::DdType Type, typename ValueType>
std::vector<storm::expressions::Variable> SymbolicQuantitativeCheckResult<Type, ValueType>::getOrderedActionLabelVariables(
    storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model) {
    auto const variables = getActionLabelVariables(model);
    return std::vector<storm::expressions::Variable>(variables.begin(), variables.end());
}

template<storm::dd::DdType Type, typename ValueType>
std::vector<std::string> SymbolicQuantitativeCheckResult<Type, ValueType>::getOrderedActionLabelVariableNames(
    storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model) {
    std::vector<std::string> result;
    for (auto const& variable : getActionLabelVariables(model)) {
        result.push_back(variable.getName());
    }
    return result;
}

template<storm::dd::DdType Type, typename ValueType>
std::vector<std::string> SymbolicQuantitativeCheckResult<Type, ValueType>::getNondeterminismVariableNames(
    storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model) {
    std::vector<std::string> result;
    for (auto const& variable : model.getNondeterminismVariables()) {
        result.push_back(variable.getName());
    }
    return result;
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Bdd<Type> SymbolicQuantitativeCheckResult<Type, ValueType>::getValidStateChoices(
    storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model, storm::dd::Add<Type, ValueType> const& transitionMatrix) {
    return transitionMatrix.notZero().existsAbstract(model.getColumnVariables());
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Bdd<Type> SymbolicQuantitativeCheckResult<Type, ValueType>::getValidStateChoices(
    storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model) {
    return getValidStateChoices(model, model.getTransitionMatrix());
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType> SymbolicQuantitativeCheckResult<Type, ValueType>::computeActionMaskAdd(
    storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& stateChoices, std::set<storm::expressions::Variable> const& nondeterminismVariables,
    std::vector<storm::expressions::Variable> const& actionLabelVariables, std::map<std::string, uint64_t> const& actionBits) {
    storm::dd::Add<Type, ValueType> result = manager.template getAddZero<ValueType>();

    // Bit position per action label variable. Without an explicit mapping, bits follow the variable order. With one, several labels may share a bit.
    std::map<uint64_t, storm::dd::Bdd<Type>> safeStatesPerBit;
    uint64_t nextBit = 0;
    for (auto const& actionVariable : actionLabelVariables) {
        uint64_t bit = nextBit++;
        if (!actionBits.empty()) {
            auto it = actionBits.find(actionVariable.getName());
            STORM_LOG_THROW(it != actionBits.end(), storm::exceptions::InvalidArgumentException,
                            "Action label '" << actionVariable.getName() << "' has no entry in the action index mapping.");
            bit = it->second;
        }

        storm::dd::Bdd<Type> actionEncoding = manager.getEncoding(actionVariable, 1);
        for (auto const& otherActionVariable : actionLabelVariables) {
            if (otherActionVariable != actionVariable) {
                actionEncoding &= manager.getEncoding(otherActionVariable, 0);
            }
        }

        storm::dd::Bdd<Type> statesForAction = (stateChoices && actionEncoding).existsAbstract(nondeterminismVariables);
        auto inserted = safeStatesPerBit.emplace(bit, statesForAction);
        if (!inserted.second) {
            inserted.first->second |= statesForAction;
        }
    }

    for (auto const& entry : safeStatesPerBit) {
        ValueType bitValue = storm::utility::one<ValueType>();
        for (uint64_t i = 0; i < entry.first; ++i) {
            bitValue *= storm::utility::convertNumber<ValueType, uint64_t>(2);
        }
        result += entry.second.template toAdd<ValueType>() * manager.getConstant(bitValue);
    }

    return result;
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Bdd<Type> SymbolicQuantitativeCheckResult<Type, ValueType>::computeSafeStateChoices(
    storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& validStateChoices, storm::dd::Add<Type, ValueType> const& choiceValues,
    std::set<storm::expressions::Variable> const& nondeterminismVariables, storm::OptimizationDirection direction, ValueType const& threshold,
    bool relativeThreshold) {
    bool const minimize = direction == storm::OptimizationDirection::Minimize;
    if (!relativeThreshold) {
        return (minimize ? choiceValues.lessOrEqual(threshold) : choiceValues.greaterOrEqual(threshold)) && validStateChoices;
    }

    // The per-state best value over the valid choices; states without valid choices get 0 (they have no safe choice anyway).
    ValueType const worst = minimize ? storm::utility::infinity<ValueType>() : -storm::utility::infinity<ValueType>();
    storm::dd::Add<Type, ValueType> validChoiceValues = validStateChoices.ite(choiceValues, manager.getConstant(worst));
    storm::dd::Add<Type, ValueType> best = minimize ? validChoiceValues.minAbstract(nondeterminismVariables) : validChoiceValues.maxAbstract(nondeterminismVariables);
    storm::dd::Bdd<Type> statesWithChoice = validStateChoices.existsAbstract(nondeterminismVariables);
    best = statesWithChoice.ite(best, manager.template getAddZero<ValueType>());

    storm::dd::Add<Type, ValueType> relativeBound = best * manager.getConstant(threshold);
    storm::dd::Bdd<Type> safe = (minimize ? choiceValues.lessOrEqual(relativeBound) : choiceValues.greaterOrEqual(relativeBound)) && validStateChoices;
    if (!minimize) {
        // Matches the sparse convention: a best value of 0 admits no choice if the threshold exceeds 1.
        storm::dd::Bdd<Type> thresholdAboveOne = manager.getConstant(threshold).greater(manager.template getAddOne<ValueType>());
        safe &= (!thresholdAboveOne || best.notZero());
    }
    return safe;
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType> SymbolicQuantitativeCheckResult<Type, ValueType>::computeMaskAdd(
    storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& validStateChoices, storm::dd::Add<Type, ValueType> const& choiceValues,
    std::set<storm::expressions::Variable> const& nondeterminismVariables, std::vector<storm::expressions::Variable> const& actionLabelVariables,
    storm::OptimizationDirection direction, ValueType const& threshold, bool relativeThreshold,
    std::map<std::string, uint64_t> const& actionBits) {
    return computeActionMaskAdd(
        manager, computeSafeStateChoices(manager, validStateChoices, choiceValues, nondeterminismVariables, direction, threshold, relativeThreshold),
        nondeterminismVariables, actionLabelVariables, actionBits);
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType> SymbolicQuantitativeCheckResult<Type, ValueType>::computeFallbackAdd(
    storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& validStateChoices, storm::dd::Add<Type, ValueType> const& choiceValues,
    std::set<storm::expressions::Variable> const& nondeterminismVariables, std::vector<storm::expressions::Variable> const& actionLabelVariables,
    storm::OptimizationDirection direction, ValueType const& threshold, bool relativeThreshold,
    std::map<std::string, uint64_t> const& actionBits) {
    storm::dd::Bdd<Type> safeStateChoices =
        computeSafeStateChoices(manager, validStateChoices, choiceValues, nondeterminismVariables, direction, threshold, relativeThreshold);
    storm::dd::Bdd<Type> statesWithSafeChoice = safeStateChoices.existsAbstract(nondeterminismVariables);

    storm::dd::Bdd<Type> bestStateChoices;
    if (direction == storm::OptimizationDirection::Minimize) {
        storm::dd::Add<Type, ValueType> validChoiceValues = validStateChoices.ite(choiceValues, manager.getConstant(storm::utility::infinity<ValueType>()));
        bestStateChoices = validChoiceValues.equals(validChoiceValues.minAbstract(nondeterminismVariables));
    } else {
        ValueType negativeInfinity = -storm::utility::infinity<ValueType>();
        storm::dd::Add<Type, ValueType> validChoiceValues = validStateChoices.ite(choiceValues, manager.getConstant(negativeInfinity));
        bestStateChoices = validChoiceValues.equals(validChoiceValues.maxAbstract(nondeterminismVariables));
    }

    storm::dd::Bdd<Type> fallbackStateChoices = bestStateChoices && validStateChoices && !statesWithSafeChoice;
    return computeActionMaskAdd(manager, fallbackStateChoices, nondeterminismVariables, actionLabelVariables, actionBits);
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType> SymbolicQuantitativeCheckResult<Type, ValueType>::computeMaskAdd(
    storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model, storm::dd::Add<Type, ValueType> const& transitionMatrix,
    storm::dd::Add<Type, ValueType> const& choiceValues, ValueType const& threshold, storm::OptimizationDirection direction,
    std::map<std::string, uint64_t> const& actionBits) {
    return computeMaskAdd(model.getManager(), getValidStateChoices(model, transitionMatrix), choiceValues, model.getNondeterminismVariables(),
                          getOrderedActionLabelVariables(model), direction, threshold, false, actionBits);
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType> SymbolicQuantitativeCheckResult<Type, ValueType>::computeFallbackAdd(
    storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model, storm::dd::Add<Type, ValueType> const& transitionMatrix,
    storm::dd::Add<Type, ValueType> const& choiceValues, ValueType const& threshold, storm::OptimizationDirection direction,
    std::map<std::string, uint64_t> const& actionBits) {
    return computeFallbackAdd(model.getManager(), getValidStateChoices(model, transitionMatrix), choiceValues, model.getNondeterminismVariables(),
                              getOrderedActionLabelVariables(model), direction, threshold, false, actionBits);
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType> SymbolicQuantitativeCheckResult<Type, ValueType>::computeOwnedMaskAdd(
    storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& validStateChoices, storm::dd::Bdd<Type> const& ownedStates,
    storm::dd::Add<Type, ValueType> const& choiceValues, std::set<storm::expressions::Variable> const& nondeterminismVariables,
    std::vector<storm::expressions::Variable> const& actionLabelVariables, storm::OptimizationDirection direction, ValueType const& threshold, bool relativeThreshold,
    std::map<std::string, uint64_t> const& actionBits) {
    return computeMaskAdd(manager, validStateChoices && ownedStates, choiceValues, nondeterminismVariables, actionLabelVariables, direction, threshold,
                          relativeThreshold, actionBits);
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType> SymbolicQuantitativeCheckResult<Type, ValueType>::computeOwnedFallbackAdd(
    storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& validStateChoices, storm::dd::Bdd<Type> const& ownedStates,
    storm::dd::Add<Type, ValueType> const& choiceValues, std::set<storm::expressions::Variable> const& nondeterminismVariables,
    std::vector<storm::expressions::Variable> const& actionLabelVariables, storm::OptimizationDirection direction, ValueType const& threshold, bool relativeThreshold,
    std::map<std::string, uint64_t> const& actionBits) {
    return computeFallbackAdd(manager, validStateChoices && ownedStates, choiceValues, nondeterminismVariables, actionLabelVariables, direction, threshold,
                              relativeThreshold, actionBits);
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType> SymbolicQuantitativeCheckResult<Type, ValueType>::computeCoalitionMaskAdd(
    storm::models::symbolic::Smg<Type, ValueType> const& model, storm::logic::PlayerCoalition const& coalition,
    storm::dd::Add<Type, ValueType> const& choiceValues, ValueType const& threshold, storm::OptimizationDirection coalitionDirection,
    bool relativeThreshold,
    std::map<std::string, uint64_t> const& actionBits) {
    return computeOwnedMaskAdd(model.getManager(), getValidStateChoices(model), model.getStatesOfCoalition(coalition), choiceValues,
                               model.getNondeterminismVariables(), getOrderedActionLabelVariables(model), coalitionDirection, threshold, relativeThreshold, actionBits);
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType> SymbolicQuantitativeCheckResult<Type, ValueType>::computeCoalitionFallbackAdd(
    storm::models::symbolic::Smg<Type, ValueType> const& model, storm::logic::PlayerCoalition const& coalition,
    storm::dd::Add<Type, ValueType> const& choiceValues, ValueType const& threshold, storm::OptimizationDirection coalitionDirection,
    bool relativeThreshold,
    std::map<std::string, uint64_t> const& actionBits) {
    return computeOwnedFallbackAdd(model.getManager(), getValidStateChoices(model), model.getStatesOfCoalition(coalition), choiceValues,
                                   model.getNondeterminismVariables(), getOrderedActionLabelVariables(model), coalitionDirection, threshold,
                                   relativeThreshold, actionBits);
}

template<storm::dd::DdType Type, typename ValueType>
std::unique_ptr<CheckResult> SymbolicQuantitativeCheckResult<Type, ValueType>::clone() const {
    return std::make_unique<SymbolicQuantitativeCheckResult<Type, ValueType>>(this->reachableStates, this->states, this->values);
}

template<storm::dd::DdType Type, typename ValueType>
std::unique_ptr<CheckResult> SymbolicQuantitativeCheckResult<Type, ValueType>::compareAgainstBound(storm::logic::ComparisonType comparisonType,
                                                                                                   ValueType const& bound) const {
    storm::dd::Bdd<Type> states = this->states;
    if (comparisonType == storm::logic::ComparisonType::Less) {
        states &= values.less(bound);
    } else if (comparisonType == storm::logic::ComparisonType::LessEqual) {
        states &= values.lessOrEqual(bound);
    } else if (comparisonType == storm::logic::ComparisonType::Greater) {
        states &= values.greater(bound);
    } else if (comparisonType == storm::logic::ComparisonType::GreaterEqual) {
        states &= values.greaterOrEqual(bound);
    }
    return std::unique_ptr<SymbolicQualitativeCheckResult<Type>>(new SymbolicQualitativeCheckResult<Type>(reachableStates, this->states, states));
}

template<storm::dd::DdType Type, typename ValueType>
bool SymbolicQuantitativeCheckResult<Type, ValueType>::isSymbolic() const {
    return true;
}

template<storm::dd::DdType Type, typename ValueType>
bool SymbolicQuantitativeCheckResult<Type, ValueType>::isResultForAllStates() const {
    return states == reachableStates;
}

template<storm::dd::DdType Type, typename ValueType>
bool SymbolicQuantitativeCheckResult<Type, ValueType>::isSymbolicQuantitativeCheckResult() const {
    return true;
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType> const& SymbolicQuantitativeCheckResult<Type, ValueType>::getValueVector() const {
    return values;
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Bdd<Type> const& SymbolicQuantitativeCheckResult<Type, ValueType>::getStates() const {
    return states;
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Bdd<Type> const& SymbolicQuantitativeCheckResult<Type, ValueType>::getReachableStates() const {
    return reachableStates;
}

template<storm::dd::DdType Type, typename ValueType>
bool SymbolicQuantitativeCheckResult<Type, ValueType>::hasChoiceValues() const {
    return this->hasChoiceValuesb;
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType> const& SymbolicQuantitativeCheckResult<Type, ValueType>::getChoiceValues() const {
    STORM_LOG_THROW(this->hasChoiceValues(), storm::exceptions::InvalidOperationException, "Unable to retrieve non-existing choice values.");
    return choiceValues;
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Add<Type, ValueType>& SymbolicQuantitativeCheckResult<Type, ValueType>::getChoiceValues() {
    STORM_LOG_THROW(this->hasChoiceValues(), storm::exceptions::InvalidOperationException, "Unable to retrieve non-existing choice values.");
    return choiceValues;
}

template<storm::dd::DdType Type, typename ValueType>
void SymbolicQuantitativeCheckResult<Type, ValueType>::setChoiceValues(storm::dd::Add<Type, ValueType>&& choiceValues) {
    this->choiceValues = std::move(choiceValues);
    this->hasChoiceValuesb = true;
}

template<typename ValueType>
void print(std::ostream& out, ValueType const& value) {
    if (value == storm::utility::infinity<ValueType>()) {
        out << "inf";
    } else {
        out << value;
        if (std::is_same<ValueType, storm::RationalNumber>::value) {
            out << " (approx. " << storm::utility::convertNumber<double>(value) << ")";
        }
    }
}

template<typename ValueType>
void printRange(std::ostream& out, ValueType const& min, ValueType const& max) {
    out << "[";
    if (min == storm::utility::infinity<ValueType>()) {
        out << "inf";
    } else {
        out << min;
    }
    out << ", ";
    if (max == storm::utility::infinity<ValueType>()) {
        out << "inf";
    } else {
        out << max;
    }
    out << "]";
    if (std::is_same<ValueType, storm::RationalNumber>::value) {
        out << " (approx. [";
        if (min == storm::utility::infinity<ValueType>()) {
            out << "inf";
        } else {
            out << storm::utility::convertNumber<double>(min);
        }
        out << ", ";
        if (max == storm::utility::infinity<ValueType>()) {
            out << "inf";
        } else {
            out << storm::utility::convertNumber<double>(max);
        }
        out << "])";
    }
    out << " (range)";
}

template<storm::dd::DdType Type, typename ValueType>
std::ostream& SymbolicQuantitativeCheckResult<Type, ValueType>::writeToStream(std::ostream& out) const {
    uint64_t totalNumberOfStates = states.getNonZeroCount();
    bool minMaxSupported = std::is_same<ValueType, double>::value || std::is_same<ValueType, storm::RationalNumber>::value;
    bool printAsRange = false;

    if (totalNumberOfStates == 1) {
        print(out, this->values.sumAbstract(this->values.getContainedMetaVariables()).getValue());
    } else if (states.getNonZeroCount() >= 10 || !minMaxSupported) {
        printAsRange = true;
    } else {
        out << "{";
        if (this->values.isZero()) {
            out << "0";
        } else {
            bool first = true;
            for (auto valuationValuePair : this->values) {
                if (!first) {
                    out << ", ";
                } else {
                    first = false;
                }
                print(out, valuationValuePair.second);
            }
            if (states.getNonZeroCount() != this->values.getNonZeroCount()) {
                out << ", 0";
            }
        }
        out << "}";
    }

    if (printAsRange) {
        printRange(out, this->getMin(), this->getMax());
    }
    return out;
}

template<storm::dd::DdType Type, typename ValueType>
void SymbolicQuantitativeCheckResult<Type, ValueType>::filter(QualitativeCheckResult const& filter) {
    STORM_LOG_THROW(filter.isSymbolicQualitativeCheckResult(), storm::exceptions::InvalidOperationException,
                    "Cannot filter symbolic check result with non-symbolic filter.");
    this->states &= filter.asSymbolicQualitativeCheckResult<Type>().getTruthValuesVector();
    this->values *= filter.asSymbolicQualitativeCheckResult<Type>().getTruthValuesVector().template toAdd<ValueType>();
}

template<storm::dd::DdType Type, typename ValueType>
ValueType SymbolicQuantitativeCheckResult<Type, ValueType>::getMin() const {
    // In order to not get false zeros, we need to set the values of all states whose values is not stored
    // symbolically to infinity.
    return states.ite(this->values, states.getDdManager().getConstant(storm::utility::infinity<ValueType>())).getMin();
}

template<storm::dd::DdType Type, typename ValueType>
ValueType SymbolicQuantitativeCheckResult<Type, ValueType>::getMax() const {
    return this->values.getMax();
}

template<storm::dd::DdType Type, typename ValueType>
ValueType SymbolicQuantitativeCheckResult<Type, ValueType>::average() const {
    return this->sum() / storm::utility::convertNumber<ValueType>(this->states.getNonZeroCount());
}

template<storm::dd::DdType Type, typename ValueType>
ValueType SymbolicQuantitativeCheckResult<Type, ValueType>::sum() const {
    return this->values.sumAbstract(this->values.getContainedMetaVariables()).getValue();
}

template<storm::dd::DdType Type, typename ValueType>
void SymbolicQuantitativeCheckResult<Type, ValueType>::oneMinus() {
    storm::dd::Add<Type, ValueType> one = values.getDdManager().template getAddOne<ValueType>();
    values = one - values;

    if (hasChoiceValues()) {
        storm::dd::Add<Type, ValueType> oneChoices =
            choiceValues.getDdManager().template getAddOne<ValueType>();
        choiceValues = oneChoices - choiceValues;
    }
}

// Explicitly instantiate the class.
template class SymbolicQuantitativeCheckResult<storm::dd::DdType::CUDD>;
template class SymbolicQuantitativeCheckResult<storm::dd::DdType::Sylvan>;

template class SymbolicQuantitativeCheckResult<storm::dd::DdType::Sylvan, storm::RationalNumber>;
template class SymbolicQuantitativeCheckResult<storm::dd::DdType::Sylvan, storm::RationalFunction>;
}  // namespace modelchecker
}  // namespace storm
