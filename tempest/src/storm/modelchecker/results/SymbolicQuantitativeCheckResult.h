#pragma once

#include <map>
#include <set>
#include <string>
#include <vector>

#include <boost/optional.hpp>

#include "storm/modelchecker/results/QuantitativeCheckResult.h"
#include "storm/solver/OptimizationDirection.h"
#include "storm/storage/dd/Add.h"
#include "storm/storage/dd/DdManager.h"
#include "storm/storage/dd/DdType.h"
#include "storm/storage/expressions/Variable.h"

namespace storm {
namespace models {
namespace symbolic {
template<storm::dd::DdType Type, typename ValueType>
class NondeterministicModel;
}
}  // namespace models
namespace logic {
class PlayerCoalition;
}
namespace models {
namespace symbolic {
template<storm::dd::DdType Type, typename ValueType>
class Smg;
}
}  // namespace models
namespace modelchecker {
// fwd
template<storm::dd::DdType Type>
class SymbolicQualitativeCheckResult;

template<storm::dd::DdType Type, typename ValueType = double>
class SymbolicQuantitativeCheckResult : public QuantitativeCheckResult<ValueType> {
   public:
    SymbolicQuantitativeCheckResult() = default;
    SymbolicQuantitativeCheckResult(storm::dd::Bdd<Type> const& reachableStates, storm::dd::Add<Type, ValueType> const& values);
    SymbolicQuantitativeCheckResult(storm::dd::Bdd<Type> const& reachableStates, storm::dd::Bdd<Type> const& states,
                                    storm::dd::Add<Type, ValueType> const& values);

    SymbolicQuantitativeCheckResult(SymbolicQuantitativeCheckResult const& other) = default;
    SymbolicQuantitativeCheckResult& operator=(SymbolicQuantitativeCheckResult const& other) = default;
    SymbolicQuantitativeCheckResult(SymbolicQuantitativeCheckResult&& other) = default;
    SymbolicQuantitativeCheckResult& operator=(SymbolicQuantitativeCheckResult&& other) = default;
    SymbolicQuantitativeCheckResult(SymbolicQualitativeCheckResult<Type> const& other);

    virtual std::unique_ptr<CheckResult> clone() const override;

    virtual std::unique_ptr<CheckResult> compareAgainstBound(storm::logic::ComparisonType comparisonType, ValueType const& bound) const override;

    virtual bool isSymbolic() const override;
    virtual bool isResultForAllStates() const override;

    virtual bool isSymbolicQuantitativeCheckResult() const override;

    storm::dd::Add<Type, ValueType> const& getValueVector() const;
    storm::dd::Bdd<Type> const& getStates() const;
    storm::dd::Bdd<Type> const& getReachableStates() const;
    bool hasChoiceValues() const;
    storm::dd::Add<Type, ValueType> const& getChoiceValues() const;
    storm::dd::Add<Type, ValueType>& getChoiceValues();
    void setChoiceValues(storm::dd::Add<Type, ValueType>&& choiceValues);

    /*!
     * Computes the shield mask ADD from the model. The i-th action label variable (in the order given by
     * getOrderedActionLabelVariables) contributes bit i of the mask value of a state.
     *
     * @param direction Maximize: a choice is safe if its value is at least the threshold. Minimize: a choice is safe if
     *        its value is at most the threshold.
     */
    static storm::dd::Add<Type, ValueType> computeMaskAdd(storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model,
                                                          storm::dd::Add<Type, ValueType> const& transitionMatrix,
                                                          storm::dd::Add<Type, ValueType> const& choiceValues, ValueType const& threshold,
                                                          storm::OptimizationDirection direction = storm::OptimizationDirection::Maximize,
                                                          std::map<std::string, uint64_t> const& actionBits = {});

    /*!
     * Computes the fallback ADD: for every state without a safe choice, the mask of all choices tied for the best value.
     * States with a safe choice get the empty fallback (0).
     */
    static storm::dd::Add<Type, ValueType> computeFallbackAdd(storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model,
                                                              storm::dd::Add<Type, ValueType> const& transitionMatrix,
                                                              storm::dd::Add<Type, ValueType> const& choiceValues, ValueType const& threshold,
                                                              storm::OptimizationDirection direction = storm::OptimizationDirection::Maximize,
                                                              std::map<std::string, uint64_t> const& actionBits = {});

    /*!
     * Model-free variant of computeMaskAdd; the model-based overload forwards to this function. All arguments that are
     * derived from the model can be obtained with the accessors below and persisted (see storm::dd::DdBundle).
     *
     * @param manager The DD manager of all given DDs and variables.
     * @param validStateChoices The BDD of all (state, choice) pairs that exist (see getValidStateChoices).
     * @param choiceValues The values of the choices.
     * @param nondeterminismVariables All nondeterminism meta variables (the choice encoding), abstracted from per action.
     * @param actionLabelVariables The action label variables in order; the i-th variable defines bit i of the mask.
     * @param direction Selects safe choices as value <= threshold (Minimize) or value >= threshold (Maximize).
     * @param threshold The threshold on the choice values.
     * @param relativeThreshold If true, the threshold is multiplied by the best choice value of the respective state (the maximum for
     *        Maximize, the minimum for Minimize) before the comparison, as in the sparse/tempestpy "relative" comparison mode.
     * @param actionBits Optional mapping from action label variable names to mask bits; without it, bit i belongs to the i-th action label variable.
     */
    static storm::dd::Add<Type, ValueType> computeMaskAdd(storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& validStateChoices,
                                                          storm::dd::Add<Type, ValueType> const& choiceValues,
                                                          std::set<storm::expressions::Variable> const& nondeterminismVariables,
                                                          std::vector<storm::expressions::Variable> const& actionLabelVariables,
                                                          storm::OptimizationDirection direction, ValueType const& threshold,
                                                          bool relativeThreshold = false,
                                                          std::map<std::string, uint64_t> const& actionBits = {});

    /*!
     * Model-free variant of computeFallbackAdd; the arguments are as for the model-free computeMaskAdd.
     */
    static storm::dd::Add<Type, ValueType> computeFallbackAdd(storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& validStateChoices,
                                                              storm::dd::Add<Type, ValueType> const& choiceValues,
                                                              std::set<storm::expressions::Variable> const& nondeterminismVariables,
                                                              std::vector<storm::expressions::Variable> const& actionLabelVariables,
                                                              storm::OptimizationDirection direction, ValueType const& threshold,
                                                              bool relativeThreshold = false,
                                                          std::map<std::string, uint64_t> const& actionBits = {});

    /*!
     * Owner-aware variants (for stochastic games): the mask/fallback is only computed for the states in ownedStates (a BDD
     * over the row variables, e.g. the states of a coalition). All other states, i.e. states of other players and states
     * without an owner, get the empty mask/fallback (value 0). The direction is the direction of the owner of ownedStates.
     */
    static storm::dd::Add<Type, ValueType> computeOwnedMaskAdd(storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& validStateChoices,
                                                               storm::dd::Bdd<Type> const& ownedStates,
                                                               storm::dd::Add<Type, ValueType> const& choiceValues,
                                                               std::set<storm::expressions::Variable> const& nondeterminismVariables,
                                                               std::vector<storm::expressions::Variable> const& actionLabelVariables,
                                                               storm::OptimizationDirection direction, ValueType const& threshold,
                                                              bool relativeThreshold = false,
                                                          std::map<std::string, uint64_t> const& actionBits = {});
    static storm::dd::Add<Type, ValueType> computeOwnedFallbackAdd(storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& validStateChoices,
                                                                   storm::dd::Bdd<Type> const& ownedStates,
                                                                   storm::dd::Add<Type, ValueType> const& choiceValues,
                                                                   std::set<storm::expressions::Variable> const& nondeterminismVariables,
                                                                   std::vector<storm::expressions::Variable> const& actionLabelVariables,
                                                                   storm::OptimizationDirection direction, ValueType const& threshold,
                                                              bool relativeThreshold = false,
                                                          std::map<std::string, uint64_t> const& actionBits = {});

    /*!
     * Owner-aware shield for a coalition of a symbolic SMG, with the choice values of the model checker (or hand-built ones).
     *
     * Convention: only choices of states owned by a player of the coalition are shielded (mask and fallback). States of the
     * environment (all other players) and states without owner (deadlock states, which only have a self-loop choice) get the
     * empty mask and the empty fallback (0). coalitionDirection is the direction of the coalition (Pmax: Maximize, Pmin: Minimize);
     * the environment plays the inverted direction when the choice values are computed, but it is never shielded.
     */
    static storm::dd::Add<Type, ValueType> computeCoalitionMaskAdd(storm::models::symbolic::Smg<Type, ValueType> const& model,
                                                                   storm::logic::PlayerCoalition const& coalition,
                                                                   storm::dd::Add<Type, ValueType> const& choiceValues, ValueType const& threshold,
                                                                   storm::OptimizationDirection coalitionDirection, bool relativeThreshold = false,
                                                          std::map<std::string, uint64_t> const& actionBits = {});
    static storm::dd::Add<Type, ValueType> computeCoalitionFallbackAdd(storm::models::symbolic::Smg<Type, ValueType> const& model,
                                                                       storm::logic::PlayerCoalition const& coalition,
                                                                       storm::dd::Add<Type, ValueType> const& choiceValues, ValueType const& threshold,
                                                                       storm::OptimizationDirection coalitionDirection, bool relativeThreshold = false,
                                                          std::map<std::string, uint64_t> const& actionBits = {});

    /*!
     * Retrieves the BDD of (state, choice) pairs for which the transition matrix has at least one successor.
     */
    static storm::dd::Bdd<Type> getValidStateChoices(storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model,
                                                     storm::dd::Add<Type, ValueType> const& transitionMatrix);
    static storm::dd::Bdd<Type> getValidStateChoices(storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model);

    /*!
     * Retrieves the action label variables of the model in the order that defines the mask bits.
     */
    static std::vector<storm::expressions::Variable> getOrderedActionLabelVariables(
        storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model);

    /*!
     * Retrieves the names of the action label variables of the model in the order that defines the mask bits.
     */
    static std::vector<std::string> getOrderedActionLabelVariableNames(storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model);

    /*!
     * Retrieves the names of the nondeterminism variables of the model.
     */
    static std::vector<std::string> getNondeterminismVariableNames(storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model);

    virtual std::ostream& writeToStream(std::ostream& out) const override;

    virtual void filter(QualitativeCheckResult const& filter) override;

    virtual ValueType getMin() const override;
    virtual ValueType getMax() const override;

    virtual ValueType average() const override;
    virtual ValueType sum() const override;

    virtual void oneMinus() override;

   private:
    static std::set<storm::expressions::Variable> getActionLabelVariables(
        storm::models::symbolic::NondeterministicModel<Type, ValueType> const& model);
    static storm::dd::Add<Type, ValueType> computeActionMaskAdd(storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& stateChoices,
                                                                std::set<storm::expressions::Variable> const& nondeterminismVariables,
                                                                std::vector<storm::expressions::Variable> const& actionLabelVariables,
                                                                std::map<std::string, uint64_t> const& actionBits);
    static storm::dd::Bdd<Type> computeSafeStateChoices(storm::dd::DdManager<Type>& manager, storm::dd::Bdd<Type> const& validStateChoices,
                                                        storm::dd::Add<Type, ValueType> const& choiceValues,
                                                        std::set<storm::expressions::Variable> const& nondeterminismVariables,
                                                        storm::OptimizationDirection direction, ValueType const& threshold, bool relativeThreshold);

    bool hasValueType(std::type_info const& t) const override {
        return t == typeid(ValueType);
    }

    // The set of all reachable states.
    storm::dd::Bdd<Type> reachableStates;

    // The set of states for which this check result contains values.
    storm::dd::Bdd<Type> states;

    // The values of the quantitative check result.
    storm::dd::Add<Type, ValueType> values;

    // The values for each state and choice pair.
    storm::dd::Add<Type, ValueType> choiceValues;

    bool hasChoiceValuesb = false;
};
}  // namespace modelchecker
}  // namespace storm
