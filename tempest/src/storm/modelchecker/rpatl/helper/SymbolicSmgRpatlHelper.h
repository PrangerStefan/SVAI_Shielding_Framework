#pragma once

#include <memory>
#include <vector>

#include "storm/models/symbolic/Smg.h"
#include "storm/storage/dd/Add.h"
#include "storm/storage/dd/Bdd.h"

namespace storm {

class Environment;

namespace modelchecker {
class CheckResult;

namespace helper {

/*!
 * Symbolic (MTBDD-based) value iteration for the probability operators of RPATL on stochastic multiplayer games.
 *
 * All functions take the set of maximizer states: in a state of this set the maximizer chooses the action, in every
 * other state the minimizer does. For <<C>> Pmax the maximizer states are the states of coalition C, for <<C>> Pmin
 * they are the states of all other players. Ownerless states (a single self-loop choice) may be on either side.
 */
template<storm::dd::DdType DdType, typename ValueType>
class SymbolicSmgRpatlHelper {
   public:
    typedef storm::models::symbolic::Smg<DdType, ValueType> ModelType;

    static std::unique_ptr<CheckResult> computeNextProbabilities(Environment const& env, ModelType const& model, storm::dd::Bdd<DdType> const& maximizerStates,
                                                                 storm::dd::Bdd<DdType> const& nextStates);

    static std::unique_ptr<CheckResult> computeUntilProbabilities(Environment const& env, ModelType const& model, storm::dd::Bdd<DdType> const& maximizerStates,
                                                                  storm::dd::Bdd<DdType> const& phiStates, storm::dd::Bdd<DdType> const& psiStates);

    static std::unique_ptr<CheckResult> computeGloballyProbabilities(Environment const& env, ModelType const& model,
                                                                     storm::dd::Bdd<DdType> const& maximizerStates, storm::dd::Bdd<DdType> const& psiStates);

    static std::unique_ptr<CheckResult> computeBoundedUntilProbabilities(Environment const& env, ModelType const& model,
                                                                         storm::dd::Bdd<DdType> const& maximizerStates, storm::dd::Bdd<DdType> const& phiStates,
                                                                         storm::dd::Bdd<DdType> const& psiStates, uint64_t lowerBound, uint64_t upperBound);

   private:
    static storm::dd::Add<DdType, ValueType> computeChoiceValues(ModelType const& model, storm::dd::Add<DdType, ValueType> const& stateValues);
    static storm::dd::Add<DdType, ValueType> reduceChoiceValues(ModelType const& model, storm::dd::Bdd<DdType> const& maximizerStates,
                                                                storm::dd::Add<DdType, ValueType> const& choiceValues);
    static storm::dd::Add<DdType, ValueType> computeUntilValues(Environment const& env, ModelType const& model, storm::dd::Bdd<DdType> const& maximizerStates,
                                                                storm::dd::Bdd<DdType> const& phiStates, storm::dd::Bdd<DdType> const& psiStates);
    static storm::dd::Bdd<DdType> restrictToOptimalMinimizerChoices(ModelType const& model, storm::dd::Bdd<DdType> const& maximizerStates,
                                                                    storm::dd::Bdd<DdType> const& transitionBdd,
                                                                    storm::dd::Add<DdType, ValueType> const& choiceValues);
    static storm::dd::Bdd<DdType> computeExitingChoices(ModelType const& model, storm::dd::Bdd<DdType> const& maximizerStates,
                                                        storm::dd::Bdd<DdType> const& transitionBdd,
                                                        std::vector<storm::dd::Bdd<DdType>> const& endComponents);
    static storm::dd::Add<DdType, ValueType> deflate(ModelType const& model, std::vector<storm::dd::Bdd<DdType>> const& endComponents,
                                                     storm::dd::Bdd<DdType> const& exitingChoices, storm::dd::Add<DdType, ValueType> const& choiceValues,
                                                     storm::dd::Add<DdType, ValueType> const& upperValues);
    static storm::dd::Add<DdType, ValueType> computeSoundUntilValues(Environment const& env, ModelType const& model,
                                                                     storm::dd::Bdd<DdType> const& maximizerStates, storm::dd::Bdd<DdType> const& transitionBdd,
                                                                     storm::dd::Bdd<DdType> const& maybeStates,
                                                                     storm::dd::Add<DdType, ValueType> const& prob1Values);
    static std::unique_ptr<CheckResult> createResult(Environment const& env, ModelType const& model, storm::dd::Add<DdType, ValueType> const& values);
};

}  // namespace helper
}  // namespace modelchecker
}  // namespace storm
