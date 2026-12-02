#pragma once

#include <optional>

#include "storm/modelchecker/propositional/SymbolicPropositionalModelChecker.h"
#include "storm/models/symbolic/Smg.h"
#include "storm/storage/dd/Bdd.h"

namespace storm {
namespace modelchecker {

/*!
 * Symbolic RPATL model checker for stochastic multiplayer games.
 * Supported: <<C>> Pmax/Pmin [X phi], [phi U psi], [F psi], [G phi] and step-bounded until.
 * Rewards, long-run average and sound value iteration are not supported (yet).
 *
 * Unbounded until and globally use plain value iteration (after prob0/prob1 preprocessing) that stops once two successive
 * iterates are within the min-max solver precision. This is not a guarantee on the error. With exact numbers
 * (Sylvan/RationalNumber) the number sizes grow with every iteration and decision-diagram sharing is lost, so this does not
 * scale beyond small models.
 */
template<typename SymbolicSmgModelType>
class SymbolicSmgRpatlModelChecker : public SymbolicPropositionalModelChecker<SymbolicSmgModelType> {
   public:
    typedef typename SymbolicSmgModelType::ValueType ValueType;
    static const storm::dd::DdType DdType = SymbolicSmgModelType::DdType;

    explicit SymbolicSmgRpatlModelChecker(SymbolicSmgModelType const& model);

    /*!
     * Returns false, if this task can certainly not be handled by this model checker (independent of the concrete model).
     */
    static bool canHandleStatic(CheckTask<storm::logic::Formula, ValueType> const& checkTask);

    bool canHandle(CheckTask<storm::logic::Formula, ValueType> const& checkTask) const override;

    std::unique_ptr<CheckResult> checkGameFormula(Environment const& env, CheckTask<storm::logic::GameFormula, ValueType> const& checkTask) override;

    std::unique_ptr<CheckResult> computeUntilProbabilities(Environment const& env, CheckTask<storm::logic::UntilFormula, ValueType> const& checkTask) override;
    std::unique_ptr<CheckResult> computeGloballyProbabilities(Environment const& env,
                                                              CheckTask<storm::logic::GloballyFormula, ValueType> const& checkTask) override;
    std::unique_ptr<CheckResult> computeNextProbabilities(Environment const& env, CheckTask<storm::logic::NextFormula, ValueType> const& checkTask) override;
    std::unique_ptr<CheckResult> computeBoundedUntilProbabilities(Environment const& env,
                                                                  CheckTask<storm::logic::BoundedUntilFormula, ValueType> const& checkTask) override;

   private:
    storm::dd::Bdd<DdType> getMaximizerStates(storm::solver::OptimizationDirection dir) const;

    std::optional<storm::dd::Bdd<DdType>> coalitionStates;
};

}  // namespace modelchecker
}  // namespace storm
