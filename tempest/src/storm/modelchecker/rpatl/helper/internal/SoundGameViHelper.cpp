#include "storm/modelchecker/rpatl/helper/internal/SoundGameViHelper.h"

#include "storm/environment/Environment.h"
#include "storm/environment/solver/GameSolverEnvironment.h"
#include "storm/environment/solver/SolverEnvironment.h"
#include "storm/exceptions/PrecisionExceededException.h"
#include "storm/storage/Scheduler.h"
#include "storm/utility/SignalHandler.h"
#include "storm/utility/macros.h"
#include "storm/utility/vector.h"

namespace storm {
namespace modelchecker {
namespace helper {
namespace internal {

template<typename ValueType>
SoundGameViHelper<ValueType>::SoundGameViHelper(storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
                                                storm::storage::SparseMatrix<ValueType> const& backwardTransitions, std::vector<ValueType> b,
                                                storm::storage::BitVector statesOfCoalition, storm::storage::BitVector psiStates,
                                                OptimizationDirection const& optimizationDirection)
    : _transitionMatrix(transitionMatrix),
      _backwardTransitions(backwardTransitions),
      _statesOfCoalition(statesOfCoalition),
      _psiStates(psiStates),
      _b(b),
      _optimizationDirection(optimizationDirection) {}

template<typename ValueType>
void SoundGameViHelper<ValueType>::prepareSolversAndMultipliers(const Environment& env) {
    _multiplier = storm::solver::MultiplierFactory<ValueType>().create(env, _transitionMatrix);
    _x1IsCurrent = false;
    if (_statesOfCoalition.size()) {
        _minimizerStates = _optimizationDirection == OptimizationDirection::Maximize ? ~_statesOfCoalition : _statesOfCoalition;
    } else {
        _minimizerStates = storm::storage::BitVector(_transitionMatrix.getRowGroupCount(), _optimizationDirection == OptimizationDirection::Minimize);
    }
    _oldPolicy = storm::storage::BitVector(_transitionMatrix.getRowCount(), false);
    _timing = std::vector<double>(5, 0);
}

template<typename ValueType>
void SoundGameViHelper<ValueType>::performValueIteration(Environment const& env, std::vector<ValueType>& xL, std::vector<ValueType>& xU,
                                                         storm::solver::OptimizationDirection const dir, std::vector<ValueType>& constrainedChoiceValues) {
    prepareSolversAndMultipliers(env);
    ValueType precision = storm::utility::convertNumber<ValueType>(env.solver().game().getPrecision());

    uint64_t maxIter = env.solver().game().getMaximalNumberOfIterations();
    _x1L = xL;
    _x2L = _x1L;

    _x1U = xU;
    _x2U = _x1U;

    if (this->isProduceSchedulerSet()) {
        if (!this->_producedOptimalChoices.is_initialized()) {
            this->_producedOptimalChoices.emplace();
        }
        this->_producedOptimalChoices->resize(this->_transitionMatrix.getRowGroupCount());
    }

    uint64_t iter = 0;
    constrainedChoiceValues = std::vector<ValueType>(_transitionMatrix.getRowCount(), storm::utility::zero<ValueType>());

    bool converged = false;
    while (iter < maxIter) {
        performIterationStep(env, dir);
        if (checkConvergence(precision)) {
            converged = true;
            // One last multiply for choice values
            _multiplier->multiply(env, xNewL(), nullptr, constrainedChoiceValues);
            storm::storage::BitVector psiStates = _psiStates;
            auto xL_begin = xNewL().begin();
            std::for_each(xNewL().begin(), xNewL().end(), [&psiStates, &xL_begin](ValueType& it) {
                if (psiStates[&it - &(*xL_begin)])
                    it = 1;
            });
            break;
        }
        if (storm::utility::resources::isTerminate()) {
            break;
        }
        ++iter;
    }
    STORM_LOG_THROW(converged || storm::utility::resources::isTerminate(), storm::exceptions::PrecisionExceededException,
                    "Sound game value iteration did not converge within " << maxIter << " iterations. The requested precision was not reached.");
    xL = xNewL();
    xU = xNewU();

    if (isProduceSchedulerSet()) {
        _x1IsCurrent = !_x1IsCurrent;
        std::vector<ValueType> choiceVals(_transitionMatrix.getRowCount(), storm::utility::zero<ValueType>());
        _multiplier->multiply(env, xOldL(), nullptr, choiceVals);
        auto const& rowGroupIndices = _transitionMatrix.getRowGroupIndices();
        for (uint64_t state = 0; state + 1 < rowGroupIndices.size(); ++state) {
            auto itBegin = choiceVals.begin() + rowGroupIndices[state];
            auto itEnd = choiceVals.begin() + rowGroupIndices[state + 1];
            if (_minimizerStates[state]) {
                auto it = std::min_element(itBegin, itEnd);
                xNewL()[state] = *it;
                (*_producedOptimalChoices)[state] = static_cast<uint64_t>(it - itBegin);
            } else {
                auto it = std::max_element(itBegin, itEnd);
                xNewL()[state] = *it;
                (*_producedOptimalChoices)[state] = static_cast<uint64_t>(it - itBegin);
            }
        }
        storm::storage::BitVector psiStates = _psiStates;
        auto xL_begin = xNewL().begin();
        std::for_each(xNewL().begin(), xNewL().end(), [&psiStates, &xL_begin](ValueType& it) {
            if (psiStates[&it - &(*xL_begin)])
                it = 1;
        });
    }
}

template<typename ValueType>
void SoundGameViHelper<ValueType>::performIterationStep(Environment const& env, storm::solver::OptimizationDirection const dir, std::vector<uint64_t>* choices) {
    storm::storage::BitVector reducedMinimizerActions(this->_transitionMatrix.getRowCount(), true);

    if (!_multiplier) {
        prepareSolversAndMultipliers(env);
    }
    _x1IsCurrent = !_x1IsCurrent;

    // Under-approximation step
    std::vector<ValueType> choiceValuesL(_transitionMatrix.getRowCount(), storm::utility::zero<ValueType>());
    _multiplier->multiply(env, xOldL(), nullptr, choiceValuesL);
    reduceChoiceValues(choiceValuesL, &reducedMinimizerActions, xNewL());
    storm::storage::BitVector psiStates = _psiStates;
    auto xL_begin = xNewL().begin();
    std::for_each(xNewL().begin(), xNewL().end(), [&psiStates, &xL_begin](ValueType& it) {
        if (psiStates[&it - &(*xL_begin)])
            it = 1;
    });

    // Over-approximation step
    std::vector<ValueType> choiceValuesU(_transitionMatrix.getRowCount(), storm::utility::zero<ValueType>());
    _multiplier->multiply(env, xOldU(), nullptr, choiceValuesU);
    reduceChoiceValues(choiceValuesU, nullptr, xNewU());
    auto xU_begin = xNewU().begin();
    std::for_each(xNewU().begin(), xNewU().end(), [&psiStates, &xU_begin](ValueType& it) {
        if (psiStates[&it - &(*xU_begin)])
            it = 1;
    });

    if (reducedMinimizerActions != _oldPolicy) {
        _restrictedTransitions = this->_transitionMatrix.restrictRows(reducedMinimizerActions);
        _MSECs = storm::storage::MaximalEndComponentDecomposition<ValueType>(_restrictedTransitions, _restrictedTransitions.transpose(true));
    }

    // Remove non-optimal minimizer rows from choiceValuesU
    size_t i = 0;
    auto new_end = std::remove_if(choiceValuesU.begin(), choiceValuesU.end(), [&reducedMinimizerActions, &i](const auto&) {
        bool ret = !reducedMinimizerActions[i];
        ++i;
        return ret;
    });
    choiceValuesU.erase(new_end, choiceValuesU.end());

    _oldPolicy = reducedMinimizerActions;

    deflate(_MSECs, _restrictedTransitions, xNewU(), choiceValuesU);
}

template<typename ValueType>
void SoundGameViHelper<ValueType>::deflate(storm::storage::MaximalEndComponentDecomposition<ValueType> const MSEC,
                                           storage::SparseMatrix<ValueType> const restrictedMatrix, std::vector<ValueType>& xU,
                                           std::vector<ValueType> choiceValues) {
    auto rowGroupIndices = restrictedMatrix.getRowGroupIndices();
    auto choice_begin = choiceValues.begin();
    for (auto smec_it : MSEC) {
        ValueType bestExit = 0;
        auto stateSet = smec_it.getStateSet();
        for (uint state : stateSet) {
            if (_psiStates[state]) {
                bestExit = 1;
                break;
            }
            if (_minimizerStates[state])
                continue;
            uint rowGroupIndex = rowGroupIndices[state];
            auto exitingCompare = [&state, &smec_it, &choice_begin](const ValueType& lhs, const ValueType& rhs) {
                bool lhsExiting = !smec_it.containsChoice(state, (&lhs - &(*choice_begin)));
                bool rhsExiting = !smec_it.containsChoice(state, (&rhs - &(*choice_begin)));
                if (lhsExiting && !rhsExiting)
                    return false;
                if (!lhsExiting && rhsExiting)
                    return true;
                if (!lhsExiting && !rhsExiting)
                    return false;
                return lhs < rhs;
            };
            uint rowGroupSize = rowGroupIndices[state + 1] - rowGroupIndex;
            auto choice_it = choice_begin + rowGroupIndex;
            auto it = std::max_element(choice_it, choice_it + rowGroupSize, exitingCompare);
            ValueType newBestExit = 0;
            if (!smec_it.containsChoice(state, it - choice_begin)) {
                newBestExit = *it;
            }
            if (newBestExit > bestExit)
                bestExit = newBestExit;
        }
        for (uint state : stateSet) {
            xU[state] = std::min(xU[state], bestExit);
        }
    }
}

template<typename ValueType>
void SoundGameViHelper<ValueType>::reduceChoiceValues(std::vector<ValueType>& choiceValues, storm::storage::BitVector* result, std::vector<ValueType>& x) {
    auto rowGroupIndices = this->_transitionMatrix.getRowGroupIndices();
    auto choice_it = choiceValues.begin();

    for (uint state = 0; state + 1 < rowGroupIndices.size(); ++state) {
        uint rowGroupSize = rowGroupIndices[state + 1] - rowGroupIndices[state];
        ValueType optChoice;
        if (_minimizerStates[state]) {
            optChoice = *std::min_element(choice_it, choice_it + rowGroupSize);
            if (result != nullptr) {
                for (uint choice = 0; choice < rowGroupSize; ++choice, ++choice_it) {
                    if (*choice_it > optChoice) {
                        result->set(rowGroupIndices[state] + choice, 0);
                    }
                }
            } else {
                choice_it += rowGroupSize;
            }
            x[state] = optChoice;
        } else {
            optChoice = *std::max_element(choice_it, choice_it + rowGroupSize);
            x[state] = optChoice;
            choice_it += rowGroupSize;
        }
    }
}

template<typename ValueType>
bool SoundGameViHelper<ValueType>::checkConvergence(ValueType threshold) const {
    STORM_LOG_ASSERT(_multiplier, "tried to check for convergence without doing an iteration first.");
    STORM_LOG_ASSERT(threshold > storm::utility::zero<ValueType>(), "Did not expect a non-positive threshold.");
    auto x1It = xNewL().begin();
    auto x1Ite = xNewL().end();
    auto x2It = xNewU().begin();
    for (; x1It != x1Ite; ++x1It, ++x2It) {
        if ((*x2It - *x1It) > threshold) {
            return false;
        }
    }
    return true;
}

template<typename ValueType>
void SoundGameViHelper<ValueType>::setProduceScheduler(bool value) {
    _produceScheduler = value;
}

template<typename ValueType>
bool SoundGameViHelper<ValueType>::isProduceSchedulerSet() const {
    return _produceScheduler;
}

template<typename ValueType>
void SoundGameViHelper<ValueType>::updateTransitionMatrix(storm::storage::SparseMatrix<ValueType> newTransitionMatrix) {
    _transitionMatrix = newTransitionMatrix;
}

template<typename ValueType>
void SoundGameViHelper<ValueType>::updateStatesOfCoalition(storm::storage::BitVector newStatesOfCoalition) {
    _statesOfCoalition = newStatesOfCoalition;
}

template<typename ValueType>
std::vector<uint64_t> const& SoundGameViHelper<ValueType>::getProducedOptimalChoices() const {
    STORM_LOG_ASSERT(this->isProduceSchedulerSet(), "Trying to get the produced optimal choices although no scheduler was requested.");
    STORM_LOG_ASSERT(this->_producedOptimalChoices.is_initialized(),
                     "Trying to get the produced optimal choices but none were available. Was there a computation call before?");
    return this->_producedOptimalChoices.get();
}

template<typename ValueType>
std::vector<uint64_t>& SoundGameViHelper<ValueType>::getProducedOptimalChoices() {
    STORM_LOG_ASSERT(this->isProduceSchedulerSet(), "Trying to get the produced optimal choices although no scheduler was requested.");
    STORM_LOG_ASSERT(this->_producedOptimalChoices.is_initialized(),
                     "Trying to get the produced optimal choices but none were available. Was there a computation call before?");
    return this->_producedOptimalChoices.get();
}

template<typename ValueType>
storm::storage::Scheduler<ValueType> SoundGameViHelper<ValueType>::extractScheduler() const {
    auto const& optimalChoices = getProducedOptimalChoices();
    storm::storage::Scheduler<ValueType> scheduler(optimalChoices.size());
    for (uint64_t state = 0; state < optimalChoices.size(); ++state) {
        scheduler.setChoice(optimalChoices[state], state);
    }
    return scheduler;
}

template<typename ValueType>
void SoundGameViHelper<ValueType>::getChoiceValues(Environment const& env, std::vector<ValueType> const& x, std::vector<ValueType>& choiceValues) {
    _multiplier->multiply(env, x, nullptr, choiceValues);
}

template<typename ValueType>
void SoundGameViHelper<ValueType>::fillChoiceValuesVector(std::vector<ValueType>& choiceValues, storm::storage::BitVector psiStates,
                                                          std::vector<storm::storage::SparseMatrix<double>::index_type> rowGroupIndices) {
    std::vector<ValueType> allChoices(rowGroupIndices.at(rowGroupIndices.size() - 1), storm::utility::zero<ValueType>());
    auto choice_it = choiceValues.begin();
    for (uint state = 0; state + 1 < rowGroupIndices.size(); ++state) {
        uint rowGroupSize = rowGroupIndices[state + 1] - rowGroupIndices[state];
        if (psiStates.get(state)) {
            for (uint choice = 0; choice < rowGroupSize; ++choice, ++choice_it) {
                allChoices.at(rowGroupIndices.at(state) + choice) = *choice_it;
            }
        }
    }
    choiceValues = allChoices;
}

template<typename ValueType>
std::vector<ValueType>& SoundGameViHelper<ValueType>::xNewL() {
    return _x1IsCurrent ? _x1L : _x2L;
}

template<typename ValueType>
std::vector<ValueType> const& SoundGameViHelper<ValueType>::xNewL() const {
    return _x1IsCurrent ? _x1L : _x2L;
}

template<typename ValueType>
std::vector<ValueType>& SoundGameViHelper<ValueType>::xOldL() {
    return _x1IsCurrent ? _x2L : _x1L;
}

template<typename ValueType>
std::vector<ValueType> const& SoundGameViHelper<ValueType>::xOldL() const {
    return _x1IsCurrent ? _x2L : _x1L;
}

template<typename ValueType>
std::vector<ValueType>& SoundGameViHelper<ValueType>::xNewU() {
    return _x1IsCurrent ? _x1U : _x2U;
}

template<typename ValueType>
std::vector<ValueType> const& SoundGameViHelper<ValueType>::xNewU() const {
    return _x1IsCurrent ? _x1U : _x2U;
}

template<typename ValueType>
std::vector<ValueType>& SoundGameViHelper<ValueType>::xOldU() {
    return _x1IsCurrent ? _x2U : _x1U;
}

template<typename ValueType>
std::vector<ValueType> const& SoundGameViHelper<ValueType>::xOldU() const {
    return _x1IsCurrent ? _x2U : _x1U;
}

template class SoundGameViHelper<double>;
template class SoundGameViHelper<storm::RationalNumber>;

}  // namespace internal
}  // namespace helper
}  // namespace modelchecker
}  // namespace storm
