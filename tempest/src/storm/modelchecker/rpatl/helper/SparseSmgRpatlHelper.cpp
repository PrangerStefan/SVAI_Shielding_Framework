#include "storm/modelchecker/rpatl/helper/SparseSmgRpatlHelper.h"

#include <algorithm>
#include <limits>

#include "storm/environment/Environment.h"
#include "storm/environment/solver/GameSolverEnvironment.h"
#include "storm/environment/solver/LongRunAverageSolverEnvironment.h"
#include "storm/environment/solver/MinMaxSolverEnvironment.h"
#include "storm/environment/solver/SolverEnvironment.h"
#include "storm/exceptions/PrecisionExceededException.h"
#include "storm/exceptions/InvalidPropertyException.h"
#include "storm/exceptions/NotImplementedException.h"
#include "storm/modelchecker/helper/infinitehorizon/SparseNondeterministicInfiniteHorizonHelper.h"
#include "storm/modelchecker/prctl/helper/BaierUpperRewardBoundsComputer.h"
#include "storm/modelchecker/rpatl/helper/internal/GameViHelper.h"
#include "storm/modelchecker/rpatl/helper/internal/SoundGameViHelper.h"
#include "storm/models/sparse/StandardRewardModel.h"
#include "storm/solver/MinMaxLinearEquationSolver.h"
#include "storm/solver/multiplier/Multiplier.h"
#include "storm/storage/MaximalEndComponentDecomposition.h"
#include "storm/storage/Scheduler.h"
#include "storm/utility/SignalHandler.h"
#include "storm/utility/constants.h"
#include "storm/utility/graph.h"
#include "storm/utility/vector.h"

namespace storm {
namespace modelchecker {
namespace helper {

template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> SparseSmgRpatlHelper<ValueType>::computeUntilProbabilities(
    Environment const& env, storm::solver::SolveGoal<ValueType>&& goal, storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
    storm::storage::SparseMatrix<ValueType> const& backwardTransitions, storm::storage::BitVector const& phiStates,
    storm::storage::BitVector const& psiStates, bool qualitative, storm::storage::BitVector statesOfCoalition, bool produceScheduler,
    ModelCheckerHint const& hint) {
    auto solverEnv = env;
    solverEnv.solver().minMax().setMethod(storm::solver::MinMaxMethod::ValueIteration, false);

    storm::storage::BitVector relevantStates = phiStates & ~psiStates;
    std::vector<ValueType> x(relevantStates.getNumberOfSetBits(), storm::utility::zero<ValueType>());
    std::vector<ValueType> result(transitionMatrix.getRowGroupCount(), storm::utility::zero<ValueType>());
    std::vector<ValueType> b = transitionMatrix.getConstrainedRowGroupSumVector(relevantStates, psiStates);
    std::vector<ValueType> constrainedChoiceValues(b.size(), storm::utility::zero<ValueType>());
    std::unique_ptr<storm::storage::Scheduler<ValueType>> scheduler;

    storm::storage::BitVector clippedStatesOfCoalition(relevantStates.getNumberOfSetBits());
    clippedStatesOfCoalition.setClippedStates(relevantStates, statesOfCoalition);

    if (!relevantStates.empty()) {
        storm::storage::SparseMatrix<ValueType> submatrix = transitionMatrix.getSubmatrix(true, relevantStates, relevantStates, false);
        storm::modelchecker::helper::internal::GameViHelper<ValueType> viHelper(submatrix, clippedStatesOfCoalition);
        if (produceScheduler) {
            viHelper.setProduceScheduler(true);
        }
        viHelper.performValueIteration(solverEnv, x, b, goal.direction(), constrainedChoiceValues);
        viHelper.fillChoiceValuesVector(constrainedChoiceValues, relevantStates, transitionMatrix.getRowGroupIndices());

        if (produceScheduler) {
            scheduler = std::make_unique<storm::storage::Scheduler<ValueType>>(expandScheduler(viHelper.extractScheduler(), psiStates, ~phiStates));
        }
    }

    storm::utility::vector::setVectorValues(result, relevantStates, x);
    storm::utility::vector::setVectorValues(result, psiStates, storm::utility::one<ValueType>());
    return SMGSparseModelCheckingHelperReturnType<ValueType>(std::move(result), std::move(relevantStates), std::move(scheduler),
                                                             std::move(constrainedChoiceValues));
}

template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> SparseSmgRpatlHelper<ValueType>::computeUntilProbabilitiesSound(
    Environment const& env, storm::solver::SolveGoal<ValueType>&& goal, storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
    storm::storage::SparseMatrix<ValueType> const& backwardTransitions, storm::storage::BitVector const& phiStates,
    storm::storage::BitVector const& psiStates, bool qualitative, storm::storage::BitVector statesOfCoalition, bool produceScheduler,
    ModelCheckerHint const& hint) {
    storm::storage::BitVector probGreater0 = storm::utility::graph::performProbGreater0(backwardTransitions, phiStates, psiStates);
    std::unique_ptr<storm::storage::Scheduler<ValueType>> scheduler;
    storm::storage::BitVector relevantStates = phiStates | psiStates;

    // xL initialized to 1 for psiStates, 0 elsewhere (clipped to relevantStates)
    std::vector<ValueType> xL(transitionMatrix.getRowGroupCount(), storm::utility::zero<ValueType>());
    for (uint64_t s = 0; s < xL.size(); ++s) {
        if (psiStates[s])
            xL[s] = storm::utility::one<ValueType>();
    }
    size_t i = 0;
    xL.erase(std::remove_if(xL.begin(), xL.end(), [&relevantStates, &i](const ValueType&) { return !relevantStates[i++]; }), xL.end());
    xL.resize(relevantStates.getNumberOfSetBits());

    // xU initialized to 1 for states with prob > 0, 0 elsewhere (clipped to relevantStates)
    std::vector<ValueType> xU(transitionMatrix.getRowGroupCount(), storm::utility::zero<ValueType>());
    for (uint64_t s = 0; s < xU.size(); ++s) {
        if (probGreater0[s])
            xU[s] = storm::utility::one<ValueType>();
    }
    i = 0;
    xU.erase(std::remove_if(xU.begin(), xU.end(), [&relevantStates, &i](const ValueType&) { return !relevantStates[i++]; }), xU.end());
    xU.resize(relevantStates.getNumberOfSetBits());

    storm::storage::BitVector clippedPsiStates(relevantStates.getNumberOfSetBits());
    clippedPsiStates.setClippedStates(relevantStates, psiStates);

    std::vector<ValueType> b = transitionMatrix.getConstrainedRowGroupSumVector(relevantStates, psiStates);
    std::vector<ValueType> result(transitionMatrix.getRowGroupCount(), storm::utility::zero<ValueType>());

    storm::storage::BitVector clippedStatesOfCoalition(relevantStates.getNumberOfSetBits());
    clippedStatesOfCoalition.setClippedStates(relevantStates, statesOfCoalition);
    std::vector<ValueType> constrainedChoiceValues(b.size(), storm::utility::zero<ValueType>());

    if (!relevantStates.empty()) {
        storm::storage::SparseMatrix<ValueType> submatrix = transitionMatrix.getSubmatrix(true, relevantStates, relevantStates, false);
        storm::modelchecker::helper::internal::SoundGameViHelper<ValueType> viHelper(submatrix, submatrix.transpose(), b, clippedStatesOfCoalition,
                                                                                     clippedPsiStates, goal.direction());
        if (produceScheduler) {
            viHelper.setProduceScheduler(true);
        }
        viHelper.performValueIteration(env, xL, xU, goal.direction(), constrainedChoiceValues);
        viHelper.fillChoiceValuesVector(constrainedChoiceValues, relevantStates, transitionMatrix.getRowGroupIndices());
        storm::utility::vector::setVectorValues(result, relevantStates, xL);

        if (produceScheduler) {
            scheduler = std::make_unique<storm::storage::Scheduler<ValueType>>(expandScheduler(viHelper.extractScheduler(), psiStates, ~phiStates, true));
        }
    }

    return SMGSparseModelCheckingHelperReturnType<ValueType>(std::move(result), std::move(relevantStates), std::move(scheduler),
                                                             std::move(constrainedChoiceValues));
}

template<typename ValueType>
storm::storage::Scheduler<ValueType> SparseSmgRpatlHelper<ValueType>::expandScheduler(storm::storage::Scheduler<ValueType> scheduler,
                                                                                       storm::storage::BitVector psiStates,
                                                                                       storm::storage::BitVector notPhiStates, bool sound) {
    storm::storage::Scheduler<ValueType> completeScheduler(psiStates.size());
    uint_fast64_t maybeStatesCounter = 0;
    uint schedulerSize = psiStates.size();
    for (uint stateCounter = 0; stateCounter < schedulerSize; ++stateCounter) {
        if (psiStates.get(stateCounter)) {
            completeScheduler.setChoice(0, stateCounter);
            if (sound) {
                ++maybeStatesCounter;
            }
        } else if (notPhiStates.get(stateCounter)) {
            completeScheduler.setChoice(0, stateCounter);
        } else {
            completeScheduler.setChoice(scheduler.getChoice(maybeStatesCounter), stateCounter);
            ++maybeStatesCounter;
        }
    }
    return completeScheduler;
}

template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> SparseSmgRpatlHelper<ValueType>::computeGloballyProbabilities(
    Environment const& env, storm::solver::SolveGoal<ValueType>&& goal, storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
    storm::storage::SparseMatrix<ValueType> const& backwardTransitions, storm::storage::BitVector const& psiStates, bool qualitative,
    storm::storage::BitVector statesOfCoalition, bool produceScheduler, ModelCheckerHint const& hint) {
    storm::storage::BitVector notPsiStates = ~psiStates;
    goal.oneMinus();

    if (env.solver().isForceSoundness()) {
        auto result = computeUntilProbabilitiesSound(env, std::move(goal), transitionMatrix, backwardTransitions,
                                                     storm::storage::BitVector(transitionMatrix.getRowGroupCount(), true), notPsiStates, qualitative,
                                                     statesOfCoalition, produceScheduler, hint);
        for (auto& element : result.values)
            element = storm::utility::one<ValueType>() - element;
        for (auto& element : result.choiceValues)
            element = storm::utility::one<ValueType>() - element;
        return result;
    }

    auto result = computeUntilProbabilities(env, std::move(goal), transitionMatrix, backwardTransitions,
                                            storm::storage::BitVector(transitionMatrix.getRowGroupCount(), true), notPsiStates, qualitative,
                                            statesOfCoalition, produceScheduler, hint);
    for (auto& element : result.values)
        element = storm::utility::one<ValueType>() - element;
    for (auto& element : result.choiceValues)
        element = storm::utility::one<ValueType>() - element;
    return result;
}

template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> SparseSmgRpatlHelper<ValueType>::computeNextProbabilities(
    Environment const& env, storm::solver::SolveGoal<ValueType>&& goal, storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
    storm::storage::SparseMatrix<ValueType> const& backwardTransitions, storm::storage::BitVector const& psiStates, bool qualitative,
    storm::storage::BitVector statesOfCoalition, bool produceScheduler, ModelCheckerHint const& hint) {
    std::vector<ValueType> result(transitionMatrix.getRowGroupCount(), storm::utility::zero<ValueType>());
    storm::storage::BitVector allStates(transitionMatrix.getRowGroupCount(), true);
    std::vector<ValueType> b = transitionMatrix.getConstrainedRowGroupSumVector(allStates, psiStates);

    if (produceScheduler) {
        STORM_LOG_WARN("Next formula does not expect that produceScheduler is set to true.");
    }

    storm::storage::BitVector const minimizerStates =
        goal.direction() == storm::solver::OptimizationDirection::Maximize ? ~statesOfCoalition : statesOfCoalition;
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();
    for (uint64_t state = 0; state < result.size(); ++state) {
        auto const begin = b.begin() + rowGroupIndices[state];
        auto const end = b.begin() + rowGroupIndices[state + 1];
        result[state] = minimizerStates.get(state) ? *std::min_element(begin, end) : *std::max_element(begin, end);
    }

    return SMGSparseModelCheckingHelperReturnType<ValueType>(std::move(result), std::move(allStates), nullptr, std::move(b));
}

template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> SparseSmgRpatlHelper<ValueType>::computeBoundedUntilProbabilities(
    Environment const& env, storm::solver::SolveGoal<ValueType>&& goal, storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
    storm::storage::SparseMatrix<ValueType> const& backwardTransitions, storm::storage::BitVector const& phiStates,
    storm::storage::BitVector const& psiStates, bool qualitative, storm::storage::BitVector statesOfCoalition, bool produceScheduler,
    ModelCheckerHint const& hint, uint64_t lowerBound, uint64_t upperBound) {
    STORM_LOG_THROW(lowerBound <= upperBound, storm::exceptions::InvalidPropertyException, "The lower step bound must not exceed the upper step bound.");
    if (produceScheduler) {
        STORM_LOG_WARN("Bounded until formula does not expect that produceScheduler is set to true.");
    }

    uint64_t const numberOfStates = transitionMatrix.getRowGroupCount();
    storm::storage::BitVector const minimizerStates =
        goal.direction() == storm::solver::OptimizationDirection::Maximize ? ~statesOfCoalition : statesOfCoalition;
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();
    auto multiplier = storm::solver::MultiplierFactory<ValueType>().create(env, transitionMatrix);

    std::vector<ValueType> values(numberOfStates, storm::utility::zero<ValueType>());
    storm::utility::vector::setVectorValues(values, psiStates, storm::utility::one<ValueType>());
    std::vector<ValueType> newValues(numberOfStates, storm::utility::zero<ValueType>());
    std::vector<ValueType> choiceValues(transitionMatrix.getRowCount(), storm::utility::zero<ValueType>());

    auto fixStateValue = [&](uint64_t state, std::vector<ValueType>& stateValues, ValueType const& value) {
        stateValues[state] = value;
        std::fill(choiceValues.begin() + rowGroupIndices[state], choiceValues.begin() + rowGroupIndices[state + 1], value);
    };

    auto performStep = [&](bool psiIsAbsorbing) {
        multiplier->multiply(env, values, nullptr, choiceValues);
        for (uint64_t state = 0; state < numberOfStates; ++state) {
            if (psiIsAbsorbing && psiStates.get(state)) {
                fixStateValue(state, newValues, storm::utility::one<ValueType>());
            } else if (!phiStates.get(state)) {
                fixStateValue(state, newValues, storm::utility::zero<ValueType>());
            } else {
                auto const begin = choiceValues.begin() + rowGroupIndices[state];
                auto const end = choiceValues.begin() + rowGroupIndices[state + 1];
                newValues[state] = minimizerStates.get(state) ? *std::min_element(begin, end) : *std::max_element(begin, end);
            }
        }
        values.swap(newValues);
    };

    if (upperBound == 0) {
        for (uint64_t state = 0; state < numberOfStates; ++state) {
            std::fill(choiceValues.begin() + rowGroupIndices[state], choiceValues.begin() + rowGroupIndices[state + 1], values[state]);
        }
    }

    for (uint64_t step = 0; step < upperBound - lowerBound; ++step) {
        performStep(true);
    }
    for (uint64_t step = 0; step < lowerBound; ++step) {
        performStep(false);
    }

    storm::storage::BitVector allStates(numberOfStates, true);
    return SMGSparseModelCheckingHelperReturnType<ValueType>(std::move(values), std::move(allStates), nullptr, std::move(choiceValues));
}

namespace {

storm::storage::BitVector minimizerStatesOf(storm::solver::OptimizationDirection direction, storm::storage::BitVector const& statesOfCoalition) {
    return direction == storm::solver::OptimizationDirection::Maximize ? ~statesOfCoalition : statesOfCoalition;
}

template<typename ValueType>
std::vector<ValueType> getNonNegativeChoiceRewards(storm::models::sparse::StandardRewardModel<ValueType> const& rewardModel,
                                                   storm::storage::SparseMatrix<ValueType> const& transitionMatrix) {
    STORM_LOG_THROW(!rewardModel.hasNegativeRewards(), storm::exceptions::NotImplementedException, "Negative rewards are not supported on SMGs.");
    return rewardModel.getTotalRewardVector(transitionMatrix);
}

template<typename ValueType>
bool gapWithinPrecision(ValueType const& lower, ValueType const& upper, ValueType const& precision, bool relative) {
    ValueType const scale = relative ? std::max({storm::utility::abs(lower), storm::utility::abs(upper), precision}) : storm::utility::one<ValueType>();
    return upper - lower <= precision * scale;
}

template<typename ValueType>
storm::storage::BitVector computeProb1OfMinimizingPlayer(storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
                                                         storm::storage::SparseMatrix<ValueType> const& backwardTransitions,
                                                         storm::storage::BitVector const& minimizerStates, storm::storage::BitVector const& targetStates,
                                                         std::vector<uint64_t>* minimizerStrategy = nullptr) {
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();
    uint64_t const numberOfStates = transitionMatrix.getRowGroupCount();
    storm::storage::BitVector safeStates(numberOfStates, true);
    while (true) {
        storm::storage::BitVector reachedStates = targetStates;
        if (minimizerStrategy) {
            minimizerStrategy->assign(numberOfStates, std::numeric_limits<uint64_t>::max());
        }
        uint64_t qualifyingRow = 0;
        auto qualifies = [&](uint64_t state) {
            bool const isMinimizer = minimizerStates.get(state);
            for (uint64_t row = rowGroupIndices[state]; row < rowGroupIndices[state + 1]; ++row) {
                bool staysSafe = true;
                bool progresses = false;
                for (auto const& entry : transitionMatrix.getRow(row)) {
                    staysSafe = staysSafe && safeStates.get(entry.getColumn());
                    progresses = progresses || reachedStates.get(entry.getColumn());
                }
                bool const rowQualifies = staysSafe && progresses;
                if (isMinimizer && rowQualifies) {
                    qualifyingRow = row;
                    return true;
                }
                if (!isMinimizer && !rowQualifies) {
                    return false;
                }
            }
            return !isMinimizer;
        };

        storm::storage::BitVector queued(numberOfStates, false);
        std::vector<uint64_t> worklist;
        for (uint64_t state = 0; state < numberOfStates; ++state) {
            if (!reachedStates.get(state) && safeStates.get(state)) {
                queued.set(state);
                worklist.push_back(state);
            }
        }
        while (!worklist.empty()) {
            uint64_t const state = worklist.back();
            worklist.pop_back();
            queued.set(state, false);
            if (reachedStates.get(state) || !qualifies(state)) {
                continue;
            }
            reachedStates.set(state);
            if (minimizerStrategy && minimizerStates.get(state)) {
                (*minimizerStrategy)[state] = qualifyingRow;
            }
            for (auto const& predecessor : backwardTransitions.getRow(state)) {
                uint64_t const source = predecessor.getColumn();
                if (!reachedStates.get(source) && safeStates.get(source) && !queued.get(source)) {
                    queued.set(source);
                    worklist.push_back(source);
                }
            }
        }
        if (reachedStates == safeStates) {
            return safeStates;
        }
        safeStates = reachedStates;
    }
}

template<typename ValueType>
storm::storage::BitVector computeZeroRewardClosedStates(storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
                                                        storm::storage::SparseMatrix<ValueType> const& backwardTransitions,
                                                        std::vector<ValueType> const& choiceRewards, storm::storage::BitVector const& existentialStates,
                                                        storm::storage::BitVector candidateStates) {
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();
    uint64_t const numberOfStates = transitionMatrix.getRowGroupCount();
    auto keepState = [&](uint64_t state) {
        bool const isExistential = existentialStates.get(state);
        for (uint64_t row = rowGroupIndices[state]; row < rowGroupIndices[state + 1]; ++row) {
            bool rowIsClosed = storm::utility::isZero(choiceRewards[row]);
            for (auto const& entry : transitionMatrix.getRow(row)) {
                rowIsClosed = rowIsClosed && candidateStates.get(entry.getColumn());
            }
            if (isExistential && rowIsClosed) {
                return true;
            }
            if (!isExistential && !rowIsClosed) {
                return false;
            }
        }
        return !isExistential;
    };

    storm::storage::BitVector queued = candidateStates;
    std::vector<uint64_t> worklist(candidateStates.begin(), candidateStates.end());
    while (!worklist.empty()) {
        uint64_t const state = worklist.back();
        worklist.pop_back();
        queued.set(state, false);
        if (!candidateStates.get(state) || keepState(state)) {
            continue;
        }
        candidateStates.set(state, false);
        for (auto const& predecessor : backwardTransitions.getRow(state)) {
            uint64_t const source = predecessor.getColumn();
            if (candidateStates.get(source) && !queued.get(source)) {
                queued.set(source);
                worklist.push_back(source);
            }
        }
    }
    return candidateStates;
}

template<typename ValueType>
uint64_t selectBestRow(std::vector<uint64_t> const& rowGroupIndices, storm::storage::BitVector const& allowedRows, std::vector<ValueType> const& choiceValues,
                       uint64_t state, bool isMinimizer) {
    uint64_t best = rowGroupIndices[state + 1];
    for (uint64_t row = rowGroupIndices[state]; row < rowGroupIndices[state + 1]; ++row) {
        if (!allowedRows.get(row)) {
            continue;
        }
        if (best == rowGroupIndices[state + 1] || (isMinimizer ? choiceValues[row] < choiceValues[best] : choiceValues[row] > choiceValues[best])) {
            best = row;
        }
    }
    return best;
}

template<typename ValueType>
ValueType computeRewardUpperBound(storm::storage::SparseMatrix<ValueType> const& transitionMatrix, std::vector<ValueType> const& choiceRewards,
                                  storm::storage::BitVector const& minimizerStates, storm::storage::BitVector const& targetStates,
                                  storm::storage::BitVector const& relevantStates, std::vector<uint64_t> const& minimizerStrategy) {
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();
    storm::storage::BitVector keptRows(transitionMatrix.getRowCount(), false);
    std::vector<ValueType> keptRewards;
    for (uint64_t state : relevantStates) {
        if (minimizerStates.get(state)) {
            keptRows.set(minimizerStrategy[state]);
            keptRewards.push_back(choiceRewards[minimizerStrategy[state]]);
        } else {
            for (uint64_t row = rowGroupIndices[state]; row < rowGroupIndices[state + 1]; ++row) {
                keptRows.set(row);
                keptRewards.push_back(choiceRewards[row]);
            }
        }
    }
    auto const inducedMdp = transitionMatrix.restrictRows(keptRows, true);
    auto const submatrix = inducedMdp.getSubmatrix(true, relevantStates, relevantStates, false);
    std::vector<ValueType> const oneStepTargetProbabilities = inducedMdp.getConstrainedRowGroupSumVector(relevantStates, targetStates);
    storm::modelchecker::helper::BaierUpperRewardBoundsComputer<ValueType> baier(submatrix, oneStepTargetProbabilities);
    return baier.computeTotalRewardBounds(keptRewards).upper;
}

/*!
 * Bounded value iteration for reachability rewards where the target must be reached (reward infinity otherwise), following Kretinsky, Meggendorfer and
 * Weininger (LICS 2023) for this objective. The game must be in canonical form: finite values everywhere on relevantStates and no allowed row of a
 * minimizer leaves finiteStates. Lower bounds iterate from 0 and are inflated at the zero-reward end components of the minimizer's induced MDP, upper
 * bounds iterate from an a-priori bound.
 */
template<typename ValueType>
std::vector<ValueType> computeSoundRewardValues(Environment const& env, storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
                                                storm::storage::SparseMatrix<ValueType> const& backwardTransitions, std::vector<ValueType> const& choiceRewards,
                                                storm::storage::BitVector const& minimizerStates, storm::storage::BitVector const& finiteStates,
                                                storm::storage::BitVector const& targetStates, storm::storage::BitVector const& relevantStates,
                                                storm::storage::BitVector const& allowedRows, std::vector<uint64_t> const& minimizerStrategy) {
    uint64_t const numberOfStates = transitionMatrix.getRowGroupCount();
    uint64_t const numberOfRows = transitionMatrix.getRowCount();
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();

    std::vector<ValueType> lower(numberOfStates, storm::utility::zero<ValueType>());
    for (uint64_t state : ~finiteStates) {
        lower[state] = storm::utility::infinity<ValueType>();
    }
    if (relevantStates.empty()) {
        return lower;
    }
    std::vector<ValueType> upperIterate = lower;
    ValueType const upperBound = computeRewardUpperBound(transitionMatrix, choiceRewards, minimizerStates, targetStates, relevantStates, minimizerStrategy);
    for (uint64_t state : relevantStates) {
        upperIterate[state] = upperBound;
    }
    std::vector<ValueType> upper = upperIterate;
    std::vector<ValueType> newLower = lower;
    std::vector<ValueType> newUpperIterate = upperIterate;
    std::vector<ValueType> lowerChoices(numberOfRows, storm::utility::zero<ValueType>());
    std::vector<ValueType> upperChoices(numberOfRows, storm::utility::zero<ValueType>());
    auto multiplier = storm::solver::MultiplierFactory<ValueType>().create(env, transitionMatrix);

    storm::storage::BitVector zeroRewardRows(numberOfRows, false);
    for (uint64_t state : relevantStates) {
        for (uint64_t row = rowGroupIndices[state]; row < rowGroupIndices[state + 1]; ++row) {
            zeroRewardRows.set(row, allowedRows.get(row) && storm::utility::isZero(choiceRewards[row]));
        }
    }
    std::vector<uint64_t> maximizerRow(numberOfStates);
    for (uint64_t state = 0; state < numberOfStates; ++state) {
        maximizerRow[state] = rowGroupIndices[state];
    }
    storm::storage::BitVector endComponentRows(numberOfRows, false);
    storm::storage::MaximalEndComponentDecomposition<ValueType> endComponents;
    bool endComponentsKnown = false;

    ValueType const precision = storm::utility::convertNumber<ValueType>(env.solver().game().getPrecision());
    bool const relative = env.solver().game().getRelativeTerminationCriterion();
    uint64_t const maxIter = env.solver().game().getMaximalNumberOfIterations();
    auto const converged = [&]() {
        for (uint64_t state : relevantStates) {
            if (!gapWithinPrecision(lower[state], upper[state], precision, relative)) {
                return false;
            }
        }
        return true;
    };

    uint64_t iter = 0;
    while (iter < maxIter && !converged()) {
        multiplier->multiply(env, lower, &choiceRewards, lowerChoices);
        multiplier->multiply(env, upperIterate, &choiceRewards, upperChoices);

        // Strategy recommender: the maximizer keeps its row unless another row is strictly better for the upper iterates.
        for (uint64_t state : relevantStates) {
            if (minimizerStates.get(state)) {
                continue;
            }
            uint64_t const best = selectBestRow(rowGroupIndices, allowedRows, upperChoices, state, false);
            if (upperChoices[best] > upperChoices[maximizerRow[state]]) {
                maximizerRow[state] = best;
            }
        }
        storm::storage::BitVector currentEndComponentRows = zeroRewardRows;
        for (uint64_t state : relevantStates) {
            if (minimizerStates.get(state)) {
                continue;
            }
            for (uint64_t row = rowGroupIndices[state]; row < rowGroupIndices[state + 1]; ++row) {
                if (row != maximizerRow[state]) {
                    currentEndComponentRows.set(row, false);
                }
            }
        }
        if (!endComponentsKnown || currentEndComponentRows != endComponentRows) {
            endComponentRows = std::move(currentEndComponentRows);
            endComponents = storm::storage::MaximalEndComponentDecomposition<ValueType>(transitionMatrix, backwardTransitions, relevantStates, endComponentRows);
            endComponentsKnown = true;
        }

        for (uint64_t state : relevantStates) {
            bool const isMinimizer = minimizerStates.get(state);
            newLower[state] = lowerChoices[selectBestRow(rowGroupIndices, allowedRows, lowerChoices, state, isMinimizer)];
            newUpperIterate[state] = upperChoices[selectBestRow(rowGroupIndices, allowedRows, upperChoices, state, isMinimizer)];
        }

        // Staying in a zero-reward end component forever means never reaching the target, so the minimizer has to leave it eventually.
        for (auto const& endComponent : endComponents) {
            ValueType bestExit = storm::utility::infinity<ValueType>();
            for (uint64_t state : endComponent.getStateSet()) {
                if (!minimizerStates.get(state)) {
                    continue;
                }
                for (uint64_t row = rowGroupIndices[state]; row < rowGroupIndices[state + 1]; ++row) {
                    if (allowedRows.get(row) && !endComponent.containsChoice(state, row)) {
                        bestExit = std::min(bestExit, lowerChoices[row]);
                    }
                }
            }
            if (storm::utility::isInfinity(bestExit)) {
                continue;
            }
            for (uint64_t state : endComponent.getStateSet()) {
                newLower[state] = std::max(newLower[state], bestExit);
            }
        }

        for (uint64_t state : relevantStates) {
            lower[state] = std::max(lower[state], newLower[state]);
            upper[state] = std::min(upper[state], newUpperIterate[state]);
        }
        upperIterate.swap(newUpperIterate);
        if (storm::utility::resources::isTerminate()) {
            break;
        }
        ++iter;
    }
    STORM_LOG_THROW(converged() || storm::utility::resources::isTerminate(), storm::exceptions::PrecisionExceededException,
                    "Bounded value iteration for rewards did not reach the requested precision within " << maxIter << " iterations.");

    std::vector<ValueType> values = lower;
    for (uint64_t state : relevantStates) {
        values[state] = (lower[state] + upper[state]) / storm::utility::convertNumber<ValueType>(2.0);
    }
    return values;
}

template<typename ValueType>
storm::storage::BitVector computeAllowedRewardRows(storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
                                                   storm::storage::BitVector const& minimizerStates, storm::storage::BitVector const& finiteStates,
                                                   storm::storage::BitVector const& relevantStates) {
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();
    storm::storage::BitVector allowedRows(transitionMatrix.getRowCount(), true);
    for (uint64_t state : relevantStates) {
        if (!minimizerStates.get(state)) {
            continue;
        }
        for (uint64_t row = rowGroupIndices[state]; row < rowGroupIndices[state + 1]; ++row) {
            for (auto const& entry : transitionMatrix.getRow(row)) {
                if (!finiteStates.get(entry.getColumn())) {
                    allowedRows.set(row, false);
                    break;
                }
            }
        }
    }
    return allowedRows;
}

template<typename ValueType>
std::vector<ValueType> computeDefaultRewardValues(Environment const& env, storm::solver::Multiplier<ValueType> const& multiplier,
                                                  storm::storage::SparseMatrix<ValueType> const& transitionMatrix, std::vector<ValueType> const& choiceRewards,
                                                  storm::storage::BitVector const& minimizerStates, storm::storage::BitVector const& finiteStates,
                                                  storm::storage::BitVector const& relevantStates, storm::storage::BitVector const& allowedRows) {
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();
    std::vector<ValueType> values(transitionMatrix.getRowGroupCount(), storm::utility::zero<ValueType>());
    for (uint64_t state : ~finiteStates) {
        values[state] = storm::utility::infinity<ValueType>();
    }
    std::vector<ValueType> newValues = values;
    std::vector<ValueType> choiceValues(transitionMatrix.getRowCount(), storm::utility::zero<ValueType>());

    ValueType const precision = storm::utility::convertNumber<ValueType>(env.solver().game().getPrecision());
    bool const relative = env.solver().game().getRelativeTerminationCriterion();
    uint64_t const maxIter = env.solver().game().getMaximalNumberOfIterations();
    bool converged = relevantStates.empty();
    uint64_t iter = 0;
    while (!converged && iter < maxIter) {
        multiplier.multiply(env, values, &choiceRewards, choiceValues);
        for (uint64_t state : relevantStates) {
            newValues[state] = choiceValues[selectBestRow(rowGroupIndices, allowedRows, choiceValues, state, minimizerStates.get(state))];
        }
        converged = true;
        for (uint64_t state : relevantStates) {
            if (!storm::utility::vector::equalModuloPrecision<ValueType>(values[state], newValues[state], precision, relative)) {
                converged = false;
                break;
            }
        }
        values.swap(newValues);
        if (storm::utility::resources::isTerminate()) {
            break;
        }
        ++iter;
    }
    STORM_LOG_WARN_COND(converged || storm::utility::resources::isTerminate(),
                        "Game value iteration for rewards did not converge within " << maxIter << " iterations. The result is not guaranteed to be precise.");
    return values;
}

template<typename ValueType>
std::unique_ptr<storm::storage::Scheduler<ValueType>> extractRewardScheduler(
    Environment const& env, storm::storage::SparseMatrix<ValueType> const& transitionMatrix, std::vector<ValueType> const& choiceRewards,
    std::vector<ValueType> const& choiceValues, storm::storage::BitVector const& minimizerStates, storm::storage::BitVector const& relevantStates,
    storm::storage::BitVector const& targetStates, storm::storage::BitVector const& allowedRows, std::vector<uint64_t> const& minimizerStrategy, bool sound) {
    uint64_t const numberOfStates = transitionMatrix.getRowGroupCount();
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();
    auto scheduler = std::make_unique<storm::storage::Scheduler<ValueType>>(numberOfStates);
    ValueType const schedulerPrecision = storm::utility::convertNumber<ValueType>(env.solver().game().getPrecision());
    bool const relative = env.solver().game().getRelativeTerminationCriterion();
    for (uint64_t state = 0; state < numberOfStates; ++state) {
        uint64_t row = rowGroupIndices[state];
        if (relevantStates.get(state)) {
            row = selectBestRow(rowGroupIndices, allowedRows, choiceValues, state, minimizerStates.get(state));
            if (sound && minimizerStates.get(state)) {
                uint64_t const attractorRow = minimizerStrategy[state];
                ValueType const tolerance = relative ? schedulerPrecision * storm::utility::abs(choiceValues[row]) : schedulerPrecision;
                if (allowedRows.get(attractorRow) && choiceValues[attractorRow] <= choiceValues[row] + tolerance) {
                    row = attractorRow;
                }
            }
        } else if (targetStates.get(state) && minimizerStates.get(state)) {
            for (uint64_t candidate = rowGroupIndices[state]; candidate < rowGroupIndices[state + 1]; ++candidate) {
                bool closed = storm::utility::isZero(choiceRewards[candidate]);
                for (auto const& entry : transitionMatrix.getRow(candidate)) {
                    closed = closed && targetStates.get(entry.getColumn());
                }
                if (closed) {
                    row = candidate;
                    break;
                }
            }
        }
        scheduler->setChoice(row - rowGroupIndices[state], state);
    }
    return scheduler;
}

template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> computeReachabilityRewardsOfGame(Environment const& env, storm::solver::OptimizationDirection direction,
                                                                                   storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
                                                                                   std::vector<ValueType> const& choiceRewards,
                                                                                   storm::storage::BitVector const& targetStates,
                                                                                   storm::storage::BitVector const& statesOfCoalition,
                                                                                   bool produceScheduler) {
    uint64_t const numberOfStates = transitionMatrix.getRowGroupCount();
    storm::storage::BitVector const minimizerStates = minimizerStatesOf(direction, statesOfCoalition);

    auto const backwardTransitions = transitionMatrix.transpose(true);
    std::vector<uint64_t> minimizerStrategy;
    storm::storage::BitVector const finiteStates =
        computeProb1OfMinimizingPlayer(transitionMatrix, backwardTransitions, minimizerStates, targetStates, &minimizerStrategy);
    storm::storage::BitVector relevantStates = finiteStates & ~targetStates;
    bool const sound = env.solver().isForceSoundness();
    STORM_LOG_THROW(sound || computeZeroRewardClosedStates(transitionMatrix, backwardTransitions, choiceRewards,
                                                           storm::storage::BitVector(numberOfStates, true), relevantStates)
                                 .empty(),
                    storm::exceptions::NotImplementedException,
                    "The minimizing player can stay in a cycle of zero reward. Such properties are only supported in sound mode on SMGs.");

    storm::storage::BitVector const allowedRows = computeAllowedRewardRows(transitionMatrix, minimizerStates, finiteStates, relevantStates);

    auto multiplier = storm::solver::MultiplierFactory<ValueType>().create(env, transitionMatrix);
    std::vector<ValueType> values =
        sound ? computeSoundRewardValues(env, transitionMatrix, backwardTransitions, choiceRewards, minimizerStates, finiteStates, targetStates, relevantStates,
                                         allowedRows, minimizerStrategy)
              : computeDefaultRewardValues(env, *multiplier, transitionMatrix, choiceRewards, minimizerStates, finiteStates, relevantStates, allowedRows);
    std::vector<ValueType> choiceValues(transitionMatrix.getRowCount(), storm::utility::zero<ValueType>());
    multiplier->multiply(env, values, &choiceRewards, choiceValues);

    std::unique_ptr<storm::storage::Scheduler<ValueType>> scheduler;
    if (produceScheduler) {
        scheduler = extractRewardScheduler(env, transitionMatrix, choiceRewards, choiceValues, minimizerStates, relevantStates, targetStates, allowedRows,
                                           minimizerStrategy, sound);
    }
    return SMGSparseModelCheckingHelperReturnType<ValueType>(std::move(values), std::move(relevantStates), std::move(scheduler), std::move(choiceValues));
}

/*!
 * Bounded value iteration for the long run average reward (mean payoff) following Kretinsky, Meggendorfer and Weininger (LICS 2023, Algorithm 1).
 * Classic value iteration on the accumulated reward only serves as a strategy recommender. The recommended strategy of one player is fixed, which
 * turns the game into an MDP whose long run average values bound the game value from one side. The MDPs are solved at exponentially spaced
 * iterations and only if the recommended strategy changed. The bounds are as precise as the MDP long run average solver.
 */
template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> computeLongRunAverageOfGame(Environment const& env, storm::solver::OptimizationDirection direction,
                                                                              storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
                                                                              std::vector<ValueType> const& choiceRewards,
                                                                              storm::storage::BitVector const& statesOfCoalition, bool produceScheduler) {
    uint64_t const numberOfStates = transitionMatrix.getRowGroupCount();
    uint64_t const numberOfRows = transitionMatrix.getRowCount();
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();
    storm::storage::BitVector const minimizerStates = minimizerStatesOf(direction, statesOfCoalition);

    auto const& lraEnv = env.solver().lra();
    ValueType const precision = storm::utility::convertNumber<ValueType>(lraEnv.getPrecision());
    bool const relative = lraEnv.getRelativeTerminationCriterion();
    uint64_t const maxIter = lraEnv.isMaximalIterationCountSet() ? lraEnv.getMaximalIterationCount() : env.solver().game().getMaximalNumberOfIterations();
    Environment innerEnv = env;
    innerEnv.solver().lra().setPrecision(lraEnv.getPrecision() / storm::utility::convertNumber<storm::RationalNumber>(2.0));

    std::vector<ValueType> lower(numberOfStates, *std::min_element(choiceRewards.begin(), choiceRewards.end()));
    std::vector<ValueType> upper(numberOfStates, *std::max_element(choiceRewards.begin(), choiceRewards.end()));
    std::vector<ValueType> x(numberOfStates, storm::utility::zero<ValueType>());
    std::vector<ValueType> newX = x;
    std::vector<ValueType> choiceValues(numberOfRows, storm::utility::zero<ValueType>());
    std::vector<uint64_t> strategy(numberOfStates);
    for (uint64_t state = 0; state < numberOfStates; ++state) {
        strategy[state] = rowGroupIndices[state];
    }
    auto multiplier = storm::solver::MultiplierFactory<ValueType>().create(env, transitionMatrix);

    storm::storage::BitVector solvedRows[2] = {storm::storage::BitVector(numberOfRows, false), storm::storage::BitVector(numberOfRows, false)};
    bool solvedBefore[2] = {false, false};
    auto const updateBound = [&](bool fixMaximizer) {
        storm::storage::BitVector keptRows(numberOfRows, true);
        for (uint64_t state = 0; state < numberOfStates; ++state) {
            if (minimizerStates.get(state) == fixMaximizer) {
                continue;
            }
            for (uint64_t row = rowGroupIndices[state]; row < rowGroupIndices[state + 1]; ++row) {
                if (row != strategy[state]) {
                    keptRows.set(row, false);
                }
            }
        }
        if (solvedBefore[fixMaximizer] && keptRows == solvedRows[fixMaximizer]) {
            return;
        }
        auto const restrictedMatrix = transitionMatrix.restrictRows(keptRows);
        std::vector<ValueType> const restrictedRewards = storm::utility::vector::filterVector(choiceRewards, keptRows);
        storm::modelchecker::helper::SparseNondeterministicInfiniteHorizonHelper<ValueType> mdpHelper(restrictedMatrix);
        mdpHelper.setOptimizationDirection(fixMaximizer ? storm::solver::OptimizationDirection::Minimize : storm::solver::OptimizationDirection::Maximize);
        std::vector<ValueType> const mdpValues = mdpHelper.computeLongRunAverageValues(innerEnv, nullptr, &restrictedRewards);
        for (uint64_t state = 0; state < numberOfStates; ++state) {
            if (fixMaximizer) {
                lower[state] = std::max(lower[state], mdpValues[state]);
            } else {
                upper[state] = std::min(upper[state], mdpValues[state]);
            }
        }
        solvedRows[fixMaximizer] = std::move(keptRows);
        solvedBefore[fixMaximizer] = true;
    };
    auto const converged = [&]() {
        for (uint64_t state = 0; state < numberOfStates; ++state) {
            if (!gapWithinPrecision(lower[state], upper[state], precision, relative)) {
                return false;
            }
        }
        return true;
    };

    uint64_t iter = 0;
    uint64_t nextBoundUpdate = 1;
    bool done = false;
    while (!done && iter < maxIter) {
        multiplier->multiply(env, x, &choiceRewards, choiceValues);
        for (uint64_t state = 0; state < numberOfStates; ++state) {
            bool const isMinimizer = minimizerStates.get(state);
            uint64_t best = rowGroupIndices[state];
            for (uint64_t row = rowGroupIndices[state] + 1; row < rowGroupIndices[state + 1]; ++row) {
                if (isMinimizer ? choiceValues[row] < choiceValues[best] : choiceValues[row] > choiceValues[best]) {
                    best = row;
                }
            }
            if (isMinimizer ? choiceValues[best] < choiceValues[strategy[state]] : choiceValues[best] > choiceValues[strategy[state]]) {
                strategy[state] = best;
            }
            newX[state] = choiceValues[best];
        }
        ValueType const offset = newX[0];
        for (ValueType& value : newX) {
            value -= offset;
        }
        x.swap(newX);
        ++iter;
        if (iter == nextBoundUpdate || iter == maxIter) {
            nextBoundUpdate *= 2;
            updateBound(true);
            updateBound(false);
            done = converged();
        }
        if (storm::utility::resources::isTerminate()) {
            break;
        }
    }
    bool const finished = done || storm::utility::resources::isTerminate();
    STORM_LOG_THROW(finished || !env.solver().isForceSoundness(), storm::exceptions::PrecisionExceededException,
                    "Bounded value iteration for long run average values did not reach the requested precision within " << maxIter << " iterations.");
    STORM_LOG_WARN_COND(finished,
                        "Long run average value iteration did not reach the requested precision within " << maxIter
                                                                                                         << " iterations. The result is not guaranteed to be precise.");

    std::vector<ValueType> values(numberOfStates);
    for (uint64_t state = 0; state < numberOfStates; ++state) {
        values[state] = (lower[state] + upper[state]) / storm::utility::convertNumber<ValueType>(2.0);
    }
    multiplier->multiply(env, values, nullptr, choiceValues);

    std::unique_ptr<storm::storage::Scheduler<ValueType>> scheduler;
    if (produceScheduler) {
        scheduler = std::make_unique<storm::storage::Scheduler<ValueType>>(numberOfStates);
        for (uint64_t state = 0; state < numberOfStates; ++state) {
            scheduler->setChoice(strategy[state] - rowGroupIndices[state], state);
        }
    }
    return SMGSparseModelCheckingHelperReturnType<ValueType>(std::move(values), storm::storage::BitVector(numberOfStates, true), std::move(scheduler),
                                                             std::move(choiceValues));
}

}  // namespace

template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> SparseSmgRpatlHelper<ValueType>::computeReachabilityRewards(
    Environment const& env, storm::solver::SolveGoal<ValueType>&& goal, storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
    storm::models::sparse::StandardRewardModel<ValueType> const& rewardModel, storm::storage::BitVector const& targetStates,
    storm::storage::BitVector statesOfCoalition, bool produceScheduler) {
    std::vector<ValueType> const choiceRewards = getNonNegativeChoiceRewards(rewardModel, transitionMatrix);
    return computeReachabilityRewardsOfGame(env, goal.direction(), transitionMatrix, choiceRewards, targetStates, statesOfCoalition, produceScheduler);
}

template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> SparseSmgRpatlHelper<ValueType>::computeTotalRewards(
    Environment const& env, storm::solver::SolveGoal<ValueType>&& goal, storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
    storm::models::sparse::StandardRewardModel<ValueType> const& rewardModel, storm::storage::BitVector statesOfCoalition, bool produceScheduler) {
    std::vector<ValueType> const choiceRewards = getNonNegativeChoiceRewards(rewardModel, transitionMatrix);
    storm::storage::BitVector const minimizerStates = minimizerStatesOf(goal.direction(), statesOfCoalition);
    auto const backwardTransitions = transitionMatrix.transpose(true);
    storm::storage::BitVector const allStates(transitionMatrix.getRowGroupCount(), true);
    storm::storage::BitVector const zeroRewardStates =
        computeZeroRewardClosedStates(transitionMatrix, backwardTransitions, choiceRewards, minimizerStates, allStates);
    STORM_LOG_THROW(computeZeroRewardClosedStates(transitionMatrix, backwardTransitions, choiceRewards, allStates, ~zeroRewardStates).empty(),
                    storm::exceptions::NotImplementedException,
                    "Total rewards on SMGs are not supported if the players can stay in a zero-reward cycle outside the region where the minimizer can "
                    "enforce zero reward.");
    return computeReachabilityRewardsOfGame(env, goal.direction(), transitionMatrix, choiceRewards, zeroRewardStates, statesOfCoalition, produceScheduler);
}

template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> SparseSmgRpatlHelper<ValueType>::computeCumulativeRewards(
    Environment const& env, storm::solver::SolveGoal<ValueType>&& goal, storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
    storm::models::sparse::StandardRewardModel<ValueType> const& rewardModel, storm::storage::BitVector statesOfCoalition, uint64_t stepBound,
    bool produceScheduler) {
    STORM_LOG_THROW(!produceScheduler, storm::exceptions::NotImplementedException,
                    "Schedulers for step-bounded cumulative rewards need memory and are not supported on SMGs (yet).");
    std::vector<ValueType> const choiceRewards = getNonNegativeChoiceRewards(rewardModel, transitionMatrix);
    uint64_t const numberOfStates = transitionMatrix.getRowGroupCount();
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();
    storm::storage::BitVector const minimizerStates = minimizerStatesOf(goal.direction(), statesOfCoalition);
    auto multiplier = storm::solver::MultiplierFactory<ValueType>().create(env, transitionMatrix);

    std::vector<ValueType> values(numberOfStates, storm::utility::zero<ValueType>());
    std::vector<ValueType> newValues(numberOfStates, storm::utility::zero<ValueType>());
    std::vector<ValueType> choiceValues(transitionMatrix.getRowCount(), storm::utility::zero<ValueType>());
    for (uint64_t step = 0; step < stepBound; ++step) {
        multiplier->multiply(env, values, &choiceRewards, choiceValues);
        for (uint64_t state = 0; state < numberOfStates; ++state) {
            auto const begin = choiceValues.begin() + rowGroupIndices[state];
            auto const end = choiceValues.begin() + rowGroupIndices[state + 1];
            newValues[state] = minimizerStates.get(state) ? *std::min_element(begin, end) : *std::max_element(begin, end);
        }
        values.swap(newValues);
        if (storm::utility::resources::isTerminate()) {
            break;
        }
    }

    storm::storage::BitVector allStates(numberOfStates, true);
    return SMGSparseModelCheckingHelperReturnType<ValueType>(std::move(values), std::move(allStates), nullptr, std::move(choiceValues));
}

template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> SparseSmgRpatlHelper<ValueType>::computeLongRunAverageRewards(
    Environment const& env, storm::solver::SolveGoal<ValueType>&& goal, storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
    storm::models::sparse::StandardRewardModel<ValueType> const& rewardModel, storm::storage::BitVector statesOfCoalition, bool produceScheduler) {
    std::vector<ValueType> const choiceRewards = rewardModel.getTotalRewardVector(transitionMatrix);
    return computeLongRunAverageOfGame(env, goal.direction(), transitionMatrix, choiceRewards, statesOfCoalition, produceScheduler);
}

template<typename ValueType>
SMGSparseModelCheckingHelperReturnType<ValueType> SparseSmgRpatlHelper<ValueType>::computeLongRunAverageProbabilities(
    Environment const& env, storm::solver::SolveGoal<ValueType>&& goal, storm::storage::SparseMatrix<ValueType> const& transitionMatrix,
    storm::storage::BitVector const& psiStates, storm::storage::BitVector statesOfCoalition, bool produceScheduler) {
    auto const& rowGroupIndices = transitionMatrix.getRowGroupIndices();
    std::vector<ValueType> choiceRewards(transitionMatrix.getRowCount(), storm::utility::zero<ValueType>());
    for (uint64_t state : psiStates) {
        std::fill(choiceRewards.begin() + rowGroupIndices[state], choiceRewards.begin() + rowGroupIndices[state + 1], storm::utility::one<ValueType>());
    }
    return computeLongRunAverageOfGame(env, goal.direction(), transitionMatrix, choiceRewards, statesOfCoalition, produceScheduler);
}

template class SparseSmgRpatlHelper<double>;
template class SparseSmgRpatlHelper<storm::RationalNumber>;

}  // namespace helper
}  // namespace modelchecker
}  // namespace storm
