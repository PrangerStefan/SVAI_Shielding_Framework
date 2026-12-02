#include "storm/models/symbolic/Smg.h"

#include <variant>

#include "storm/adapters/RationalFunctionAdapter.h"
#include "storm/exceptions/InvalidArgumentException.h"
#include "storm/models/symbolic/StandardRewardModel.h"
#include "storm/storage/dd/Add.h"
#include "storm/storage/dd/Bdd.h"
#include "storm/storage/dd/DdManager.h"
#include "storm/utility/macros.h"

namespace storm {
namespace models {
namespace symbolic {

template<storm::dd::DdType Type, typename ValueType>
Smg<Type, ValueType>::Smg(std::shared_ptr<storm::dd::DdManager<Type>> manager, storm::dd::Bdd<Type> reachableStates, storm::dd::Bdd<Type> initialStates,
                          storm::dd::Bdd<Type> deadlockStates, storm::dd::Add<Type, ValueType> transitionMatrix,
                          std::set<storm::expressions::Variable> const& rowVariables,
                          std::shared_ptr<storm::adapters::AddExpressionAdapter<Type, ValueType>> rowExpressionAdapter,
                          std::set<storm::expressions::Variable> const& columnVariables,
                          std::vector<std::pair<storm::expressions::Variable, storm::expressions::Variable>> const& rowColumnMetaVariablePairs,
                          std::set<storm::expressions::Variable> const& nondeterminismVariables,
                          std::map<std::string, storm::storage::PlayerIndex> const& playerNameToIndexMap,
                          std::map<storm::storage::PlayerIndex, storm::dd::Bdd<Type>> const& playerToStatesMap,
                          std::map<std::string, storm::expressions::Expression> labelToExpressionMap,
                          std::unordered_map<std::string, RewardModelType> const& rewardModels)
    : NondeterministicModel<Type, ValueType>(storm::models::ModelType::Smg, manager, reachableStates, initialStates, deadlockStates, transitionMatrix,
                                             rowVariables, rowExpressionAdapter, columnVariables, rowColumnMetaVariablePairs, nondeterminismVariables,
                                             labelToExpressionMap, rewardModels),
      playerNameToIndexMap(playerNameToIndexMap),
      playerToStatesMap(playerToStatesMap) {
    checkPlayerStates();
}

template<storm::dd::DdType Type, typename ValueType>
Smg<Type, ValueType>::Smg(std::shared_ptr<storm::dd::DdManager<Type>> manager, storm::dd::Bdd<Type> reachableStates, storm::dd::Bdd<Type> initialStates,
                          storm::dd::Bdd<Type> deadlockStates, storm::dd::Add<Type, ValueType> transitionMatrix,
                          std::set<storm::expressions::Variable> const& rowVariables, std::set<storm::expressions::Variable> const& columnVariables,
                          std::vector<std::pair<storm::expressions::Variable, storm::expressions::Variable>> const& rowColumnMetaVariablePairs,
                          std::set<storm::expressions::Variable> const& nondeterminismVariables,
                          std::map<std::string, storm::storage::PlayerIndex> const& playerNameToIndexMap,
                          std::map<storm::storage::PlayerIndex, storm::dd::Bdd<Type>> const& playerToStatesMap,
                          std::map<std::string, storm::dd::Bdd<Type>> labelToBddMap, std::unordered_map<std::string, RewardModelType> const& rewardModels)
    : NondeterministicModel<Type, ValueType>(storm::models::ModelType::Smg, manager, reachableStates, initialStates, deadlockStates, transitionMatrix,
                                             rowVariables, columnVariables, rowColumnMetaVariablePairs, nondeterminismVariables, labelToBddMap, rewardModels),
      playerNameToIndexMap(playerNameToIndexMap),
      playerToStatesMap(playerToStatesMap) {
    checkPlayerStates();
}

template<storm::dd::DdType Type, typename ValueType>
void Smg<Type, ValueType>::checkPlayerStates() const {
    for (auto const& nameAndIndex : playerNameToIndexMap) {
        STORM_LOG_THROW(playerToStatesMap.count(nameAndIndex.second) > 0, storm::exceptions::InvalidArgumentException,
                        "No state set given for player '" << nameAndIndex.first << "'.");
    }
#ifndef NDEBUG
    std::set<storm::storage::PlayerIndex> knownPlayers;
    for (auto const& nameAndIndex : playerNameToIndexMap) {
        knownPlayers.insert(nameAndIndex.second);
    }
    storm::dd::Bdd<Type> allPlayerStates = this->getManager().getBddZero();
    for (auto const& playerAndStates : playerToStatesMap) {
        STORM_LOG_ASSERT(knownPlayers.count(playerAndStates.first) > 0, "State set given for unknown player index " << playerAndStates.first << ".");
        STORM_LOG_ASSERT((playerAndStates.second && !this->getReachableStates()).isZero(), "Player states are not contained in the reachable states.");
        STORM_LOG_ASSERT((playerAndStates.second && allPlayerStates).isZero(), "The state sets of the players are not pairwise disjoint.");
        allPlayerStates |= playerAndStates.second;
    }
#endif
}

template<storm::dd::DdType Type, typename ValueType>
uint64_t Smg<Type, ValueType>::getNumberOfPlayers() const {
    return playerNameToIndexMap.size();
}

template<storm::dd::DdType Type, typename ValueType>
storm::storage::PlayerIndex Smg<Type, ValueType>::getPlayerIndex(std::string const& playerName) const {
    auto findIt = playerNameToIndexMap.find(playerName);
    STORM_LOG_THROW(findIt != playerNameToIndexMap.end(), storm::exceptions::InvalidArgumentException, "Unknown player name '" << playerName << "'.");
    return findIt->second;
}

template<storm::dd::DdType Type, typename ValueType>
std::map<std::string, storm::storage::PlayerIndex> const& Smg<Type, ValueType>::getPlayerNamesToIndex() const {
    return playerNameToIndexMap;
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Bdd<Type> Smg<Type, ValueType>::getStatesOfPlayer(storm::storage::PlayerIndex player) const {
    auto findIt = playerToStatesMap.find(player);
    STORM_LOG_THROW(findIt != playerToStatesMap.end(), storm::exceptions::InvalidArgumentException, "Unknown player index '" << player << "'.");
    return findIt->second;
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Bdd<Type> Smg<Type, ValueType>::getStatesOfPlayer(std::string const& playerName) const {
    return getStatesOfPlayer(getPlayerIndex(playerName));
}

template<storm::dd::DdType Type, typename ValueType>
std::map<storm::storage::PlayerIndex, storm::dd::Bdd<Type>> const& Smg<Type, ValueType>::getPlayerToStatesMap() const {
    return playerToStatesMap;
}

template<storm::dd::DdType Type, typename ValueType>
storm::dd::Bdd<Type> Smg<Type, ValueType>::getStatesOfCoalition(storm::logic::PlayerCoalition const& coalition) const {
    storm::dd::Bdd<Type> result = this->getManager().getBddZero();
    for (auto const& player : coalition.getPlayers()) {
        if (std::holds_alternative<std::string>(player)) {
            result |= getStatesOfPlayer(std::get<std::string>(player));
        } else {
            STORM_LOG_ASSERT(std::holds_alternative<storm::storage::PlayerIndex>(player), "Player identifier has unexpected type.");
            result |= getStatesOfPlayer(std::get<storm::storage::PlayerIndex>(player));
        }
    }
    return result;
}

template<storm::dd::DdType Type, typename ValueType>
template<typename NewValueType>
std::shared_ptr<Smg<Type, NewValueType>> Smg<Type, ValueType>::toValueType() const {
    typedef typename NondeterministicModel<Type, NewValueType>::RewardModelType NewRewardModelType;
    std::unordered_map<std::string, NewRewardModelType> newRewardModels;

    for (auto const& e : this->getRewardModels()) {
        newRewardModels.emplace(e.first, e.second.template toValueType<NewValueType>());
    }

    auto newLabelToBddMap = this->getLabelToBddMap();
    newLabelToBddMap.erase("init");
    newLabelToBddMap.erase("deadlock");

    return std::make_shared<Smg<Type, NewValueType>>(this->getManagerAsSharedPointer(), this->getReachableStates(), this->getInitialStates(),
                                                     this->getDeadlockStates(), this->getTransitionMatrix().template toValueType<NewValueType>(),
                                                     this->getRowVariables(), this->getColumnVariables(), this->getRowColumnMetaVariablePairs(),
                                                     this->getNondeterminismVariables(), playerNameToIndexMap, playerToStatesMap, newLabelToBddMap,
                                                     newRewardModels);
}

template class Smg<storm::dd::DdType::CUDD, double>;

template class Smg<storm::dd::DdType::Sylvan, double>;
template class Smg<storm::dd::DdType::Sylvan, storm::RationalNumber>;
template std::shared_ptr<Smg<storm::dd::DdType::Sylvan, double>> Smg<storm::dd::DdType::Sylvan, storm::RationalNumber>::toValueType<double>() const;
template class Smg<storm::dd::DdType::Sylvan, storm::RationalFunction>;

}  // namespace symbolic
}  // namespace models
}  // namespace storm
