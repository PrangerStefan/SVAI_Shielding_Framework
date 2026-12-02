#pragma once

#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "storm/logic/PlayerCoalition.h"
#include "storm/models/symbolic/NondeterministicModel.h"
#include "storm/storage/PlayerIndex.h"

namespace storm {
namespace models {
namespace symbolic {

/*!
 * This class represents a stochastic multiplayer game.
 * Every state is owned by at most one player, namely the player whose actions are enabled in that state.
 * States without any owner (terminal states and deadlock states that only receive a self-loop from deadlock fixing) are not contained in any
 * player's state set. The state sets of the players therefore do not necessarily cover all reachable states; the states of the opponents of a
 * coalition have to be computed as the complement of the coalition's states within the reachable states.
 */
template<storm::dd::DdType Type, typename ValueType = double>
class Smg : public NondeterministicModel<Type, ValueType> {
   public:
    typedef typename NondeterministicModel<Type, ValueType>::RewardModelType RewardModelType;

    Smg(Smg<Type, ValueType> const& other) = default;
    Smg& operator=(Smg<Type, ValueType> const& other) = default;

    Smg(Smg<Type, ValueType>&& other) = default;
    Smg& operator=(Smg<Type, ValueType>&& other) = default;

    /*!
     * Constructs a model from the given data.
     *
     * @param manager The manager responsible for the decision diagrams.
     * @param reachableStates A DD representing the reachable states.
     * @param initialStates A DD representing the initial states of the model.
     * @param deadlockStates A DD representing the deadlock states of the model.
     * @param transitionMatrix The matrix representing the transitions in the model.
     * @param rowVariables The set of row meta variables used in the DDs.
     * @param rowExpressionAdapter An object that can be used to translate expressions in terms of the row meta variables.
     * @param columVariables The set of column meta variables used in the DDs.
     * @param rowColumnMetaVariablePairs All pairs of row/column meta variables.
     * @param nondeterminismVariables The meta variables used to encode the nondeterminism in the model.
     * @param playerNameToIndexMap A mapping from player names to player indices.
     * @param playerToStatesMap A mapping from player indices to the (row-variable) BDD of the states owned by that player.
     * @param labelToExpressionMap A mapping from label names to their defining expressions.
     * @param rewardModels The reward models associated with the model.
     */
    Smg(std::shared_ptr<storm::dd::DdManager<Type>> manager, storm::dd::Bdd<Type> reachableStates, storm::dd::Bdd<Type> initialStates,
        storm::dd::Bdd<Type> deadlockStates, storm::dd::Add<Type, ValueType> transitionMatrix, std::set<storm::expressions::Variable> const& rowVariables,
        std::shared_ptr<storm::adapters::AddExpressionAdapter<Type, ValueType>> rowExpressionAdapter,
        std::set<storm::expressions::Variable> const& columnVariables,
        std::vector<std::pair<storm::expressions::Variable, storm::expressions::Variable>> const& rowColumnMetaVariablePairs,
        std::set<storm::expressions::Variable> const& nondeterminismVariables, std::map<std::string, storm::storage::PlayerIndex> const& playerNameToIndexMap,
        std::map<storm::storage::PlayerIndex, storm::dd::Bdd<Type>> const& playerToStatesMap,
        std::map<std::string, storm::expressions::Expression> labelToExpressionMap = std::map<std::string, storm::expressions::Expression>(),
        std::unordered_map<std::string, RewardModelType> const& rewardModels = std::unordered_map<std::string, RewardModelType>());

    /*!
     * Constructs a model from the given data (labels given as BDDs).
     */
    Smg(std::shared_ptr<storm::dd::DdManager<Type>> manager, storm::dd::Bdd<Type> reachableStates, storm::dd::Bdd<Type> initialStates,
        storm::dd::Bdd<Type> deadlockStates, storm::dd::Add<Type, ValueType> transitionMatrix, std::set<storm::expressions::Variable> const& rowVariables,
        std::set<storm::expressions::Variable> const& columnVariables,
        std::vector<std::pair<storm::expressions::Variable, storm::expressions::Variable>> const& rowColumnMetaVariablePairs,
        std::set<storm::expressions::Variable> const& nondeterminismVariables, std::map<std::string, storm::storage::PlayerIndex> const& playerNameToIndexMap,
        std::map<storm::storage::PlayerIndex, storm::dd::Bdd<Type>> const& playerToStatesMap,
        std::map<std::string, storm::dd::Bdd<Type>> labelToBddMap = std::map<std::string, storm::dd::Bdd<Type>>(),
        std::unordered_map<std::string, RewardModelType> const& rewardModels = std::unordered_map<std::string, RewardModelType>());

    uint64_t getNumberOfPlayers() const;

    /*!
     * Retrieves the index of the player with the given name (throws if unknown).
     */
    storm::storage::PlayerIndex getPlayerIndex(std::string const& playerName) const;

    std::map<std::string, storm::storage::PlayerIndex> const& getPlayerNamesToIndex() const;

    /*!
     * Retrieves the BDD (over the row variables) of the states owned by the given player.
     * The result is empty for players that own no state.
     */
    storm::dd::Bdd<Type> getStatesOfPlayer(storm::storage::PlayerIndex player) const;
    storm::dd::Bdd<Type> getStatesOfPlayer(std::string const& playerName) const;

    std::map<storm::storage::PlayerIndex, storm::dd::Bdd<Type>> const& getPlayerToStatesMap() const;

    /*!
     * Retrieves the BDD of the states owned by any player of the coalition.
     */
    storm::dd::Bdd<Type> getStatesOfCoalition(storm::logic::PlayerCoalition const& coalition) const;

    template<typename NewValueType>
    std::shared_ptr<Smg<Type, NewValueType>> toValueType() const;

   private:
    void checkPlayerStates() const;

    std::map<std::string, storm::storage::PlayerIndex> playerNameToIndexMap;
    std::map<storm::storage::PlayerIndex, storm::dd::Bdd<Type>> playerToStatesMap;
};

}  // namespace symbolic
}  // namespace models
}  // namespace storm
