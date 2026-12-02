#include "storm-config.h"
#include "storm/environment/Environment.h"
#include "test/storm_gtest.h"

#include "storm-parsers/parser/PrismParser.h"
#include "storm/builder/DdPrismModelBuilder.h"
#include "storm/builder/ExplicitModelBuilder.h"
#include "storm/exceptions/WrongFormatException.h"
#include "storm/models/sparse/Smg.h"
#include "storm/models/symbolic/Ctmc.h"
#include "storm/models/symbolic/Dtmc.h"
#include "storm/models/symbolic/Mdp.h"
#include "storm/models/symbolic/Smg.h"
#include "storm/models/symbolic/StandardRewardModel.h"
#include "storm/settings/SettingsManager.h"
#include "storm/settings/modules/BuildSettings.h"
#include "storm/storage/SymbolicModelDescription.h"
#include "storm/storage/dd/DdManager.h"

class Cudd {
   public:
    static void checkLibraryAvailable() {
#ifndef STORM_HAVE_CUDD
        GTEST_SKIP() << "Library CUDD not available.";
#endif
    }

    static const storm::dd::DdType DdType = storm::dd::DdType::CUDD;
};

class Sylvan {
   public:
    static void checkLibraryAvailable() {
#ifndef STORM_HAVE_SYLVAN
        GTEST_SKIP() << "Library Sylvan not available.";
#endif
    }

    static const storm::dd::DdType DdType = storm::dd::DdType::Sylvan;
};

template<typename TestType>
class DdPrismModelBuilderTest : public ::testing::Test {
   public:
    void SetUp() override {
        TestType::checkLibraryAvailable();
    }

    static const storm::dd::DdType DdType = TestType::DdType;
};

typedef ::testing::Types<Cudd, Sylvan> TestingTypes;
TYPED_TEST_SUITE(DdPrismModelBuilderTest, TestingTypes, );

TYPED_TEST(DdPrismModelBuilderTest, Dtmc) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;
    storm::storage::SymbolicModelDescription modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/dtmc/die.pm");
    storm::prism::Program program = modelDescription.preprocess().asPrismProgram();

    std::shared_ptr<storm::models::symbolic::Model<DdType>> model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_EQ(13ul, model->getNumberOfStates());
    EXPECT_EQ(20ul, model->getNumberOfTransitions());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/dtmc/brp-16-2.pm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_EQ(677ul, model->getNumberOfStates());
    EXPECT_EQ(867ul, model->getNumberOfTransitions());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/dtmc/crowds-5-5.pm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_EQ(8607ul, model->getNumberOfStates());
    EXPECT_EQ(15113ul, model->getNumberOfTransitions());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/dtmc/leader-3-5.pm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_EQ(273ul, model->getNumberOfStates());
    EXPECT_EQ(397ul, model->getNumberOfTransitions());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/dtmc/nand-5-2.pm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_EQ(1728ul, model->getNumberOfStates());
    EXPECT_EQ(2505ul, model->getNumberOfTransitions());
}

TYPED_TEST(DdPrismModelBuilderTest, Ctmc) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;
    storm::storage::SymbolicModelDescription modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/ctmc/cluster2.sm", true);
    storm::prism::Program program = modelDescription.preprocess().asPrismProgram();

    std::shared_ptr<storm::models::symbolic::Model<DdType>> model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_EQ(276ul, model->getNumberOfStates());
    EXPECT_EQ(1120ul, model->getNumberOfTransitions());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/ctmc/embedded2.sm", true);
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_EQ(3478ul, model->getNumberOfStates());
    EXPECT_EQ(14639ul, model->getNumberOfTransitions());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/ctmc/polling2.sm", true);
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_EQ(12ul, model->getNumberOfStates());
    EXPECT_EQ(22ul, model->getNumberOfTransitions());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/ctmc/fms2.sm", true);
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_EQ(810ul, model->getNumberOfStates());
    EXPECT_EQ(3699ul, model->getNumberOfTransitions());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/ctmc/tandem5.sm", true);
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_EQ(66ul, model->getNumberOfStates());
    EXPECT_EQ(189ul, model->getNumberOfTransitions());
}

TYPED_TEST(DdPrismModelBuilderTest, Mdp) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;
    storm::storage::SymbolicModelDescription modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/two_dice.nm");
    storm::prism::Program program = modelDescription.preprocess().asPrismProgram();
    std::shared_ptr<storm::models::symbolic::Model<DdType>> model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);

    EXPECT_TRUE(model->getType() == storm::models::ModelType::Mdp);
    std::shared_ptr<storm::models::symbolic::Mdp<DdType>> mdp = model->template as<storm::models::symbolic::Mdp<DdType>>();

    EXPECT_EQ(169ul, mdp->getNumberOfStates());
    EXPECT_EQ(436ul, mdp->getNumberOfTransitions());
    EXPECT_EQ(254ul, mdp->getNumberOfChoices());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/leader3.nm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_TRUE(model->getType() == storm::models::ModelType::Mdp);
    mdp = model->template as<storm::models::symbolic::Mdp<DdType>>();

    EXPECT_EQ(364ul, mdp->getNumberOfStates());
    EXPECT_EQ(654ul, mdp->getNumberOfTransitions());
    EXPECT_EQ(573ul, mdp->getNumberOfChoices());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/coin2-2.nm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_TRUE(model->getType() == storm::models::ModelType::Mdp);
    mdp = model->template as<storm::models::symbolic::Mdp<DdType>>();

    EXPECT_EQ(272ul, mdp->getNumberOfStates());
    EXPECT_EQ(492ul, mdp->getNumberOfTransitions());
    EXPECT_EQ(400ul, mdp->getNumberOfChoices());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/csma2-2.nm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_TRUE(model->getType() == storm::models::ModelType::Mdp);
    mdp = model->template as<storm::models::symbolic::Mdp<DdType>>();

    EXPECT_EQ(1038ul, mdp->getNumberOfStates());
    EXPECT_EQ(1282ul, mdp->getNumberOfTransitions());
    EXPECT_EQ(1054ul, mdp->getNumberOfChoices());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/firewire3-0.5.nm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_TRUE(model->getType() == storm::models::ModelType::Mdp);
    mdp = model->template as<storm::models::symbolic::Mdp<DdType>>();

    EXPECT_EQ(4093ul, mdp->getNumberOfStates());
    EXPECT_EQ(5585ul, mdp->getNumberOfTransitions());
    EXPECT_EQ(5519ul, mdp->getNumberOfChoices());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/wlan0-2-2.nm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_TRUE(model->getType() == storm::models::ModelType::Mdp);
    mdp = model->template as<storm::models::symbolic::Mdp<DdType>>();

    EXPECT_EQ(37ul, mdp->getNumberOfStates());
    EXPECT_EQ(59ul, mdp->getNumberOfTransitions());
    EXPECT_EQ(59ul, mdp->getNumberOfChoices());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/sync.nm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_TRUE(model->getType() == storm::models::ModelType::Mdp);
    mdp = model->template as<storm::models::symbolic::Mdp<DdType>>();

    EXPECT_EQ(5ul, mdp->getNumberOfStates());
    EXPECT_EQ(24ul, mdp->getNumberOfTransitions());
    EXPECT_EQ(12ul, mdp->getNumberOfChoices());
}

TYPED_TEST(DdPrismModelBuilderTest, Composition) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;

    storm::storage::SymbolicModelDescription modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/system_composition.nm");
    storm::prism::Program program = modelDescription.preprocess().asPrismProgram();

    std::shared_ptr<storm::models::symbolic::Model<DdType>> model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);

    EXPECT_TRUE(model->getType() == storm::models::ModelType::Mdp);
    std::shared_ptr<storm::models::symbolic::Mdp<DdType>> mdp = model->template as<storm::models::symbolic::Mdp<DdType>>();

    EXPECT_EQ(21ul, mdp->getNumberOfStates());
    EXPECT_EQ(61ul, mdp->getNumberOfTransitions());
    EXPECT_EQ(61ul, mdp->getNumberOfChoices());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/system_composition2.nm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    EXPECT_TRUE(model->getType() == storm::models::ModelType::Mdp);
    mdp = model->template as<storm::models::symbolic::Mdp<DdType>>();

    EXPECT_EQ(8ul, mdp->getNumberOfStates());
    EXPECT_EQ(21ul, mdp->getNumberOfTransitions());
    EXPECT_EQ(21ul, mdp->getNumberOfChoices());
}

TYPED_TEST(DdPrismModelBuilderTest, GlobalVariableAssignedInDifferentActions) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;

    storm::storage::SymbolicModelDescription modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/global_variable_actions.nm");
    storm::prism::Program program = modelDescription.preprocess().asPrismProgram();

    std::shared_ptr<storm::models::symbolic::Model<DdType>> model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);

    EXPECT_TRUE(model->getType() == storm::models::ModelType::Mdp);
    std::shared_ptr<storm::models::symbolic::Mdp<DdType>> mdp = model->template as<storm::models::symbolic::Mdp<DdType>>();

    EXPECT_EQ(3ul, mdp->getNumberOfStates());
    EXPECT_EQ(6ul, mdp->getNumberOfTransitions());
    EXPECT_EQ(3ul, mdp->getNumberOfChoices());
}

TYPED_TEST(DdPrismModelBuilderTest, UnboundedMdp) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::storage::SymbolicModelDescription modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/unbounded.nm");
    storm::prism::Program program = modelDescription.preprocess("N=1").asPrismProgram();
    EXPECT_FALSE(storm::builder::DdPrismModelBuilder<DdType>().canHandle(program));
}

namespace {

std::shared_ptr<storm::models::sparse::Smg<double>> buildSparseSmg(storm::prism::Program const& program,
                                                                   std::vector<storm::expressions::Expression> const& terminalExpressions = {}) {
    storm::generator::NextStateGeneratorOptions options(true, false);
    options.setBuildStateValuations();
    for (auto const& terminalExpression : terminalExpressions) {
        options.addTerminalExpression(terminalExpression, true);
    }
    auto model = storm::builder::ExplicitModelBuilder<double>(program, options).build();
    return model->as<storm::models::sparse::Smg<double>>();
}

template<storm::dd::DdType DdType, typename ValueType>
storm::dd::Bdd<DdType> getSymbolicState(storm::prism::Program const& program, storm::models::sparse::Smg<double> const& sparseSmg,
                                        storm::models::symbolic::Smg<DdType, ValueType> const& smg, uint64_t state) {
    auto const& valuations = sparseSmg.getStateValuations();
    storm::expressions::ExpressionManager& manager = program.getManager();
    storm::expressions::Expression expression = manager.boolean(true);
    for (auto const& variable : valuations.getAllVariables()) {
        storm::expressions::Expression const variableExpression = manager.getVariableExpression(variable.getName());
        if (variable.hasBooleanType()) {
            expression = expression && (valuations.getBooleanValue(state, variable) ? variableExpression : !variableExpression);
        } else {
            expression = expression && (variableExpression == manager.integer(valuations.getInt64Value(state, variable)));
        }
    }
    return smg.getStates(expression) && smg.getReachableStates();
}

template<storm::dd::DdType DdType, typename ValueType>
void expectSameStructure(storm::prism::Program const& program, storm::models::sparse::Smg<double> const& sparseSmg,
                         storm::models::symbolic::Smg<DdType, ValueType> const& smg, std::string const& description) {
    EXPECT_EQ(sparseSmg.getNumberOfStates(), smg.getNumberOfStates()) << description;
    EXPECT_EQ(sparseSmg.getNumberOfTransitions(), smg.getNumberOfTransitions()) << description;
    EXPECT_EQ(sparseSmg.getNumberOfChoices(), smg.getNumberOfChoices()) << description;
    EXPECT_EQ(sparseSmg.getNumberOfPlayers(), smg.getNumberOfPlayers()) << description;
    EXPECT_EQ(sparseSmg.getPlayerNamesToIndex(), smg.getPlayerNamesToIndex()) << description;

    std::vector<storm::storage::PlayerIndex> const& owners = sparseSmg.getStatePlayerIndications();
    for (uint64_t state = 0; state < sparseSmg.getNumberOfStates(); ++state) {
        storm::dd::Bdd<DdType> symbolicState = getSymbolicState(program, sparseSmg, smg, state);
        ASSERT_EQ(1ul, symbolicState.getNonZeroCount()) << description << " sparse state " << state << " is not a unique reachable symbolic state";
        for (auto const& nameAndIndex : sparseSmg.getPlayerNamesToIndex()) {
            bool const owned = !(smg.getStatesOfPlayer(nameAndIndex.second) && symbolicState).isZero();
            EXPECT_EQ(owners[state] == nameAndIndex.second, owned) << description << " sparse state " << state << " player " << nameAndIndex.first;
        }
    }
}

template<storm::dd::DdType DdType>
void expectSameRewards(storm::prism::Program const& program, storm::models::sparse::Smg<double> const& sparseSmg,
                       storm::models::symbolic::Smg<DdType, double> const& smg, std::string const& rewardModelName) {
    ASSERT_TRUE(sparseSmg.hasRewardModel(rewardModelName));
    ASSERT_TRUE(smg.hasRewardModel(rewardModelName));
    auto const& sparseRewards = sparseSmg.getRewardModel(rewardModelName);
    auto const& rewards = smg.getRewardModel(rewardModelName);
    ASSERT_TRUE(sparseRewards.hasStateRewards());
    ASSERT_TRUE(rewards.hasStateRewards());
    ASSERT_TRUE(sparseRewards.hasStateActionRewards());
    ASSERT_TRUE(rewards.hasStateActionRewards());

    std::set<storm::expressions::Variable> choiceVariables = smg.getRowVariables();
    choiceVariables.insert(smg.getNondeterminismVariables().begin(), smg.getNondeterminismVariables().end());
    storm::dd::Bdd<DdType> choices = smg.getTransitionMatrix().notZero().existsAbstract(smg.getColumnVariables());
    storm::dd::Add<DdType, double> const& stateActionRewards = rewards.getStateActionRewardVector();

    std::vector<uint64_t> const& rowGroups = sparseSmg.getTransitionMatrix().getRowGroupIndices();
    for (uint64_t state = 0; state < sparseSmg.getNumberOfStates(); ++state) {
        storm::dd::Bdd<DdType> symbolicState = getSymbolicState(program, sparseSmg, smg, state);

        EXPECT_NEAR(sparseRewards.getStateRewardVector()[state], (rewards.getStateRewardVector() * symbolicState.template toAdd<double>()).getMax(), 1e-9)
            << rewardModelName << " state reward of sparse state " << state;

        std::map<double, uint64_t> sparseRewardCounts;
        for (uint64_t row = rowGroups[state]; row < rowGroups[state + 1]; ++row) {
            ++sparseRewardCounts[sparseRewards.getStateActionReward(row)];
        }
        uint64_t const symbolicChoices = static_cast<uint64_t>((choices && symbolicState).template toAdd<double>().sumAbstract(choiceVariables).getMax());
        EXPECT_EQ(rowGroups[state + 1] - rowGroups[state], symbolicChoices)
            << rewardModelName << " number of choices of sparse state " << state;
        for (auto const& rewardAndCount : sparseRewardCounts) {
            storm::dd::Bdd<DdType> hasReward = stateActionRewards.equals(smg.getManager().getConstant(rewardAndCount.first));
            storm::dd::Bdd<DdType> choicesWithReward = choices && symbolicState && hasReward;
            EXPECT_EQ(rewardAndCount.second, static_cast<uint64_t>(choicesWithReward.template toAdd<double>().sumAbstract(choiceVariables).getMax()))
                << rewardModelName << " number of choices with state-action reward " << rewardAndCount.first << " of sparse state " << state;
        }
    }
}

template<storm::dd::DdType DdType>
std::string getWrongFormatMessage(std::string const& modelString) {
    storm::Environment env;
    storm::prism::Program program = storm::parser::PrismParser::parseFromString(modelString, "test.nm").preprocess();
    std::string message;
    storm::test::disableOutput();
    try {
        storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
    } catch (storm::exceptions::WrongFormatException const& e) {
        message = e.what();
    }
    storm::test::enableErrorOutput();
    return message;
}

bool contains(std::string const& message, std::string const& part) {
    return message.find(part) != std::string::npos;
}

}  // namespace

TYPED_TEST(DdPrismModelBuilderTest, Smg) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;
    for (std::string const file : {"/smg/action_labels.prism", "/smg/sync_players.nm", "/smg/three_players.nm"}) {
        storm::prism::Program program = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR + file).preprocess();
        auto sparseSmg = buildSparseSmg(program);

        std::shared_ptr<storm::models::symbolic::Model<DdType>> model = storm::builder::DdPrismModelBuilder<DdType>().build(env, program);
        ASSERT_TRUE(model->isOfType(storm::models::ModelType::Smg)) << file;
        auto smg = model->template as<storm::models::symbolic::Smg<DdType>>();

        expectSameStructure(program, *sparseSmg, *smg, file);

        storm::dd::Bdd<DdType> allOwnedStates = smg->getManager().getBddZero();
        for (auto const& nameAndIndex : sparseSmg->getPlayerNamesToIndex()) {
            auto ownedStates = smg->getStatesOfPlayer(nameAndIndex.second);
            EXPECT_TRUE((ownedStates && !smg->getReachableStates()).isZero()) << file;
            EXPECT_TRUE((ownedStates && allOwnedStates).isZero()) << file;
            allOwnedStates |= ownedStates;
        }
    }
}

TYPED_TEST(DdPrismModelBuilderTest, SmgPlayerOwnership) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;
    storm::prism::Program program = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/smg/sync_players.nm").preprocess();
    auto smg = storm::builder::DdPrismModelBuilder<DdType>().build(env, program)->template as<storm::models::symbolic::Smg<DdType>>();
    EXPECT_EQ(6ul, smg->getNumberOfStates());
    EXPECT_EQ(2ul, smg->getStatesOfPlayer("P0").getNonZeroCount());
    EXPECT_EQ(4ul, smg->getStatesOfPlayer("P1").getNonZeroCount());
    EXPECT_TRUE((smg->getStatesOfCoalition(storm::logic::PlayerCoalition({"P0", "P1"})) == smg->getReachableStates()));
    EXPECT_TRUE((smg->getStatesOfCoalition(storm::logic::PlayerCoalition({"P0"})) == smg->getStatesOfPlayer("P0")));
}

TYPED_TEST(DdPrismModelBuilderTest, SmgPlayerWithoutStates) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;
    storm::prism::Program program = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/smg/three_players.nm").preprocess();
    auto smg = storm::builder::DdPrismModelBuilder<DdType>().build(env, program)->template as<storm::models::symbolic::Smg<DdType>>();
    EXPECT_EQ(4ul, smg->getNumberOfPlayers());
    EXPECT_FALSE(smg->getStatesOfPlayer("P0").isZero());
    EXPECT_FALSE(smg->getStatesOfPlayer("P1").isZero());
    EXPECT_FALSE(smg->getStatesOfPlayer("P2").isZero());
    EXPECT_TRUE(smg->getStatesOfPlayer("P3").isZero());
    EXPECT_TRUE((smg->getStatesOfCoalition(storm::logic::PlayerCoalition({"P0", "P1", "P2", "P3"})) == smg->getReachableStates()));
}

TYPED_TEST(DdPrismModelBuilderTest, SmgRewards) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;
    storm::prism::Program program = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/smg/sync_players.nm").preprocess();
    auto sparseSmg = buildSparseSmg(program);

    typename storm::builder::DdPrismModelBuilder<DdType>::Options options;
    options.buildAllRewardModels = true;
    auto smg = storm::builder::DdPrismModelBuilder<DdType>().build(env, program, options)->template as<storm::models::symbolic::Smg<DdType>>();
    expectSameRewards(program, *sparseSmg, *smg, "r");
}

TYPED_TEST(DdPrismModelBuilderTest, SmgFixedDeadlockStateHasNoOwner) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;
    std::string const deadlock =
        "smg\n player P0 m1 endplayer\n"
        "module m1\n x : [0..1] init 0;\n [] x=0 -> (x'=1);\n endmodule\n";
    storm::prism::Program program = storm::parser::PrismParser::parseFromString(deadlock, "deadlock.nm").preprocess();
    auto sparseSmg = buildSparseSmg(program);
    auto smg = storm::builder::DdPrismModelBuilder<DdType>().build(env, program)->template as<storm::models::symbolic::Smg<DdType>>();
    expectSameStructure(program, *sparseSmg, *smg, "fixed deadlock");
    EXPECT_EQ(2ul, smg->getNumberOfStates());
    EXPECT_EQ(2ul, smg->getNumberOfChoices());
    EXPECT_EQ(1ul, smg->getDeadlockStates().getNonZeroCount());
    EXPECT_EQ(1ul, smg->getStatesOfPlayer("P0").getNonZeroCount());
    EXPECT_TRUE((smg->getStatesOfPlayer("P0") && smg->getDeadlockStates()).isZero());
}

TYPED_TEST(DdPrismModelBuilderTest, SmgTerminalStateHasNoOwner) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;
    std::string const model =
        "smg\n player P0 m1 endplayer\n player P1 m2 endplayer\n"
        "module m1\n x : [0..2] init 0;\n b : bool init false;\n"
        " [] x=0 -> 1/2 : (x'=1)&(b'=true) + 1/2 : (x'=2);\n [] x=1 -> (x'=0)&(b'=false);\n endmodule\n"
        "module m2\n y : [0..1] init 0;\n [] x=2 & y=0 -> (y'=1);\n [] x=2 & y=1 -> (y'=0);\n endmodule\n";
    storm::prism::Program program = storm::parser::PrismParser::parseFromString(model, "terminal.nm").preprocess();
    storm::expressions::ExpressionManager& manager = program.getManager();
    storm::expressions::Expression terminal = manager.getVariableExpression("x") == manager.integer(1);

    auto fullSparseSmg = buildSparseSmg(program);
    auto fullSmg = storm::builder::DdPrismModelBuilder<DdType>().build(env, program)->template as<storm::models::symbolic::Smg<DdType>>();
    expectSameStructure(program, *fullSparseSmg, *fullSmg, "without terminal states");
    EXPECT_EQ(4ul, fullSmg->getNumberOfStates());

    auto sparseSmg = buildSparseSmg(program, {terminal});
    typename storm::builder::DdPrismModelBuilder<DdType>::Options options;
    options.terminalStates.terminalExpressions.push_back(terminal);
    auto smg = storm::builder::DdPrismModelBuilder<DdType>().build(env, program, options)->template as<storm::models::symbolic::Smg<DdType>>();
    expectSameStructure(program, *sparseSmg, *smg, "with terminal states");

    storm::dd::Bdd<DdType> terminalStates = smg->getStates(terminal) && smg->getReachableStates();
    EXPECT_EQ(1ul, terminalStates.getNonZeroCount());
    EXPECT_TRUE((terminalStates && smg->getStatesOfCoalition(storm::logic::PlayerCoalition({"P0", "P1"}))).isZero());
    EXPECT_TRUE((terminalStates && smg->getDeadlockStates()).isZero());
}

TYPED_TEST(DdPrismModelBuilderTest, SmgFailMixedPlayers) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    std::string const mixedModules =
        "smg\n player P0 m1 endplayer\n player P1 m2 endplayer\n"
        "module m1\n x : [0..1] init 0;\n [] x=0 -> (x'=1);\n [] x=1 -> (x'=0);\n endmodule\n"
        "module m2\n y : [0..1] init 0;\n [] y=0 -> (y'=1);\n [] y=1 -> (y'=0);\n endmodule\n";
    std::string const message = getWrongFormatMessage<DdType>(mixedModules);
    EXPECT_TRUE(contains(message, "is not unique")) << message;
    EXPECT_TRUE(contains(message, "4 states")) << message;
    EXPECT_TRUE(contains(message, "player 'P0' and player 'P1'")) << message;
}

TYPED_TEST(DdPrismModelBuilderTest, SmgFailUnassignedAction) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    std::string const unowned =
        "smg\n player P0 m1 endplayer\n"
        "module m1\n x : [0..1] init 0;\n [a] x=0 -> (x'=1);\n [] x=1 -> (x'=0);\n endmodule\n";
    std::string const message = getWrongFormatMessage<DdType>(unowned);
    EXPECT_TRUE(contains(message, "action label 'a' is not owned by any player")) << message;
}

TYPED_TEST(DdPrismModelBuilderTest, SmgFailUnassignedModule) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    std::string const unowned =
        "smg\n player P0 m1 endplayer\n"
        "module m1\n x : [0..1] init 0;\n [] x=0 -> (x'=1);\n [] x=1 -> (x'=0);\n endmodule\n"
        "module m2\n y : [0..1] init 0;\n [] y=0 -> (y'=1);\n endmodule\n";
    std::string const message = getWrongFormatMessage<DdType>(unowned);
    EXPECT_TRUE(contains(message, "Module m2 is not owned by any player")) << message;
}

TYPED_TEST(DdPrismModelBuilderTest, SmgFailSystemComposition) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::Environment env;
    std::string const composition =
        "smg\n player P0 m1, m2 endplayer\n"
        "module m1\n x : [0..1] init 0;\n [] x=0 -> (x'=1);\n [] x=1 -> (x'=0);\n endmodule\n"
        "module m2\n y : [0..1] init 0;\n [] y=0 -> (y'=1);\n [] y=1 -> (y'=0);\n endmodule\n"
        "system m1 || m2 endsystem\n";
    storm::prism::Program program = storm::parser::PrismParser::parseFromString(composition, "composition.nm").preprocess();
    EXPECT_FALSE(storm::builder::DdPrismModelBuilder<DdType>().canHandle(program));
    std::string const message = getWrongFormatMessage<DdType>(composition);
    EXPECT_TRUE(contains(message, "System composition constructs are not supported for SMGs")) << message;
}

TEST(DdPrismModelBuilderSmgTest, SylvanRationalNumber) {
#ifndef STORM_HAVE_SYLVAN
    GTEST_SKIP() << "Library Sylvan not available.";
#endif
    const storm::dd::DdType DdType = storm::dd::DdType::Sylvan;
    storm::Environment env;
    storm::prism::Program program = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/smg/three_players.nm").preprocess();
    auto sparseSmg = buildSparseSmg(program);
    auto model = storm::builder::DdPrismModelBuilder<DdType, storm::RationalNumber>().build(env, program);
    ASSERT_TRUE(model->isOfType(storm::models::ModelType::Smg));
    auto smg = model->template as<storm::models::symbolic::Smg<DdType, storm::RationalNumber>>();
    expectSameStructure(program, *sparseSmg, *smg, "three_players.nm");
    auto copy = model->template toValueType<storm::RationalNumber>()->template as<storm::models::symbolic::Smg<DdType, storm::RationalNumber>>();
    auto converted = model->template toValueType<double>()->template as<storm::models::symbolic::Smg<DdType, double>>();
    EXPECT_EQ(smg->getNumberOfStates(), copy->getNumberOfStates());
    EXPECT_EQ(smg->getNumberOfChoices(), copy->getNumberOfChoices());
    EXPECT_EQ(smg->getNumberOfStates(), converted->getNumberOfStates());
    EXPECT_EQ(smg->getNumberOfChoices(), converted->getNumberOfChoices());
    EXPECT_EQ(smg->getNumberOfTransitions(), converted->getNumberOfTransitions());
    EXPECT_EQ(smg->getPlayerNamesToIndex(), converted->getPlayerNamesToIndex());
    EXPECT_EQ(smg->getPlayerNamesToIndex(), copy->getPlayerNamesToIndex());
    for (auto const& nameAndIndex : smg->getPlayerNamesToIndex()) {
        EXPECT_TRUE(smg->getStatesOfPlayer(nameAndIndex.second) == converted->getStatesOfPlayer(nameAndIndex.second)) << nameAndIndex.first;
        EXPECT_TRUE(smg->getStatesOfPlayer(nameAndIndex.second) == copy->getStatesOfPlayer(nameAndIndex.second)) << nameAndIndex.first;
    }
}
