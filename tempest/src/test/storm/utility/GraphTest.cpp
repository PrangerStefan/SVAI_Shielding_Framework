#include "storm-config.h"
#include "storm/environment/Environment.h"
#include "test/storm_gtest.h"

#include "storm-parsers/parser/PrismParser.h"
#include "storm/builder/DdPrismModelBuilder.h"
#include "storm/builder/ExplicitModelBuilder.h"
#include "storm/logic/PlayerCoalition.h"
#include "storm/models/sparse/Dtmc.h"
#include "storm/models/sparse/Mdp.h"
#include "storm/models/sparse/Smg.h"
#include "storm/models/sparse/StandardRewardModel.h"
#include "storm/models/symbolic/Dtmc.h"
#include "storm/models/symbolic/Mdp.h"
#include "storm/models/symbolic/Smg.h"
#include "storm/models/symbolic/StandardRewardModel.h"
#include "storm/storage/SymbolicModelDescription.h"
#include "storm/storage/dd/Add.h"
#include "storm/storage/dd/Bdd.h"
#include "storm/storage/dd/DdManager.h"
#include "storm/storage/dd/Odd.h"
#include "storm/utility/graph.h"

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
class GraphTestSymbolic : public ::testing::Test {
   public:
    storm::Environment env;

    static const storm::dd::DdType DdType = TestType::DdType;

   protected:
    void SetUp() override {
#ifndef STORM_HAVE_Z3
        GTEST_SKIP() << "Library Z3 not available.";
#endif
        TestType::checkLibraryAvailable();
    }
};

class GraphTestExplicit : public ::testing::Test {
   protected:
    void SetUp() override {
#ifndef STORM_HAVE_Z3
        GTEST_SKIP() << "Library Z3 not available.";
#endif
    }
};

typedef ::testing::Types<Cudd, Sylvan> TestingTypes;
TYPED_TEST_SUITE(GraphTestSymbolic, TestingTypes, );

TYPED_TEST(GraphTestSymbolic, SymbolicProb01) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::storage::SymbolicModelDescription modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/dtmc/crowds-5-5.pm");
    storm::prism::Program program = modelDescription.preprocess().asPrismProgram();
    std::shared_ptr<storm::models::symbolic::Model<DdType>> model = storm::builder::DdPrismModelBuilder<DdType>().build(this->env, program);

    ASSERT_TRUE(model->getType() == storm::models::ModelType::Dtmc);

    {
        // This block is necessary, so the BDDs get disposed before the manager (contained in the model).
        std::pair<storm::dd::Bdd<DdType>, storm::dd::Bdd<DdType>> statesWithProbability01;

        ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01(*model->template as<storm::models::symbolic::Dtmc<DdType>>(),
                                                                                       model->getReachableStates(), model->getStates("observe0Greater1")));
        EXPECT_EQ(4409ull, statesWithProbability01.first.getNonZeroCount());
        EXPECT_EQ(1316ull, statesWithProbability01.second.getNonZeroCount());

        ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01(*model->template as<storm::models::symbolic::Dtmc<DdType>>(),
                                                                                       model->getReachableStates(), model->getStates("observeIGreater1")));
        EXPECT_EQ(1091ull, statesWithProbability01.first.getNonZeroCount());
        EXPECT_EQ(4802ull, statesWithProbability01.second.getNonZeroCount());

        ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01(*model->template as<storm::models::symbolic::Dtmc<DdType>>(),
                                                                                       model->getReachableStates(), model->getStates("observeOnlyTrueSender")));
        EXPECT_EQ(5829ull, statesWithProbability01.first.getNonZeroCount());
        EXPECT_EQ(1032ull, statesWithProbability01.second.getNonZeroCount());
    }
}

TYPED_TEST(GraphTestSymbolic, SymbolicProb01MinMax) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    storm::storage::SymbolicModelDescription modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/leader3.nm");
    storm::prism::Program program = modelDescription.preprocess().asPrismProgram();
    std::shared_ptr<storm::models::symbolic::Model<DdType>> model = storm::builder::DdPrismModelBuilder<DdType>().build(this->env, program);

    ASSERT_TRUE(model->getType() == storm::models::ModelType::Mdp);

    {
        // This block is necessary, so the BDDs get disposed before the manager (contained in the model).
        std::pair<storm::dd::Bdd<DdType>, storm::dd::Bdd<DdType>> statesWithProbability01;

        ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Min(*model->template as<storm::models::symbolic::Mdp<DdType>>(),
                                                                                          model->getReachableStates(), model->getStates("elected")));
        EXPECT_EQ(0ull, statesWithProbability01.first.getNonZeroCount());
        EXPECT_EQ(364ull, statesWithProbability01.second.getNonZeroCount());

        ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Max(*model->template as<storm::models::symbolic::Mdp<DdType>>(),
                                                                                          model->getReachableStates(), model->getStates("elected")));
        EXPECT_EQ(0ull, statesWithProbability01.first.getNonZeroCount());
        EXPECT_EQ(364ull, statesWithProbability01.second.getNonZeroCount());
    }

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/coin2-2.nm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(this->env, program);

    ASSERT_TRUE(model->getType() == storm::models::ModelType::Mdp);

    {
        // This block is necessary, so the BDDs get disposed before the manager (contained in the model).
        std::pair<storm::dd::Bdd<DdType>, storm::dd::Bdd<DdType>> statesWithProbability01;

        ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Min(*model->template as<storm::models::symbolic::Mdp<DdType>>(),
                                                                                          model->getReachableStates(), model->getStates("all_coins_equal_0")));
        EXPECT_EQ(77ull, statesWithProbability01.first.getNonZeroCount());
        EXPECT_EQ(149ull, statesWithProbability01.second.getNonZeroCount());

        ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Max(*model->template as<storm::models::symbolic::Mdp<DdType>>(),
                                                                                          model->getReachableStates(), model->getStates("all_coins_equal_0")));
        EXPECT_EQ(74ull, statesWithProbability01.first.getNonZeroCount());
        EXPECT_EQ(198ull, statesWithProbability01.second.getNonZeroCount());

        ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Min(*model->template as<storm::models::symbolic::Mdp<DdType>>(),
                                                                                          model->getReachableStates(), model->getStates("all_coins_equal_1")));
        EXPECT_EQ(94ull, statesWithProbability01.first.getNonZeroCount());
        EXPECT_EQ(33ull, statesWithProbability01.second.getNonZeroCount());

        ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Max(*model->template as<storm::models::symbolic::Mdp<DdType>>(),
                                                                                          model->getReachableStates(), model->getStates("all_coins_equal_1")));
        EXPECT_EQ(83ull, statesWithProbability01.first.getNonZeroCount());
        EXPECT_EQ(35ull, statesWithProbability01.second.getNonZeroCount());
    }

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/csma2-2.nm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::DdPrismModelBuilder<DdType>().build(this->env, program);

    ASSERT_TRUE(model->getType() == storm::models::ModelType::Mdp);

    {
        // This block is necessary, so the BDDs get disposed before the manager (contained in the model).
        std::pair<storm::dd::Bdd<DdType>, storm::dd::Bdd<DdType>> statesWithProbability01;

        ASSERT_NO_THROW(statesWithProbability01 =
                            storm::utility::graph::performProb01Min(*model->template as<storm::models::symbolic::Mdp<DdType>>(), model->getReachableStates(),
                                                                    model->getStates("collision_max_backoff")));
        EXPECT_EQ(993ull, statesWithProbability01.first.getNonZeroCount());
        EXPECT_EQ(16ull, statesWithProbability01.second.getNonZeroCount());

        ASSERT_NO_THROW(statesWithProbability01 =
                            storm::utility::graph::performProb01Max(*model->template as<storm::models::symbolic::Mdp<DdType>>(), model->getReachableStates(),
                                                                    model->getStates("collision_max_backoff")));
        EXPECT_EQ(993ull, statesWithProbability01.first.getNonZeroCount());
        EXPECT_EQ(16ull, statesWithProbability01.second.getNonZeroCount());
    }
}

TEST_F(GraphTestExplicit, ExplicitProb01) {
    storm::storage::SymbolicModelDescription modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/dtmc/crowds-5-5.pm");
    storm::prism::Program program = modelDescription.preprocess().asPrismProgram();
    std::shared_ptr<storm::models::sparse::Model<double>> model =
        storm::builder::ExplicitModelBuilder<double>(program, storm::generator::NextStateGeneratorOptions(false, true)).build();

    ASSERT_TRUE(model->getType() == storm::models::ModelType::Dtmc);

    std::pair<storm::storage::BitVector, storm::storage::BitVector> statesWithProbability01;

    ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01(*model->as<storm::models::sparse::Dtmc<double>>(),
                                                                                   storm::storage::BitVector(model->getNumberOfStates(), true),
                                                                                   model->getStates("observe0Greater1")));
    EXPECT_EQ(4409ull, statesWithProbability01.first.getNumberOfSetBits());
    EXPECT_EQ(1316ull, statesWithProbability01.second.getNumberOfSetBits());

    ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01(*model->as<storm::models::sparse::Dtmc<double>>(),
                                                                                   storm::storage::BitVector(model->getNumberOfStates(), true),
                                                                                   model->getStates("observeIGreater1")));
    EXPECT_EQ(1091ull, statesWithProbability01.first.getNumberOfSetBits());
    EXPECT_EQ(4802ull, statesWithProbability01.second.getNumberOfSetBits());

    ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01(*model->as<storm::models::sparse::Dtmc<double>>(),
                                                                                   storm::storage::BitVector(model->getNumberOfStates(), true),
                                                                                   model->getStates("observeOnlyTrueSender")));
    EXPECT_EQ(5829ull, statesWithProbability01.first.getNumberOfSetBits());
    EXPECT_EQ(1032ull, statesWithProbability01.second.getNumberOfSetBits());
}

TEST_F(GraphTestExplicit, ExplicitProb01MinMax) {
    storm::storage::SymbolicModelDescription modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/leader3.nm");
    storm::prism::Program program = modelDescription.preprocess().asPrismProgram();
    std::shared_ptr<storm::models::sparse::Model<double>> model =
        storm::builder::ExplicitModelBuilder<double>(program, storm::generator::NextStateGeneratorOptions(false, true)).build();

    ASSERT_TRUE(model->getType() == storm::models::ModelType::Mdp);

    std::pair<storm::storage::BitVector, storm::storage::BitVector> statesWithProbability01;

    ASSERT_NO_THROW(statesWithProbability01 =
                        storm::utility::graph::performProb01Min(*model->as<storm::models::sparse::Mdp<double>>(),
                                                                storm::storage::BitVector(model->getNumberOfStates(), true), model->getStates("elected")));
    EXPECT_EQ(0ull, statesWithProbability01.first.getNumberOfSetBits());
    EXPECT_EQ(364ull, statesWithProbability01.second.getNumberOfSetBits());

    ASSERT_NO_THROW(statesWithProbability01 =
                        storm::utility::graph::performProb01Max(*model->as<storm::models::sparse::Mdp<double>>(),
                                                                storm::storage::BitVector(model->getNumberOfStates(), true), model->getStates("elected")));
    EXPECT_EQ(0ull, statesWithProbability01.first.getNumberOfSetBits());
    EXPECT_EQ(364ull, statesWithProbability01.second.getNumberOfSetBits());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/coin2-2.nm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::ExplicitModelBuilder<double>(program, storm::generator::NextStateGeneratorOptions(false, true)).build();

    ASSERT_TRUE(model->getType() == storm::models::ModelType::Mdp);

    ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Min(*model->as<storm::models::sparse::Mdp<double>>(),
                                                                                      storm::storage::BitVector(model->getNumberOfStates(), true),
                                                                                      model->getStates("all_coins_equal_0")));
    EXPECT_EQ(77ull, statesWithProbability01.first.getNumberOfSetBits());
    EXPECT_EQ(149ull, statesWithProbability01.second.getNumberOfSetBits());

    ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Max(*model->as<storm::models::sparse::Mdp<double>>(),
                                                                                      storm::storage::BitVector(model->getNumberOfStates(), true),
                                                                                      model->getStates("all_coins_equal_0")));
    EXPECT_EQ(74ull, statesWithProbability01.first.getNumberOfSetBits());
    EXPECT_EQ(198ull, statesWithProbability01.second.getNumberOfSetBits());

    ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Min(*model->as<storm::models::sparse::Mdp<double>>(),
                                                                                      storm::storage::BitVector(model->getNumberOfStates(), true),
                                                                                      model->getStates("all_coins_equal_1")));
    EXPECT_EQ(94ull, statesWithProbability01.first.getNumberOfSetBits());
    EXPECT_EQ(33ull, statesWithProbability01.second.getNumberOfSetBits());

    ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Max(*model->as<storm::models::sparse::Mdp<double>>(),
                                                                                      storm::storage::BitVector(model->getNumberOfStates(), true),
                                                                                      model->getStates("all_coins_equal_1")));
    EXPECT_EQ(83ull, statesWithProbability01.first.getNumberOfSetBits());
    EXPECT_EQ(35ull, statesWithProbability01.second.getNumberOfSetBits());

    modelDescription = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/mdp/csma2-2.nm");
    program = modelDescription.preprocess().asPrismProgram();
    model = storm::builder::ExplicitModelBuilder<double>(program, storm::generator::NextStateGeneratorOptions(false, true)).build();

    ASSERT_TRUE(model->getType() == storm::models::ModelType::Mdp);

    ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Min(*model->as<storm::models::sparse::Mdp<double>>(),
                                                                                      storm::storage::BitVector(model->getNumberOfStates(), true),
                                                                                      model->getStates("collision_max_backoff")));
    EXPECT_EQ(993ull, statesWithProbability01.first.getNumberOfSetBits());
    EXPECT_EQ(16ull, statesWithProbability01.second.getNumberOfSetBits());

    ASSERT_NO_THROW(statesWithProbability01 = storm::utility::graph::performProb01Max(*model->as<storm::models::sparse::Mdp<double>>(),
                                                                                      storm::storage::BitVector(model->getNumberOfStates(), true),
                                                                                      model->getStates("collision_max_backoff")));
    EXPECT_EQ(993ull, statesWithProbability01.first.getNumberOfSetBits());
    EXPECT_EQ(16ull, statesWithProbability01.second.getNumberOfSetBits());
}

namespace {
bool anySuccessorIn(storm::storage::SparseMatrix<double> const& matrix, uint64_t row, storm::storage::BitVector const& states) {
    for (auto const& entry : matrix.getRow(row)) {
        if (states.get(entry.getColumn())) {
            return true;
        }
    }
    return false;
}

bool allSuccessorsIn(storm::storage::SparseMatrix<double> const& matrix, uint64_t row, storm::storage::BitVector const& states) {
    for (auto const& entry : matrix.getRow(row)) {
        if (!states.get(entry.getColumn())) {
            return false;
        }
    }
    return true;
}

storm::storage::BitVector explicitSmgProbGreater0(storm::storage::SparseMatrix<double> const& matrix, storm::storage::BitVector const& maximizerStates,
                                                  storm::storage::BitVector const& phiStates, storm::storage::BitVector const& psiStates) {
    storm::storage::BitVector result = psiStates;
    bool changed = true;
    while (changed) {
        changed = false;
        for (uint64_t state = 0; state < matrix.getRowGroupCount(); ++state) {
            if (result.get(state) || !phiStates.get(state)) {
                continue;
            }
            bool const isMaximizer = maximizerStates.get(state);
            bool value = !isMaximizer;
            for (uint64_t row = matrix.getRowGroupIndices()[state]; row < matrix.getRowGroupIndices()[state + 1]; ++row) {
                bool const hit = anySuccessorIn(matrix, row, result);
                value = isMaximizer ? (value || hit) : (value && hit);
            }
            if (value) {
                result.set(state);
                changed = true;
            }
        }
    }
    return result;
}

storm::storage::BitVector explicitSmgProb1(storm::storage::SparseMatrix<double> const& matrix, storm::storage::BitVector const& maximizerStates,
                                           storm::storage::BitVector const& phiStates, storm::storage::BitVector const& psiStates,
                                           storm::storage::BitVector const& greater0States) {
    storm::storage::BitVector outer = greater0States;
    while (true) {
        storm::storage::BitVector inner(matrix.getRowGroupCount(), false);
        bool changed = true;
        while (changed) {
            changed = false;
            storm::storage::BitVector next = psiStates;
            for (uint64_t state = 0; state < matrix.getRowGroupCount(); ++state) {
                if (psiStates.get(state) || !phiStates.get(state)) {
                    continue;
                }
                bool const isMaximizer = maximizerStates.get(state);
                bool value = !isMaximizer;
                for (uint64_t row = matrix.getRowGroupIndices()[state]; row < matrix.getRowGroupIndices()[state + 1]; ++row) {
                    bool const good = allSuccessorsIn(matrix, row, outer) && anySuccessorIn(matrix, row, inner);
                    value = isMaximizer ? (value || good) : (value && good);
                }
                next.set(state, value);
            }
            if (next != inner) {
                inner = next;
                changed = true;
            }
        }
        if (inner == outer) {
            return outer;
        }
        outer = inner;
    }
}

struct SmgGraphCase {
    std::string file;
    std::string constants;
};

std::vector<SmgGraphCase> smgGraphCases() {
    return {{"next_owner.nm", "start=0"}, {"next_owner.nm", "start=1"}, {"bounded_chain.nm", "start=0"}, {"bounded_leave.nm", "start=0"}, {"loop_goal.nm", ""}};
}
}  // namespace

TYPED_TEST(GraphTestSymbolic, SymbolicSmgProb01) {
    const storm::dd::DdType DdType = TestFixture::DdType;
    for (auto const& testCase : smgGraphCases()) {
        SCOPED_TRACE(testCase.file + " " + testCase.constants);
        storm::prism::Program program = storm::parser::PrismParser::parse(STORM_TEST_RESOURCES_DIR "/smg/" + testCase.file).preprocess(testCase.constants);

        auto sparseModel = storm::builder::ExplicitModelBuilder<double>(program, storm::generator::NextStateGeneratorOptions(false, true)).build();
        auto sparseSmg = sparseModel->template as<storm::models::sparse::Smg<double>>();

        typename storm::builder::DdPrismModelBuilder<DdType>::Options options;
        options.buildAllLabels = true;
        auto symbolicModel = storm::builder::DdPrismModelBuilder<DdType>().build(this->env, program, options);
        ASSERT_TRUE(symbolicModel->isOfType(storm::models::ModelType::Smg));
        auto smg = symbolicModel->template as<storm::models::symbolic::Smg<DdType>>();
        ASSERT_EQ(sparseSmg->getNumberOfStates(), smg->getNumberOfStates());

        {
            // This block is necessary, so the BDDs get disposed before the manager (contained in the model).
            storm::dd::Odd odd = smg->getReachableStates().createOdd();
            storm::storage::SparseMatrix<double> symbolicMatrix = smg->getTransitionMatrix().toMatrix(smg->getNondeterminismVariables(), odd, odd);
            storm::dd::Bdd<DdType> const transitionBdd = smg->getTransitionMatrix().notZero();

            std::vector<std::pair<std::string, std::string>> formulas = {{"true", "goal"}};
            for (std::string const phiLabel : {"phi", "phi2"}) {
                if (sparseSmg->hasLabel(phiLabel)) {
                    formulas.emplace_back(phiLabel, "goal");
                }
            }
            for (auto const& nameAndIndex : sparseSmg->getPlayerNamesToIndex()) {
                storm::storage::BitVector sparseOwned = sparseSmg->computeStatesOfCoalition(storm::logic::PlayerCoalition({nameAndIndex.first}));
                storm::dd::Bdd<DdType> symbolicOwned = smg->getStatesOfCoalition(storm::logic::PlayerCoalition({nameAndIndex.first}));
                for (bool maximizerIsCoalition : {true, false}) {
                    storm::storage::BitVector sparseMaximizer = maximizerIsCoalition ? sparseOwned : ~sparseOwned;
                    storm::dd::Bdd<DdType> symbolicMaximizer = maximizerIsCoalition ? symbolicOwned : (!symbolicOwned && smg->getReachableStates());
                    storm::storage::BitVector explicitMaximizer = symbolicMaximizer.toVector(odd);
                    for (auto const& formula : formulas) {
                        SCOPED_TRACE("player " + nameAndIndex.first + (maximizerIsCoalition ? " max " : " min ") + formula.first + " U " + formula.second);
                        storm::storage::BitVector sparsePhi =
                            formula.first == "true" ? storm::storage::BitVector(sparseSmg->getNumberOfStates(), true) : sparseSmg->getStates(formula.first);
                        storm::storage::BitVector sparsePsi = sparseSmg->getStates(formula.second);
                        storm::dd::Bdd<DdType> symbolicPhi = formula.first == "true" ? smg->getReachableStates() : smg->getStates(formula.first);
                        storm::dd::Bdd<DdType> symbolicPsi = smg->getStates(formula.second);

                        auto symbolic = storm::utility::graph::performProb01Smg(*smg, transitionBdd, symbolicMaximizer, symbolicPhi, symbolicPsi);
                        storm::storage::BitVector symbolicProb0 = symbolic.first.toVector(odd);
                        storm::storage::BitVector symbolicProb1 = symbolic.second.toVector(odd);

                        storm::storage::BitVector sparseGreater0 =
                            explicitSmgProbGreater0(sparseSmg->getTransitionMatrix(), sparseMaximizer, sparsePhi, sparsePsi);
                        storm::storage::BitVector sparseProb1 =
                            explicitSmgProb1(sparseSmg->getTransitionMatrix(), sparseMaximizer, sparsePhi, sparsePsi, sparseGreater0);
                        EXPECT_EQ((~sparseGreater0).getNumberOfSetBits(), symbolicProb0.getNumberOfSetBits());
                        EXPECT_EQ(sparseProb1.getNumberOfSetBits(), symbolicProb1.getNumberOfSetBits());

                        storm::storage::BitVector extractedGreater0 =
                            explicitSmgProbGreater0(symbolicMatrix, explicitMaximizer, symbolicPhi.toVector(odd), symbolicPsi.toVector(odd));
                        EXPECT_EQ(~extractedGreater0, symbolicProb0);
                        EXPECT_EQ(explicitSmgProb1(symbolicMatrix, explicitMaximizer, symbolicPhi.toVector(odd), symbolicPsi.toVector(odd), extractedGreater0),
                                  symbolicProb1);
                        EXPECT_TRUE((symbolic.first && symbolic.second).isZero());
                    }
                }
            }
        }
    }
}
