#include "storm-config.h"
#include "test/storm_gtest.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>

#include "storm-parsers/parser/FormulaParser.h"
#include "storm-parsers/parser/PrismParser.h"
#include "storm/builder/DdPrismModelBuilder.h"
#include "storm/environment/Environment.h"
#include "storm/environment/modelchecker/ModelCheckerEnvironment.h"
#include "storm/exceptions/FileIoException.h"
#include "storm/exceptions/InvalidArgumentException.h"
#include "storm/exceptions/NotSupportedException.h"
#include "storm/exceptions/WrongFormatException.h"
#include "storm/modelchecker/CheckTask.h"
#include "storm/modelchecker/prctl/SymbolicMdpPrctlModelChecker.h"
#include "storm/modelchecker/results/SymbolicQuantitativeCheckResult.h"
#include "storm/models/symbolic/Mdp.h"
#include "storm/models/symbolic/StandardRewardModel.h"
#include "storm/storage/dd/Add.h"
#include "storm/storage/dd/Bdd.h"
#include "storm/storage/dd/DdBundle.h"
#include "storm/storage/dd/DdManager.h"
#include "storm/storage/dd/DdMetaVariable.h"

#ifdef STORM_HAVE_SYLVAN

namespace {
constexpr storm::dd::DdType Sylvan = storm::dd::DdType::Sylvan;
using SylvanAdd = storm::dd::Add<Sylvan, double>;

// Creates a unique temporary file name that is removed on destruction.
class TempFile {
   public:
    TempFile() {
        static int counter = 0;
        path = (std::filesystem::temp_directory_path() / ("storm_dd_persistence_test_" + std::to_string(::getpid()) + "_" + std::to_string(counter++) + ".dd"))
                   .string();
    }
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    std::string path;
};

// Enumerates all (non-zero) entries of the ADD as a map from a manager-independent key (meta variable names and values) to the value.
std::map<std::string, double> dump(storm::dd::Add<Sylvan, double> const& add) {
    std::map<std::string, double> result;
    auto& manager = add.getDdManager();
    std::map<std::string, storm::expressions::Variable> variables;
    for (auto const& v : add.getContainedMetaVariables()) {
        variables.emplace(v.getName(), v);
    }
    for (auto it = add.begin(), ite = add.end(); it != ite; ++it) {
        auto entry = *it;
        std::stringstream key;
        for (auto const& v : variables) {
            switch (manager.getMetaVariable(v.second).getType()) {
                case storm::dd::MetaVariableType::Bool:
                    key << v.first << "=" << entry.first.getBooleanValue(v.second) << ";";
                    break;
                case storm::dd::MetaVariableType::Int:
                    key << v.first << "=" << entry.first.getIntegerValue(v.second) << ";";
                    break;
                case storm::dd::MetaVariableType::BitVector:
                    key << v.first << "=" << entry.first.getBitVectorValue(v.second) << ";";
                    break;
            }
        }
        result[key.str()] = entry.second;
    }
    return result;
}

std::vector<uint8_t> readFile(std::string const& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void writeFile(std::string const& path, std::vector<uint8_t> const& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<char const*>(bytes.data()), bytes.size());
}

// Runs f and checks that it throws an exception of type E whose message contains the given text.
template<typename E, typename F>
void expectThrowWithMessage(F&& f, std::string const& text) {
    try {
        f();
        FAIL() << "Expected an exception containing '" << text << "'.";
    } catch (E const& e) {
        EXPECT_NE(std::string(e.what()).find(text), std::string::npos) << "Message was: " << e.what();
    } catch (std::exception const& e) {
        FAIL() << "Wrong exception type, message: " << e.what();
    }
}

struct TestAdd {
    std::shared_ptr<storm::dd::DdManager<Sylvan>> manager = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
    storm::expressions::Variable b, bPrime, i, iPrime, bv, unrelated;
    storm::dd::Add<Sylvan, double> add;
    storm::dd::Bdd<Sylvan> bdd;

    // The same function over the given meta variables (used to compare a loaded ADD to a freshly built one in another manager).
    static storm::dd::Add<Sylvan, double> build(storm::dd::DdManager<Sylvan>& manager, storm::expressions::Variable const& b,
                                                storm::expressions::Variable const& bPrime, storm::expressions::Variable const& i,
                                                storm::expressions::Variable const& iPrime, storm::expressions::Variable const& bv) {
        auto add = manager.getIdentity<double>(i) + manager.getEncoding(b, 1).toAdd<double>() * manager.getConstant(2.5) +
                   manager.getEncoding(bPrime, 0).ite(manager.getIdentity<double>(iPrime), manager.getConstant(-0.125)) +
                   manager.getEncoding(bv, 5).toAdd<double>() * manager.getConstant(1.0 / 3.0);
        add += manager.getEncoding(i, 4).ite(manager.getConstant(std::numeric_limits<double>::infinity()), manager.getAddZero<double>());
        return add;
    }

    // Meta variables of several types; an unrelated variable sits between them (a gap in the DD variable indices).
    TestAdd() {
        std::tie(b, bPrime) = manager->addMetaVariable("b");
        auto iVars = manager->addMetaVariable("i", 3, 9, 2);
        i = iVars[0];
        iPrime = iVars[1];
        unrelated = manager->addMetaVariable("unrelated", 0, 30, 1)[0];
        bv = manager->addBitVectorMetaVariable("bv", 3, 1)[0];

        add = build(*manager, b, bPrime, i, iPrime, bv);
        bdd = add.greater(3.0) || manager->getEncoding(bv, 2);
    }
};
}  // namespace

TEST(DdPersistenceTest, AddRoundTripIntoFreshManager) {
    TestAdd source;
    TempFile file;
    ASSERT_GT(source.add.getNodeCount(), 5ul);
    source.add.save(file.path);

    auto target = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
    auto loaded = SylvanAdd::load(*target, file.path);

    EXPECT_EQ(source.add.getNodeCount(), loaded.getNodeCount());
    EXPECT_EQ(source.add.getContainedMetaVariables().size(), loaded.getContainedMetaVariables().size());
    EXPECT_FALSE(loaded.containsMetaVariable(source.unrelated));
    EXPECT_FALSE(target->hasMetaVariable("unrelated"));
    EXPECT_TRUE(target->hasMetaVariable("bv"));
    EXPECT_EQ(storm::dd::MetaVariableType::BitVector, target->getMetaVariable(target->getMetaVariable("bv")).getType());
    EXPECT_EQ(3ul, target->getMetaVariable(target->getMetaVariable("bv")).getNumberOfDdVariables());
    EXPECT_EQ(3, target->getMetaVariable(target->getMetaVariable("i")).getLow());
    EXPECT_EQ(9, target->getMetaVariable(target->getMetaVariable("i")).getHigh());
    EXPECT_TRUE(target->hasMetaVariable("i'"));

    // Sylvan variable indices are process global, so the loaded variables carry other indices than the saved ones.
    EXPECT_NE(source.manager->getMetaVariable(source.i).getIndices(), target->getMetaVariable(target->getMetaVariable("i")).getIndices());

    auto expected = dump(source.add);
    auto actual = dump(loaded);
    EXPECT_GT(expected.size(), 100ul);
    EXPECT_EQ(expected, actual);
    EXPECT_TRUE(actual.at(actual.begin()->first) == actual.begin()->second);  // sanity
    bool foundInfinity = false;
    for (auto const& e : actual) {
        foundInfinity |= std::isinf(e.second);
    }
    EXPECT_TRUE(foundInfinity);
}

TEST(DdPersistenceTest, DoubleLeavesRoundTripExactly) {
    auto manager = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
    auto x = manager->addBitVectorMetaVariable("x", 3, 1)[0];
    std::vector<double> values = {0.0, -0.0, 0.1, 1.0 / 3.0, std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::max(),
                                  -std::numeric_limits<double>::infinity(), 1e-300};
    storm::dd::Add<Sylvan, double> add = manager->getAddZero<double>();
    for (uint64_t k = 0; k < values.size(); ++k) {
        add = manager->getEncoding(x, k).ite(manager->getConstant(values[k]), add);
    }
    TempFile file;
    add.save(file.path);
    auto target = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
    auto loaded = SylvanAdd::load(*target, file.path);
    auto xLoaded = target->getMetaVariable("x");
    for (uint64_t k = 0; k < values.size(); ++k) {
        // Evaluate the loaded ADD at x = k by abstracting with the encoding.
        double v = target->getEncoding(xLoaded, k).ite(loaded, target->getAddZero<double>()).getMax();
        if (values[k] < 0.0) {
            v = -target->getEncoding(xLoaded, k).ite(-loaded, target->getAddZero<double>()).getMax();
        }
        if (values[k] == 0.0) {
            EXPECT_EQ(0.0, v);
        } else {
            EXPECT_EQ(values[k], v) << "at " << k;
        }
    }
    // Bit-exact check of a non-trivial value.
    auto entries = dump(loaded);
    EXPECT_EQ(1.0 / 3.0, entries.at("x=3;"));
}

TEST(DdPersistenceTest, ConstantDds) {
    auto manager = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
    manager->addMetaVariable("c");
    TempFile file;
    auto target = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());

    manager->getConstant(7.25).save(file.path);
    EXPECT_EQ(manager->getConstant(7.25).getMax(), SylvanAdd::load(*target, file.path).getMax());
    EXPECT_EQ(0ul, SylvanAdd::load(*target, file.path).getContainedMetaVariables().size());

    manager->getBddOne().save(file.path);
    EXPECT_TRUE(storm::dd::Bdd<Sylvan>::load(*target, file.path).isOne());
    manager->getBddZero().save(file.path);
    EXPECT_TRUE(storm::dd::Bdd<Sylvan>::load(*target, file.path).isZero());
}

TEST(DdPersistenceTest, BddRoundTrip) {
    TestAdd source;
    TempFile file;
    source.bdd.save(file.path);
    auto target = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
    auto loaded = storm::dd::Bdd<Sylvan>::load(*target, file.path);
    EXPECT_EQ(source.bdd.getNodeCount(), loaded.getNodeCount());
    EXPECT_EQ(source.bdd.getNonZeroCount(), loaded.getNonZeroCount());
    EXPECT_EQ(dump(source.bdd.template toAdd<double>()), dump(loaded.template toAdd<double>()));
}

TEST(DdPersistenceTest, LoadIntoSameManagerIsIdentity) {
    TestAdd source;
    TempFile file;
    source.add.save(file.path);
    // All meta variables exist and are validated; the indices are aligned, so the very same DD is obtained.
    auto loaded = SylvanAdd::load(*source.manager, file.path);
    EXPECT_TRUE(loaded == source.add);
}

TEST(DdPersistenceTest, LoadIntoManagerWithUnrelatedMetaVariables) {
    TestAdd source;
    TempFile file;
    source.add.save(file.path);

    // The target manager has unrelated variables, one of them in between: indices are offset and interleaved with other variables.
    auto target = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
    target->addMetaVariable("foo", 0, 100, 2);
    target->addMetaVariable("bar");
    // 'i' already exists with matching range and layers and is therefore validated and reused; 'b' and 'bv' are created.
    auto existingI = target->addMetaVariable("i", 3, 9, 2);
    target->addBitVectorMetaVariable("baz", 4, 1);
    auto loaded = SylvanAdd::load(*target, file.path);

    EXPECT_EQ(existingI[0], target->getMetaVariable("i"));
    EXPECT_TRUE(loaded.containsMetaVariable(existingI[0]));
    // foo, foo', bar, bar', i, i', baz plus the created b, b', bv ('unrelated' is not contained in the DD and thus not saved).
    EXPECT_EQ(10ul, target->getAllMetaVariableNames().size());
    // The loaded ADD is canonically equal to the function built directly over the target's meta variables (canonical comparison; the ADD iterator is not used here because it can skip entries for unusual variable orders).
    EXPECT_TRUE(loaded == TestAdd::build(*target, target->getMetaVariable("b"), target->getMetaVariable("b'"), target->getMetaVariable("i"),
                                         target->getMetaVariable("i'"), target->getMetaVariable("bv")));

    // Loading twice into the same manager yields the same DD (layout is validated, indices are then aligned).
    auto loadedAgain = SylvanAdd::load(*target, file.path);
    EXPECT_TRUE(loaded == loadedAgain);
}

TEST(DdPersistenceTest, LayoutConflictsAreReported) {
    TestAdd source;
    TempFile file;
    source.add.save(file.path);
    {
        auto target = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
        target->addMetaVariable("i", 3, 10, 2);  // wrong range
        expectThrowWithMessage<storm::exceptions::InvalidArgumentException>([&]() { SylvanAdd::load(*target, file.path); }, "conflicts");
    }
    {
        auto target = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
        target->addMetaVariable("i", 3, 9, 1);  // too few layers
        expectThrowWithMessage<storm::exceptions::InvalidArgumentException>([&]() { SylvanAdd::load(*target, file.path); }, "i'");
    }
    {
        auto target = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
        target->addMetaVariable("b", 0, 1, 2);  // int instead of bool
        expectThrowWithMessage<storm::exceptions::InvalidArgumentException>([&]() { SylvanAdd::load(*target, file.path); }, "conflicts");
    }
}

TEST(DdPersistenceTest, BundleSharesOneLayout) {
    TestAdd source;
    TempFile file;
    storm::dd::DdBundle<Sylvan> bundle;
    bundle.addAdd("values", source.add);
    bundle.addAdd("other", source.add * source.manager->getConstant(2.0));
    bundle.addBdd("mask", source.bdd);
    bundle.addLayoutMetaVariables({source.unrelated});
    bundle.setAttribute("names", {"a", "b"});
    bundle.setAttribute("flag", {"true"});
    auto layout = bundle.computeLayout();
    // One entry per meta variable although several DDs use them (plus the explicitly requested one).
    std::set<std::string> names;
    for (auto const& mv : layout.metaVariables) {
        EXPECT_TRUE(names.insert(mv.name).second) << mv.name;
    }
    EXPECT_EQ(6ul, names.size());
    EXPECT_TRUE(names.count("unrelated"));
    bundle.save(file.path);

    auto target = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
    target->addMetaVariable("pad", 0, 7, 1);
    auto loaded = storm::dd::DdBundle<Sylvan>::load(*target, file.path);
    EXPECT_TRUE(target->hasMetaVariable("unrelated"));
    EXPECT_EQ((std::vector<std::string>{"other", "values"}), loaded.getAddNames());
    EXPECT_EQ((std::vector<std::string>{"mask"}), loaded.getBddNames());
    EXPECT_EQ((std::vector<std::string>{"a", "b"}), loaded.getAttribute("names"));
    EXPECT_EQ((std::vector<std::string>{"true"}), loaded.getAttribute("flag"));
    EXPECT_FALSE(loaded.hasAttribute("nothing"));
    EXPECT_EQ(dump(source.add), dump(loaded.getAdd("values")));
    EXPECT_EQ(dump(source.add * source.manager->getConstant(2.0)), dump(loaded.getAdd("other")));
    EXPECT_EQ(dump(source.bdd.template toAdd<double>()), dump(loaded.getBdd("mask").template toAdd<double>()));
    // All DDs of the bundle live in the same manager, and their variables are consistent with each other.
    EXPECT_TRUE(&loaded.getAdd("values").getDdManager() == target.get());
    auto combined = loaded.getAdd("values") * loaded.getBdd("mask").template toAdd<double>();
    EXPECT_EQ(dump(source.add * source.bdd.template toAdd<double>()), dump(combined));
}

TEST(DdPersistenceTest, BundleRejectsMixedManagers) {
    TestAdd a, b;
    storm::dd::DdBundle<Sylvan> bundle;
    bundle.addAdd("a", a.add);
    bundle.addAdd("b", b.add);
    TempFile file;
    EXPECT_THROW(bundle.save(file.path), storm::exceptions::InvalidArgumentException);
    storm::dd::DdBundle<Sylvan> empty;
    EXPECT_THROW(empty.save(file.path), storm::exceptions::InvalidArgumentException);
}

TEST(DdPersistenceTest, FileErrors) {
    TestAdd source;
    TempFile file;
    source.add.save(file.path);
    std::vector<uint8_t> bytes = readFile(file.path);
    ASSERT_GT(bytes.size(), 100ul);
    auto target = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
    auto load = [&]() { SylvanAdd::load(*target, file.path); };

    // Truncated at several places (magic, layout, entry table, body).
    for (size_t keep : {size_t(0), size_t(5), size_t(30), bytes.size() / 2, bytes.size() - 1}) {
        writeFile(file.path, std::vector<uint8_t>(bytes.begin(), bytes.begin() + keep));
        expectThrowWithMessage<storm::exceptions::FileIoException>(load, "truncated");
    }
    // Trailing data.
    {
        auto extended = bytes;
        extended.push_back(0);
        writeFile(file.path, extended);
        expectThrowWithMessage<storm::exceptions::FileIoException>(load, "corrupt");
    }
    // Not a DD file.
    {
        auto garbage = bytes;
        garbage[0] = 'X';
        writeFile(file.path, garbage);
        expectThrowWithMessage<storm::exceptions::WrongFormatException>(load, "not a Storm DD file");
    }
    // Wrong version (bytes 12..15, see the file format description in DdBundle.h).
    {
        auto wrongVersion = bytes;
        wrongVersion[12] = 99;
        writeFile(file.path, wrongVersion);
        expectThrowWithMessage<storm::exceptions::NotSupportedException>(load, "format version 99");
    }
    // Wrong DD library (byte 16).
    {
        auto wrongLibrary = bytes;
        wrongLibrary[16] = static_cast<uint8_t>(storm::dd::DdType::CUDD);
        writeFile(file.path, wrongLibrary);
        expectThrowWithMessage<storm::exceptions::InvalidArgumentException>(load, "different DD library");
    }
    // Wrong DD type: a BDD file is not an ADD file and vice versa.
    {
        source.bdd.save(file.path);
        expectThrowWithMessage<storm::exceptions::InvalidArgumentException>(load, "exactly one ADD");
        source.add.save(file.path);
        expectThrowWithMessage<storm::exceptions::InvalidArgumentException>([&]() { storm::dd::Bdd<Sylvan>::load(*target, file.path); }, "exactly one BDD");
    }
    // Missing file.
    {
        std::filesystem::remove(file.path);
        EXPECT_THROW(load(), storm::exceptions::FileIoException);
    }
    // After all these failures the manager is still usable.
    source.add.save(file.path);
    EXPECT_EQ(dump(source.add), dump(SylvanAdd::load(*target, file.path)));
}

TEST(DdPersistenceTest, UnsupportedValueTypes) {
    auto manager = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
    manager->addMetaVariable("x", 0, 3, 1);
    TempFile file;
    EXPECT_THROW(manager->getAddZero<uint_fast64_t>().save(file.path), storm::exceptions::NotSupportedException);
    using Uint64Add = storm::dd::Add<Sylvan, uint_fast64_t>;
    EXPECT_THROW(Uint64Add::load(*manager, file.path), storm::exceptions::NotSupportedException);
}

#ifdef STORM_HAVE_CUDD
TEST(DdPersistenceTest, CuddIsUnsupported) {
    auto manager = std::make_shared<storm::dd::DdManager<storm::dd::DdType::CUDD>>(storm::Environment());
    manager->addMetaVariable("x", 0, 3, 1);
    TempFile file;
    expectThrowWithMessage<storm::exceptions::NotSupportedException>([&]() { manager->getAddZero<double>().save(file.path); }, "only supported for Sylvan");
    expectThrowWithMessage<storm::exceptions::NotSupportedException>([&]() { manager->getBddOne().save(file.path); }, "only supported for Sylvan");
    expectThrowWithMessage<storm::exceptions::NotSupportedException>(
        [&]() { storm::dd::Add<storm::dd::DdType::CUDD, double>::load(*manager, file.path); }, "only supported for Sylvan");
}
#endif

namespace {
// A small MDP with named actions: in state 0, action 'a' reaches the goal with probability 0.5 (otherwise a sink), 'b' always ends in the sink,
// 'c' reaches the goal with probability 0.8 via an intermediate state and 'd' loops. Hence, Pmax=0.8 (c), Pmin=0 (b or d).
std::string const MdpText = R"(
mdp
module m
  s : [0..4] init 0;
  [a] s=0 -> 0.5:(s'=1) + 0.5:(s'=3);
  [b] s=0 -> (s'=3);
  [c] s=0 -> 0.8:(s'=2) + 0.2:(s'=3);
  [d] s=0 -> (s'=0);
  [] s=1 -> (s'=4);
  [] s=2 -> (s'=4);
  [] s=3 -> (s'=3);
  [] s=4 -> (s'=4);
endmodule
label "goal" = s=4;
)";

struct MaskFixture {
    std::shared_ptr<storm::models::symbolic::Mdp<Sylvan, double>> model;
    std::unique_ptr<storm::modelchecker::CheckResult> checkResult;
    storm::dd::Add<Sylvan, double> choiceValues;
    storm::dd::Bdd<Sylvan> validStateChoices;

    MaskFixture(std::string const& property) {
        storm::prism::Program program = storm::parser::PrismParser::parseFromString(MdpText, "test");
        model = storm::builder::DdPrismModelBuilder<Sylvan, double>().build(storm::Environment(), program)->template as<storm::models::symbolic::Mdp<Sylvan, double>>();
        storm::parser::FormulaParser parser(program);
        auto formula = parser.parseSingleFormulaFromString(property);
        storm::Environment env;
        env.modelchecker().setProduceChoiceValues(true);
        storm::modelchecker::SymbolicMdpPrctlModelChecker<storm::models::symbolic::Mdp<Sylvan, double>> checker(*model);
        model->getManager().execute([&]() {
            checkResult = checker.check(env, storm::modelchecker::CheckTask<storm::logic::Formula, double>(*formula, true));
            auto& quantitative = checkResult->template asSymbolicQuantitativeCheckResult<Sylvan, double>();
            EXPECT_TRUE(quantitative.hasChoiceValues());
            choiceValues = quantitative.getChoiceValues();
            validStateChoices = storm::modelchecker::SymbolicQuantitativeCheckResult<Sylvan, double>::getValidStateChoices(*model);
        });
    }

    using Result = storm::modelchecker::SymbolicQuantitativeCheckResult<Sylvan, double>;

    static storm::OptimizationDirection direction(bool isMinimize) {
        return isMinimize ? storm::OptimizationDirection::Minimize : storm::OptimizationDirection::Maximize;
    }

    storm::dd::Add<Sylvan, double> liveMask(double threshold, bool isMinimize) {
        storm::dd::Add<Sylvan, double> result;
        model->getManager().execute(
            [&]() { result = Result::computeMaskAdd(*model, model->getTransitionMatrix(), choiceValues, threshold, direction(isMinimize)); });
        return result;
    }

    // The mask value of state s = value.
    double maskAt(storm::dd::Add<Sylvan, double> const& mask, int64_t value) {
        auto& manager = mask.getDdManager();
        auto state = manager.getMetaVariable("s");
        return (mask * manager.getEncoding(state, value).toAdd<double>()).getMax();
    }
};
}  // namespace

TEST(DdPersistenceTest, AccessorsDescribeTheModel) {
    MaskFixture fixture("Pmax=? [F \"goal\"]");
    using Result = MaskFixture::Result;
    auto actionNames = Result::getOrderedActionLabelVariableNames(*fixture.model);
    auto nondetNames = Result::getNondeterminismVariableNames(*fixture.model);
    ASSERT_GE(actionNames.size(), 1ul);
    ASSERT_GE(nondetNames.size(), actionNames.size());
    for (auto const& name : actionNames) {
        EXPECT_NE(std::find(nondetNames.begin(), nondetNames.end(), name), nondetNames.end());
        EXPECT_NE(name.find("nondet"), 0ul);
    }
    auto variables = Result::getOrderedActionLabelVariables(*fixture.model);
    ASSERT_EQ(actionNames.size(), variables.size());
    for (uint64_t k = 0; k < variables.size(); ++k) {
        EXPECT_EQ(actionNames[k], variables[k].getName());
    }
    EXPECT_TRUE(fixture.validStateChoices == fixture.model->getTransitionMatrix().notZero().existsAbstract(fixture.model->getColumnVariables()));
}

TEST(DdPersistenceTest, ModelFreeMaskEqualsLiveMask) {
    for (bool isMinimize : {false, true}) {
        MaskFixture fixture(isMinimize ? "Pmin=? [F \"goal\"]" : "Pmax=? [F \"goal\"]");
        using Result = MaskFixture::Result;

        // Save everything the model-free computation needs in a single bundle.
        TempFile file;
        {
            storm::dd::DdBundle<Sylvan> bundle;
            bundle.addAdd("choice_values", fixture.choiceValues);
            bundle.addBdd("valid_state_choices", fixture.validStateChoices);
            bundle.setAttribute("nondeterminism_variables", Result::getNondeterminismVariableNames(*fixture.model));
            bundle.setAttribute("action_label_variables", Result::getOrderedActionLabelVariableNames(*fixture.model));
            bundle.setAttribute("is_minimize", {isMinimize ? "true" : "false"});
            std::set<storm::expressions::Variable> layoutVariables = fixture.model->getNondeterminismVariables();
            layoutVariables.insert(fixture.model->getRowVariables().begin(), fixture.model->getRowVariables().end());
            bundle.addLayoutMetaVariables(layoutVariables);
            fixture.model->getManager().execute([&]() { bundle.save(file.path); });
        }

        // Load into a new manager that has other variables; the model is not needed from here on.
        auto manager = std::make_shared<storm::dd::DdManager<Sylvan>>(storm::Environment());
        manager->addMetaVariable("unrelated", 0, 5, 2);
        auto bundle = storm::dd::DdBundle<Sylvan>::load(*manager, file.path);
        std::set<storm::expressions::Variable> nondetVariables;
        for (auto const& name : bundle.getAttribute("nondeterminism_variables")) {
            nondetVariables.insert(manager->getMetaVariable(name));
        }
        std::vector<storm::expressions::Variable> actionVariables;
        for (auto const& name : bundle.getAttribute("action_label_variables")) {
            actionVariables.push_back(manager->getMetaVariable(name));
        }
        ASSERT_GE(actionVariables.size(), 1ul);
        bool loadedIsMinimize = bundle.getAttribute("is_minimize").front() == "true";
        EXPECT_EQ(isMinimize, loadedIsMinimize);

        bool someNonTrivial = false;
        for (double threshold : {0.0, 0.1, 0.25, 0.5, 0.75, 0.8, 0.9, 1.0}) {
            auto live = fixture.liveMask(threshold, isMinimize);
            storm::dd::Add<Sylvan, double> modelFree;
            manager->execute([&]() {
                modelFree = Result::computeMaskAdd(*manager, bundle.getBdd("valid_state_choices"), bundle.getAdd("choice_values"), nondetVariables,
                                                   actionVariables, MaskFixture::direction(loadedIsMinimize), threshold);
            });
            EXPECT_EQ(dump(live), dump(modelFree)) << "threshold " << threshold << (isMinimize ? " (min)" : " (max)");
            someNonTrivial |= !dump(live).empty();
        }
        EXPECT_TRUE(someNonTrivial);

        // The model-free function is the single implementation: the model-based overload agrees by construction, also on the same manager.
        auto direct = Result::computeMaskAdd(fixture.model->getManager(), fixture.validStateChoices, fixture.choiceValues,
                                             fixture.model->getNondeterminismVariables(), Result::getOrderedActionLabelVariables(*fixture.model),
                                             MaskFixture::direction(isMinimize), 0.5);
        EXPECT_TRUE(direct == fixture.liveMask(0.5, isMinimize));
    }
}

TEST(DdPersistenceTest, PminShieldDirection) {
    // Pmin: the safe choices are those with value <= threshold (the optimal choices for threshold = Pmin value).
    MaskFixture pmin("Pmin=? [F \"goal\"]");
    using Result = MaskFixture::Result;
    auto names = Result::getOrderedActionLabelVariableNames(*pmin.model);

    // State 0 has four actions a, b, c, d with values 0.5, 0, 0.8, 0 (b and d are optimal for Pmin).
    // The mask value of state 0 is a bit set over the action label variables; count the number of safe choices instead.
    auto popcount = [](double mask) {
        uint64_t m = static_cast<uint64_t>(mask), c = 0;
        for (; m; m >>= 1) {
            c += m & 1;
        }
        return c;
    };
    // The number of bits is not the number of actions (bit i = i-th action variable), so compare masks with the manually derived expectation
    // using the choice values of state 0.
    auto const values = dump(pmin.choiceValues);
    std::vector<double> q;
    for (auto const& e : values) {
        if (e.first.find("s=0;") != std::string::npos) {
            q.push_back(e.second);
        }
    }
    // Choices with value 0 are not enumerated by the ADD iterator (zero is the default), so only a and c show up.
    std::sort(q.begin(), q.end());
    ASSERT_EQ(2ul, q.size());
    EXPECT_NEAR(0.5, q[0], 1e-9);
    EXPECT_NEAR(0.8, q[1], 1e-9);

    // Each action label has its own action variable, in the order of the model's variable set. The mask value of state 0 has one bit per
    // action variable; the bit of an action is set iff the action is safe. Determine the bit of each action from the live model.
    ASSERT_EQ(4ul, names.size());
    // Values of the choices in state 0 under Pmin (computed above): a = 0.5, b = 0, c = 0.8, d = 0 (loop; value of state 0 itself).
    // We identify the action bits by the masks themselves: with threshold 0.5 the safe set is {a, b, d} and with 0 it is {b, d}.
    double const safeAtZero = pmin.maskAt(pmin.liveMask(0.0, true), 0);
    double const safeAtHalf = pmin.maskAt(pmin.liveMask(0.5, true), 0);
    double const safeAtTwo = pmin.maskAt(pmin.liveMask(2.0, true), 0);
    double const safeAtMinusOne = pmin.maskAt(pmin.liveMask(-1.0, true), 0);
    EXPECT_EQ(0.0, safeAtMinusOne);
    EXPECT_EQ(15.0, safeAtTwo);                  // all four actions
    EXPECT_EQ(2ul, popcount(safeAtZero));          // only the optimal actions b and d are safe for threshold = Pmin value
    EXPECT_EQ(3ul, popcount(safeAtHalf));          // a, b, d
    EXPECT_EQ(uint64_t(safeAtZero), uint64_t(safeAtZero) & uint64_t(safeAtHalf));  // monotone in the threshold

    // The previous behavior (value >= threshold) marks every choice as safe for threshold = Pmin value: this is the inverted direction.
    EXPECT_EQ(15.0, pmin.maskAt(pmin.liveMask(0.0, false), 0));
    // The default argument of the model-based overload keeps the maximizing behavior.
    EXPECT_TRUE(Result::computeMaskAdd(*pmin.model, pmin.model->getTransitionMatrix(), pmin.choiceValues, 0.0) == pmin.liveMask(0.0, false));

    // Pmax with a threshold just below the Pmax value (0.8) marks the optimal choice 'c' and the looping choice 'd' (also of value 0.8).
    MaskFixture pmax("Pmax=? [F \"goal\"]");
    auto maxMask = pmax.liveMask(0.8 - 1e-9, false);
    EXPECT_TRUE(maxMask == Result::computeMaskAdd(*pmax.model, pmax.model->getTransitionMatrix(), pmax.choiceValues, 0.8 - 1e-9));
    EXPECT_EQ(2ul, popcount(pmax.maskAt(maxMask, 0)));
    EXPECT_EQ(15.0, pmax.maskAt(pmax.liveMask(0.0, false), 0));
}

#endif  // STORM_HAVE_SYLVAN
