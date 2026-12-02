#include "storm/storage/dd/DdBundle.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>

#include "storm/adapters/sylvan.h"
#include "storm/exceptions/FileIoException.h"
#include "storm/exceptions/InvalidArgumentException.h"
#include "storm/exceptions/MissingLibraryException.h"
#include "storm/exceptions/NotSupportedException.h"
#include "storm/exceptions/WrongFormatException.h"
#include "storm/utility/macros.h"

namespace storm {
namespace dd {

namespace {
constexpr char Magic[8] = {'S', 'T', 'O', 'R', 'M', 'D', 'D', '\0'};
constexpr uint32_t EndiannessMarker = 0x01020304u;

enum class EntryKind : uint8_t { Bdd = 0, Add = 1 };
enum class LeafType : uint8_t { None = 0, Double = 1 };

struct EntryHeader {
    std::string name;
    EntryKind kind;
    LeafType leafType;
    std::vector<std::string> containedMetaVariables;
};

uint64_t countPrimes(std::string const& name) {
    uint64_t result = 0;
    while (result < name.size() && name[name.size() - 1 - result] == '\'') {
        ++result;
    }
    return result;
}

std::string baseName(std::string const& name) {
    return name.substr(0, name.size() - countPrimes(name));
}

class FileWriter {
   public:
    FileWriter(std::string const& filename) : filename(filename), file(std::fopen(filename.c_str(), "wb")) {
        STORM_LOG_THROW(file != nullptr, storm::exceptions::FileIoException, "Unable to open '" << filename << "' for writing.");
    }
    ~FileWriter() {
        if (file) {
            std::fclose(file);
        }
    }
    FILE* get() {
        return file;
    }
    void raw(void const* data, size_t size) {
        STORM_LOG_THROW(std::fwrite(data, 1, size, file) == size, storm::exceptions::FileIoException, "Unable to write to '" << filename << "'.");
    }
    template<typename T>
    void value(T const& v) {
        raw(&v, sizeof(T));
    }
    void string(std::string const& s) {
        value<uint64_t>(s.size());
        raw(s.data(), s.size());
    }
    void strings(std::vector<std::string> const& v) {
        value<uint64_t>(v.size());
        for (auto const& s : v) {
            string(s);
        }
    }
    void close() {
        int result = std::fclose(file);
        file = nullptr;
        STORM_LOG_THROW(result == 0, storm::exceptions::FileIoException, "Unable to finish writing '" << filename << "'.");
    }

   private:
    std::string filename;
    FILE* file;
};

class FileReader {
   public:
    FileReader(std::string const& filename) : filename(filename), file(std::fopen(filename.c_str(), "rb")) {
        STORM_LOG_THROW(file != nullptr, storm::exceptions::FileIoException, "Unable to open '" << filename << "' for reading.");
        std::fseek(file, 0, SEEK_END);
        long end = std::ftell(file);
        std::fseek(file, 0, SEEK_SET);
        STORM_LOG_THROW(end >= 0, storm::exceptions::FileIoException, "Unable to determine the size of '" << filename << "'.");
        size = static_cast<uint64_t>(end);
    }
    ~FileReader() {
        if (file) {
            std::fclose(file);
        }
    }
    FILE* get() {
        return file;
    }
    uint64_t remaining() const {
        long pos = std::ftell(file);
        return pos < 0 ? 0 : size - static_cast<uint64_t>(pos);
    }
    void truncated() const {
        STORM_LOG_THROW(false, storm::exceptions::FileIoException, "The DD file '" << filename << "' is truncated or corrupt.");
    }
    void raw(void* data, size_t n) {
        if (remaining() < n || std::fread(data, 1, n, file) != n) {
            truncated();
        }
    }
    template<typename T>
    T value() {
        T v;
        raw(&v, sizeof(T));
        return v;
    }
    // Reads a count of items that each take at least minItemSize bytes, rejecting counts that cannot fit in the file.
    uint64_t count(uint64_t minItemSize) {
        uint64_t n = value<uint64_t>();
        if (n > remaining() / minItemSize) {
            truncated();
        }
        return n;
    }
    std::string string() {
        uint64_t length = count(1);
        std::string s(length, '\0');
        raw(s.data(), length);
        return s;
    }
    std::vector<std::string> strings() {
        uint64_t n = count(sizeof(uint64_t));
        std::vector<std::string> result;
        for (uint64_t i = 0; i < n; ++i) {
            result.push_back(string());
        }
        return result;
    }

   private:
    std::string filename;
    FILE* file;
    uint64_t size;
};

template<DdType Type>
void requireManagersAgree(DdBundle<Type> const& bundle, std::vector<std::string> const& bddNames, std::vector<std::string> const& addNames,
                          DdManager<Type> const*& manager) {
    manager = nullptr;
    auto check = [&](DdManager<Type> const& m) {
        STORM_LOG_THROW(manager == nullptr || manager == &m, storm::exceptions::InvalidArgumentException,
                        "All DDs of a bundle must belong to the same DD manager.");
        manager = &m;
    };
    for (auto const& n : bddNames) {
        check(bundle.getBdd(n).getDdManager());
    }
    for (auto const& n : addNames) {
        check(bundle.getAdd(n).getDdManager());
    }
}

template<DdType Type>
DdMetaVariableLayout layoutOf(DdManager<Type> const& manager, storm::expressions::Variable const& variable) {
    DdMetaVariable<Type> const& mv = manager.getMetaVariable(variable);
    DdMetaVariableLayout result;
    result.name = mv.getName();
    result.type = mv.getType();
    result.low = mv.getLow();
    result.hasHigh = mv.hasHigh();
    result.high = result.hasHigh ? mv.getHigh() : 0;
    result.bits = mv.getNumberOfDdVariables();
    result.layer = countPrimes(result.name);
    std::string base = baseName(result.name);
    result.numberOfLayers = 1;
    while (manager.hasMetaVariable(base + std::string(result.numberOfLayers, '\''))) {
        ++result.numberOfLayers;
    }
    result.indicesAndLevels = mv.getIndicesAndLevels();
    return result;
}

uint64_t lowestIndex(DdMetaVariableLayout const& l) {
    uint64_t result = std::numeric_limits<uint64_t>::max();
    for (auto const& il : l.indicesAndLevels) {
        result = std::min(result, il.first);
    }
    return result;
}

void checkLayoutMatches(DdMetaVariableLayout const& saved, DdMetaVariableLayout const& existing) {
    STORM_LOG_THROW(saved.type == existing.type && saved.low == existing.low && saved.hasHigh == existing.hasHigh &&
                        (!saved.hasHigh || saved.high == existing.high) && saved.bits == existing.bits,
                    storm::exceptions::InvalidArgumentException,
                    "Meta variable '" << saved.name << "' of the DD file conflicts with the meta variable of the same name in the manager (type, range or number "
                                         "of bits differ).");
    STORM_LOG_THROW(saved.numberOfLayers <= existing.numberOfLayers, storm::exceptions::InvalidArgumentException,
                    "Meta variable '" << saved.name << "' of the DD file has more layers than the one in the manager.");
}

/*!
 * Replays the layout in the manager (creating missing meta variables in saved index order, validating existing ones) and
 * returns the mapping from saved to new DD variable indices.
 */
template<DdType Type>
std::vector<std::pair<uint64_t, uint64_t>> replayLayout(DdManager<Type>& manager, DdManagerLayout const& layout) {
    // Group by family and replay families in order of their lowest saved index so that the relative variable order is kept.
    std::map<std::string, std::vector<DdMetaVariableLayout const*>> families;
    for (auto const& mv : layout.metaVariables) {
        families[baseName(mv.name)].push_back(&mv);
    }
    std::vector<std::pair<uint64_t, std::string>> familyOrder;
    for (auto const& family : families) {
        uint64_t lowest = std::numeric_limits<uint64_t>::max();
        for (auto const* mv : family.second) {
            lowest = std::min(lowest, lowestIndex(*mv));
        }
        familyOrder.emplace_back(lowest, family.first);
    }
    std::sort(familyOrder.begin(), familyOrder.end());

    std::vector<std::pair<uint64_t, uint64_t>> indexMap;
    for (auto const& familyEntry : familyOrder) {
        auto const& members = families[familyEntry.second];
        DdMetaVariableLayout const& first = *members.front();
        std::string const& base = familyEntry.second;
        for (auto const* mv : members) {
            STORM_LOG_THROW(mv->type == first.type && mv->low == first.low && mv->hasHigh == first.hasHigh && mv->high == first.high && mv->bits == first.bits &&
                                mv->numberOfLayers == first.numberOfLayers,
                            storm::exceptions::InvalidArgumentException, "Inconsistent layout in DD file for meta variable family '" << base << "'.");
        }
        if (manager.hasMetaVariable(base)) {
            for (auto const* mv : members) {
                STORM_LOG_THROW(manager.hasMetaVariable(mv->name), storm::exceptions::InvalidArgumentException,
                                "The manager has meta variable '" << base << "' but not its layer '" << mv->name << "' required by the DD file.");
                checkLayoutMatches(*mv, layoutOf<Type>(manager, manager.getMetaVariable(mv->name)));
            }
        } else {
            for (uint64_t layer = 0; layer < first.numberOfLayers; ++layer) {
                STORM_LOG_THROW(!manager.hasMetaVariable(base + std::string(layer, '\'')), storm::exceptions::InvalidArgumentException,
                                "Cannot create meta variable '" << base << "': a layer of it already exists in the manager.");
            }
            switch (first.type) {
                case MetaVariableType::Bool:
                    manager.addMetaVariable(base, first.numberOfLayers);
                    break;
                case MetaVariableType::Int:
                    manager.addMetaVariable(base, first.low, first.high, first.numberOfLayers);
                    break;
                case MetaVariableType::BitVector:
                    manager.addBitVectorMetaVariable(base, first.bits, first.numberOfLayers);
                    break;
            }
        }
        for (auto const* mv : members) {
            DdMetaVariable<Type> const& created = manager.getMetaVariable(manager.getMetaVariable(mv->name));
            auto newIndicesAndLevels = created.getIndicesAndLevels();
            STORM_LOG_THROW(newIndicesAndLevels.size() == mv->indicesAndLevels.size(), storm::exceptions::InvalidArgumentException,
                            "Meta variable '" << mv->name << "' has a different number of bits than in the DD file.");
            for (uint64_t i = 0; i < newIndicesAndLevels.size(); ++i) {
                indexMap.emplace_back(mv->indicesAndLevels[i].first, newIndicesAndLevels[i].first);
            }
        }
    }
    return indexMap;
}
}  // namespace

bool DdMetaVariableLayout::operator==(DdMetaVariableLayout const& other) const {
    return name == other.name && type == other.type && low == other.low && hasHigh == other.hasHigh && high == other.high && bits == other.bits &&
           layer == other.layer && numberOfLayers == other.numberOfLayers && indicesAndLevels == other.indicesAndLevels;
}

template<DdType Type>
void DdBundle<Type>::addBdd(std::string const& name, Bdd<Type> const& bdd) {
    bdds.insert_or_assign(name, bdd);
}

template<DdType Type>
void DdBundle<Type>::addAdd(std::string const& name, Add<Type, double> const& add) {
    adds.insert_or_assign(name, add);
}

template<DdType Type>
void DdBundle<Type>::addLayoutMetaVariables(std::set<storm::expressions::Variable> const& metaVariables) {
    extraMetaVariables.insert(metaVariables.begin(), metaVariables.end());
}

template<DdType Type>
void DdBundle<Type>::setAttribute(std::string const& key, std::vector<std::string> const& values) {
    attributes[key] = values;
}

template<DdType Type>
bool DdBundle<Type>::hasBdd(std::string const& name) const {
    return bdds.count(name) > 0;
}

template<DdType Type>
bool DdBundle<Type>::hasAdd(std::string const& name) const {
    return adds.count(name) > 0;
}

template<DdType Type>
bool DdBundle<Type>::hasAttribute(std::string const& key) const {
    return attributes.count(key) > 0;
}

template<DdType Type>
Bdd<Type> const& DdBundle<Type>::getBdd(std::string const& name) const {
    auto it = bdds.find(name);
    STORM_LOG_THROW(it != bdds.end(), storm::exceptions::InvalidArgumentException, "The bundle does not contain a BDD named '" << name << "'.");
    return it->second;
}

template<DdType Type>
Add<Type, double> const& DdBundle<Type>::getAdd(std::string const& name) const {
    auto it = adds.find(name);
    STORM_LOG_THROW(it != adds.end(), storm::exceptions::InvalidArgumentException, "The bundle does not contain an ADD named '" << name << "'.");
    return it->second;
}

template<DdType Type>
std::vector<std::string> const& DdBundle<Type>::getAttribute(std::string const& key) const {
    auto it = attributes.find(key);
    STORM_LOG_THROW(it != attributes.end(), storm::exceptions::InvalidArgumentException, "The bundle does not contain an attribute named '" << key << "'.");
    return it->second;
}

template<DdType Type>
std::vector<std::string> DdBundle<Type>::getBddNames() const {
    std::vector<std::string> result;
    for (auto const& e : bdds) {
        result.push_back(e.first);
    }
    return result;
}

template<DdType Type>
std::vector<std::string> DdBundle<Type>::getAddNames() const {
    std::vector<std::string> result;
    for (auto const& e : adds) {
        result.push_back(e.first);
    }
    return result;
}

template<DdType Type>
DdManagerLayout DdBundle<Type>::computeLayout() const {
    DdManager<Type> const* manager = nullptr;
    requireManagersAgree<Type>(*this, getBddNames(), getAddNames(), manager);
    STORM_LOG_THROW(manager != nullptr, storm::exceptions::InvalidArgumentException, "Cannot compute the layout of an empty bundle.");

    std::set<storm::expressions::Variable> variables(extraMetaVariables);
    for (auto const& e : bdds) {
        variables.insert(e.second.getContainedMetaVariables().begin(), e.second.getContainedMetaVariables().end());
    }
    for (auto const& e : adds) {
        variables.insert(e.second.getContainedMetaVariables().begin(), e.second.getContainedMetaVariables().end());
    }

    DdManagerLayout layout;
    for (auto const& variable : variables) {
        layout.metaVariables.push_back(layoutOf<Type>(*manager, variable));
    }
    std::sort(layout.metaVariables.begin(), layout.metaVariables.end(),
              [](DdMetaVariableLayout const& a, DdMetaVariableLayout const& b) { return lowestIndex(a) < lowestIndex(b); });
    return layout;
}

#ifdef STORM_HAVE_SYLVAN

template<DdType Type>
void DdBundle<Type>::save(std::string const& filename) const {
    if constexpr (Type != DdType::Sylvan) {
        STORM_LOG_THROW(false, storm::exceptions::NotSupportedException, "Saving DDs is only supported for Sylvan, not for CUDD.");
    } else {
        STORM_LOG_THROW(!bdds.empty() || !adds.empty(), storm::exceptions::InvalidArgumentException, "Cannot save an empty DD bundle.");
        DdManager<Type> const* manager = nullptr;
        requireManagersAgree<Type>(*this, getBddNames(), getAddNames(), manager);
        DdManagerLayout layout = computeLayout();

        // Entries: first all BDDs, then all ADDs, both in name order.
        std::vector<MTBDD> roots;
        std::vector<EntryHeader> entries;
        for (auto const& e : bdds) {
            entries.push_back({e.first, EntryKind::Bdd, LeafType::None, {}});
            for (auto const& v : e.second.getContainedMetaVariables()) {
                entries.back().containedMetaVariables.push_back(v.getName());
            }
            roots.push_back(e.second.getInternalBdd().getSylvanBdd().GetBDD());
        }
        for (auto const& e : adds) {
            entries.push_back({e.first, EntryKind::Add, LeafType::Double, {}});
            for (auto const& v : e.second.getContainedMetaVariables()) {
                entries.back().containedMetaVariables.push_back(v.getName());
            }
            roots.push_back(e.second.getInternalAdd().getSylvanMtbdd().GetMTBDD());
        }

        FileWriter out(filename);
        out.raw(Magic, sizeof(Magic));
        out.value<uint32_t>(EndiannessMarker);
        out.value<uint32_t>(FormatVersion);
        out.value<uint8_t>(static_cast<uint8_t>(Type));

        out.value<uint64_t>(layout.metaVariables.size());
        for (auto const& mv : layout.metaVariables) {
            out.string(mv.name);
            out.value<uint8_t>(static_cast<uint8_t>(mv.type));
            out.value<int64_t>(mv.low);
            out.value<uint8_t>(mv.hasHigh ? 1 : 0);
            out.value<int64_t>(mv.high);
            out.value<uint64_t>(mv.bits);
            out.value<uint64_t>(mv.layer);
            out.value<uint64_t>(mv.numberOfLayers);
            out.value<uint64_t>(mv.indicesAndLevels.size());
            for (auto const& il : mv.indicesAndLevels) {
                out.value<uint64_t>(il.first);
                out.value<uint64_t>(il.second);
            }
        }

        out.value<uint64_t>(entries.size());
        for (auto const& entry : entries) {
            out.string(entry.name);
            out.value<uint8_t>(static_cast<uint8_t>(entry.kind));
            out.value<uint8_t>(static_cast<uint8_t>(entry.leafType));
            out.strings(entry.containedMetaVariables);
        }

        out.value<uint64_t>(attributes.size());
        for (auto const& attribute : attributes) {
            out.string(attribute.first);
            out.strings(attribute.second);
        }

        // The body: its size is patched in after Sylvan has written it.
        long sizePosition = std::ftell(out.get());
        out.value<uint64_t>(0);
        long bodyStart = std::ftell(out.get());
        manager->execute([&]() { mtbdd_writer_tobinary(out.get(), roots.data(), static_cast<int>(roots.size())); });
        long bodyEnd = std::ftell(out.get());
        STORM_LOG_THROW(sizePosition >= 0 && bodyStart >= 0 && bodyEnd >= bodyStart && std::ferror(out.get()) == 0, storm::exceptions::FileIoException,
                        "Unable to write the DD body to '" << filename << "'.");
        uint64_t bodySize = static_cast<uint64_t>(bodyEnd - bodyStart);
        STORM_LOG_THROW(std::fseek(out.get(), sizePosition, SEEK_SET) == 0, storm::exceptions::FileIoException, "Unable to seek in '" << filename << "'.");
        out.value<uint64_t>(bodySize);
        out.close();
    }
}

namespace {
// Disables Sylvan's garbage collection while the (unprotected) intermediate nodes of a read are alive.
struct GcDisabler {
    GcDisabler() {
        sylvan_gc_disable();
    }
    ~GcDisabler() {
        sylvan_gc_enable();
    }
};
}  // namespace

template<DdType Type>
DdBundle<Type> DdBundle<Type>::load(DdManager<Type>& manager, std::string const& filename) {
    if constexpr (Type != DdType::Sylvan) {
        STORM_LOG_THROW(false, storm::exceptions::NotSupportedException, "Loading DDs is only supported for Sylvan, not for CUDD.");
        return DdBundle<Type>();
    } else {
        FileReader in(filename);

        char magic[sizeof(Magic)];
        in.raw(magic, sizeof(magic));
        STORM_LOG_THROW(std::memcmp(magic, Magic, sizeof(Magic)) == 0, storm::exceptions::WrongFormatException,
                        "'" << filename << "' is not a Storm DD file (bad magic number).");
        uint32_t endianness = in.value<uint32_t>();
        STORM_LOG_THROW(endianness == EndiannessMarker, storm::exceptions::WrongFormatException,
                        "The DD file '" << filename << "' was written on a machine with a different byte order.");
        uint32_t version = in.value<uint32_t>();
        STORM_LOG_THROW(version == FormatVersion, storm::exceptions::NotSupportedException,
                        "Unsupported DD file format version " << version << " in '" << filename << "' (supported version: " << FormatVersion << ").");
        uint8_t library = in.value<uint8_t>();
        STORM_LOG_THROW(library == static_cast<uint8_t>(Type), storm::exceptions::InvalidArgumentException,
                        "The DD file '" << filename << "' was written for a different DD library (id " << static_cast<int>(library) << ") than the one used for loading.");

        DdManagerLayout layout;
        uint64_t numberOfMetaVariables = in.count(8 * 8);
        for (uint64_t i = 0; i < numberOfMetaVariables; ++i) {
            DdMetaVariableLayout mv;
            mv.name = in.string();
            uint8_t type = in.value<uint8_t>();
            STORM_LOG_THROW(type <= static_cast<uint8_t>(MetaVariableType::BitVector), storm::exceptions::FileIoException,
                            "The DD file '" << filename << "' is corrupt (unknown meta variable type).");
            mv.type = static_cast<MetaVariableType>(type);
            mv.low = in.value<int64_t>();
            mv.hasHigh = in.value<uint8_t>() != 0;
            mv.high = in.value<int64_t>();
            mv.bits = in.value<uint64_t>();
            mv.layer = in.value<uint64_t>();
            mv.numberOfLayers = in.value<uint64_t>();
            uint64_t n = in.count(2 * sizeof(uint64_t));
            for (uint64_t j = 0; j < n; ++j) {
                uint64_t index = in.value<uint64_t>();
                uint64_t level = in.value<uint64_t>();
                mv.indicesAndLevels.emplace_back(index, level);
            }
            STORM_LOG_THROW(mv.indicesAndLevels.size() == mv.bits && mv.bits >= 1 && mv.numberOfLayers >= 1 && mv.layer < mv.numberOfLayers &&
                                mv.numberOfLayers <= 64 && countPrimes(mv.name) == mv.layer && !baseName(mv.name).empty(),
                            storm::exceptions::FileIoException, "The DD file '" << filename << "' is corrupt (inconsistent meta variable layout).");
            layout.metaVariables.push_back(std::move(mv));
        }

        std::vector<EntryHeader> entries;
        uint64_t numberOfEntries = in.count(8 + 2 + 8);
        for (uint64_t i = 0; i < numberOfEntries; ++i) {
            EntryHeader entry;
            entry.name = in.string();
            uint8_t kind = in.value<uint8_t>();
            uint8_t leaf = in.value<uint8_t>();
            STORM_LOG_THROW(kind <= static_cast<uint8_t>(EntryKind::Add), storm::exceptions::FileIoException,
                            "The DD file '" << filename << "' is corrupt (unknown entry kind).");
            entry.kind = static_cast<EntryKind>(kind);
            STORM_LOG_THROW((entry.kind == EntryKind::Bdd && leaf == static_cast<uint8_t>(LeafType::None)) ||
                                (entry.kind == EntryKind::Add && leaf == static_cast<uint8_t>(LeafType::Double)),
                            storm::exceptions::InvalidArgumentException,
                            "The DD file '" << filename << "' contains DD '" << entry.name << "' with unsupported leaf type id " << static_cast<int>(leaf)
                                            << " (only double ADDs and BDDs are supported).");
            entry.leafType = static_cast<LeafType>(leaf);
            entry.containedMetaVariables = in.strings();
            entries.push_back(std::move(entry));
        }

        DdBundle<Type> result;
        uint64_t numberOfAttributes = in.count(2 * 8);
        for (uint64_t i = 0; i < numberOfAttributes; ++i) {
            std::string key = in.string();
            result.attributes[key] = in.strings();
        }

        uint64_t bodySize = in.value<uint64_t>();
        if (in.remaining() < bodySize) {
            in.truncated();
        }
        STORM_LOG_THROW(in.remaining() == bodySize, storm::exceptions::FileIoException,
                        "The DD file '" << filename << "' is corrupt (unexpected data after the DD body).");

        // Now that the file is known to be structurally complete, replay the layout in the manager.
        std::set<std::string> layoutNames;
        for (auto const& mv : layout.metaVariables) {
            layoutNames.insert(mv.name);
        }
        for (auto const& entry : entries) {
            for (auto const& name : entry.containedMetaVariables) {
                STORM_LOG_THROW(layoutNames.count(name) > 0, storm::exceptions::FileIoException,
                                "The DD file '" << filename << "' is corrupt (DD '" << entry.name << "' uses meta variable '" << name << "' missing from the layout).");
            }
        }

        std::vector<std::pair<uint64_t, uint64_t>> indexMap = replayLayout<Type>(manager, layout);
        bool aligned = std::all_of(indexMap.begin(), indexMap.end(), [](auto const& p) { return p.first == p.second; });
        std::vector<uint32_t> fromIndices, toIndices;
        if (!aligned) {
            STORM_LOG_INFO("Remapping loaded DD variable indices to those of the manager.");
            for (auto const& p : indexMap) {
                if (p.first != p.second) {
                    fromIndices.push_back(static_cast<uint32_t>(p.first));
                    toIndices.push_back(static_cast<uint32_t>(p.second));
                }
            }
        }

        std::vector<MTBDD> roots(entries.size(), 0);
        std::vector<sylvan::Mtbdd> loaded;
        loaded.reserve(entries.size());
        {
            // The nodes created by the reader are not protected from garbage collection until they are wrapped below.
            GcDisabler gcDisabler;
            int status = -1;
            manager.execute([&]() { status = mtbdd_reader_frombinary(in.get(), roots.data(), static_cast<int>(roots.size())); });
            if (status != 0) {
                in.truncated();
            }
            for (auto root : roots) {
                loaded.emplace_back(root);
            }
        }
        STORM_LOG_THROW(in.remaining() == 0, storm::exceptions::FileIoException, "The DD file '" << filename << "' is corrupt (inconsistent DD body).");

        for (uint64_t i = 0; i < entries.size(); ++i) {
            sylvan::Mtbdd mtbdd = loaded[i];
            std::set<storm::expressions::Variable> contained;
            for (auto const& name : entries[i].containedMetaVariables) {
                contained.insert(manager.getMetaVariable(name));
            }
            if (!aligned) {
                manager.execute([&]() { mtbdd = mtbdd.Permute(fromIndices, toIndices); });
            }
            if (entries[i].kind == EntryKind::Bdd) {
                result.bdds.insert_or_assign(entries[i].name,
                                             Bdd<Type>(manager, InternalBdd<Type>(&manager.getInternalDdManager(), sylvan::Bdd(mtbdd.GetMTBDD())), contained));
            } else {
                result.adds.insert_or_assign(entries[i].name,
                                             Add<Type, double>(manager, InternalAdd<Type, double>(&manager.getInternalDdManager(), mtbdd), contained));
            }
        }
        return result;
    }
}

#else

template<DdType Type>
void DdBundle<Type>::save(std::string const&) const {
    STORM_LOG_THROW(false, storm::exceptions::MissingLibraryException, "This version of Storm was compiled without support for Sylvan.");
}

template<DdType Type>
DdBundle<Type> DdBundle<Type>::load(DdManager<Type>&, std::string const&) {
    STORM_LOG_THROW(false, storm::exceptions::MissingLibraryException, "This version of Storm was compiled without support for Sylvan.");
}

#endif

template class DdBundle<DdType::CUDD>;
template class DdBundle<DdType::Sylvan>;

}  // namespace dd
}  // namespace storm
