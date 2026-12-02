#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "storm/storage/dd/Add.h"
#include "storm/storage/dd/Bdd.h"
#include "storm/storage/dd/DdManager.h"
#include "storm/storage/dd/DdMetaVariable.h"
#include "storm/storage/dd/DdType.h"
#include "storm/storage/expressions/Variable.h"

namespace storm {
namespace dd {

/*!
 * Describes one meta variable (i.e. one layer of a meta variable family such as x, x', x'') of a DD manager, together with the
 * DD variables that encode it. This is the unit of the 'manager layout' stored in a DdBundle file.
 */
struct DdMetaVariableLayout {
    std::string name;
    MetaVariableType type;
    int64_t low;
    bool hasHigh;
    int64_t high;
    // The number of DD variables (bits) that encode this meta variable.
    uint64_t bits;
    // The layer of this meta variable (number of trailing primes in its name) and the number of layers of its family.
    uint64_t layer;
    uint64_t numberOfLayers;
    // For each bit (most significant first) the (index, level) of the DD variable at the time of saving.
    std::vector<std::pair<uint64_t, uint64_t>> indicesAndLevels;

    bool operator==(DdMetaVariableLayout const& other) const;
};

/*!
 * The layout of the meta variables that are needed to interpret a set of DDs. A layout is stored once per bundle file.
 */
struct DdManagerLayout {
    // Ordered by the lowest DD variable index at the time of saving (i.e., by creation order / variable order).
    std::vector<DdMetaVariableLayout> metaVariables;
};

/*!
 * A bundle of named BDDs and ADDs (with double leaves) that share a single manager, together with a single manager layout and
 * optional named string-list attributes. A bundle can be written to / read from a file.
 *
 * Only Sylvan is supported; all operations on a bundle for CUDD throw a NotSupportedException.
 *
 * File format (version 1; all integers are fixed-width and stored in native byte order, which is checked by an endianness marker):
 *   char[8]   magic "STORMDD\0"
 *   uint32    endianness marker 0x01020304
 *   uint32    format version (1)
 *   uint8     DD library (storm::dd::DdType: 0 = CUDD, 1 = Sylvan)
 *   uint64    #meta variables, then for each: string name, uint8 type (0 bool, 1 int, 2 bit vector), int64 low, uint8 hasHigh,
 *             int64 high, uint64 bits, uint64 layer, uint64 numberOfLayers, uint64 n, n x (uint64 index, uint64 level)
 *   uint64    #entries, then for each: string name, uint8 kind (0 BDD, 1 ADD), uint8 leaf type (0 none, 1 double),
 *             uint64 #contained meta variables, then that many strings (names, all contained in the layout)
 *   uint64    #attributes, then for each: string key, uint64 m, m strings
 *   uint64    body size in bytes, then the body: Sylvan's mtbdd_writer_tobinary output holding all entries in the above order.
 * where 'string' is a uint64 length followed by the bytes.
 *
 * Index alignment: Sylvan variable indices are process-global and never reused, so after replaying the layout in a new manager
 * the DD variables will in general carry different indices than at save time. When loading, the saved indices are mapped to
 * the indices of the corresponding bits of the (re)created or already existing meta variables. If all indices coincide the
 * loaded body is used as is, otherwise all loaded DDs are remapped with a simultaneous variable substitution (Permute).
 * Hence, loading never fails because of index offsets. (Sylvan has no dynamic reordering, so levels equal indices.)
 */
template<DdType Type>
class DdBundle {
   public:
    DdBundle() = default;

    /*!
     * Adds a BDD under the given name (replacing an existing BDD of that name).
     */
    void addBdd(std::string const& name, Bdd<Type> const& bdd);

    /*!
     * Adds an ADD under the given name (replacing an existing ADD of that name).
     */
    void addAdd(std::string const& name, Add<Type, double> const& add);

    /*!
     * Adds meta variables to the stored layout that are not necessarily contained in any of the DDs, but that the user of the
     * bundle needs to find in the manager after loading (e.g., variables that are only abstracted from).
     */
    void addLayoutMetaVariables(std::set<storm::expressions::Variable> const& metaVariables);

    /*!
     * Sets a named list of strings that is stored alongside the DDs (e.g., names of meta variables or flags).
     */
    void setAttribute(std::string const& key, std::vector<std::string> const& values);

    bool hasBdd(std::string const& name) const;
    bool hasAdd(std::string const& name) const;
    bool hasAttribute(std::string const& key) const;
    Bdd<Type> const& getBdd(std::string const& name) const;
    Add<Type, double> const& getAdd(std::string const& name) const;
    std::vector<std::string> const& getAttribute(std::string const& key) const;
    std::vector<std::string> getBddNames() const;
    std::vector<std::string> getAddNames() const;

    /*!
     * Computes the layout that is stored for this bundle: the meta variables contained in any DD of the bundle plus the
     * explicitly added layout meta variables.
     */
    DdManagerLayout computeLayout() const;

    /*!
     * Writes the bundle to the given file.
     *
     * @throws NotSupportedException for CUDD, InvalidArgumentException if the bundle is empty or the DDs use different managers,
     *         FileIoException if the file cannot be written.
     */
    void save(std::string const& filename) const;

    /*!
     * Reads a bundle from the given file into the given manager. Meta variables of the stored layout that do not exist in the
     * manager are created; those that exist must agree in type, range, bits and (if stored) number of layers.
     *
     * @throws FileIoException if the file is truncated or cannot be read, WrongFormatException if it is not a DD bundle file,
     *         NotSupportedException if its format version is unsupported, InvalidArgumentException if it was written for a
     *         different DD library or leaf type or its layout conflicts with the manager.
     */
    static DdBundle<Type> load(DdManager<Type>& manager, std::string const& filename);

    // The current file format version.
    static constexpr uint32_t FormatVersion = 1;

   private:
    std::map<std::string, Bdd<Type>> bdds;
    std::map<std::string, Add<Type, double>> adds;
    std::map<std::string, std::vector<std::string>> attributes;
    std::set<storm::expressions::Variable> extraMetaVariables;
};

}  // namespace dd
}  // namespace storm
