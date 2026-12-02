#pragma once

#include <storm/storage/dd/DdType.h>

#include "src/common.h"

#if __has_include(<storm/models/symbolic/Smg.h>)
#define STORMPY_HAVE_SYMBOLIC_SMG
#endif

void define_model(py::module& m);
template<typename ValueType>
void define_sparse_model(py::module& m, std::string const& vtSuffix);
void define_sparse_interval_model(py::module& m);
template<storm::dd::DdType DdType, typename ValueType>
void define_symbolic_model(py::module& m, std::string vt_suffix);
