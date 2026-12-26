#pragma once

#include <pybind11/pybind11.h>

namespace rtpy {
void registerAssetLibraryBindings(pybind11::module_& asset);
}
