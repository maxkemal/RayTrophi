#pragma once

#include <pybind11/pybind11.h>

namespace rtpy {

// Adds the material/world/terrain/water key functions to rt.anim.
void registerPropertyKeyBindings(pybind11::module_& anim);

} // namespace rtpy
