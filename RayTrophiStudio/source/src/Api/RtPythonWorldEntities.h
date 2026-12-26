#pragma once

#include <pybind11/pybind11.h>

namespace rtpy {
void registerWorldEntityBindings(pybind11::module_& world);
}
