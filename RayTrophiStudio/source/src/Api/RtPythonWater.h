#pragma once

#include <pybind11/pybind11.h>

namespace rtpy {

void registerWaterBindings(pybind11::module_& module);

} // namespace rtpy
