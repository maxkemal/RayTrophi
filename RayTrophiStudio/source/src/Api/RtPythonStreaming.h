#pragma once

#include <pybind11/pybind11.h>

namespace rtpy {

void registerStreamingBindings(pybind11::module_& module, pybind11::module_& viewport);

} // namespace rtpy
