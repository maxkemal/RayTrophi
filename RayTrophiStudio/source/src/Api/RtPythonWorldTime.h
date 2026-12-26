#pragma once
#include <pybind11/pybind11.h>
namespace rtpy {
void registerWorldTimeBindings(pybind11::module_& time);
}
