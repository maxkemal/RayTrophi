#pragma once
#include <pybind11/pybind11.h>
#include <optional>

namespace StudioUsd {
// OpenUSD takes the Python lock while it loads plugins, on whichever thread reads
// or writes. Studio's main thread owns that lock for its whole life, so it has to
// let go of it while USD works, otherwise the reader waits forever.
class PythonYield {
public:
    PythonYield() {
        if (Py_IsInitialized() && PyGILState_Check()) released.emplace();
    }
private:
    std::optional<pybind11::gil_scoped_release> released;
};
} // namespace StudioUsd
