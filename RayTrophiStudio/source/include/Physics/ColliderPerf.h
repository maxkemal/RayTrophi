#pragma once

#include "PerfProfile.h"
#include "TriangleMesh.h"

#include <array>
#include <cstdlib>
#include <functional>
#include <string>

namespace ColliderPerf {

// Store only a hint into the live vector. A rename, deletion, reorder, scene
// switch or hash collision cannot turn an unrelated object into a live source.
inline std::size_t& slotHint(const std::string& name) {
    thread_local std::array<std::size_t, 256> indices{};
    return indices[std::hash<std::string>{}(name) % indices.size()];
}

template<class Objects>
bool liveFlatMesh(const Objects& objects, const std::string& name) {
    const auto index = slotHint(name);
    if (index >= objects.size()) {
        return false;
    }
    const auto* mesh = dynamic_cast<const TriangleMesh*>(objects[index].get());
    return mesh && mesh->nodeName == name;
}

// Keep registry cardinality fixed even when projects spawn thousands of nodes.
// The optional filter adds a second counter for exactly one named object.
inline void count(const std::string& node, const char* tag) {
    rtperf::recordFast(tag, 0.0);
    static const std::string target = [] {
        const char* value = std::getenv("RT_PERF_COLLIDER_NODE");
        return std::string(value ? value : "");
    }();
    if (!target.empty() && target == node) {
        rtperf::recordFast(std::string(tag) + ".selected", 0.0);
    }
}

} // namespace ColliderPerf
