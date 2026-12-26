// Keep OpenVDB templates out of the USD SDK and Studio PCH translation units.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef IMATH_DLL
#define IMATH_DLL
#endif
#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#include <stdexcept>
#include "UsdNaturalAssets.h"

namespace StudioUsd {
std::string activeDensityGrid(const std::string& file, const std::string& requested) {
    openvdb::initialize();
    openvdb::io::File source(file);
    source.open();
    const auto metadata = source.readAllGridMetadata();
    source.close();
    std::string selected;
    bool found = requested.empty();
    bool preferred = false;
    for (const auto& grid : *metadata) {
        if (!grid->isType<openvdb::FloatGrid>()) {
            continue;
        }
        const auto& name = grid->getName();
        found |= name == requested;
        if (!preferred && (selected.empty() || name == "density" || name == "Density" ||
                           name == "smoke" || name == "Smoke" || name.empty())) {
            selected = name;
            preferred = name == "density" || name == "Density" ||
                        name == "smoke" || name == "Smoke" || name.empty();
        }
    }
    if (!found || selected.empty()) {
        throw std::runtime_error("Missing named FloatGrid density: " + requested);
    }
    if (requested.empty() || requested == selected) {
        return selected;
    }
    // Studio chooses a conventional density name before other FloatGrids.
    // Resolve an explicit alternate field only on our own persistent copy.
    openvdb::io::File input(file);
    input.open(false);
    auto chosen = input.readGrid(requested);
    input.close();
    chosen->setName("density");
    openvdb::io::File out(file);
    out.write(openvdb::GridPtrVec{chosen});
    out.close();
    return "density";
}
}
