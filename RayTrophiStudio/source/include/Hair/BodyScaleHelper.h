#pragma once

#include "Animation/RigMotionSolver.h"
#include "Animation/RigTemplates.h"
#include "DNA/GeometryDetail.h"
#include "Triangle.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace Hair {

/// Returns the rest-pose top joint Y height (metres) for a rig template, or 1.0f if unavailable.
inline float templateBindHeightOf(const std::string& rigTemplateId) {
    for (const auto& doc : RigAuthoring::characterRigDefinitions()) {
        if (doc.value("id", std::string()) != rigTemplateId) continue;
        RigMotion::Rig rig;
        std::string err;
        if (RigMotion::readRig(doc, rig, err)) {
            double top = 0.0;
            for (const auto& j : rig.rest) top = (std::max)(top, j.y);
            if (top > 1e-4) return static_cast<float>(top);
        }
    }
    return 1.0f;
}

/// Returns the bind-pose max Y height (metres) of a DNA::GeometryDetail ("P_orig" or "P").
inline float meshBindHeightOf(const DNA::GeometryDetail& g) {
    const Vec3* P = g.get_attribute_data<Vec3>("P_orig");
    if (!P) P = g.get_attribute_data<Vec3>("P");
    if (!P) return 1.0f;
    float top = 0.0f;
    for (size_t i = 0; i < g.get_vertex_count(); ++i) {
        top = (std::max)(top, P[i].y);
    }
    return top > 1e-4f ? top : 1.0f;
}

/// Returns the bind-pose max Y height (metres) of a legacy Triangle list.
inline float meshBindHeightOf(const std::vector<std::shared_ptr<Triangle>>& triangles) {
    float top = 0.0f;
    for (const auto& tri : triangles) {
        if (!tri) continue;
        for (int i = 0; i < 3; ++i) {
            top = (std::max)(top, tri->getOriginalVertexPosition(i).y);
        }
    }
    return top > 1e-4f ? top : 1.0f;
}

} // namespace Hair
