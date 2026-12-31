#pragma once
#include "Hair/HairSystem.h"
#include "Triangle.h"
#include "TriangleMesh.h"
#include <algorithm>
namespace Hair::RenderVisibility {
// The groom eye is the author's preference. A bound surface being deleted or
// hidden must suppress its render without overwriting that preference/undo data.
inline bool drawable(const HairGroom& g){
    if(!g.isVisible)return false;
    if(g.boundMeshName.empty())return true;
    if(!g.bound.legacy.empty()){
        for(const auto& tri:g.bound.legacy)if(tri&&tri->visible)return true;
        return false;
    }
    for(const auto& weak:g.bound.meshes)if(auto mesh=weak.lock();mesh&&mesh->visible)return true;
    return false;
}
inline auto names(const HairSystem& system){
    auto result=system.getGroomNames();
    result.erase(std::remove_if(result.begin(),result.end(),[&](const auto& n){
        const auto* g=system.getGroom(n);return !g||!drawable(*g);
    }),result.end());
    return result;
}
}
