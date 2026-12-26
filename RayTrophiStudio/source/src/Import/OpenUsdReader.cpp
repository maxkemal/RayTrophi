// Studio-only translation unit. No application headers, PCH or Python interpreter.
#include "OpenUsdReader.h"
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4244 4305)
#endif
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usd/variantSets.h>
#include <pxr/usd/usd/editContext.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdSkel/cache.h>
#include <pxr/usd/usdSkel/root.h>
#include <pxr/usd/usdSkel/bindingAPI.h>
#include <pxr/usd/usdSkel/skeletonQuery.h>
#include <pxr/usd/usdSkel/skinningQuery.h>
#include <pxr/usd/usdSkel/animQuery.h>
#include <pxr/usd/ar/asset.h>
#include <pxr/usd/ar/resolver.h>
#include <pxr/usd/ar/resolvedPath.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <pxr/usd/usdLux/distantLight.h>
#include <pxr/usd/usdLux/rectLight.h>
#include <pxr/usd/usdLux/sphereLight.h>
#include <pxr/usd/usdLux/diskLight.h>
#include <pxr/usd/usdLux/shapingAPI.h>
#include <pxr/usd/usdLux/shadowAPI.h>
#include <pxr/usd/usdLux/blackbody.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdVol/volume.h>
#include <pxr/usd/usdVol/openVDBAsset.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace StudioUsd {
namespace {
using namespace pxr;

void check(bool valid, const std::string& message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

#include "OpenUsdReadMotion.inl"
#include "OpenUsdNaturalIn.inl"
#include "OpenUsdCameraLightsIn.inl"
#include "OpenUsdTextures.inl"

Surface surface(const UsdPrim& p, Model& model) {
    Surface s;
    auto material = UsdShadeMaterialBindingAPI(p).ComputeBoundMaterial();
    s.name = (material ? material.GetPrim() : p).GetName().GetString();
    if (!material) {
        return s;
    }
    auto shader = material.ComputeSurfaceSource();
    TfToken type;
    if (!shader || !shader.GetIdAttr().Get(&type) || type != TfToken("UsdPreviewSurface")) {
        return s;
    }
    auto input = [&](const char* name, auto& value) {
        auto slot = shader.GetInput(TfToken(name));
        return slot && slot.Get(&value);
    };
    GfVec3f color;
    if (input("diffuseColor", color)) {
        s.color = {color[0], color[1], color[2]};
    }
    input("roughness", s.roughness);
    input("metallic", s.metallic);
    input("opacity", s.opacity);
    readTextures(shader, s, model);
    return s;
}

size_t channel(const TfToken& mode, size_t face, size_t corner, size_t vertex) {
    if (mode == UsdGeomTokens->constant) {
        return 0;
    }
    if (mode == UsdGeomTokens->uniform) {
        return face;
    }
    return mode == UsdGeomTokens->faceVarying ? corner : vertex;
}

void decode(const UsdPrim& p, Prototype& out, Model& model, MotionReader& motion) {
    const UsdGeomMesh mesh(p);
    VtVec3fArray points, normals;
    VtVec2fArray uv;
    VtIntArray counts, indices;
    const auto start = UsdTimeCode(p.GetStage()->GetStartTimeCode());
    check(mesh.GetPointsAttr().Get(&points, start) &&
          mesh.GetFaceVertexIndicesAttr().Get(&indices, start) &&
          mesh.GetFaceVertexCountsAttr().Get(&counts, start), "Incomplete USD mesh");
    out.path = p.GetPath().GetString();
    auto st = UsdGeomPrimvarsAPI(p).GetPrimvar(TfToken("st"));
    if (st && st.HasValue()) {
        check(st.ComputeFlattened(&uv, start), "Invalid st primvar");
    }
    auto stMode = st ? st.GetInterpolation() : TfToken();
    auto normalMode = mesh.GetNormalsInterpolation();
    mesh.GetNormalsAttr().Get(&normals, start);
    auto skin = motion.skin(p, out, points, normals);
    TfToken orientation;
    mesh.GetOrientationAttr().Get(&orientation);
    out.materials.push_back(surface(p, model));
    std::vector<uint16_t> slots(counts.size());
    for (const auto& sub : UsdGeomSubset::GetAllGeomSubsets(mesh)) {
        TfToken kind;
        sub.GetElementTypeAttr().Get(&kind);
        if (kind != UsdGeomTokens->face) {
            continue;
        }
        VtIntArray ids;
        check(sub.GetIndicesAttr().Get(&ids, start) && out.materials.size() < 65535,
              "Invalid USD material subset");
        for (int i : ids) {
            slots.at(i) = static_cast<uint16_t>(out.materials.size());
        }
        out.materials.push_back(surface(sub.GetPrim(), model));
    }
    size_t at = 0;
    for (size_t face = 0; face < counts.size(); ++face) {
        const size_t end = at + counts[face];
        check(end <= indices.size(), "USD corner range outside mesh");
        for (size_t i = at + 1; i + 1 < end; ++i) {
            size_t tri[] = {at, i, i + 1};
            if (orientation == UsdGeomTokens->leftHanded) {
                std::swap(tri[1], tri[2]);
            }
            GfVec3f xyz[3];
            for (int k = 0; k < 3; ++k) {
                const size_t v = indices[tri[k]];
                check(v < points.size(), "Invalid USD point index");
                xyz[k] = points[v];
            }
            auto flat = GfCross(xyz[1] - xyz[0], xyz[2] - xyz[0]).GetNormalized();
            for (int k = 0; k < 3; ++k) {
                const auto v = indices[tri[k]];
                const size_t ni = channel(normalMode, face, tri[k], v);
                const size_t ti = channel(stMode, face, tri[k], v);
                check((normals.empty() || ni < normals.size()) && (uv.empty() || ti < uv.size()),
                      "Invalid USD interpolation domain");
                const auto n = normals.empty() ? flat : normals[ni];
                const auto t = uv.empty() ? GfVec2f(0) : uv[ti];
                const auto a = xyz[k];
                check(std::isfinite(a[0]+a[1]+a[2]+n[0]+n[1]+n[2]+t[0]+t[1]),
                      "Non-finite USD geometry");
                if (!skin.empty()) {
                    out.weights.push_back(skin.at(v));
                }
                out.positions.push_back({a[0], a[1], a[2]});
                out.normals.push_back({n[0], n[1], n[2]});
                out.st.push_back({t[0], 1.f - t[1]});
            }
            out.faces.push_back(slots[face]);
        }
        at = end;
    }
    check(at == indices.size(), "USD topology size mismatch");
}

struct Node {
    bool active = false, ready = false, reset = false;
    uint64_t placements = 0, expanded = 0;
    int mesh = -1;
    GfMatrix4d local{1};
    std::map<SdfPath, std::vector<GfMatrix4d>> children;
};

struct Reader {
    UsdStageRefPtr stage;
    Model model;
    std::map<SdfPath, Node> nodes;
    std::set<SdfPath> targets;
    GfMatrix4d basis{1};

    static void accumulate(uint64_t& total, uint64_t n, size_t factor) {
        check(!factor || n <= (UINT64_MAX - total) / factor, "USD count exceeds uint64");
        total += n * factor;
    }

    Node& count(const SdfPath& path, unsigned depth) {
        auto& node = nodes[path];
        if (node.ready) {
            return node;
        }
        const auto p = stage->GetPrimAtPath(path);
        check(p && !node.active && depth < 256, "Invalid or cyclic USD reference");
        node.active = true;
        if (auto xf = UsdGeomXformable(p)) {
            check(xf.GetLocalTransformation(&node.local, &node.reset), "Invalid USD Xform");
        }
        if (auto mesh = UsdGeomMesh(p)) {
            VtIntArray counts;
            check(mesh.GetFaceVertexCountsAttr().Get(&counts, UsdTimeCode(stage->GetStartTimeCode())), "Missing USD topology");
            for (int n : counts) {
                check(n >= 3, "Invalid USD polygon size");
                node.expanded += n - 2;
            }
            if (node.expanded) {
                node.placements = 1;
                node.mesh = static_cast<int>(model.meshes.size());
                model.meshes.emplace_back();
                model.triangles += node.expanded;
            }
        }
        if (auto pi = UsdGeomPointInstancer(p)) {
            SdfPathVector paths;
            VtIntArray ids;
            VtMatrix4dArray matrices;
            const auto time = UsdTimeCode::Default();
            check(pi.GetPrototypesRel().GetTargets(&paths) && pi.GetProtoIndicesAttr().Get(&ids),
                  "Incomplete USD instancer");
            const auto mask = pi.ComputeMaskAtTime(time);
            check(ids.size() <= 1000000 && (mask.empty() || mask.size() == ids.size()),
                  "Invalid or over-budget USD point count: " + std::to_string(ids.size()));
            check(pi.ComputeInstanceTransformsAtTime(&matrices, time, time,
                  UsdGeomPointInstancer::ExcludeProtoXform, UsdGeomPointInstancer::IgnoreMask)
                  && matrices.size() == ids.size(), "Invalid USD instance transforms");
            for (size_t i = 0; i < ids.size(); ++i) {
                if (mask.empty() || mask[i]) {
                    node.children[paths.at(ids[i])].push_back(matrices[i]);
                }
            }
        } else {
            // Blender can reference a prototype under an untyped "over".
            // Only enter undefined descendants after following the explicit
            // instancer relationship. Keep ordinary stage traversal unchanged.
            auto filter = UsdTraverseInstanceProxies();
            if (!p.IsDefined() && !p.IsPseudoRoot()) {
                filter = UsdTraverseInstanceProxies(
                    UsdPrimIsActive && UsdPrimIsLoaded && !UsdPrimIsAbstract);
            }
            for (const auto& child : p.GetFilteredChildren(filter)) {
                if (!targets.count(child.GetPath())) {
                    node.children[child.GetPath()].emplace_back(1);
                }
            }
        }
        for (const auto& [key, transforms] : node.children) {
            const auto& child = count(key, depth + 1);
            accumulate(node.expanded, child.expanded, transforms.size());
            accumulate(node.placements, child.placements, transforms.size());
        }
        node.active = false;
        node.ready = true;
        return node;
    }

    void place(const Node& node, const GfMatrix4d& parent) {
        const auto world = node.local * (node.reset ? basis : parent);
        if (node.mesh >= 0) {
            auto& m = model.meshes[node.mesh].placements.emplace_back();
            for (int j = 0; j < 16; ++j) {
                m[j] = static_cast<float>(world[j % 4][j / 4]);
                check(std::isfinite(m[j]), "Non-finite USD placement");
            }
        }
        for (const auto& [key, transforms] : node.children) {
            const auto& child = nodes.at(key);
            if (child.placements) {
                for (const auto& matrix : transforms) {
                    place(child, matrix * world);
                }
            }
        }
    }
};
} // namespace

Model read(const std::string& file, uint64_t limit) {
    Reader r;
    r.stage = UsdStage::Open(file);
    check(r.stage && r.stage->GetCompositionErrors().empty(), "USD composition failed: " + file);
    std::vector<SdfPath> skeletonPaths;
    for (auto p : UsdPrimRange::Stage(r.stage, UsdTraverseInstanceProxies())) {
        if (p.IsA<UsdSkelSkeleton>()) {
            skeletonPaths.push_back(p.GetPath());
        }
        if (auto pi = UsdGeomPointInstancer(p)) {
            SdfPathVector paths;
            pi.GetPrototypesRel().GetTargets(&paths);
            r.targets.insert(paths.begin(), paths.end());
        }
    }
    const auto& root = r.count(SdfPath::AbsoluteRootPath(), 0);
    auto& out = r.model;
    out.instances = root.placements;
    out.expanded = root.expanded;
    check(out.instances <= 1000000 && out.triangles <= 10000000 &&
          out.expanded <= limit && out.meshes.size() <= 4096,
          "USD budget: expanded triangles " + std::to_string(out.expanded) +
          " (limit " + std::to_string(limit) + "), unique " + std::to_string(out.triangles) +
          " (limit 10000000), instances " + std::to_string(out.instances) + " (limit 1000000)");
    const double meters = UsdGeomGetStageMetersPerUnit(r.stage);
    check(std::isfinite(meters) && meters > 0, "Invalid USD stage units");
    r.basis.SetScale(meters);
    if (UsdGeomGetStageUpAxis(r.stage) == UsdGeomTokens->z) {
        r.basis[1][1] = r.basis[2][2] = 0;
        r.basis[1][2] = -meters;
        r.basis[2][1] = meters;
    }
    readNatural(r.stage, r.basis, out, r.targets);
    readViews(r.stage, r.basis, out, r.targets);
    check(out.instances || !skeletonPaths.empty() || !out.hair.empty() ||
          !out.volumes.empty() || !out.cloudSettings.empty() ||
          !out.cameras.empty() || !out.lights.empty(), "No supported USD scene data");
    r.place(root, r.basis);
    out.timeCodesPerSecond = r.stage->GetTimeCodesPerSecond();
    check(out.timeCodesPerSecond > 0 && std::isfinite(out.timeCodesPerSecond),
          "Invalid USD time code rate");
    MotionReader motion{r.stage, out, r.basis, r.targets};
    for (const auto& path : skeletonPaths) {
        if (!MotionReader::prototype(path, r.targets)) {
            motion.skeleton(path);
        }
    }
    motion.populate();
    for (const auto& [path, node] : r.nodes) {
        if (node.mesh >= 0) {
            decode(r.stage->GetPrimAtPath(path), out.meshes[node.mesh], out, motion);
        }
    }
    // Variant selection can invalidate skinning queries. Finish skins first.
    for (auto& mesh : out.meshes) {
        if (mesh.skeleton < 0 && mesh.placements.size() == 1 &&
            !motion.prototype(SdfPath(mesh.path), r.targets)) {
            motion.rigid(SdfPath(mesh.path), mesh);
        }
    }
    return std::move(out);
}
} // namespace StudioUsd
