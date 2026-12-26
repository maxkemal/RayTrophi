#include "OpenUsdWriter.h"
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4244 4305)
#endif
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/variantSets.h>
#include <pxr/usd/usd/editContext.h>
#include <pxr/usd/usdSkel/root.h>
#include <pxr/usd/usdSkel/skeleton.h>
#include <pxr/usd/usdSkel/animation.h>
#include <pxr/usd/usdSkel/bindingAPI.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/xform.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/sdf/zipFile.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/gf/transform.h>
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
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

namespace StudioUsd {
namespace {
using namespace pxr;
namespace fs = std::filesystem;

void require(bool ok, const std::string& error) {
    if (!ok) {
        throw std::runtime_error(error);
    }
}

std::string utf8(const fs::path& path) {
    auto data = path.u8string();
    return std::string(data.begin(), data.end());
}

GfMatrix4d matrix(const Mat& src) {
    GfMatrix4d m(1);
    for (int i = 0; i < 16; ++i) {
        require(std::isfinite(src[i]), "Invalid transform");
        m[i%4][i/4] = src[i];
    }
    return m;
}

GfVec3f xyz(const Triple& v) {
    require(std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]),
            "Non-finite USD vector");
    return {v[0], v[1], v[2]};
}

UsdShadeMaterial makeSurface(const UsdStageRefPtr& stage, const SdfPath& path,
                             const ExportSurface& src, const std::vector<std::string>& images) {
    auto mat = UsdShadeMaterial::Define(stage, path);
    mat.GetPrim().SetDisplayName(src.name);
    auto shader = [&](const char* name, const char* id) {
        auto s = UsdShadeShader::Define(stage, path.AppendChild(TfToken(name)));
        s.CreateIdAttr().Set(TfToken(id));
        return s;
    };
    auto preview = shader("Preview", "UsdPreviewSurface");
    const auto& types = SdfValueTypeNames;
    auto output = preview.CreateOutput(TfToken("surface"), types->Token);
    require(mat.CreateSurfaceOutput().ConnectToSource(output), "USD surface connection failed");
    auto base = preview.CreateInput(TfToken("diffuseColor"), types->Color3f);
    base.Set(xyz(src.color));
    auto scalar = [&](const char* name, float value) {
        require(std::isfinite(value), "Non-finite material value");
        auto slot = preview.CreateInput(TfToken(name), types->Float);
        slot.Set(value);
        return slot;
    };
    auto rough = scalar("roughness", src.roughness);
    auto metal = scalar("metallic", src.metallic);
    auto opacity = scalar("opacity", src.opacity);
    scalar("opacityThreshold", src.cutoff);
    UsdShadeOutput st;
    auto connect = [&](int image, const char* name, UsdShadeInput input, const char* channel,
                       GfVec4f scale, bool srgb, bool normal = false) {
        if (image < 0) {
            return;
        }
        if (!st) {
            auto reader = shader("UV", "UsdPrimvarReader_float2");
            reader.CreateInput(TfToken("varname"), types->String).Set(std::string("st"));
            st = reader.CreateOutput(TfToken("result"), types->Float2);
        }
        auto tex = shader(name, "UsdUVTexture");
        tex.CreateInput(TfToken("file"), types->Asset).Set(SdfAssetPath(images.at(image)));
        tex.CreateInput(TfToken("sourceColorSpace"), types->Token).Set(TfToken(srgb ? "sRGB" : "raw"));
        tex.CreateInput(TfToken("scale"), types->Float4).Set(scale);
        if (normal) {
            tex.CreateInput(TfToken("bias"), types->Float4).Set(GfVec4f(-1,-1,-1,0));
        }
        require(tex.CreateInput(TfToken("st"), types->Float2).ConnectToSource(st),
                "Cannot connect USD texture coordinates");
        auto type = std::string(channel) == "rgb" ? types->Float3 : types->Float;
        require(input.ConnectToSource(tex.CreateOutput(TfToken(channel), type)),
                "Cannot connect USD texture");
    };
    connect(src.base, "Albedo", base, "rgb",
            GfVec4f(src.color[0], src.color[1], src.color[2], 1), true);
    connect(src.alpha, "Alpha", opacity, src.alphaFromRed ? "r" : "a", GfVec4f(src.opacity), false);
    connect(src.rough, "Roughness", rough, "g", GfVec4f(src.roughness), false);
    connect(src.metal, "Metallic", metal, "b", GfVec4f(src.metallic), false);
    if (src.normal >= 0) {
        connect(src.normal, "Normal", preview.CreateInput(TfToken("normal"), types->Normal3f),
                "rgb", GfVec4f(2,2,2,1), false, true);
    }
    return mat;
}

void geometry(const UsdStageRefPtr& stage, const SdfPath& path, const ExportMesh& src,
              const std::map<int, UsdShadeMaterial>& materials) {
    auto mesh = UsdGeomMesh::Define(stage, path);
    mesh.GetPrim().SetDisplayName(src.name);
    const size_t n = src.points.size(), faces = src.indices.size()/3;
    require(n && faces && src.indices.size()%3 == 0 && src.materials.size() == faces &&
            (src.normals.empty() || src.normals.size() == n) &&
            (src.uv.empty() || src.uv.size() == n), "Invalid mesh arrays: " + src.name);
    VtVec3fArray points(n), normals(src.normals.size());
    VtVec2fArray st(src.uv.size());
    for (size_t i = 0; i < n; ++i) {
        points[i] = xyz(src.points[i]);
        if (!normals.empty()) {
            normals[i] = xyz(src.normals[i]);
        }
        if (!st.empty()) {
            require(std::isfinite(src.uv[i][0]) && std::isfinite(src.uv[i][1]), "Invalid UV");
            st[i] = GfVec2f(src.uv[i][0], 1.f-src.uv[i][1]);
        }
    }
    for (int id : src.indices) {
        require(id >= 0 && size_t(id) < n, "Invalid face index: " + src.name);
    }
    mesh.CreatePointsAttr().Set(points);
    mesh.CreateFaceVertexCountsAttr().Set(VtIntArray(faces, 3));
    mesh.CreateFaceVertexIndicesAttr().Set(VtIntArray(src.indices.begin(), src.indices.end()));
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
    if (!normals.empty()) {
        mesh.CreateNormalsAttr().Set(normals);
        mesh.SetNormalsInterpolation(UsdGeomTokens->vertex);
    }
    if (!st.empty()) {
        UsdGeomPrimvarsAPI(mesh).CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray,
                                               UsdGeomTokens->vertex).Set(st);
    }
    auto binding = UsdShadeMaterialBindingAPI::Apply(mesh.GetPrim());
    std::map<int, VtIntArray> groups;
    for (size_t i = 0; i < faces; ++i) {
        groups[src.materials[i]].push_back(static_cast<int>(i));
    }
    for (const auto& [key, ids] : groups) {
        auto surface = materials.at(key);
        if (groups.size() == 1) {
            require(binding.Bind(surface), "USD material binding failed");
        } else {
            auto subset = binding.CreateMaterialBindSubset(TfToken("Faces_"+std::to_string(key)), ids);
            require(UsdShadeMaterialBindingAPI::Apply(subset.GetPrim()).Bind(surface),
                    "USD face binding failed");
        }
    }
}

// Gf uses row vectors. A PointInstancer stores local scale followed by rotation.
// For shear or world-axis scaling keep a full affine parent and share the same
// prototype target. Neither branch copies any vertex or index arrays.
struct Batch {
    VtVec3fArray positions, scales;
    VtQuatfArray rotations;
    GfMatrix4d parent{1};
};

void addPlacement(std::map<Mat, Batch>& batches, const Mat& src) {
    auto m = matrix(src);
    GfVec3d pos = m.ExtractTranslation();
    m.SetTranslateOnly(GfVec3d(0));
    GfVec3f scale(1);
    GfMatrix4d rotation = m;
    for (int i = 0; i < 3; ++i) {
        auto row = rotation.GetRow3(i);
        scale[i] = static_cast<float>(row.GetLength());
        if (scale[i] > 1e-12f) {
            rotation.SetRow3(i, row/double(scale[i]));
        }
    }
    if (rotation.GetDeterminant3() < 0) {
        scale[0] = -scale[0];
        rotation.SetRow3(0, -rotation.GetRow3(0));
    }
    Mat key{};
    GfQuatf q(1);
    const bool trs = std::abs(rotation.GetDeterminant3()-1) < 1e-5 &&
                     std::abs(GfDot(rotation.GetRow3(0), rotation.GetRow3(1))) < 1e-6 &&
                     std::abs(GfDot(rotation.GetRow3(0), rotation.GetRow3(2))) < 1e-6 &&
                     std::abs(GfDot(rotation.GetRow3(1), rotation.GetRow3(2))) < 1e-6;
    if (trs) {
        q = GfQuatf(rotation.ExtractRotationQuat().GetNormalized());
    } else {
        key = src;
        key[3] = key[7] = key[11] = 0;
        require(std::abs(m.GetDeterminant3()) > 1e-15, "Singular affine placement");
        // Split M = inverse(O) * S * O * R. Blender decomposes Xforms to
        // TRS, so put the first rotation on the point, never shear on an object.
        const auto orient = GfTransform(m).GetPivotOrientation();
        const auto parent = GfMatrix4d(1).SetRotate(orient) * m;
        pos = parent.GetInverse().TransformDir(pos);
        q = GfQuatf(orient.GetInverse().GetQuat());
        scale = GfVec3f(1);
        batches[key].parent = parent;
    }
    auto& batch = batches[key];
    batch.positions.push_back(GfVec3f(pos));
    batch.scales.push_back(scale);
    batch.rotations.push_back(q);
}

#include "OpenUsdMotion.inl"
#include "OpenUsdNaturalOut.inl"
#include "OpenUsdCameraLightsOut.inl"

void compose(const fs::path& path, const ExportScene& scene,
             const std::vector<std::string>& images, const std::vector<std::string>& grids,
             ExportStats& stats) {
    auto stage = UsdStage::CreateInMemory();
    auto root = UsdGeomXform::Define(stage, SdfPath("/World"));
    stage->SetDefaultPrim(root.GetPrim());
    UsdGeomSetStageUpAxis(stage, UsdGeomTokens->y);
    UsdGeomSetStageMetersPerUnit(stage, 1.);
    std::map<int, UsdShadeMaterial> materials;
    for (const auto& [id, surface] : scene.surfaces) {
        auto p = SdfPath("/World/Looks/M"+std::to_string(id));
        materials[id] = makeSurface(stage, p, surface, images);
    }
    writeNatural(stage, scene, grids);
    MotionWriter motion{stage, stats};
    motion.skeletons(scene);
    writeViews(stage, scene, motion);
    for (const auto& mesh : scene.meshes) {
        require(!mesh.placements.empty(), "No placements: " + mesh.name);
        const auto name = "N"+std::to_string(stats.meshes++)+"_"+TfMakeValidIdentifier(mesh.name);
        const SdfPath base("/World/"+name);
        stats.triangles += mesh.indices.size()/3;
        if (!mesh.instanced) {
            require(mesh.placements.size() == 1, "Invalid scene mesh");
            if (mesh.rig >= 0) {
                auto path = motion.roots.at(mesh.rig).AppendChild(TfToken(name));
                geometry(stage, path, mesh, materials);
                motion.skin(mesh, path, scene.rigs.at(mesh.rig));
            } else {
                geometry(stage, base, mesh, materials);
                motion.rigid(base, mesh);
            }
            continue;
        }
        stats.instances += mesh.placements.size();
        std::map<Mat, Batch> batches;
        for (const auto& m : mesh.placements) {
            addPlacement(batches, m);
        }
        // A typed parent is needed for Blender to link prototype collections.
        UsdGeomXform::Define(stage, base);
        auto prototype = base.AppendPath(SdfPath("I0/Prototypes/Source"));
        size_t next = 0;
        for (const auto& [key, batch] : batches) {
            auto pi = UsdGeomPointInstancer::Define(stage,
                base.AppendChild(TfToken("I"+std::to_string(next++))));
            if (next == 1) {
                geometry(stage, prototype, mesh, materials);
            }
            pi.AddTransformOp().Set(batch.parent);
            pi.CreatePrototypesRel().SetTargets({prototype});
            pi.CreateProtoIndicesAttr().Set(VtIntArray(batch.positions.size(), 0));
            pi.CreatePositionsAttr().Set(batch.positions);
            pi.CreateScalesAttr().Set(batch.scales);
            // Blender 5.3 consumes the half precision channel. OpenUSD
            // prefers orientationsf when present, retaining full precision.
            VtQuathArray legacy(batch.rotations.size());
            for (size_t i = 0; i < legacy.size(); ++i) {
                legacy[i] = GfQuath(batch.rotations[i]);
            }
            pi.CreateOrientationsAttr().Set(legacy);
            pi.CreateOrientationsfAttr().Set(batch.rotations);
            ++stats.instancers;
        }
    }
    if (stats.clips || stats.animatedObjects || motion.first != motion.last || scene.viewSamples) {
        stage->SetTimeCodesPerSecond(scene.fps);
        stage->SetFramesPerSecond(scene.fps);
        stage->SetStartTimeCode(motion.first);
        stage->SetEndTimeCode(motion.last);
    }
    require(stage->GetRootLayer()->Export(utf8(path)), "USD layer write failed");
}

// Stage in an exclusive sibling directory. Publish the root layer last so a
// failed export cannot damage a previous scene or its external images.
struct Scratch {
    fs::path directory;
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(directory, ec);
    }
};
} // namespace

ExportStats writeStage(const std::string& file, const ExportScene& scene, bool overwrite) {
    auto target = fs::path(std::u8string_view(
        reinterpret_cast<const char8_t*>(file.data()), file.size()));
    require(target.is_absolute() && fs::is_directory(target.parent_path()),
            "Use an absolute USD path in an existing directory");
    require(!scene.meshes.empty() || !scene.rigs.empty() || !scene.hair.empty() ||
            !scene.volumes.empty() || !scene.cloudSettings.empty() ||
            !scene.cameras.empty() || !scene.lights.empty(), "No exportable USD content");
    auto ext = target.extension().string();
    for (char& c : ext) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    const bool package = ext == ".usdz";
    require(package || ext == ".usd" || ext == ".usda" || ext == ".usdc",
            "Expected .usd, .usda, .usdc or .usdz");
    require(!fs::exists(target) || (overwrite && fs::is_regular_file(target)),
            "Destination exists. Choose a new path or enable overwrite");
    std::random_device random;
    auto token = std::to_string(random())+"_"+std::to_string(random());
    auto folder = target.parent_path()/(".rtusd_"+token);
    require(fs::create_directory(folder), "Cannot stage USD output");
    Scratch scratch{folder};
    auto assetDir = package ? std::string("textures") : "usd_textures_"+token;
    auto layer = folder/("scene"+(package ? std::string(".usdc") : ext));
    std::vector<std::string> images;
    if (!scene.png.empty() || !scene.volumes.empty()) {
        fs::create_directory(folder/assetDir);
    }
    for (const auto& bytes : scene.png) {
        require(!bytes.empty(), "Empty USD texture");
        images.push_back(assetDir+"/T"+std::to_string(images.size())+".png");
        std::ofstream stream(folder/images.back(), std::ios::binary);
        stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        stream.close();
        require(stream.good(), "USD texture write failed");
    }
    ExportStats stats;
    stats.textures = images.size();
    stats.materials = scene.surfaces.size();
    std::vector<std::string> grids;
    for (const auto& volume : scene.volumes) {
        require(!volume.bytes.empty(), "Empty USD volume");
        grids.push_back(assetDir + "/V" + std::to_string(grids.size()) + ".vdb");
        std::ofstream stream(folder / grids.back(), std::ios::binary);
        stream.write(reinterpret_cast<const char*>(volume.bytes.data()), volume.bytes.size());
        stream.close();
        require(stream.good(), "Cannot stage USD volume");
    }
    compose(layer, scene, images, grids, stats);
    images.insert(images.end(), grids.begin(), grids.end());
    if (package) {
        auto archive = folder/"scene.usdz";
        auto zip = SdfZipFileWriter::CreateNew(utf8(archive));
        require(zip && !zip.AddFile(utf8(layer), "scene.usdc").empty(), "USDZ layer failed");
        for (const auto& image : images) {
            require(!zip.AddFile(utf8(folder/image), image).empty(), "USDZ asset failed");
        }
        require(zip.Save(), "USDZ write failed");
        layer = archive;
    }
    stats.bytes = fs::file_size(layer);
    require(stats.bytes > 0, "Empty USD output");
    const bool sidecar = !package && !images.empty();
    if (sidecar) {
        fs::rename(folder/assetDir, target.parent_path()/assetDir);
    }
    try {
        if (overwrite) {
            fs::rename(layer, target);
        } else {
            fs::copy_file(layer, target, fs::copy_options::none);
        }
    } catch (...) {
        if (sidecar) {
            std::error_code ignored;
            fs::rename(target.parent_path()/assetDir, folder/assetDir, ignored);
        }
        throw;
    }
    return stats;
}
} // namespace StudioUsd
