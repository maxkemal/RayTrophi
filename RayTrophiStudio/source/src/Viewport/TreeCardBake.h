#pragma once
#include "Vegetation/PlantCard.h"
#include "Viewport/ScatterLodCache.h"
#include "SimulationCompute.h"
#include "InstanceManager.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "TriangleMesh.h"
#include "Transform.h"
#include "Viewport/TreeCardBake.h"
#include "Texture.h"
#include "globals.h"
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <unordered_map>

namespace TreeCard {
using namespace RayTrophiSim;
using Bytes = std::vector<uint8_t>;
constexpr unsigned pixels = 8*160*160;
constexpr unsigned size = 384*192;
constexpr float minHeight = 3.f;
struct Vertex {
    float x, y, z, u;
    float nx, ny, nz, v;
};
using Map = std::array<uint32_t,4>;
struct TriangleData {
    Vertex vertices[3];
    Map map;
};
static_assert(sizeof(TriangleData) == 112);
struct Image {
    Bytes color = Bytes(size*4);
    Bytes normal = Bytes(size*4);
};

inline uint64_t hashBytes(uint64_t h, const void* data, size_t length) {
    auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < length; ++i) {
        h = (h ^ bytes[i])*1099511628211ull;
    }
    return h;
}

inline bool disk(const std::string& key, Image& image, bool save) {
    namespace fs = std::filesystem;
    const auto dir = ScatterLodCache::cacheDirectory();
    if (dir.empty()) {
        return false;
    }
    std::error_code ec;
    const auto path = fs::path(dir)/(key+".card");
    const size_t n = image.color.size();
    auto checksum = [&] {
        return hashBytes(hashBytes(14695981039346656037ull, image.color.data(), n),
                         image.normal.data(), n);
    };
    if (!save) {
        if (fs::file_size(path, ec) != 2*n+8 || ec) {
            return false;
        }
        uint64_t sum = 0;
        std::ifstream file(path, std::ios::binary);
        file.read(reinterpret_cast<char*>(&sum), 8);
        file.read(reinterpret_cast<char*>(image.color.data()), n);
        file.read(reinterpret_cast<char*>(image.normal.data()), n);
        return file && checksum() == sum;
    }
    fs::create_directories(dir, ec);
    auto temp = path;
    temp += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t sum = checksum();
    std::ofstream out(temp, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&sum), 8);
    out.write(reinterpret_cast<const char*>(image.color.data()), n);
    out.write(reinterpret_cast<const char*>(image.normal.data()), n);
    out.close();
    if (out) {
        fs::rename(temp, path, ec);
        if (!ec) {
            return true;
        }
    }
    fs::remove(temp, ec);
    return false;
}

// Resolve four visibility samples. Transparent texels never contribute black
// to a covered pixel. Dilate RGB and normals inside each tile, retaining alpha.
inline bool resolve(const Bytes& samples, Image& image) {
    // Average light, not encoded sRGB bytes. The atlas remains sRGB.
    const auto& linear = SRGBToLinearFloatLUT::instance().table;
    auto encode = [](float x) {
        const float value = x <= 0.0031308f ? 12.92f * x
            : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
        return uint8_t(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f);
    };
    for (unsigned view = 0; view < 8; ++view) {
        const unsigned base = view%4*96 + view/4*96*384;
        std::vector<int> queue;
        std::array<bool,96*96> seen{};
        for (int y = 0; y < 80; ++y) {
            for (int x = 0; x < 80; ++x) {
                float color[3]{};
                int normal[3]{};
                int covered = 0;
                for (int i = 0; i < 4; ++i) {
                    auto p = &samples[8*(view*25600+(2*y+i/2)*160+2*x+i%2)];
                    if (p[3]) {
                        ++covered;
                        for (int k = 0; k < 3; ++k) {
                            color[k] += linear[p[k]];
                            normal[k] += p[k + 4];
                        }
                    }
                }
                int local = (y+8)*96+x+8;
                auto dst = 4*(base+(y+8)*384+x+8);
                image.color[dst+3] = uint8_t((covered*255+2)/4);
                if (covered) {
                    for (int k = 0; k < 3; ++k) {
                        image.color[dst+k] = encode(color[k] / covered);
                        image.normal[dst+k] = uint8_t(normal[k] / covered);
                    }
                    seen[local] = true;
                    queue.push_back(local);
                }
            }
        }
        if (queue.empty()) {
            return false;
        }
        for (size_t i = 0; i < queue.size(); ++i) {
            int a = queue[i];
            for (int b : {a-1, a+1, a-96, a+96}) {
                if (b < 0 || b >= 96*96 || seen[b] || std::abs(a%96-b%96) > 1) {
                    continue;
                }
                auto src = 4*(base+a/96*384+a%96);
                auto dst = 4*(base+b/96*384+b%96);
                for (int k = 0; k < 3; ++k) {
                    image.color[dst+k] = image.color[src+k];
                    image.normal[dst+k] = image.normal[src+k];
                }
                seen[b] = true;
                queue.push_back(b);
            }
        }
    }
    for (size_t i = 3; i < image.normal.size(); i += 4) {
        image.normal[i] = 255;
    }
    return true;
}

inline bool bake(const std::vector<TriangleData>& triangles, const Bytes& palette, Image& out) {
    Bytes result(pixels*8);
    {
        std::lock_guard<std::recursive_mutex> guard(sharedMeshComputeMutex());
        auto* gpu = acquireSharedMeshComputeBackend();
        if (!gpu || !gpu->supportsDispatch()) {
            return false;
        }
        struct Resources {
            ISimulationComputeBackend* gpu;
            ComputeBufferHandle buffers[4]{};
            ~Resources() {
                for (auto h : buffers) {
                    if (h.valid()) {
                        gpu->destroyBuffer(h);
                    }
                }
            }
        } resource{gpu};
        const size_t sizes[] = {triangles.size()*sizeof(TriangleData), palette.size(),
                                pixels*4, result.size()};
        const void* inputs[] = {triangles.data(), palette.data(), result.data(), result.data()};
        for (int i = 0; i < 4; ++i) {
            ComputeBufferDesc desc{};
            desc.debug_name = "tree_card";
            desc.size_bytes = sizes[i];
            desc.usage = ComputeBufferUsage::Storage;
            auto h = resource.buffers[i] = gpu->createBuffer(desc);
            if (!h.valid() || !gpu->uploadBuffer(h, inputs[i], sizes[i])) {
                return false;
            }
        }
        for (unsigned pass = 0; pass < 2; ++pass) {
            uint32_t pc[] = {uint32_t(triangles.size()), pass};
            ComputeDispatch job{};
            job.kernel = "tree_card_bake";
            job.groups.groups_x = (pc[0]+127)/128;
            job.groups.groups_y = 8;
            job.constants = pc;
            job.constants_size = sizeof(pc);
            job.buffers = resource.buffers;
            job.buffer_count = 4;
            if (!gpu->dispatch(job)) {
                return false;
            }
            gpu->synchronize();
        }
        if (!gpu->downloadBuffer(resource.buffers[3], result.data(), result.size())) {
            return false;
        }
    }
    return resolve(result, out);
}

inline Map appendMaterial(uint16_t id, Bytes& palette) {
    auto& manager = MaterialManager::getInstance();
    auto m = std::dynamic_pointer_cast<PrincipledBSDF>(manager.getMaterialShared(id));
    if (!m) {
        return {};
    }
    const auto color = m->albedoProperty.texture;
    const auto opacity = m->opacityProperty.texture;
    auto ready = [](const auto& t) {
        return t && t->width > 0 && t->height > 0 &&
               t->pixels.size() == size_t(t->width)*t->height;
    };
    if ((color && !ready(color)) || (opacity && !ready(opacity))) {
        return {};
    }
    const auto ref = color ? color : opacity;
    unsigned w = ref ? std::min(1024, int(ref->width)) : 1;
    unsigned h = ref ? std::min(1024, int(ref->height)) : 1;
    if (palette.size()+size_t(w)*h*4 > 64*1024*1024) {
        return {};
    }
    Map map{uint32_t(palette.size()/4),w,h,128};
    auto byte = [](float v) {
        return uint8_t(255.f*std::pow(std::clamp(v, 0.f, 1.f), 1.f/2.2f)+0.5f);
    };
    const auto c = m->albedoProperty.color;
    const CompactVec4 solid(byte(c.x),byte(c.y),byte(c.z),255);
    for (unsigned y = 0; y < h; ++y) {
        for (unsigned x = 0; x < w; ++x) {
            auto sample = [&](const auto& t) {
                return t->pixels[size_t(y*t->height/h)*t->width+x*t->width/w];
            };
            auto value = color ? sample(color) : solid;
            if (opacity && opacity != color) {
                auto mask = sample(opacity);
                value.a = opacity->has_alpha ? mask.a : mask.r;
            } else if (!opacity && !m->coverage.alphaCutout) {
                value.a = 255;
            }
            palette.insert(palette.end(), {value.r,value.g,value.b,value.a});
        }
    }
    return map;
}

inline void prepare(const PlantCard::Mesh& mesh, float scale) {
    if (!mesh || !mesh->geometry || !(scale > 0)) {
        return;
    }
    auto& geo = *mesh->geometry;
    const auto& idx = geo.indices;
    const size_t count = geo.get_vertex_count();
    if (!count || idx.empty() || idx.size()%3 || idx.size()/3 >= (1u<<20)) {
        return;
    }
    auto p = geo.get_positions_orig();
    auto n = geo.get_normals_orig();
    if (!p) {
        p = geo.get_positions();
    }
    if (!n) {
        n = geo.get_normals();
    }
    auto uv = geo.get_uvs();
    auto ids = geo.get_material_ids();
    if (!p || !ids) {
        return;
    }
    Vec3 lo = p[0], hi = p[0];
    for (size_t i = 1; i < count; ++i) {
        for (int j = 0; j < 3; ++j) {
            lo[j] = std::min(lo[j], p[i][j]);
            hi[j] = std::max(hi[j], p[i][j]);
        }
    }
    if ((hi.y-lo.y)*scale < minHeight) {
        return;
    }
    auto& manager = MaterialManager::getInstance();
    auto old = PlantCard::lookup(mesh);
    if (old.starts_with("Plant_Card1_GPU3_") && manager.hasMaterial(old)) {
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    const Vec3 center = (lo+hi)*0.5f;
    float radius2 = 0;
    for (size_t i = 0; i < count; ++i) {
        auto v = p[i]-center;
        radius2 = std::max(radius2, v.x*v.x+v.z*v.z);
    }
    const float span = std::max(hi.y-lo.y, 2.f*std::sqrt(radius2))/0.92f;
    if (!(span > 0) || !std::isfinite(span)) {
        return;
    }
    Bytes palette;
    std::unordered_map<uint16_t,Map> maps;
    std::vector<TriangleData> triangles(idx.size()/3);
    for (size_t i = 0; i < triangles.size(); ++i) {
        auto& tri = triangles[i];
        for (int j = 0; j < 3; ++j) {
            auto v = idx[i*3+j];
            if (v >= count) {
                return;
            }
            Vec3 q = (p[v]-center)*(1.f/span);
            Vec3 normal = n ? n[v] : Vec3(0,1,0);
            tri.vertices[j] = {q.x,q.y,q.z,uv ? uv[v].x : 0.f,
                               normal.x,normal.y,normal.z,uv ? uv[v].y : 0.f};
        }
        auto id = ids[idx[3*i]];
        auto [it, added] = maps.try_emplace(id);
        if (added) {
            it->second = appendMaterial(id, palette);
            if (!it->second[1]) {
                return;
            }
        }
        tri.map = it->second;
    }
    auto h = hashBytes(14695981039346656037ull, triangles.data(),
                       triangles.size()*sizeof(TriangleData));
    std::string name = "Plant_Card1_GPU3_" +
                       std::to_string(hashBytes(h, palette.data(), palette.size()));
    if (!manager.hasMaterial(name)) {
        Image image;
        bool cached = disk(name, image, false);
        if (!cached) {
            if (!bake(triangles, palette, image)) {
                return;
            }
            disk(name, image, true);
        }
        auto mat = std::make_shared<PrincipledBSDF>();
        mat->albedoProperty.color = Vec3(1.f);
        mat->albedoProperty.texture = std::make_shared<Texture>(
            384, 192, 4, image.color, TextureType::Albedo, "generated_tex_"+name+"_base.png");
        mat->opacityProperty.texture = mat->albedoProperty.texture;
        mat->normalProperty.texture = std::make_shared<Texture>(
            384, 192, 4, image.normal, TextureType::Normal, "generated_tex_"+name+"_normal.png");
        mat->coverage.alphaCutout = true;
        mat->roughnessProperty.intensity = 0.9f;
        mat->metallicProperty.intensity = 0.f;
        auto id = manager.addUniqueMaterial(name, mat);
        if (id == MaterialManager::INVALID_MATERIAL_ID) {
            return;
        }
        name = manager.getMaterialName(id);
        g_materials_dirty = true;
        auto elapsed = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        SCENE_LOG_INFO("[TreeCard] " + name + (cached ? " cached " : " baked ") +
                       std::to_string(elapsed) + " ms, 589824 atlas bytes");
    }
    PlantCard::bindName(mesh, name);
}

// A library GLB can split a single tree into bark and many needle materials.
// Only the raster staging mesh is joined. RT and saved sources retain their DNA.
using MeshList = std::vector<PlantCard::Mesh>;
MeshList rasterParts(const ScatterSource& source, const InstanceGroup& group) {
    const auto& parts = source.flat_meshes;
    if (source.asset_relative_path.empty() || parts.empty() || !parts.front() ||
        !source.has_local_bbox || group.transient) {
        return parts;
    }
    float scale = group.brush_settings.use_global_settings ?
        group.brush_settings.scale_min : source.settings.scale_min;
    const auto& box = source.local_bbox;
    if ((box.max.y-box.min.y)*scale < minHeight) {
        return parts;
    }
    static std::mutex lock;
    static std::map<PlantCard::Weak, PlantCard::Mesh, std::owner_less<PlantCard::Weak>> joined;
    std::lock_guard guard(lock);
    std::erase_if(joined, [](const auto& pair) { return pair.first.expired(); });
    auto found = joined.find(parts.front());
    if (found != joined.end()) {
        return {found->second};
    }
    size_t vertices = 0, indices = 0;
    for (const auto& part : parts) {
        if (!part || !part->geometry || !part->geometry->get_material_ids()) {
            return parts;
        }
        vertices += part->geometry->get_vertex_count();
        indices += part->geometry->indices.size();
    }
    if (!vertices || vertices > 4000000 || !indices || indices/3 >= (1u<<20)) {
        return parts;
    }
    auto mesh = std::make_shared<TriangleMesh>();
    mesh->nodeName = parts.front()->nodeName + "_Tree";
    mesh->transform = std::make_shared<Transform>();
    auto& dst = *mesh->geometry;
    dst.resize_vertices(vertices);
    dst.add_attribute<Vec3>("P");
    dst.add_attribute<Vec3>("N");
    dst.add_attribute<Vec2>("uv");
    dst.add_attribute<uint16_t>("materialID");
    auto pos = dst.get_attribute_data_mut<Vec3>("P");
    auto normal = dst.get_attribute_data_mut<Vec3>("N");
    auto uv = dst.get_attribute_data_mut<Vec2>("uv");
    auto ids = dst.get_attribute_data_mut<uint16_t>("materialID");
    dst.indices.reserve(indices);
    uint32_t base = 0;
    for (const auto& part : parts) {
        const auto& g = *part->geometry;
        auto p = g.get_positions_orig();
        auto n = g.get_normals_orig();
        if (!p) {
            p = g.get_positions();
        }
        if (!n) {
            n = g.get_normals();
        }
        if (!p) {
            return parts;
        }
        const auto matrix = part->transform ? part->transform->getFinal() : Matrix4x4::identity();
        const auto normals = part->transform ? part->transform->getNormalTransform()
                                             : Matrix4x4::identity();
        const auto* tex = g.get_uvs();
        const auto* material = g.get_material_ids();
        for (size_t i = 0; i < g.get_vertex_count(); ++i) {
            pos[base+i] = matrix.transform_point(p[i]);
            normal[base+i] = n ? normals.transform_vector(n[i]).normalize() : Vec3(0,1,0);
            uv[base+i] = tex ? tex[i] : Vec2(0,0);
            ids[base+i] = material[i];
        }
        for (uint32_t index : g.indices) {
            dst.indices.push_back(index+base);
        }
        base += uint32_t(g.get_vertex_count());
    }
    // A library file keeps the plan on its bark; it describes bark and leaves together.
    if (parts.size() == 2) {
        PlantCard::setPlan(mesh, PlantCard::plan(parts.front()));
    }
    joined[parts.front()] = mesh;
    return {mesh};
}

void prepareGroups() {
    for (auto& group : InstanceManager::getInstance().getGroups()) {
        if (group.transient || group.instances.empty()) {
            continue;
        }
        for (const auto& source : group.sources) {
            if (!group.wind_settings.enabled && !source.asset_id.starts_with("plant:") &&
                source.asset_relative_path.empty()) {
                continue;
            }
            const auto& settings = source.settings;
            float scale = group.brush_settings.use_global_settings ?
                group.brush_settings.scale_min : settings.scale_min;
            for (const auto& mesh : rasterParts(source, group)) {
                prepare(mesh, scale);
            }
        }
    }
}
} // namespace TreeCard
