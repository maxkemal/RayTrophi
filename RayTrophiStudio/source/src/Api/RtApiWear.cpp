#include "Api/RtApiWear.h"

#include "Api/RtApiCore.h"
#include "Api/RtApiInternal.h"
#include "Api/RtApiMeshBoolean.h"
#include "GeometryNodesV2.h"
#include "MaterialManager.h"
#include "MeshEdit/FlatMeshGeometryCommand.h"
#include "MeshEdit/FlatMeshValidator.h"
#include "Paint/MeshPaintAdapter.h"
#include "Paint/PaintCanvas.h"
#include "PrincipledBSDF.h"
#include "ProjectManager.h"
#include "Renderer.h"
#include "SimulationCompute.h"
#include "Transform.h"
#include "Triangle.h"
#include "TriangleMesh.h"
#include "Wear/WearCore.h"
#include "scene_ui.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>

namespace rtapi {
namespace {

using json = nlohmann::json;
using Geometry = std::shared_ptr<DNA::GeometryDetail>;

// ---- What is remembered about a worn object -------------------------------------------------

struct Slot {
    std::string original, worn; // material names
    uint16_t originalId = 0, wornId = 0;
    int resolution = 0;
    uint64_t paint = 0; // of the layers this file wrote; another value means someone painted on them
};
struct Record {
    Wear::Settings settings;
    int resolution = 0; // as asked for
    Geometry base;      // with the original materials
    uint64_t result = 0;
    size_t vertices = 0, indices = 0;
    int chips = 0, dents = 0;
    std::vector<Slot> slots;
};
using RecordPtr = std::shared_ptr<const Record>;

std::map<std::string, RecordPtr> records; // main thread only
uint64_t recordsRevision = 0;             // goes up with every change of `records`

uint64_t mix(uint64_t h, const void* data, size_t size) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (; size >= 8; size -= 8, p += 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        h = (h ^ v) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 32;
    }
    for (; size; --size, ++p) h = (h ^ *p) * 0x100000001B3ull;
    return h;
}

uint64_t hashOf(const DNA::GeometryDetail& g) {
    uint64_t h = 0xCBF29CE484222325ull;
    const size_t n = g.get_vertex_count();
    if (const Vec3* p = g.get_attribute_data<Vec3>("P_orig"))
        for (size_t i = 0; i < n; ++i) {
            const float v[3] = {p[i].x, p[i].y, p[i].z};
            h = mix(h, v, sizeof v);
        }
    if (const Vec2* uv = g.get_attribute_data<Vec2>("uv"))
        for (size_t i = 0; i < n; ++i) {
            const float v[2] = {uv[i].u, uv[i].v};
            h = mix(h, v, sizeof v);
        }
    if (const uint16_t* id = g.get_attribute_data<uint16_t>("materialID")) h = mix(h, id, n * sizeof *id);
    return mix(h, g.indices.data(), g.indices.size() * sizeof(uint32_t));
}

// Most settings only change the paint, but every change used to make the texture atlas (a second)
// and cast the sky rays (half a second at 1K) again, with the same result. Keyed by everything the
// result depends on, so nothing has to be told when an object changes. Workers use it.
template <class T> class Results {
public:
    explicit Results(size_t most) : most_(most) {}
    std::shared_ptr<const T> find(uint64_t key) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = rows_.begin(); it != rows_.end(); ++it)
            if (it->key == key) {
                std::rotate(it, it + 1, rows_.end()); // the oldest is in front
                return rows_.back().value;
            }
        return nullptr;
    }
    void add(uint64_t key, T value, size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        rows_.push_back({key, std::make_shared<const T>(std::move(value)), bytes});
        size_t sum = 0;
        for (const Row& r : rows_) sum += r.bytes;
        for (; rows_.size() > 1 && sum > most_; rows_.erase(rows_.begin())) sum -= rows_.front().bytes;
    }
    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        rows_.clear();
    }

private:
    struct Row { uint64_t key; std::shared_ptr<const T> value; size_t bytes; };
    std::mutex mutex_;
    std::vector<Row> rows_;
    size_t most_;
};
struct Atlas { Wear::Mesh mesh; std::vector<uint8_t> fresh; };
Results<Atlas> atlases(size_t(32) << 20);
Results<std::vector<float>> skies(size_t(64) << 20);

uint64_t hashOf(const Wear::Mesh& m, const std::vector<uint8_t>& fresh) {
    uint64_t h = 0xCBF29CE484222325ull;
    const auto add = [&](const auto& v) {
        const uint64_t count = v.size();
        h = mix(mix(h, &count, sizeof count), v.data(), v.size() * sizeof v[0]);
    };
    add(m.positions), add(m.normals), add(m.uvs), add(m.materials), add(m.indices), add(fresh);
    return h;
}

bool matches(const Record& r, const DNA::GeometryDetail& g, uint64_t& hash) {
    if (r.vertices != g.get_vertex_count() || r.indices != g.indices.size()) return false;
    if (!hash) hash = hashOf(g);
    return r.result == hash;
}

// `own` is false for a copied or renamed object that is found by its shape.
RecordPtr recordOf(const TriangleMesh& mesh, bool* own = nullptr) {
    if (own) *own = true;
    if (!mesh.geometry || records.empty()) return nullptr;
    uint64_t hash = 0;
    if (const auto it = records.find(mesh.nodeName); it != records.end() && matches(*it->second, *mesh.geometry, hash)) return it->second;
    if (own) *own = false;
    for (const auto& [name, r] : records)
        if (matches(*r, *mesh.geometry, hash)) return r;
    return nullptr;
}

bool usesWornMaterials(const Record& r, const DNA::GeometryDetail& g) {
    const uint16_t* id = g.get_attribute_data<uint16_t>("materialID");
    if (!id || !g.get_vertex_count()) return false;
    return std::any_of(r.slots.begin(), r.slots.end(), [&](const Slot& s) {
        return s.wornId != s.originalId && std::find(id, id + g.get_vertex_count(), s.wornId) != id + g.get_vertex_count();
    });
}

std::shared_ptr<TriangleMesh> meshNamed(const std::string& name) {
    for (const auto& object : g_ctx->scene.world.objects)
        if (object && object->isTriangleMesh())
            if (auto mesh = std::static_pointer_cast<TriangleMesh>(object); mesh->nodeName == name) return mesh;
    return nullptr;
}

// ---- Paint ------------------------------------------------------------------------------------

std::string paintKey(const std::string& object, uint16_t material) { return object + "#" + std::to_string(material); }

bool ours(const Paint::PaintLayerData& layer) { return layer.meta.name.rfind(Wear::kLayerPrefix, 0) == 0; }

uint64_t paintHash(const Paint::PaintLayerStack& stack) {
    uint64_t h = 1;
    for (int i = 0; i < stack.layerCount(); ++i)
        if (const auto* layer = stack.layerAt(i); layer && (i == 0 || ours(*layer)))
            for (size_t c = 0; c < Paint::kPaintChannelCount; ++c) {
                // Painting another channel on a layer above adds it to the bottom layer; that is not a stroke there.
                const auto channel = Paint::PaintChannel(c);
                if (i == 0 && channel != Paint::PaintChannel::BaseColor && channel != Paint::PaintChannel::Roughness && channel != Paint::PaintChannel::Metallic) continue;
                const auto& pixels = layer->getPixels(channel);
                h = mix(h, pixels.data(), pixels.size() * sizeof(CompactVec4));
            }
    return h;
}

enum class Painted { No, Above, Into }; // own layers above ours, or strokes inside ours
Painted paintedByHand(const std::string& object, const Record& r) {
    Painted found = Painted::No;
    for (const Slot& s : r.slots) {
        const auto it = g_ctx->scene.mesh_paint_layer_stacks.find(paintKey(object, s.wornId));
        if (s.wornId == s.originalId || it == g_ctx->scene.mesh_paint_layer_stacks.end()) continue;
        if (paintHash(it->second) != s.paint) return Painted::Into;
        for (int i = 1; i < it->second.layerCount(); ++i)
            if (!ours(*it->second.layerAt(i))) found = Painted::Above;
    }
    return found;
}

PrincipledBSDF* surface(uint16_t id) { return dynamic_cast<PrincipledBSDF*>(MaterialManager::getInstance().getMaterial(id)); }

void copyMaterial(PrincipledBSDF& to, const PrincipledBSDF& from) {
    const std::string name = to.materialName;
    const auto gpu = to.gpuMaterial;
    to = from;
    to.materialName = name;
    to.gpuMaterial = gpu;
}

struct PaintState {
    std::shared_ptr<PrincipledBSDF> material;
    Paint::PaintTextureSet textures;
    Paint::PaintLayerStack layers;
};

// One look of the object. The scene owns the paint of the look that is showing; the undo history
// owns the others.
struct Version {
    Geometry geometry;
    RecordPtr record;
    std::map<uint16_t, PaintState> paint;

    size_t bytes() const {
        size_t n = 0;
        for (const auto& [id, p] : paint) {
            for (int i = 0; i < p.layers.layerCount(); ++i)
                for (const auto& pixels : p.layers.layerAt(i)->channel_pixels) n += pixels.size() * sizeof(CompactVec4);
            for (size_t c = 0; c < Paint::kPaintChannelCount; ++c)
                if (const auto t = p.textures.getTexture(Paint::PaintChannel(c))) n += t->pixels.size() * sizeof(CompactVec4);
        }
        return n;
    }
};

Result rebuildPaint(const std::string& object, const Record& record);

std::shared_ptr<Texture>& imageOf(PrincipledBSDF& m, Paint::PaintChannel channel) {
    switch (channel) {
        case Paint::PaintChannel::Normal: return m.normalProperty.texture;
        case Paint::PaintChannel::Roughness: return m.roughnessProperty.texture;
        case Paint::PaintChannel::Metallic: return m.metallicProperty.texture;
        case Paint::PaintChannel::Emission: return m.emissionProperty.texture;
        case Paint::PaintChannel::Mask: return m.heightProperty.texture;
        case Paint::PaintChannel::Transmission: return m.transmissionProperty.texture;
        case Paint::PaintChannel::Opacity: return m.opacityProperty.texture;
        default: return m.albedoProperty.texture;
    }
}

// The renderer finds an image on the graphics card by its name, so a second canvas with the same
// name kept showing the first one. The texture object that is on screen therefore stays there: the
// look that arrives and the look that leaves (`from`) trade pixels.
void keepImages(const std::string& object, Version& from) {
    for (auto& [id, p] : from.paint) {
        const auto set = g_ctx->scene.mesh_paint_texture_sets.find(paintKey(object, id));
        PrincipledBSDF* m = surface(id);
        if (set == g_ctx->scene.mesh_paint_texture_sets.end() || !m) continue;
        for (size_t c = 0; c < Paint::kPaintChannelCount; ++c) {
            const auto channel = Paint::PaintChannel(c);
            auto &shown = p.textures.getTextureRef(channel), &next = set->second.getTextureRef(channel);
            // The same pixels are on the graphics cards already: two uploads per texture less.
            if (shown && next && shown != next && shown->width == next->width && shown->height == next->height &&
                shown->has_alpha == next->has_alpha && shown->is_gray_scale == next->is_gray_scale && shown->pixels.size() == next->pixels.size() &&
                std::memcmp(shown->pixels.data(), next->pixels.data(), shown->pixels.size() * sizeof(CompactVec4)) == 0) {
                std::swap(shown, next);
            } else if (shown && next && shown != next) {
                const bool resized = shown->width != next->width || shown->height != next->height;
                std::swap(shown->pixels, next->pixels);
                std::swap(shown->width, next->width);
                std::swap(shown->height, next->height);
                std::swap(shown->has_alpha, next->has_alpha);
                std::swap(shown->is_gray_scale, next->is_gray_scale);
                std::swap(shown, next);
                if (resized && next->isUploaded()) next->cleanup_gpu();
                next->updateGPU(); // also tells the project to save it again
                if (!next->isUploaded()) next->upload_to_gpu();
            }
            if (next) imageOf(*m, channel) = next;
        }
    }
}

class WearCommand final : public SceneCommand {
public:
    WearCommand(std::string object, std::string description) : object_(std::move(object)), description_(std::move(description)) {}

    // Takes the current look out of the scene.
    void take(Version& v) const {
        SceneData& scene = g_ctx->scene;
        const auto it = records.find(object_);
        v.record = it == records.end() ? nullptr : it->second;
        records.erase(object_);
        ++recordsRevision;
        if (const auto mesh = meshNamed(object_); mesh && !v.geometry) v.geometry = std::make_shared<DNA::GeometryDetail>(*mesh->geometry);
        if (!v.record) return;
        for (const Slot& s : v.record->slots) {
            if (s.wornId == s.originalId) continue;
            PaintState p;
            if (const PrincipledBSDF* m = surface(s.wornId)) p.material = std::make_shared<PrincipledBSDF>(*m);
            const std::string key = paintKey(object_, s.wornId);
            if (auto t = scene.mesh_paint_texture_sets.extract(key)) p.textures = std::move(t.mapped());
            if (auto l = scene.mesh_paint_layer_stacks.extract(key)) p.layers = std::move(l.mapped());
            v.paint[s.wornId] = std::move(p);
        }
    }
    void put(Version& v, Version& from) const {
        SceneData& scene = g_ctx->scene;
        shape(v.geometry);
        if (v.record) records[object_] = v.record;
        ++recordsRevision;
        const bool dropped = v.record && v.paint.empty();
        for (auto& [id, p] : v.paint) {
            const std::string key = paintKey(object_, id);
            if (p.textures.initialized) scene.mesh_paint_texture_sets[key] = std::move(p.textures);
            if (!p.layers.empty()) scene.mesh_paint_layer_stacks[key] = std::move(p.layers);
            if (PrincipledBSDF* m = surface(id); m && p.material) {
                copyMaterial(*m, *p.material);
                // Its canvases may have changed places with another look since.
                if (const auto set = scene.mesh_paint_texture_sets.find(key); set != scene.mesh_paint_texture_sets.end())
                    for (size_t c = 0; c < Paint::kPaintChannelCount; ++c)
                        if (const auto texture = set->second.getTexture(Paint::PaintChannel(c))) imageOf(*m, Paint::PaintChannel(c)) = texture;
            }
        }
        v.paint.clear();
        if (dropped)
            if (const Result r = rebuildPaint(object_, *v.record); !r.ok) SCENE_LOG_ERROR("[Wear] The paint of " + object_ + " could not be made again: " + r.error);
        keepImages(object_, from);
        refresh(v.record ? v.record->slots : std::vector<Slot>{});
    }
    void shape(const Geometry& g) const {
        const auto mesh = meshNamed(object_);
        if (!mesh || !g) return;
        // Only the paint changes: a new shape would make the ray tracer rebuild the whole scene.
        if (mesh->geometry && hashOf(*mesh->geometry) == hashOf(*g)) return;
        // Copies of an object share one mesh buffer; only this one changes.
        for (const auto& object : g_ctx->scene.world.objects)
            if (object && object != mesh && object->isTriangleMesh() && static_cast<TriangleMesh&>(*object).geometry == mesh->geometry) {
                mesh->geometry = std::make_shared<DNA::GeometryDetail>(*mesh->geometry);
                break;
            }
        FlatMeshGeometryCommand(object_, nullptr, g, description_).execute(*g_ctx);
        g_ctx->scene.base_mesh_cache.erase(object_); // the modeling cage belongs to the old shape
    }
    // Sends only the worn materials; `fresh` ones are not in the material table yet and need all of it.
    static void refresh(const std::vector<Slot>& slots, bool fresh = false) {
        if (fresh) g_ctx->renderer.updateBackendMaterials(g_ctx->scene);
        // A refused single update sends every material to one of the two views and marks all pixels
        // as sent, so the materials after it have to be marked again for the other view.
        std::vector<std::pair<uint16_t, std::shared_ptr<Texture>>> pending;
        for (const Slot& s : slots)
            if (PrincipledBSDF* m = surface(s.wornId); m && s.wornId != s.originalId)
                for (size_t c = 0; c < Paint::kPaintChannelCount; ++c)
                    if (const auto& t = imageOf(*m, Paint::PaintChannel(c)); t && t->vulkan_dirty) pending.emplace_back(s.wornId, t);
        for (const Slot& s : slots) {
            if (fresh || s.wornId == s.originalId) continue;
            for (const auto& [id, t] : pending)
                if (id == s.wornId && !t->vulkan_dirty) t->markVulkanUploadPending();
            g_ctx->renderer.updateBackendMaterial(g_ctx->scene, s.wornId);
        }
        g_ctx->renderer.resetCPUAccumulation();
        g_ctx->start_render = true;
    }

    void execute(UIContext&) override { change(*before, *after); }
    void undo(UIContext&) override { change(*after, *before); }
    void change(Version& from, Version& to) {
        take(from);
        put(to, from);
        limit(to.record ? &to : nullptr);
        remember(from);
    }
    Type getType() const override { return Type::Heavy; }
    std::string getDescription() const override { return description_; }
    bool isHeavyGeometry() const override { return true; }
    size_t getTriangleCount() const override { return ((before->geometry ? before->geometry->indices.size() : 0) + (after->geometry ? after->geometry->indices.size() : 0)) / 3; }

    // Old looks hold a lot of pixels. Past the budget the oldest forget theirs; undo paints them
    // again from the settings. Looks with somebody's own painting are never forgotten.
    void remember(const std::shared_ptr<Version>& v) { history().push_back(v), limit(nullptr); }
    void remember(Version& v) { remember(&v == before.get() ? before : after); }

    std::shared_ptr<Version> before = std::make_shared<Version>(), after = std::make_shared<Version>();

private:
    static std::deque<std::weak_ptr<Version>>& history() {
        static std::deque<std::weak_ptr<Version>> list;
        return list;
    }
    static bool handmade(const Version& v) {
        for (const Slot& s : v.record->slots)
            if (const auto it = v.paint.find(s.wornId); it != v.paint.end()) {
                if (!it->second.layers.empty() && paintHash(it->second.layers) != s.paint) return true;
                for (int i = 1; i < it->second.layers.layerCount(); ++i)
                    if (!ours(*it->second.layers.layerAt(i))) return true;
            }
        return false;
    }
    static void limit(const Version* skip) {
        constexpr size_t kBudget = size_t(768) << 20;
        auto& list = history();
        std::erase_if(list, [&](const std::weak_ptr<Version>& w) { return w.expired() || w.lock().get() == skip; });
        size_t total = 0;
        for (auto it = list.rbegin(); it != list.rend(); ++it)
            if (const auto v = it->lock(); v && v->record && !v->paint.empty()) {
                total += v->bytes();
                if (total > kBudget && !handmade(*v)) v->paint.clear();
            }
    }

    std::string object_, description_;
};

// ---- Mesh conversion --------------------------------------------------------------------------

struct Linear {
    double m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    bool identity = true, mirrored = false;
};

Linear linearOf(const TriangleMesh& mesh) {
    Linear out;
    if (!mesh.transform) return out;
    const Matrix4x4& t = mesh.transform->getFinal();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            out.m[i][j] = t.m[i][j];
            out.identity &= std::fabs(out.m[i][j] - (i == j)) < 1e-7;
        }
    return out;
}

double determinant(const double (&m)[3][3]) {
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}
void cofactors(const double (&r)[3][3], double (&c)[3][3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const int a = (i + 1) % 3, b = (i + 2) % 3, p = (j + 1) % 3, q = (j + 2) % 3;
            c[i][j] = r[a][p] * r[b][q] - r[a][q] * r[b][p];
        }
}
void transform(std::vector<float>& v, const double (&m)[3][3], double scale, bool normalize) {
    for (size_t i = 0; i + 2 < v.size(); i += 3) {
        double r[3];
        for (int k = 0; k < 3; ++k) r[k] = (m[k][0] * v[i] + m[k][1] * v[i + 1] + m[k][2] * v[i + 2]) * scale;
        const double l = normalize ? std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) : 1;
        for (int k = 0; k < 3; ++k) v[i + k] = float(l > 0 ? r[k] / l : r[k]);
    }
}
void turnFaces(Wear::Mesh& m) {
    for (size_t t = 0; t + 2 < m.indices.size(); t += 3) std::swap(m.indices[t + 1], m.indices[t + 2]);
}
// To metres with +y up, and back.
bool toWorld(Wear::Mesh& m, const Linear& l) {
    if (l.identity) return true;
    const double det = determinant(l.m);
    if (!std::isfinite(det) || det == 0) return false;
    double c[3][3];
    cofactors(l.m, c);
    transform(m.positions, l.m, 1, false);
    transform(m.normals, c, det < 0 ? -1 : 1, true);
    if (det < 0) turnFaces(m);
    return true;
}
void toLocal(Wear::Mesh& m, const Linear& l) {
    if (l.identity) return;
    const double det = determinant(l.m);
    double c[3][3], inverse[3][3], turned[3][3];
    cofactors(l.m, c);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) inverse[i][j] = c[j][i] / det, turned[i][j] = l.m[j][i];
    transform(m.positions, inverse, 1, false);
    transform(m.normals, turned, 1, true);
    if (det < 0) turnFaces(m);
}

bool readMesh(const DNA::GeometryDetail& g, Wear::Mesh& out) {
    const size_t n = g.get_vertex_count();
    const Vec3* p = g.get_attribute_data<Vec3>("P_orig");
    const Vec3* normal = g.get_attribute_data<Vec3>("N_orig");
    const Vec2* uv = g.get_attribute_data<Vec2>("uv");
    const uint16_t* id = g.get_attribute_data<uint16_t>("materialID");
    if (!p || !normal || !n) return false;
    for (size_t i = 0; i < n; ++i) {
        out.positions.insert(out.positions.end(), {p[i].x, p[i].y, p[i].z});
        out.normals.insert(out.normals.end(), {normal[i].x, normal[i].y, normal[i].z});
        out.uvs.push_back(uv ? uv[i].u : 0.0f);
        out.uvs.push_back(uv ? uv[i].v : 0.0f);
        out.materials.push_back(id ? id[i] : uint16_t(0));
    }
    out.indices.assign(g.indices.begin(), g.indices.end());
    return true;
}

Geometry writeMesh(const Wear::Mesh& m) {
    auto g = std::make_shared<DNA::GeometryDetail>();
    for (const char* name : {"P", "N", "P_orig", "N_orig"}) g->add_attribute<Vec3>(name);
    g->add_attribute<Vec2>("uv");
    g->add_attribute<uint16_t>("materialID");
    const size_t n = m.materials.size();
    g->resize_vertices(n);
    Vec3* p = g->get_attribute_data_mut<Vec3>("P");
    Vec3* pn = g->get_attribute_data_mut<Vec3>("N");
    Vec3* po = g->get_attribute_data_mut<Vec3>("P_orig");
    Vec3* no = g->get_attribute_data_mut<Vec3>("N_orig");
    Vec2* uv = g->get_attribute_data_mut<Vec2>("uv");
    uint16_t* id = g->get_attribute_data_mut<uint16_t>("materialID");
    if (!p || !pn || !po || !no || !uv || !id) return nullptr;
    for (size_t i = 0; i < n; ++i) {
        p[i] = po[i] = Vec3(m.positions[3 * i], m.positions[3 * i + 1], m.positions[3 * i + 2]);
        pn[i] = no[i] = Vec3(m.normals[3 * i], m.normals[3 * i + 1], m.normals[3 * i + 2]);
        uv[i] = Vec2(m.uvs[2 * i], m.uvs[2 * i + 1]);
        id[i] = m.materials[i];
    }
    g->indices.assign(m.indices.begin(), m.indices.end());
    return g;
}

// ---- Settings ---------------------------------------------------------------------------------

struct Field { const char* name; float Wear::Settings::*value; float low, high; };
constexpr Field kFields[] = {
    {"amount", &Wear::Settings::amount, 0, 1},       {"edges", &Wear::Settings::edges, 0, 2}, {"scratches", &Wear::Settings::scratches, 0, 2},
    {"rust", &Wear::Settings::rust, 0, 2},           {"dirt", &Wear::Settings::dirt, 0, 2},   {"dust", &Wear::Settings::dust, 0, 2},
    {"stains", &Wear::Settings::stains, 0, 2},       {"chips", &Wear::Settings::chips, 0, 2}, {"dents", &Wear::Settings::dents, 0, 2},
    {"relief", &Wear::Settings::relief, 0, 2},       {"size", &Wear::Settings::size, 0.2f, 5},
};

std::string number(float v) {
    char text[32];
    const auto end = std::to_chars(text, text + sizeof text, v);
    return {text, end.ptr};
}

Result invalid(json& out, const char* field, const std::string& expected) {
    out = {{"field", field}};
    return Result::fail(std::string(field) + ": expected " + expected);
}

Result readSettings(const json& request, Wear::Settings& s, int& resolution, json& out) {
    const auto given = [&](const char* key) { return request.contains(key) && !request[key].is_null(); };
    if (given("preset")) {
        if (!request["preset"].is_string() || !Wear::knownPreset(request["preset"].get<std::string>())) {
            std::string all = "auto";
            for (const std::string& p : Wear::presets()) all += ", " + p;
            return invalid(out, "preset", all);
        }
        s.preset = request["preset"].get<std::string>();
    }
    for (const Field& f : kFields)
        if (given(f.name)) {
            const double v = request[f.name].is_number() ? request[f.name].get<double>() : NAN;
            if (!(v >= f.low - 1e-6 && v <= f.high + 1e-6)) return invalid(out, f.name, "a number from " + number(f.low) + " to " + number(f.high));
            s.*f.value = std::clamp(float(v), f.low, f.high);
        }
    if (given("seed")) {
        const double v = request["seed"].is_number() ? request["seed"].get<double>() : -1;
        if (!(v >= 0 && v <= 4294967295.0)) return invalid(out, "seed", "a whole number from 0");
        s.seed = uint32_t(v);
    }
    if (given("resolution")) {
        const double v = request["resolution"].is_number() ? request["resolution"].get<double>() : -1;
        if (v != 0 && !(v >= 128 && v <= 4096)) return invalid(out, "resolution", "0 to choose it by size, or 128 to 4096 pixels");
        resolution = int(v);
    }
    if (given("separate_layers")) {
        if (!request["separate_layers"].is_boolean()) return invalid(out, "separate_layers", "true or false");
        s.separate = request["separate_layers"].get<bool>();
    }
    if (given("overwrite") && !request["overwrite"].is_boolean()) return invalid(out, "overwrite", "true or false");
    return Result::success();
}

json settingsJson(const Wear::Settings& s, int resolution) {
    json out = {{"preset", s.preset}, {"seed", s.seed}, {"resolution", resolution}, {"separate_layers", s.separate}};
    // Two decimals are plenty to read, and 0.55 does not come out as 0.550000011920929.
    for (const Field& f : kFields) out[f.name] = std::round(double(s.*f.value) * 1000) / 1000;
    return out;
}

} // namespace

struct WearJob {
    struct Part {
        Slot slot;
        Wear::Look look;
        std::string preset;
        bool paint = true;
        int least = 0; // an existing texture must not lose detail
        std::vector<Wear::Layer> layers;
        // The original material when the job started. Canvases somebody may paint on are copied.
        std::shared_ptr<PrincipledBSDF> source;
        std::array<std::shared_ptr<Texture>, Wear::ChannelCount> images;
        std::array<bool, Wear::ChannelCount> copied{}; // made from an image, not from the material's numbers
        bool built = false;                            // `textures` and `stack` are complete and only need a place in the scene
        Paint::PaintTextureSet textures;
        Paint::PaintLayerStack stack;
    };
    std::string object;
    Record record; // settings, base, slots
    uint64_t found = 0; // hash of the mesh in the scene when the job started
    Geometry source;    // new base; equal to record.base
    Linear world;
    bool keepUvs = false, overwrite = false, changed = false, ready = false;
    std::vector<Part> parts;
    Geometry geometry;
    std::vector<std::string> warnings;
    double milliseconds = 0;
    std::thread::id mainThread = std::this_thread::get_id(); // jobs are made there
    double rayMilliseconds = 0, paintMilliseconds = 0;
    bool raysOnGpu = false, atlasReused = false, raysReused = false;
};

namespace {

constexpr Paint::PaintChannel kPaintChannels[Wear::ChannelCount] = {Paint::PaintChannel::BaseColor, Paint::PaintChannel::Normal, Paint::PaintChannel::Roughness,
                                                                    Paint::PaintChannel::Metallic};

bool hasTexture(const PrincipledBSDF& m) {
    for (const MaterialProperty* p : {&m.albedoProperty, &m.normalProperty, &m.roughnessProperty, &m.metallicProperty, &m.emissionProperty,
                                      &m.heightProperty, &m.transmissionProperty, &m.opacityProperty, &m.specularProperty})
        if (p->texture) return true;
    return false;
}

// What the textures of a material show on the object. glTF keeps the metallic factor at 1 and the
// truth in the texture, so the numbers alone would call every wooden chair metal.
void readTextures(const PrincipledBSDF& m, const DNA::GeometryDetail& g, uint16_t material, Wear::Look& look) {
    const auto usable = [](const std::shared_ptr<Texture>& t) { return t && t->is_loaded() && t->width > 0 && t->height > 0 && (!t->pixels.empty() || !t->float_pixels.empty()); };
    const auto &color = m.albedoProperty.texture, &rough = m.roughnessProperty.texture, &metal = m.metallicProperty.texture;
    const Vec3* p = g.get_attribute_data<Vec3>("P_orig");
    const Vec2* uv = g.get_attribute_data<Vec2>("uv");
    const uint16_t* id = g.get_attribute_data<uint16_t>("materialID");
    if (!p || !uv || !(usable(color) || usable(rough) || usable(metal))) return;
    double total = 0, sum[5] = {};
    for (size_t t = 0; t + 2 < g.indices.size(); t += 3) {
        const uint32_t a = g.indices[t], b = g.indices[t + 1], c = g.indices[t + 2];
        if ((id ? id[a] : 0) != material) continue;
        const Vec3 normal = Vec3::cross(p[b] - p[a], p[c] - p[a]);
        const double area = std::sqrt(double(normal.x) * normal.x + double(normal.y) * normal.y + double(normal.z) * normal.z);
        const float u = (uv[a].u + uv[b].u + uv[c].u) / 3, v = (uv[a].v + uv[b].v + uv[c].v) / 3;
        if (!std::isfinite(area) || !std::isfinite(u) || !std::isfinite(v)) continue;
        total += area;
        if (usable(color)) {
            const Vec3 s = color->get_color(u, v);
            sum[0] += s.x * area, sum[1] += s.y * area, sum[2] += s.z * area;
        }
        if (usable(rough)) sum[3] += rough->get_color(u, v).y * area; // green and blue, as glTF packs them
        if (usable(metal)) sum[4] += metal->get_color(u, v).z * area;
    }
    if (total <= 0) return;
    look.textured = true;
    if (usable(color))
        for (int k = 0; k < 3; ++k) look.color[k] = float(sum[k] / total);
    if (usable(rough)) look.roughness = float(sum[3] / total);
    if (usable(metal)) look.metallic = float(sum[4] / total);
}

// Slots, looks and limits of `job.record.base`.
Result describe(WearJob& job, const Record* previous) {
    const DNA::GeometryDetail& g = *job.record.base;
    const uint16_t* id = g.get_attribute_data<uint16_t>("materialID");
    std::vector<uint16_t> ids;
    std::vector<bool> seen(65536, false);
    for (const uint32_t i : g.indices) {
        const uint16_t m = id ? id[i] : uint16_t(0);
        if (!seen[m]) seen[m] = true, ids.push_back(m);
    }
    if (ids.size() > 32) return Result::fail("\"" + job.object + "\" has more than 32 materials");
    auto& manager = MaterialManager::getInstance();
    job.record.slots.clear();
    for (const uint16_t m : ids) {
        WearJob::Part part;
        part.slot.originalId = part.slot.wornId = m;
        part.slot.original = manager.getMaterialName(m);
        if (previous)
            for (const Slot& s : previous->slots)
                if (s.originalId == m && s.wornId != m && surface(s.wornId)) part.slot.wornId = s.wornId, part.slot.worn = s.worn;
        const PrincipledBSDF* surfaceOf = surface(m);
        if (!surfaceOf) {
            part.paint = false;
            job.warnings.push_back("\"" + part.slot.original + "\" is not a surface material; its paint did not change");
        } else if (surfaceOf->proceduralProgram && surfaceOf->proceduralProgram->active) {
            part.paint = false;
            job.warnings.push_back("\"" + part.slot.original + "\" is drawn by a material graph, which would hide the paint; bake it to textures to wear it");
        } else {
            const Vec3 c = surfaceOf->albedoProperty.color;
            part.look = {{float(c.x), float(c.y), float(c.z)}, surfaceOf->getScalarRoughness(), surfaceOf->getScalarMetallic(), surfaceOf->transmission, part.slot.original};
            if (hasTexture(*surfaceOf)) {
                job.keepUvs = true;
                readTextures(*surfaceOf, g, m, part.look);
                // Eight or so 4K canvases are a gigabyte for one object; whoever needs that asks for it.
                if (const auto& t = surfaceOf->albedoProperty.texture) part.least = std::min(2048, std::max(t->width, t->height));
            }
        }
        if (part.paint) {
            part.source = std::make_shared<PrincipledBSDF>(*surfaceOf);
            for (int c = 0; c < Wear::ChannelCount; ++c) {
                part.images[c] = Paint::paintSourceTexture(*part.source, kPaintChannels[c]);
                if (const auto from = part.images[c]; from && Paint::isPaintCanvas(*from)) {
                    auto copy = std::make_shared<Texture>(from->name, 0, 0, from->type);
                    copy->width = from->width, copy->height = from->height;
                    copy->pixels = from->pixels;
                    copy->has_alpha = from->has_alpha, copy->is_gray_scale = from->is_gray_scale, copy->m_is_loaded = from->m_is_loaded;
                    part.images[c] = std::move(copy);
                }
            }
        }
        part.preset = job.record.settings.preset == "auto" ? Wear::presetFor(part.look) : job.record.settings.preset;
        job.parts.push_back(std::move(part));
    }
    if (std::none_of(job.parts.begin(), job.parts.end(), [](const auto& p) { return p.paint; }))
        return Result::fail("\"" + job.object + "\" cannot be worn: " + (job.warnings.empty() ? "it has no surface material" : job.warnings[0]));
    return Result::success();
}

Result clean(const std::string& object, std::shared_ptr<TriangleMesh>& mesh) {
    if (!g_ctx || !g_history) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (object.empty()) return Result::fail("object: an object name is required");
    if (const std::string problem = meshBooleanTargetProblem(object); !problem.empty()) return Result::fail("\"" + object + "\" " + problem);
    if (ui.active_mesh_edit_object_name == object) ui.resetMeshEditState(*g_ctx); // leaving edit mode can write the mesh
    mesh = meshNamed(object);
    return mesh ? Result::success() : Result::fail("no object named \"" + object + "\"");
}

// Finds the record to continue from, and refuses when that would lose work.
Result current(const TriangleMesh& mesh, bool overwrite, RecordPtr& record, bool& own) {
    record = recordOf(mesh, &own);
    if (record) return Result::success();
    const auto it = records.find(mesh.nodeName);
    if (it == records.end() || !usesWornMaterials(*it->second, *mesh.geometry)) return Result::success();
    if (!overwrite)
        return Result::fail("\"" + mesh.nodeName + "\" was edited after it was worn; pass overwrite=true to start again from the shape before the wear");
    record = it->second, own = true;
    return Result::success();
}

json report(const Record& r, const std::string& object) {
    json materials = json::array();
    for (const Slot& s : r.slots) {
        json row = {{"material", s.original}, {"worn", s.wornId != s.originalId}};
        if (s.wornId != s.originalId) row["worn_material"] = s.worn, row["material_id"] = s.wornId, row["resolution"] = s.resolution;
        materials.push_back(std::move(row));
    }
    return {{"object", object}, {"triangles", r.indices / 3}, {"chips", r.chips}, {"dents", r.dents}, {"materials", std::move(materials)}};
}

Paint::PaintLayerStack::PaintUVParams uvOf(const PrincipledBSDF& m) {
    Paint::PaintLayerStack::PaintUVParams uv;
    const auto& t = m.textureTransform;
    uv.scale_x = t.scale.u, uv.scale_y = t.scale.v;
    uv.offset_x = t.translation.u, uv.offset_y = t.translation.v;
    uv.tiling_x = t.tilingFactor.u, uv.tiling_y = t.tilingFactor.v;
    uv.rotation_degrees = t.rotation_degrees;
    uv.wrap_mode = static_cast<int>(t.wrapMode);
    return uv;
}

// Turns the computed layers into canvases, a layer stack and the flat textures the renderer reads.
// Any thread: this is a second of work at 2K, and used to stop the window for as long.
void buildPaint(WearJob::Part& part) {
    static_assert(sizeof(CompactVec4) == 4);
    const int size = part.slot.resolution;
    std::array<Paint::PaintCanvas, Wear::ChannelCount> canvases;
    std::array<bool, Wear::ChannelCount> used{};
    for (int c = 0; c < Wear::ChannelCount; ++c)
        used[c] = std::any_of(part.layers.begin(), part.layers.end(), [&](const Wear::Layer& l) { return !l.pixels[c].empty(); });
#pragma omp parallel for schedule(dynamic, 1)
    for (int c = 0; c < Wear::ChannelCount; ++c)
        if (used[c]) canvases[c] = Paint::makePaintCanvas(part.source.get(), part.images[c], kPaintChannels[c], "generated/wear.png", size);
    part.textures = {};
    part.stack = {};
    part.textures.resolution = size;
    for (int c = 0; c < Wear::ChannelCount; ++c)
        if (used[c]) {
            part.textures.getTextureRef(kPaintChannels[c]) = canvases[c].texture;
            part.copied[c] = canvases[c].source != nullptr;
            part.textures.setSourceInfo(kPaintChannels[c], canvases[c].seeded, canvases[c].source ? canvases[c].source->name : "");
            part.textures.initialized = true;
        }
    if (!part.textures.initialized) return;
    Paint::PaintLayerStack& stack = part.stack;
    stack.baked_uv_params = uvOf(*part.source);
    stack.has_baked_uv_params = true;
    stack.seedFromTextureSet(part.textures, stack.baked_uv_params);
    for (Wear::Layer& l : part.layers) {
        Paint::PaintLayerData* layer = stack.layerAt(stack.addLayer(l.name));
        for (int c = 0; c < Wear::ChannelCount; ++c)
            if (!l.pixels[c].empty()) {
                auto& to = layer->channel_pixels[size_t(kPaintChannels[c])];
                const auto* from = reinterpret_cast<const CompactVec4*>(l.pixels[c].data());
                to.assign(from, from + l.pixels[c].size());
                // The relief lies on the material's own normal map instead of replacing it.
                if (const auto& own = stack.layerAt(0)->getPixels(kPaintChannels[c]); c == Wear::Normal && own.size() == to.size()) {
#pragma omp parallel for schedule(static)
                    for (int i = 0; i < int(to.size()); ++i) {
                        if (!to[i].a) continue;
                        const auto open = [](uint8_t v) { return v / 127.5f - 1.0f; };
                        const float x = open(to[i].r) + open(own[i].r), y = open(to[i].g) + open(own[i].g), z = std::max(0.01f, open(to[i].b) * open(own[i].b));
                        const float l2 = 127.5f / std::sqrt(x * x + y * y + z * z);
                        to[i] = CompactVec4(uint8_t(x * l2 + 128.0f), uint8_t(y * l2 + 128.0f), uint8_t(std::min(255.0f, z * l2 + 128.0f)), 255);
                    }
                }
                l.pixels[c] = {};
            }
    }
    part.slot.paint = paintHash(stack);
    for (int c = 0; c < Wear::ChannelCount; ++c)
        if (used[c]) {
            std::vector<CompactVec4> flat;
            stack.compositeChannel(kPaintChannels[c], flat, size, size);
            canvases[c].texture->pixels = std::move(flat);
        }
    part.layers.clear();
    part.built = true;
}

// Whether the material still looks as it did when the job started.
bool sameSource(const WearJob::Part& part) {
    const PrincipledBSDF* now = surface(part.slot.originalId);
    if (!now || !part.source) return false;
    const PrincipledBSDF& then = *part.source;
    for (const auto channel : kPaintChannels)
        if (Paint::paintSourceTexture(*now, channel) != Paint::paintSourceTexture(then, channel)) return false;
    const auto same = [](const Vec3& a, const Vec3& b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
    const auto a = uvOf(*now), b = uvOf(then);
    return same(now->albedoProperty.color, then.albedoProperty.color) && same(now->roughnessProperty.color, then.roughnessProperty.color) &&
           now->getScalarMetallic() == then.getScalarMetallic() && a.scale_x == b.scale_x && a.scale_y == b.scale_y && a.offset_x == b.offset_x &&
           a.offset_y == b.offset_y && a.tiling_x == b.tiling_x && a.tiling_y == b.tiling_y && a.rotation_degrees == b.rotation_degrees && a.wrap_mode == b.wrap_mode;
}

// Gives the finished paint its place in the scene. The object already shows the new mesh.
Result paintSlot(const std::string& object, WearJob::Part& part) {
    PrincipledBSDF* worn = surface(part.slot.wornId);
    const PrincipledBSDF* original = surface(part.slot.originalId);
    const auto mesh = meshNamed(object);
    if (!worn || !original || !mesh) return Result::fail("a material of \"" + object + "\" is missing");
    copyMaterial(*worn, *original);
    std::shared_ptr<Triangle> triangle;
    const uint16_t* id = mesh->geometry->get_attribute_data<uint16_t>("materialID");
    for (size_t t = 0; id && t < mesh->num_triangles() && !triangle; ++t)
        if (id[mesh->geometry->indices[3 * t]] == part.slot.wornId) triangle = std::make_shared<Triangle>(mesh, uint32_t(t));
    if (!triangle || !part.built) return Result::success(); // everything of this material was chipped off
    Paint::MeshPaintAdapter adapter(&g_ctx->scene, triangle);
    if (!adapter.isValid()) return Result::fail("\"" + object + "\" cannot be painted");
    part.textures.target_node_name = object;
    part.textures.material_id = part.slot.wornId;
    for (int c = 0; c < Wear::ChannelCount; ++c)
        if (const auto texture = part.textures.getTexture(kPaintChannels[c])) {
            // The number keeps it apart from an earlier canvas that is gone but still on the graphics card.
            texture->name = Paint::paintCanvasName(object, part.slot.worn + "_" + std::to_string(texture->m_uid), kPaintChannels[c]);
            part.textures.setSourceTexture(kPaintChannels[c], part.copied[c] ? Paint::paintSourceTexture(*original, kPaintChannels[c]) : nullptr);
            texture->upload_to_gpu(); // marks it for the next material update
        }
    const std::string key = paintKey(object, part.slot.wornId);
    g_ctx->scene.mesh_paint_texture_sets[key] = std::move(part.textures);
    g_ctx->scene.mesh_paint_layer_stacks[key] = std::move(part.stack);
    part.built = false;
    adapter.bindTextureSetToMaterial();
    return Result::success();
}

// Layers somebody added on top, and how they left ours: hidden, faded or blended differently.
void keepHandwork(const std::string& object, const Version& before, const std::vector<Slot>& slots) {
    for (const Slot& s : slots) {
        const auto old = before.paint.find(s.wornId);
        const std::string key = paintKey(object, s.wornId);
        const auto now = g_ctx->scene.mesh_paint_layer_stacks.find(key);
        if (old == before.paint.end() || now == g_ctx->scene.mesh_paint_layer_stacks.end()) continue;
        bool changed = false; // flattening again takes long, and the paint arrived flattened
        for (int i = 1; i < old->second.layers.layerCount(); ++i) {
            const Paint::PaintLayerData& from = *old->second.layers.layerAt(i);
            if (ours(from)) {
                for (int k = 0; k < now->second.layerCount(); ++k)
                    if (auto* l = now->second.layerAt(k); l->meta.name == from.meta.name) {
                        changed |= l->meta.visible != from.meta.visible || l->meta.opacity != from.meta.opacity || l->meta.blend_mode != from.meta.blend_mode;
                        l->meta = from.meta;
                    }
                continue;
            }
            changed = true;
            Paint::PaintLayerData* to = now->second.layerAt(now->second.addLayer(from.meta.name));
            const uint32_t id = to->id;
            *to = from;
            to->id = id;
            to->resize(now->second.width(), now->second.height());
            for (size_t c = 0; c < Paint::kPaintChannelCount; ++c)
                if (from.hasPixels(Paint::PaintChannel(c)))
                    if (const auto set = g_ctx->scene.mesh_paint_texture_sets.find(key); set != g_ctx->scene.mesh_paint_texture_sets.end() && !set->second.getTexture(Paint::PaintChannel(c))) {
                        const auto mesh = meshNamed(object);
                        for (size_t t = 0; t < mesh->num_triangles(); ++t)
                            if (auto tri = std::make_shared<Triangle>(mesh, uint32_t(t)); tri->getMaterialID() == s.wornId) {
                                Paint::MeshPaintAdapter(&g_ctx->scene, tri).assignTextureToChannel(Paint::PaintChannel(c));
                                break;
                            }
                    }
        }
        if (auto set = g_ctx->scene.mesh_paint_texture_sets.find(key); changed && set != g_ctx->scene.mesh_paint_texture_sets.end()) now->second.flattenInto(set->second);
    }
}

Result rebuildPaint(const std::string& object, const Record& record) {
    const auto mesh = meshNamed(object);
    if (!mesh) return Result::fail("the object is gone");
    WearJob job;
    job.object = object;
    job.record = record;
    job.world = linearOf(*mesh);
    if (Result r = describe(job, &record); !r.ok) return r;
    if (Result r = wearCompute(job); !r.ok) return r;
    for (WearJob::Part& part : job.parts)
        if (part.paint && part.slot.wornId != part.slot.originalId)
            if (const Result r = paintSlot(object, part); !r.ok) return r;
    return Result::success();
}

Result start(const std::shared_ptr<TriangleMesh>& mesh, Wear::Settings settings, int resolution, Geometry base, const Record* previous, bool overwrite,
             std::shared_ptr<WearJob>& job) {
    job = std::make_shared<WearJob>();
    job->object = mesh->nodeName;
    job->overwrite = overwrite;
    job->record.settings = std::move(settings);
    job->record.resolution = resolution;
    job->record.base = std::move(base);
    job->found = hashOf(*mesh->geometry);
    job->world = linearOf(*mesh);
    return describe(*job, previous);
}

} // namespace

Result wearPrepare(const json& request, std::shared_ptr<WearJob>& job, json& out) {
    out = json::object();
    const std::string object = request.contains("object") && request["object"].is_string() ? request["object"].get<std::string>() : std::string();
    std::shared_ptr<TriangleMesh> mesh;
    if (const Result r = clean(object, mesh); !r.ok) return r;
    Wear::Settings settings;
    int resolution = 0;
    if (const Result r = readSettings(request, settings, resolution, out); !r.ok) return r;
    const bool overwrite = request.contains("overwrite") && request["overwrite"].is_boolean() && request["overwrite"].get<bool>();
    RecordPtr record;
    bool own = true;
    if (const Result r = current(*mesh, overwrite, record, own); !r.ok) return r;
    if (record) {
        settings = record->settings, resolution = record->resolution;
        (void)readSettings(request, settings, resolution, out);
        if (own && !overwrite && paintedByHand(object, *record) == Painted::Into)
            return Result::fail("\"" + object + "\" was painted by hand in its wear layers; pass overwrite=true to replace them");
    }
    // A copy of a worn object gets materials of its own, or both would change.
    return start(mesh, settings, resolution, record ? record->base : std::make_shared<DNA::GeometryDetail>(*mesh->geometry), own ? record.get() : nullptr, overwrite, job);
}

namespace {

// The rays on the graphics card. Main thread only: the renderer submits to the same queue without a lock.
bool traceOnGpu(Wear::Rays& rays) {
    using namespace RayTrophiSim;
    if (!g_ctx || renderJobActive()) return false;
    ISimulationComputeBackend* gpu = acquireSharedMeshComputeBackend();
    if (!gpu || gpu->type() != ComputeBackendType::VulkanCompute) return false;
    std::lock_guard<std::recursive_mutex> lock(sharedMeshComputeMutex());
    const size_t points = rays.count(), sizes[4] = {rays.nodes.size() * 4, rays.triangles.size() * 4, rays.points.size() * 4, points * 4};
    const void* data[3] = {rays.nodes.data(), rays.triangles.data(), rays.points.data()};
    const char* names[4] = {"WearNodes", "WearTriangles", "WearPoints", "WearOpenSky"};
    ComputeBufferHandle buffers[4];
    bool ok = sizes[0] && sizes[1];
    for (int i = 0; i < 4 && ok; ++i) {
        if (const size_t most = gpu->caps().max_storage_buffer_bytes; most && sizes[i] > most) ok = false;
        if (ok) buffers[i] = gpu->createBuffer({names[i], sizes[i], ComputeBufferUsage::Storage | ComputeBufferUsage::Upload | ComputeBufferUsage::Download | ComputeBufferUsage::ReadWrite});
        ok = ok && buffers[i].valid() && (i == 3 || gpu->uploadBuffer(buffers[i], data[i], sizes[i], 0));
    }
    // In pieces, each waited for: one long submission could trip the driver's time limit.
    constexpr uint32_t kPiece = 1u << 15;
    for (uint32_t first = 0; ok && first < points; first += kPiece) {
        struct { uint32_t first, count; float lift, limit; } push{first, std::min(kPiece, uint32_t(points) - first), rays.lift, rays.limit};
        ComputeDispatch d{};
        d.kernel = "wear_open_sky";
        d.buffers = buffers;
        d.buffer_count = 4;
        d.constants = &push;
        d.constants_size = sizeof(push);
        d.groups.groups_x = (push.count + 63) / 64;
        ok = gpu->dispatch(d);
        gpu->synchronize();
    }
    std::vector<float> open(points);
    ok = ok && gpu->downloadBuffer(buffers[3], open.data(), sizes[3], 0);
    gpu->synchronize();
    for (const ComputeBufferHandle& b : buffers)
        if (b.valid()) gpu->destroyBuffer(b);
    // A lost device reads back as zeros or worse; every real answer lies in 0..1 and some are above 0.
    float most = 0;
    for (float v : open) {
        if (!(v >= 0 && v <= 1.001f)) return false;
        most = std::max(most, v);
    }
    if (!ok || most <= 0) return false;
    rays.open = std::move(open);
    return true;
}

// From a worker the main loop is asked to do it. When it does not take the work soon (it is busy, or
// waits for this very worker while the program closes), the processor does it.
bool traceOnMainThread(const WearJob& job, Wear::Rays& rays) {
    if (std::this_thread::get_id() == job.mainThread) return traceOnGpu(rays);
    struct Ticket {
        std::mutex mutex;
        std::condition_variable changed;
        enum { Waiting, Taken, Done, Dropped } state = Waiting;
        bool ok = false;
    };
    const auto ticket = std::make_shared<Ticket>();
    enqueue([ticket, &rays](UIContext&) { // `rays` is only touched after Taken, and then the worker waits
        {
            std::lock_guard<std::mutex> lock(ticket->mutex);
            if (ticket->state == Ticket::Dropped) return;
            ticket->state = Ticket::Taken;
        }
        const bool ok = traceOnGpu(rays);
        std::lock_guard<std::mutex> lock(ticket->mutex);
        ticket->ok = ok;
        ticket->state = Ticket::Done;
        ticket->changed.notify_all();
    });
    std::unique_lock<std::mutex> lock(ticket->mutex);
    ticket->changed.wait_for(lock, std::chrono::seconds(2), [&] { return ticket->state == Ticket::Done; });
    if (ticket->state == Ticket::Waiting) {
        ticket->state = Ticket::Dropped;
        return false;
    }
    ticket->changed.wait(lock, [&] { return ticket->state == Ticket::Done; });
    return ticket->ok;
}

} // namespace

Result wearCompute(WearJob& job) {
    const auto begin = std::chrono::steady_clock::now();
    Wear::Mesh mesh;
    if (!job.record.base || !readMesh(*job.record.base, mesh)) return Result::fail("\"" + job.object + "\" has no source positions");
    if (!toWorld(mesh, job.world)) return Result::fail("\"" + job.object + "\" is scaled to zero");
    std::vector<std::pair<uint16_t, std::string>> presets;
    bool usable = true;
    for (const WearJob::Part& part : job.parts) {
        presets.emplace_back(part.slot.originalId, part.preset);
        if (!part.paint || Wear::uvsUsable(mesh, part.slot.originalId)) continue;
        usable = false;
        if (job.keepUvs)
            return Result::fail("\"" + part.slot.original + "\" repeats or overlaps its texture on the object, so wear cannot be painted in one place only. "
                                "Bake the textures to a unique atlas, or use an untextured material");
    }
    std::vector<uint8_t> fresh;
    Wear::DamageReport damaged;
    Wear::damage(mesh, fresh, job.record.settings, job.keepUvs, presets, damaged);
    for (std::string& w : damaged.warnings) job.warnings.push_back(std::move(w));
    job.changed = damaged.chips > 0 || damaged.dents > 0 || !usable;
    job.record.chips = damaged.chips;
    job.record.dents = damaged.dents;
    if (damaged.chips > 0 || !usable) {
        const uint64_t key = hashOf(mesh, fresh);
        if (const auto known = atlases.find(key)) {
            mesh = known->mesh;
            fresh = known->fresh;
            job.atlasReused = true;
        } else {
            std::string error;
            if (!Wear::unwrap(mesh, fresh, error)) return Result::fail("the texture atlas could not be made: " + error);
            atlases.add(key, {mesh, fresh}, mesh.materials.size() * 35 + mesh.indices.size() * 4);
        }
    }
    const uint64_t shape = hashOf(mesh, {});
    const Wear::Painter painter(mesh, fresh, job.record.settings);
    for (WearJob::Part& part : job.parts) {
        if (!part.paint) continue;
        int size = job.record.resolution;
        if (!size) {
            // Fine enough for about four texels across a worn border.
            size = 256;
            while (size < 1024 && std::sqrt(Wear::materialArea(mesh, part.slot.originalId) / 0.6) / size > painter.detail() / 3) size *= 2;
            size = std::max(size, part.least);
        }
        part.slot.resolution = size;
        const auto canvas = painter.begin(part.slot.originalId, part.look, size);
        if (painter.rays(*canvas).count()) {
            const auto from = std::chrono::steady_clock::now();
            Wear::Rays& rays = painter.rays(*canvas);
            const int place[2] = {part.slot.originalId, size};
            const uint64_t key = mix(shape, place, sizeof place);
            if (const auto known = skies.find(key); known && known->size() == rays.count()) {
                rays.open = *known;
                job.raysReused = true;
            } else {
                // Small ones are done before the main loop comes round.
                const bool gpu = rays.count() > 20000 && traceOnMainThread(job, rays);
                if (!gpu) painter.trace(*canvas);
                job.raysOnGpu |= gpu;
                skies.add(key, rays.open, rays.open.size() * sizeof(float));
            }
            job.rayMilliseconds += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        }
        part.layers = painter.finish(*canvas);
        const auto from = std::chrono::steady_clock::now();
        buildPaint(part);
        job.paintMilliseconds += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
    }
    toLocal(mesh, job.world);
    job.geometry = job.changed ? writeMesh(mesh) : std::make_shared<DNA::GeometryDetail>(*job.record.base);
    if (!job.geometry) return Result::fail("the mesh buffers could not be created");
    job.ready = true;
    job.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return Result::success();
}

Result wearCommit(WearJob& job, json& out) {
    const auto begin = std::chrono::steady_clock::now();
    auto last = begin;
    json steps = json::object(); // the window stands still for the sum of these
    const auto step = [&](const char* name) {
        const auto now = std::chrono::steady_clock::now();
        steps[name] = std::round(std::chrono::duration<double, std::milli>(now - last).count());
        last = now;
    };
    out = json::object();
    if (!job.ready) return Result::fail("nothing was computed");
    std::shared_ptr<TriangleMesh> mesh;
    if (const Result r = clean(job.object, mesh); !r.ok) return r;
    if (hashOf(*mesh->geometry) != job.found) return Result::fail("\"" + job.object + "\" changed while its wear was being made; try again");

    for (const WearJob::Part& part : job.parts)
        if (part.paint && !sameSource(part)) return Result::fail("the material \"" + part.slot.original + "\" changed while the wear was being made; try again");

    // Everything that can fail is done before the scene changes.
    for (WearJob::Part& part : job.parts) {
        if (!part.paint || part.slot.wornId != part.slot.originalId) continue;
        const PrincipledBSDF* original = surface(part.slot.originalId);
        if (!original) return Result::fail("a material of \"" + job.object + "\" is missing");
        auto copy = std::make_shared<PrincipledBSDF>(*original);
        copy->gpuMaterial.reset();
        const std::string& from = part.slot.original;
        const uint16_t id = MaterialManager::getInstance().addUniqueMaterial((from.rfind(job.object, 0) == 0 ? from : job.object + "_" + from) + "_worn", copy);
        if (id == MaterialManager::INVALID_MATERIAL_ID) return Result::fail("material registry is full");
        part.slot.wornId = id;
        part.slot.worn = MaterialManager::getInstance().getMaterialName(id);
    }
    if (uint16_t* id = job.geometry->get_attribute_data_mut<uint16_t>("materialID"))
        for (size_t i = 0; i < job.geometry->get_vertex_count(); ++i)
            for (const WearJob::Part& part : job.parts)
                if (id[i] == part.slot.originalId) {
                    id[i] = part.slot.wornId;
                    break;
                }
    TriangleMesh candidate;
    candidate.nodeName = job.object;
    candidate.transform = mesh->transform ? mesh->transform : std::make_shared<Transform>();
    candidate.geometry = job.geometry;
    GeometryNodesV2::rebakeFromOrig(candidate); // also when only the paint changes: the object may have moved
    if (job.changed) {
        const auto validation = MeshEdit::validateFlatMesh(candidate);
        if (!validation.valid)
            return Result::fail("the worn mesh failed validation: " + std::to_string(validation.degenerate_triangles) + " degenerate triangles, " +
                                std::to_string(validation.non_finite_vertices + validation.non_finite_normals) + " non-finite vertices");
        std::string lost;
        for (const std::string& name : job.record.base->listCustomAttributeNames()) lost += (lost.empty() ? "" : ", ") + name;
        if (!lost.empty()) job.warnings.push_back("per-vertex data was dropped from the worn mesh: " + lost);
    }
    job.record.result = hashOf(*job.geometry);
    job.record.vertices = job.geometry->get_vertex_count();
    job.record.indices = job.geometry->indices.size();

    // Own layers stay only where they still lie on the same texels.
    Painted painted = Painted::No;
    if (const auto it = records.find(job.object); it != records.end()) painted = paintedByHand(job.object, *it->second);
    const bool samePlace = job.record.result == job.found;
    if (painted != Painted::No && !job.overwrite && (painted == Painted::Into || !samePlace))
        return Result::fail("\"" + job.object + "\" has layers painted by hand, and the new shape would move them; pass overwrite=true to drop them, or keep chips, dents and seed as they are");

    step("check");
    auto command = std::make_unique<WearCommand>(job.object, "Wear " + job.object);
    command->take(*command->before);
    command->shape(job.geometry);
    step("shape");
    Result result = Result::success();
    for (WearJob::Part& part : job.parts) {
        if (result.ok && part.paint) result = paintSlot(job.object, part);
        job.record.slots.push_back(part.slot);
    }
    if (samePlace) keepHandwork(job.object, *command->before, job.record.slots);
    keepImages(job.object, *command->before);
    records[job.object] = std::make_shared<Record>(job.record);
    ++recordsRevision;
    step("paint");
    WearCommand::refresh(job.record.slots, std::any_of(job.record.slots.begin(), job.record.slots.end(), [&](const Slot& s) {
        return s.wornId != s.originalId && !command->before->paint.count(s.wornId);
    }));
    step("refresh");
    if (!result.ok) {
        command->undo(*g_ctx);
        return result;
    }
    command->remember(command->before);
    g_history->record(std::move(command));
    ProjectManager::getInstance().markModified();
    out = report(job.record, job.object);
    for (size_t i = 0; i < job.parts.size() && i < out["materials"].size(); ++i) out["materials"][i]["preset"] = job.parts[i].preset; // what "auto" chose
    if (!job.warnings.empty()) out["warnings"] = job.warnings;
    out["milliseconds"] = std::round(job.milliseconds);
    out["paint_milliseconds"] = std::round(job.paintMilliseconds);
    out["commit_steps"] = std::move(steps);
    out["commit_milliseconds"] = std::round(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
    out["rays"] = {{"device", job.raysOnGpu ? "gpu" : "cpu"}, {"milliseconds", std::round(job.rayMilliseconds)}};
    out["reused"] = {{"atlas", job.atlasReused}, {"rays", job.raysReused}}; // from an earlier wear of the same shape
    return Result::success();
}

Result wearGet(const std::string& object, json& out) {
    out = json::object();
    if (!g_ctx) return notBound();
    const auto mesh = object.empty() ? nullptr : meshNamed(object);
    if (!mesh || !mesh->geometry || g_ctx->scene.isEditorPendingDeleteObjectName(object)) return Result::fail("no mesh object named \"" + object + "\"");
    RecordPtr r = recordOf(*mesh);
    bool edited = false;
    if (!r)
        if (const auto it = records.find(object); it != records.end() && usesWornMaterials(*it->second, *mesh->geometry)) r = it->second, edited = true;
    if (!r) {
        out = {{"object", object}, {"worn", false}};
        return Result::success();
    }
    out = report(*r, object);
    out["worn"] = true;
    out["edited"] = edited;
    out["painted_by_hand"] = paintedByHand(object, *r) != Painted::No;
    out["settings"] = settingsJson(r->settings, r->resolution);
    out["triangles_before"] = r->base->indices.size() / 3;
    return Result::success();
}

uint64_t wearRevision() { return recordsRevision; }

int wearState(const std::string& object, json* settings) {
    if (!g_ctx || records.empty()) return 0;
    const auto mesh = meshNamed(object);
    if (!mesh || !mesh->geometry) return 0;
    RecordPtr r = recordOf(*mesh);
    const int state = r ? 1 : 2;
    if (!r) {
        const auto it = records.find(object);
        if (it == records.end() || !usesWornMaterials(*it->second, *mesh->geometry)) return 0;
        r = it->second;
    }
    if (settings) *settings = settingsJson(r->settings, r->resolution);
    return state;
}

Result wearClear(const std::string& object, bool overwrite, json& out) {
    out = json::object();
    std::shared_ptr<TriangleMesh> mesh;
    if (const Result r = clean(object, mesh); !r.ok) return r;
    RecordPtr record;
    bool own = true;
    if (const Result r = current(*mesh, overwrite, record, own); !r.ok) return r;
    if (!record) return Result::fail("\"" + object + "\" is not worn");
    if (own && !overwrite && paintedByHand(object, *record) != Painted::No)
        return Result::fail("\"" + object + "\" has layers painted by hand on its wear; pass overwrite=true to remove them too");
    auto command = std::make_unique<WearCommand>(object, "Remove Wear " + object);
    command->after->geometry = std::make_shared<DNA::GeometryDetail>(*record->base);
    TriangleMesh candidate; // the object may have been moved since
    candidate.nodeName = object;
    candidate.transform = mesh->transform ? mesh->transform : std::make_shared<Transform>();
    candidate.geometry = command->after->geometry;
    GeometryNodesV2::rebakeFromOrig(candidate);
    command->execute(*g_ctx);
    g_history->record(std::move(command));
    ProjectManager::getInstance().markModified();
    out = {{"object", object}, {"worn", false}, {"triangles", record->base->indices.size() / 3}};
    return Result::success();
}

Result wearPresets(json& out) {
    json limits = json::object();
    for (const Field& f : kFields) limits[f.name] = {f.low, f.high};
    out = {{"presets", Wear::presets()}, {"default", "auto"}, {"limits", std::move(limits)}, {"defaults", settingsJson({}, 0)}};
    return Result::success();
}

Geometry wearBase(const TriangleMesh& mesh) {
    const RecordPtr r = recordOf(mesh);
    return r ? r->base : nullptr;
}

std::string wearRebaseProblem(const std::string& object) {
    const auto it = records.find(object);
    if (!g_ctx || it == records.end() || paintedByHand(object, *it->second) == Painted::No) return {};
    return "\"" + object + "\" has layers painted by hand on its wear, and the new shape would move them; pass overwrite=true to drop them";
}

Result wearRebase(const std::string& object, Geometry base, bool overwrite, json& out) {
    std::shared_ptr<TriangleMesh> mesh;
    if (const Result r = clean(object, mesh); !r.ok) return r;
    bool own = true;
    const RecordPtr record = recordOf(*mesh, &own);
    if (!record) return Result::fail("\"" + object + "\" is not worn");
    std::shared_ptr<WearJob> job;
    if (const Result r = start(mesh, record->settings, record->resolution, std::move(base), own ? record.get() : nullptr, overwrite, job); !r.ok) return r;
    if (const Result r = wearCompute(*job); !r.ok) return r;
    return wearCommit(*job, out);
}

Result wearMask(const std::string& object, int material, const std::string& kind, uint32_t seed, int size, std::vector<uint8_t>& out) {
    if (!g_ctx) return notBound();
    const auto mesh = meshNamed(object);
    Wear::Mesh m;
    if (!mesh || !mesh->geometry || !readMesh(*mesh->geometry, m)) return Result::fail("\"" + object + "\" is not a flat mesh, so its edges cannot be read");
    if (!toWorld(m, linearOf(*mesh))) return Result::fail("\"" + object + "\" is scaled to zero");
    Wear::Settings s;
    s.preset = "painted_metal";
    s.amount = 0.6f;
    s.seed = seed;
    s.separate = true;
    s.scratches = s.rust = s.dust = s.stains = s.relief = 0;
    (kind == "dirt" ? s.edges : s.dirt) = 0;
    const std::vector<Wear::Layer> layers = Wear::Painter(m, {}, s).paint(uint16_t(material), {}, size);
    out.assign(size_t(size) * size, 0);
    for (const Wear::Layer& l : layers)
        if (l.name == std::string(Wear::kLayerPrefix) + (kind == "dirt" ? "Dirt" : "Edges"))
            for (size_t i = 0; i < out.size(); ++i) out[i] = l.pixels[Wear::BaseColor][i][3];
    return Result::success();
}

} // namespace rtapi

// ---- Project file -----------------------------------------------------------------------------

namespace WearScene {
namespace {

using json = nlohmann::json;
constexpr char kDigits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string encode(const void* data, size_t size) {
    const auto* p = static_cast<const unsigned char*>(data);
    std::string out;
    out.reserve((size + 2) / 3 * 4);
    for (size_t i = 0; i < size; i += 3) {
        const uint32_t v = uint32_t(p[i]) << 16 | (i + 1 < size ? uint32_t(p[i + 1]) << 8 : 0) | (i + 2 < size ? p[i + 2] : 0);
        for (int k = 0; k < 4; ++k) out += size_t(k) <= std::min<size_t>(3, size - i) ? kDigits[v >> (18 - 6 * k) & 63] : '=';
    }
    return out;
}

template <class T> bool decode(const json& row, const char* key, std::vector<T>& out) {
    if (!row.contains(key) || !row[key].is_string()) return false;
    std::vector<unsigned char> bytes;
    uint32_t v = 0;
    int bits = 0;
    for (const char c : row[key].get_ref<const std::string&>()) {
        const char* at = c ? std::strchr(kDigits, c) : nullptr;
        if (!at) break;
        v = v << 6 | uint32_t(at - kDigits), bits += 6;
        if (bits >= 8) bits -= 8, bytes.push_back(uint8_t(v >> bits));
    }
    out.resize(bytes.size() / sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), bytes.data(), out.size() * sizeof(T));
    return !out.empty();
}

} // namespace

void clear() {
    rtapi::records.clear();
    ++rtapi::recordsRevision;
    rtapi::atlases.clear();
    rtapi::skies.clear();
}

void saveMesh(json& rows, size_t ordinal, const TriangleMesh& mesh) {
    if (!mesh.geometry) return;
    rtapi::RecordPtr r = rtapi::recordOf(mesh);
    if (!r)
        if (const auto it = rtapi::records.find(mesh.nodeName); it != rtapi::records.end() && rtapi::usesWornMaterials(*it->second, *mesh.geometry)) r = it->second;
    if (!r) return;
    Wear::Mesh base;
    if (!rtapi::readMesh(*r->base, base)) return;
    json slots = json::array();
    for (const rtapi::Slot& s : r->slots) slots.push_back({s.original, s.originalId, s.worn, s.wornId, s.resolution, std::to_string(s.paint)});
    const auto text = [](const auto& v) { return encode(v.data(), v.size() * sizeof v[0]); };
    rows[std::to_string(ordinal)]["wear"] = {
        {"schema", 1}, {"settings", rtapi::settingsJson(r->settings, r->resolution)}, {"result", std::to_string(r->result)}, {"vertices", r->vertices},
        {"indices", r->indices}, {"chips", r->chips}, {"dents", r->dents}, {"slots", std::move(slots)},
        {"base", {{"positions", text(base.positions)}, {"normals", text(base.normals)}, {"uvs", text(base.uvs)}, {"materials", text(base.materials)}, {"indices", text(base.indices)}}}};
}

void loadMesh(const json& rows, size_t ordinal, const TriangleMesh& mesh) {
    const auto row = rows.find(std::to_string(ordinal));
    if (row == rows.end() || !row->is_object() || !row->contains("wear") || !(*row)["wear"].is_object()) return;
    // A damaged record costs the way back, never the mesh. Types are checked: json::get aborts here.
    const json& v = (*row)["wear"];
    const auto count = [&](const char* key) { return v.contains(key) && v[key].is_number() ? size_t(std::max(0.0, v[key].get<double>())) : size_t(0); };
    const auto big = [](const json& n) {
        uint64_t x = 0;
        if (n.is_string()) {
            const std::string& t = n.get_ref<const std::string&>();
            std::from_chars(t.data(), t.data() + t.size(), x);
        }
        return x;
    };
    auto r = std::make_shared<rtapi::Record>();
    json ignored;
    Wear::Mesh base;
    if (!v.contains("settings") || !v["settings"].is_object() || !rtapi::readSettings(v["settings"], r->settings, r->resolution, ignored).ok) return;
    if (!v.contains("base") || !v["base"].is_object() || !v.contains("slots") || !v["slots"].is_array() || !v.contains("result")) return;
    const json& b = v["base"];
    if (!decode(b, "positions", base.positions) || !decode(b, "normals", base.normals) || !decode(b, "uvs", base.uvs) || !decode(b, "materials", base.materials) ||
        !decode(b, "indices", base.indices))
        return;
    const size_t n = base.materials.size();
    if (base.positions.size() != n * 3 || base.normals.size() != n * 3 || base.uvs.size() != n * 2 || base.indices.size() % 3 ||
        std::any_of(base.indices.begin(), base.indices.end(), [&](uint32_t i) { return i >= n; }))
        return;
    for (const json& s : v["slots"]) {
        if (!s.is_array() || s.size() != 6 || !s[0].is_string() || !s[1].is_number_integer() || !s[2].is_string() || !s[3].is_number_integer() || !s[4].is_number_integer()) return;
        r->slots.push_back({s[0].get<std::string>(), s[2].get<std::string>(), s[1].get<uint16_t>(), s[3].get<uint16_t>(), s[4].get<int>(), big(s[5])});
    }
    r->base = rtapi::writeMesh(base);
    r->result = big(v["result"]);
    r->vertices = count("vertices");
    r->indices = count("indices");
    r->chips = int(count("chips"));
    r->dents = int(count("dents"));
    if (r->base) rtapi::records[mesh.nodeName] = std::move(r);
    ++rtapi::recordsRevision;
}

} // namespace WearScene
