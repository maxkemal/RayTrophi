#pragma once

#include "Atmosphere/ObjectSnow.h"
#include "Animation/BoneAttachment.h"
#include "Atmosphere/SurfaceShelter.h"
#include "HittableList.h"
#include "TerrainManager.h"
#include "PerfProfile.h"
#include "TriangleMesh.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace atmosphere::surface {

// Topmost static support in a camera-local, world-snapped window. The CPU
// only rasterizes when the window or the supporting transforms have changed.
class ObjectSnowGrid {
    static constexpr int side = 161;
    static constexpr float pitch = 0.10f;
    static constexpr int resolution = (side - 1) * 4;
    static constexpr float step = pitch * 0.25f;
    struct Point {
        float height = -1e20f;
        bool acceptsSnow = false;
    };
    struct Sample {
        float height = -1e20f;
        unsigned mask = 0;
        float obstacle = 0;
        float drift = 0;
    };
    float flowX = 0;
    float flowZ = 0;
    float strength = 0;
    std::vector<Point> fine;
    struct Bounds {
        std::weak_ptr<TriangleMesh> mesh;
        Matrix4x4 matrix;
        AABB box;
        const void* geometry = nullptr;
        size_t indices = 0;
        float stableAfter = 0.f;
    };
    struct Tile {
        int id;
        float distance2;
    };
    std::vector<uint8_t> coverage;

    std::unordered_map<const TriangleMesh*, Bounds> bounds;
    std::unordered_map<unsigned, bool> materials;
    std::vector<Sample> samples;
    std::vector<Tile> tiles;
    std::vector<const TriangleMesh*> nearby;
    float left = 0;
    float top = 0;
    float base = 0;
    float nextCheck = 0;
    float nextRefresh = 0;
    bool built = false;
    size_t lastSize = 0;
    unsigned excludedAttachments = 0;
    unsigned excludedMoving = 0;

    static uint32_t word(float value) {
        uint32_t out;
        std::memcpy(&out, &value, sizeof(out));
        return out;
    }

    bool accepts(uint16_t id) {
        auto found = materials.find(id);
        if (found != materials.end()) {
            return found->second;
        }
        const auto material = MaterialManager::getInstance().getMaterialShared(id);
        const auto* p = dynamic_cast<const PrincipledBSDF*>(material.get());
        const bool valid = p && p->transmission < 0.05f && !p->opacityProperty.texture &&
                           p->opacityProperty.alpha >= 0.98f &&
                           (p->emissionProperty.intensity <= 0.001f ||
                            p->emissionProperty.color.length_squared() < 1e-6f);
        materials.emplace(id, valid);
        return valid;
    }

    static bool sameTransform(const Bounds& entry, const TriangleMesh& mesh) {
        return mesh.transform && entry.geometry == mesh.geometry.get() &&
               entry.indices == mesh.geometry->indices.size() &&
               std::memcmp(entry.matrix.m, mesh.transform->getFinal().m,
                           sizeof(entry.matrix.m)) == 0;
    }

    bool moved() const {
        for (const auto* key : nearby) {
            const auto& entry = bounds.at(key);
            const auto mesh = entry.mesh.lock();
            if (!mesh || !mesh->visible || !mesh->geometry || !sameTransform(entry, *mesh)) {
                return true;
            }
        }
        return false;
    }

    void rasterize(const TriangleMesh& mesh, const Matrix4x4& matrix) {
        const auto& geo = *mesh.geometry;
        const auto* positions = geo.get_positions_orig();
        const auto* ids = geo.get_material_ids();
        const auto count = geo.get_positions_orig_count();
        const auto idCount = geo.get_core_attribute_count(DNA::Attr::MaterialID);
        if (!positions || !ids || idCount == 0) {
            return;
        }
        for (size_t i = 0; i + 2 < geo.indices.size(); i += 3) {
            const auto a = geo.indices[i];
            const auto b = geo.indices[i + 1];
            const auto c = geo.indices[i + 2];
            if (a >= count || b >= count || c >= count || a >= idCount) {
                continue;
            }
            const Vec3 p = matrix.transform_point(positions[a]);
            const Vec3 q = matrix.transform_point(positions[b]);
            const Vec3 r = matrix.transform_point(positions[c]);
            const Vec3 u = q - p;
            const Vec3 v = r - p;
            const Vec3 normal = Vec3::cross(u, v);
            if (!(normal.y > 1e-7f && normal.y * normal.y > 0.40f * normal.length_squared()) ||
                !std::isfinite(normal.y)) {
                continue;
            }
            const float x0 = ((std::min)({p.x, q.x, r.x}) - left) / pitch;
            const float x1 = ((std::max)({p.x, q.x, r.x}) - left) / pitch;
            const float z0 = ((std::min)({p.z, q.z, r.z}) - top) / pitch;
            const float z1 = ((std::max)({p.z, q.z, r.z}) - top) / pitch;
            if (x1 < 0 || z1 < 0 || x0 > side - 1 || z0 > side - 1) {
                continue;
            }
            const auto clampIndex = [](float value) {
                return int(std::clamp(4.f * value - 0.5f, 0.f, float(resolution - 1)));
            };
            const int lastX = clampIndex(x1);
            const int lastZ = clampIndex(z1);
            const bool acceptsSnow = accepts(ids[a]);
            for (int j = clampIndex(z0); j <= lastZ; ++j) {
                for (int k = clampIndex(x0); k <= lastX; ++k) {
                    const float dx = left + (k + 0.5f) * step - p.x;
                    const float dz = top + (j + 0.5f) * step - p.z;
                    const float s = (v.x * dz - v.z * dx) / normal.y;
                    const float t = (u.z * dx - u.x * dz) / normal.y;
                    if (s < -1e-4f || t < -1e-4f || s + t > 1.0001f) {
                        continue;
                    }
                    const float h = p.y + s * u.y + t * v.y;
                    auto& hit = fine[j * resolution + k];
                    if (!std::isfinite(h) || h <= hit.height || h < base - 8.f || h > base + 8.f) {
                        continue;
                    }
                    hit.height = h;
                    hit.acceptsSnow = acceptsSnow;
                }
            }
        }
    }

    // A tile needs a patch of support, not four coincident source vertices.
    // Keep the highest coherent layer so a narrow rail wins over a lower shelf.
    template<class Ground>
    bool gather(int id, const CloudShelter& roof, Ground& ground) {
        auto& cell = samples[id];
        const int start = fineStart(id);
        int peak = -1;
        for (int k = 0; k < 16; ++k) {
            const auto& s = fine[start + (k / 4) * resolution + k % 4];
            if (s.height > cell.height && s.acceptsSnow) {
                cell.height = s.height;
                peak = k;
            }
        }
        if (peak < 0) {
            return false;
        }
        const float wx = left + (id % side) * pitch + (peak % 4 + 0.5f) * step;
        const float wz = top + (id / side) * pitch + (peak / 4 + 0.5f) * step;
        const float clearance = cell.height - ground(wx, wz);
        if (roof.covered(Vec3(wx, cell.height, wz)) || clearance < 0.10f) {
            return false;
        }
        int count = 0;
        float sum = 0;
        for (int k = 0; k < 16; ++k) {
            const auto& s = fine[start + (k / 4) * resolution + k % 4];
            if (!s.acceptsSnow || std::abs(s.height - cell.height) > 0.075f) {
                continue;
            }
            cell.mask |= 1u << k;
            sum += s.height;
            ++count;
        }
        cell.height = sum / float(count);
        // At a diagonal crossing a thin support may clip just one sample.
        // Retain it only when it connects two neighbours across cell edges.
        if (count == 1) {
            const int p = start + (peak / 4) * resolution + peak % 4;
            int neighbours = 0;
            for (int offset : {-resolution, -1, 1, resolution}) {
                const auto& point = fine[p + offset];
                if (point.acceptsSnow && std::abs(point.height - cell.height) < 0.04f) {
                    ++neighbours;
                }
            }
            return neighbours >= 2;
        }
        if (count >= 2 && clearance < 2.5f) {
            cell.obstacle = std::clamp(clearance * 1.6f, 0.f, 1.f) *
                            (std::min)(1.f, float(count) * 0.125f);
        }
        return count >= 2;
    }

    static int fineStart(int id) {
        return 4 * ((id / side) * resolution + id % side);
    }

    static int cornerOffset(int k) {
        return (k & 1) * side + (k >> 1);
    }

    bool touches(int a, int b) const {
        if (a > b) {
            std::swap(a, b);
        }
        const auto& u = samples[a];
        const auto& v = samples[b];
        if (std::abs(u.height - v.height) >= 0.090f) {
            return false;
        }
        if (b == a + 1) {
            const unsigned edge = (u.mask >> 3) & 0x1111u;
            return ((edge | (edge << 4) | (edge >> 4)) & v.mask) != 0;
        }
        const unsigned edge = u.mask >> 12;
        return ((edge | (edge << 1) | (edge >> 1)) & v.mask & 15u) != 0;
    }

    // Split discontinuous layers at a vertex. The same connected fan is used
    // by every incident tile, including across material and mesh seams.
    unsigned fan(int vertex, int corner) const {
        const unsigned available = coverage[vertex];
        if (available == 15 && touches(vertex, vertex - 1) && touches(vertex, vertex - side) &&
            touches(vertex - 1, vertex - 1 - side) && touches(vertex - side, vertex - side - 1)) {
            return 15;
        }
        unsigned mask = 1u << corner;
        for (int pass = 0; pass < 3; ++pass) {
            unsigned last = mask;
            for (int a = 0; a < 4; ++a) {
                if (!(mask & (1u << a))) {
                    continue;
                }
                for (int b : {a ^ 1, a ^ 2}) {
                    if ((available & (1u << b)) && !(mask & (1u << b)) &&
                        touches(vertex - cornerOffset(a), vertex - cornerOffset(b))) {
                        mask |= 1u << b;
                    }
                }
            }
            if (mask == last) {
                break;
            }
        }
        return mask;
    }

    struct Corner {
        float height = 0;
        unsigned profile = 0;
        uint32_t fit = 0;
    };

    Corner project(int vertex, unsigned mask) const {
        Corner result;
        if (mask == 15) {
            const float a = samples[vertex].height;
            const float b = samples[vertex - side].height;
            const float c = samples[vertex - 1].height;
            const float d = samples[vertex - side - 1].height;
            result.height = (a + b + c + d) * 0.25f;
            const auto slope = [](float delta) {
                return unsigned(std::clamp(7.5f + delta * 35.f, 0.f, 14.f));
            };
            result.profile = 1u + slope(a + b - c - d) + 15u * slope(a + c - b - d);
            result.fit = 0x80808080u;
            return result;
        }

        // Fit the boundary to nearby subcell samples. Average the closest
        // samples on ties so a thin strip retains both of its edges.
        float nx = 0, nz = 0, dx = 0, dz = 0;
        int best = 1000, ties = 0, occupied = 0;
        for (int k = 0; k < 4; ++k) {
            if (!(mask & (1u << k))) {
                continue;
            }
            const int id = vertex - cornerOffset(k);
            const int start = fineStart(id);
            for (int j = 0; j < 16; ++j) {
                if (!(samples[id].mask & (1u << j))) {
                    continue;
                }
                const int x = 2 * (j % 4 - 4 * (k >> 1)) + 1;
                const int z = 2 * (j / 4 - 4 * (k & 1)) + 1;
                const int dist = x * x + z * z;
                ++occupied;
                nx -= float(x);
                nz -= float(z);
                if (dist < best) {
                    best = dist;
                    dx = dz = result.height = 0;
                    ties = 0;
                }
                if (dist == best) {
                    dx += float(x);
                    dz += float(z);
                    result.height += fine[start + (j / 4) * resolution + j % 4].height;
                    ++ties;
                }
            }
        }
        result.height /= float(ties);
        const float scale = 1.f / std::sqrt((std::max)(1.f, nx * nx + nz * nz));
        nx *= scale;
        nz *= scale;
        dx = (dx / float(ties) + nx) * step * 0.5f;
        dz = (dz / float(ties) + nz) * step * 0.5f;
        // A slanted boundary alternates between one and three occupied
        // quadrants. Fit the inner turns from the local covered area.
        if (occupied >= 16 && (mask == 7 || mask == 11 || mask == 13 || mask == 14)) {
            const float shift = std::clamp((occupied - 32) * 0.0024f, -0.025f, 0.038f);
            dx = nx * shift;
            dz = nz * shift;
        }
        const auto pack = [](float value) {
            return uint32_t(128 + std::lround(std::clamp(value, -127.f, 127.f)));
        };
        result.fit = pack(dx * 1000.f) | (pack(dz * 1000.f) << 8) |
                     (pack(nx * 127.f) << 16) | (pack(nz * 127.f) << 24);
        result.profile = 226u + mask;
        return result;
    }

    // Give small connected caps a single priority. A budget boundary can
    // clip a large roof, but should never bisect a nearby barrel or crate.
    size_t selectTiles() {
        constexpr size_t limit = ObjectSnow::capacity;
        if (tiles.size() <= limit) {
            return tiles.size();
        }
        std::vector<int> lookup(side * side, -1);
        for (int i = 0; i < int(tiles.size()); ++i) {
            lookup[tiles[i].id] = i;
        }
        std::vector<int> group;
        std::vector<int> island(side * side, -1);
        for (const auto& start : tiles) {
            if (lookup[start.id] < 0) {
                continue;
            }
            group.clear();
            group.push_back(lookup[start.id]);
            lookup[start.id] = -1;
            float nearest = start.distance2;
            for (size_t i = 0; i < group.size(); ++i) {
                const auto& current = tiles[group[i]];
                nearest = (std::min)(nearest, current.distance2);
                for (int offset : {-side, -1, 1, side}) {
                    const int next = current.id + offset;
                    if (lookup[next] >= 0 && touches(current.id, next)) {
                        group.push_back(lookup[next]);
                        lookup[next] = -1;
                    }
                }
            }
            if (group.size() <= 512) {
                for (int index : group) {
                    tiles[index].distance2 = nearest;
                    island[tiles[index].id] = start.id;
                }
            }
        }
        const auto nearer = [&](const Tile& a, const Tile& b) {
            if (a.distance2 != b.distance2) {
                return a.distance2 < b.distance2;
            }
            return island[a.id] < island[b.id];
        };
        auto cut = tiles.begin() + limit;
        std::nth_element(tiles.begin(), cut, tiles.end(), nearer);
        const int partial = island[cut->id];
        if (partial >= 0) {
            cut = std::partition(tiles.begin(), cut, [&](const Tile& tile) {
                return island[tile.id] != partial;
            });
        }
        return size_t(cut - tiles.begin());
    }

    void encode(ObjectSnow& result) {
        auto& data = result.words;
        data[1] = word(left);
        data[2] = word(top);
        data[3] = word(base);
        const size_t count = selectTiles();
        coverage.assign(side * side, 0);
        for (size_t tile = 0; tile < count; ++tile) {
            const int id = tiles[tile].id;
            coverage[id] |= 1;
            coverage[id + side] |= 2;
            coverage[id + 1] |= 4;
            coverage[id + side + 1] |= 8;
        }
        const auto rimEnd = std::partition(tiles.begin(), tiles.begin() + count,
            [&](const Tile& tile) {
                const int id = tile.id;
                return (fan(id, 0) & 6) != 6 || !(fan(id + 1, 2) & 1) ||
                       !(fan(id + side, 1) & 1);
            });
        data.back() = static_cast<uint32_t>(rimEnd - tiles.begin());
        data[0] = static_cast<uint32_t>(count);
        for (size_t tile = 0; tile < count; ++tile) {
            const int id = tiles[tile].id;
            auto* out = data.data() + 4 + tile * 8;
            out[0] = unsigned(id % side) | (unsigned(id / side) << 8) |
                     0xffff0000u;
            for (int k = 0; k < 4; ++k) {
                const int i = id + cornerOffset(k);
                const auto hit = project(i, fan(i, k));
                const auto height = unsigned(std::lround((hit.height - base) * 2048.f + 32768.f));
                out[1 + k / 2] |= height << (16 * (k & 1));
                out[3] |= hit.profile << (k * 8);
                out[4 + k] = hit.fit;
            }
        }
    }

public:
    unsigned attachmentSkips() const {
        return excludedAttachments;
    }

    unsigned movingSkips() const {
        return excludedMoving;
    }

    // Project exposed low obstacles downwind. Cache in world cells, including
    // supports beyond the draw budget. Only rebuild on a meaningful wind change.
    void projectWind(float x, float z, float speed) {
        const float power = std::clamp(speed / 16.f, 0.f, 1.f);
        if (std::abs(power - strength) < 0.025f && std::abs(x - flowX) < 0.04f &&
            std::abs(z - flowZ) < 0.04f) {
            return;
        }
        flowX = x;
        flowZ = z;
        strength = power;
        for (auto& cell : samples) {
            cell.drift = 0.f;
        }
        if (power < 0.025f || x * x + z * z < 0.01f) {
            return;
        }
        for (const auto& tile : tiles) {
            const float block = samples[tile.id].obstacle;
            if (block <= 0.f) {
                continue;
            }
            const int col = tile.id % side;
            const int row = tile.id / side;
            for (int k = 1; k <= 9; ++k) {
                const int i = col + int(std::lround(x * k));
                const int j = row + int(std::lround(z * k));
                if (i < 0 || j < 0 || i >= side || j >= side) {
                    break;
                }
                auto& cell = samples[j * side + i];
                if (cell.obstacle > 0.f) {
                    break;
                }
                const float weight = (10 - k) * 0.022f;
                cell.drift = (std::max)(cell.drift, block * weight * power);
            }
        }
    }

    float groundDrift(int x, int z) const {
        if (!built || strength < 0.025f) {
            return 0.f;
        }
        const int i = x - int(left) * 10;
        const int j = z - int(top) * 10;
        if (i <= 0 || j <= 0 || i >= side - 1 || j >= side - 1) {
            return 0.f;
        }
        const int id = j * side + i;
        return samples[id].drift * 0.5f +
               (samples[id - 1].drift + samples[id + 1].drift +
                samples[id - side].drift + samples[id + side].drift) * 0.125f;
    }

    template<class Ground>
    std::shared_ptr<const ObjectSnow> update(const HittableList& scene, float x, float z,
            float time, const CloudShelter& roof, std::shared_ptr<const ObjectSnow> old,
            Ground ground) {
        if (built && std::abs(x - left - 8.f) < 0.9f && std::abs(z - top - 8.f) < 0.9f &&
            lastSize == scene.objects.size()) {
            if (time < nextCheck) {
                return old;
            }
            nextCheck = time + 0.4f;
            if (time < nextRefresh && !moved()) {
                return old;
            }
        }
        RTPERF_FRAME_SCOPE("atmosphere.object_snow.build");
        left = std::round(x) - 8.f;
        top = std::round(z) - 8.f;
        base = TerrainManager::getInstance().sampleHeight(x, z);
        nextCheck = time + 0.4f;
        nextRefresh = time + 5.f;
        built = true;
        if (lastSize != scene.objects.size()) {
            bounds.clear();
        }
        lastSize = scene.objects.size();
        materials.clear();
        nearby.clear();
        tiles.clear();
        strength = -1.f;
        fine.assign(resolution * resolution, Point{});
        samples.assign(side * side, Sample{});
        // Rigid attachments can have no skin weights of their own. Never bake them
        // into the static world patch, even on the first frame or while held still.
        std::unordered_set<std::string> attached;
        for (const auto& link : BoneAttachment::list()) {
            if (link.enabled) {
                attached.insert(link.object_name);
            }
        }
        excludedAttachments = 0;
        excludedMoving = 0;
        for (const auto& object : scene.objects) {
            auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
            if (!mesh || !mesh->visible || !mesh->geometry || !mesh->transform ||
                mesh->terrain_id >= 0 || mesh->transient || mesh->num_triangles() > 100000) {
                continue;
            }
            if (attached.count(mesh->nodeName)) {
                ++excludedAttachments;
                bounds.erase(mesh.get());
                continue;
            }
            auto& entry = bounds[mesh.get()];
            const bool fresh = entry.mesh.expired();
            if (fresh || !sameTransform(entry, *mesh)) {
                if (mesh->hasSkinWeights() || !mesh->bounding_box(0.f, 0.f, entry.box)) {
                    bounds.erase(mesh.get());
                    continue;
                }
                const auto& matrix = mesh->transform->getFinal();
                const bool dynamicPose = std::memcmp(
                    matrix.m, mesh->transform->base.m, sizeof(matrix.m)) != 0;
                entry.stableAfter = (!fresh || dynamicPose) ? time + 2.f : time;
                entry.matrix = matrix;
                entry.geometry = mesh->geometry.get();
                entry.indices = mesh->geometry->indices.size();
                entry.mesh = mesh;
            }
            // Exclude moving supports from moved() as well as rasterization. A later
            // periodic refresh can admit them again once the transform settles.
            if (time < entry.stableAfter) {
                ++excludedMoving;
                continue;
            }
            const auto& box = entry.box;
            if (box.min.x > left + 16 || box.max.x < left || box.min.z > top + 16 ||
                box.max.z < top || box.max.y < base - 8 || box.min.y > base + 8) {
                continue;
            }
            nearby.push_back(mesh.get());
        }
        const auto distance = [&](const TriangleMesh* mesh) {
            const auto& box = bounds.at(mesh).box;
            const float dx = x - std::clamp(x, box.min.x, box.max.x);
            const float dz = z - std::clamp(z, box.min.z, box.max.z);
            return dx * dx + dz * dz;
        };
        std::stable_sort(nearby.begin(), nearby.end(), [&](const auto* a, const auto* b) {
            return distance(a) < distance(b);
        });
        size_t budget = 150000;
        for (const auto* mesh : nearby) {
            if (mesh->num_triangles() > budget) {
                continue;
            }
            budget -= mesh->num_triangles();
            rasterize(*mesh, bounds.at(mesh).matrix);
        }
        for (int j = 1; j < side - 2; ++j) {
            for (int i = 1; i < side - 2; ++i) {
                const int id = j * side + i;
                if (!gather(id, roof, ground)) {
                    continue;
                }
                const float dx = left + (i + 0.5f) * pitch - x;
                const float dz = top + (j + 0.5f) * pitch - z;
                tiles.push_back({id, dx * dx + dz * dz});
            }
        }
        auto result = std::make_shared<ObjectSnow>();
        encode(*result);
        return result;
    }
};

} // namespace atmosphere::surface
