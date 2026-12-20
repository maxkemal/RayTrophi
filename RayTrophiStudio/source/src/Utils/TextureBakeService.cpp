#include "TextureBakeService.h"

#include "Game/GameModule.h"
#include "Game/GameRuntime.h"
#include "MaterialManager.h"
#include "ProjectManager.h"
#include "TextureCompressionCache.h"
#include "globals.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

namespace TextureBakeService {
namespace {

struct BakeSlot {
    std::shared_ptr<Texture> texture;
    TextureType type;
    bool srgb;
};

// Studio main thread owns the queue and counters. Only immutable snapshots cross
// to workers. Limit peak staging to two textures, including during project switches.
struct Queue {
    Status progress;
    std::string project;
    std::vector<BakeSlot> slots;
    size_t next = 0;
    std::array<std::future<std::string>, 2> workers;
};

Queue queue;

std::future<std::string> submit(const BakeSlot& slot) {
    const auto& src = *slot.texture;
    auto copy = std::make_shared<Texture>(src.name, src.width, src.height, slot.type);
    copy->pixels = src.pixels;
    copy->has_alpha = src.has_alpha;
    copy->is_gray_scale = src.is_gray_scale;
    copy->is_srgb = src.is_srgb;
    copy->is_hdr = src.is_hdr;
    copy->save_dirty = src.isSaveDirty();
    return std::async(std::launch::async, [copy, project = queue.project,
                                           type = slot.type, srgb = slot.srgb]() {
        TextureCompressedCacheCandidate candidate;
        std::string reason;
        if (!tryBuildProjectTextureCache(project, *copy, type, srgb, candidate, &reason)) {
            return copy->name + " - " + reason;
        }
        return reason;
    });
}

void fail(const std::string& message) {
    ++queue.progress.failed;
    SCENE_LOG_WARN("[Texture Bake] " + message);
}

} // namespace

bool locked() {
    return Game::modulesSetupPending() || Game::playtestActive();
}

bool start(std::string* outError) {
    auto reject = [&](const char* message) {
        if (outError) {
            *outError = message;
        }
        return false;
    };
    if (locked()) {
        return reject("playtest_locked - Stop Playtest and finish scene setup first.");
    }
    if (queue.progress.running) {
        return reject("bake_busy - A texture bake is already running.");
    }
    queue.project = ProjectManager::getInstance().getCurrentFilePath();
    if (queue.project.empty()) {
        return reject("project_unsaved - Save the project before baking textures.");
    }

    auto& slots = queue.slots;
    slots.clear();
    std::set<std::tuple<const Texture*, TextureType, bool>> seen;
    for (const auto& material : MaterialManager::getInstance().getAllMaterials()) {
        if (!material) {
            continue;
        }
        auto add = [&](const MaterialProperty& property, TextureType type, bool srgb) {
            const auto& tex = property.texture;
            if (!tex || tex->is_hdr || tex->name.empty() || tex->pixels.empty()) {
                return;
            }
            if (seen.emplace(tex.get(), type, srgb).second) {
                slots.push_back({tex, type, srgb});
            }
        };
        add(material->albedoProperty, TextureType::Albedo,
            material->albedoProperty.texture && material->albedoProperty.texture->is_srgb);
        add(material->normalProperty, TextureType::Normal, false);
        add(material->roughnessProperty, TextureType::Roughness, false);
        add(material->metallicProperty, TextureType::Metallic, false);
        add(material->specularProperty, TextureType::Specular, false);
        add(material->transmissionProperty, TextureType::Transmission, false);
        add(material->opacityProperty, TextureType::Opacity, false);
        add(material->emissionProperty, TextureType::Emission,
            material->emissionProperty.texture && material->emissionProperty.texture->is_srgb);
    }
    if (slots.empty()) {
        return reject("empty_queue - No eligible texture pixels available.");
    }
    std::sort(slots.begin(), slots.end(), [](const BakeSlot& a, const BakeSlot& b) {
        return a.texture->pixels.size() < b.texture->pixels.size();
    });
    queue.next = 0;
    queue.progress = {};
    queue.progress.total = static_cast<int>(slots.size());
    queue.progress.running = true;
    return true;
}

void tick() {
    auto& progress = queue.progress;
    if (!progress.running) {
        return;
    }
    if (queue.project != ProjectManager::getInstance().getCurrentFilePath()) {
        progress.projectChanged = true;
        queue.slots.clear();
    }
    for (auto& worker : queue.workers) {
        if (worker.valid()) {
            if (worker.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                continue;
            }
            try {
                const auto result = worker.get();
                if (result == "reused") {
                    ++progress.reused;
                } else if (result == "migrated") {
                    ++progress.migrated;
                } else if (result == "built") {
                    ++progress.built;
                } else {
                    fail(result);
                }
            } catch (const std::exception& e) {
                fail(e.what());
            }
            ++progress.done;
        }
        if (queue.next < queue.slots.size() && !locked()) {
            try {
                worker = submit(queue.slots[queue.next++]);
            } catch (const std::exception& e) {
                fail(e.what());
                ++progress.done;
            }
        }
    }
    if (progress.done == progress.total ||
        (progress.projectChanged && progress.done == static_cast<int>(queue.next))) {
        progress.running = false;
        queue.slots.clear();
    }
}

Status status() {
    return queue.progress;
}

} // namespace TextureBakeService
