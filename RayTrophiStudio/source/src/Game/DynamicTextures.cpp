#include "Game/DynamicTextures.h"
#include "Game/DynamicTextureFrames.h"
#include "Core/CameraFrame.h"

#include "Game/GameBlackboard.h"
#include "Game/GameModule.h"
#include "Game/GameRuntime.h"
#include "MaterialManager.h"
#include "Material.h"
#include "Texture.h"
#include "globals.h"
#ifndef RT_PLAYER
#include "Renderer.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace Game {
namespace {
using Json = nlohmann::json;
constexpr auto section = "dynamic_textures";
constexpr auto moduleName = "game.dynamic_textures";
constexpr auto invalidSlot = MaterialManager::INVALID_MATERIAL_ID;

struct Display {
    Json spec;
    std::uint16_t slot = invalidSlot;
    std::shared_ptr<Texture> texture;
    std::vector<float> history;
    DynamicTextureFrames clip;
    std::size_t frameIndex = 0;
    std::string error;
    double elapsed = 0;
    double remaining = 0;
    double input = 0;
    double quality = 0;
    std::uint64_t frames = 0;
    std::uint64_t cameraGeneration = 0;
    bool bound = false;
    bool dirty = false;
};

struct State {
    std::vector<Display> displays;
    std::set<std::uint16_t> restore;
};

State& state() {
    static State instance;
    return instance;
}

bool validName(const Json& item, const char* field) {
    auto it = item.find(field);
    if (it == item.end() || !it->is_string()) {
        return false;
    }
    const auto& name = it->get_ref<const std::string&>();
    return name.size() <= 64 && Blackboard::isValidName(name);
}

std::uint16_t materialSlot(const Json& item) {
    auto& manager = MaterialManager::getInstance();
    const auto slot = manager.getMaterialID(item.at("material").get_ref<const std::string&>());
    const auto* mat = slot == invalidSlot ? nullptr : manager.getMaterial(slot);
    return mat && mat->type() == MaterialType::PrincipledBSDF ? slot : invalidSlot;
}

bool parse(Json& spec, std::string& error) {
    static const Json defaults = {
        {"type", "oscilloscope"}, {"width", 512}, {"height", 256}, {"fps", 30},
        {"target", 4.0}, {"range", 4.0}, {"noise", 0.7}, {"persistence", 0.82},
        {"scanlines", true}, {"intensity", 1.5}
    };
    if (!spec.is_object()) {
        error = "dynamic_texture_invalid_item";
        return false;
    }
    if (!validName(spec, "id")) {
        error = "dynamic_texture_invalid_id";
        return false;
    }
    if (!spec.contains("material") || !spec["material"].is_string() ||
        spec["material"].get_ref<const std::string&>().empty()) {
        error = "dynamic_texture_invalid_material";
        return false;
    }
    if (!spec.contains("intensity")) {
        spec["intensity"] = 1.5;
    }
    const auto& intensity = spec.at("intensity");
    if (!intensity.is_number() || !std::isfinite(intensity.get<double>()) ||
        intensity.get<double>() < 0 || intensity.get<double>() > 16) {
        error = "dynamic_texture_invalid_intensity";
        return false;
    }
    if (spec.contains("type") && spec.at("type") != "oscilloscope") {
        return validateFrameSource(spec, error);
    }
    for (auto it = spec.begin(); it != spec.end(); ++it) {
        if (!defaults.contains(it.key()) && it.key() != "id" && it.key() != "material" &&
            it.key() != "input") {
            error = "dynamic_texture_unknown_field: " + it.key();
            return false;
        }
    }
    for (auto it = defaults.begin(); it != defaults.end(); ++it) {
        if (!spec.contains(it.key())) {
            spec[it.key()] = it.value();
        }
    }
    if (!validName(spec, "input")) {
        error = "dynamic_texture_invalid_input";
        return false;
    }
    if (!spec["scanlines"].is_boolean()) {
        error = "dynamic_texture_invalid_scanlines";
        return false;
    }
    auto number = [&](const char* key, double low, double high, bool integer = false) {
        const auto& value = spec.at(key);
        if (value.is_number() && (!integer || value.is_number_integer())) {
            const double v = value.get<double>();
            if (std::isfinite(v) && v >= low && v <= high) {
                return true;
            }
        }
        error = std::string("dynamic_texture_invalid_") + key;
        return false;
    };
    return number("width", 64, 1024, true) && number("height", 32, 512, true) &&
           number("fps", 1, 60, true) && number("target", -1e6, 1e6) &&
           number("range", 0, 1e6) && spec.at("range").get<double>() > 0 &&
           number("noise", 0, 1) && number("persistence", 0, 1);
}

void unbind(Display& display) {
    if (display.bound) {
        state().restore.insert(display.slot);
    }
    display.bound = false;
    display.dirty = false;
}

bool configure(const Json& items, bool loading, std::string& error) {
    if (!items.is_array() || items.size() > 16) {
        error = "dynamic_texture_invalid_items";
        return false;
    }
    std::set<std::string> ids;
    std::set<std::string> materials;
    std::vector<Display> staged;
    for (const auto& item : items) {
        Display display;
        display.spec = item;
        if (!parse(display.spec, error)) {
            if (error.empty()) {
                error = "dynamic_texture_invalid_range";
            }
            return false;
        }
        if (!ids.insert(item.at("id").get<std::string>()).second) {
            error = "dynamic_texture_duplicate_id";
            return false;
        }
        if (!materials.insert(item.at("material").get<std::string>()).second) {
            error = "dynamic_texture_duplicate_material";
            return false;
        }
        if (!loading && materialSlot(item) == invalidSlot) {
            error = "dynamic_texture_invalid_material";
            return false;
        }
        staged.push_back(std::move(display));
    }
    std::size_t budget = 128u << 20;
    for (auto& d : staged) {
        if (d.spec.at("type") == "oscilloscope") {
            continue;
        }
        if (d.spec.at("type") == "camera") {
            d.clip.width = AppRuntime::CameraFrame::width;
            d.clip.height = AppRuntime::CameraFrame::height;
            continue;
        }
        if (!loadFrameSource(d.spec, budget, d.clip, d.error) && !loading) {
            error = d.error;
            return false;
        }
        budget -= d.clip.pixels.size();
    }
    for (auto& old : state().displays) {
        unbind(old);
    }
    state().displays = std::move(staged);
    return true;
}

Json authored() {
    Json items = Json::array();
    for (const auto& display : state().displays) {
        items.push_back(display.spec);
    }
    return items;
}

void drawScope(Display& display) {
    auto& texture = *display.texture;
    const int w = texture.width;
    const int h = texture.height;
    const auto& spec = display.spec;
    const float quality = static_cast<float>(display.quality);
    const float noise = spec.at("noise").get<float>() * (1.0f - quality);
    const bool scanlines = spec.at("scanlines").get<bool>();
    const float fade = std::pow(0.97f * spec.at("persistence").get<float>(),
                                30.0f / spec.at("fps").get<float>());
    const float phase = static_cast<float>(std::fmod(display.elapsed * 5.0, 6.283185307));
    std::uint32_t seed = static_cast<std::uint32_t>(display.frames) + 37;
    auto random = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>(seed >> 8) / 16777216.0f;
    };
    auto& history = display.history;
    int previous = h / 2;
    float drift = 0;
    for (int x = 0; x < w; ++x) {
        const float u = static_cast<float>(x) / w;
        const float signal = std::sin(31.4159265f * u - phase) * (0.07f + 0.21f * quality);
        drift = 0.83f * drift + 0.17f * (random() - 0.5f);
        const float jitter = (drift + 0.064f * (random() - 0.5f)) * noise * 0.65f;
        const int y = static_cast<int>((0.5f + signal + jitter) * h);
        if (x == 0) {
            previous = y;
        }
        for (int row = (std::min)(previous, y); row <= (std::max)(previous, y); ++row) {
            for (int offset = -3; offset <= 3; ++offset) {
                if (row + offset < 0 || row + offset >= h) {
                    continue;
                }
                float& pixel = history[(row + offset) * w + x];
                const float glow[] = {1.0f, 0.64f, 0.22f, 0.08f};
                pixel = (std::max)(pixel, glow[std::abs(offset)]);
            }
        }
        previous = y;
    }
    const int sweep = static_cast<int>(std::fmod(display.elapsed * 0.55, 1.0) * w);
    // Same image as the old per-pixel loop, with the per-column terms
    // (grid line + sweep beam) hoisted out of the 131k-pixel loop and the
    // noise draw skipped when the scope is noise-free. The old loop cost
    // ~0.75 ms per scope frame on the main thread (RoadValley 2026-12-15).
    thread_local std::vector<float> column_base;
    thread_local std::vector<float> column_base_grid;
    column_base.resize(w);
    column_base_grid.resize(w);
    for (int x = 0; x < w; ++x) {
        const float beam = 0.08f * (std::max)(0.0f, 1.0f - std::abs(x - sweep) * 0.12f);
        column_base[x] = ((x * 16) % w < 16 ? 0.09f : 0.014f) + beam;
        column_base_grid[x] = 0.09f + beam;  // row on a horizontal grid line
    }
    const float red = 42.0f;
    const float green = 180.0f + quality * 75.0f;
    const float blue = 252.0f - quality * quality * 86.0f;
    const float noise_scale = noise * 0.12f;
    for (int y = 0; y < h; ++y) {
        const bool horizontal = (y * 8) % h < 8;
        const float line = scanlines && y % 3 == 0 ? 0.78f : 1.0f;
        const float* columns = horizontal ? column_base_grid.data() : column_base.data();
        float* hist = history.data() + static_cast<std::size_t>(y) * w;
        CompactVec4* out = texture.pixels.data() + static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float base = columns[x];
            if (noise_scale > 0.0f) base += noise_scale * random();
            const float v = line * (std::min)(1.0f, base + hist[x]);
            out[x] = CompactVec4(static_cast<uint8_t>(v * red), static_cast<uint8_t>(v * green),
                                 static_cast<uint8_t>(v * blue), 255);
            hist[x] *= fade;
        }
    }
    ++display.frames;
    display.dirty = true;
    display.bound = true;
}

void showFrame(Display& d, const std::uint8_t* pixels, std::size_t index) {
    if (!d.texture) {
        d.texture = std::make_shared<Texture>("dynamic/" + d.spec.at("id").get<std::string>(),
                                              d.clip.width, d.clip.height, TextureType::Emission);
        d.texture->is_srgb = true;
        d.texture->is_aces = false;
    }
    static_assert(sizeof(CompactVec4) == 4);
    const auto bytes = d.clip.frameBytes();
    std::memcpy(d.texture->pixels.data(), pixels, bytes);
    d.frameIndex = index;
    d.bound = true;
    d.dirty = true;
    d.error.clear();
    ++d.frames;
}

void tick(SceneData&, float dt) {
#ifndef RT_PLAYER
    if (!playtestActive()) {
        return;
    }
#endif
    if (!std::isfinite(dt) || dt < 0) {
        return;
    }
    for (auto& d : state().displays) {
        const auto& spec = d.spec;
        const bool scope = spec.at("type") == "oscilloscope";
        const bool camera = spec.at("type") == "camera";
        std::size_t index = 0;
        if (camera) {
            auto& frame = AppRuntime::cameraFrame();
            if (!frame.available()) {
                unbind(d);
                d.error = "dynamic_texture_camera_unavailable";
                continue;
            }
            if (d.bound && d.cameraGeneration == frame.generation) {
                continue;
            }
        } else if (scope) {
            d.elapsed += dt;
            d.remaining -= dt;
            if (d.remaining > 0) {
                continue;
            }
            const double period = 1.0 / spec.at("fps").get<int>();
            d.remaining = period + std::fmod(d.remaining, period);
        } else {
            if (d.clip.ends.empty()) {
                continue;
            }
            index = d.clip.frameAt(d.elapsed, spec.at("loop").get<bool>());
            d.elapsed += dt;
            if (d.bound && index == d.frameIndex) {
                continue;
            }
        }
        const auto slot = materialSlot(spec);
        if (slot != d.slot) {
            unbind(d);
            d.slot = slot;
        }
        if (slot == invalidSlot) {
            d.error = "dynamic_texture_invalid_material";
            continue;
        }
        if (!scope) {
            if (camera) {
                const auto& frame = AppRuntime::cameraFrame();
                showFrame(d, frame.rgba.data(), 0);
                d.cameraGeneration = frame.generation;
            } else {
                showFrame(d, d.clip.pixels.data() + index * d.clip.frameBytes(), index);
            }
            continue;
        }
        const auto value = blackboard().get("scene", spec.at("input").get_ref<const std::string&>());
        if (!value || !Blackboard::asDouble(*value, d.input) || !std::isfinite(d.input)) {
            d.error = "dynamic_texture_input_unavailable";
            d.input = 0;
            d.quality = 0;
        } else {
            d.error.clear();
            const double delta = std::abs(d.input - spec.at("target").get<double>());
            d.quality = (std::max)(0.0, 1.0 - delta / spec.at("range").get<double>());
        }
        if (!d.texture) {
            const int width = spec.at("width").get<int>();
            const int height = spec.at("height").get<int>();
            d.texture = std::make_shared<Texture>("dynamic/" + spec.at("id").get<std::string>(),
                                                  width, height, TextureType::Emission);
            d.history.resize(width * height);
        }
        drawScope(d);
    }
}

bool collect(std::vector<std::uint16_t>& materials) {
    const auto before = materials.size();
    // Publication can continue while the simulation is paused. Never keep a
    // stopped operator preview bound until the next gameplay step.
    for (auto& d : state().displays) {
        if (d.bound && d.spec.at("type") == "camera" &&
            !AppRuntime::cameraFrame().available()) {
            unbind(d);
            d.error = "dynamic_texture_camera_unavailable";
        }
    }
    auto& pending = state().restore;
    materials.insert(materials.end(), pending.begin(), pending.end());
    for (auto& d : state().displays) {
        if (d.dirty && !pending.count(d.slot)) {
            materials.push_back(d.slot);
        }
        d.dirty = false;
    }
    pending.clear();
    return materials.size() != before;
}
} // namespace

void applyDynamicEmission(std::uint16_t slot, std::int64_t& handle, Vec3& color, float& strength) {
    for (const auto& d : state().displays) {
        if (d.bound && d.slot == slot) {
            // Each Vulkan device consumes the dirty flag independently.
            d.texture->markVulkanUploadPending();
            handle = reinterpret_cast<std::int64_t>(d.texture.get());
            color = Vec3(1.0f);
            strength = d.spec.at("intensity").get<float>();
            return;
        }
    }
}

#ifndef RT_PLAYER
bool publishStudioDynamicTextures(SceneData& scene, Renderer& renderer) {
    std::vector<std::uint16_t> slots;
    if (!collect(slots)) {
        return false;
    }
    for (auto slot : slots) {
        renderer.updateBackendMaterial(scene, slot);
    }
    return true;
}
#endif

bool dynamicTexturesCommand(const std::string& operation, const Json& config,
                            Json& output, std::string& error) {
    error.clear();
    if (operation == "configure") {
#ifdef RT_PLAYER
        error = "dynamic_texture_player_read_only";
        return false;
#else
        if (playtestActive()) {
            error = "dynamic_texture_playtest_active";
            return false;
        }
        if (!config.is_object() || config.size() != 1 || !config.contains("items")) {
            error = "dynamic_texture_invalid_items";
            return false;
        }
        if (!configure(config.at("items"), false, error)) {
            return false;
        }
#endif
    } else if (operation != "get_authored" && operation != "status") {
        error = "dynamic_texture_invalid_operation";
        return false;
    }
    output = Json{{"items", authored()}};
    if (operation == "status") {
        auto runtime = Json::array();
        for (const auto& d : state().displays) {
            runtime.push_back({{"id", d.spec.at("id")}, {"frames", d.frames},
                               {"bound", d.bound}, {"input_value", d.input},
                               {"quality", d.quality}, {"error", d.error},
                               {"width", d.spec.value("width", d.clip.width)},
                               {"height", d.spec.value("height", d.clip.height)},
                               {"frame_count", d.clip.ends.size()}, {"frame_index", d.frameIndex}});
        }
        output["runtime"] = std::move(runtime);
    }
    return true;
}

void registerDynamicTextures(ModuleRegistry& registry) {
    ModuleHooks hooks;
    hooks.module = moduleName;
    hooks.display_name = "Dynamic Textures";
    hooks.description = "Live scopes, camera preview, MP4, GIF, sprite sheets and PNG sequences.";
    hooks.auto_enable_design_keys = {section};
    hooks.optional = false;
    hooks.live_tick = tick;
    hooks.publish = [](Backend::IBackend*, std::vector<std::uint16_t>& materials) {
        return collect(materials);
    };
    hooks.before_project_open = [] { state() = State{}; };
    hooks.design_reset = [](bool replaced) {
        if (replaced) {
            state() = State{};
        } else {
            std::string ignored;
            configure(Json::array(), true, ignored);
        }
    };
    hooks.design_save = [](const std::string&, const std::string&) {
        return state().displays.empty() ? Json() : Json{{section, authored()}};
    };
    hooks.design_apply = [](SceneData&, const Json& design,
                            const std::function<void(const std::string&)>& note) {
        std::string error;
        if (design.contains(section) && !configure(design.at(section), true, error)) {
            note(std::string(section) + ": " + error);
        }
    };
    hooks.playtest_stop = [](SceneData&) {
        for (auto& d : state().displays) {
            unbind(d);
            d.elapsed = d.remaining = d.input = d.quality = 0;
            d.frames = 0;
            d.frameIndex = 0;
            if (!d.clip.ends.empty() || d.spec.at("type") == "oscilloscope" ||
                d.spec.at("type") == "camera") {
                d.error.clear();
            }
            std::fill(d.history.begin(), d.history.end(), 0.0f);
        }
    };
    std::string error;
    if (!registry.registerHooks(std::move(hooks), error)) {
        SCENE_LOG_ERROR(std::string(moduleName) + ": " + error);
    }
}
} // namespace Game
