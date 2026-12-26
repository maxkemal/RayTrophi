#include "RecipeBake.h"
#include "SourceChecks.h"
#include "../ModelSpec.h"
#include <atomic>
#include <chrono>
#include "CreatureEditLayer.h"
#include "stb_image.h"
#include "stb_image_write.h"
#include <cstring>
#include <mutex>

namespace Fauna::Authoring {
namespace fs = std::filesystem;

bool buildRecipeSurface(const Family& family, const Recipe& resolved, bool quick,
                        CreatureSource& source, std::string& error) {
    // One entry per quality. Never hold the lock during skinning or texture generation.
    struct Entry {
        nlohmann::json geometry;
        std::shared_ptr<const CreatureSource> source;
    };
    static std::mutex mutex;
    static Entry entries[2];
    auto key = recipeJson(resolved);
    for (const auto& field : family.parameters()) {
        if (field.type == Parameter::Type::Colour) {
            key["params"].erase(field.id);
        }
    }
    key["params"].erase("pattern");
    std::shared_ptr<const CreatureSource> hit;
    {
        std::lock_guard guard(mutex);
        if (entries[quick].geometry == key) {
            hit = entries[quick].source;
        }
    }
    if (hit) {
        source = *hit;
        return resolved.plan == BodyPlan::Quadruped
            ? repaintQuadruped(resolved, quick, source, error)
            : family.repaint(resolved, source, error);
    }
    const bool draft = quick && resolved.plan == BodyPlan::Quadruped;
    if (!(draft ? draftQuadruped(resolved, source, error)
                : family.build(resolved, source, error))) {
        return false;
    }
    auto snapshot = std::make_shared<const CreatureSource>(source);
    std::lock_guard guard(mutex);
    entries[quick] = {std::move(key), std::move(snapshot)};
    return true;
}

// The full editable stack stays in the catalog. Player only needs its composited albedo.
bool storePaintAtlas(const Image& image, nlohmann::json& edits, std::string& error) {
    std::string hex;
    auto write = [](void* context, void* data, int length) {
        constexpr char digits[] = "0123456789abcdef";
        auto& dst = *static_cast<std::string*>(context);
        const auto* bytes = static_cast<const unsigned char*>(data);
        for (int i = 0; i < length; ++i) {
            dst += digits[bytes[i] >> 4];
            dst += digits[bytes[i] & 15];
        }
    };
    if (!stbi_write_png_to_func(write, &hex, image.width, image.height, 4,
                                image.rgba.data(), image.width * 4)) {
        error = "model.edits: failed to encode base colour";
        return false;
    }
    edits["albedo_png"] = std::move(hex);
    return true;
}

namespace {
bool restoreAtlas(const nlohmann::json& value, Image& image) {
    if (!value.is_string()) {
        return false;
    }
    const auto& hex = value.get_ref<const std::string&>();
    if (hex.size() < 66 || hex.size() % 2 || hex.size() > 40 * 1024 * 1024) {
        return false;
    }
    std::vector<unsigned char> bytes(hex.size() / 2);
    for (size_t i = 0; i < hex.size(); ++i) {
        const auto c = hex[i];
        const int n = c >= '0' && c <= '9' ? c - '0' :
                      c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (n < 0) {
            return false;
        }
        bytes[i / 2] = static_cast<unsigned char>(bytes[i / 2] * 16 + n);
    }
    int w, h, channels;
    if (std::memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8) ||
        !stbi_info_from_memory(bytes.data(), int(bytes.size()), &w, &h, &channels) ||
        w < 1 || w > 2048 || w != h || channels != 4) {
        return false;
    }
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> pixels(
        stbi_load_from_memory(bytes.data(), int(bytes.size()), &w, &h, &channels, 4),
        stbi_image_free);
    if (!pixels) {
        return false;
    }
    image.width = w;
    image.height = h;
    image.rgba.assign(pixels.get(), pixels.get() + size_t(w) * h * 4);
    return true;
}
} // namespace

bool RecipeFiles::create(std::string &error) {
    if (!folder.empty()) {
        error = "recipe: staging already in use";
        return false;
    }
    static std::atomic<uint64_t> serial{0};
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = fs::temp_directory_path();
    for (unsigned i = 0; i < 16; ++i) {
        auto path = root / ("rt_creature_" + std::to_string(tick) + "_" +
                            std::to_string(serial.fetch_add(1)));
        if (fs::create_directory(path)) {
            folder = std::move(path);
            return true;
        }
    }
    error = "recipe: temporary directory unavailable";
    return false;
}

RecipeFiles::~RecipeFiles() {
    if (!folder.empty()) {
        std::error_code ec;
        for (const char *file : {"0.glb", "1.glb", "2.glb"}) {
            fs::remove(folder / file, ec);
        }
        fs::remove(folder, ec);
    }
}

bool RecipeFiles::prepare(const ModelSpec &input, ModelSpec &output, std::string &error) {
    try {
        Recipe r;
        if (!input.recipe) {
            error = "model.recipe: required";
            return false;
        }
        if (!parseRecipe(*input.recipe, r, error)) {
            return false;
        }
        for (auto *family : families()) {
            if (family->plan() != r.plan) {
                continue;
            }
            const nlohmann::json provenance = {{"recipe", recipeJson(r)},
                                               {"version", family->version()}};
            CreatureSource source;
            if (!resolveMix(*family, r, error) || !buildRecipeSurface(*family, r, false, source, error) ||
                !checkSource(source, r.plan, error) || !create(error)) {
                return false;
            }
            if (input.edits) {
                EditSurface surface;
                std::vector<std::string> warnings;
                if (!makeEditSurface(source, planNames[size_t(r.plan)], surface, error)) {
                    return false;
                }
                const auto* active = activeEdits(*input.edits, surface.layout, error);
                if (!active || !applySculpt(surface, *active, warnings, error)) {
                    return false;
                }
                if (compatibleAtlas(active->at("layout"), surface.layout) &&
                    active->contains("albedo_png") &&
                    !restoreAtlas(active->at("albedo_png"), surface.source.images.front())) {
                    error = "model.edits: invalid albedo_png";
                    return false;
                }
                source = std::move(surface.source);
            }
            ModelSpec next = input;
            next.edits.reset();
            next.recipe.reset();
            next.path = (folder / "0.glb").string();
            next.lods = {"1.glb", "2.glb"};
            for (unsigned i = 0; i < 3; ++i) {
                const auto file = folder / (std::to_string(i) + ".glb");
                if (!writeRecipeLevel(source, i, file.string(), provenance, error)) {
                    return false;
                }
            }
            for (const auto &track : source.clips) {
                if (track.clip == Clip::Walk) {
                    next.walkStride = track.strideM;
                } else if (track.clip == Clip::Run) {
                    next.runStride = track.strideM;
                }
            }
            output = std::move(next);
            return true;
        }
        error = "recipe.plan: unavailable";
    } catch (const std::exception &ex) {
        error = ex.what();
    }
    return false;
}

bool RecipeFiles::stage(const CreatureSource& source, unsigned level, std::string& path,
                        std::string& error) {
    try {
        if (level >= source.levels.size()) {
            error = "level";
            return false;
        }
        if (!create(error)) {
            return false;
        }
        path = (folder / "0.glb").string();
        return writeCreatureGlb(source, level, path, error);
    } catch (const std::exception &ex) {
        error = ex.what();
        return false;
    }
}

bool RecipeFiles::bake(const CreatureSource &source, unsigned level, const BakeSettings &settings,
                       CreatureModel &out, std::string &error) {
    std::string path;
    return stage(source, level, path, error) && Fauna::bakeCreature(path, settings, out, error);
}

bool bakeCreature(const CreatureSource &source, unsigned level, const BakeSettings &settings,
                  CreatureModel &out, std::string &error) {
    return RecipeFiles{}.bake(source, level, settings, out, error);
}

} // namespace Fauna::Authoring
