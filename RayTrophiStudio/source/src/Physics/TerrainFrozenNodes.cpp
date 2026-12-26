#include "TerrainFrozenNodes.h"
#include "TerrainNodesV2.h"
#include "globals.h"
#include "Platform/Platform.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace TerrainNodesV2 {
namespace Frozen {
namespace {

namespace fs = std::filesystem;

constexpr uint64_t kFnvStart = 1469598103934665603ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;
constexpr std::array<char, 4> kMagic = {'R', 'T', 'N', 'F'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kMaxSide = 65536;

uint64_t mix(uint64_t hash, const void* data, size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (; size >= sizeof(uint64_t); size -= sizeof(uint64_t), bytes += sizeof(uint64_t)) {
        uint64_t word = 0;
        std::memcpy(&word, bytes, sizeof(word));
        hash = (hash ^ word) * kFnvPrime;
        hash ^= hash >> 32;
    }
    for (; size > 0; --size, ++bytes) hash = (hash ^ *bytes) * kFnvPrime;
    return hash;
}

uint64_t mix(uint64_t hash, uint64_t value) { return mix(hash, &value, sizeof(value)); }

std::string hex(uint64_t value) {
    char text[17]{};
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
    return text;
}

// Layout, name and publication switches do not change what a node computes.
uint64_t recipeOf(const NodeSystem::GraphBase& graph, const NodeSystem::NodeBase& root) {
    std::unordered_map<uint32_t, uint64_t> done;
    const std::function<uint64_t(const NodeSystem::NodeBase&)> visit =
        [&](const NodeSystem::NodeBase& node) {
            const auto [slot, fresh] = done.emplace(node.id, 0ull);
            if (!fresh) return slot->second;
            nlohmann::json settings;
            if (const auto* terrainNode = dynamic_cast<const TerrainNodeBase*>(&node)) {
                terrainNode->serializeToJson(settings);
            }
            for (const char* key : {"x", "y", "name", "nodeType", "publicationEnabled"}) {
                settings.erase(key);
            }
            const std::string text = settings.dump(
                -1, ' ', false, nlohmann::json::error_handler_t::replace);
            uint64_t hash = mix(kFnvStart, text.data(), text.size());
            hash = mix(hash, node.enabled ? 1ull : 0ull);
            for (size_t i = 0; i < node.inputs.size(); ++i) {
                const NodeSystem::Pin* source = graph.getInputSource(node.inputs[i].id);
                const NodeSystem::NodeBase* owner = source ? graph.getPinOwner(source->id) : nullptr;
                if (!owner) continue;
                size_t output = 0;
                while (output < owner->outputs.size() && owner->outputs[output].id != source->id) ++output;
                hash = mix(mix(mix(hash, i), output), visit(*owner));
            }
            done[node.id] = hash;
            return hash;
        };
    return visit(root);
}

TerrainNodeBase* findNode(TerrainNodeGraphV2& graph, uint32_t nodeId, std::string& error) {
    auto* node = dynamic_cast<TerrainNodeBase*>(graph.getNode(nodeId));
    if (!node) {
        error = "terrain node not found: " + std::to_string(nodeId);
        return nullptr;
    }
    if (graph.isEvaluatingAsync()) {
        error = "terrain evaluation is running";
        return nullptr;
    }
    if (!supports(*node)) {
        error = "only erosion nodes can be frozen, not " + node->getTypeId();
        return nullptr;
    }
    return node;
}

void capture(State& state, std::vector<NodeSystem::Image2DData> images,
             const NodeSystem::GraphBase& graph, const NodeSystem::NodeBase& node) {
    uint64_t hash = kFnvStart;
    for (const auto& image : images) {
        hash = mix(mix(hash, static_cast<uint64_t>(image.width)), static_cast<uint64_t>(image.height));
        hash = mix(hash, image.data->data(), image.data->size() * sizeof(float));
    }
    state.images = std::move(images);
    state.contentId = hex(hash);
    state.recipe = recipeOf(graph, node);
    state.suspended = false;
    state.file.clear();
}

bool writeFile(const State& state, const fs::path& path) {
    std::error_code code;
    if (fs::exists(path, code)) return true;
    fs::path partial = path;
    partial += ".tmp";
    {
        std::ofstream file(partial, std::ios::binary | std::ios::trunc);
        const auto put = [&file](uint32_t value) {
            file.write(reinterpret_cast<const char*>(&value), sizeof(value));
        };
        file.write(kMagic.data(), kMagic.size());
        put(kVersion);
        put(static_cast<uint32_t>(state.images.size()));
        for (const auto& image : state.images) {
            put(static_cast<uint32_t>(image.width));
            put(static_cast<uint32_t>(image.height));
            put(static_cast<uint32_t>(image.channels));
            put(static_cast<uint32_t>(image.semantic));
            put(static_cast<uint32_t>(image.unit));
            file.write(reinterpret_cast<const char*>(image.data->data()),
                       static_cast<std::streamsize>(image.data->size() * sizeof(float)));
        }
        file.close();
        if (!file) {
            fs::remove(partial, code);
            return false;
        }
    }
    fs::rename(partial, path, code);
    if (!code) return true;
    fs::remove(partial, code);
    return false;
}

bool readFile(const fs::path& path, size_t outputs, std::vector<NodeSystem::Image2DData>& images) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return false;
    uint64_t left = static_cast<uint64_t>(file.tellg());
    file.seekg(0);
    const auto take = [&file, &left](void* target, uint64_t size) {
        if (size > left) return false;
        left -= size;
        return static_cast<bool>(file.read(static_cast<char*>(target), static_cast<std::streamsize>(size)));
    };
    std::array<char, 4> magic{};
    uint32_t version = 0;
    uint32_t count = 0;
    if (!take(magic.data(), magic.size()) || magic != kMagic || !take(&version, 4) ||
        version != kVersion || !take(&count, 4) || count != outputs) return false;
    for (uint32_t i = 0; i < count; ++i) {
        std::array<uint32_t, 5> head{};
        if (!take(head.data(), sizeof(head)) || head[0] < 2 || head[1] < 2 ||
            head[0] > kMaxSide || head[1] > kMaxSide || head[2] < 1 || head[2] > 4) return false;
        const uint64_t values = uint64_t{head[0]} * head[1] * head[2];
        if (values * sizeof(float) > left) return false;
        NodeSystem::Image2DData image;
        image.width = static_cast<int>(head[0]);
        image.height = static_cast<int>(head[1]);
        image.channels = static_cast<int>(head[2]);
        image.semantic = static_cast<NodeSystem::ImageSemantic>(head[3]);
        image.unit = static_cast<NodeSystem::ImageUnit>(head[4]);
        image.data = std::make_shared<std::vector<float>>(static_cast<size_t>(values));
        if (!take(image.data->data(), values * sizeof(float))) return false;
        images.push_back(std::move(image));
    }
    return left == 0;
}

// Files named by the previous save stay until the save after it, so the project
// file on disk never points at a map that is already gone.
std::map<std::string, std::set<std::string>>& previousFiles() {
    static std::map<std::string, std::set<std::string>> files;
    return files;
}

void removeUnused(const std::string& directory, const std::string& prefix,
                  const std::set<std::string>& current) {
    const std::string key = (fs::path(directory) / prefix).string();
    const auto known = previousFiles().find(key);
    if (known != previousFiles().end()) {
        // Only files this session wrote or loaded are ever removed.
        for (const std::string& name : known->second) {
            if (current.count(name) != 0) continue;
            std::error_code code;
            fs::remove(fs::path(directory) / name, code);
        }
    }
}

} // namespace

uint64_t State::bytes() const {
    uint64_t total = 0;
    for (const auto& image : images) {
        if (image.data) total += image.data->size() * sizeof(float);
    }
    return total;
}

bool supports(const NodeSystem::NodeBase& node) {
    const std::string type = node.getTypeId();
    return type == "TerrainV2.HydraulicErosion" || type == "TerrainV2.ThermalErosion" ||
           type == "TerrainV2.FluvialErosion" || type == "TerrainV2.WindErosion";
}

const char* stateName(const TerrainNodeBase& node) {
    if (!node.frozen) return "live";
    if (node.frozen->images.empty()) return "pending";
    return node.frozen->suspended ? "suspended" : "frozen";
}

bool recipeChanged(const TerrainNodeGraphV2& graph, const TerrainNodeBase& node) {
    return node.frozen && !node.frozen->images.empty() &&
           recipeOf(graph, node) != node.frozen->recipe;
}

bool freeze(TerrainNodeGraphV2& graph, uint32_t nodeId, std::string& error) {
    TerrainNodeBase* node = findNode(graph, nodeId, error);
    if (!node) return false;
    auto state = std::make_shared<State>();
    if (!node->frozen) {
        std::vector<NodeSystem::Image2DData> images(node->outputs.size());
        bool complete = !images.empty();
        for (size_t i = 0; i < images.size() && complete; ++i) {
            complete = graph.getCachedImageOutput(nodeId, static_cast<int>(i), images[i]);
        }
        if (complete) capture(*state, std::move(images), graph, *node);
    }
    node->frozen = std::move(state);
    graph.markDirtyDownstream(nodeId);
    return true;
}

bool thaw(TerrainNodeGraphV2& graph, uint32_t nodeId, std::string& error) {
    TerrainNodeBase* node = findNode(graph, nodeId, error);
    if (!node) return false;
    if (!node->frozen) return true;
    node->frozen.reset();
    graph.markDirtyDownstream(nodeId);
    return true;
}

void fieldResolutionChanged(TerrainNodeGraphV2& graph, int width, int height) {
    for (const auto& item : graph.nodes) {
        auto* node = dynamic_cast<TerrainNodeBase*>(item.get());
        if (!node || !node->frozen || node->frozen->images.empty()) continue;
        const auto& image = node->frozen->images.front();
        node->frozen->suspended = image.width != width || image.height != height;
        if (node->frozen->suspended) {
            SCENE_LOG_WARN("[Terrain Freeze] Node " + std::to_string(node->id) + " was frozen at " +
                           std::to_string(image.width) + "x" + std::to_string(image.height) +
                           "; it runs live at the new field resolution. Freeze it again.");
        }
    }
}

nlohmann::json save(TerrainNodeGraphV2& graph, const std::string& directory,
                    const std::string& filePrefix) {
    nlohmann::json result = nlohmann::json::array();
    std::set<std::string> current;
    for (const auto& item : graph.nodes) {
        auto* node = dynamic_cast<TerrainNodeBase*>(item.get());
        if (!node || !node->frozen) continue;
        State& state = *node->frozen;
        nlohmann::json entry = {{"node", node->id}, {"type", node->getTypeId()}};
        if (!state.images.empty()) {
            const std::string name =
                filePrefix + std::to_string(node->id) + "_" + state.contentId + ".rtnf";
            if (writeFile(state, fs::path(directory) / name)) {
                state.file = name;
            } else {
                SCENE_LOG_ERROR("[Terrain Freeze] Could not write " + name +
                                "; the node will be computed again when the project opens.");
            }
            current.insert(name);
            entry["file"] = name;
            entry["content"] = state.contentId;
            entry["recipe"] = hex(state.recipe);
            entry["suspended"] = state.suspended;
        }
        result.push_back(std::move(entry));
    }
    removeUnused(directory, filePrefix, current);
    previousFiles()[(fs::path(directory) / filePrefix).string()] = std::move(current);
    return result;
}

void load(TerrainNodeGraphV2& graph, const nlohmann::json& saved, const std::string& directory) {
    if (!saved.is_array()) return;
    for (const auto& entry : saved) {
        if (!entry.is_object() || !entry.contains("node") || !entry["node"].is_number_integer()) continue;
        const uint32_t id = entry["node"].get<uint32_t>();
        const auto text = [&entry](const char* key) {
            const auto it = entry.find(key);
            return it != entry.end() && it->is_string() ? it->get<std::string>() : std::string{};
        };
        auto* node = dynamic_cast<TerrainNodeBase*>(graph.getNode(id));
        if (!node || !supports(*node) || node->getTypeId() != text("type")) {
            SCENE_LOG_WARN("[Terrain Freeze] Saved node " + std::to_string(id) + " is not in the graph.");
            continue;
        }
        node->frozen = std::make_shared<State>(); // pending until the maps are in
        const std::string name = text("file");
        if (name.empty()) continue;
        std::vector<NodeSystem::Image2DData> images;
        // A project file must not reach outside its own folder.
        if (fs::path(name).filename().string() != name ||
            !readFile(fs::path(directory) / name, node->outputs.size(), images)) {
            SCENE_LOG_ERROR("[Terrain Freeze] Missing or damaged map " + name +
                            "; the node is computed again and its result may differ.");
            continue;
        }
        State& state = *node->frozen;
        state.images = std::move(images);
        state.contentId = text("content");
        state.recipe = std::strtoull(text("recipe").c_str(), nullptr, 16);
        const auto suspended = entry.find("suspended");
        state.suspended = suspended != entry.end() && suspended->is_boolean() && suspended->get<bool>();
        state.file = name;
        const std::string idPart = std::to_string(id) + "_" + state.contentId + ".rtnf";
        if (name.size() > idPart.size() &&
            name.compare(name.size() - idPart.size(), idPart.size(), idPart) == 0) {
            const std::string prefix = name.substr(0, name.size() - idPart.size());
            previousFiles()[(fs::path(directory) / prefix).string()].insert(name);
        }
        SCENE_LOG_INFO("[Terrain Freeze] Node " + std::to_string(id) + " (" + node->getTypeId() +
                       ") uses its stored result, " + std::to_string(state.bytes() >> 20) + " MB");
    }
}

} // namespace Frozen

// ---------------------------------------------------------------------------
// Node hooks
// ---------------------------------------------------------------------------

bool TerrainNodeBase::holdsStoredOutput() const { return frozen && frozen->active(); }

bool TerrainNodeBase::readStoredOutput(int outputIndex, NodeSystem::EvaluationContext& ctx,
                                       NodeSystem::PinValue& value) {
    if (!holdsStoredOutput() || outputIndex < 0 ||
        outputIndex >= static_cast<int>(frozen->images.size())) return false;
    storedOutputServed(frozen->images, ctx);
    value = frozen->images[static_cast<size_t>(outputIndex)];
    return true;
}

namespace {

// A 4K image is 64 MB, and a big graph makes hundreds. Holding all of them until the end
// took 23 GB while a project opened. Results every reader has finished with leave early.
void releaseFinishedResults(NodeSystem::EvaluationContext& ctx) {
    NodeSystem::GraphBase* graph = ctx.getGraph();
    const size_t budget = static_cast<size_t>(
        (std::max)(512ull << 20, static_cast<unsigned long long>(Platform::systemTotalMemoryBytes() / 16ull)));
    if (!graph || ctx.approximateImageCacheBytes() <= budget) return;

    struct Port { NodeSystem::NodeBase* node; int index; };
    std::unordered_map<uint32_t, Port> ports;
    for (const auto& node : graph->nodes) {
        for (size_t i = 0; i < node->inputs.size(); ++i) ports[node->inputs[i].id] = {node.get(), static_cast<int>(i)};
        for (size_t i = 0; i < node->outputs.size(); ++i) ports[node->outputs[i].id] = {node.get(), static_cast<int>(i)};
    }
    // A clean node that still has to give a lost output would pull its inputs again.
    // Nodes nobody reads from publish on every pass, so only this pass counts for them.
    std::unordered_map<uint32_t, bool> hasReader, complete;
    for (const auto& link : graph->links) {
        const auto from = ports.find(link.startPinId);
        if (from == ports.end()) continue;
        const uint32_t id = from->second.node->id;
        hasReader[id] = true;
        const bool cached = ctx.hasCachedValue(id, from->second.index);
        const auto [it, added] = complete.emplace(id, cached);
        if (!added) it->second = it->second && cached;
    }
    std::unordered_set<uint32_t> releasable;
    for (const auto& [id, read] : hasReader) if (read) releasable.insert(id);
    for (const auto& link : graph->links) {
        const auto from = ports.find(link.startPinId), to = ports.find(link.endPinId);
        if (from == ports.end() || to == ports.end()) continue;
        const NodeSystem::NodeBase& reader = *to->second.node;
        const bool finished =
            ctx.getNodeState(reader.id) == NodeSystem::NodeEvaluationState::Completed ||
            (!reader.dirty && hasReader.count(reader.id) && complete[reader.id]);
        if (!finished) releasable.erase(from->second.node->id);
    }
    if (!releasable.empty()) ctx.enforceImageCacheBudget(budget, 0u, &releasable);
}

} // namespace

void TerrainNodeBase::outputsComputed(NodeSystem::EvaluationContext& ctx) {
    struct ReleaseAfter {
        NodeSystem::EvaluationContext& ctx;
        ~ReleaseAfter() { releaseFinishedResults(ctx); }
    } releaseAfter{ctx};
    if (!frozen || !frozen->images.empty() || ctx.hasErrors() || ctx.isCancelled()) return;
    std::vector<NodeSystem::Image2DData> images;
    for (size_t i = 0; i < outputs.size(); ++i) {
        const NodeSystem::PinValue value = ctx.getCachedValue(id, static_cast<int>(i));
        const auto* image = std::get_if<NodeSystem::Image2DData>(&value);
        if (!image || !image->isValid()) {
            SCENE_LOG_WARN("[Terrain Freeze] Node " + std::to_string(id) +
                           " gave no complete result; it stays pending.");
            return;
        }
        images.push_back(*image);
    }
    if (!images.empty()) Frozen::capture(*frozen, std::move(images), *ctx.getGraph(), *this);
}

// Texture painting reads wear, deposits, flow and sediment from the terrain itself.
void HydraulicErosionNode::storedOutputServed(const std::vector<NodeSystem::Image2DData>& images,
                                              NodeSystem::EvaluationContext& ctx) {
    TerrainContext* context = getTerrainContext(ctx);
    if (!context || !context->terrain || images.size() < 5) return;
    const size_t count = images[0].pixelCount();
    for (const auto& image : images) {
        if (!image.isValid() || image.channels != 1 || image.pixelCount() != count) return;
    }
    const std::vector<float>& discharge = *images[4].data;
    const float highest = *std::max_element(discharge.begin(), discharge.end());
    const float range = std::log1p((std::max)(highest, 0.0f));
    const float scale = range > 1e-12f ? 1.0f / range : 0.0f;
    std::vector<float>& packed = context->terrain->erosionMapRGBA;
    packed.resize(count * 4);
    for (size_t i = 0; i < count; ++i) {
        packed[i * 4] = (*images[1].data)[i];
        packed[i * 4 + 1] = (*images[2].data)[i];
        packed[i * 4 + 2] = std::log1p((std::max)(discharge[i], 0.0f)) * scale;
        packed[i * 4 + 3] = (*images[3].data)[i];
    }
}

void FluvialErosionNode::storedOutputServed(const std::vector<NodeSystem::Image2DData>& images,
                                            NodeSystem::EvaluationContext& ctx) {
    TerrainContext* context = getTerrainContext(ctx);
    if (context && context->terrain && images.size() > 1 && images[1].isValid() &&
        images[1].channels == 4) {
        context->terrain->erosionMapRGBA = *images[1].data;
    }
}

} // namespace TerrainNodesV2
