#include "Api/RtApiAuthoringGraph.h"

#include "MaterialGraphApply.h"
#include "MaterialNodesV2.h"
#include "RtApiInternal.h"
#include "RtApiSimGraphAuthoringInternal.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include "Api/RtApiMaterial.h"

namespace rtapi {
namespace {

using json = nlohmann::json;
using NodeSystem::GraphBase;
using NodeSystem::NodeBase;
using NodeSystem::Sim::GraphScope;
using NodeSystem::Sim::SimulationNodeGraph;

void validateKeys(const json& object, std::initializer_list<const char*> keys) {
    if (!object.is_object()) {
        throw std::invalid_argument("expected a JSON object");
    }
    for (const auto& item : object.items()) {
        if (std::find(keys.begin(), keys.end(), item.key()) == keys.end()) {
            throw std::invalid_argument("unknown field: " + item.key());
        }
    }
}

uint32_t indexValue(const json& value) {
    if (!value.is_number_integer() ||
        (!value.is_number_unsigned() && value.get<int64_t>() < 0) ||
        value.get<uint64_t>() > (std::numeric_limits<uint32_t>::max)()) {
        throw std::invalid_argument("node IDs and pin indices must be nonnegative uint32 values");
    }
    return value.get<uint32_t>();
}

float finiteValue(const json& value) {
    if (!value.is_number()) {
        throw std::invalid_argument("expected a number");
    }
    const auto number = value.get<float>();
    if (!std::isfinite(number)) {
        throw std::invalid_argument("expected a finite number in float range");
    }
    return number;
}

bool validMaterialParameter(const json& schema, const json& value) {
    if (schema.is_number_float()) {
        return value.is_number() && std::isfinite(value.get<float>());
    }
    if (schema.is_number_integer()) {
        if (!value.is_number_integer()) {
            return false;
        }
        const auto number = value.get<double>();
        return schema.is_number_unsigned()
            ? number >= 0 && number <= (std::numeric_limits<uint32_t>::max)()
            : number >= (std::numeric_limits<int>::min)() &&
              number <= (std::numeric_limits<int>::max)();
    }
    if (schema.type() != value.type()) {
        return false;
    }
    if (schema.is_object()) {
        for (const auto& item : value.items()) {
            const auto field = schema.find(item.key());
            if (field == schema.end() || !validMaterialParameter(*field, item.value())) {
                return false;
            }
        }
    }
    if (schema.is_array() && !schema.empty()) {
        if (schema.front().is_array()) {
            // A ramp or curve has variable-length rows of a fixed shape.
            return std::all_of(value.begin(), value.end(), [&](const auto& row) {
                return validMaterialParameter(schema.front(), row);
            });
        }
        if (value.size() != schema.size()) {
            return false;
        }
        for (std::size_t i = 0; i < value.size(); ++i) {
            if (!validMaterialParameter(schema[i], value[i])) {
                return false;
            }
        }
    }
    return true;
}

void setMaterialParams(MaterialNodesV2::MaterialNodeBase& node, const json& params) {
    json schema = json::object();
    node.serializeParams(schema);
    std::vector<std::shared_ptr<Texture>> textureReferences;
    std::shared_ptr<Texture> imageReference;
    // Texture references must resolve through the session or project. The
    // persistence loader's generic resolver also accepts arbitrary disk paths.
    for (const auto& item : params.items()) {
        const auto& key = item.key();
        const auto field = schema.find(key);
        if (field == schema.end()) {
            throw std::invalid_argument("unknown material parameter: " + key);
        }
        if (!validMaterialParameter(*field, item.value())) {
            throw std::invalid_argument("invalid material parameter: " + key);
        }
        if (key != "texture" && !key.ends_with("_tex")) {
            continue;
        }
        const auto name = item.value().get<std::string>();
        if (name.empty()) {
            continue;
        }
        const auto textures = MaterialNodesV2::collectSessionTextures();
        const auto found = std::find_if(textures.begin(), textures.end(), [&](const auto& texture) {
            return texture.name == name;
        });
        auto texture = found == textures.end() ? resolveEmbeddedProjectTexture(name)
                                               : found->tex;
        if (!texture) {
            throw std::invalid_argument("texture is not registered in the project: " + name);
        }
        if (key == "texture") {
            imageReference = texture;
        }
        textureReferences.push_back(std::move(texture));
    }
    node.deserializeParams(params);
    if (auto* image = dynamic_cast<MaterialNodesV2::ImageTextureNode*>(&node)) {
        image->setTexture(imageReference);
    }
}

void setSimulationParams(SimulationNodeGraph& graph, uint32_t nodeId, const json& params) {
    // Writing a value enables its override. Apply explicit .use flags last.
    for (const bool useFlags : {false, true}) {
        for (const auto& item : params.items()) {
            const auto& key = item.key();
            const auto& value = item.value();
            if (key.ends_with(".use") != useFlags) {
                continue;
            }
            Result status;
            if (value.is_string()) {
                status = setSimGraphNodeText(graph, nodeId, key, value.get<std::string>());
            } else {
                const float number = value.is_boolean() ? (value.get<bool>() ? 1.0f : 0.0f)
                                                        : finiteValue(value);
                if ((key == "start_frame" || key == "end_frame") &&
                    (static_cast<double>(number) < (std::numeric_limits<int>::min)() ||
                     static_cast<double>(number) > (std::numeric_limits<int>::max)() ||
                     std::trunc(number) != number)) {
                    throw std::invalid_argument(key + " must be an integer in int range");
                }
                status = setSimGraphNodeValue(graph, nodeId, key, number);
            }
            if (!status.ok) {
                throw std::invalid_argument(status.error);
            }
        }
    }
}

json populateGraph(GraphBase& graph, SimulationNodeGraph* simulation, const json& document) {
    validateKeys(document, {"nodes", "links", "pin_version"});
    const auto& nodes = document.at("nodes");
    const auto& links = document.at("links");
    if (!nodes.is_array() || !links.is_array()) {
        throw std::invalid_argument("nodes and links must be arrays");
    }
    const uint32_t pinVersion = simulation ? 1 : 3;
    if (document.contains("pin_version") && indexValue(document.at("pin_version")) != pinVersion) {
        throw std::invalid_argument("expected pin_version " + std::to_string(pinVersion));
    }

    std::unordered_map<uint32_t, NodeBase*> byDocumentId;
    json ids = json::object();
    if (simulation && simulation->ownerNodeId != 0) {
        byDocumentId.emplace(0, graph.getNode(simulation->ownerNodeId));
        ids["0"] = simulation->ownerNodeId;
    }
    for (const auto& spec : nodes) {
        validateKeys(spec, {"id", "type_id", "params", "x", "y"});
        const uint32_t id = indexValue(spec.at("id"));
        if (id == 0 || byDocumentId.contains(id)) {
            throw std::invalid_argument("node id must be positive and unique: " + std::to_string(id));
        }
        const auto type = spec.at("type_id").get<std::string>();
        auto node = NodeSystem::NodeRegistry::instance().create(type);
        auto* materialNode = dynamic_cast<MaterialNodesV2::MaterialNodeBase*>(node.get());
        auto* simNode = dynamic_cast<NodeSystem::Sim::SimNodeBase*>(node.get());
        if ((simulation && !simNode) || (!simulation && !materialNode)) {
            throw std::invalid_argument("node type is unavailable for this graph: " + type);
        }
        auto* raw = graph.registerNode(std::move(node));
        byDocumentId.emplace(id, raw);
        ids[std::to_string(id)] = raw->id;
        if (spec.contains("x")) {
            raw->x = finiteValue(spec.at("x"));
        }
        if (spec.contains("y")) {
            raw->y = finiteValue(spec.at("y"));
        }
        if (spec.contains("params")) {
            const auto& params = spec.at("params");
            if (!params.is_object()) {
                throw std::invalid_argument("node params must be an object");
            }
            if (simulation) {
                setSimulationParams(*simulation, raw->id, params);
            } else {
                setMaterialParams(*materialNode, params);
            }
        }
    }

    for (const auto& link : links) {
        validateKeys(link, {"from_node", "from_out", "to_node", "to_in"});
        const auto from = byDocumentId.find(indexValue(link.at("from_node")));
        const auto to = byDocumentId.find(indexValue(link.at("to_node")));
        const auto out = indexValue(link.at("from_out"));
        const auto in = indexValue(link.at("to_in"));
        if (from == byDocumentId.end() || to == byDocumentId.end() ||
            out >= from->second->outputs.size() || in >= to->second->inputs.size()) {
            throw std::invalid_argument("link refers to a missing node or pin");
        }
        const auto count = graph.links.size();
        if (graph.addLink(from->second->outputs[out].id, to->second->inputs[in].id) == 0 ||
            graph.links.size() != count + 1) {
            throw std::invalid_argument("incompatible, cyclic, duplicate or conflicting link");
        }
    }
    graph.markAllDirty();
    return {{"node_ids", std::move(ids)}, {"node_count", graph.nodes.size()},
            {"link_count", graph.links.size()}};
}

Result installMaterialGraph(const std::string& name, const json& document, json& output) {
    auto& manager = MaterialManager::getInstance();
    const auto id = manager.getMaterialID(name);
    auto* surface = id == MaterialManager::INVALID_MATERIAL_ID
        ? nullptr : dynamic_cast<PrincipledBSDF*>(manager.getMaterial(id));
    if (!surface) {
        return Result::fail("material graph requires an existing Principled BSDF material: " + name);
    }
    auto graph = std::make_shared<MaterialNodesV2::MaterialNodeGraphV2>();
    json result = populateGraph(*graph, nullptr, document);
    if (std::count_if(graph->nodes.begin(), graph->nodes.end(), [](const auto& node) {
            return dynamic_cast<const MaterialNodesV2::OutputNode*>(node.get()) != nullptr;
        }) != 1) {
        return Result::fail("material graph requires exactly one Material Output node");
    }

    const auto report = MaterialNodesV2::applyMaterialGraph(
        *g_ctx, *graph, surface, id, /*mark_project_modified=*/true, /*require_valid_volume=*/true);
    if (!report.ok) {
        return Result::fail(report.errors.empty() ? "material graph apply failed"
                                                   : report.errors.front());
    }
    g_ctx->scene.material_node_graphs.insert_or_assign(name, std::move(graph));
    g_ctx->start_render = true;
    result["warnings"] = report.warnings;
    output = std::move(result);
    return Result::success();
}

Result installSimulationGraph(const std::string& scopeText, const std::string& name,
                              const json& document, json& output) {
    GraphScope scope;
    if (!NodeSystem::Sim::parseScope(scopeText, scope)) {
        return Result::fail("simulation graph scope must be object, domain or world");
    }
    if (scope == GraphScope::World && !name.empty()) {
        return Result::fail("world simulation graph name must be empty");
    }
    const auto owner = validateSimGraphOwner(scope, name);
    if (!owner.ok) {
        return owner;
    }
    auto graph = NodeSystem::Sim::makeScopedGraph(scope, name);
    auto result = populateGraph(*graph, graph.get(), document);
    auto& scene = g_ctx->scene;
    switch (scope) {
    case GraphScope::Object:
        scene.simulation_object_graphs.insert_or_assign(name, std::move(graph));
        break;
    case GraphScope::Domain:
        scene.simulation_domain_graphs.insert_or_assign(name, std::move(graph));
        break;
    case GraphScope::World:
        scene.simulation_world_graph = std::move(graph);
        break;
    }
    output = std::move(result);
    return Result::success();
}

} // namespace

Result applyGraphJson(const std::string& graphType, const std::string& graphName,
                      const std::string& scope, const json& document, json& output) {
    output = nullptr;
    if (!g_ctx) {
        return notBound();
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        if (graphType == "material" && scope.empty()) {
            return installMaterialGraph(graphName, document, output);
        }
        if (graphType == "simulation") {
            return installSimulationGraph(scope, graphName, document, output);
        }
        return Result::fail("expected material without a scope, or simulation with a scope");
    } catch (const json::exception& error) {
        return Result::fail("invalid graph document: " + std::string(error.what()));
    } catch (const std::invalid_argument& error) {
        return Result::fail("invalid graph document: " + std::string(error.what()));
    }
}

} // namespace rtapi
