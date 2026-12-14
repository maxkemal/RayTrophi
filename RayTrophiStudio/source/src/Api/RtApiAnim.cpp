#include "Api/RtApiAnimation.h"
/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          Api/RtApiAnim.cpp
* Author:        Kemal Demirtas
* Date:          July 2026
* License:       MIT
* =========================================================================
*
* Skeletal animation playback facade (Faz 5.6c).
*
* ★SCOPE — playback + parameters only, node-graph topology deliberately left
* out. See the header block in RtApi.h for the evidence; the short version is
* that three playback paths coexist (graph / Ozz / controller), the Ozz runtime
* is a declared future migration that is still a stub, and AnimationNodeGraph
* is not a NodeSystem::GraphBase so rt.nodes cannot reach it without either an
* invasive refactor of a moving system or a second node-scripting dialect.
* Everything exposed here keeps its meaning whichever runtime wins.
*
* Each character owns its own AnimationController (ImportedModelContext::animator).
* This file NEVER touches AnimationController::getInstance() — that singleton
* still exists but a scene has many characters, and driving the global one would
* move whichever character happened to share its state.
*/

#include "RtApiInternal.h"
#include "Animation/RootMotionUnroll.h"
#include "Animation/RigPoseView.h"
#include "Input/ExternalBodyRig.h"
#include <cmath>
#include "ProjectManager.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "AnimationController.h"
#include "AnimationNodes.h"
#include "Api/RtApiNodes.h"

namespace rtapi {
namespace {

// Mirrors the renderer's own choice: the per-character runtime clone is the
// graph that actually evaluates; `graph` is the editor-side original kept as a
// legacy alias. Reading the wrong one reports parameters nothing consumes.
std::shared_ptr<AnimationGraph::AnimationNodeGraph> activeGraphOf(
        const SceneData::ImportedModelContext& ctx) {
    return ctx.runtimeGraph ? ctx.runtimeGraph : ctx.graph;
}

SceneData::ImportedModelContext* findCharacter(const std::string& name) {
    for (auto& ctx : g_ctx->scene.importedModelContexts) {
        if (ctx.importName == name) return &ctx;
    }
    return nullptr;
}

Result requireCharacter(const std::string& name, SceneData::ImportedModelContext*& out) {
    if (!g_ctx) return notBound();
    out = findCharacter(name);
    if (!out) return Result::fail("animated character not found: " + name);
    if (!out->animator)
        return Result::fail("character has no animation controller: " + name);
    return Result::success();
}

Result requireLayer(int layer) {
    // AnimationController::MAX_LAYERS is 4; an out-of-range layer is silently
    // ignored deeper in, which would look like a no-op edit from a script.
    if (layer < 0 || layer > 3)
        return Result::fail("animation layer out of range: " + std::to_string(layer) +
                            " (0..3)");
    return Result::success();
}

AnimCharacterInfo infoFromContext(const SceneData::ImportedModelContext& ctx) {
    AnimCharacterInfo info;
    info.name = ctx.importName;
    info.has_animation = ctx.hasAnimation;
    info.clip_count = ctx.animator ? static_cast<int>(ctx.animator->getAllClips().size()) : 0;
    info.bone_count = static_cast<int>(ctx.weightedBoneCount);
    info.uses_graph = ctx.useAnimGraph;
    info.graph_asset_key = ctx.animGraphAssetKey;
    info.graph_follows_timeline = ctx.animGraphFollowTimeline;
    info.root_motion = ctx.useRootMotion;
    info.root_motion_bone = ctx.rootMotionBone;
    if (ctx.animator && !ctx.animator->getAllClips().empty()) {
        const AnimationClip& clip = ctx.animator->getAllClips().front();
        info.root_motion_resolved_bone = !ctx.rootMotionBone.empty()
            ? ctx.rootMotionBone
            : ctx.animator->findBestRootMotionBone(clip.name);
        info.root_motion_travel_valid = clip.sourceData &&
            RootMotionUnroll::cycleTravel(*clip.sourceData, info.root_motion_resolved_bone,
                                          info.root_motion_cycle_travel);
    }
    info.visible = ctx.visible;
    return info;
}

// A graph parameter written to a character that is not running its graph would
// be stored and never read. Report it instead of pretending it landed.
Result requireGraph(const std::string& character,
                    std::shared_ptr<AnimationGraph::AnimationNodeGraph>& out) {
    SceneData::ImportedModelContext* ctx = nullptr;
    if (Result r = requireCharacter(character, ctx); !r) return r;
    out = activeGraphOf(*ctx);
    if (!out)
        return Result::fail("character has no animation node graph: " + character);
    if (!ctx->useAnimGraph)
        return Result::fail("character is not running its animation graph "
                            "(use_graph is off): " + character);
    return Result::success();
}

} // namespace

std::vector<AnimCharacterInfo> listAnimCharacters() {
    std::vector<AnimCharacterInfo> out;
    if (!g_ctx) return out;
    for (const auto& ctx : g_ctx->scene.importedModelContexts) {
        if (ctx.importName.empty()) continue;
        // ★An ImportedModelContext exists for EVERY import, including a plain static mesh
        // (a cube, a plane) that has no skeleton and therefore no AnimationController. Listing
        // those made `for ch in rt.anim.characters(): rt.anim.clips(ch)` — the obvious way to
        // use this API — fail on an ordinary scene with no animation in it at all. The list
        // means "characters this module can drive", so the controller is the membership test.
        // getAnimCharacter() deliberately stays unfiltered: asking about a named import by
        // hand should still answer, and its info reports has_animation/clip_count honestly.
        if (!ctx.animator) continue;
        out.push_back(infoFromContext(ctx));
    }
    return out;
}

Result getAnimCharacter(const std::string& character, AnimCharacterInfo& out) {
    if (!g_ctx) return notBound();
    SceneData::ImportedModelContext* ctx = findCharacter(character);
    if (!ctx) return Result::fail("animated character not found: " + character);
    out = infoFromContext(*ctx);
    return Result::success();
}

Result listAnimClips(const std::string& character, std::vector<AnimClipInfo>& out) {
    SceneData::ImportedModelContext* ctx = nullptr;
    if (Result r = requireCharacter(character, ctx); !r) return r;
    out.clear();
    for (const AnimationClip& clip : ctx->animator->getAllClips()) {
        AnimClipInfo info;
        info.name = clip.name;
        info.duration_seconds = clip.getDurationInSeconds();
        info.ticks_per_second = clip.ticksPerSecond;
        info.loop = clip.loop;
        info.start_frame = clip.startFrame;
        info.end_frame = clip.endFrame;
        out.push_back(std::move(info));
    }
    return Result::success();
}

// ---------------------------------------------------------------------------
// Raw imported clips. Deliberately NOT routed through a character: these come
// straight off SceneData::animationDataList, which is what the loader wrote and
// what a replacement loader has to reproduce exactly.
// ---------------------------------------------------------------------------
Result listAnimSourceClips(std::vector<AnimSourceClipInfo>& out) {
    out.clear();
    if (!g_ctx) return notBound();

    for (const auto& anim : g_ctx->scene.animationDataList) {
        if (!anim) continue;
        AnimSourceClipInfo info;
        info.name = anim->name;
        info.model_name = anim->modelName;
        info.duration_ticks = anim->duration;
        info.ticks_per_second = anim->ticksPerSecond;
        info.duration_seconds = (anim->ticksPerSecond > 0.0)
            ? (anim->duration / anim->ticksPerSecond) : 0.0;
        info.start_frame = anim->startFrame;
        info.end_frame = anim->endFrame;

        double first = 0.0, last = 0.0;
        bool sawKey = false;
        auto fold = [&](double t) {
            if (!sawKey) { first = last = t; sawKey = true; return; }
            if (t < first) first = t;
            if (t > last)  last = t;
        };

        for (const auto& kv : anim->positionKeys) {
            if (kv.second.empty()) continue;
            info.position_channels++;
            info.position_keys += kv.second.size();
            fold(kv.second.front().time);
            fold(kv.second.back().time);
        }
        for (const auto& kv : anim->rotationKeys) {
            if (kv.second.empty()) continue;
            info.rotation_channels++;
            info.rotation_keys += kv.second.size();
            fold(kv.second.front().time);
            fold(kv.second.back().time);
        }
        for (const auto& kv : anim->scalingKeys) {
            if (kv.second.empty()) continue;
            info.scaling_channels++;
            info.scaling_keys += kv.second.size();
            fold(kv.second.front().time);
            fold(kv.second.back().time);
        }
        // ★ front()/back() assume the keys are time-sorted, which the loader
        // guarantees. If a future reader ever emits unsorted keys this is where
        // it shows up as a first_key_time larger than last_key_time - a visible
        // contradiction rather than silently wrong sampling downstream.
        info.first_key_time = first;
        info.last_key_time = last;
        out.push_back(std::move(info));
    }
    return Result::success();
}

Result listAnimSourceChannels(const std::string& clip_name,
                              std::vector<AnimSourceChannelInfo>& out) {
    out.clear();
    if (!g_ctx) return notBound();

    const AnimationData* target = nullptr;
    for (const auto& anim : g_ctx->scene.animationDataList) {
        if (!anim) continue;
        if (clip_name.empty() || anim->name == clip_name) { target = anim.get(); break; }
    }
    if (!target) {
        return Result::fail(clip_name.empty()
            ? "no imported animation clips in the scene"
            : ("imported animation clip not found: " + clip_name));
    }

    std::map<std::string, AnimSourceChannelInfo> byNode;
    auto slot = [&](const std::string& n) -> AnimSourceChannelInfo& {
        auto it = byNode.find(n);
        if (it != byNode.end()) return it->second;
        AnimSourceChannelInfo fresh;
        fresh.node_name = n;
        return byNode.emplace(n, std::move(fresh)).first->second;
    };
    for (const auto& kv : target->positionKeys) slot(kv.first).position_keys = kv.second.size();
    for (const auto& kv : target->rotationKeys) slot(kv.first).rotation_keys = kv.second.size();
    for (const auto& kv : target->scalingKeys)  slot(kv.first).scaling_keys  = kv.second.size();

    out.reserve(byNode.size());
    for (auto& kv : byNode) out.push_back(std::move(kv.second));   // std::map = sorted by name
    return Result::success();
}

Result playAnimClip(const std::string& character, const std::string& clip,
                    float blend_seconds, int layer) {
    SceneData::ImportedModelContext* ctx = nullptr;
    if (Result r = requireCharacter(character, ctx); !r) return r;
    if (Result r = requireLayer(layer); !r) return r;
    if (!std::isfinite(blend_seconds) || blend_seconds < 0.0f) {
        return Result::fail("blend_seconds must be finite and not negative");
    }
    // play() on an unknown clip is a silent no-op in the controller, which from
    // a script reads as "it worked but nothing moved".
    if (!ctx->animator->getClip(clip))
        return Result::fail("animation clip not found on " + character + ": " + clip);
    if (renderJobActive()) {
        return Result::fail("scene_locked");
    }
    if (Input::externalBodyRigOwns(g_ctx->scene, character)) {
        return Result::fail("character_external_pose_active_clear_first");
    }
    // A layer cannot replace a whole graph pose without a controller base.
    if (ctx->useAnimGraph && layer != 0) {
        return Result::fail("animation_graph_requires_base_layer_play_first");
    }
    if (g_ctx->scene.rigView.edit_mode &&
        g_ctx->scene.rigView.edit_character == character) {
        return Result::fail("rig_edit_mode_active");
    }
    std::string error;
    if (!RigAuthoring::setPoseView(g_ctx->scene, character, "animated", error)) {
        return Result::fail(error);
    }
    // Explicit clip playback selects the existing per-character controller.
    // Keep the authored/runtime graphs intact. Seed a simple graph's clip phase
    // before handing over, so the controller can use its normal crossfade.
    if (ctx->useAnimGraph) {
        if (auto graph = activeGraphOf(*ctx)) {
            const auto status = graph->getPlaybackStatus();
            if (const auto* previous = ctx->animator->getClip(status.clipName)) {
                const float seconds = previous->getDurationInSeconds();
                ctx->animator->play(status.clipName, 0.0f, 0);
                ctx->animator->setTime(status.normalizedTime * seconds, 0);
            }
        }
        ctx->useAnimGraph = false;
    }
    ctx->animator->play(clip, blend_seconds, layer);
    ctx->animator->setPaused(false);
    ctx->restPoseApplied = false;
    return Result::success();
}

Result stopAnimation(const std::string& character, float blend_out_seconds, int layer) {
    SceneData::ImportedModelContext* ctx = nullptr;
    if (Result r = requireCharacter(character, ctx); !r) return r;
    if (Result r = requireLayer(layer); !r) return r;
    if (!std::isfinite(blend_out_seconds) || blend_out_seconds < 0.0f) {
        return Result::fail("blend_out_seconds must be finite and not negative");
    }
    if (ctx->useAnimGraph) {
        return Result::fail("animation_graph_requires_base_layer_play_first");
    }
    ctx->animator->stop(layer, blend_out_seconds);
    return Result::success();
}

Result setAnimPaused(const std::string& character, bool paused) {
    SceneData::ImportedModelContext* ctx = nullptr;
    if (Result r = requireCharacter(character, ctx); !r) return r;
    ctx->animator->setPaused(paused);
    // The graph runs on its own clock, so pausing the controller alone would
    // leave a graph-driven character playing.
    if (auto graph = activeGraphOf(*ctx)) graph->setPlaybackPaused(paused);
    return Result::success();
}

Result setAnimTime(const std::string& character, float seconds, int layer) {
    SceneData::ImportedModelContext* ctx = nullptr;
    if (Result r = requireCharacter(character, ctx); !r) return r;
    if (Result r = requireLayer(layer); !r) return r;
    if (!std::isfinite(seconds) || seconds < 0.0f) {
        return Result::fail("time must be finite and not negative");
    }
    if (ctx->useAnimGraph) {
        return Result::fail("animation_graph_requires_base_layer_play_first");
    }
    ctx->animator->setTime(seconds, layer);
    return Result::success();
}

Result setAnimSpeed(const std::string& character, float speed, int layer) {
    SceneData::ImportedModelContext* ctx = nullptr;
    if (Result r = requireCharacter(character, ctx); !r) return r;
    if (Result r = requireLayer(layer); !r) return r;
    if (!std::isfinite(speed) || speed < 0.0f) {
        return Result::fail("speed must be finite and not negative");
    }
    if (ctx->useAnimGraph) {
        return Result::fail("animation_graph_requires_base_layer_play_first");
    }
    ctx->animator->setSpeed(speed, layer);
    return Result::success();
}

Result setAnimLoop(const std::string& character, bool loop, int layer) {
    SceneData::ImportedModelContext* ctx = nullptr;
    if (Result r = requireCharacter(character, ctx); !r) return r;
    if (Result r = requireLayer(layer); !r) return r;
    ctx->animator->setLoop(loop, layer);
    return Result::success();
}

Result setAnimRootMotion(const std::string& character, bool enabled, const std::string& bone) {
    SceneData::ImportedModelContext* ctx = nullptr;
    if (Result r = requireCharacter(character, ctx); !r) return r;
    if (!bone.empty()) {
        // A bone without translation keys would be accepted and never move:
        // refuse it instead of storing a silent no-op.
        const auto& clips = ctx->animator->getAllClips();
        const bool keyed = !clips.empty() && clips.front().sourceData &&
            clips.front().sourceData->positionKeys.count(bone) != 0;
        if (!keyed)
            return Result::fail("root motion bone has no position keys in the first clip: " + bone);
    }
    ctx->useRootMotion = enabled;
    ctx->rootMotionBone = bone;
    ProjectManager::getInstance().markModified();
    return Result::success();
}

Result getAnimPlayback(const std::string& character, int layer, AnimPlaybackInfo& out) {
    SceneData::ImportedModelContext* ctx = nullptr;
    if (Result r = requireCharacter(character, ctx); !r) return r;
    if (Result r = requireLayer(layer); !r) return r;
    out.layer = layer;
    out.clip = ctx->animator->getCurrentClipName(layer);
    out.playing = ctx->animator->isPlaying(layer);
    out.paused = ctx->animator->isPaused();
    out.blending = ctx->animator->isBlending(layer);
    out.time = ctx->animator->getCurrentTime(layer);
    out.normalized_time = ctx->animator->getNormalizedTime(layer);
    return Result::success();
}

Result setAnimGraphFloat(const std::string& character, const std::string& name, float value) {
    if (name.empty()) return Result::fail("parameter name must not be empty");
    std::shared_ptr<AnimationGraph::AnimationNodeGraph> graph;
    if (Result r = requireGraph(character, graph); !r) return r;
    graph->setFloatParam(name, value);
    return Result::success();
}

Result setAnimGraphBool(const std::string& character, const std::string& name, bool value) {
    if (name.empty()) return Result::fail("parameter name must not be empty");
    std::shared_ptr<AnimationGraph::AnimationNodeGraph> graph;
    if (Result r = requireGraph(character, graph); !r) return r;
    graph->setBoolParam(name, value);
    return Result::success();
}

Result triggerAnimGraphParam(const std::string& character, const std::string& name) {
    if (name.empty()) return Result::fail("parameter name must not be empty");
    std::shared_ptr<AnimationGraph::AnimationNodeGraph> graph;
    if (Result r = requireGraph(character, graph); !r) return r;
    graph->triggerParam(name);
    g_ctx->start_render = true;
    return Result::success();
}

Result getAnimGraphPlayback(const std::string& character, AnimPlaybackInfo& out) {
    std::shared_ptr<AnimationGraph::AnimationNodeGraph> graph;
    if (Result r = requireGraph(character, graph); !r) return r;
    const AnimationGraph::AnimationNodeGraph::PlaybackStatus status = graph->getPlaybackStatus();
    out.clip = status.clipName;
    out.playing = status.isPlaying;
    out.paused = status.isPaused;
    out.blending = false;              // the graph reports blending per node, not globally
    out.normalized_time = status.normalizedTime;
    out.time = 0.0f;                   // graph time is per clip node; not a single value
    out.layer = 0;
    return Result::success();
}

namespace {

const char* conditionName(AnimationGraph::StateMachineNode::Transition::ConditionType t) {
    using C = AnimationGraph::StateMachineNode::Transition::ConditionType;
    switch (t) {
        case C::Bool:          return "bool";
        case C::FloatGreater:  return "float_greater";
        case C::FloatLess:     return "float_less";
        case C::Trigger:       return "trigger";
        case C::None:
        default:               return "none";
    }
}

// Does this state actually have a pose behind it? StateMachineNode::computePose
// resolves a state either through its pose node id or, for older graphs, through
// the input pin sitting at the state's own index. Neither miss is an error at
// runtime: the state just yields an empty pose. Measuring it here is the whole
// point — a disconnected state and a working one are otherwise indistinguishable
// from outside the editor.
bool statePoseIsConnected(AnimationGraph::AnimationNodeGraph& graph,
                          const AnimationGraph::StateMachineNode& sm,
                          size_t stateIndex) {
    const auto& state = sm.states[stateIndex];
    if (state.nodeId != 0) {
        return graph.findNodeById(state.nodeId) != nullptr;
    }
    if (stateIndex >= sm.inputs.size()) return false;
    const uint32_t pinId = sm.inputs[stateIndex].id;
    if (pinId == 0) return false;
    for (const auto& link : graph.links) {
        if (link.endPinId == pinId) return true;
    }
    return false;
}

AnimationGraph::StateMachineNode* findStateMachine(AnimationGraph::AnimationNodeGraph& graph,
                                                   unsigned int nodeId) {
    for (auto& node : graph.nodes) {
        auto* sm = dynamic_cast<AnimationGraph::StateMachineNode*>(node.get());
        if (!sm) continue;
        if (nodeId == 0 || sm->id == nodeId) return sm;
    }
    return nullptr;
}

} // namespace

Result listAnimStateMachines(const std::string& character,
                             std::vector<AnimStateMachineInfo>& out) {
    out.clear();
    std::shared_ptr<AnimationGraph::AnimationNodeGraph> graph;
    if (Result r = requireGraph(character, graph); !r) return r;

    for (auto& node : graph->nodes) {
        auto* sm = dynamic_cast<AnimationGraph::StateMachineNode*>(node.get());
        if (!sm) continue;

        AnimStateMachineInfo info;
        info.node_id = sm->id;
        info.current_state = sm->currentStateName;
        info.target_state = sm->isTransitioning ? sm->targetStateName : std::string{};
        info.transitioning = sm->isTransitioning;
        info.transition_progress = sm->transitionProgress;

        for (size_t i = 0; i < sm->states.size(); ++i) {
            AnimStateMachineStateInfo s;
            s.name = sm->states[i].name;
            s.is_default = sm->states[i].isDefault;
            s.is_current = (sm->states[i].name == sm->currentStateName);
            s.pose_node_id = sm->states[i].nodeId;
            s.pose_connected = statePoseIsConnected(*graph, *sm, i);
            info.states.push_back(std::move(s));
        }

        for (const auto& t : sm->transitions) {
            AnimStateMachineTransitionInfo ti;
            ti.from = t.fromState;
            ti.to = t.toState;
            ti.condition = conditionName(t.conditionType);
            ti.parameter = t.parameterName;
            ti.compare_value = t.compareValue;
            ti.has_exit_time = t.hasExitTime;
            ti.exit_time = t.exitTime;
            ti.blend_time = t.blendTime;
            info.transitions.push_back(std::move(ti));
        }

        info.recent_events = graph->debugTrace.eventLog;
        out.push_back(std::move(info));
    }
    return Result::success();
}

Result forceAnimState(const std::string& character, const std::string& state,
                      unsigned int node_id) {
    if (state.empty()) return Result::fail("state name must not be empty");
    std::shared_ptr<AnimationGraph::AnimationNodeGraph> graph;
    if (Result r = requireGraph(character, graph); !r) return r;

    AnimationGraph::StateMachineNode* sm = findStateMachine(*graph, node_id);
    if (!sm) {
        return Result::fail(node_id == 0
            ? "character's animation graph has no state machine node: " + character
            : "state machine node not found: " + std::to_string(node_id));
    }
    // forceState() is a no-op for an unknown name, which would report success while
    // changing nothing — the "default is not a measurement" failure. Check first.
    const bool known = std::any_of(sm->states.begin(), sm->states.end(),
        [&](const AnimationGraph::StateMachineNode::State& s) { return s.name == state; });
    if (!known) return Result::fail("state machine has no state named: " + state);

    sm->forceState(state);
    return Result::success();
}

} // namespace rtapi
