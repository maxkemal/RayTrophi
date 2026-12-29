#pragma once
/*
* RtApiAnimation.h - rtapi facade, skeletal animation playback and raw imported clips.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Vec3.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rtapi {

// ---------------------------------------------------------------------------
// Skeletal animation playback (Faz 5.6c, implemented in RtApiAnim.cpp).
//
// ⚠️ SCOPE — this is deliberately the PLAYBACK + PARAMETER half only. Animation
// node-graph TOPOLOGY (add/link/remove nodes, state machines, blend spaces) is
// NOT exposed, because the layer underneath it is still moving:
//   * three playback paths coexist (node graph, Ozz runtime, AnimationController)
//     selected by useAnimGraph / preferOzzRuntime, and preferOzzRuntime is true;
//   * the Ozz runtime is a declared future migration and today a stub
//     (buildStubAnimationSet / IntegrationState::StubReady), so the pose and
//     skeleton model can still change underneath a frozen API;
//   * AnimationNodeGraph is NOT a NodeSystem::GraphBase — it owns its own node
//     and link vectors, so rt.nodes cannot address it without either an
//     invasive refactor or a second node-scripting dialect.
// What IS exposed here keeps its meaning whichever runtime wins: characters,
// clips, transport (play/stop/pause/time/speed/loop) and graph parameters.
// Revisit topology once the runtime question is settled and AnimationNodeGraph
// shares the common graph base.
//
// Characters are addressed by import name (ImportedModelContext::importName).
// `layer` indexes the controller's animation layers (0..3); layer 0 is the base
// layer. Not undoable — playback is transport state, like the timeline frame.
// ---------------------------------------------------------------------------
struct AnimCharacterInfo {
    std::string name;                 // import name, the handle for every call
    bool has_animation = false;
    int clip_count = 0;
    int bone_count = 0;               // weighted bones
    bool uses_graph = false;          // node graph instead of the clip controller
    std::string graph_asset_key;
    bool graph_follows_timeline = false;
    bool root_motion = false;
    std::string root_motion_bone;     // empty = auto detect
    // What the runtime actually uses: the override, or the auto-detected bone
    // of the first clip. cycle_travel is that bone's travel over one loop in
    // its parent space (the per-loop step root motion adds); travel_valid is
    // false when the bone has no position keys, i.e. root motion cannot move.
    std::string root_motion_resolved_bone;
    Vec3 root_motion_cycle_travel = Vec3(0.0f, 0.0f, 0.0f);
    bool root_motion_travel_valid = false;
    bool visible = true;
};

struct AnimClipInfo {
    std::string name;
    float duration_seconds = 0.0f;
    float ticks_per_second = 24.0f;
    bool loop = true;
    int start_frame = 0;
    int end_frame = 0;
};
// ---------------------------------------------------------------------------
// RAW IMPORTED CLIPS — SceneData::animationDataList, before any controller.
//
// ★★★ This is the acceptance instrument for replacing the Assimp importer.
// AnimClipInfo above describes what a CHARACTER's AnimationController plays;
// this describes what the LOADER actually produced, which is the thing that has
// to stay identical when the loader is swapped. The brief's acceptance rule is
// "the same .glb must give the same vertex/triangle/joint/CHANNEL counts on the
// old and new path" - without a script-readable channel/key count there is no
// way to state that as a number, and "looks like it still animates" is not a
// measurement.
//
// It is also what makes Faz 0 (the animation KEY TYPE migration) checkable:
// that phase must change nothing, so every count here must be byte-identical
// before and after it.
// ---------------------------------------------------------------------------
struct AnimSourceClipInfo {
    std::string name;
    std::string model_name;         // import prefix this clip came in with
    double   duration_ticks = 0.0;  // AnimationData::duration, in TICKS
    double   ticks_per_second = 0.0;
    double   duration_seconds = 0.0;// derived; 0 when ticks_per_second is 0
    int      start_frame = 0;
    int      end_frame = 0;
    // Channel = one animated node name present in that key map.
    uint64_t position_channels = 0;
    uint64_t rotation_channels = 0;
    uint64_t scaling_channels = 0;
    uint64_t position_keys = 0;     // summed over all channels
    uint64_t rotation_keys = 0;
    uint64_t scaling_keys = 0;
    double   first_key_time = 0.0;  // min key time in ticks across all channels
    double   last_key_time = 0.0;   // max key time in ticks
};

// Per-node breakdown, only filled when the caller asks for it: a rigged
// character has hundreds of nodes and the totals above answer most questions.
struct AnimSourceChannelInfo {
    std::string node_name;
    uint64_t position_keys = 0;
    uint64_t rotation_keys = 0;
    uint64_t scaling_keys = 0;
};

Result listAnimSourceClips(std::vector<AnimSourceClipInfo>& out);

// `clip_name` empty = the first clip. Returns channels sorted by node name so
// two runs are diffable without post-processing.
Result listAnimSourceChannels(const std::string& clip_name,
                              std::vector<AnimSourceChannelInfo>& out);

struct AnimPlaybackInfo {
    std::string clip;
    bool playing = false;
    bool paused = false;
    bool blending = false;
    float time = 0.0f;                // seconds into the clip
    float normalized_time = 0.0f;     // 0..1
    int layer = 0;
};

// Characters this module can actually DRIVE — imports that own an AnimationController.
// A static mesh import (cube, plane) also has an ImportedModelContext but no controller, and
// listing those made the obvious loop over characters() fail on scenes with no animation.
// getAnimCharacter() below is deliberately unfiltered: a name asked for by hand still answers.
std::vector<AnimCharacterInfo> listAnimCharacters();
Result getAnimCharacter(const std::string& character, AnimCharacterInfo& out);
Result listAnimClips(const std::string& character, std::vector<AnimClipInfo>& out);

Result playAnimClip(const std::string& character, const std::string& clip,
                    float blend_seconds = 0.3f, int layer = 0);
Result stopAnimation(const std::string& character, float blend_out_seconds = 0.3f,
                     int layer = 0);
Result setAnimPaused(const std::string& character, bool paused);
Result setAnimTime(const std::string& character, float seconds, int layer = 0);
Result setAnimSpeed(const std::string& character, float speed, int layer = 0);
Result setAnimLoop(const std::string& character, bool loop, int layer = 0);
// Root motion unrolls a looping clip: the root bone gains completed_loops *
// cycle_travel, derived from the clip time (deterministic on the timeline);
// the object's transform is never moved. bone empty = auto detect.
Result setAnimRootMotion(const std::string& character, bool enabled, const std::string& bone);
// `layer` indexes the controller's animation layers (0..3); layer 0 is the base layer.
Result getAnimPlayback(const std::string& character, int layer, AnimPlaybackInfo& out);

// ---------------------------------------------------------------------------
// Unified Control Rig API (K1, implemented in RtApiControl.cpp).
// Drives the existing IKControl / NodeHierarchy / RigDrivenControl solvers.
// ---------------------------------------------------------------------------
Result listRigControlRig(const std::string& character, std::string& jsonOut);
Result getRigControl(const std::string& character, const std::string& controlId,
                     std::string& jsonOut);
Result setRigControl(const std::string& character, const std::string& controlId,
                     const std::string& valueJson, std::string& jsonOut);
Result selectRigControl(const std::string& character, const std::string& controlId,
                        bool addToSelection, std::string& jsonOut);
Result resetRigControl(const std::string& character, const std::string& controlId,
                       std::string& jsonOut);
Result mirrorRigControl(const std::string& character, const std::string& controlId,
                        std::string& jsonOut);
// K3a: authoritative Character Studio stage/step switcher in core.
Result setRigStudioStage(const std::string& stage, const std::string& step,
                         std::string& jsonOut);

// Graph parameters drive the character's animation node graph (its Parameter
// nodes and state-machine transition conditions). They are only meaningful for
// a character whose uses_graph is true; setting them on a clip-driven character
// is reported rather than silently ignored.
Result setAnimGraphFloat(const std::string& character, const std::string& name, float value);
Result setAnimGraphBool(const std::string& character, const std::string& name, bool value);
Result triggerAnimGraphParam(const std::string& character, const std::string& name);
Result getAnimGraphPlayback(const std::string& character, AnimPlaybackInfo& out);

// ★A state machine's LIVE state used to be visible ONLY in the AnimGraph panel,
// which makes the whole node class untestable: a machine pinned to its default
// state, a machine with no transitions authored, and a machine whose state
// inputs are disconnected all look identical from outside (the character just
// keeps playing one clip, or stops). These read the RUNTIME graph — the clone
// the renderer actually evaluates — so a script can assert on what ran, not on
// what the editor asset says should run.
struct AnimStateMachineTransitionInfo {
    std::string from;
    std::string to;
    std::string condition;        // "none" | "bool" | "float_greater" | "float_less" | "trigger"
    std::string parameter;
    float compare_value = 0.0f;
    bool has_exit_time = true;
    float exit_time = 0.9f;
    float blend_time = 0.3f;
};

struct AnimStateMachineStateInfo {
    std::string name;
    bool is_default = false;
    bool is_current = false;
    // A state's pose comes from the node it names, or — for graphs authored before
    // states carried a node id — from the input pin at the state's own index.
    // pose_connected == false means the state evaluates to an EMPTY pose: the
    // character freezes at its last pose and nothing is logged. That is the single
    // most useful bit here, so it is measured rather than assumed.
    unsigned int pose_node_id = 0;
    bool pose_connected = false;
};

struct AnimStateMachineInfo {
    unsigned int node_id = 0;
    std::string current_state;
    std::string target_state;     // empty unless transitioning
    bool transitioning = false;
    float transition_progress = 0.0f;   // 0..1 across the transition's blend time
    std::vector<AnimStateMachineStateInfo> states;
    std::vector<AnimStateMachineTransitionInfo> transitions;
    std::vector<std::string> recent_events;   // newest last; from the graph debug trace
};

Result listAnimStateMachines(const std::string& character,
                             std::vector<AnimStateMachineInfo>& out);

// Jump a state machine straight to `state`, cancelling any running transition —
// the scripted twin of clicking a state in the State Machine panel. node_id 0
// means the character's first state machine.
Result forceAnimState(const std::string& character, const std::string& state,
                      unsigned int node_id = 0);

// ---------------------------------------------------------------------------
// Property keys: material, world, terrain and water data on scene.timeline
// (RtApiPropertyKeys.cpp). Transform keys are insertKeyframe in RtApiScene.h.
//
// kind      target                                      timeline track
// material  object name; `material` picks one of its    the object's name
//           materials (default: the first)
// world     ignored                                     "World"
// terrain   terrain name                                the terrain's name
// water     V3 water surface id or name                 "Water_<id>"
//
// A key stores the scene's current values, like the panel buttons; `values`
// overrides them. Playback applies a key when the playhead reaches another
// frame, not at the moment it is inserted. Not undoable, like insertKeyframe.
// ---------------------------------------------------------------------------
struct PropertyKeyValue {
    std::string property;
    std::vector<float> value;         // 1 number, or 3 for a colour / direction
};

struct PropertyKeyRequest {
    std::string kind;
    std::string target;
    int frame = 0;
    std::string material;                    // kind "material" only
    std::vector<std::string> properties;     // property or group names; empty: see each call
    std::vector<PropertyKeyValue> values;    // insert only
};

struct PropertyKeyInfo {
    std::string kind;
    std::string track;
    int frame = 0;
    std::string material;                    // kind "material" only
    std::vector<PropertyKeyValue> values;    // keyed properties only
    std::string clouds_json;                 // kind "world" with the clouds group keyed
    // kind "terrain": the key is a whole height field, reported as numbers.
    int width = 0;
    int height = 0;
    float height_min = 0.0f;
    float height_max = 0.0f;
    float height_mean = 0.0f;
    uint64_t bytes = 0;
};

struct KeyablePropertyInfo {
    std::string name;
    std::string group;                // properties of one group are keyed together
    int components = 1;
    bool accepts_value = true;        // false: only the current state can be keyed
};

struct KeyableInfo {
    std::string kind;
    std::vector<std::string> targets; // names accepted by insertPropertyKey now
    std::vector<KeyablePropertyInfo> properties;
};

// Every kind, its targets in this scene and the properties it can key.
Result listKeyable(std::vector<KeyableInfo>& out);

// Empty properties and values: material, terrain and water key everything;
// world must name what it keys. An existing key at the frame keeps its other data.
Result insertPropertyKey(const PropertyKeyRequest& request, PropertyKeyInfo& out);

// Empty properties remove the whole kind from that frame; other kinds on the
// same key stay. material and terrain keys can only be removed whole.
// out_remaining: whether the frame still has a key of this kind.
Result removePropertyKey(const PropertyKeyRequest& request, bool& out_remaining);

// Empty target lists every track of the kind.
Result listPropertyKeys(const std::string& kind, const std::string& target,
                        std::vector<PropertyKeyInfo>& out);

} // namespace rtapi
