/*
 * =========================================================================
 * Project:       RayTrophi Studio
 * File:          Api/RtIpcMethodDescriptors.cpp
 * Date:          August 2026
 * License:       MIT
 * =========================================================================
 * GENERATED FILE - do not edit by hand.
 *
 *   python scripts/gen_ipc_descriptors.py
 *
 * Parameters, types, requiredness, defaults and the security capability are
 * read out of the dispatch sources, so that half cannot drift from the code.
 * Summaries, notes, units, tags and related-method links come from
 * scripts/ipc_descriptor_overlay.json - edit THAT file, then regenerate.
 *
 * A method with no overlay entry is emitted with documented = false. That is
 * deliberate: agent.discover reports documented_coverage from this flag, so an
 * undocumented method shows up as a measured gap instead of as an empty schema
 * that looks complete.
 * =========================================================================
 */

#include "RtIpcMethodRegistry.h"

namespace {

static const MethodParam params_addons_disable[] = {
    {"module_name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_addons_disable = {
    "addons.disable", "addons",
    "Disable an addon module",
    nullptr,
    "write", "Addons", false, "any",
    "addons|disable|plugin|extension",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_addons_disable, 1,
    true
};
static const MethodRegistration reg_addons_disable(desc_addons_disable);

static const MethodParam params_addons_enable[] = {
    {"module_name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_addons_enable = {
    "addons.enable", "addons",
    "Enable an addon module",
    nullptr,
    "write", "Addons", false, "any",
    "addons|enable|plugin|extension",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_addons_enable, 1,
    true
};
static const MethodRegistration reg_addons_enable(desc_addons_enable);

static const MethodDescriptor desc_addons_list = {
    "addons.list", "addons",
    "List the installed addons with their load state",
    nullptr,
    "read", "Read", false, "any",
    "addons|list|plugin|extension",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_addons_list(desc_addons_list);

static const MethodParam params_addons_reload[] = {
    {"module_name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_addons_reload = {
    "addons.reload", "addons",
    "Reload an addon module from disk",
    nullptr,
    "write", "Addons", false, "any",
    "addons|reload|plugin|extension|develop",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_addons_reload, 1,
    true
};
static const MethodRegistration reg_addons_reload(desc_addons_reload);

static const MethodParam params_agent_chat_poll[] = {
    {"agent_id", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_agent_chat_poll = {
    "agent.chat_poll", "agent",
    "Take the user prompts queued in the Agent Chat panel and mark the agent as alive",
    "Polling is also the panel's heartbeat: it shows the agent as online for a few seconds after each call. An agent that blocks on a long model turn should keep polling from a second thread, or the panel reports it offline.",
    "read", "Read", false, "QueuedPrompt[]",
    "agent|chat|poll|prompt|heartbeat",
    "agent.chat_send",
    nullptr, nullptr, nullptr, nullptr,
    params_agent_chat_poll, 1,
    true
};
static const MethodRegistration reg_agent_chat_poll(desc_agent_chat_poll);

static const MethodParam params_agent_chat_send[] = {
    {"sender", "string", true, "Display name shown in the panel, e.g. 'RayTrophi Agent'", nullptr, nullptr, "string", false},
    {"content", "string", true, "Message text", nullptr, nullptr, "string", false},
    {"type", "string", false, "Message kind", "reply", "reply|activity|thought|error", "string", false},
    {"payload", "any", false, "Optional structured data appended to the message", nullptr, nullptr, nullptr, false},
    {"image_base64", "any", false, "Optional base64 image; the panel notes the attachment", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_agent_chat_send = {
    "agent.chat_send", "agent",
    "Post a message into the Studio Agent Chat panel",
    "This WRITES to the user interface, so it needs the AgentChat capability - it is the one agent.* method that is not read-only. Use type='activity' for per-call progress, 'thought' for reasoning, 'error' for failures; the panel colours and filters them separately.",
    "write", "AgentChat", false, "bool",
    "agent|chat|send|message|ui|report|progress",
    "agent.chat_poll",
    nullptr, nullptr, nullptr, nullptr,
    params_agent_chat_send, 5,
    true
};
static const MethodRegistration reg_agent_chat_send(desc_agent_chat_send);

static const MethodParam params_agent_describe[] = {
    {"method", "string", true, "Exact method name, e.g. 'fluid.create_domain'", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_agent_describe = {
    "agent.describe", "agent",
    "Return the full parameter schema, capability and related methods for one IPC method",
    "Parameters come from the dispatch code itself, so they are exact. `documented: false` means the schema is real but nobody has written the prose yet - trust the parameters, be careful with intent.",
    "read", "Read", false, "MethodDescriptor",
    "agent|describe|schema|introspection|parameters",
    "agent.list_methods|agent.get_examples",
    nullptr, nullptr, nullptr, nullptr,
    params_agent_describe, 1,
    true
};
static const MethodRegistration reg_agent_describe(desc_agent_describe);

static const MethodDescriptor desc_agent_discover = {
    "agent.discover", "agent",
    "Identify the application and list every capability domain, agent role and coverage metric",
    "First call for a new agent session. registered_methods is how many methods are dispatched; documented_coverage is the share that carries a hand-written summary. A documented_coverage below 1.0 means agent.describe will answer some methods with parameters but no explanation.",
    "read", "Read", false, "DiscoveryInfo",
    "agent|discover|bootstrap|handshake|capabilities|introspection",
    "agent.list_methods|agent.describe|agent.search_capabilities",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_agent_discover(desc_agent_discover);

static const MethodParam params_agent_get_examples[] = {
    {"method", "string", false, "Method to show examples for, e.g. 'fluid.create_domain'", "", nullptr, "string", false},
    {"workflow", "string", false, "Recipe id from agent.search_capabilities, e.g. 'combustion_setup'", "", nullptr, "string", false},
};
static const MethodDescriptor desc_agent_get_examples = {
    "agent.get_examples", "agent",
    "Return runnable call sequences for a method or a named workflow recipe",
    nullptr,
    "read", "Read", false, "ExampleSet",
    "agent|get|examples|example|sample|recipe",
    "agent.search_capabilities|agent.describe",
    nullptr, nullptr, nullptr, nullptr,
    params_agent_get_examples, 2,
    true
};
static const MethodRegistration reg_agent_get_examples(desc_agent_get_examples);

static const MethodParam params_agent_get_state_summary[] = {
    {"include_probe", "bool", false, "Sample the last viewport frame for luminance and black/NaN fractions. Costs a full-frame scan.", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_agent_get_state_summary = {
    "agent.get_state_summary", "agent",
    "Compact snapshot of scene, lights, camera, timeline and viewport measurement state",
    "On Android Player, runtime.error or runtime.last_open_error contains the startup step and available Vulkan result and adapter details. runtime.startup_log lists up to twelve recent SceneLog warnings/errors on startup failure. The viewport block is a MEASUREMENT and is only present when frame capture is on and a frame exists; when it is absent that means 'not measured', never 'measured zero'. Turn capture on with viewport.capture before relying on it.",
    "read", "Read", false, "StateSummary",
    "agent|get|state|summary|context|snapshot|scene|verify",
    "viewport.status|render.probe|scene.list_objects",
    nullptr, nullptr, nullptr, nullptr,
    params_agent_get_state_summary, 1,
    true
};
static const MethodRegistration reg_agent_get_state_summary(desc_agent_get_state_summary);

static const MethodParam params_agent_list_methods[] = {
    {"domain", "string", false, "Domain to restrict the listing to, e.g. 'fluid'. Omit for every method.", "", nullptr, "string", false},
};
static const MethodDescriptor desc_agent_list_methods = {
    "agent.list_methods", "agent",
    "List every registered IPC method, optionally filtered to one domain",
    "The full list is around 30 KB. Cache it once per session instead of calling it per step.",
    "read", "Read", false, "MethodSummary[]",
    "agent|list|methods|catalogue|introspection",
    "agent.describe|agent.search_capabilities",
    nullptr, nullptr, nullptr, nullptr,
    params_agent_list_methods, 1,
    true
};
static const MethodRegistration reg_agent_list_methods(desc_agent_list_methods);

static const MethodDescriptor desc_agent_roles = {
    "agent.roles", "agent",
    "Describe the manager/controller/worker agent roles and their delegation chain",
    "Informational only. Access is decided by the security capability on the connection token, not by the role an agent claims.",
    "read", "Read", false, "RoleSet",
    "agent|roles|role|hierarchy|delegation|multi-agent",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_agent_roles(desc_agent_roles);

static const MethodParam params_agent_search_capabilities[] = {
    {"query", "string", true, "Plain language goal, e.g. 'make a wooden object burn'", nullptr, nullptr, "string", false},
    {"limit", "int", false, "", "10", nullptr, "number", false},
};
static const MethodDescriptor desc_agent_search_capabilities = {
    "agent.search_capabilities", "agent",
    "Search workflow recipes and method metadata for a plain-language goal",
    "Recipes are the valuable half: each one is an ordered list of calls that is known to work end to end. Prefer following a recipe over assembling calls from the method hits.",
    "read", "Read", false, "SearchResult",
    "agent|search|capabilities|howto|recipe|workflow|goal",
    "agent.get_examples|agent.describe",
    nullptr, nullptr, nullptr, nullptr,
    params_agent_search_capabilities, 2,
    true
};
static const MethodRegistration reg_agent_search_capabilities(desc_agent_search_capabilities);

static const MethodParam params_agent_send_prompt[] = {
    {"content", "string", true, "", nullptr, nullptr, "string", false},
    {"target", "string", true, "", nullptr, nullptr, "string", false},
    {"sender", "string", false, "", "Agent", nullptr, "string", false},
};
static const MethodDescriptor desc_agent_send_prompt = {
    "agent.send_prompt", "agent",
    "Queue a task for another agent to pick up on its next poll, addressed by agent id or 'all'",
    "Returns queued:true, NOT delivered - nothing has run yet and the target agent may never poll. Do not report the work as done on the strength of this call; ask for the result, or check the scene yourself. The target must match the id the other agent polls with (agent.chat_poll agent_id), and 'all' broadcasts.",
    "write", "AgentChat", false, "any",
    "agent|send|prompt|delegate|multi-agent|task|handoff",
    "agent.chat_poll|agent.chat_send|agent.roles",
    nullptr, nullptr, "agent.get_state_summary", nullptr,
    params_agent_send_prompt, 3,
    true
};
static const MethodRegistration reg_agent_send_prompt(desc_agent_send_prompt);

static const MethodParam params_anim_bind_clip[] = {
    {"source_character", "string", true, "Imported source rig name", nullptr, nullptr, "string", true},
    {"source_clip", "string", true, "Canonical clip name owned by source_character", nullptr, nullptr, "string", true},
    {"target_character", "string", true, "Imported destination rig name", nullptr, nullptr, "string", true},
    {"output_name", "string", false, "Optional new unique canonical clip name", "", nullptr, "string", false},
    {"node_map", "any", false, "Optional source unique node name -> target unique node name overrides. Full parent/helper chains must map consistently; unknown nodes and duplicate targets are rejected.", nullptr, nullptr, nullptr, false},
    {"mode", "string", false, "same_rig copies absolute local TRS. rest_basis transfers rest-frame motion deltas for matching parent chains; positive uniform rest/animated scale required.", "same_rig", "[\"['same_rig', 'rest_basis']\"]", "string", false},
    {"translation_scale", "float", false, "Positive world-space translation delta multiplier, at most 10000, only in rest_basis mode. Includes source/target parent rest unit conversion. Does not estimate limb proportions or solve contact.", "1.", nullptr, "number", false},
};
static const MethodDescriptor desc_anim_bind_clip = {
    "anim.bind_clip", "anim",
    "Bake an imported-rig clip onto a target with optional rest-basis retarget conversion and undo",
    "Default same_rig behavior is preserved. Preview runs the same clone/conversion used by bind; ready means mapping and numerical validation passed, not a live visual preview. rest_basis supports matching parent chains, rest-oriented rotation deltas, target rest translation plus scaled motion and relative uniform scale. No IK, contacts, role inference, reparenting or persisted mapping presets.",
    "write", "SceneWrite", true, "ClipBindingReport",
    "anim|bind|clip",
    "anim.preview_clip_binding|anim.clips|anim.source_channels",
    nullptr, nullptr, "anim.clips|anim.source_channels", nullptr,
    params_anim_bind_clip, 7,
    true
};
static const MethodRegistration reg_anim_bind_clip(desc_anim_bind_clip);

static const MethodParam params_anim_character[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_anim_character = {
    "anim.character", "anim",
    "Return one character's animation state",
    "root_motion_resolved_bone is the bone the runtime actually unrolls (override or auto-detected from the first clip); root_motion_cycle_travel is its travel over one loop in parent-space units, and root_motion_travel_valid=false means root motion cannot move this character.",
    "read", "Read", false, "any",
    "anim|character|animation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_character, 1,
    true
};
static const MethodRegistration reg_anim_character(desc_anim_character);

static const MethodDescriptor desc_anim_characters = {
    "anim.characters", "anim",
    "List the animated characters",
    nullptr,
    "read", "Read", false, "any",
    "anim|characters|animation|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_anim_characters(desc_anim_characters);

static const MethodParam params_anim_clear_external_pose[] = {
    {"character", "string", true, "", nullptr, nullptr, nullptr, true},
};
static const MethodDescriptor desc_anim_clear_external_pose = {
    "anim.clear_external_pose", "anim",
    "Release one body-to-rig binding and restore canonical bind-pose geometry",
    "Requires character. Existing authored proxy sets are preserved and resume ordinary rig sampling; disable/delete them explicitly when unwanted. Bindings do not persist across new/open project.",
    "write", "SceneWrite", false, "any",
    "anim|clear|external|pose",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_clear_external_pose, 1,
    true
};
static const MethodRegistration reg_anim_clear_external_pose(desc_anim_clear_external_pose);

static const MethodParam params_anim_clips[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_anim_clips = {
    "anim.clips", "anim",
    "List a character's animation clips with frame ranges and loop flags",
    nullptr,
    "read", "Read", false, "any",
    "anim|clips|animation|clip",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_clips, 1,
    true
};
static const MethodRegistration reg_anim_clips(desc_anim_clips);

static const MethodParam params_anim_delete_character[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_anim_delete_character = {
    "anim.delete_character", "anim",
    "Delete a complete character and its flat mesh parts as one undoable operation",
    "Removes the exact character context, owned bone names without renumbering surviving slots, character animation data, unshared graph asset and targeted kinematic proxy sets. Other characters and source FBX files remain intact. Active external pose bindings must be cleared explicitly first. Character deletion differs from scene.delete, which removes only a mesh node. Undo restores the character and mesh parts, including after save-time compaction.",
    "write", "SceneWrite", false, "any",
    "anim|delete|character",
    "anim.characters|scene.delete|undo|redo",
    nullptr, nullptr, nullptr, nullptr,
    params_anim_delete_character, 1,
    true
};
static const MethodRegistration reg_anim_delete_character(desc_anim_delete_character);

static const MethodDescriptor desc_anim_external_poses = {
    "anim.external_poses", "anim",
    "Read transient body-to-rig mappings, readiness, CPU timings and existing proxy counts",
    "Read-only telemetry. solve_ms/skin_ms are CPU host costs, not GPU or end-to-end latency. Existing domain stamped-cell counters remain physics.collider.proxy_set.solver_stamps. No GPU readback added by this status call.",
    "read", "Read", false, "any",
    "anim|external|poses",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_anim_external_poses(desc_anim_external_poses);

static const MethodParam params_anim_force_state[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"state", "string", true, "", nullptr, nullptr, "string", false},
    {"node_id", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_anim_force_state = {
    "anim.force_state", "anim",
    "Jump a character's state machine straight to a named state",
    "Cancels any running transition. node_id 0 targets the first state machine. An unknown state name is reported, never silently ignored.",
    "write", "SceneWrite", false, "any",
    "anim|force|state|animation|statemachine",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_force_state, 3,
    true
};
static const MethodRegistration reg_anim_force_state(desc_anim_force_state);

static const MethodParam params_anim_graph_status[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_anim_graph_status = {
    "anim.graph_status", "anim",
    "Report a character's animation graph state",
    nullptr,
    "read", "Read", false, "any",
    "anim|graph|status|animation|statemachine",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_graph_status, 1,
    true
};
static const MethodRegistration reg_anim_graph_status(desc_anim_graph_status);

static const MethodParam params_anim_insert_key[] = {
    {"channel", "string", true, "Animated channel", nullptr, "location|rotation|scale", "string", false},
    {"frame", "int", true, "", nullptr, nullptr, "number", false},
    {"object_name", "string", true, "", nullptr, nullptr, "string", false},
    {"value", "vec3", true, "", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_anim_insert_key = {
    "anim.insert_key", "anim",
    "Insert a keyframe on an object channel at a frame",
    nullptr,
    "write", "SceneWrite", false, "any",
    "anim|insert|key|animation|keyframe|channel",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_insert_key, 4,
    true
};
static const MethodRegistration reg_anim_insert_key(desc_anim_insert_key);

static const MethodParam params_anim_list_keys[] = {
    {"object_name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_anim_list_keys = {
    "anim.list_keys", "anim",
    "List an object's keyframes",
    nullptr,
    "read", "Read", false, "any",
    "anim|list|keys|animation|keyframe",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_list_keys, 1,
    true
};
static const MethodRegistration reg_anim_list_keys(desc_anim_list_keys);

static const MethodParam params_anim_play[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"clip", "string", true, "", nullptr, nullptr, "string", false},
    {"blend", "float", false, "", "0.3", nullptr, "number", false},
    {"layer", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_anim_play = {
    "anim.play", "anim",
    "Play a clip through the character controller with a blend time",
    "Shared Studio/Python/IPC service. Base-layer play selects animated pose view, hands graph-driven characters to their existing controller and resumes it. Authored/runtime graph topology is retained; reopen the authored project to restore its saved graph selection. Graph handover seeds the first reported graph clip phase; this is not a blend from an arbitrary composite graph pose. Non-base graph handover is rejected. Invalid clip/layer/blend, active external tracking, Rig Edit/Pose or final render reject before playback changes. Blend must be finite and nonnegative. Controller-only time/speed/stop calls on graph playback return animation_graph_requires_base_layer_play_first. Speed must be finite and nonnegative; time finite and nonnegative. anim.status reports controller state; use anim.graph_status while uses_graph=true. Player supports playback of prepared project clips; FBX import/binding remain Studio authoring operations.",
    "write", "SceneWrite", false, "any",
    "anim|play|animation|clip",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_play, 4,
    true
};
static const MethodRegistration reg_anim_play(desc_anim_play);

static const MethodParam params_anim_preview_clip_binding[] = {
    {"source_character", "string", true, "Imported source rig name", nullptr, nullptr, "string", true},
    {"source_clip", "string", true, "Canonical clip name owned by source_character", nullptr, nullptr, "string", true},
    {"target_character", "string", true, "Imported destination rig name", nullptr, nullptr, "string", true},
    {"node_map", "any", false, "Optional source unique node name -> target unique node name overrides. Full parent/helper chains must map consistently; unknown nodes and duplicate targets are rejected.", nullptr, nullptr, nullptr, false},
    {"mode", "string", false, "same_rig copies absolute local TRS. rest_basis transfers rest-frame motion deltas for matching parent chains; positive uniform rest/animated scale required.", "same_rig", "[\"['same_rig', 'rest_basis']\"]", "string", false},
    {"translation_scale", "float", false, "Positive world-space translation delta multiplier, at most 10000, only in rest_basis mode. Includes source/target parent rest unit conversion. Does not estimate limb proportions or solve contact.", "1.", nullptr, "number", false},
};
static const MethodDescriptor desc_anim_preview_clip_binding = {
    "anim.preview_clip_binding", "anim",
    "Validate imported-rig clip mapping and optional rest-basis retarget conversion without scene mutation",
    "Default same_rig behavior is preserved. Preview runs the same clone/conversion used by bind; ready means mapping and numerical validation passed, not a live visual preview. rest_basis supports matching parent chains, rest-oriented rotation deltas, target rest translation plus scaled motion and relative uniform scale. No IK, contacts, role inference, reparenting or persisted mapping presets.",
    "read", "Read", false, "ClipBindingReport",
    "anim|preview|clip|binding",
    "anim.bind_clip|rig.list_characters|anim.source_clips|anim.source_channels",
    nullptr, nullptr, nullptr, nullptr,
    params_anim_preview_clip_binding, 6,
    true
};
static const MethodRegistration reg_anim_preview_clip_binding(desc_anim_preview_clip_binding);

static const MethodParam params_anim_remove_key[] = {
    {"frame", "int", true, "", nullptr, nullptr, "number", false},
    {"object_name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_anim_remove_key = {
    "anim.remove_key", "anim",
    "Remove an object's keyframe at a frame",
    nullptr,
    "write", "SceneWrite", false, "any",
    "anim|remove|key|animation|keyframe",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_remove_key, 2,
    true
};
static const MethodRegistration reg_anim_remove_key(desc_anim_remove_key);

static const MethodParam params_anim_sample_clip_binding[] = {
    {"source_character", "string", true, "Imported source rig name", nullptr, nullptr, "string", true},
    {"source_clip", "string", true, "Canonical clip name owned by source_character", nullptr, nullptr, "string", true},
    {"target_character", "string", true, "Imported destination rig name", nullptr, nullptr, "string", true},
    {"node_map", "any", false, "Optional source unique node name -> target unique node name overrides. Full parent/helper chains must map consistently; unknown nodes and duplicate targets are rejected.", nullptr, nullptr, nullptr, false},
    {"mode", "string", false, "same_rig copies absolute local TRS. rest_basis transfers rest-frame motion deltas for matching parent chains; positive uniform rest/animated scale required.", "same_rig", "[\"['same_rig', 'rest_basis']\"]", "string", false},
    {"translation_scale", "float", false, "Positive world-space translation delta multiplier, at most 10000, only in rest_basis mode. Includes source/target parent rest unit conversion. Does not estimate limb proportions or solve contact.", "1.", nullptr, "number", false},
    {"time_seconds", "float", false, "Finite nonnegative time in seconds, looped by clip duration. Both skeletons sample the same time.", "0.", nullptr, "number", false},
    {"source_pose_view", "string", false, "", "animated", "['rest', 'animated']", "string", false},
    {"target_pose_view", "string", false, "", "animated", "['rest', 'animated']", "string", false},
};
static const MethodDescriptor desc_anim_sample_clip_binding = {
    "anim.sample_clip_binding", "anim",
    "Sample synchronized source and target model-space skeleton poses without changing scene playback",
    "Uses the same imported-rig mapping/retarget clone as bind. Returns all hierarchy nodes with unique name, parent name and row-major 16-float model-space world_transform. Seconds loop at clip duration using the existing sampler. Incompatible mapping preflight returns binding.ready=false with animated source and target bind fallback; invalid parameters/conversion return named errors. No controller, selection, history or scene mutation. No scene placement or contact IK. Optional source_pose_view and target_pose_view (animated/rest, default animated) independently choose canonical rest or sampled clip for each preview side. Does not change scene rig pose view, binding report or saved clips. Returns source_pose_source and target_pose_source. Invalid selectors return invalid_rig_pose_view.",
    "Read", "Read", false, "ClipPosePreview {binding,time_seconds,duration_seconds,target_pose_source,source[],target[]}",
    "anim|sample|clip|binding",
    "anim.preview_clip_binding|anim.bind_clip|rig.select_bone",
    nullptr, nullptr, nullptr, nullptr,
    params_anim_sample_clip_binding, 9,
    true
};
static const MethodRegistration reg_anim_sample_clip_binding(desc_anim_sample_clip_binding);

static const MethodParam params_anim_set_external_pose[] = {
    {"character", "string", true, "", nullptr, nullptr, nullptr, true},
    {"person_id", "int", true, "", nullptr, nullptr, nullptr, true},
    {"config", "object", true, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_anim_set_external_pose = {
    "anim.set_external_pose", "anim",
    "Bind an existing rig to one tracked body using shared IK, limits and flat skinning",
    "Transient binding, at most ten rigs. character must have hierarchy and authored IK controls; person_id is a nonnegative int32 from input.set_body_poses. config anchor_bone required, anchor_joint defaults pelvis, controls maps IK control names to {joint,pole?} canonical body joint names (1..16 controls); min_confidence 0.1..1 default 0.5, blend 0..1 default 1, teleport_metres 0.1..10 default 1 resets existing proxy motion history on larger anchor jumps. No Jolt world or second proxy system. Existing authored physics.collider.proxy_set consumers read the solved rig pose. Body loss restores visible bind pose and makes that rig's domain proxies unresolved; low-confidence controls mask their descendant bones. Rig revision change requires rebind. No image input; no automatic bone naming or body yaw retarget.",
    "write", "SceneWrite", false, "any",
    "anim|set|external|pose",
    "anim.external_poses|anim.clear_external_pose|input.set_body_poses|physics.collider.proxy_set.sample",
    nullptr, nullptr, nullptr, nullptr,
    params_anim_set_external_pose, 3,
    true
};
static const MethodRegistration reg_anim_set_external_pose(desc_anim_set_external_pose);

static const MethodParam params_anim_set_graph_param[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"value", "bool", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_anim_set_graph_param = {
    "anim.set_graph_param", "anim",
    "Set a float or bool parameter on a character's animation graph",
    nullptr,
    "write", "SceneWrite", false, "any",
    "anim|set|graph|param|animation|parameter",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_set_graph_param, 3,
    true
};
static const MethodRegistration reg_anim_set_graph_param(desc_anim_set_graph_param);

static const MethodParam params_anim_set_loop[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"loop", "bool", true, "", nullptr, nullptr, "bool", false},
    {"layer", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_anim_set_loop = {
    "anim.set_loop", "anim",
    "Set whether a character layer loops",
    nullptr,
    "write", "SceneWrite", false, "any",
    "anim|set|loop|animation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_set_loop, 3,
    true
};
static const MethodRegistration reg_anim_set_loop(desc_anim_set_loop);

static const MethodParam params_anim_set_paused[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"paused", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_anim_set_paused = {
    "anim.set_paused", "anim",
    "Pause or resume a character's animation",
    nullptr,
    "write", "SceneWrite", false, "any",
    "anim|set|paused|animation|pause",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_set_paused, 2,
    true
};
static const MethodRegistration reg_anim_set_paused(desc_anim_set_paused);

static const MethodParam params_anim_set_root_motion[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
    {"bone", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_anim_set_root_motion = {
    "anim.set_root_motion", "anim",
    "Turn root motion on or off for a character and optionally pin its root bone",
    "Root motion unrolls a looping clip: the root bone keeps its in-cycle motion (height included) and gains completed_loops * cycle_travel. Both come from the clip time, so on a timeline-driven graph a scrub or rewind lands on the same pose and position; the object's transform is never moved and its position keys still apply. bone='' auto-detects; a bone with no position keys in the first clip is refused. Verify with anim.character root_motion_resolved_bone / root_motion_cycle_travel.",
    "write", "SceneWrite", false, "any",
    "anim|set|root|motion|animation|root-motion|locomotion|timeline",
    "anim.character|anim.set_loop|timeline.set_frame",
    nullptr, nullptr, nullptr, nullptr,
    params_anim_set_root_motion, 3,
    true
};
static const MethodRegistration reg_anim_set_root_motion(desc_anim_set_root_motion);

static const MethodParam params_anim_set_speed[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"speed", "float", true, "", nullptr, nullptr, "number", false},
    {"layer", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_anim_set_speed = {
    "anim.set_speed", "anim",
    "Set playback speed on a character layer",
    nullptr,
    "write", "SceneWrite", false, "any",
    "anim|set|speed|animation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_set_speed, 3,
    true
};
static const MethodRegistration reg_anim_set_speed(desc_anim_set_speed);

static const MethodParam params_anim_set_time[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"seconds", "float", true, "", nullptr, nullptr, "number", false},
    {"layer", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_anim_set_time = {
    "anim.set_time", "anim",
    "Set playback time in seconds on a character layer",
    nullptr,
    "write", "SceneWrite", false, "any",
    "anim|set|time|animation|scrub",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_set_time, 3,
    true
};
static const MethodRegistration reg_anim_set_time(desc_anim_set_time);

static const MethodParam params_anim_source_channels[] = {
    {"clip", "string", false, "Clip name; empty or omitted uses the first imported clip", "", nullptr, "string", false},
};
static const MethodDescriptor desc_anim_source_channels = {
    "anim.source_channels", "anim",
    "Per-node key counts for one raw imported clip",
    "The breakdown behind anim.source_clips, sorted by node name so two runs diff without post-processing. Kept separate because a rigged character has hundreds of nodes and the clip totals answer most questions; reach for this when the totals match but the pose does not, which means the keys landed on different NODES.",
    "read", "Read", false, "Array of objects with node_name, position_keys, rotation_keys, scaling_keys",
    "anim|source|channels|animation|clip|bones|import|acceptance",
    "anim.source_clips",
    nullptr, nullptr, nullptr, nullptr,
    params_anim_source_channels, 1,
    true
};
static const MethodRegistration reg_anim_source_channels(desc_anim_source_channels);

static const MethodDescriptor desc_anim_source_clips = {
    "anim.source_clips", "anim",
    "List the RAW imported animation clips with channel and key counts",
    "SceneData::animationDataList as the LOADER produced it - not a character's AnimationController state (that is anim.clips). This is the acceptance instrument for replacing the Assimp importer: the same file must yield identical channel and key counts on the old and the new path, and 'it still animates' is not a measurement. A channel is one animated node name; position_keys/rotation_keys/scaling_keys are summed over all channels. Times are in TICKS (duration_ticks, first_key_time, last_key_time); divide by ticks_per_second for seconds. first_key_time > last_key_time would mean a reader emitted unsorted keys - the sampling code assumes time-sorted keys.",
    "read", "Read", false, "Array of objects with name, model_name, duration_ticks, ticks_per_second, duration_seconds, start_frame, end_frame, position_channels, rotation_channels, scaling_channels, position_keys, rotation_keys, scaling_keys, first_key_time, last_key_time",
    "anim|source|clips|animation|clip|import|acceptance|assimp|gltf|channels|keys",
    "anim.source_channels|anim.clips|scene.import_model",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_anim_source_clips(desc_anim_source_clips);

static const MethodParam params_anim_state_machines[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_anim_state_machines = {
    "anim.state_machines", "anim",
    "Report the live state machines of a character's runtime animation graph",
    "Reads the RUNTIME graph clone the renderer evaluates, not the editor asset. Each state carries pose_connected: false means that state resolves to an EMPTY pose, which freezes the character silently instead of erroring.",
    "read", "Read", false, "any",
    "anim|state|machines|animation|statemachine|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_state_machines, 1,
    true
};
static const MethodRegistration reg_anim_state_machines(desc_anim_state_machines);

static const MethodParam params_anim_status[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"layer", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_anim_status = {
    "anim.status", "anim",
    "Report a character layer's playback state",
    nullptr,
    "read", "Read", false, "any",
    "anim|status|animation|progress",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_status, 2,
    true
};
static const MethodRegistration reg_anim_status(desc_anim_status);

static const MethodParam params_anim_stop[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"blend_out", "float", false, "", "0.3", nullptr, "number", false},
    {"layer", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_anim_stop = {
    "anim.stop", "anim",
    "Stop playback on a character layer with a blend-out time",
    nullptr,
    "write", "SceneWrite", false, "any",
    "anim|stop|animation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_stop, 3,
    true
};
static const MethodRegistration reg_anim_stop(desc_anim_stop);

static const MethodParam params_anim_trigger_graph_param[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_anim_trigger_graph_param = {
    "anim.trigger_graph_param", "anim",
    "Fire a trigger parameter on a character's animation graph",
    nullptr,
    "write", "SceneWrite", false, "any",
    "anim|trigger|graph|param|animation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_anim_trigger_graph_param, 2,
    true
};
static const MethodRegistration reg_anim_trigger_graph_param(desc_anim_trigger_graph_param);

static const MethodParam params_attr_list[] = {
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"id", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_attr_list = {
    "attr.list", "attr",
    "List the attribute names that exist for an object/domain/world scope",
    "Unifies the old sim_graph.attributes (domain) and sim_graph.surface_attributes (object) into one surface that also covers world.",
    "read", "Read", false, "any",
    "attr|list|simulation|attributes|discover",
    "attr.stats",
    nullptr, nullptr, nullptr, nullptr,
    params_attr_list, 2,
    true
};
static const MethodRegistration reg_attr_list(desc_attr_list);

static const MethodParam params_attr_stats[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"id", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_attr_stats = {
    "attr.stats", "attr",
    "Measure one named attribute directly: count, min, max, mean",
    "available=false means the attribute could NOT be measured (no live particles, no MSF field, unknown name) - not the same as a value that measured zero. A world field is a single scalar: min/max/mean all read the same number.",
    "read", "Read", false, "any",
    "attr|stats|simulation|attributes|measure",
    "attr.list",
    nullptr, nullptr, nullptr, nullptr,
    params_attr_stats, 3,
    true
};
static const MethodRegistration reg_attr_stats(desc_attr_stats);

static const MethodParam params_batch[] = {
    {"calls", "array", true, "", nullptr, nullptr, nullptr, false},
    {"version", "int", false, "", "1", nullptr, nullptr, false},
    {"include_transaction", "boolean", false, "", "False", nullptr, "bool", false},
    {"ai_title", "string", false, "Studio batch v2. One-line AI Action Card title, up to 160 UTF-8 bytes.", "", nullptr, "string", false},
};
static const MethodDescriptor desc_batch = {
    "batch", "batch",
    "Execute a legacy IPC batch or a Studio atomic authoring batch",
    "Default version 1 runs up to 64 children independently. Studio version 2 accepts up to 512 audited calls with scalar references such as $1.name. Failed v2 batches roll back mutations and preserve undo and redo. With include_transaction=true, v2 returns {results, transaction_id}; transaction_id is an opaque session identifier or null for a read-only batch. A nonempty ai_title implies include_transaction and adds ai_summary on committed edits only. Otherwise the result remains an array. A committed mutation group creates one undo entry. Remote children retain individual authorization.",
    "read", "Read", false, "any",
    "batch|sequence|bulk|transaction",
    "blueprint.apply|prefab.instantiate|scene.add_primitive|scene.create_mesh|scene.object_exists",
    nullptr, nullptr, nullptr, nullptr,
    params_batch, 4,
    true
};
static const MethodRegistration reg_batch(desc_batch);

static const MethodParam params_blueprint_apply[] = {
    {"document", "object", false, "", nullptr, nullptr, nullptr, false},
    {"document_yaml", "string", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_blueprint_apply = {
    "blueprint.apply", "blueprint",
    "Add a WorldBlueprint v1 mesh document as one undoable scene mutation",
    "Studio authoring. Version 1 contains meshes with unique names, finite XYZ positions and zero-based triangle indices. An optional components array attaches canonical Game components to new meshes. Validation precedes scene mutation. Returns created mesh names. Supply exactly one of document (JSON object) or document_yaml (string in the documented YAML subset, see blueprint.from_yaml).",
    "write", "SceneWrite", false, "any",
    "blueprint|apply",
    "prefab.instantiate|undo|redo",
    nullptr, nullptr, nullptr, nullptr,
    params_blueprint_apply, 2,
    true
};
static const MethodRegistration reg_blueprint_apply(desc_blueprint_apply);

static const MethodParam params_blueprint_export[] = {
    {"names", "array", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_blueprint_export = {
    "blueprint.export", "blueprint",
    "Snapshot authored flat meshes as a WorldBlueprint document",
    "Studio. Returns v1 indexed mesh geometry with baked positions for selected exact mesh names in input order, or all eligible meshes in scene order when names is omitted or null. Authored Game component records are included for exported meshes. Derived and terrain meshes are outside this scope. No scene or file mutation.",
    "read", "Read", false, "any",
    "blueprint|export",
    "blueprint.patch|blueprint.apply",
    nullptr, nullptr, nullptr, nullptr,
    params_blueprint_export, 1,
    true
};
static const MethodRegistration reg_blueprint_export(desc_blueprint_export);

static const MethodParam params_blueprint_from_yaml[] = {
    {"yaml", "string", true, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_blueprint_from_yaml = {
    "blueprint.from_yaml", "blueprint",
    "Convert a YAML-subset WorldBlueprint or prefab document to the JSON it feeds the pipeline",
    "Studio. Pure and read-only; accepts block mappings and sequences, flow collections, scalars and quoted strings, comments. Refuses tabs, anchors, aliases, tags, block scalars, duplicate keys and multiple documents with a 'YAML line L:C' error. Limits 1 MiB, depth 32, 2M nodes.",
    "read", "Read", false, "any",
    "blueprint|from|yaml",
    "blueprint.apply|blueprint.patch|prefab.instantiate",
    nullptr, nullptr, nullptr, nullptr,
    params_blueprint_from_yaml, 1,
    true
};
static const MethodRegistration reg_blueprint_from_yaml(desc_blueprint_from_yaml);

static const MethodParam params_blueprint_patch[] = {
    {"document", "object", false, "", nullptr, nullptr, nullptr, false},
    {"document_yaml", "string", false, "", nullptr, nullptr, nullptr, false},
    {"operations", "array", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_blueprint_patch = {
    "blueprint.patch", "blueprint",
    "Apply RFC 6902 operations to a detached WorldBlueprint document",
    "Studio. Accepts up to 128 operations and returns the validated v1 document. Does not change the scene. Call blueprint.apply to add its meshes. Supply exactly one of document or document_yaml (YAML subset string). operations is an array and must be present (it is optional in the signature only so the Python keyword form works).",
    "read", "Read", false, "any",
    "blueprint|patch",
    "blueprint.export|blueprint.apply",
    nullptr, nullptr, nullptr, nullptr,
    params_blueprint_patch, 3,
    true
};
static const MethodRegistration reg_blueprint_patch(desc_blueprint_patch);

static const MethodParam params_camera_dolly[] = {
    {"factor", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_camera_dolly = {
    "camera.dolly", "camera",
    "Move the camera toward or away from the pivot by a distance multiplier (0.5 = half as far)",
    "Takes a MULTIPLIER, not an exponent: 'half as far' is a thing a caller can reason about. DOES NOT WRITE focus_distance - dollying is not refocusing. It used to, which is why a careful focus pull never survived a navigation nudge. In an orthographic camera there is no distance to travel, so this scales ortho_height instead; read camera.get_pivot 'orthographic' before expecting the position to change.",
    "write", "SceneWrite", false, "any",
    "camera|dolly|zoom|navigation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_dolly, 1,
    true
};
static const MethodRegistration reg_camera_dolly(desc_camera_dolly);

static const MethodParam params_camera_frame_selected[] = {
    {"lock_pivot", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_camera_frame_selected = {
    "camera.frame_selected", "camera",
    "Frame the selection's bounding sphere (the numpad '.' gesture) and lock the pivot to it",
    "Fits the bounding sphere to the LIMITING half-angle, so a wide object on a wide viewport is not under-framed. 'lock_pivot' defaults to true: without it the next middle-click re-anchors navigation somewhere else and the framing appears not to have stuck. DOES NOT set focus_distance - framing an object and focusing the lens on it are separate acts; use camera.set_focus_distance or AF. Fails when nothing is selected. Uses the FLAT SoA mesh bounds, not the facade triangle's: asking the facade would frame one triangle of a million-triangle mesh. The lock it arms survives orbit and dolly but NOT a pan - camera.pan deliberately releases it, so re-call this after panning if you want the object back as the anchor.",
    "write", "SceneWrite", false, "any",
    "camera|frame|selected|selection|navigation|pivot",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_frame_selected, 1,
    true
};
static const MethodRegistration reg_camera_frame_selected(desc_camera_frame_selected);

static const MethodDescriptor desc_camera_get = {
    "camera.get", "camera",
    "Return camera position, target, up vector, field of view, focus distance, aperture and the physical exposure state",
    "EXPOSURE IS A RELATIVE MODEL, NOT AN ABSOLUTE PHOTOMETRIC ONE. The textbook formula 1/(1.2*2^EV100) assumes scene radiance in cd/m2; this engine's light intensities are arbitrary, so the multiplier is a ratio against a calibrated baseline (0.00003125) chosen to avoid a black viewport. Do not 'fix' it into the absolute formula - every scene would go black and the symptom would read as 'too dark', not 'wrong formula'. 'iso_value', 'shutter_seconds', 'f_number' and 'exposure_factor' are DERIVED read-only outputs, not settings: a preset INDEX is not a measurement, and exposure_factor is the number actually handed to the shaders. 'aperture' is the depth-of-field dial and does NOT affect exposure; 'fstop_preset_index' is the exposure/lens dial and does NOT affect depth of field. PRIORITY ORDER, and it is the most common reason these dials look dead: the exposure MODE now lives in the post chain, not on the camera. Read post.get_exposure 'mode' - only 'physical' reads ISO/shutter/f-stop; under 'manual' and 'auto_histogram' they are NOT read and the camera term is 1.0. Set it first with post.configure_exposure {\"settings\":{\"mode\":\"physical\"}}. The camera's own auto_exposure / use_physical_exposure flags are LEGACY: syncDisplay forces both in physical mode, so toggling them does not change the Vulkan or Rendered image. These setters still SUCCEED because they really do write the setting - the image not moving is the model's precedence, not a fault. Read camera.get exposure_factor for the multiplier ACTUALLY applied (it is g_display_post.camera_exposure, so it reads 1.0 whenever the mode is not physical). lens_distortion is the applied radial k; auto_lens = Cinema Auto Lens Characteristics currently owns it.",
    "read", "Read", false, "any",
    "camera|get",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_camera_get(desc_camera_get);

static const MethodDescriptor desc_camera_get_lens_weather = {
    "camera.get_lens_weather", "camera",
    "Read active camera glass settings",
    "Rain/snow/ice glass; default off, timeline-driven, Vulkan RT/RayFusion. Temperature inherits the canonical climate at camera altitude. No local glass-temperature setting. See docs/dev/ATMOSPHERE_LENS_WATER.md section 12.",
    "read", "Read", false, "any",
    "camera|get|lens|weather|rain",
    "camera.get_lens_weather|camera.set_lens_weather|camera.reset_lens_weather|camera.sample_lens_weather",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_camera_get_lens_weather(desc_camera_get_lens_weather);

static const MethodDescriptor desc_camera_get_pivot = {
    "camera.get_pivot", "camera",
    "Return the viewport navigation pivot: mode, anchor point, navigation radius and the SEPARATE lens focus distance",
    "THIS IS THE MEASUREMENT THAT PROVES THE TWO DISTANCES ARE APART. Until 2026-09-23 the orbit pivot and the lens focal plane were the same number: Camera::setLookDirection placed 'lookat' at 'focus_dist', so every mouse rotation re-anchored navigation at the focal plane. Pulling focus to 0.5 m collapsed the orbit radius to 0.5 m, and since pan speed and dolly step are both proportional to that radius, the viewport stopped responding - with no error, no log and nothing a screenshot could show. 'nav_distance' is the orbit radius; 'focus_distance' is the depth of field plane. Set camera.set_focus_distance and read this back: nav_distance MUST NOT move. 'mode' is 'free' or 'selection'. 'locked' is whether an anchor is actually armed - in selection mode with nothing selected it reads false, which is the honest answer, not an error. IN SELECTION MODE THE PIVOT IS DERIVED, NOT STORED: it is recomputed from the current selection on every gesture, so it cannot go stale and it follows an animated object for free.",
    "read", "Read", false, "any",
    "camera|get|pivot|orbit|navigation|focus",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_camera_get_pivot(desc_camera_get_pivot);

static const MethodDescriptor desc_camera_list = {
    "camera.list", "camera",
    "Camera registry: how many cameras the scene holds, which index is active, and whether the active camera is registered at all",
    "READ 'active_is_orphan' FIRST. It is true when SceneData::camera points at a camera that is NOT in SceneData::cameras - the scene is being driven through an object the registry never heard of. Any consumer that resolves the view through the LIST rather than through the active pointer then follows a different camera, and the symptom is 'the viewport does not follow my camera' with no error anywhere. Registration happens in exactly three places (ProjectManager::newProject, ProjectManager::openProject, Renderer::create_scene), all via SceneData::setActiveCamera; a camera created outside them is an orphan. 'active' on each entry is POINTER identity, not an index or a value match: two cameras can carry identical numbers and still be different objects, which is precisely the failure this call exists to catch. 'active_index_out_of_range' is reported separately from the orphan flag on purpose - an empty registry and a stale index are different faults, and merging them would hide whichever one is not being looked for. This method is an INSTRUMENT added before the bug it measures was found: three different root causes had been guessed for an unmeasurable question, and all three were wrong.",
    "read", "Read", false, "any",
    "camera|list|registry|binding|diagnostic",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_camera_list(desc_camera_list);

static const MethodParam params_camera_orbit[] = {
    {"pitch", "float", true, "", nullptr, nullptr, "number", false},
    {"yaw", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_camera_orbit = {
    "camera.orbit", "camera",
    "Orbit the camera around the pivot by a world-Y yaw and a camera-right pitch, in degrees",
    "Same body the numpad 4/6/8/2 keys and the mouse drag use. The camera is re-aimed at the pivot: an orbit that does not look at what it turns around is a fly-look wearing an orbit's name. Orbiting leaves an aligned standard view but KEEPS the current projection - orbiting in orthographic stays orthographic.",
    "write", "SceneWrite", false, "any",
    "camera|orbit|navigation|view",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_orbit, 2,
    true
};
static const MethodRegistration reg_camera_orbit(desc_camera_orbit);

static const MethodParam params_camera_pan[] = {
    {"right", "float", true, "", nullptr, nullptr, "number", false},
    {"up", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_camera_pan = {
    "camera.pan", "camera",
    "Slide the camera in world units along its own right and up axes",
    "World METRES, not pixels - screen-correct pixel panning lives in the mouse handler. PANNING RELEASES THE SELECTION LOCK and drops the mode back to 'free', which is the DCC convention: panning AWAY from an object and staying locked TO it are contradictory intentions. The anchor is not lost - effectivePivot() falls back to 'lookat', which travelled with the pan, so orbit and dolly keep working around the point you panned to. Call camera.frame_selected to re-arm the lock. Keeping the lock through a pan was tried first and produced a teleport: the pivot is DERIVED in selection mode, so the next gesture recomputed it back onto the object and the following orbit snapped the view there.",
    "write", "SceneWrite", false, "any",
    "camera|pan|navigation|view",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_pan, 2,
    true
};
static const MethodRegistration reg_camera_pan(desc_camera_pan);

static const MethodDescriptor desc_camera_reset_lens_weather = {
    "camera.reset_lens_weather", "camera",
    "Clear camera glass on its next display pass",
    "Clear liquid, snow and ice together on next display; preserves authored settings.",
    "write", "SceneWrite", false, "any",
    "camera|reset|lens|weather|rain",
    "camera.get_lens_weather|camera.set_lens_weather|camera.reset_lens_weather|camera.sample_lens_weather",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_camera_reset_lens_weather(desc_camera_reset_lens_weather);

static const MethodParam params_camera_sample_lens_weather[] = {
    {"backend", "string", false, "viewport|render; explicit synchronous GPU readback", "viewport", nullptr, "string", false},
};
static const MethodDescriptor desc_camera_sample_lens_weather = {
    "camera.sample_lens_weather", "camera",
    "Measure the selected device camera glass simulation",
    "Synchronous GPU state and optical-field readback. water_volume_m3 includes all phases as liquid-equivalent volume; snow_fraction/ice_fraction are water mass fractions. Includes snow/ice counts, phase volumes and field_max_snow/field_max_ice.",
    "read", "Read", false, "any",
    "camera|sample|lens|weather|rain",
    "camera.get_lens_weather|camera.set_lens_weather|camera.reset_lens_weather|camera.sample_lens_weather",
    nullptr, nullptr, nullptr, nullptr,
    params_camera_sample_lens_weather, 1,
    true
};
static const MethodRegistration reg_camera_sample_lens_weather(desc_camera_sample_lens_weather);

static const MethodParam params_camera_set_aperture[] = {
    {"aperture", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_camera_set_aperture = {
    "camera.set_aperture", "camera",
    "Set the camera aperture; larger values give shallower depth of field",
    "The AMOUNT, not the switch: writing an aperture does not turn depth of field on. Call camera.set_depth_of_field first (or read camera.get 'depth_of_field'), then read 'effective_lens_radius' - it is 0 whenever the lens is off, and that, not 'aperture', is what every renderer samples. The aperture is the twin of the f-number: camera.get 'f_number' is derived from it through the focal length, and the panel f-stop dial writes both.",
    "write", "SceneWrite", false, "any",
    "camera|set|aperture|view|lens|dof|blur|bokeh",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_aperture, 1,
    true
};
static const MethodRegistration reg_camera_set_aperture(desc_camera_set_aperture);

static const MethodParam params_camera_set_auto_exposure[] = {
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_camera_set_auto_exposure = {
    "camera.set_auto_exposure", "camera",
    "LEGACY flag - the exposure mode lives in post.configure_exposure; this does not change the image",
    "PRIORITY ORDER, and it is the most common reason these dials look dead: the exposure MODE now lives in the post chain, not on the camera. Read post.get_exposure 'mode' - only 'physical' reads ISO/shutter/f-stop; under 'manual' and 'auto_histogram' they are NOT read and the camera term is 1.0. Set it first with post.configure_exposure {\"settings\":{\"mode\":\"physical\"}}. The camera's own auto_exposure / use_physical_exposure flags are LEGACY: syncDisplay forces both in physical mode, so toggling them does not change the Vulkan or Rendered image. These setters still SUCCEED because they really do write the setting - the image not moving is the model's precedence, not a fault. Read camera.get exposure_factor for the multiplier ACTUALLY applied (it is g_display_post.camera_exposure, so it reads 1.0 whenever the mode is not physical).",
    "write", "SceneWrite", false, "any",
    "camera|set|auto|exposure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_auto_exposure, 1,
    true
};
static const MethodRegistration reg_camera_set_auto_exposure(desc_camera_set_auto_exposure);

static const MethodParam params_camera_set_depth_of_field[] = {
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_camera_set_depth_of_field = {
    "camera.set_depth_of_field", "camera",
    "Turn the camera lens on or off; off means a pinhole and nothing blurs",
    "THIS IS THE SWITCH, 'aperture' IS THE AMOUNT. Until 2026-09-06 the only off switch was aperture == 0, which is a sentinel rather than a value: no f-number produces a zero opening, so once the f-stop dial started writing the aperture there was no way back and depth of field could never be turned off again. Turning this off does NOT clear the aperture, so turning it back on restores exactly the previous blur. Enabling it on a camera whose aperture was never written seeds the aperture from the current f-number, otherwise the call would succeed and change nothing. Everything downstream (CPU renderer, OptiX, Vulkan RT, the realtime raster DoF pass, the viewport focus ring and the AF tolerance) reads camera.get 'effective_lens_radius', which is 0 while this is off.",
    "write", "SceneWrite", false, "any",
    "camera|set|depth|of|field|lens|dof|blur|bokeh|pinhole|switch",
    "camera.set_aperture|camera.set_focus_distance|camera.get|viewport.get_depth_of_field",
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_depth_of_field, 1,
    true
};
static const MethodRegistration reg_camera_set_depth_of_field(desc_camera_set_depth_of_field);

static const MethodParam params_camera_set_ev_compensation[] = {
    {"ev", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_camera_set_ev_compensation = {
    "camera.set_ev_compensation", "camera",
    "Set exposure compensation in stops; this one applies in EVERY mode",
    "Unlike the preset dials this is always read, so it is the reliable way to move exposure without first arranging auto_exposure/use_physical_exposure. Rejected outside [-10, +10].",
    "write", "SceneWrite", false, "any",
    "camera|set|ev|compensation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_ev_compensation, 1,
    true
};
static const MethodRegistration reg_camera_set_ev_compensation(desc_camera_set_ev_compensation);

static const MethodParam params_camera_set_focus_distance[] = {
    {"focus_distance", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_camera_set_focus_distance = {
    "camera.set_focus_distance", "camera",
    "Set the depth-of-field focus distance in metres",
    nullptr,
    "write", "SceneWrite", false, "any",
    "camera|set|focus|distance|view|lens|dof|blur",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_focus_distance, 1,
    true
};
static const MethodRegistration reg_camera_set_focus_distance(desc_camera_set_focus_distance);

static const MethodParam params_camera_set_fov[] = {
    {"fov", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_camera_set_fov = {
    "camera.set_fov", "camera",
    "Set the camera field of view in degrees",
    nullptr,
    "write", "SceneWrite", false, "any",
    "camera|set|fov|view|lens|zoom",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_fov, 1,
    true
};
static const MethodRegistration reg_camera_set_fov(desc_camera_set_fov);

static const MethodParam params_camera_set_fstop_preset[] = {
    {"index", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_camera_set_fstop_preset = {
    "camera.set_fstop_preset", "camera",
    "Select the f-stop preset by index; drives exposure, the physical aperture and Cinema lens imperfections",
    "The recorded debt is PAID (2026-09-06): this preset now writes the physical 'aperture' as well, so the panel f-stop dial, the viewport HUD triangle and this method all produce the same f-number - previously turning one left the others showing a different value. It still does NOT force blur on: the lens is sampled only while camera.set_depth_of_field is on, and camera.get 'effective_lens_radius' is the value every renderer actually uses. Index 0 is 'Custom' and leaves the aperture untouched. PRIORITY ORDER, and it is the most common reason these dials look dead: the exposure MODE now lives in the post chain, not on the camera. Read post.get_exposure 'mode' - only 'physical' reads ISO/shutter/f-stop; under 'manual' and 'auto_histogram' they are NOT read and the camera term is 1.0. Set it first with post.configure_exposure {\"settings\":{\"mode\":\"physical\"}}. The camera's own auto_exposure / use_physical_exposure flags are LEGACY: syncDisplay forces both in physical mode, so toggling them does not change the Vulkan or Rendered image. These setters still SUCCEED because they really do write the setting - the image not moving is the model's precedence, not a fault. Read camera.get exposure_factor for the multiplier ACTUALLY applied (it is g_display_post.camera_exposure, so it reads 1.0 whenever the mode is not physical).",
    "write", "SceneWrite", false, "any",
    "camera|set|fstop|preset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_fstop_preset, 1,
    true
};
static const MethodRegistration reg_camera_set_fstop_preset(desc_camera_set_fstop_preset);

static const MethodParam params_camera_set_iso_preset[] = {
    {"index", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_camera_set_iso_preset = {
    "camera.set_iso_preset", "camera",
    "Select the ISO preset by index; camera.get returns the resolved iso_value",
    "The index is not a measurement - read 'iso_value' from camera.get for the actual ISO. PRIORITY ORDER, and it is the most common reason these dials look dead: the exposure MODE now lives in the post chain, not on the camera. Read post.get_exposure 'mode' - only 'physical' reads ISO/shutter/f-stop; under 'manual' and 'auto_histogram' they are NOT read and the camera term is 1.0. Set it first with post.configure_exposure {\"settings\":{\"mode\":\"physical\"}}. The camera's own auto_exposure / use_physical_exposure flags are LEGACY: syncDisplay forces both in physical mode, so toggling them does not change the Vulkan or Rendered image. These setters still SUCCEED because they really do write the setting - the image not moving is the model's precedence, not a fault. Read camera.get exposure_factor for the multiplier ACTUALLY applied (it is g_display_post.camera_exposure, so it reads 1.0 whenever the mode is not physical).",
    "write", "SceneWrite", false, "any",
    "camera|set|iso|preset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_iso_preset, 1,
    true
};
static const MethodRegistration reg_camera_set_iso_preset(desc_camera_set_iso_preset);

static const MethodParam params_camera_set_lens_distortion[] = {
    {"lens_distortion", "number", true, "Finite, inclusive range -0.5..0.5; rejected (not clamped) outside it. |k| <= 0.001 is not applied.", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_camera_set_lens_distortion = {
    "camera.set_lens_distortion", "camera",
    "Set the radial lens distortion k of the active camera (negative = barrel, positive = pincushion, 0 = off)",
    "Applied to primary rays by Vulkan RT, OptiX and the CPU tracer; RayFusion raster does NOT apply it, so Rendered and RayFusion views differ while k != 0. Refused while Cinema-mode Auto Lens Characteristics owns the value (camera.get auto_lens = true). Saved under the project key 'lens_distortion'; the old key 'distortion' is deliberately not read (it had no control for years and old projects carried invisible bends). Motion vectors invert the distortion, so FSR stays available.",
    "write", "SceneWrite", false, "any",
    "camera|set|lens|distortion|barrel|pincushion",
    "camera.get|render.upscale_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_lens_distortion, 1,
    true
};
static const MethodRegistration reg_camera_set_lens_distortion(desc_camera_set_lens_distortion);

static const MethodParam params_camera_set_lens_weather[] = {
    {"patch", "object", true, "enabled bool; coating bare|hydrophobic; hood_deg 0..89; diameter_mm 10..200; seed uint32. Temperature is inherited from world climate.", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_camera_set_lens_weather = {
    "camera.set_lens_weather", "camera",
    "Atomically patch active camera glass settings",
    "Rain/snow/ice glass. Use world.set_climate for temperature; retired glass_temperature_c patches are rejected. Old project values are ignored on load. Same canonical service as UI/Python; invalid patches are atomic.",
    "write", "SceneWrite", false, "any",
    "camera|set|lens|weather|rain",
    "camera.get_lens_weather|camera.set_lens_weather|camera.reset_lens_weather|camera.sample_lens_weather",
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_lens_weather, 1,
    true
};
static const MethodRegistration reg_camera_set_lens_weather(desc_camera_set_lens_weather);

static const MethodParam params_camera_set_pivot_mode[] = {
    {"mode", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_camera_set_pivot_mode = {
    "camera.set_pivot_mode", "camera",
    "Lock the orbit pivot to the selection, or let it follow the cursor",
    "'selection' locks orbit, dolly and pan speed to the selected object's bounds centre; 'free' restores cursor-anchored navigation. Setting 'selection' with nothing selected SUCCEEDS and leaves the pivot unarmed - the mode is remembered, so selecting something later arms it without a second call. Read camera.get_pivot 'locked' to tell the two apart.",
    "write", "SceneWrite", false, "any",
    "camera|set|pivot|mode|orbit|lock",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_pivot_mode, 1,
    true
};
static const MethodRegistration reg_camera_set_pivot_mode(desc_camera_set_pivot_mode);

static const MethodParam params_camera_set_position[] = {
    {"position", "vec3", true, "", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_camera_set_position = {
    "camera.set_position", "camera",
    "Move the camera to a world position",
    nullptr,
    "write", "SceneWrite", false, "any",
    "camera|set|position|view|move",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_position, 1,
    true
};
static const MethodRegistration reg_camera_set_position(desc_camera_set_position);

static const MethodParam params_camera_set_shutter_preset[] = {
    {"index", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_camera_set_shutter_preset = {
    "camera.set_shutter_preset", "camera",
    "Select the shutter-speed preset by index; camera.get returns shutter_seconds",
    "Index, not seconds. Read 'shutter_seconds' from camera.get for the resolved exposure time. This dial does NOT drive motion blur. PRIORITY ORDER, and it is the most common reason these dials look dead: the exposure MODE now lives in the post chain, not on the camera. Read post.get_exposure 'mode' - only 'physical' reads ISO/shutter/f-stop; under 'manual' and 'auto_histogram' they are NOT read and the camera term is 1.0. Set it first with post.configure_exposure {\"settings\":{\"mode\":\"physical\"}}. The camera's own auto_exposure / use_physical_exposure flags are LEGACY: syncDisplay forces both in physical mode, so toggling them does not change the Vulkan or Rendered image. These setters still SUCCEED because they really do write the setting - the image not moving is the model's precedence, not a fault. Read camera.get exposure_factor for the multiplier ACTUALLY applied (it is g_display_post.camera_exposure, so it reads 1.0 whenever the mode is not physical).",
    "write", "SceneWrite", false, "any",
    "camera|set|shutter|preset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_shutter_preset, 1,
    true
};
static const MethodRegistration reg_camera_set_shutter_preset(desc_camera_set_shutter_preset);

static const MethodParam params_camera_set_target[] = {
    {"target", "vec3", true, "", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_camera_set_target = {
    "camera.set_target", "camera",
    "Aim the camera at a world position",
    nullptr,
    "write", "SceneWrite", false, "any",
    "camera|set|target|view|look|aim",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_target, 1,
    true
};
static const MethodRegistration reg_camera_set_target(desc_camera_set_target);

static const MethodParam params_camera_set_use_physical_exposure[] = {
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_camera_set_use_physical_exposure = {
    "camera.set_use_physical_exposure", "camera",
    "LEGACY flag - use post.configure_exposure mode='physical' to actually read the ISO/shutter/f-stop chain",
    "PRIORITY ORDER, and it is the most common reason these dials look dead: the exposure MODE now lives in the post chain, not on the camera. Read post.get_exposure 'mode' - only 'physical' reads ISO/shutter/f-stop; under 'manual' and 'auto_histogram' they are NOT read and the camera term is 1.0. Set it first with post.configure_exposure {\"settings\":{\"mode\":\"physical\"}}. The camera's own auto_exposure / use_physical_exposure flags are LEGACY: syncDisplay forces both in physical mode, so toggling them does not change the Vulkan or Rendered image. These setters still SUCCEED because they really do write the setting - the image not moving is the model's precedence, not a fault. Read camera.get exposure_factor for the multiplier ACTUALLY applied (it is g_display_post.camera_exposure, so it reads 1.0 whenever the mode is not physical).",
    "write", "SceneWrite", false, "any",
    "camera|set|use|physical|exposure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_camera_set_use_physical_exposure, 1,
    true
};
static const MethodRegistration reg_camera_set_use_physical_exposure(desc_camera_set_use_physical_exposure);

static const MethodParam params_collider_create[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"bounds_max", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"bounds_min", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"capsule_end", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"capsule_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"capsule_start", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"contact_adhesion_pa", "float", false, "", nullptr, nullptr, "number", false},
    {"contact_friction", "float", false, "", nullptr, nullptr, "number", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"fluid_collision_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"friction", "float", false, "", nullptr, nullptr, "number", false},
    {"gas_density_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"gas_flame_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"gas_fuel_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"gas_ignite_on_contact", "bool", false, "", nullptr, nullptr, "bool", false},
    {"gas_interaction_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"gas_temperature_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_auto_transfer", "bool", false, "", nullptr, nullptr, "bool", false},
    {"msf_burn_rate_scale", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_fuel_capacity_scale", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_generate_char_mask", "bool", false, "", nullptr, nullptr, "bool", false},
    {"msf_ignition_kelvin", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_mask_resolution", "int", false, "", nullptr, nullptr, "number", false},
    {"msf_melt_flow_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"msf_melt_height_loss", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_melt_sdf_change_threshold", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_melt_sdf_refresh", "bool", false, "", nullptr, nullptr, "bool", false},
    {"msf_melt_sdf_revision_interval", "int", false, "", nullptr, nullptr, "number", false},
    {"msf_melt_spread", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_override_ignition", "bool", false, "", nullptr, nullptr, "bool", false},
    {"msf_substance", "string", false, "", nullptr, nullptr, "string", false},
    {"msf_transfer_domain", "string", false, "", nullptr, nullptr, "string", false},
    {"msf_transfer_max_batch_particles", "int", false, "", nullptr, nullptr, "number", false},
    {"msf_transfer_min_mass_kg", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_transfer_particles_per_kg", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_transfer_rate_kg_s", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_transfer_velocity", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"plane_y", "float", false, "", nullptr, nullptr, "number", false},
    {"restitution", "float", false, "", nullptr, nullptr, "number", false},
    {"sdf_resolution_mode", "int", false, "", nullptr, nullptr, "number", false},
    {"source_mode", "string", false, "", nullptr, nullptr, "string", false},
    {"source_object", "string", false, "", nullptr, nullptr, "string", false},
    {"sphere_center", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"sphere_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"thickness", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_collider_create = {
    "collider.create", "collider",
    "Create a shared simulation collider (plane, sphere, capsule, box, SDF, convex or mesh BVH) for particles, fluid and gas",
    "Keys match rt.collider in Python one-to-one. source_mode: plane|sphere|capsule|aabb|obb|mesh_sdf|convex|mesh_bvh. One collider is shared by particles, APIC fluid (fluid_collision_enabled) and gas (gas_*). Object-bound modes need source_object; mesh_sdf cooks asynchronously, poll collider.get sdf_ready before relying on it. Contact surface for MPM bodies (sand, snow, jelly, dough, gum; docs/dev/COLLIDER_TEMAS_YUZEYI.md): contact_friction is Coulomb mu (default 0.5), contact_adhesion_pa the tensile stress a body must exceed to leave the surface (0 = never sticks); matter-domain liquid (water, honey, chocolate) reads it too: a liquid leaves a collider face once rho*h*v/dt exceeds it, so 0 lets it fall off freely and only viscosity drags it (contact_friction is MPM-only). Not `friction`: that is particle systems' per-hit tangential speed loss 0..1. Never derived from the render roughness. sdf_resolution_mode: 0/1/2 = 32/64/128 cubic, 3 = 256 cubic, 4 = Auto (cook cell <= half the finest domain voxel, per axis). Cooks run on the GPU when Vulkan compute is available (collider.get sdf_cooked_on_gpu, sdf_cook_ms, sdf_dims), else on the CPU worker.",
    "write", "SceneWrite", false, "any",
    "collider|create|simulation|particles|fluid|gas|collision",
    "collider.update|collider.remove|collider.rebuild_sdf|particle.step",
    nullptr, nullptr, nullptr, nullptr,
    params_collider_create, 45,
    true
};
static const MethodRegistration reg_collider_create(desc_collider_create);

static const MethodParam params_collider_get[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_collider_get = {
    "collider.get", "collider",
    "Read one shared simulation collider by name",
    "Keys match rt.collider in Python one-to-one. source_mode: plane|sphere|capsule|aabb|obb|mesh_sdf|convex|mesh_bvh. One collider is shared by particles, APIC fluid (fluid_collision_enabled) and gas (gas_*). sdf_ready/sdf_resolution are read-only cook status.",
    "read", "Read", false, "any",
    "collider|get|simulation|read",
    "collider.list|collider.update",
    nullptr, nullptr, nullptr, nullptr,
    params_collider_get, 1,
    true
};
static const MethodRegistration reg_collider_get(desc_collider_get);

static const MethodDescriptor desc_collider_list = {
    "collider.list", "collider",
    "List the shared simulation colliders used by particles, fluid and gas",
    nullptr,
    "read", "Read", false, "colliders: array of collider objects (same keys as collider.get)",
    "collider|list|simulation|particles|fluid|gas",
    "collider.get|collider.create|particle.stats",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_collider_list(desc_collider_list);

static const MethodParam params_collider_rebuild_sdf[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_collider_rebuild_sdf = {
    "collider.rebuild_sdf", "collider",
    "Force an asynchronous re-cook of a mesh_sdf collider",
    "Returns immediately; poll collider.get until sdf_ready is true.",
    "write", "SceneWrite", false, "any",
    "collider|rebuild|sdf",
    "collider.get|collider.create",
    nullptr, nullptr, nullptr, nullptr,
    params_collider_rebuild_sdf, 1,
    true
};
static const MethodRegistration reg_collider_rebuild_sdf(desc_collider_rebuild_sdf);

static const MethodParam params_collider_remove[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_collider_remove = {
    "collider.remove", "collider",
    "Remove a shared simulation collider",
    nullptr,
    "write", "SceneWrite", false, "any",
    "collider|remove|simulation",
    "collider.list|collider.create",
    nullptr, nullptr, nullptr, nullptr,
    params_collider_remove, 1,
    true
};
static const MethodRegistration reg_collider_remove(desc_collider_remove);

static const MethodParam params_collider_update[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"bounds_max", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"bounds_min", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"capsule_end", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"capsule_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"capsule_start", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"contact_adhesion_pa", "float", false, "", nullptr, nullptr, "number", false},
    {"contact_friction", "float", false, "", nullptr, nullptr, "number", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"fluid_collision_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"friction", "float", false, "", nullptr, nullptr, "number", false},
    {"gas_density_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"gas_flame_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"gas_fuel_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"gas_ignite_on_contact", "bool", false, "", nullptr, nullptr, "bool", false},
    {"gas_interaction_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"gas_temperature_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_auto_transfer", "bool", false, "", nullptr, nullptr, "bool", false},
    {"msf_burn_rate_scale", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_fuel_capacity_scale", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_generate_char_mask", "bool", false, "", nullptr, nullptr, "bool", false},
    {"msf_ignition_kelvin", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_mask_resolution", "int", false, "", nullptr, nullptr, "number", false},
    {"msf_melt_flow_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"msf_melt_height_loss", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_melt_sdf_change_threshold", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_melt_sdf_refresh", "bool", false, "", nullptr, nullptr, "bool", false},
    {"msf_melt_sdf_revision_interval", "int", false, "", nullptr, nullptr, "number", false},
    {"msf_melt_spread", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_override_ignition", "bool", false, "", nullptr, nullptr, "bool", false},
    {"msf_substance", "string", false, "", nullptr, nullptr, "string", false},
    {"msf_transfer_domain", "string", false, "", nullptr, nullptr, "string", false},
    {"msf_transfer_max_batch_particles", "int", false, "", nullptr, nullptr, "number", false},
    {"msf_transfer_min_mass_kg", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_transfer_particles_per_kg", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_transfer_rate_kg_s", "float", false, "", nullptr, nullptr, "number", false},
    {"msf_transfer_velocity", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"plane_y", "float", false, "", nullptr, nullptr, "number", false},
    {"restitution", "float", false, "", nullptr, nullptr, "number", false},
    {"sdf_resolution_mode", "int", false, "", nullptr, nullptr, "number", false},
    {"source_mode", "string", false, "", nullptr, nullptr, "string", false},
    {"source_object", "string", false, "", nullptr, nullptr, "string", false},
    {"sphere_center", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"sphere_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"thickness", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_collider_update = {
    "collider.update", "collider",
    "Patch fields of an existing shared simulation collider",
    "Keys match rt.collider in Python one-to-one. source_mode: plane|sphere|capsule|aabb|obb|mesh_sdf|convex|mesh_bvh. One collider is shared by particles, APIC fluid (fluid_collision_enabled) and gas (gas_*). Only keys present in the request change; name selects the collider and is not renamed. Contact surface for MPM bodies (sand, snow, jelly, dough, gum; docs/dev/COLLIDER_TEMAS_YUZEYI.md): contact_friction is Coulomb mu (default 0.5), contact_adhesion_pa the tensile stress a body must exceed to leave the surface (0 = never sticks); matter-domain liquid (water, honey, chocolate) reads it too: a liquid leaves a collider face once rho*h*v/dt exceeds it, so 0 lets it fall off freely and only viscosity drags it (contact_friction is MPM-only). Not `friction`: that is particle systems' per-hit tangential speed loss 0..1. Never derived from the render roughness. sdf_resolution_mode 3 = 256^3, 4 = Auto (cell <= h/2 per axis); GPU cook when available (collider.get sdf_cooked_on_gpu / sdf_cook_ms / sdf_dims).",
    "write", "SceneWrite", false, "any",
    "collider|update|simulation|configure",
    "collider.get|collider.create",
    nullptr, nullptr, nullptr, nullptr,
    params_collider_update, 45,
    true
};
static const MethodRegistration reg_collider_update(desc_collider_update);

static const MethodParam params_debris_configure[] = {
    {"enabled", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_debris_configure = {
    "debris.configure", "debris",
    "Enable and configure the ash/debris particle system",
    nullptr,
    "write", "SceneWrite", false, "any",
    "debris|configure|fire|ash|particles",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_debris_configure, 1,
    true
};
static const MethodRegistration reg_debris_configure(desc_debris_configure);

static const MethodParam params_debris_emit_ash[] = {
    {"center", "any", false, "", nullptr, nullptr, "number[]", false},
    {"mass_kg", "float", false, "", "0.0", nullptr, "number", false},
    {"velocity", "any", false, "", nullptr, nullptr, "number[]", false},
};
static const MethodDescriptor desc_debris_emit_ash = {
    "debris.emit_ash", "debris",
    "Emit ash debris of a given mass at a point",
    nullptr,
    "write", "SceneWrite", false, "any",
    "debris|emit|ash|fire",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_debris_emit_ash, 3,
    true
};
static const MethodRegistration reg_debris_emit_ash(desc_debris_emit_ash);

static const MethodDescriptor desc_debris_stats = {
    "debris.stats", "debris",
    "Report ash debris counts, accepted mass and budget rejections",
    nullptr,
    "write", "SceneWrite", false, "any",
    "debris|stats|fire|ash|measure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_debris_stats(desc_debris_stats);

static const MethodDescriptor desc_editor_get_state = {
    "editor.get_state", "editor",
    "Report which editors are open, the node editor's domain and the simulation graph scope being shown",
    "Editor state is a VALUE, so it travels over IPC. Panel drawing does not - that is the rt.ui exemption.",
    "read", "Read", false, "any",
    "editor|get|state|ui|context",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_editor_get_state(desc_editor_get_state);

static const MethodParam params_editor_set_bottom_editor[] = {
    {"name", "string", true, "", nullptr, "none|dope_sheet|graph_editor|audio|audio_mixer|console|assets|simulation|geometry|material|terrain|anim_graph", "string", false},
};
static const MethodDescriptor desc_editor_set_bottom_editor = {
    "editor.set_bottom_editor", "editor",
    "Choose which editor fills the bottom dock",
    nullptr,
    "write", "SceneWrite", false, "any",
    "editor|set|bottom|ui",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_editor_set_bottom_editor, 1,
    true
};
static const MethodRegistration reg_editor_set_bottom_editor(desc_editor_set_bottom_editor);

static const MethodParam params_editor_set_node_domain[] = {
    {"name", "string", true, "Node editor domain", nullptr, "material|geometry|terrain", "string", false},
};
static const MethodDescriptor desc_editor_set_node_domain = {
    "editor.set_node_domain", "editor",
    "Choose which domain's graph the node editor shows",
    nullptr,
    "write", "SceneWrite", false, "any",
    "editor|set|node|domain|ui|nodes",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_editor_set_node_domain, 1,
    true
};
static const MethodRegistration reg_editor_set_node_domain(desc_editor_set_node_domain);

static const MethodParam params_editor_set_sim_graph_scope[] = {
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"owner", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_editor_set_sim_graph_scope = {
    "editor.set_sim_graph_scope", "editor",
    "Choose which scope and owner the simulation node editor shows",
    nullptr,
    "write", "SceneWrite", false, "any",
    "editor|set|sim|graph|scope|ui|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_editor_set_sim_graph_scope, 2,
    true
};
static const MethodRegistration reg_editor_set_sim_graph_scope(desc_editor_set_sim_graph_scope);

static const MethodParam params_flow_source_create[] = {
    {"name", "string", false, "Emitter name", nullptr, nullptr, nullptr, false},
    {"domain", "string", false, "Target fluid or gas domain name", nullptr, nullptr, nullptr, false},
    {"phase", "string", false, "Target phase inside a matter domain", nullptr, "gas|liquid", nullptr, false},
    {"source_mode", "string", false, "Emission shape/source kind", nullptr, nullptr, nullptr, false},
    {"source_object", "string", false, "Object whose surface or volume emits", nullptr, nullptr, nullptr, false},
    {"parent_object", "string", false, "Object the emitter follows", nullptr, nullptr, nullptr, false},
    {"position", "vec3", false, "Emitter position; parent-local when parented", nullptr, nullptr, nullptr, false},
    {"velocity", "vec3", false, "Emitted velocity in metres per second", nullptr, nullptr, nullptr, false},
    {"velocity_space", "string", false, "Frame the velocity is expressed in", nullptr, nullptr, nullptr, false},
    {"radius", "float", false, "Emission radius in metres", nullptr, nullptr, nullptr, false},
    {"temperature", "float", false, "Injected temperature in Kelvin", nullptr, nullptr, nullptr, false},
    {"fuel", "float", false, "Injected fuel density", nullptr, nullptr, nullptr, false},
    {"density", "float", false, "Injected smoke or liquid density", nullptr, nullptr, nullptr, false},
    {"fluid_substance", "string", false, "Substance id emitted into a liquid domain", nullptr, nullptr, nullptr, false},
    {"fluid_particles_per_second", "float", false, "Liquid particle emission rate", nullptr, nullptr, nullptr, false},
    {"enabled", "bool", false, "Emitter active", nullptr, nullptr, nullptr, false},
    {"particle_pool_weight", "float", false, "Relative share of free live particle capacity, finite in [0.001, 1000], default 1. Unused shares return to the common pool. Not a live-particle reservation or lifetime emission limit.", nullptr, nullptr, nullptr, false},
    {"splat_geometry", "object", false, "Overlay: mode, objects, source_materials, near_distance, mesh_budget. Same validation as flow_source.set_splat_geometry.", nullptr, nullptr, nullptr, false},
    {"liquid_emission", "string", false, "rate (legacy parcels/s), inflow (fill point disk or object bounds, Q=A*speed), outflow (drain point sphere or object bounds). Liquid parcels fill to particles_per_cell; a DEM grain substance pours jittered layers at ~40% solids (planGrainInflow). mesh_surface refused.", nullptr, nullptr, "string", false},
    {"end_time", "any", false, "", nullptr, nullptr, nullptr, false},
    {"falloff", "any", false, "", nullptr, nullptr, nullptr, false},
    {"fluid_emit_along_normal", "any", false, "", nullptr, nullptr, nullptr, false},
    {"fluid_temperature_kelvin", "any", false, "", nullptr, nullptr, nullptr, false},
    {"fluid_temperature_override", "any", false, "", nullptr, nullptr, nullptr, false},
    {"fluid_velocity_spread", "any", false, "", nullptr, nullptr, nullptr, false},
    {"grain_birth_saturation", "any", false, "", nullptr, nullptr, nullptr, false},
    {"inherit_velocity", "any", false, "", nullptr, nullptr, nullptr, false},
    {"max_emitted_mass_kg", "any", false, "", nullptr, nullptr, nullptr, false},
    {"start_time", "any", false, "", nullptr, nullptr, nullptr, false},
    {"use_mass_limit", "any", false, "", nullptr, nullptr, nullptr, false},
    {"use_time_limit", "any", false, "", nullptr, nullptr, nullptr, false},
    {"velocity_coupling", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_flow_source_create = {
    "flow_source.create", "flow_source",
    "Create an emitter that feeds a fluid or gas domain with mass, heat, fuel or particles",
    "An emitter belongs to a domain by name. phase selects gas or liquid emission inside a unified matter domain; legacy single-phase domains ignore it. With a parent_object it follows that object, and velocity_space decides whether its velocity is read in world or parent-local space. particle_pool_weight shares remaining live capacity between simultaneously emitting liquid sources. pool_requested_particles and pool_granted_particles are read-only last-injection diagnostics returned by get/list; denied slots are not accumulated as an emission backlog. Equal fractional ties rotate with frame. grain_birth_saturation 0..1: water each poured grain already holds, as a fraction of its substance's grain_water_capacity_fraction (an emitter of damp sand); it makes the domain's grains wet. splat_geometry reports/authors source-specific geometry. New sources default to sphere; old sources retain domain inheritance. Use flow_source.set_splat_geometry for an undoable appearance-only change that preserves live emission state. Source budget is MASS (2026-10-27): use_mass_limit + max_emitted_mass_kg (kg, rest mass plus birth pore water; evaporation/burning/draining never return it). The retired use_particle_limit/max_emitted_particles are refused with this hint. Matter lanes: phase=auto (creation default) chooses gas when enabled, otherwise liquid. Explicit gas/liquid targeting a disabled lane is rejected unchanged. Legacy project sources migrate from the old domain type. liquid_emission defaults to rate. Inflow ignores particle-rate keys; its target is area times resolved speed. fluid_flux_m3_s is added parcel volume/dt, not a face-flux sensor; exclude startup reservoir filling when comparing steady Q. Outflow reports drained_mass_kg_step/total and records Drainage. Runtime diagnostics are read-only.",
    "write", "SceneWrite", false, "FlowSourceInfo",
    "flow_source|flow|source|create|simulation|emitter|inject|pour|jet|flame|inflow",
    "flow_source.update|flow_source.list|fluid.create_domain|gas.set_settings",
    nullptr, nullptr, nullptr, nullptr,
    params_flow_source_create, 32,
    true
};
static const MethodRegistration reg_flow_source_create(desc_flow_source_create);

static const MethodParam params_flow_source_get[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_flow_source_get = {
    "flow_source.get", "flow_source",
    "Return one emitter's full settings",
    " particle_pool_weight is the authored share of free slots. pool_requested_particles/pool_granted_particles report requested and allocated slots of the last injection, not per-source live ownership; rewind clears these diagnostics. splat_geometry reports/authors source-specific geometry. New sources default to sphere; old sources retain domain inheritance. Use flow_source.set_splat_geometry for an undoable appearance-only change that preserves live emission state.",
    "read", "Read", false, "FlowSourceInfo",
    "flow_source|flow|source|get|simulation|emitter",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_flow_source_get, 1,
    true
};
static const MethodRegistration reg_flow_source_get(desc_flow_source_get);

static const MethodDescriptor desc_flow_source_list = {
    "flow_source.list", "flow_source",
    "List every emitter with its settings",
    " particle_pool_weight is the authored share of free slots. pool_requested_particles/pool_granted_particles report requested and allocated slots of the last injection, not per-source live ownership; rewind clears these diagnostics. splat_geometry reports/authors source-specific geometry. New sources default to sphere; old sources retain domain inheritance. Use flow_source.set_splat_geometry for an undoable appearance-only change that preserves live emission state. Source budget is MASS (2026-10-27): use_mass_limit + max_emitted_mass_kg (kg, rest mass plus birth pore water; evaporation/burning/draining never return it). The retired use_particle_limit/max_emitted_particles are refused with this hint. total_emitted_mass_kg/total_emitted_particles count what the source poured since the reset. withheld_mass_kg_step/_total: mass the domain's Max Particles ceiling kept the source from emitting; > 0 means the source refills what leaves the domain instead of pouring its authored rate (also an emission_withheld ledger record).",
    "read", "Read", false, "FlowSourceInfo[]",
    "flow_source|flow|source|list|simulation|emitter|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_flow_source_list(desc_flow_source_list);

static const MethodParam params_flow_source_remove[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_flow_source_remove = {
    "flow_source.remove", "flow_source",
    "Delete an emitter",
    nullptr,
    "write", "SceneWrite", false, "any",
    "flow_source|flow|source|remove|simulation|emitter",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_flow_source_remove, 1,
    true
};
static const MethodRegistration reg_flow_source_remove(desc_flow_source_remove);

static const MethodParam params_flow_source_set_splat_geometry[] = {
    {"name", "string", true, "Existing flow-source name", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_flow_source_set_splat_geometry = {
    "flow_source.set_splat_geometry", "flow_source",
    "Set one emitter's particle geometry without resetting simulation",
    "Legacy source-geometry authoring compatibility. Substance Output geometry is canonical when a substance has an output binding/configuration; use fluid.set_substance_splat_geometry. Scene-object mode accepts multiple distinct scene objects. No connection to the procedural generator.",
    "write", "SceneWrite", true, "object",
    "flow_source|flow|source|set|splat|geometry|simulation|emitter|configure",
    "flow_source.get|flow_source.update|scene.generate_grains",
    nullptr, nullptr, "flow_source.get", nullptr,
    params_flow_source_set_splat_geometry, 1,
    true
};
static const MethodRegistration reg_flow_source_set_splat_geometry(desc_flow_source_set_splat_geometry);

static const MethodParam params_flow_source_update[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"particle_pool_weight", "float", false, "Relative share of free live particle capacity, finite in [0.001, 1000], default 1. Unused shares return to the common pool. Not a live-particle reservation or lifetime emission limit.", nullptr, nullptr, nullptr, false},
    {"splat_geometry", "object", false, "Overlay: mode, objects, source_materials, near_distance, mesh_budget. Same validation as flow_source.set_splat_geometry.", nullptr, nullptr, nullptr, false},
    {"liquid_emission", "string", false, "rate (legacy parcels/s), inflow (fill point disk or object bounds, Q=A*speed), outflow (drain point sphere or object bounds). Liquid parcels fill to particles_per_cell; a DEM grain substance pours jittered layers at ~40% solids (planGrainInflow). mesh_surface refused.", nullptr, nullptr, "string", false},
    {"density", "any", false, "", nullptr, nullptr, nullptr, false},
    {"domain", "any", false, "", nullptr, nullptr, nullptr, false},
    {"enabled", "any", false, "", nullptr, nullptr, nullptr, false},
    {"end_time", "any", false, "", nullptr, nullptr, nullptr, false},
    {"falloff", "any", false, "", nullptr, nullptr, nullptr, false},
    {"fluid_emit_along_normal", "any", false, "", nullptr, nullptr, nullptr, false},
    {"fluid_particles_per_second", "any", false, "", nullptr, nullptr, nullptr, false},
    {"fluid_substance", "any", false, "", nullptr, nullptr, nullptr, false},
    {"fluid_temperature_kelvin", "any", false, "", nullptr, nullptr, nullptr, false},
    {"fluid_temperature_override", "any", false, "", nullptr, nullptr, nullptr, false},
    {"fluid_velocity_spread", "any", false, "", nullptr, nullptr, nullptr, false},
    {"fuel", "any", false, "", nullptr, nullptr, nullptr, false},
    {"grain_birth_saturation", "any", false, "", nullptr, nullptr, nullptr, false},
    {"inherit_velocity", "any", false, "", nullptr, nullptr, nullptr, false},
    {"max_emitted_mass_kg", "any", false, "", nullptr, nullptr, nullptr, false},
    {"parent_object", "any", false, "", nullptr, nullptr, nullptr, false},
    {"phase", "any", false, "", nullptr, nullptr, nullptr, false},
    {"position", "any", false, "", nullptr, nullptr, nullptr, false},
    {"radius", "any", false, "", nullptr, nullptr, nullptr, false},
    {"source_mode", "any", false, "", nullptr, nullptr, nullptr, false},
    {"source_object", "any", false, "", nullptr, nullptr, nullptr, false},
    {"start_time", "any", false, "", nullptr, nullptr, nullptr, false},
    {"temperature", "any", false, "", nullptr, nullptr, nullptr, false},
    {"use_mass_limit", "any", false, "", nullptr, nullptr, nullptr, false},
    {"use_time_limit", "any", false, "", nullptr, nullptr, nullptr, false},
    {"velocity", "any", false, "", nullptr, nullptr, nullptr, false},
    {"velocity_coupling", "any", false, "", nullptr, nullptr, nullptr, false},
    {"velocity_space", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_flow_source_update = {
    "flow_source.update", "flow_source",
    "Update fields of an existing emitter, keeping everything you do not send",
    "Read-modify-write on purpose: sending only one field must not reset the rest. particle_pool_weight shares remaining live capacity between simultaneously emitting liquid sources. pool_requested_particles and pool_granted_particles are read-only last-injection diagnostics returned by get/list; denied slots are not accumulated as an emission backlog. Equal fractional ties rotate with frame. grain_birth_saturation 0..1: water each poured grain already holds, as a fraction of its substance's grain_water_capacity_fraction (an emitter of damp sand); it makes the domain's grains wet. splat_geometry reports/authors source-specific geometry. New sources default to sphere; old sources retain domain inheritance. Use flow_source.set_splat_geometry for an undoable appearance-only change that preserves live emission state. Source budget is MASS (2026-10-27): use_mass_limit + max_emitted_mass_kg (kg, rest mass plus birth pore water; evaporation/burning/draining never return it). The retired use_particle_limit/max_emitted_particles are refused with this hint. Matter lanes: phase=auto (creation default) chooses gas when enabled, otherwise liquid. Explicit gas/liquid targeting a disabled lane is rejected unchanged. Legacy project sources migrate from the old domain type. liquid_emission defaults to rate. Inflow ignores particle-rate keys; its target is area times resolved speed. fluid_flux_m3_s is added parcel volume/dt, not a face-flux sensor; exclude startup reservoir filling when comparing steady Q. Outflow reports drained_mass_kg_step/total and records Drainage. Runtime diagnostics are read-only.",
    "write", "SceneWrite", false, "any",
    "flow_source|flow|source|update|simulation|emitter|configure",
    "flow_source.create|flow_source.get",
    nullptr, nullptr, nullptr, nullptr,
    params_flow_source_update, 32,
    true
};
static const MethodRegistration reg_flow_source_update(desc_flow_source_update);

static const MethodParam params_fluid_add_seed_source[] = {
    {"settings", "object", true, "Mutable source fields, or particles_per_cell/settle/settle_max_steps/settle_tolerance for shared settings", nullptr, nullptr, nullptr, true},
};
static const MethodDescriptor desc_fluid_add_seed_source = {
    "fluid.add_seed_source", "fluid",
    "Add a one-shot Matter layer recipe without replacing live particles",
    "Box bounds are world coordinates; nonempty mesh_object uses the existing flat mesh-volume resolver. Sources are produced once on Apply/reset, never per frame. Material/domain/custom temperature policies are separate from ambient Heat Exchange. Editing recipes does not reseed live particles; Apply replaces all layers transactionally, returns the timeline to frame zero and arms shared settling. Overlapping layer AABBs, missing meshes, insufficient particle capacity and incompatible DEM/MPM materials reject generation with live particles preserved. Continuum PPC is shared; DEM uses physical radius. One DEM material and one MPM material per domain, including potential emitter materials. Full schema and limits: docs/dev/MATTER_SEED_SOURCES.md. auto_capacity defaults true and computes a conservative recipe capacity plus 15 percent and 64 slots on successful Apply/reset. Manual max_particles remains available with auto_capacity=false. memory_guard defaults true; planning allowances use 4096 host bytes and 2048 GPU bytes per planned particle plus 1024/512 bytes per grid cell. These are heuristic allowances, not measured peak allocations. A guard rejects above 70 percent of measured available RAM or Vulkan compute GPU budget; unmeasured devices are not treated as zero. memory_guard=false makes the warning advisory. Neither setting changes grid resolution or material physics. Memory measurements are cached for up to one second. Viewport box edits use update_seed_source bounds; mesh transforms use existing object authoring.",
    "write", "SceneWrite", false, "Domain, enabled recipe mode, sources, resolved_birth_kelvin, environment_kelvin, density/capacity and pending_recipe_changes; plan with per-layer particle_upper_bound, suggested_capacity, heuristic host/GPU planning bytes and measured memory availability",
    "fluid|add|seed|source|matter|layers|initial|temperature",
    "fluid.get_seed_sources|fluid.apply_seed_sources|fluid.matter_models",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_add_seed_source, 1,
    true
};
static const MethodRegistration reg_fluid_add_seed_source(desc_fluid_add_seed_source);

static const MethodDescriptor desc_fluid_apply_seed_sources = {
    "fluid.apply_seed_sources", "fluid",
    "Replace initial particles from all layers and arm one shared settle",
    "Box bounds are world coordinates; nonempty mesh_object uses the existing flat mesh-volume resolver. Sources are produced once on Apply/reset, never per frame. Material/domain/custom temperature policies are separate from ambient Heat Exchange. Editing recipes does not reseed live particles; Apply replaces all layers transactionally, returns the timeline to frame zero and arms shared settling. Overlapping layer AABBs, missing meshes, insufficient particle capacity and incompatible DEM/MPM materials reject generation with live particles preserved. Continuum PPC is shared; DEM uses physical radius. One DEM material and one MPM material per domain, including potential emitter materials. Full schema and limits: docs/dev/MATTER_SEED_SOURCES.md. auto_capacity defaults true and computes a conservative recipe capacity plus 15 percent and 64 slots on successful Apply/reset. Manual max_particles remains available with auto_capacity=false. memory_guard defaults true; planning allowances use 4096 host bytes and 2048 GPU bytes per planned particle plus 1024/512 bytes per grid cell. These are heuristic allowances, not measured peak allocations. A guard rejects above 70 percent of measured available RAM or Vulkan compute GPU budget; unmeasured devices are not treated as zero. memory_guard=false makes the warning advisory. Neither setting changes grid resolution or material physics. Memory measurements are cached for up to one second. Viewport box edits use update_seed_source bounds; mesh transforms use existing object authoring.",
    "write", "SceneWrite", false, "Domain, enabled recipe mode, sources, resolved_birth_kelvin, environment_kelvin, density/capacity and pending_recipe_changes; plan with per-layer particle_upper_bound, suggested_capacity, heuristic host/GPU planning bytes and measured memory availability",
    "fluid|apply|seed|sources|matter|layers|initial|temperature",
    "fluid.get_seed_sources|fluid.apply_seed_sources|fluid.matter_models",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_fluid_apply_seed_sources(desc_fluid_apply_seed_sources);

static const MethodParam params_fluid_clear[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"clear_seed", "bool", false, "", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_fluid_clear = {
    "fluid.clear", "fluid",
    "Remove the particles from a fluid domain",
    nullptr,
    "write", "SceneWrite", false, "any",
    "fluid|clear|simulation|reset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_clear, 2,
    true
};
static const MethodRegistration reg_fluid_clear(desc_fluid_clear);

static const MethodParam params_fluid_create_domain[] = {
    {"name", "string", false, "Domain name; also the object name in the scene", nullptr, nullptr, "string", false},
    {"type", "string", false, "Solver family", nullptr, "fluid|gas|matter", "string", false},
    {"domain_min", "vec3", false, "World-space AABB minimum in metres", nullptr, nullptr, "vec3", false},
    {"domain_max", "vec3", false, "World-space AABB maximum in metres", nullptr, nullptr, "vec3", false},
    {"voxel_size", "float", false, "Grid cell size in metres. Drives resolution, cost and the smallest feature the solver can resolve.", "0.05", nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_create_domain = {
    "fluid.create_domain", "fluid",
    "Create a liquid, gas, or unified matter domain over a world-space box",
    "type=matter runs APIC liquid/granular and Euler gas phases under one identity and shared bounds; the returned phases list reports the active phases. voxel_size sets both resolution and cost: halving it multiplies cell count by eight. A liquid phase does nothing until fluid.seed or a liquid flow_source fills it. Changing voxel_size later invalidates the bake.",
    "write", "SceneWrite", false, "FluidDomainInfo",
    "fluid|create|domain|simulation|liquid|water|smoke|fire|grid",
    "fluid.seed|fluid.set_param|flow_source.create|fluid.list_domains",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_create_domain, 5,
    true
};
static const MethodRegistration reg_fluid_create_domain(desc_fluid_create_domain);

static const MethodParam params_fluid_create_placed_domain[] = {
    {"name", "string", false, "Explicit unique domain name; omitted/empty generates Physics Domain N", "", nullptr, "string", false},
    {"source_object", "string", false, "Empty: canonical default ground box. Otherwise fit the named flat mesh in current world space.", "", nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_create_placed_domain = {
    "fluid.create_placed_domain", "fluid",
    "Create a Matter domain at the ground default or fitted to a named flat mesh",
    "Same creation service as panel Add Domain and From Select. Empty source ignores current selection and creates the canonical 5m box with bounds [-2.5,0,-2.5] to [2.5,5,2.5]. Named source aggregates TriangleMesh/DNA SoA vertex positions across all flat parts; uses P_orig transformed by getFinal(), or P when no local transform is available. No per-face Triangle facade reads. Missing/deleted/empty/nonfinite/zero-volume source and explicit duplicate domain name reject before adding a domain. Result is ManualBox, not bound to subsequent source movement. Selects the created domain and invalidates simulation cache. Final render locks reject writes. Existing fluid.create_domain keeps explicit-coordinate semantics.",
    "write", "SceneWrite", false, "domain, domain_index, placement, source_object, bounds_min, bounds_max",
    "fluid|create|placed|domain|matter|placement|flat",
    "fluid.create_domain|fluid.list_domains|scene.set_transform",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_create_placed_domain, 2,
    true
};
static const MethodRegistration reg_fluid_create_placed_domain(desc_fluid_create_placed_domain);

static const MethodParam params_fluid_dem_bodies[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
    {"request", "object", false, "action=inspect|snapshot|bind|remove and action-specific fields; see notes", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_fluid_dem_bodies = {
    "fluid.dem_bodies", "fluid",
    "Inspect or explicitly bind/release breakable bodies in a paused DEM population",
    "IPC accepts domain and request object; Python fluid.dem_bodies(domain, **request). action=inspect|snapshot|bind|remove. bind selects particle_ids (positive uint64 JSON integers) or all_current_grains=true; future births stay loose. material requires young_pa, poisson, tensile_strength_pa, shear_strength_pa. reach_ratio [1,2] default 1.25; section_ratio (0,1] default .5. No automatic fracture stiffness softening. remove requires body uint64. Mutations require pause and invalidate future cache frames. Runtime graph persists in simulation caches; project configuration alone does not replay a body edit. Wet capillary bridges remain separate. Material calibration and user build/live acceptance are required. Persistent initial bodies use seed source settings.bond_body instead of runtime bind; that recipe is saved with the project and included in its simulation hash.",
    "write", "SceneWrite", false, "Body/bond counts, fracture and energy summary; snapshot returns canonical graph",
    "fluid|dem|bodies|bonds|fracture|body",
    "fluid.grain_settings|fluid.matter_models",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_dem_bodies, 2,
    true
};
static const MethodRegistration reg_fluid_dem_bodies(desc_fluid_dem_bodies);

static const MethodParam params_fluid_gas_cell_extremes[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"count", "int", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_gas_cell_extremes = {
    "fluid.gas_cell_extremes", "fluid",
    "Hottest (by air temperature) and most vapour-laden gas cells of a Matter domain (count 1..64 each, default 8): Tv, air T, vapour kg and kg/m^3 against 1 atm of pure vapour at that T, fog water, rain and rain temperature, foreign gas, energy",
    "Rain parcels are born at their cell's rain temperature, so a rain parcel past every source (fluid.particle_extremes) means an air cell past it; this says which. air_kelvin is T behind the field's Tv (airKelvinFromVirtual). pure_vapour_kg_m3 = P Mv / (R T): vapour_kg_m3 above it is vapour past its physical ceiling; max_vapour_over_pure is the largest ratio over every fluid cell. rain_kelvin = rain energy / (c rain), 0 without rain. A device-resident inventory is copied to the host for the read (the live one is untouched); inventory=false means the domain carries none. Cells at the ambient holding nothing are skipped. Read right after the fluid.step that showed the reading.",
    "read", "Read", false, "any",
    "fluid|gas|cell|extremes|vapour|temperature|kelvin|fog|rain|measure|verify|debug",
    "fluid.particle_extremes|gas.step_stats|fluid.list_domains|fluid.step",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_gas_cell_extremes, 2,
    true
};
static const MethodRegistration reg_fluid_gas_cell_extremes(desc_fluid_gas_cell_extremes);

static const MethodParam params_fluid_get[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_get = {
    "fluid.get", "fluid",
    "Return one fluid or gas domain's complete settings and live counters",
    "views[] is the view resolver's decision (sdf | splat | fog): which substances each view draws, whether any live parcel resolves there, and the vdb_id it is published on. One domain can hold an sdf AND a fog volume at once; match vdb_id against render.volume_slots domains[].vdb_id / fog_vdb_id. substance_materials[].effective_representation comes from the same resolver. particle_labels reports simulation-owned primary labels and separate spray/foam/bubble secondary counts. Sum(primary) equals primary_particles; sum(secondary) equals secondary_particles. Secondary whitewater carries no liquid mass. unknown includes new particles, old disk cache and unsupported granular/solid states. The neighborhood_v1 classifier runs after simulation, with 1.5-voxel radius and 2/6-neighbor hysteresis; last_step reports its timing and changed count. Mist is routed to fog, entrained by overlapping gas and then transferred into gas-phase physical inventory. gas_phase_mass_kg/energy_j report totals; gas_phase_active_cells and gas_phase_mass_centroid expose spatial transport. Missing domains retain the existing API error; gas or missing live state reports available=false. Surface telemetry includes surface_work_cells (padded scheduled tile lanes), surface_bin_cells (physical bins independent of refinement), and surface_bin_ms/surface_anisotropy_ms/surface_schedule_ms/surface_gather_ms/surface_smooth_ms CPU wall times. surface_build_ms includes dense output initialization and all producer work; these do not include downstream NanoVDB upload/render time. surface_anisotropy_ms is the legacy name for particle preparation time: temporary centre smoothing plus covariance/eigensolve when anisotropy is enabled. Position smoothing applies to spherical and anisotropic kernels; zero restores raw centres. Sparse UVW extension covers filtered surface support and preserves advected residual coordinates. Fusion latent heat: thermal_mushy_particles are parcels part solid/part liquid held at their substance's melt point; thermal_fusion_released_j / thermal_fusion_absorbed_j are the latent heat freezing gave back and melting consumed this step (state switches at half solid, so a parcel at 0 C stays ice/water until that heat crosses). The melt point is per parcel substance: the domain no longer reports a thermal_freeze_kelvin copy (read substance.get melt_kelvin). thermal_condensed_kg is vapour condensed onto surface parcels this step (reverse Hertz-Knudsen against the gas inventory); thermal_condensation_splits counts parcels grown past twice their canonical mass and split in two. Fog water (2026-10-11): gas_phase_mass_kg is VAPOUR only; gas_condensate_kg / gas_condensate_cells / gas_condensate_mean_kg_m3 are the condensed water the air carries (kg/m^3 like the atmosphere layer). Each gas step a saturation adjustment (Clausius-Clapeyron of condensable_substance, latent heat to/from the air, world humidity as background vapour) moves vapour<->fog water: fog_condensed_kg, fog_evaporated_kg, fog_latent_to_air_j (+ warms the air); rained_kg / rain_parcels count fog water that reached one liquid parcel inside the matter domain's liquid grid. saturation_measured false = it did not run (no thermal chain and no fog water, or no vapour data). Mist parcels now enter the fog-water pool, not vapour. Rain and non-condensable gas (2026-10-11 part 4): gas_rain_kg/gas_rain_cells is rain water in the air (gas_rain_centroid its mass-weighted centre, world space); it rides the gas velocity (wind drift, updrafts) and falls through it at its terminal speed. gas_foreign_kg/gas_foreign_cells is non-condensable gas (fuel vapour, combustion products, any boiled substance other than condensable_substance): never part of gas_phase_mass_kg, never condenses. Surface evaporation/condensation runs only for condensable_substance parcels. The gas temperature field holds the virtual temperature (steam reads ~600 K); saturation and surface exchange convert it to air temperature with the cell's vapour mass. liquid_physics_substance: whose liquid physics the solver runs (viscosity, wall slip, FLIP/APIC, density relaxation): default_substance, or the dominant liquid parcel substance when the domain holds none of its default (e.g. a Honey seed layer in a Water-default domain ran Water's nu 0 until 2026-11-09). kinematic_viscosity and viscosity_wall_slip report that substance. Mixtures diffuse each liquid parcel substance at its own catalogue viscosity even without a material binding.",
    "read", "Read", false, "FluidDomainInfo",
    "fluid|get|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_get, 1,
    true
};
static const MethodRegistration reg_fluid_get(desc_fluid_get);

static const MethodParam params_fluid_get_combustion[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_get_combustion = {
    "fluid.get_combustion", "fluid",
    "Read a liquid domain's combustion settings",
    nullptr,
    "read", "Read", false, "any",
    "fluid|get|combustion|simulation|fire|burn",
    "fluid.set_combustion",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_get_combustion, 1,
    true
};
static const MethodRegistration reg_fluid_get_combustion(desc_fluid_get_combustion);

static const MethodParam params_fluid_get_environment[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_get_environment = {
    "fluid.get_environment", "fluid",
    "Read a gas or liquid domain's thermal environment: its override and the effective ambient/oxygen the solvers read",
    "effective_* come from the solvers' own rule (fluidDomainAmbientKelvin): the domain value when override_enabled, else the world default (world.get_thermal).",
    "read", "Read", false, "any",
    "fluid|get|environment|gas|thermal|ambient|oxygen",
    "fluid.set_environment|world.get_thermal",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_get_environment, 1,
    true
};
static const MethodRegistration reg_fluid_get_environment(desc_fluid_get_environment);

static const MethodParam params_fluid_get_fog_shader[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_get_fog_shader = {
    "fluid.get_fog_shader", "fluid",
    "Read the fog-view medium (density, scattering, absorption, march quality) of a liquid domain",
    "created=false means no fog has drawn yet and the values are the default recipe the fog sync will install.",
    "read", "Read", false, "any",
    "fluid|get|fog|shader|volume|appearance",
    "fluid.set_fog_shader|fluid.set_fog|fluid.get",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_get_fog_shader, 1,
    true
};
static const MethodRegistration reg_fluid_get_fog_shader(desc_fluid_get_fog_shader);

static const MethodParam params_fluid_get_lanes[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_fluid_get_lanes = {
    "fluid.get_lanes", "fluid",
    "Read canonical Matter lane switches and actual grid storage",
    "Gas and liquid are creation presets of Matter. Single-phase domains use only the primary grid. Read-only; no step/reset. measured=false means storage counts are not live.",
    "read", "Read", false, "type, preset, lane switches, measured, primary_cells and secondary_cells",
    "fluid|get|lanes|matter|lane|read",
    "fluid.set_lanes|fluid.get_phase_grids",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_get_lanes, 1,
    true
};
static const MethodRegistration reg_fluid_get_lanes(desc_fluid_get_lanes);

static const MethodParam params_fluid_get_phase_grids[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_fluid_get_phase_grids = {
    "fluid.get_phase_grids", "fluid",
    "Read requested and effective gas/liquid phase grids for one domain",
    "Bounds and voxel are meters. measured=false describes a planned layout before synchronization. Granular matter uses the liquid grid. Absent phases allocate no grid. Budget is combined across actual phase cells.",
    "read", "Read", false, "Domain, phase presence/inheritance, bounds, voxel, resolution, cells and working bytes",
    "fluid|get|phase|grids|matter|grid|read",
    "fluid.set_phase_grid|fluid.step_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_get_phase_grids, 1,
    true
};
static const MethodRegistration reg_fluid_get_phase_grids(desc_fluid_get_phase_grids);

static const MethodParam params_fluid_get_phase_output[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_fluid_get_phase_output = {
    "fluid.get_phase_output", "fluid",
    "Read the domain-wide solid, liquid and gas output routes",
    "Matter domains only. Rendering state independent of substances, sources and physics. Defaults follow existing substance/label output; Eulerian gas supports Fog or Hidden.",
    "read", "Read", false, "object",
    "fluid|get|phase|output",
    "fluid.set_phase_output|fluid.get",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_get_phase_output, 1,
    true
};
static const MethodRegistration reg_fluid_get_phase_output(desc_fluid_get_phase_output);

static const MethodDescriptor desc_fluid_get_seed_sources = {
    "fluid.get_seed_sources", "fluid",
    "Inspect initial Matter layers and resolved birth temperatures",
    "Box bounds are world coordinates; nonempty mesh_object uses the existing flat mesh-volume resolver. Sources are produced once on Apply/reset, never per frame. Material/domain/custom temperature policies are separate from ambient Heat Exchange. Editing recipes does not reseed live particles; Apply replaces all layers transactionally, returns the timeline to frame zero and arms shared settling. Overlapping layer AABBs, missing meshes, insufficient particle capacity and incompatible DEM/MPM materials reject generation with live particles preserved. Continuum PPC is shared; DEM uses physical radius. One DEM material and one MPM material per domain, including potential emitter materials. Full schema and limits: docs/dev/MATTER_SEED_SOURCES.md. auto_capacity defaults true and computes a conservative recipe capacity plus 15 percent and 64 slots on successful Apply/reset. Manual max_particles remains available with auto_capacity=false. memory_guard defaults true; planning allowances use 4096 host bytes and 2048 GPU bytes per planned particle plus 1024/512 bytes per grid cell. These are heuristic allowances, not measured peak allocations. A guard rejects above 70 percent of measured available RAM or Vulkan compute GPU budget; unmeasured devices are not treated as zero. memory_guard=false makes the warning advisory. Neither setting changes grid resolution or material physics. Memory measurements are cached for up to one second. Viewport box edits use update_seed_source bounds; mesh transforms use existing object authoring.",
    "read", "Read", false, "Domain, enabled recipe mode, sources, resolved_birth_kelvin, environment_kelvin, density/capacity and pending_recipe_changes; plan with per-layer particle_upper_bound, suggested_capacity, heuristic host/GPU planning bytes and measured memory availability",
    "fluid|get|seed|sources|matter|layers|initial|temperature",
    "fluid.get_seed_sources|fluid.apply_seed_sources|fluid.matter_models",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_fluid_get_seed_sources(desc_fluid_get_seed_sources);

static const MethodParam params_fluid_get_substance_splat_geometry[] = {
    {"domain", "string", true, "Existing domain name", nullptr, nullptr, "string", true},
    {"substance", "string", true, "Substance output binding name", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_fluid_get_substance_splat_geometry = {
    "fluid.get_substance_splat_geometry", "fluid",
    "Read the Splat geometry of one substance output",
    "Returns saved per-domain/substance geometry; absent configuration returns Sphere defaults. Independent of emitter names.",
    "read", "Read", false, "object",
    "fluid|get|substance|splat|geometry",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_get_substance_splat_geometry, 2,
    true
};
static const MethodRegistration reg_fluid_get_substance_splat_geometry(desc_fluid_get_substance_splat_geometry);

static const MethodParam params_fluid_get_surface_interior[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_get_surface_interior = {
    "fluid.get_surface_interior", "fluid",
    "Read the liquid body behind a SurfaceSDF isosurface: depth absorption and the built-in dielectric's refraction tint",
    "These are the only three fields of the surface volume shader the iso walk reads. Absorption applies under a bound surface material too; refraction_tint only while tint_active (no surface material bound). created=false means the render sync has not drawn the surface yet and the values are the SDF recipe.",
    "read", "Read", false, "any",
    "fluid|get|surface|interior|sdf|absorption|tint|appearance",
    "fluid.set_surface_interior|fluid.set_param",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_get_surface_interior, 1,
    true
};
static const MethodRegistration reg_fluid_get_surface_interior(desc_fluid_get_surface_interior);

static const MethodParam params_fluid_get_wall_contact[] = {
    {"domain", "string", true, "Particle matter domain name or id", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_get_wall_contact = {
    "fluid.get_wall_contact", "fluid",
    "Read shared domain-wall friction, restitution and adhesion for liquid, MPM and DEM.",
    "Returns friction, restitution and active (Closed boundaries only). Gas uses its own fluid boundary model. Restitution controls liquid/DEM impacts. MPM grid and particle escape contact are non-rebounding; MPM elasticity is determined by its material stress. adhesion_pa is tensile/cohesive wall traction in Pa, finite in [0,1e9], default 0. It is separate from viscous no-slip and wetting angle. Continuum uses adhesion*dt/(rho*h); DEM uses projected grain area and an established contact. Open/Periodic boundaries keep settings but disable wall contact. Adhesive DEM runs without sleeping optimization.",
    "read", "Read", false, "object",
    "fluid|get|wall|contact|simulation|friction|mpm|dem",
    nullptr,
    nullptr, nullptr, "fluid.get_wall_contact", nullptr,
    params_fluid_get_wall_contact, 1,
    true
};
static const MethodRegistration reg_fluid_get_wall_contact(desc_fluid_get_wall_contact);

static const MethodParam params_fluid_get_whitewater[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_get_whitewater = {
    "fluid.get_whitewater", "fluid",
    "Read a liquid domain's whitewater (Ihmsen spray/foam/bubble) settings plus live counts and step timings",
    "stats.alive/spray/foam/bubble count the secondary massless particles; stats.live false means no live state. views {spray, foam, bubble} is where each type is drawn (sdf|splat|fog|hidden), decided by the label routes; stats.in_sdf/in_splat/in_fog/hidden count live whitewater per view. Current inputs are sampled in the same step; inputs_current reports this. input_ms is the combined GPU bin/criterion/neighbour input batch wall time. bin_cells is its current logical window; bin_bytes is actual GPU bin allocation. overflow_fallback means exact current CPU gather replaced an incomplete GPU bin. Disabled whitewater clears secondary particles and releases its compute buffers; it contributes no liquid mass or latent physics.",
    "read", "Read", false, "any",
    "fluid|get|whitewater|foam|spray|bubble|measure",
    "fluid.set_whitewater|fluid.get",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_get_whitewater, 1,
    true
};
static const MethodRegistration reg_fluid_get_whitewater(desc_fluid_get_whitewater);

static const MethodParam params_fluid_grain_reference[] = {
    {"bodies", "array", true, "Explicit id/position/radius_m/mass_kg; optional velocity/angular_velocity/saturation", nullptr, nullptr, nullptr, false},
    {"gravity", "vec3", false, "", "[0,-9.81,0]", nullptr, nullptr, false},
    {"plane", "object", false, "Unit normal and offset_m, or null for free flight", "{normal:[0,1,0],offset_m:0}", nullptr, nullptr, false},
    {"duration_s", "float", false, "", "1", nullptr, nullptr, false},
    {"maximum_dt_s", "float", false, "", ".001", nullptr, nullptr, false},
    {"sample_interval_s", "float", false, "", ".02", nullptr, nullptr, false},
    {"contact", "object", false, "", "{}", nullptr, nullptr, false},
};
static const MethodDescriptor desc_fluid_grain_reference = {
    "fluid.grain_reference", "fluid",
    "Run a bounded transient CPU physical-grain reference experiment",
    "Shared rt.fluid.grain_reference(**kwargs) and external IPC use one validation/core. No scene/cache/emitter mutation; production_dem_enabled=false. Analytic plane only, not a scene mesh collider. 1..64 explicit spheres, unique positive integer IDs, mass 1e-5..100 kg, radius .001..1 m, local saturation 0..1, duration (0,2] s. Requested dt is further limited by contact stiffness/damping/travel. Bounded CPU work; overflow/budget/unknown-key/type/identity errors reject transactionally. Returns sampled positions, linear/angular velocity, mass, linear/angular momentum, kinetic energy and contact counters. No MPM-DEM conversion, wet-water transport, fracture or persistent scene feature.",
    "read", "Read", false, "GrainReferenceReport",
    "fluid|grain|reference|granular|dem|contact|read",
    "fluid.matter_models",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_grain_reference, 7,
    true
};
static const MethodRegistration reg_fluid_grain_reference(desc_fluid_grain_reference);

static const MethodParam params_fluid_grain_settings[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_fluid_grain_settings = {
    "fluid.grain_settings", "fluid",
    "Read dry grain candidate settings",
    nullptr,
    "read", "Read", false, "Physical radius, contact coefficients and substep cap",
    "fluid|grain|settings|read",
    "fluid.set_grain_settings|fluid.matter_models",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_grain_settings, 1,
    true
};
static const MethodRegistration reg_fluid_grain_settings(desc_fluid_grain_settings);

static const MethodParam params_fluid_inspect_fog_fields[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_fluid_inspect_fog_fields = {
    "fluid.inspect_fog_fields", "fluid",
    "Inspect carrier, vapor and per-source gas Fog fields from live Matter state",
    "Read-only on-demand diagnostic, shared with rt.fluid.inspect_fog_fields(domain). Does not step, reset, save, change routes or publish render volumes. Requires initialized Matter state. Carrier fields group by substance and physical phase; untagged carriers use the domain default substance. Matter gas flow sources retain passive density/fuel ownership under stable producer_uid; gas_source fields use material targets matter:<domain>:gas_source:<uid>. Vapor and unattributed producers remain in matter:<domain>:gas. Gas fields share the physical temperature; gas_max_abs_density_error measures their partition against authoritative density. Up to eight source identities plus the residual stream, with a 256 MiB provenance budget. Old aggregate caches require resimulation for historical source attribution. Returns density sums, active cells, physical temperature ranges and maximum per-cell carrier density error versus legacy aggregate deposition. Vulkan resident gas is downloaded on demand; failed reads reject. Matter virtual temperature is converted through the world/domain thermal scale and authoritative vapour inventory using the existing physical humidity inversion, not field times 3000. Missing temperatures return null ranges. Builder budget 128 MiB, additional snapshot/reference budget 128 MiB; at most 32 fields. Unknown parameters reject. render_connected reports whether populated fields have live VDB bindings; each field includes its stable material target, VDB ID and publication/visibility state. Every field includes density_hash and temperature_hash (FNV-1a of all float voxel bits in fixed byte order) for snapshot identity across runs. Each published field also reports optical_bounds (exclusive voxel limits, empty, conservative_fallback) computed by the shared material-aware render-bounds core. This reports publication, not an image-quality acceptance.",
    "read", "Read", false, "object",
    "fluid|inspect|fog|fields",
    "fluid.get_phase_output|fluid.state_digest",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_inspect_fog_fields, 1,
    true
};
static const MethodRegistration reg_fluid_inspect_fog_fields(desc_fluid_inspect_fog_fields);

static const MethodDescriptor desc_fluid_list_domains = {
    "fluid.list_domains", "fluid",
    "List every fluid and gas domain with its full settings",
    "particle_labels has the same schema and semantics as fluid.get; primary and secondary populations are counted separately. Surface telemetry includes surface_work_cells (padded scheduled tile lanes), surface_bin_cells (physical bins independent of refinement), and surface_bin_ms/surface_anisotropy_ms/surface_schedule_ms/surface_gather_ms/surface_smooth_ms CPU wall times. surface_build_ms includes dense output initialization and all producer work; these do not include downstream NanoVDB upload/render time. surface_anisotropy_ms is the legacy name for particle preparation time: temporary centre smoothing plus covariance/eigensolve when anisotropy is enabled. Position smoothing applies to spherical and anisotropic kernels; zero restores raw centres. Sparse UVW extension covers filtered surface support and preserves advected residual coordinates. Fusion latent heat: thermal_mushy_particles are parcels part solid/part liquid held at their substance's melt point; thermal_fusion_released_j / thermal_fusion_absorbed_j are the latent heat freezing gave back and melting consumed this step (state switches at half solid, so a parcel at 0 C stays ice/water until that heat crosses). The melt point is per parcel substance: the domain no longer reports a thermal_freeze_kelvin copy (read substance.get melt_kelvin). thermal_condensed_kg is vapour condensed onto surface parcels this step (reverse Hertz-Knudsen against the gas inventory); thermal_condensation_splits counts parcels grown past twice their canonical mass and split in two. Fog water (2026-10-11): gas_phase_mass_kg is VAPOUR only; gas_condensate_kg / gas_condensate_cells / gas_condensate_mean_kg_m3 are the condensed water the air carries (kg/m^3 like the atmosphere layer). Each gas step a saturation adjustment (Clausius-Clapeyron of condensable_substance, latent heat to/from the air, world humidity as background vapour) moves vapour<->fog water: fog_condensed_kg, fog_evaporated_kg, fog_latent_to_air_j (+ warms the air); rained_kg / rain_parcels count fog water that reached one liquid parcel inside the matter domain's liquid grid. saturation_measured false = it did not run (no thermal chain and no fog water, or no vapour data). Mist parcels now enter the fog-water pool, not vapour. Rain and non-condensable gas (2026-10-11 part 4): gas_rain_kg/gas_rain_cells is rain water in the air (gas_rain_centroid its mass-weighted centre, world space); it rides the gas velocity (wind drift, updrafts) and falls through it at its terminal speed. gas_foreign_kg/gas_foreign_cells is non-condensable gas (fuel vapour, combustion products, any boiled substance other than condensable_substance): never part of gas_phase_mass_kg, never condenses. Surface evaporation/condensation runs only for condensable_substance parcels. The gas temperature field holds the virtual temperature (steam reads ~600 K); saturation and surface exchange convert it to air temperature with the cell's vapour mass. emission_withheld_kg_step/_total: liquid-source mass the Max Particles ceiling withheld (summed over the domain's sources); > 0 = the ceiling, not the sources, sets emission. mpm_law reports the law the MPM lane ran last step: drucker_prager, snow, elastic, or none (no MPM parcel / not measured). liquid_physics_substance: whose liquid physics the solver runs (viscosity, wall slip, FLIP/APIC, density relaxation): default_substance, or the dominant liquid parcel substance when the domain holds none of its default (e.g. a Honey seed layer in a Water-default domain ran Water's nu 0 until 2026-11-09). kinematic_viscosity and viscosity_wall_slip report that substance. Mixtures diffuse each liquid parcel substance at its own catalogue viscosity even without a material binding.",
    "read", "Read", false, "FluidDomainInfo[]",
    "fluid|list|domains|simulation|inventory",
    "fluid.get",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_fluid_list_domains(desc_fluid_list_domains);

static const MethodParam params_fluid_matter_models[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
    {"include_transfer", "bool", false, "", "False", nullptr, "bool", false},
};
static const MethodDescriptor desc_fluid_matter_models = {
    "fluid.matter_models", "fluid",
    "Inspect domain particle identities, constitutive model mass and momentum",
    "elastic_thermal_response reports shared MPM coefficient ranges at synchronized softening extrema before stability caps and damage. Elastic material fields elastic_thermal_viscosity_power, elastic_thermal_yield_power and elastic_thermal_relaxation_power are authored via the common substance schema. phase_mechanics distinguishes deformable solid laws from supported pinned fluid freezing; phase_counts, phase_basis_counts and selection_basis_counts expose phase observations versus temperature inference and model selection. model_mismatch_particles compares the synchronized model with the common birth/fusion resolver without changing particles. material_resolution reports requested model/transport, domain viscosity policy versus configured value, synchronized carrier groups and shared MPM parameter scope. It is read-only configuration/carrier inspection, not backend execution measurement; backend_executed is null. See docs/dev/MATTER_MATERIAL_RESOLUTION.md. Read-only; does not run the mixed solver or apply contact. include_transfer=true builds sparse separate physical-mass fields, shared quadratic support, overlap and out-of-grid totals; limited to 250000 particles. Elastic parcels ride the MPM lane with the elastic law (docs/dev/ELASTIK_MPM.md); unknown lanes never scatter into fluid or granular fields. IDs are domain-local and exact in cache v11; mixed_transport_available reports the CPU-reference/Vulkan mixed route; mixed_transport_ready and mixed_execution report the last measured step, common substeps, contact pairs and GPU stages. GPU errors hold the step instead of silently selecting a single-model CPU solve. Periodic and frozen mixed parcels are rejected; elastic and granular MPM parcels in one domain hold the step (one MPM material per domain). Momentum uses kg*m/s. Invalid finite state, duplicate IDs or negative masses reject the query. pore_exchange reports settings, live stored mass/capacity/maximum saturation, last absorption/drainage, budget-blocked drainage carriers and conservation residuals. Model mass/momentum includes carrier pore water. granular_mechanics publishes the last measured granular-only wave/strain CFL and extent-based rho*g*h load estimate; measured=false means no publication, including cached/default counters. This estimate uses the legacy 1600 kg/m3 and 9.81 m/s2 reference, includes unsupported/in-flight granular extent, and is not measured contact/support pressure or repose proof. Fluid affine, height and thermal softening do not enter the mixed granular estimate. acceptance_metrics reports canonical granular dry mass, pore mass/capacity, capacity-weighted saturation, dry center of mass, material-point bounds, horizontal RMS radius and transport kinetic energy, plus eight saturation bands with the same spatial metrics. Band selection uses A=clamp(S/wet_appearance_full_saturation,0,1), then ceil(7*A): zero stays dry and positive saturation selects at least wet band 1. Default full wet look occurs at 5 percent pore filling; physical saturation and strength still use S. appearance_quantization and appearance_full_saturation identify this policy for snapshot comparison. Empty bounds/centers are null; legacy missing or unwritten canonical mass/model/pore sidecars report measured=false with a reason without replacing the existing legacy totals. Shape statistics are not an angle-of-repose or renderer proof. Invalid cardinality/nonfinite granular state rejects the read. grain_readiness: enabled, ready, blockers [{code, message}] (codes not_matter, backend, boundary, pore_exchange, wet_response, solid_phase), step_held and status; the same rule the domain panel locks and set_grain_settings use. With grains enabled, fluid.update backend/boundary/solid_phase and pore exchange edits that would add a blocker are rejected unchanged. Thermal liquid runs with grains (2026-10-19): grains keep their temperature and trade heat with the liquid, the domain's air and each other; fluid.list_domains reports thermal_grain_*; frozen liquid there is pinned ice held outside both lanes (grains do not collide with it yet). transport_owners reports measured, fluid/grain/mpm/obstacle carrier counts, ready and reason from the same core resolver as Active Matter. grain_ownership: wanted (a granular substance with granular_transport=dem is in reach: Default Substance, bound substances or a flow source aimed at the domain), enabled (what the step runs), reset_pending (live particles keep their solver until reset), substance and blockers (why a wanted DEM runs as MPM); the Solvers panel draws the same struct. Sand/Gravel/Ice default to DEM; Soil defaults to MPM. MPM/grain geometry and contact share a resident micro clock. Continuum P2G/pressure/G2P refresh at their CFL/elastic rate; advection follows contact-corrected canonical velocities each tick. grain_diagnostics.runtime.mpm_contact reports parcels, contact events, max neighbours, momentum residual in N*s and the staggered schedule. Contact relaxation uses measured graph degrees without a neighbour ceiling; contact events use a 64-bit accumulated counter. runtime.common_clock reports transport_steps, continuum_grid_steps and liquid_reaction_on_gpu. Fluid drag/buoyancy reactions are applied on device each tick using current-geometry device hash/rebin, the original trilinear mass-lump partition, per-substance density/viscosity and Di Felice drag. runtime.common_clock.liquid_support=device_rebin_each_tick identifies this path. Reaction uses the exact pre-contact support of that tick, then support is rebuilt next tick. CPU-only external forces remain frame sampled. Cached coupling buffers are charged by actual allocated bytes and released with the domain; sparse touched-bucket clearing changes no physics. Only shader index width, device storage capacity and authored domain budget/step ceiling bound this coordinator. MPM is never converted to DEM. With MPM present, liquid uses drag/buoyancy; porous projection awaits separate owner weights.",
    "read", "Read", false, "Measured status, model totals, identity storage and optional CPU transfer reference",
    "fluid|matter|models|read",
    "fluid.get_phase_grids|fluid.step_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_matter_models, 2,
    true
};
static const MethodRegistration reg_fluid_matter_models(desc_fluid_matter_models);

static const MethodParam params_fluid_particle_extremes[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"count", "int", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_particle_extremes = {
    "fluid.particle_extremes", "fluid",
    "Hottest and coldest live particles of a domain (count 1..64 each, default 8) with substance, solver model, granular transport, kelvin, mass fraction, rest mass, solid share, pore water, frozen flag, position and velocity",
    "fastest (2026-11-04): the count fastest parcels by speed, with granular_sleeping, granular_detached, granular_damage, granular_pressure and support_accel (settle's mean acceleration along gravity, supported below 0.25 g; -1 unmeasured): what keeps an MPM domain from sleeping (step_stats mpm_resting_particles short of the count). Says WHICH particle a max/min reading belongs to: thermal_max_kelvin and particle_max_kelvin only say that one ran past every source. Reads the host particle arrays at query time, so call it right after the fluid.step that showed the reading. Unwritten particles (0 K or non-finite) are skipped; measured counts the rest. index is the slot in the live arrays and changes when particles are added or removed; particle_id is stable. fusion_solid_fraction -1 = unresolved. granular_transport is dem|mpm for a granular parcel (its substance's), empty otherwise.",
    "read", "Read", false, "any",
    "fluid|particle|extremes|temperature|kelvin|measure|verify|thermal|debug",
    "fluid.get|fluid.list_domains|fluid.step|fluid.run|fluid.state_digest",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_particle_extremes, 2,
    true
};
static const MethodRegistration reg_fluid_particle_extremes(desc_fluid_particle_extremes);

static const MethodParam params_fluid_remove_domain[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_remove_domain = {
    "fluid.remove_domain", "fluid",
    "Delete a fluid or gas domain",
    nullptr,
    "write", "SceneWrite", false, "any",
    "fluid|remove|domain|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_remove_domain, 1,
    true
};
static const MethodRegistration reg_fluid_remove_domain(desc_fluid_remove_domain);

static const MethodParam params_fluid_remove_seed_source[] = {
    {"id", "int", true, "Positive stable seed source ID returned by get_seed_sources", nullptr, nullptr, nullptr, true},
};
static const MethodDescriptor desc_fluid_remove_seed_source = {
    "fluid.remove_seed_source", "fluid",
    "Remove a layer recipe by stable ID",
    "Box bounds are world coordinates; nonempty mesh_object uses the existing flat mesh-volume resolver. Sources are produced once on Apply/reset, never per frame. Material/domain/custom temperature policies are separate from ambient Heat Exchange. Editing recipes does not reseed live particles; Apply replaces all layers transactionally, returns the timeline to frame zero and arms shared settling. Overlapping layer AABBs, missing meshes, insufficient particle capacity and incompatible DEM/MPM materials reject generation with live particles preserved. Continuum PPC is shared; DEM uses physical radius. One DEM material and one MPM material per domain, including potential emitter materials. Full schema and limits: docs/dev/MATTER_SEED_SOURCES.md. auto_capacity defaults true and computes a conservative recipe capacity plus 15 percent and 64 slots on successful Apply/reset. Manual max_particles remains available with auto_capacity=false. memory_guard defaults true; planning allowances use 4096 host bytes and 2048 GPU bytes per planned particle plus 1024/512 bytes per grid cell. These are heuristic allowances, not measured peak allocations. A guard rejects above 70 percent of measured available RAM or Vulkan compute GPU budget; unmeasured devices are not treated as zero. memory_guard=false makes the warning advisory. Neither setting changes grid resolution or material physics. Memory measurements are cached for up to one second. Viewport box edits use update_seed_source bounds; mesh transforms use existing object authoring.",
    "write", "SceneWrite", false, "Domain, enabled recipe mode, sources, resolved_birth_kelvin, environment_kelvin, density/capacity and pending_recipe_changes; plan with per-layer particle_upper_bound, suggested_capacity, heuristic host/GPU planning bytes and measured memory availability",
    "fluid|remove|seed|source|matter|layers|initial|temperature",
    "fluid.get_seed_sources|fluid.apply_seed_sources|fluid.matter_models",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_remove_seed_source, 1,
    true
};
static const MethodRegistration reg_fluid_remove_seed_source(desc_fluid_remove_seed_source);

static const MethodDescriptor desc_fluid_reset = {
    "fluid.reset", "fluid",
    "Reset every fluid and gas simulation to frame zero",
    nullptr,
    "write", "SceneWrite", false, "any",
    "fluid|reset|simulation|rewind",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_fluid_reset(desc_fluid_reset);

static const MethodParam params_fluid_reset_visual_samples[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_fluid_reset_visual_samples = {
    "fluid.reset_visual_samples", "fluid",
    "Explicitly reseed the current visual population without resetting physics",
    "Undoable appearance reset. Rebuilds samples from the current physical snapshot; cannot recover missing sample history in pre-v21 caches.",
    "write", "SceneWrite", false, "any",
    "fluid|reset|visual|samples",
    "fluid.visual_samples|fluid.set_visual_samples",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_reset_visual_samples, 1,
    true
};
static const MethodRegistration reg_fluid_reset_visual_samples(desc_fluid_reset_visual_samples);

static const MethodParam params_fluid_run[] = {
    {"domains", "any", false, "", nullptr, nullptr, nullptr, false},
    {"dt", "float", false, "", "0.0166667", nullptr, "number", false},
    {"fields", "any", false, "", nullptr, nullptr, nullptr, false},
    {"max_fields", "any", false, "", nullptr, nullptr, nullptr, false},
    {"sample_every", "int", false, "", "0", nullptr, "number", false},
    {"steps", "int", false, "", "1", nullptr, "number", false},
    {"sum_fields", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_fluid_run = {
    "fluid.run", "fluid",
    "Step the simulation N times in one call and return sampled domain rows",
    "For tests: per-step fluid.step + fluid.list_domains pays about two frames of IPC cadence per step (measured 269 frames for 120 steps). steps (>= 1), dt (default 1/60), sample_every (0 = only the last step), domains (names, default all), fields (keys of a fluid.list_domains row to keep, default all), sum_fields (summed over every step: ledgers such as thermal_grain_heat_to_liquid_j), max_fields (maximum over every step). Returns samples [{step, domains: {name: row}}], sums {name: {field: total}}, max {name: {field: peak}}. Stops at the first failing step with steps_done. Each completed world step advances the same manual timeline claim as fluid.step; subsequent paused reads retain that state until the user scrubs or plays.",
    "write", "SceneWrite", false, "any",
    "fluid|run|simulation|test",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_run, 7,
    true
};
static const MethodRegistration reg_fluid_run(desc_fluid_run);

static const MethodParam params_fluid_sample_solid_phi[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"points", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_fluid_sample_solid_phi = {
    "fluid.sample_solid_phi", "fluid",
    "Collider signed distance (grid.solid_phi, metres, < 0 inside) of a liquid/Matter domain at 1..4096 world points: cell ijk, cell mask (solid), the cell centre's distance and the trilinear value the MPM grid contact and parcel push read",
    "points: [[x, y, z], ...]. Cells no collider wrote read as 2 h in the trilinear value (the kernels' own substitution); cell_has_phi=false marks them. has_phi_field=false means no collider is stamped. To find where a collider's surface really is for the solver, sample a vertical line and locate the zero crossing; compare with the analytic or mesh surface. Read after a fluid.step: the field is stamped in the step.",
    "read", "Read", false, "any",
    "fluid|sample|solid|phi|collider|sdf|distance|contact|mpm|measure|verify|debug",
    "collider.get|fluid.step_stats|fluid.state_digest|fluid.step",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_sample_solid_phi, 2,
    true
};
static const MethodRegistration reg_fluid_sample_solid_phi(desc_fluid_sample_solid_phi);

static const MethodParam params_fluid_seed[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"seed_min", "vec3", false, "World-space box minimum in metres; omit to derive from the domain", nullptr, nullptr, "vec3", false},
    {"seed_max", "vec3", false, "World-space box maximum in metres; omit to derive from the domain", nullptr, nullptr, "vec3", false},
    {"particles_per_cell", "int", false, "Particle density per grid cell; 4 is standard", "4", nullptr, "number", false},
    {"replace", "bool", false, "Clear existing particles first", "true", nullptr, "bool", false},
    {"persistent", "bool", false, "Re-apply this seed after every reset", "false", nullptr, "bool", false},
    {"grain_saturation", "float", false, "Seeded DEM grain wetness 0..1 of capacity; -1 keeps the authored value", "-1.0", nullptr, "number", false},
    {"fill_level", "float", false, "", "-1.0", nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_seed = {
    "fluid.seed", "fluid",
    "Fill a liquid domain with particles - a given box, or the domain's lower half",
    "Omit seed_min and seed_max to fill the bottom half of the domain; there is no fixed default box any more, because the old one was derived from nothing and seeded zero particles in any domain that did not contain it. A region that does not overlap the domain is refused with both boxes in the error. particles_per_cell applies to this initial fill and becomes the solver's material-point density target. Point, object-bounds and mesh-surface flow sources use their independent fluid_particles_per_second rate. persistent=true re-seeds the box every reset. fill_level 0..1 = Fill Domain (the panel's resting tank up to that fraction of the domain height; a persistent FillLevel recipe, seed_min/seed_max ignored). Seeded parcels are the domain's Default Substance; a meltable solid (Snow, Ice) is born 10 K under its melt point when the ambient is warmer, as from a flow source. grain_saturation 0..1: water each seeded DEM grain already holds, as a fraction of its substance's grain_water_capacity_fraction (the seed twin of flow_source grain_birth_saturation); positive makes the domain's grains wet so a damp packed block can be seeded. Omitted (-1) keeps the domain's authored value.",
    "write", "SceneWrite", false, "any",
    "fluid|seed|simulation|liquid|water|fill|particles|initial",
    "fluid.create_domain|fluid.clear|flow_source.create",
    nullptr, nullptr, "fluid.get", nullptr,
    params_fluid_seed, 8,
    true
};
static const MethodRegistration reg_fluid_seed(desc_fluid_seed);

static const MethodParam params_fluid_seed_mesh[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"grain_saturation", "float", false, "", "-1.0", nullptr, "number", false},
    {"particles_per_cell", "int", false, "", "8", nullptr, "number", false},
    {"persistent", "bool", false, "", "false", nullptr, "bool", false},
    {"replace", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_fluid_seed_mesh = {
    "fluid.seed_mesh", "fluid",
    "Fill the inside of a scene object with the domain's matter (Seed Mode 'Mesh Volume'), e.g. a hidden castle mesh seeded with sand",
    "object: scene object name; its world-space surface is tested with the collider cook's three-ray parity vote, so a seed and a collider agree on inside. Liquid/MPM parcels use particles_per_cell (default 8) on the domain grid, keeping only sub-cell slots that land inside; DEM grains use their physical FCC packing inside the mesh. Fails and seeds nothing when the object is missing, does not overlap the domain, or has no inside on the grid (open surface, thinner than a voxel); fluid.get then reports seed_error. persistent=true makes it the reset-time recipe. Hide the object yourself if it should not render.",
    "write", "SceneWrite", false, "any",
    "fluid|seed|mesh|volume|grain|sand|write",
    "fluid.seed|fluid.get|fluid.clear",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_seed_mesh, 6,
    true
};
static const MethodRegistration reg_fluid_seed_mesh(desc_fluid_seed_mesh);

static const MethodParam params_fluid_select_seed_source[] = {
    {"id", "integer", false, "Existing positive layer ID; zero/default selects the domain gizmo", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_fluid_select_seed_source = {
    "fluid.select_seed_source", "fluid",
    "Select a Matter seed layer for viewport box editing, or select its domain with id zero",
    "Shared UI/script/IPC operation. Selection is transient and is not serialized. Unknown IDs and fractional or negative IDs reject without changing selection. Box transforms use fluid.update_seed_source bounds; G moves and S scales in the viewport. Box sources are axis aligned. Mesh-volume geometry uses the existing source object transform; use normal object editing. Selection never regenerates particles.",
    "write", "SceneWrite", false, "Seed recipe listing with transient selected_source_id and conservative plan",
    "fluid|select|seed|source|matter|selection|viewport",
    "fluid.get_seed_sources|fluid.update_seed_source|fluid.apply_seed_sources",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_select_seed_source, 1,
    true
};
static const MethodRegistration reg_fluid_select_seed_source(desc_fluid_select_seed_source);

static const MethodParam params_fluid_set_combustion[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"auto_ignite", "bool", false, "", nullptr, nullptr, "bool", false},
    {"chemistry_preset", "any", false, "", nullptr, nullptr, nullptr, false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"evaporation_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"heat_release", "float", false, "", nullptr, nullptr, "number", false},
    {"ignition_temperature", "float", false, "", nullptr, nullptr, "number", false},
    {"smoke_yield", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_cooling", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_fuel_capacity", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_set_combustion = {
    "fluid.set_combustion", "fluid",
    "Configure a liquid domain as a combustible fuel: ignition temperature, heat release, smoke yield and evaporation",
    nullptr,
    "write", "SceneWrite", false, "any",
    "fluid|set|combustion|simulation|fire|burn|fuel|ignite",
    "gas.set_settings|fluid.set_substance_material",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_combustion, 10,
    true
};
static const MethodRegistration reg_fluid_set_combustion(desc_fluid_set_combustion);

static const MethodParam params_fluid_set_environment[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"ambient_kelvin", "float", false, "", nullptr, nullptr, "number", false},
    {"override_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"oxygen", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_set_environment = {
    "fluid.set_environment", "fluid",
    "Override the world ambient temperature (K) and oxygen (0..1) inside one gas or liquid domain; omitted keys are unchanged",
    "The panel's Environment tab edits the same three fields. The liquid's thermal cooling and an emitter using Domain Ambient read the override; ambient_kelvin outside [0, 3000] is rejected, oxygen is clamped.",
    "write", "SceneWrite", false, "any",
    "fluid|set|environment|gas|thermal|ambient|oxygen",
    "fluid.get_environment|world.set_thermal",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_environment, 4,
    true
};
static const MethodRegistration reg_fluid_set_environment(desc_fluid_set_environment);

static const MethodParam params_fluid_set_fog[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"erosion_depth", "float", false, "", nullptr, nullptr, "number", false},
    {"erosion_detail", "float", false, "", nullptr, nullptr, "number", false},
    {"erosion_seed", "float", false, "", nullptr, nullptr, "number", false},
    {"erosion_size", "float", false, "", nullptr, nullptr, "number", false},
    {"erosion_strength", "float", false, "", nullptr, nullptr, "number", false},
    {"resolution_multiplier", "float", false, "", nullptr, nullptr, "number", false},
    {"spread_voxels", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_set_fog = {
    "fluid.set_fog", "fluid",
    "Shape the Volumetric Fog of a liquid domain: Gaussian spread and world-space clump erosion of the splatted density",
    "Overlay semantics - keys you do not send keep their value. spread_voxels 0..6 is the Gaussian sigma in simulation voxels (default 1.5); 0 draws the raw trilinear splat, where spray shows as isolated dots. Render-side only: the solver density and fluid.get active_density_cells are unchanged. Takes effect only when render_mode is 'fog'. Out-of-range values are rejected. Read back with fluid.get fog_spread_voxels. Blackbody/ChannelDriven emission of a fog domain reads the PARTICLE temperature in Kelvin (mass-weighted, same spread), not the gas heat channel: ambient liquid barely glows (radiance ~ T^4); a Flow Source temperature override makes hot liquid, the thermal chain cools it. fluid.get particle_min_kelvin / particle_max_kelvin (particle_kelvin_measured) report what the emission is fed. erosion_strength 0..1 (default 0 = off) cuts the thin parts of the spread density into clumps (snow/cotton look) with a world-space fBm: d' = max(0, (d - e)/(1 - e)), e = strength*noise, applied only where d < 1, so cells at full rest packing are kept and the body gets no holes. erosion_size 0.001..100 is the largest clump in WORLD units (independent of voxel size and domain extent; below a voxel it cannot show); erosion_detail 1..6 octaves; erosion_seed any int. Runs on the grid before upload, so Vulkan RT, RayFusion and CPU draw the same field. World-anchored: clumps do not travel with moving material. Read back with fluid.get fog_erosion_strength/size/detail/seed. erosion_depth 0..1 world units (default 0): > 0 switches to SURFACE-BAND erosion for dense bodies (a settled snow layer is d~1 everywhere, so the remap has nothing to cut and stays a flat slab): a chamfer distance transform gives each cell its depth s (voxels) below the d=0.5 surface and the noise pushes the surface in, d*=smoothstep(-0.5,0.5,s-D*n), D=strength*depth/voxel: clumps cut at most strength*depth deep whatever the body's thickness (the earlier blur-based version erased bodies thinner than the band); deeper cells are untouched, sparse spray is mostly removed. resolution_multiplier 1..4 (default 1) splats the fog on a grid that many times finer than the solver grid (same origin/extent; density keeps 1 = a cell at rest packing; spread_voxels stays in SOLVER voxels). Sharper edges and smaller clumps, but cells, memory and upload grow with its cube, and the volume march / random walk step on the finer voxel. Read back with fluid.get fog_erosion_depth / fog_resolution_multiplier.",
    "write", "SceneWrite", false, "any",
    "fluid|set|fog",
    nullptr,
    nullptr, nullptr, "fluid.get", nullptr,
    params_fluid_set_fog, 8,
    true
};
static const MethodRegistration reg_fluid_set_fog(desc_fluid_set_fog);

static const MethodParam params_fluid_set_fog_shader[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"absorption_coefficient", "float", false, "", nullptr, nullptr, "number", false},
    {"absorption_color", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"anisotropy", "float", false, "", nullptr, nullptr, "number", false},
    {"anisotropy_back", "float", false, "", nullptr, nullptr, "number", false},
    {"density_cutoff", "float", false, "", nullptr, nullptr, "number", false},
    {"density_multiplier", "float", false, "", nullptr, nullptr, "number", false},
    {"lobe_mix", "float", false, "", nullptr, nullptr, "number", false},
    {"max_steps", "int", false, "", nullptr, nullptr, "number", false},
    {"multi_scatter", "float", false, "", nullptr, nullptr, "number", false},
    {"random_walk", "bool", false, "", nullptr, nullptr, "bool", false},
    {"random_walk_exact_events", "int", false, "", nullptr, nullptr, "number", false},
    {"random_walk_max_events", "int", false, "", nullptr, nullptr, "number", false},
    {"scattering_coefficient", "float", false, "", nullptr, nullptr, "number", false},
    {"scattering_color", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"shadow_steps", "int", false, "", nullptr, nullptr, "number", false},
    {"shadow_strength", "float", false, "", nullptr, nullptr, "number", false},
    {"shadow_stride", "int", false, "", nullptr, nullptr, "number", false},
    {"voxel_step_multiplier", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_set_fog_shader = {
    "fluid.set_fog_shader", "fluid",
    "Edit the fog-view medium of a liquid domain; omitted keys are unchanged",
    "The shader the panel's 'Edit Fog Medium...' opens. Edited in place and republished, so it repaints a paused frame without a simulation step. density_multiplier scales the splatted density (a packed cell is ~1); colors are 0..1. anisotropy_back -0.99..0 and lobe_mix 0..1 shape the dual-lobe HG phase; multi_scatter 0..1 is the multi-scatter approximation (phase isotropization + softened self-shadow). RayFusion's volume path does not read anisotropy_back/lobe_mix/multi_scatter yet: they change Vulkan RT only. random_walk (bool) turns on path-traced multiple scattering in Vulkan RT: a random walk of real scattering events with sun/light next-event estimation replaces the single-scatter march, and multi_scatter is ignored. Needed for bright high-albedo media (snow, cloud); slower and noisier per sample, so render with more spp. random_walk_max_events 8..512 (default 32, clamped) cuts long walks; a walk that keeps hitting it darkens the medium. In a thin, sunlit layer almost all visible light comes from the first few events (8 already looks the same); thick bright media (clouds, deep snow) need more. Falls back to the march for emissive volumes, Volume Graph materials and overlapping media. RayFusion and OptiX do not implement it. random_walk_exact_events 1..512 (default 4, clamped): events walked with the TRUE phase and sigma before the walk switches to the similarity medium (sigma_s*(1-g), isotropic phase; g = mean cosine of the dual lobe, only when g > 0.05). The camera flight is always exact, so silhouettes do not move. Cuts the event count of forward-peaked media (snow g 0.8..0.99) by ~1/(1-g); set it to random_walk_max_events to keep the walk exact. voxel_step_multiplier (step in voxels) also sets the random walk flight and shadow-chord step (min 0.25 voxel): the walk costs ~distance/step, so at fog resolution 4x raising it from 0.5 to 1-2 is the main speed knob (measured 2026-10-05: 4x walk 15.3 s vs 1x 7.6 s at the same multiplier). shadow_steps (min 2) is also the random walk's sample count per light chord at every scattering event, and a chord stops once transmittance < 0.25%; at 16 spp on the snow scene those chords were the walk's largest cost (347M shadow vs 270M scattering density samples), so it is the second speed knob after voxel_step_multiplier.",
    "write", "SceneWrite", false, "any",
    "fluid|set|fog|shader|volume|appearance|density",
    "fluid.get_fog_shader|fluid.set_fog",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_fog_shader, 19,
    true
};
static const MethodRegistration reg_fluid_set_fog_shader(desc_fluid_set_fog_shader);

static const MethodParam params_fluid_set_grain_settings[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
    {"radius_m", "float", false, "", nullptr, nullptr, nullptr, false},
    {"sliding_damping_n_s_m", "float", false, "", nullptr, nullptr, nullptr, false},
    {"max_substeps", "int", false, "", nullptr, nullptr, "number", false},
    {"sleep", "bool", false, "The domain's sleep switch, for DEM and MPM alike. DEM: a grain slower than sleep_speed_m_s for sleep_time_s stops computing contacts until a faster grain touches it. MPM (snow/granular): when every parcel of the domain has rested for 3 frames (step_stats mpm_resting_particles) the frame runs no substep. Default true; false is the A/B reference.", nullptr, nullptr, nullptr, false},
    {"sleep_speed_m_s", "float", false, "0..1 m/s, absolute; translation speed and spin x radius below which a grain counts as still. Default 0.002.", nullptr, nullptr, nullptr, false},
    {"sleep_time_s", "float", false, "0.01..10 s a grain must stay still before it sleeps. Default 0.2.", nullptr, nullptr, nullptr, false},
    {"contact_resolution", "int", false, "", nullptr, nullptr, "number", false},
    {"fluid_coupling", "bool", false, "", nullptr, nullptr, nullptr, false},
    {"volume_exclusion", "bool", false, "", nullptr, nullptr, nullptr, false},
    {"stiffness_scale", "float", false, ".01..1000. Contact stiffness k = scale x 8e5 N/m per m x radius_m (1 = 2e4 N/m at 25 mm).", nullptr, nullptr, nullptr, false},
    {"radius_max_m", "float", false, "0=fixed; otherwise radius_m..min(4*radius_m,1 m). Birth locked.", nullptr, nullptr, nullptr, false},
    {"size_distribution", "string", false, "uniform, log_uniform or bimodal; number distribution.", nullptr, nullptr, nullptr, false},
    {"size_seed", "int", false, "0..2147483647; stable identity size seed. Birth locked.", nullptr, nullptr, "number", false},
    {"large_grain_fraction", "float", false, "0..1; bimodal number fraction at radius_max_m.", nullptr, nullptr, nullptr, false},
    {"compact_sleep_work", "any", false, "", nullptr, nullptr, nullptr, false},
    {"contact_probe_enabled", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_fluid_set_grain_settings = {
    "fluid.set_grain_settings", "fluid",
    "Configure the domain side of the DEM grain solver (resolution, stiffness scale, numerics, coupling, sleep)",
    "The domain authors only radius_m, stiffness_scale, sliding_damping_n_s_m, contact_resolution, max_substeps, fluid_coupling, volume_exclusion, sleep, sleep_speed_m_s, sleep_time_s (docs/dev/MADDE_UI_TEK_OTORITE.md U2/U3). Grains run when a substance in reach of the domain (a flow source aimed at it first, then bound substances, then the Default Substance) is granular with granular_transport=dem; there is no enabled switch. The grain MATERIAL is that substance's (substance.set grain_friction, grain_rolling_friction, grain_twisting_friction, grain_restitution, grain_tangential_stiffness_ratio, grain_packing_fraction, grain_real_radius_m, grain_water_capacity_fraction, grain_absorption_rate_per_s, grain_drying_rate_per_s, grain_contact_angle_deg; bridge surface tension is the liquid substance's liquid_surface_tension_n_m). One grain material per domain. wet_grains is derived: on when the grain substance holds water (capacity > 0) and the domain has liquid or a source pours wet grains (flow_source grain_birth_saturation). The old keys are rejected with their new home; saved scenes drop them and the loader logs which. Contact stiffness k = stiffness_scale x 8e5 N/m per m x radius_m (scale 1 = 2e4 N/m at 25 mm; k ~ r keeps the impact overlap fraction); an old stiffness_n_m converts to the scale on load. All size-distribution settings need an empty domain (fixed at birth); contact and coupling settings apply on the next step. contact_resolution 8..200 (default 24) substeps per binary collision; max_substeps 1..4096 is a safety cap. fluid.matter_models grain_ownership reports wanted/enabled/reset_pending/substance/blockers/liquid/wet_grains/notes and the material the solver runs; grain_diagnostics.runtime reports substeps, dispatches, substep_limit and contact counts. Variable physical sizes: radius_m is the minimum; radius_max_m=0 preserves fixed size, otherwise radius_m..min(4*radius_m,1 m). size_distribution=uniform|log_uniform|bimodal; bimodal selects the maximum with large_grain_fraction by count. size_seed fixes radii by stable particle identity. All five size fields require empty particles. Mass scales as radius cubed; inertia, pair/wall contact, wet capacity, gas/liquid/thermal coupling and render diameter use that radius. GPU grain shader revision 30 is required. Mixed-size contact history starts at 64, with four mask words and standalone budgeted retry up to 128; the CFL bound follows contact capacity. Runtime reports contact_history_capacity and contact_history_retries. Mixed-size neighbour lists start at 128 and standalone DEM can retry list overflow with budgeted growth; fixed-size baseline remains 32. Runtime reports neighbour_list_capacity and neighbour_list_retries. Existing neighbour/contact capacity limits still reject dense oversized neighbourhoods explicitly; no contact is silently dropped. See docs/dev/DEM_SIZE_DISTRIBUTION.md.",
    "write", "SceneWrite", false, "Validated settings",
    "fluid|set|grain|settings|write",
    "fluid.grain_settings|fluid.reset|fluid.matter_models",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_grain_settings, 17,
    true
};
static const MethodRegistration reg_fluid_set_grain_settings(desc_fluid_set_grain_settings);

static const MethodParam params_fluid_set_label_views[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"reset", "bool", false, "", nullptr, nullptr, "bool", false},
    {"routes", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_fluid_set_label_views = {
    "fluid.set_label_views", "fluid",
    "Route a liquid's particle STATE labels to views: routes {label: follow|sdf|splat|fog|hidden}; reset restores the design table",
    "Labels: unknown body spray foam bubble mist frozen. Defaults: spray follows its substance; foam/bubble -> splat, mist -> fog, the rest follow their substance. Explicitly saved or user-selected spray routes are retained. The substance (binding representation or domain default) still decides where 'follow' parcels go. The spray/foam/bubble rows ALSO route the domain's whitewater (massless secondary particles): for whitewater, sdf = a white medium in the surface volume, fog = deposited into the fog volume. Read back with fluid.get: label_routes, views[].labels, views[].particles, views[].whitewater, hidden_particles; fluid.get_whitewater views. Render only; unknown names fail the whole call.",
    "write", "SceneWrite", false, "any",
    "fluid|set|label|views|view|spray|splat|render|appearance",
    "fluid.get|fluid.set_substance_material",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_label_views, 3,
    true
};
static const MethodRegistration reg_fluid_set_label_views(desc_fluid_set_label_views);

static const MethodParam params_fluid_set_lanes[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
    {"gas_lane_enabled", "boolean", true, "", nullptr, nullptr, "bool", true},
    {"liquid_lane_enabled", "boolean", true, "", nullptr, nullptr, "bool", true},
};
static const MethodDescriptor desc_fluid_set_lanes = {
    "fluid.set_lanes", "fluid",
    "Enable gas and/or liquid through the shared Matter lane service",
    "Both switches are required, and at least one must be true. Changing populated domains or disabling a lane used by a source/DEM substance is rejected unchanged. Reset live content and retarget or remove sources first. No-op requests preserve state. On a successful change only this domain layout is synchronized; the frame cache is invalidated. UI uses this same service.",
    "write", "SceneWrite", false, "Same fields as fluid.get_lanes",
    "fluid|set|lanes|matter|lane|write",
    "fluid.get_lanes|fluid.reset|flow_source.update",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_lanes, 3,
    true
};
static const MethodRegistration reg_fluid_set_lanes(desc_fluid_set_lanes);

static const MethodParam params_fluid_set_param[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"anisotropy_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"anisotropy_max_stretch", "float", false, "", nullptr, nullptr, "number", false},
    {"anisotropy_neighbor_min", "float", false, "", nullptr, nullptr, "number", false},
    {"anisotropy_radius_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"backend", "string", false, "", nullptr, nullptr, "string", false},
    {"boundary", "string", false, "", nullptr, nullptr, "string", false},
    {"coord_space", "any", false, "", nullptr, nullptr, nullptr, false},
    {"default_substance", "string", false, "", nullptr, nullptr, "string", false},
    {"device", "string", false, "", nullptr, nullptr, "string", false},
    {"domain_max", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"domain_min", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"fog_autoconversion_kg_m3", "float", false, "", nullptr, nullptr, "number", false},
    {"fog_autoconversion_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"fog_ceiling_kg_m3", "float", false, "", nullptr, nullptr, "number", false},
    {"granular_max_solver_substeps", "float", false, "", nullptr, nullptr, "number", false},
    {"kernel_radius_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"matter_liquid_multirate", "any", false, "", nullptr, nullptr, nullptr, false},
    {"max_auto_resolution", "float", false, "", nullptr, nullptr, "number", false},
    {"max_particles", "float", false, "", nullptr, nullptr, "number", false},
    {"narrow_band_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"particle_radius_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"pore_amount", "float", false, "", nullptr, nullptr, "number", false},
    {"pore_detail", "float", false, "", nullptr, nullptr, "number", false},
    {"pore_scale", "float", false, "", nullptr, nullptr, "number", false},
    {"position_smoothing", "float", false, "", nullptr, nullptr, "number", false},
    {"pressure_iterations", "int", false, "", "24", nullptr, "number", false},
    {"pressure_iterations_grid_scaled", "bool", false, "", "true", nullptr, "bool", false},
    {"pressure_relative_residual", "float", false, "", nullptr, nullptr, "number", false},
    {"render_mode", "string", false, "", nullptr, nullptr, "string", false},
    {"smoothing_iterations", "float", false, "", nullptr, nullptr, "number", false},
    {"solid_phase", "bool", false, "", nullptr, nullptr, "bool", false},
    {"solid_phase_fill", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_gpu", "bool", false, "", nullptr, nullptr, "bool", false},
    {"surface_material", "string", false, "", nullptr, nullptr, "string", false},
    {"surface_offset_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_resolution_multiplier", "float", false, "", nullptr, nullptr, "number", false},
    {"thermal_air_cooling_rate", "any", false, "", nullptr, nullptr, nullptr, false},
    {"thermal_contact_cooling_rate", "any", false, "", nullptr, nullptr, nullptr, false},
    {"thermal_liquid_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"uvw_refresh_period", "float", false, "", nullptr, nullptr, "number", false},
    {"viscosity_sweeps", "float", false, "", nullptr, nullptr, "number", false},
    {"viscosity_wall_slip", "float", false, "", nullptr, nullptr, "number", false},
    {"visible", "bool", false, "", nullptr, nullptr, "bool", false},
    {"voxel_size", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_set_param = {
    "fluid.set_param", "fluid",
    "Update domain numerical, rendering and thermal settings; select its default substance",
    "pressure_iterations (cap, >= 1) and pressure_relative_residual set the liquid pressure solve; fluid.list_domains reports pressure_cg_iterations / max_iterations / final_relative_residual (iterations at the cap with a residual above target = unconverged, the liquid compresses) and seed_* (recipe, requested vs emitted particles, seed_truncated when Max Particles cut the seed). default_substance names a library substance and applies its solver hints once. Physics is resolved from that substance each step. Derive a project substance and use substance.set to edit viscosity, granular material, freezing and fuel properties. Legacy preset, chemistry_preset and material physics setters are rejected. Other fields retain overlay semantics. render_mode accepts particles/splat, surface/sdf and fog (aliases volume_fog, volume); on a liquid 'fog' raymarches the splatted density with the domain VolumeShader, on a gas domain 'volume' is the plain gas route. Reads return the canonical name ('fog' for a liquid). A SurfaceSDF substance override claims the single domain volume, so a fog domain with one draws that surface, not fog (substance_materials effective_representation says which). fluid.get reports active_density_cells / max_density, the fog mode's input. The retired virtual_particles/virtual/adaptive names are refused with an error. Changing voxel_size or the bounds invalidates the bake for that domain. Surface keys (surface_resolution_multiplier 1..4, kernel/particle radius, smoothing, anisotropy_*) refine the RENDERED surface without touching the simulation and are rejected out of range, not clamped. Numerical thermal_* keys control cooling; selecting Wax applies its thermal hints; read the result back as fluid.get thermal_frozen_particles / thermal_min_kelvin, and thermal_cold_unsupported > 0 with nothing frozen means the liquid is cold but touches no collider or closed wall. Explicit numerical and surface settings are applied after substance solver hints. Granular substeps are adaptive: wave/strain CFL requests are fully granted on CPU and GPU, preserving the authored Young modulus. granular_max_solver_substeps is a legacy compatibility field (stored/clamped to 1..64); it no longer limits physical substeps. Closed, inviscid Vulkan granular domains without solid/frozen parcels keep particle velocity/affine on device between substeps. Positions remain available to the host for occupancy and material coordinates. Compare total_ms and upload/download_bytes; deferred GPU execution can be charged to advect_ms instead of g2p_ms. max_auto_resolution (>= 32, no ceiling) is the per-axis grid density knob for gas or liquid; raising it keeps the voxel and adds cells, lowering re-derives a coarser voxel (same rule as the panel). An enforced resource budget may still coarsen the grid and a GPU grid stops at ~1080^3 cells (32-bit face indices): read fluid.get resolution / voxel_size, not the knob. max_particles has no ceiling (>= 1). matter_liquid_multirate was removed 2026-11-11 and is refused: a liquid + MPM domain always runs the liquid's transfer and projection on its own CFL clock, the MPM lane every elastic substep, coupled by pore drag and the pressure's push on the MPM grid clock (fluid.step_stats mixed_stages.liquid_steps / liquid_multirate report it).",
    "write", "SceneWrite", false, "any",
    "fluid|set|param|simulation|configure|viscosity|granular|render-mode|backend",
    "fluid.get|fluid.set_substance_material|substance.get|substance.derive|substance.set",
    "fluid.create_domain", "timeline.set_frame", "fluid.get|render.probe", "simulation_cache",
    params_fluid_set_param, 46,
    true
};
static const MethodRegistration reg_fluid_set_param(desc_fluid_set_param);

static const MethodParam params_fluid_set_phase_grid[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
    {"phase", "string", true, "", nullptr, nullptr, "string", true},
    {"inherit", "boolean", false, "", "false", nullptr, "bool", false},
    {"bounds_min", "array", false, "", nullptr, nullptr, nullptr, false},
    {"bounds_max", "array", false, "", nullptr, nullptr, nullptr, false},
    {"voxel", "number", false, "", "0.1", nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_set_phase_grid = {
    "fluid.set_phase_grid", "fluid",
    "Configure one phase grid through the shared validated domain service",
    "Restarts grid simulation and invalidates frame cache. phase is gas or liquid. inherit=true restores logical domain layout without bounds. Otherwise finite strictly ordered 3-number world bounds are required, with voxel >= 1e-6 meters. Invalid requests do not mutate settings/cache. Bounds follow logical domain movement; effective cubic grids may over-cover short axes after clamping.",
    "write", "SceneWrite", false, "Resulting requested/planned phase grids (measured=false until synchronized)",
    "fluid|set|phase|grid|matter|write",
    "fluid.get_phase_grids",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_phase_grid, 6,
    true
};
static const MethodRegistration reg_fluid_set_phase_grid(desc_fluid_set_phase_grid);

static const MethodParam params_fluid_set_phase_output[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_fluid_set_phase_output = {
    "fluid.set_phase_output", "fluid",
    "Choose rendering by current phase for every substance in one Matter domain",
    "Render-only undoable overlay. Solid/liquid accept follow|sdf|splat|fog|hidden. Gas is a grid field and accepts follow|fog|hidden. Explicit carrier phase overrides label routes, including spray; follow restores substance/label behavior. Frozen or granular/elastic carriers are solid; fluid carriers are liquid; unresolved state follows legacy routes. No virtual emitters, new particles, retagging, reset, physics changes or simulation-cache invalidation. Unknown fields and invalid routes reject the whole patch. Omitted fields keep their values. Both project save/load paths retain this table. Gas Hidden hides the gas-grid contribution, preserving carrier Fog. Gas visibility does not open boundaries or change atmospheric exchange.",
    "write", "SceneWrite", true, "object",
    "fluid|set|phase|output",
    "fluid.get_phase_output|fluid.set_label_views|fluid.set_substance_material",
    nullptr, nullptr, "fluid.get_phase_output", nullptr,
    params_fluid_set_phase_output, 1,
    true
};
static const MethodRegistration reg_fluid_set_phase_output(desc_fluid_set_phase_output);

static const MethodParam params_fluid_set_pore_exchange[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_fluid_set_pore_exchange = {
    "fluid.set_pore_exchange", "fluid",
    "Configure conservative pore exchange and saturation-dependent granular strength/appearance",
    "Transactional shared UI/Python/IPC service. Closed Vulkan Matter for exchange/wet physics; canonical Water + Sand/Soil/Gravel. Exact dry rest masses are retained, transport adds pore water. Wet friction/dilatancy interpolate to saturated multipliers; additive capillary cohesion is 4*S*(1-S)*peak Pa; local positive pore pressure is scale*rho_water*g*h*S^2 and reduces compressive strength. This empirical cell-head closure is not a pressure PDE or a buoyancy guarantee. Wet appearance uses the same canonical mass/capacity saturation in eight granular splat material bands, with a separate full-wet appearance threshold (default 0.05 pore filling). This appearance sensitivity does not change water mass or the constitutive response. Existing settings deserialize disabled. Invalid/unknown values reject the complete patch; wet porosity edits are refused. Drainage refills a local Water parcel or reserves one birth per cell; without capacity water stays in pores. cache v11 keeps pore sidecars; the policy fingerprint requires rebaking.",
    "write", "SceneWrite", false, "Validated C5 settings",
    "fluid|set|pore|exchange|matter|pores|absorption|drainage|write",
    "fluid.matter_models|flow_source.create",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_pore_exchange, 1,
    true
};
static const MethodRegistration reg_fluid_set_pore_exchange(desc_fluid_set_pore_exchange);

static const MethodParam params_fluid_set_seed_source_settings[] = {
    {"settings", "object", true, "Shared auto_capacity (bool), memory_guard (bool), particles_per_cell (integer 1..64), settle (bool), settle_max_steps (integer 1..4000), settle_tolerance (number 0..1 meters)", nullptr, nullptr, nullptr, true},
};
static const MethodDescriptor desc_fluid_set_seed_source_settings = {
    "fluid.set_seed_source_settings", "fluid",
    "Set shared continuum seed density and initial settle settings",
    "Box bounds are world coordinates; nonempty mesh_object uses the existing flat mesh-volume resolver. Sources are produced once on Apply/reset, never per frame. Material/domain/custom temperature policies are separate from ambient Heat Exchange. Editing recipes does not reseed live particles; Apply replaces all layers transactionally, returns the timeline to frame zero and arms shared settling. Overlapping layer AABBs, missing meshes, insufficient particle capacity and incompatible DEM/MPM materials reject generation with live particles preserved. Continuum PPC is shared; DEM uses physical radius. One DEM material and one MPM material per domain, including potential emitter materials. Full schema and limits: docs/dev/MATTER_SEED_SOURCES.md. auto_capacity defaults true and computes a conservative recipe capacity plus 15 percent and 64 slots on successful Apply/reset. Manual max_particles remains available with auto_capacity=false. memory_guard defaults true; planning allowances use 4096 host bytes and 2048 GPU bytes per planned particle plus 1024/512 bytes per grid cell. These are heuristic allowances, not measured peak allocations. A guard rejects above 70 percent of measured available RAM or Vulkan compute GPU budget; unmeasured devices are not treated as zero. memory_guard=false makes the warning advisory. Neither setting changes grid resolution or material physics. Memory measurements are cached for up to one second. Viewport box edits use update_seed_source bounds; mesh transforms use existing object authoring.",
    "write", "SceneWrite", false, "Domain, enabled recipe mode, sources, resolved_birth_kelvin, environment_kelvin, density/capacity and pending_recipe_changes; plan with per-layer particle_upper_bound, suggested_capacity, heuristic host/GPU planning bytes and measured memory availability",
    "fluid|set|seed|source|settings|matter|layers|initial|temperature",
    "fluid.get_seed_sources|fluid.apply_seed_sources|fluid.matter_models",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_seed_source_settings, 1,
    true
};
static const MethodRegistration reg_fluid_set_seed_source_settings(desc_fluid_set_seed_source_settings);

static const MethodParam params_fluid_set_splat_geometry[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"near_mesh_shape", "string", false, "Scene exemplars, seeded rounded rocks, or convex angular grains", nullptr, "scene|rock|voronoi", "string", false},
    {"near_mesh_source_materials", "bool", false, "Preserve original per-face materials on near scene exemplars; overrides domain/substance/wet bands only on those meshes", nullptr, nullptr, "bool", false},
    {"geometry", "string", false, "", nullptr, nullptr, "string", false},
    {"geometry_source", "string", false, "", nullptr, nullptr, "string", false},
    {"grain_size_variation", "float", false, "", nullptr, nullptr, "number", false},
    {"granular_physical_carriers", "bool", false, "", nullptr, nullptr, "bool", false},
    {"near_mesh_budget", "float", false, "", nullptr, nullptr, "number", false},
    {"near_mesh_distance", "float", false, "", nullptr, nullptr, "number", false},
    {"near_mesh_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"near_mesh_sources", "array", false, "", nullptr, nullptr, "string[]", false},
    {"radius_factor", "float", false, "", nullptr, nullptr, "number", false},
    {"size_multiplier", "float", false, "", nullptr, nullptr, "number", false},
    {"subdivisions", "int", false, "", nullptr, nullptr, "number", false},
    {"virtual_grain_budget", "float", false, "", nullptr, nullptr, "number", false},
    {"virtual_grains", "int", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_set_splat_geometry = {
    "fluid.set_splat_geometry", "fluid",
    "Set splat geometry, size and render-only particle refinement",
    "Overlay semantics - keys you do not send keep their value. subdivisions 0..3 = 20/80/320/1280 triangles per splat (default 0); each level multiplies raster triangles and RT BLAS memory by four. geometry 'icosphere' is the procedural sphere cloud on RT (splat_triangles 0); 'icosphere_mesh' forces the triangle icosphere. Procedural granular spheres have a PPC-derived minimum radius equal to one MPM point's represented volume. granular_physical_carriers=true draws exactly one sphere per physical granular MPM carrier and disables attached virtual clusters for the primary sand body; this is the high-resolution granular default. virtual_grains 1..32 remains the low-resolution fill count and always controls procedural liquid/whitewater children. Virtual children are pulled toward a distance- and direction-weighted average of nearby stable carrier candidates; spray, foam and bubbles use the same proxy contract. grain_size_variation 0..0.75 varies deterministic child diameters while opposite pairs preserve represented volume. virtual_grain_budget 1000000..32000000 is a user-controlled domain cap. Its effective child count is derived from Max Particles plus enabled Max Foam, so live particle-count changes do not change proxy topology. Read primary_visual_children, whitewater_visual_children, virtual_grains_requested, virtual_grains_effective, virtual_grain_count, virtual_grain_budget and virtual_grain_rt_estimated_bytes with fluid.get; virtual_grain_count includes splat-routed whitewater. The memory estimate covers RT proxy inputs before acceleration-structure scratch. geometry 'scene_object' requires geometry_source naming a live scene node; its primary particles do not use virtual children, while procedural whitewater still does. near_mesh_shape=scene|rock|voronoi selects scene exemplars, 16 seeded rounded rocks, or a deterministic up-to-16-cell convex Voronoi library. near_mesh_source_materials=true preserves each scene exemplar face material, overriding the near domain/substance/wet material bindings; distant spheres keep their materials. Near-camera grain meshes (render-only, K0 of docs/dev/KUM_TANE_GEOMETRISI_VE_MINERAL_KARISIMI.md): near_mesh_enabled, near_mesh_sources (live scene nodes, e.g. physics.fracture_object shard_objects), near_mesh_distance (> 0 m from the active camera), near_mesh_budget (mesh instances). Needs geometry icosphere; legacy-only domains use one primary visual shape per carrier (whitewater refinement is unchanged); independent source mesh carriers bypass sphere refinement. These domain geometry/near_mesh defaults apply to initial fills and legacy domain-inheriting sources. Use fluid.set_substance_splat_geometry for canonical per-substance Splat geometry. Particles inside the distance become triangle instances of an exemplar (stable per particle_id, volume-matched to the sphere), the rest stay procedural spheres. fluid.get grain_mesh_near reports status (off/active/why not), near_instances, near_over_budget, sphere_instances, mesh_slots, exemplars, exemplar_triangles, mean_volume_scale. Out-of-range values are rejected, not clamped.",
    "write", "SceneWrite", false, "any",
    "fluid|set|splat|geometry|simulation|render|appearance|performance",
    "fluid.set_splat_material|fluid.set_param",
    nullptr, nullptr, "fluid.get|viewport.frame_telemetry", nullptr,
    params_fluid_set_splat_geometry, 16,
    true
};
static const MethodRegistration reg_fluid_set_splat_geometry(desc_fluid_set_splat_geometry);

static const MethodParam params_fluid_set_splat_material[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"material", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_set_splat_material = {
    "fluid.set_splat_material", "fluid",
    "Set the material used for particle splat rendering of a domain",
    nullptr,
    "write", "SceneWrite", false, "any",
    "fluid|set|splat|material|simulation|render|appearance",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_splat_material, 2,
    true
};
static const MethodRegistration reg_fluid_set_splat_material(desc_fluid_set_splat_material);

static const MethodParam params_fluid_set_substance_material[] = {
    {"domain", "string", true, "Fluid domain name", nullptr, nullptr, "string", false},
    {"substance", "string", true, "Substance id from msf.substances", nullptr, nullptr, "string", false},
    {"phase", "string", false, "Static solid block flag: solid blocks the flow as a fixed obstacle. Liquid parcels melt and freeze by temperature, so their phase is derived, not set here", nullptr, "liquid|solid", "string", false},
    {"representation", "string", false, "How the substance is rendered", nullptr, nullptr, "string", false},
    {"kinematic_viscosity", "float", false, "", nullptr, nullptr, "number", false},
    {"material", "string", false, "", "", nullptr, "string", false},
    {"miscibility", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_set_substance_material = {
    "fluid.set_substance_material", "fluid",
    "Bind a substance (its physical identity, phase and representation) to a fluid domain",
    "Phase is the static solid block flag (liquid parcels melt and freeze by temperature, so their phase is derived). The parcel's constitutive model comes from its Substance alone. representation selects inherit|splat|sdf|fog drawing.",
    "write", "SceneWrite", false, "any",
    "fluid|set|substance|material|simulation|phase|msf",
    "substance.list|fluid.set_splat_material|fluid.set_param",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_substance_material, 7,
    true
};
static const MethodRegistration reg_fluid_set_substance_material(desc_fluid_set_substance_material);

static const MethodParam params_fluid_set_substance_splat_geometry[] = {
    {"domain", "string", true, "Existing domain name", nullptr, nullptr, "string", true},
    {"substance", "string", true, "Substance output binding name", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_fluid_set_substance_splat_geometry = {
    "fluid.set_substance_splat_geometry", "fluid",
    "Set the scene geometry representing one substance in Splat output",
    "Undoable render-only overlay stored per domain/substance, independent of emitters. sphere uses procedural spheres. scene_object selects one or more live flat scene meshes, chosen stably per particle at all distances. mesh_grains optionally falls back to spheres beyond near_distance or mesh_budget. Original face materials and UVs are preserved when source_materials=true. Non-Splat body output is unchanged. Empty/duplicate/missing geometry, invalid modes/distances/budgets and unknown fields are rejected atomically. Geometry does not change physics. The procedural generator only creates scene objects and is independent.",
    "write", "SceneWrite", true, "object",
    "fluid|set|substance|splat|geometry",
    "fluid.get_substance_splat_geometry|fluid.set_substance_material|scene.generate_grains",
    nullptr, nullptr, "fluid.get_substance_splat_geometry", nullptr,
    params_fluid_set_substance_splat_geometry, 2,
    true
};
static const MethodRegistration reg_fluid_set_substance_splat_geometry(desc_fluid_set_substance_splat_geometry);

static const MethodParam params_fluid_set_surface_interior[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"absorption_coefficient", "float", false, "", nullptr, nullptr, "number", false},
    {"absorption_color", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"refraction_tint", "vec3", false, "", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_fluid_set_surface_interior = {
    "fluid.set_surface_interior", "fluid",
    "Set a liquid body's depth absorption (color x coefficient per world unit) and built-in refraction tint; omitted keys are unchanged",
    "The panel's 'Liquid Body' block edits the same fields. Fails until the surface has been drawn once (the sync creates and tunes the shader; an untuned preset renders the body black). Colors are clamped to 0..1.",
    "write", "SceneWrite", false, "any",
    "fluid|set|surface|interior|sdf|absorption|tint|appearance",
    "fluid.get_surface_interior|fluid.set_param",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_surface_interior, 4,
    true
};
static const MethodRegistration reg_fluid_set_surface_interior(desc_fluid_set_surface_interior);

static const MethodParam params_fluid_set_visual_samples[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
    {"settings", "object", true, "", nullptr, nullptr, nullptr, true},
};
static const MethodDescriptor desc_fluid_set_visual_samples = {
    "fluid.set_visual_samples", "fluid",
    "Author persistent field-sample refinement without changing physical particle capacity",
    "Atomic patch: enabled, target_volume (m3), max_samples (1..4000000), seed, cfl (0..1 exclusive zero), max_substeps, reseed_hysteresis (0..0.5), working_budget_mb (16..16384). CPU staging reserves 768 bytes per maximum sample plus physical render staging. Open/closed domains supported; periodic and spatial wet appearance explicitly rejected. DEM grains, frozen parcels and spray remain physical. Uses existing splat geometry/source selections. Undoable, saved in project; visual checkpoints persist in cache v21. Old caches require reset/rebake when enabled. GPU sample transport is not implemented.",
    "write", "SceneWrite", false, "any",
    "fluid|set|visual|samples",
    "fluid.visual_samples|fluid.set_splat_geometry",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_visual_samples, 2,
    true
};
static const MethodRegistration reg_fluid_set_visual_samples(desc_fluid_set_visual_samples);

static const MethodParam params_fluid_set_wall_contact[] = {
    {"domain", "string", true, "Particle matter domain name or id", nullptr, nullptr, "string", false},
    {"settings", "object", false, "Atomic partial object: friction [0,2], restitution [0,1], adhesion_pa [0,1e9] Pa.", "{}", nullptr, nullptr, false},
};
static const MethodDescriptor desc_fluid_set_wall_contact = {
    "fluid.set_wall_contact", "fluid",
    "Set shared domain-wall friction, restitution and adhesion for liquid, MPM and DEM.",
    "settings is an atomic partial object: friction in [0,2], restitution in [0,1]. Unknown keys, non-numbers and non-finite/out-of-range values fail without modifying settings. Mesh collider surfaces are independent. Restitution controls liquid/DEM impacts. MPM grid and particle escape contact are non-rebounding; MPM elasticity is determined by its material stress. adhesion_pa is tensile/cohesive wall traction in Pa, finite in [0,1e9], default 0. It is separate from viscous no-slip and wetting angle. Continuum uses adhesion*dt/(rho*h); DEM uses projected grain area and an established contact. Open/Periodic boundaries keep settings but disable wall contact. Adhesive DEM runs without sleeping optimization.",
    "write", "SceneWrite", false, "object",
    "fluid|set|wall|contact|simulation|friction|mpm|dem",
    nullptr,
    nullptr, nullptr, "fluid.get_wall_contact", "simulation_cache",
    params_fluid_set_wall_contact, 2,
    true
};
static const MethodRegistration reg_fluid_set_wall_contact(desc_fluid_set_wall_contact);

static const MethodParam params_fluid_set_whitewater[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"bubble_min_neighbors", "int", false, "", nullptr, nullptr, "number", false},
    {"buoyancy", "float", false, "", nullptr, nullptr, "number", false},
    {"crest_cos", "float", false, "", nullptr, nullptr, "number", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"fluid_drag", "float", false, "", nullptr, nullptr, "number", false},
    {"ke_max", "float", false, "", nullptr, nullptr, "number", false},
    {"ke_min", "float", false, "", nullptr, nullptr, "number", false},
    {"lifetime", "float", false, "", nullptr, nullptr, "number", false},
    {"max_foam", "int", false, "", nullptr, nullptr, "number", false},
    {"neighbor_radius_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"render_mode", "any", false, "", nullptr, nullptr, nullptr, false},
    {"spawn_jitter_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"spray_drag", "float", false, "", nullptr, nullptr, "number", false},
    {"spray_max_neighbors", "int", false, "", nullptr, nullptr, "number", false},
    {"ta_max", "float", false, "", nullptr, nullptr, "number", false},
    {"ta_min", "float", false, "", nullptr, nullptr, "number", false},
    {"trapped_air_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"volume_bubble_strength", "float", false, "", nullptr, nullptr, "number", false},
    {"volume_color", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"volume_density", "float", false, "", nullptr, nullptr, "number", false},
    {"volume_opacity", "float", false, "", nullptr, nullptr, "number", false},
    {"volume_spray_strength", "float", false, "", nullptr, nullptr, "number", false},
    {"wave_crest_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"wc_max", "float", false, "", nullptr, nullptr, "number", false},
    {"wc_min", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_set_whitewater = {
    "fluid.set_whitewater", "fluid",
    "Edit whitewater settings by key (enabled, rates, potential ranges, thresholds, dynamics, max_foam, volume_*); omitted keys are unchanged",
    "Validated as a whole before writing. Generation/dynamics changes drop the RAM timeline cache (foam is simulated state); render-only keys repaint. render_mode was removed and is rejected: where each type is drawn is fluid.set_label_views (spray/foam/bubble rows).",
    "write", "SceneWrite", false, "any",
    "fluid|set|whitewater|foam|spray|bubble|simulation",
    "fluid.get_whitewater|fluid.set_label_views",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_set_whitewater, 26,
    true
};
static const MethodRegistration reg_fluid_set_whitewater(desc_fluid_set_whitewater);

static const MethodParam params_fluid_settle[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"displacement_m", "float", false, "", "0.0002", nullptr, "number", false},
    {"max_steps", "int", false, "", "240", nullptr, "number", false},
    {"on_seed", "bool", false, "", "true", nullptr, "bool", false},
    {"request", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_fluid_settle = {
    "fluid.settle", "fluid",
    "Relax a fluid/matter domain's particles to rest before t = 0",
    "A seed is not an equilibrium (grains placed without their radius, no contact carrying the bed's weight, sub-cell density noise in liquid). With on_seed (default true) every seed is relaxed at the start of the next step: the domain's own solver steps run with time, sources, heat, gas, foam and MSF stopped, and all velocities and spins are zeroed after each step. It stops when the 95th percentile of per-step displacement is below displacement_m (m per step, default 0.0002), when it stops falling (settle_plateau: the solver's own floor) or at max_steps (default 240). request=true (default) relaxes the current particles too, e.g. a bed poured by sources. Omitted settings are kept. fluid.list_domains reports settle_on_seed/max_steps/displacement_m, settle_pending, settle_ran, settle_converged, settle_plateau, settle_steps, settle_particles, settle_first_p95_m, settle_residual_p95_m, settle_ms, and live_motion_samples/mean_m/p95_m/max_m (last frame's displacement of a carrier sample, by position). Animated colliders are not sampled while settling.",
    "write", "SceneWrite", false, "any",
    "fluid|settle|simulation|reset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_settle, 5,
    true
};
static const MethodRegistration reg_fluid_settle(desc_fluid_settle);

static const MethodParam params_fluid_state_digest[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_state_digest = {
    "fluid.state_digest", "fluid",
    "Bit-exact fingerprint of a liquid domain's live particle state: count, FNV position/velocity hashes, centroid, mean speed, whitewater count/hash",
    "For determinism probes (Faz 2-W gate: enabling whitewater must leave the primary hashes unchanged). Hashes are hex strings; centroid/mean_speed are the tolerant view when runs are not bit-identical. bounds_min/max are canonical particle-center extrema in meters (not surface bounds); bounds_measured is false for empty or unstepped domains, whose bounds arrays are zero placeholders. Nonfinite particle positions reject the query. Python and IPC read the same core digest service. bounds_p05/bounds_p95 are the 5th/95th percentile particle positions per axis: the body's extent without the few strays that set min/max (use them for shape gates).",
    "write", "SceneWrite", false, "any",
    "fluid|state|digest|determinism|measure|verify|whitewater",
    "fluid.get|fluid.step|fluid.reset",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_state_digest, 1,
    true
};
static const MethodRegistration reg_fluid_state_digest(desc_fluid_state_digest);

static const MethodParam params_fluid_step[] = {
    {"dt", "float", false, "", "0.0166667", nullptr, "number", false},
};
static const MethodDescriptor desc_fluid_step = {
    "fluid.step", "fluid",
    "Advance the fluid solver by one timestep",
    "Steps the registered simulation world once. Like physics.step, advances the playhead at 24 fps and holds the manual-step claim until the user scrubs or plays; sim.control_state reports script_driving. Python and IPC use the same step service.",
    "write", "SceneWrite", false, "any",
    "fluid|step|simulation|advance",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_step, 1,
    true
};
static const MethodRegistration reg_fluid_step(desc_fluid_step);

static const MethodParam params_fluid_step_stats[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_step_stats = {
    "fluid.step_stats", "fluid",
    "Read the last fluid step's total time, requested GPU transfer bytes, call times, and actual GPU path",
    "Read measured first. total_ms is the complete liquid-domain wall time, including APIC, labels, whitewater and the density bridge. Bytes are requested transfers in the fluid domain step, including fluid coupling. upload_call_ms, download_call_ms, batch_end_ms, synchronize_ms and dispatch_call_ms are host call times; dispatch_call_ms is not kernel time. Cached-frame reads do not run the solver or refresh these counters. pressure_sparse_used and pressure_sparse_active_tiles/allocated_tiles/resident_bytes describe only the Vulkan pressure scratch pool, not the full fluid or gas grid. Unused sparse pressure reports zero; no runtime FPS or full sparse-storage acceptance is implied. viscosity_sparse_used and viscosity_sparse_active_tiles/allocated_tiles/resident_bytes describe only the implicit-viscosity MAC RHS tile pool; transfer_sparse_used and transfer_sparse_active_tiles/allocated_tiles/resident_bytes describe compact P2G/G2P velocity, weights and FLIP pages plus tile lookup. flip_sparse_used requires a successful compact FLIP gather; transfer_sparse_status reports dense fallback reasons. Projection/contact publication, host MAC arrays and gas storage remain dense; transfer pool bytes are additional resident storage, not net VRAM savings. collider_query_gpu / collider_query_ms / collider_query_error: mesh_bvh shell distances computed on the GPU this step (sim_collider_bvh_query); false with an error means the CPU loop ran (1.2 s/frame for 352k triangles over 885k cells, 2026-11-02). recovered_solid_particles: parcels teleported out of collider cells before P2G this frame; mpm_surface_pushed_particles: MPM parcels put back onto a collider's true surface (solid_phi < 0) instead -- MPM parcels resting in a cell whose centre is solid are left alone, so a nonzero recovered count on an elastic or snow body over a mesh/analytic collider is a regression. mpm_resting_particles: MPM parcels that REST this frame (docs/dev/MPM_UYUYAN_KAROLAR.md: slower than 0.1 m/s and asleep, or slower than 0.03 m/s and supported). When every parcel has rested for 3 frames the step runs no substep (gpu_status matter_asleep) and a resting MPM domain costs ~nothing; any parcel that does not rest keeps the whole domain awake and exact. Never with the domain sleep switch off (fluid.set_grain_settings sleep), a force field, liquid or elastic parcels, a moving collider, or on the frames after a context change (gravity, grid, collider set, particle count). viscosity_pcg_iterations / viscosity_pcg_relative_residual / viscosity_pcg_unconverged: the GPU viscous solve runs Jacobi-preconditioned CG to sqrt(r.z/r0.z0) < 1e-4 (max 500 iterations) instead of fixed Gauss-Seidel sweeps (16 sweeps applied 1/9..1/25 of honey's viscosity at h 2 mm); the largest iteration count and residual over the step's solves, and how many hit the cap. viscosity_sweeps (substance solver_viscosity_sweeps) now drives only the host reference path. mixed_stages reports the last successful mixed Vulkan step: measured, timing_kind=host_wall_including_waits, common_substeps, grid_steps and named stage rows (host_wall_ms, visits, dispatch/batch/synchronize calls and transfer bytes). These are host intervals including waits, not device kernel timestamps. Stage counters are part of the outer frame totals; do not add them again or add potentially nested wait timers. Use perf.gpu_kernel_timings separately for device timings. Absent/unmeasured phases are not measured zero-cost GPU work. mixed_stages.liquid_steps counts liquid transfers + projections this frame (== grid_steps unless mixed_stages.liquid_multirate).",
    "write", "SceneWrite", false, "any",
    "fluid|step|stats|simulation|performance|transfer|measurement",
    "fluid.step|particle.stats|perf.get_gpu_memory",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_step_stats, 1,
    true
};
static const MethodRegistration reg_fluid_step_stats(desc_fluid_step_stats);

static const MethodParam params_fluid_surface_parity[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_fluid_surface_parity = {
    "fluid.surface_parity", "fluid",
    "GPU surface builder vs the CPU reference on the same live particles: cell-by-cell SDF difference (max, mean, in metres and voxels), band and sign mismatches, material-coordinate residual difference, per-substance material mixture agreement, both build times",
    "Acceptance test of the GPU surface route (docs/dev/GPU_YUZEY_LEVEL_SET.md). Builds both from the domain's current host particles with the domain's level-set parameters and the render view selection; the GPU side uses temporary device buffers, so the live publication is untouched. compared_cells = cells inside the narrow band on either side. sign_mismatch counts cells where the surface lies on opposite sides (the visible failure); band_mismatch cells inside the band on one side only. gpu_ok=false with gpu_status names why the GPU route refused (anisotropic kernels, no Vulkan compute, a missing surface kernel). Read after a fluid.step. The live route itself is reported by fluid.get surface_route (cpu | gpu_host | gpu_live) and surface_gpu_status. composition_cpu / composition_gpu: whether each side built a per-substance material mixture (a domain whose substances all resolve to the domain material builds none on either side); composition_slot_mismatch counts cells whose material pair differs, composition_weight_max_abs the largest blend-weight difference.",
    "read", "Read", false, "any",
    "fluid|surface|parity|sdf|level-set|gpu|measure|verify",
    "fluid.get|fluid.set_param|fluid.step|perf.gpu_kernel_timings",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_surface_parity, 1,
    true
};
static const MethodRegistration reg_fluid_surface_parity(desc_fluid_surface_parity);

static const MethodParam params_fluid_update_seed_source[] = {
    {"id", "int", true, "Positive stable seed source ID returned by get_seed_sources", nullptr, nullptr, nullptr, true},
    {"settings", "object", true, "Mutable source fields, or particles_per_cell/settle/settle_max_steps/settle_tolerance for shared settings", nullptr, nullptr, nullptr, true},
};
static const MethodDescriptor desc_fluid_update_seed_source = {
    "fluid.update_seed_source", "fluid",
    "Edit one Matter layer recipe atomically",
    "Box bounds are world coordinates; nonempty mesh_object uses the existing flat mesh-volume resolver. Sources are produced once on Apply/reset, never per frame. Material/domain/custom temperature policies are separate from ambient Heat Exchange. Editing recipes does not reseed live particles; Apply replaces all layers transactionally, returns the timeline to frame zero and arms shared settling. Overlapping layer AABBs, missing meshes, insufficient particle capacity and incompatible DEM/MPM materials reject generation with live particles preserved. Continuum PPC is shared; DEM uses physical radius. One DEM material and one MPM material per domain, including potential emitter materials. Full schema and limits: docs/dev/MATTER_SEED_SOURCES.md. auto_capacity defaults true and computes a conservative recipe capacity plus 15 percent and 64 slots on successful Apply/reset. Manual max_particles remains available with auto_capacity=false. memory_guard defaults true; planning allowances use 4096 host bytes and 2048 GPU bytes per planned particle plus 1024/512 bytes per grid cell. These are heuristic allowances, not measured peak allocations. A guard rejects above 70 percent of measured available RAM or Vulkan compute GPU budget; unmeasured devices are not treated as zero. memory_guard=false makes the warning advisory. Neither setting changes grid resolution or material physics. Memory measurements are cached for up to one second. Viewport box edits use update_seed_source bounds; mesh transforms use existing object authoring.",
    "write", "SceneWrite", false, "Domain, enabled recipe mode, sources, resolved_birth_kelvin, environment_kelvin, density/capacity and pending_recipe_changes; plan with per-layer particle_upper_bound, suggested_capacity, heuristic host/GPU planning bytes and measured memory availability",
    "fluid|update|seed|source|matter|layers|initial|temperature",
    "fluid.get_seed_sources|fluid.apply_seed_sources|fluid.matter_models",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_update_seed_source, 2,
    true
};
static const MethodRegistration reg_fluid_update_seed_source(desc_fluid_update_seed_source);

static const MethodParam params_fluid_visual_samples[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
    {"offset", "integer", false, "", "0", nullptr, nullptr, false},
    {"limit", "integer", false, "", "0", nullptr, nullptr, false},
};
static const MethodDescriptor desc_fluid_visual_samples = {
    "fluid.visual_samples", "fluid",
    "Read field-sample settings, publication status and an optional bounded sample page",
    "limit 0 means metadata only; maximum 256. cpu_soa_reconstruction is an explicit host route, separate per source/substance/mechanics stream. It is not the projected solver MAC field. current=false distinguishes publication failure from a valid empty sample population. Physics, Fog and SurfaceSDF continue to use canonical physical state.",
    "read", "Read", false, "any",
    "fluid|visual|samples|splat|density|mesh|render",
    "fluid.set_visual_samples|fluid.reset_visual_samples|fluid.state_digest",
    nullptr, nullptr, nullptr, nullptr,
    params_fluid_visual_samples, 3,
    true
};
static const MethodRegistration reg_fluid_visual_samples(desc_fluid_visual_samples);

static const MethodParam params_forcefield_create[] = {
    {"type", "string", true, "", nullptr, nullptr, "string", false},
    {"name", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_forcefield_create = {
    "forcefield.create", "forcefield",
    "Create a force field of the given type and return its name",
    nullptr,
    "write", "SceneWrite", false, "any",
    "forcefield|create|simulation|wind|vortex|turbulence|gravity",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_forcefield_create, 2,
    true
};
static const MethodRegistration reg_forcefield_create(desc_forcefield_create);

static const MethodParam params_forcefield_evaluate[] = {
    {"position", "vec3", true, "", nullptr, nullptr, "vec3", false},
    {"time", "float", false, "", "0.0", nullptr, "number", false},
    {"velocity", "vec3", false, "", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_forcefield_evaluate = {
    "forcefield.evaluate", "forcefield",
    "Evaluate the combined force fields at a world position and return the resulting acceleration",
    "The way to check a field really reaches a place, rather than inferring it from how a simulation looks.",
    "read", "Read", false, "any",
    "forcefield|evaluate|measure|verify|probe|force",
    "forcefield.set_param",
    nullptr, nullptr, nullptr, nullptr,
    params_forcefield_evaluate, 3,
    true
};
static const MethodRegistration reg_forcefield_evaluate(desc_forcefield_evaluate);

static const MethodParam params_forcefield_get[] = {
    {"field", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_forcefield_get = {
    "forcefield.get", "forcefield",
    "Return one force field's full settings",
    nullptr,
    "read", "Read", false, "any",
    "forcefield|get|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_forcefield_get, 1,
    true
};
static const MethodRegistration reg_forcefield_get(desc_forcefield_get);

static const MethodDescriptor desc_forcefield_list = {
    "forcefield.list", "forcefield",
    "List the force fields in the scene",
    nullptr,
    "read", "Read", false, "any",
    "forcefield|list|simulation|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_forcefield_list(desc_forcefield_list);

static const MethodParam params_forcefield_remove[] = {
    {"field", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_forcefield_remove = {
    "forcefield.remove", "forcefield",
    "Delete a force field",
    nullptr,
    "write", "SceneWrite", false, "any",
    "forcefield|remove|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_forcefield_remove, 1,
    true
};
static const MethodRegistration reg_forcefield_remove(desc_forcefield_remove);

static const MethodParam params_forcefield_set_param[] = {
    {"field", "string", true, "", nullptr, nullptr, "string", false},
    {"affects_cloth", "bool", false, "", nullptr, nullptr, "bool", false},
    {"affects_fluid", "bool", false, "", nullptr, nullptr, "bool", false},
    {"affects_gas", "bool", false, "", nullptr, nullptr, "bool", false},
    {"affects_particles", "bool", false, "", nullptr, nullptr, "bool", false},
    {"affects_rigidbody", "bool", false, "", nullptr, nullptr, "bool", false},
    {"axis", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"direction", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"end_frame", "float", false, "", nullptr, nullptr, "number", false},
    {"falloff", "string", false, "", nullptr, nullptr, "string", false},
    {"falloff_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"fluid_curl_detail", "float", false, "", nullptr, nullptr, "number", false},
    {"fluid_drag_coupling", "float", false, "", nullptr, nullptr, "number", false},
    {"fluid_surface_depth", "float", false, "", nullptr, nullptr, "number", false},
    {"fluid_surface_drag", "bool", false, "", nullptr, nullptr, "bool", false},
    {"inner_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"inward_force", "float", false, "", nullptr, nullptr, "number", false},
    {"linear_drag", "float", false, "", nullptr, nullptr, "number", false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
    {"noise_amplitude", "float", false, "", nullptr, nullptr, "number", false},
    {"noise_frequency", "float", false, "", nullptr, nullptr, "number", false},
    {"noise_lacunarity", "float", false, "", nullptr, nullptr, "number", false},
    {"noise_octaves", "int", false, "", nullptr, nullptr, "number", false},
    {"noise_persistence", "float", false, "", nullptr, nullptr, "number", false},
    {"noise_seed", "int", false, "", nullptr, nullptr, "number", false},
    {"noise_speed", "float", false, "", nullptr, nullptr, "number", false},
    {"phase", "float", false, "", nullptr, nullptr, "number", false},
    {"position", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"quadratic_drag", "float", false, "", nullptr, nullptr, "number", false},
    {"rotation", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"scale", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"shape", "string", false, "", nullptr, nullptr, "string", false},
    {"start_frame", "float", false, "", nullptr, nullptr, "number", false},
    {"strength", "float", false, "", nullptr, nullptr, "number", false},
    {"thermal_delta_kelvin", "float", false, "", nullptr, nullptr, "number", false},
    {"thermal_rate_per_s", "float", false, "", nullptr, nullptr, "number", false},
    {"type", "string", false, "", nullptr, nullptr, "string", false},
    {"upward_force", "float", false, "", nullptr, nullptr, "number", false},
    {"use_noise", "bool", false, "", nullptr, nullptr, "bool", false},
    {"visible", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_forcefield_set_param = {
    "forcefield.set_param", "forcefield",
    "Update a force field: shape, strength, falloff, noise, drag and which solvers it affects",
    "A force field is spatial - it is NOT attached to a domain. Which solvers feel it is decided by the affects_* flags.",
    "write", "SceneWrite", false, "any",
    "forcefield|set|param|simulation|wind|turbulence|drag|configure",
    "forcefield.evaluate",
    nullptr, nullptr, nullptr, nullptr,
    params_forcefield_set_param, 41,
    true
};
static const MethodRegistration reg_forcefield_set_param(desc_forcefield_set_param);

static const MethodDescriptor desc_forcefield_types = {
    "forcefield.types", "forcefield",
    "List the available force-field types",
    nullptr,
    "read", "Read", false, "any",
    "forcefield|types|simulation|wind|vortex|drag",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_forcefield_types(desc_forcefield_types);

static const MethodParam params_game_blackboard[] = {
    {"config", "object", false, "", nullptr, nullptr, nullptr, false},
    {"operation", "string", false, "", "status", nullptr, "string", false},
};
static const MethodDescriptor desc_game_blackboard = {
    "game.blackboard", "game",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "game|blackboard",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_game_blackboard, 2,
    false
};
static const MethodRegistration reg_game_blackboard(desc_game_blackboard);

static const MethodParam params_game_components[] = {
    {"config", "object", false, "", nullptr, nullptr, nullptr, false},
    {"operation", "string", false, "", "status", nullptr, "string", false},
};
static const MethodDescriptor desc_game_components = {
    "game.components", "game",
    "Inspect runtime components or edit the authored entity component document",
    "authored.status returns {entities}. authored.patch accepts config.entities as an object keyed by entity name and updates the RTP authoring document as well as the live registry. Null removes an entry. Authored changes require Studio with Playtest stopped. Existing operations such as status and set operate on the live registry.",
    "write", "SceneWrite", false, "any",
    "game|components",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_game_components, 2,
    true
};
static const MethodRegistration reg_game_components(desc_game_components);

static const MethodParam params_game_debug_overlay[] = {
    {"config", "object", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_game_debug_overlay = {
    "game.debug_overlay", "game",
    "Read or update Studio's Playtest debug overlays",
    "An empty config reads the current settings. Specify one or more boolean keys: colliders, triggers, domains. Validation is atomic. Settings are session-local.",
    "write", "SceneWrite", false, "any",
    "game|debug|overlay",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_game_debug_overlay, 1,
    true
};
static const MethodRegistration reg_game_debug_overlay(desc_game_debug_overlay);

static const MethodParam params_game_input_inject[] = {
    {"config", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_game_input_inject = {
    "game.input_inject", "game",
    "Inject virtual third-person player input (move, look, action, sprint, interact) for scripted playtests",
    "Empty config or status_only=true only returns the virtual input queue status. Otherwise requires the third-person controller to be ready, no final render job running, and (Studio only) an active game.playtest. Fields: move [x,y] numbers, look_delta [dx,dy] numbers, action string forward|back|left|right|sprint|interact (sets the matching axis or flag), sprint bool, interact bool, duration_s number (how long the command holds), clear bool (drop queued input first), replace bool (replace instead of append). Fails when the queue is full. Returns the virtual input status.",
    "write", "SceneWrite", false, "any",
    "game|input|inject|playtest|player|controller|move|look",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_game_input_inject, 1,
    true
};
static const MethodRegistration reg_game_input_inject(desc_game_input_inject);

static const MethodParam params_game_inspector_workspace[] = {
    {"mode", "string", true, "", nullptr, "['scene_world', 'terrain_environment', 'lookdev_hair_paint', 'sim_physics', 'gameplay_ui']", "string", false},
};
static const MethodDescriptor desc_game_inspector_workspace = {
    "game.inspector_workspace", "game",
    "Focus the existing Studio Inspector tools for a workspace",
    "Uses the same workspace mapping as the Template Hub. Returns workspace_mode and properties_tab. Studio only.",
    "write", "SceneWrite", false, "any",
    "game|inspector|workspace",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_game_inspector_workspace, 1,
    true
};
static const MethodRegistration reg_game_inspector_workspace(desc_game_inspector_workspace);

static const MethodDescriptor desc_game_modules = {
    "game.modules", "game",
    "List registered game modules with their rule action types and event types",
    "Read-only view of Game::registry(): {modules: [ids], actions: [{type, module}], events: [{type, module}], hooks: [{module, phases: [lifecycle phase names the module implements, e.g. before_project_open, after_project_open, setup_pending, reconcile, apply_setup, live_tick, surface_tick, frame_end, publish]}]}. Engine-generic entries belong to game.core; a game module (paint = the balloon paint room) owns its own. Use it to verify a module registered; a missing action or event type means game.rules / game.post_event will reject it.",
    "read", "Read", false, "any",
    "game|modules",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_game_modules(desc_game_modules);

static const MethodParam params_game_playtest[] = {
    {"operation", "string", false, "", "status", "['status', 'start', 'stop', 'pause', 'resume', 'step', 'eject', 'possess']", "string", false},
};
static const MethodDescriptor desc_game_playtest = {
    "game.playtest", "game",
    "Control the Studio Playtest transport",
    "start enters live Playtest. stop restores the previous simulation mode and editor camera. pause freezes the gameplay clock and character drive; resume continues them. step requires a paused Playtest and queues one 1/60 second tick. Poll status.step_pending and status.steps_completed for completion. eject releases a ready third-person camera and input to the editor without ending the session. possess returns control to the character. Camera handoff preserves the current pause state. Status includes active, paused, ejected, step_pending, steps_completed, third_person_ready and module status. Studio only.",
    "write", "SceneWrite", false, "any",
    "game|playtest|play|studio|live|billboard|background",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_game_playtest, 1,
    true
};
static const MethodRegistration reg_game_playtest(desc_game_playtest);

static const MethodParam params_game_post_event[] = {
    {"event", "object", true, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_game_post_event = {
    "game.post_event", "game",
    "Post a validated named game event to the shared bounded queue",
    "event object requires canonical type; optional target <=128 bytes, person int32 >=-1, finite value within +/-1e9, position/normal finite vec3 within +/-10000. Time is assigned by the local runtime. Queue overflow is counted in session status.",
    "write", "SceneWrite", false, "any",
    "game|post|event",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_game_post_event, 1,
    true
};
static const MethodRegistration reg_game_post_event(desc_game_post_event);

static const MethodDescriptor desc_game_rules = {
    "game.rules", "game",
    "Read normalized shared session rules and per-rule fire counters",
    nullptr,
    "read", "Read", false, "any",
    "game|rules",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_game_rules(desc_game_rules);

static const MethodParam params_game_rules_v2[] = {
    {"config", "object", false, "", nullptr, nullptr, nullptr, false},
    {"operation", "string", false, "", "status", nullptr, "string", false},
};
static const MethodDescriptor desc_game_rules_v2 = {
    "game.rules_v2", "game",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "game|rules|v2",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_game_rules_v2, 2,
    false
};
static const MethodRegistration reg_game_rules_v2(desc_game_rules_v2);

static const MethodDescriptor desc_game_runtime_tier = {
    "game.runtime_tier", "game",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "game|runtime|tier",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_game_runtime_tier(desc_game_runtime_tier);

static const MethodParam params_game_session[] = {
    {"operation", "string", false, "", "status", nullptr, "string", false},
    {"config", "object", false, "", "{}", nullptr, nullptr, false},
};
static const MethodDescriptor desc_game_session = {
    "game.session", "game",
    "Configure, start, stop, reset or read the shared paint-room session",
    "operation status/configure/start/stop/reset. Configure config: duration_seconds 0.25..3600 (180), finale_seconds (8), reset_seconds (3), coverage_goal 0.001..1 (0.65), auto_start boolean (false), rules array <=128, zones array <=32, contact_targets flat mesh names <=64. Rules id/event/action, optional state/target/min_value/cooldown_seconds/min_persons/group_window_seconds. Actions paint.dab, paint.reset, balloon.burst, audio.play. States attract/playing/finale/resetting. Stop/reset enter resetting and clear paint on the next live tick. Shared main-thread live scene clock, dt capped at 0.25 s; transient configuration not project-persisted. The command endpoint requires SceneWrite even for status. Action room.reset (2026-11-16) = paint cleared AND popped balloons respawned (paint.wet_demo reset); the session's resetting state now emits room.reset instead of paint.reset. paint.reset still clears paint only.",
    "write", "SceneWrite", false, "any",
    "game|session",
    "game.rules|game.post_event|input.set_body_poses|paint.wet_coverage",
    nullptr, nullptr, nullptr, nullptr,
    params_game_session, 2,
    true
};
static const MethodRegistration reg_game_session(desc_game_session);

static const MethodDescriptor desc_game_surface_query = {
    "game.surface_query", "game",
    nullptr,
    nullptr,
    "read", "Read", false, "any",
    "game|surface|query",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_game_surface_query(desc_game_surface_query);

static const MethodParam params_gas_clear[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"clear_seed", "bool", false, "", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_gas_clear = {
    "gas.clear", "gas",
    "Clear a gas domain's fields",
    nullptr,
    "write", "SceneWrite", false, "any",
    "gas|clear|simulation|reset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_gas_clear, 2,
    true
};
static const MethodRegistration reg_gas_clear(desc_gas_clear);

static const MethodParam params_gas_create_domain[] = {
    {"domain_max", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"domain_min", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
    {"type", "string", false, "", nullptr, nullptr, "string", false},
    {"voxel_size", "float", false, "", "0.05", nullptr, "number", false},
};
static const MethodDescriptor desc_gas_create_domain = {
    "gas.create_domain", "gas",
    "Create a gas grid domain over a world-space box",
    "Same handler as fluid.create_domain with type defaulting to gas.",
    "write", "SceneWrite", false, "FluidDomainInfo",
    "gas|create|domain|simulation|smoke|fire",
    "gas.set_settings|flow_source.create",
    nullptr, nullptr, nullptr, nullptr,
    params_gas_create_domain, 5,
    true
};
static const MethodRegistration reg_gas_create_domain(desc_gas_create_domain);

static const MethodParam params_gas_field_stats[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"bins", "int", false, "", "64", nullptr, "number", false},
    {"density_threshold", "float", false, "", "0.01", nullptr, "number", false},
};
static const MethodDescriptor desc_gas_field_stats = {
    "gas.field_stats", "gas",
    "Measure percentiles and histograms of a live gas field and of the same cells through the emission chain",
    "Read-only over cells above density_threshold (default 0.01, bins default 64). Check `measured`, `temperature_measured` and `emission_measured` first: a channel not computed reads 0, which is not a measured zero. Emission needs independent_emission and an enabled color ramp, and omits the flame field. `limited_cells` counts cells above the radiance limiter's knee; emission_luminance is before the limit; voxel_optical_depth is peak RGB after soot burnout. Temperature is solver heat x 3000. `flame` covers burning cells only, above 1e-3; `flame_measured` false means the field is not on the host.",
    "write", "SceneWrite", false, "any",
    "gas|field|stats|measure|verify|volume|temperature|emission|histogram",
    "gas.measure_plume|gas.fit_temperature_range",
    nullptr, nullptr, nullptr, nullptr,
    params_gas_field_stats, 3,
    true
};
static const MethodRegistration reg_gas_field_stats(desc_gas_field_stats);

static const MethodParam params_gas_fit_temperature_range[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"fit_gamma", "bool", false, "", nullptr, nullptr, "bool", false},
    {"floor_kelvin", "float", false, "", nullptr, nullptr, "number", false},
    {"high_percentile", "float", false, "", nullptr, nullptr, "number", false},
    {"low_percentile", "float", false, "", nullptr, nullptr, "number", false},
    {"median_target", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_gas_fit_temperature_range = {
    "gas.fit_temperature_range", "gas",
    "Fit a gas material's temperature range and gamma to the current field",
    "Writes temperature_min/max from low_percentile (default 1) and high_percentile (99.5) over cells at or above floor_kelvin (800), and, with fit_gamma, temperature_gamma so the median lands on median_target (0.5). Writes once and does not follow later frames, so a sequence does not flicker; fit on a representative frame. Resets accumulation.",
    "write", "SceneWrite", false, "any",
    "gas|fit|temperature|range|material|emission",
    "gas.field_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_gas_fit_temperature_range, 6,
    true
};
static const MethodRegistration reg_gas_fit_temperature_range(desc_gas_fit_temperature_range);

static const MethodParam params_gas_get[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_gas_get = {
    "gas.get", "gas",
    "Return one gas domain's complete settings and live counters",
    nullptr,
    "read", "Read", false, "any",
    "gas|get|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_gas_get, 1,
    true
};
static const MethodRegistration reg_gas_get(desc_gas_get);

static const MethodParam params_gas_get_settings[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_gas_get_settings = {
    "gas.get_settings", "gas",
    "Read a gas domain's solver settings: fire, buoyancy, turbulence, quality and resource budget",
    nullptr,
    "read", "Read", false, "any",
    "gas|get|settings|simulation|fire|smoke",
    "gas.set_settings",
    nullptr, nullptr, nullptr, nullptr,
    params_gas_get_settings, 1,
    true
};
static const MethodRegistration reg_gas_get_settings(desc_gas_get_settings);

static const MethodParam params_gas_get_shader[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_gas_get_shader = {
    "gas.get_shader", "gas",
    "Read a gas domain's volume shading settings",
    "Reports the ray-march budget too (voxel_step_multiplier, max_steps, shadow_steps/stride/strength).",
    "read", "Read", false, "any",
    "gas|get|shader|render|appearance|volume",
    "gas.set_shader",
    nullptr, nullptr, nullptr, nullptr,
    params_gas_get_shader, 1,
    true
};
static const MethodRegistration reg_gas_get_shader(desc_gas_get_shader);

static const MethodDescriptor desc_gas_list_domains = {
    "gas.list_domains", "gas",
    "List every gas and fluid domain with its settings",
    " Surface telemetry includes surface_work_cells (padded scheduled tile lanes), surface_bin_cells (physical bins independent of refinement), and surface_bin_ms/surface_anisotropy_ms/surface_schedule_ms/surface_gather_ms/surface_smooth_ms CPU wall times. surface_build_ms includes dense output initialization and all producer work; these do not include downstream NanoVDB upload/render time. surface_anisotropy_ms is the legacy name for particle preparation time: temporary centre smoothing plus covariance/eigensolve when anisotropy is enabled. Position smoothing applies to spherical and anisotropic kernels; zero restores raw centres. Sparse UVW extension covers filtered surface support and preserves advected residual coordinates.",
    "read", "Read", false, "any",
    "gas|list|domains|simulation|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_gas_list_domains(desc_gas_list_domains);

static const MethodParam params_gas_measure_plume[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"density_threshold", "float", false, "", "0.01", nullptr, "number", false},
};
static const MethodDescriptor desc_gas_measure_plume = {
    "gas.measure_plume", "gas",
    "Measure a live gas field: plume extent, cap height above the domain floor, widest slice, peak/mean heat, lid clipping",
    "Check `measured` FIRST: every extent reads 0 both for an empty domain and for one that could not be sampled. `touching_ceiling` true means the cap's shape is the domain lid, not the stratification, and the other numbers describe a clipped cloud.",
    "write", "SceneWrite", false, "any",
    "gas|measure|plume|verify|volume",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_gas_measure_plume, 2,
    true
};
static const MethodRegistration reg_gas_measure_plume(desc_gas_measure_plume);

static const MethodParam params_gas_pressure_pulse[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", true},
    {"center", "any", false, "", nullptr, nullptr, "number[]", false},
    {"coupling", "float", false, "", "1.0", nullptr, "number", false},
    {"duration_seconds", "float", false, "", "0.02", nullptr, "number", false},
    {"peak_pressure_kpa", "float", false, "", "0.0", nullptr, "number", false},
    {"radius", "float", false, "", "1.0", nullptr, "number", false},
};
static const MethodDescriptor desc_gas_pressure_pulse = {
    "gas.pressure_pulse", "gas",
    "Inject a pressure pulse into a gas domain, as an explosion or blast wave",
    nullptr,
    "write", "SceneWrite", false, "any",
    "gas|pressure|pulse|simulation|explosion|blast|shockwave",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_gas_pressure_pulse, 6,
    true
};
static const MethodRegistration reg_gas_pressure_pulse(desc_gas_pressure_pulse);

static const MethodParam params_gas_remove_domain[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_gas_remove_domain = {
    "gas.remove_domain", "gas",
    "Delete a gas domain",
    nullptr,
    "write", "SceneWrite", false, "any",
    "gas|remove|domain|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_gas_remove_domain, 1,
    true
};
static const MethodRegistration reg_gas_remove_domain(desc_gas_remove_domain);

static const MethodDescriptor desc_gas_reset = {
    "gas.reset", "gas",
    "Reset every gas and fluid simulation to frame zero",
    nullptr,
    "write", "SceneWrite", false, "any",
    "gas|reset|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_gas_reset(desc_gas_reset);

static const MethodParam params_gas_set_param[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"anisotropy_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"anisotropy_max_stretch", "float", false, "", nullptr, nullptr, "number", false},
    {"anisotropy_neighbor_min", "float", false, "", nullptr, nullptr, "number", false},
    {"anisotropy_radius_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"backend", "string", false, "", nullptr, nullptr, "string", false},
    {"boundary", "string", false, "", nullptr, nullptr, "string", false},
    {"coord_space", "any", false, "", nullptr, nullptr, nullptr, false},
    {"default_substance", "string", false, "", nullptr, nullptr, "string", false},
    {"device", "string", false, "", nullptr, nullptr, "string", false},
    {"domain_max", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"domain_min", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"fog_autoconversion_kg_m3", "float", false, "", nullptr, nullptr, "number", false},
    {"fog_autoconversion_rate", "float", false, "", nullptr, nullptr, "number", false},
    {"fog_ceiling_kg_m3", "float", false, "", nullptr, nullptr, "number", false},
    {"granular_max_solver_substeps", "float", false, "", nullptr, nullptr, "number", false},
    {"kernel_radius_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"matter_liquid_multirate", "any", false, "", nullptr, nullptr, nullptr, false},
    {"max_auto_resolution", "float", false, "", nullptr, nullptr, "number", false},
    {"max_particles", "float", false, "", nullptr, nullptr, "number", false},
    {"narrow_band_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"particle_radius_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"pore_amount", "float", false, "", nullptr, nullptr, "number", false},
    {"pore_detail", "float", false, "", nullptr, nullptr, "number", false},
    {"pore_scale", "float", false, "", nullptr, nullptr, "number", false},
    {"position_smoothing", "float", false, "", nullptr, nullptr, "number", false},
    {"pressure_iterations", "int", false, "", "24", nullptr, "number", false},
    {"pressure_iterations_grid_scaled", "bool", false, "", "true", nullptr, "bool", false},
    {"pressure_relative_residual", "float", false, "", nullptr, nullptr, "number", false},
    {"render_mode", "string", false, "", nullptr, nullptr, "string", false},
    {"smoothing_iterations", "float", false, "", nullptr, nullptr, "number", false},
    {"solid_phase", "bool", false, "", nullptr, nullptr, "bool", false},
    {"solid_phase_fill", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_gpu", "bool", false, "", nullptr, nullptr, "bool", false},
    {"surface_material", "string", false, "", nullptr, nullptr, "string", false},
    {"surface_offset_voxels", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_resolution_multiplier", "float", false, "", nullptr, nullptr, "number", false},
    {"thermal_air_cooling_rate", "any", false, "", nullptr, nullptr, nullptr, false},
    {"thermal_contact_cooling_rate", "any", false, "", nullptr, nullptr, nullptr, false},
    {"thermal_liquid_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"uvw_refresh_period", "float", false, "", nullptr, nullptr, "number", false},
    {"viscosity_sweeps", "float", false, "", nullptr, nullptr, "number", false},
    {"viscosity_wall_slip", "float", false, "", nullptr, nullptr, "number", false},
    {"visible", "bool", false, "", nullptr, nullptr, "bool", false},
    {"voxel_size", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_gas_set_param = {
    "gas.set_param", "gas",
    "Update any field of a gas domain (same overlay setter as fluid.set_param)",
    nullptr,
    "write", "SceneWrite", false, "any",
    "gas|set|param|simulation|configure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_gas_set_param, 46,
    true
};
static const MethodRegistration reg_gas_set_param(desc_gas_set_param);

static const MethodParam params_gas_set_settings[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"fire_enabled", "bool", false, "Run combustion in this domain", nullptr, nullptr, "bool", false},
    {"ignition_temperature", "float", false, "Temperature at which fuel ignites, in Kelvin", nullptr, nullptr, "number", false},
    {"burn_rate", "float", false, "How fast fuel is consumed once lit", nullptr, nullptr, "number", false},
    {"heat_release", "float", false, "Temperature added per unit of fuel burned", nullptr, nullptr, "number", false},
    {"smoke_generation", "float", false, "Smoke produced per unit of fuel burned", nullptr, nullptr, "number", false},
    {"ambient_stratification", "float", false, "", nullptr, nullptr, "number", false},
    {"buoyancy_density", "float", false, "", nullptr, nullptr, "number", false},
    {"buoyancy_heat", "float", false, "", nullptr, nullptr, "number", false},
    {"density_dissipation", "float", false, "", nullptr, nullptr, "number", false},
    {"dissipation_override", "bool", false, "", nullptr, nullptr, "bool", false},
    {"enforce_resource_budget", "bool", false, "", nullptr, nullptr, "bool", false},
    {"fire_expansion", "float", false, "", nullptr, nullptr, "number", false},
    {"fire_max_temperature", "float", false, "", nullptr, nullptr, "number", false},
    {"flame_dissipation", "float", false, "", nullptr, nullptr, "number", false},
    {"fuel_dissipation", "float", false, "", nullptr, nullptr, "number", false},
    {"inherit_atmosphere", "bool", false, "", nullptr, nullptr, "bool", false},
    {"pressure_iterations", "int", false, "", nullptr, nullptr, "number", false},
    {"quality_profile", "string", false, "", nullptr, nullptr, "string", false},
    {"render_to_nanovdb", "bool", false, "", nullptr, nullptr, "bool", false},
    {"resource_budget_mb", "int", false, "", nullptr, nullptr, "number", false},
    {"structural_coupling_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"structural_event_interval", "float", false, "", nullptr, nullptr, "number", false},
    {"structural_min_intensity", "float", false, "", nullptr, nullptr, "number", false},
    {"structural_pressure_scale", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_dust_emission", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_dust_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"surface_dust_max_density", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_dust_supply", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_dust_temperature", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_dust_threshold", "float", false, "", nullptr, nullptr, "number", false},
    {"temperature_dissipation", "float", false, "", nullptr, nullptr, "number", false},
    {"turbulence_lacunarity", "float", false, "", nullptr, nullptr, "number", false},
    {"turbulence_octaves", "int", false, "", nullptr, nullptr, "number", false},
    {"turbulence_persistence", "float", false, "", nullptr, nullptr, "number", false},
    {"turbulence_scale", "float", false, "", nullptr, nullptr, "number", false},
    {"turbulence_speed", "float", false, "", nullptr, nullptr, "number", false},
    {"turbulence_strength", "float", false, "", nullptr, nullptr, "number", false},
    {"use_sparse_tiles", "bool", false, "", nullptr, nullptr, "bool", false},
    {"vorticity", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_gas_set_settings = {
    "gas.set_settings", "gas",
    "Configure a gas domain's solver: fire and ignition, burn rate, heat release, buoyancy, turbulence, vorticity and resource budget",
    "This is the SOLVER. Appearance - colour, emission, density scale - lives in gas.set_shader, and the two are read back separately; a fire that simulates but looks wrong is usually a shader setting, not a solver setting.",
    "write", "SceneWrite", false, "any",
    "gas|set|settings|simulation|fire|smoke|ignite|burn|buoyancy|turbulence",
    "gas.get_settings|gas.set_shader|flow_source.create",
    "gas.create_domain", "gas.set_shader|flow_source.create|timeline.set_frame", "gas.get_settings|render.probe", "simulation_cache",
    params_gas_set_settings, 40,
    true
};
static const MethodRegistration reg_gas_set_settings(desc_gas_set_settings);

static const MethodParam params_gas_set_shader[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
    {"absorption_coefficient", "float", false, "", nullptr, nullptr, "number", false},
    {"blackbody_intensity", "float", false, "", nullptr, nullptr, "number", false},
    {"density_cutoff", "float", false, "", nullptr, nullptr, "number", false},
    {"density_multiplier", "float", false, "", nullptr, nullptr, "number", false},
    {"max_steps", "int", false, "", nullptr, nullptr, "number", false},
    {"preset", "string", false, "", nullptr, nullptr, "string", false},
    {"random_walk", "bool", false, "", nullptr, nullptr, "bool", false},
    {"random_walk_exact_events", "int", false, "", nullptr, nullptr, "number", false},
    {"random_walk_max_events", "int", false, "", nullptr, nullptr, "number", false},
    {"scattering_coefficient", "float", false, "", nullptr, nullptr, "number", false},
    {"shadow_steps", "int", false, "", nullptr, nullptr, "number", false},
    {"shadow_strength", "float", false, "", nullptr, nullptr, "number", false},
    {"shadow_stride", "int", false, "", nullptr, nullptr, "number", false},
    {"temperature_max", "float", false, "", nullptr, nullptr, "number", false},
    {"temperature_min", "float", false, "", nullptr, nullptr, "number", false},
    {"voxel_step_multiplier", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_gas_set_shader = {
    "gas.set_shader", "gas",
    "Set a gas domain's volume appearance and ray-march budget: preset, density, absorption/scattering, blackbody emission and the temperature range it maps, plus sample spacing and step ceilings",
    "temperature_min/max define the window mapped to emission colour; a flame outside that window renders black however hot it is. voxel_step_multiplier is the primary sample spacing in VOXELS (0.5 = one sample every other voxel), so it follows domain resolution rather than a world constant; max_steps is a strict per-ray ceiling and is the dial that actually bounds cost. The realtime raster viewport applies its own ceiling on top (96/256/512 by viewport quality preset), so raising max_steps past it changes RT and the final render but not the viewport. random_walk (bool) turns on path-traced multiple scattering in Vulkan RT: a random walk of real scattering events with sun/light next-event estimation replaces the single-scatter march, and multi_scatter is ignored. Needed for bright high-albedo media (snow, cloud); slower and noisier per sample, so render with more spp. random_walk_max_events 8..512 (default 32, clamped) cuts long walks; a walk that keeps hitting it darkens the medium. In a thin, sunlit layer almost all visible light comes from the first few events (8 already looks the same); thick bright media (clouds, deep snow) need more. Falls back to the march for emissive volumes, Volume Graph materials and overlapping media. RayFusion and OptiX do not implement it. random_walk_exact_events 1..512 (default 4, clamped): events walked with the TRUE phase and sigma before the walk switches to the similarity medium (sigma_s*(1-g), isotropic phase; g = mean cosine of the dual lobe, only when g > 0.05). The camera flight is always exact, so silhouettes do not move. Cuts the event count of forward-peaked media (snow g 0.8..0.99) by ~1/(1-g); set it to random_walk_max_events to keep the walk exact. voxel_step_multiplier (step in voxels) also sets the random walk flight and shadow-chord step (min 0.25 voxel): the walk costs ~distance/step, so at fog resolution 4x raising it from 0.5 to 1-2 is the main speed knob (measured 2026-10-05: 4x walk 15.3 s vs 1x 7.6 s at the same multiplier). shadow_steps (min 2) is also the random walk's sample count per light chord at every scattering event, and a chord stops once transmittance < 0.25%; at 16 spp on the snow scene those chords were the walk's largest cost (347M shadow vs 270M scattering density samples), so it is the second speed knob after voxel_step_multiplier.",
    "write", "SceneWrite", false, "any",
    "gas|set|shader|render|appearance|volume|fire|colour|emission|blackbody|quality|raymarch|steps",
    "gas.get_shader|gas.set_settings",
    nullptr, nullptr, nullptr, nullptr,
    params_gas_set_shader, 17,
    true
};
static const MethodRegistration reg_gas_set_shader(desc_gas_set_shader);

static const MethodParam params_gas_step[] = {
    {"dt", "float", false, "", "0.0166667", nullptr, "number", false},
};
static const MethodDescriptor desc_gas_step = {
    "gas.step", "gas",
    "Advance the gas solver by one timestep",
    nullptr,
    "write", "SceneWrite", false, "any",
    "gas|step|simulation|advance",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_gas_step, 1,
    true
};
static const MethodRegistration reg_gas_step(desc_gas_step);

static const MethodParam params_gas_step_stats[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_gas_step_stats = {
    "gas.step_stats", "gas",
    "Per-stage timing breakdown of the last gas solver step, including physical inventory advection, grid size, CFL and field peaks",
    "Read `measured` FIRST - every timing is 0.0 both for a free stage and for a step that never ran, so an idle domain otherwise records as a 0 ms step, which in an optimisation A/B reads as a total win. inventory_advection_ms measures GPU kg/J transport/conservation on the resident path. inventory_transport is idle, cpu, gpu_resident_idle, gpu_resident or gpu_failed. Resident physics has zero full-grid kg/J upload/download; snapshot/query counters report explicit consumers separately. Timeline cache can still read snapshots every frame. inventory_step_held/error require reset after device failure. gpu_surface_exchange_ms includes compact parcel publication. Times are HOST WALL TIME around each call, so a GPU row includes the submit/fence the host waited on; that is the cost the frame pays, not isolated kernel time. cfl above 1 means the semi-Lagrangian trace jumps more than one cell per step and smears detail. liquid_boundary_cells and liquid_boundary_mean_velocity report the overlapping liquid cells imposed on gas as moving walls.",
    "write", "SceneWrite", false, "any",
    "gas|step|stats|simulation|performance|timing|profiling|optimisation|cfl",
    "particle.stats|gas.get_settings|gas.measure_plume|perf.get_gpu_memory",
    nullptr, nullptr, nullptr, nullptr,
    params_gas_step_stats, 1,
    true
};
static const MethodRegistration reg_gas_step_stats(desc_gas_step_stats);

static const MethodDescriptor desc_gas_structural_impulse_stats = {
    "gas.structural_impulse_stats", "gas",
    "Report the blast impulses the gas solver handed to the structural/fracture side",
    nullptr,
    "write", "SceneWrite", false, "any",
    "gas|structural|impulse|stats|diagnostics|blast|fracture|coupling",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_gas_structural_impulse_stats(desc_gas_structural_impulse_stats);

static const MethodParam params_geometry_cache_bake[] = {
    {"object_name", "string", true, "Flat mesh / Geometry Graph host object", nullptr, nullptr, "string", false},
    {"start_frame", "int", true, "First sampled timeline frame", nullptr, nullptr, "number", false},
    {"end_frame", "int", true, "Last sampled timeline frame", nullptr, nullptr, "number", false},
    {"frame_step", "int", false, "Distance between stored samples", "1", nullptr, "number", false},
};
static const MethodDescriptor desc_geometry_cache_bake = {
    "geometry_cache.bake", "geometry_cache",
    "Bake a fixed-topology mesh deformation clip from the canonical evaluated geometry",
    "Stores only local vertex positions. Bake is rejected if vertex count or index connectivity changes.",
    "write", "SceneWrite", false, "any",
    "geometry_cache|geometry|cache|bake|animation|deformation|vertex",
    "geometry_cache.status|geometry_cache.set_enabled|geometry_cache.clear|nodes.apply",
    nullptr, nullptr, nullptr, nullptr,
    params_geometry_cache_bake, 4,
    true
};
static const MethodRegistration reg_geometry_cache_bake(desc_geometry_cache_bake);

static const MethodParam params_geometry_cache_clear[] = {
    {"object_name", "string", true, "Cached flat mesh object", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_geometry_cache_clear = {
    "geometry_cache.clear", "geometry_cache",
    "Remove a baked deformation clip and restore live Geometry Graph evaluation",
    nullptr,
    "write", "SceneWrite", false, "any",
    "geometry_cache|geometry|cache|clear|animation",
    "geometry_cache.bake|geometry_cache.status",
    nullptr, nullptr, nullptr, nullptr,
    params_geometry_cache_clear, 1,
    true
};
static const MethodRegistration reg_geometry_cache_clear(desc_geometry_cache_clear);

static const MethodDescriptor desc_geometry_cache_self_test = {
    "geometry_cache.self_test", "geometry_cache",
    "Run fixed-topology position capture, interpolation and memory-accounting tests",
    nullptr,
    "read", "Read", false, "any",
    "geometry_cache|geometry|cache|self|test|animation|selftest|validation",
    "geometry_cache.bake|geometry_cache.status",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_geometry_cache_self_test(desc_geometry_cache_self_test);

static const MethodParam params_geometry_cache_set_enabled[] = {
    {"object_name", "string", true, "Cached flat mesh object", nullptr, nullptr, "string", false},
    {"enabled", "bool", true, "Use cached positions when true", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_geometry_cache_set_enabled = {
    "geometry_cache.set_enabled", "geometry_cache",
    "Switch an existing geometry cache between cached and live procedural playback",
    nullptr,
    "write", "SceneWrite", false, "any",
    "geometry_cache|geometry|cache|set|enabled|animation|playback|toggle",
    "geometry_cache.status|geometry_cache.bake",
    nullptr, nullptr, nullptr, nullptr,
    params_geometry_cache_set_enabled, 2,
    true
};
static const MethodRegistration reg_geometry_cache_set_enabled(desc_geometry_cache_set_enabled);

static const MethodParam params_geometry_cache_status[] = {
    {"object_name", "string", true, "Cached flat mesh object", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_geometry_cache_status = {
    "geometry_cache.status", "geometry_cache",
    "Inspect deformation-cache range, memory, topology validity and source staleness",
    nullptr,
    "read", "Read", false, "any",
    "geometry_cache|geometry|cache|status|animation|memory",
    "geometry_cache.bake|geometry_cache.set_enabled|geometry_cache.clear",
    nullptr, nullptr, nullptr, nullptr,
    params_geometry_cache_status, 1,
    true
};
static const MethodRegistration reg_geometry_cache_status(desc_geometry_cache_status);

static const MethodParam params_hair_apply_preset[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"preset", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_hair_apply_preset = {
    "hair.apply_preset", "hair",
    "Apply a built-in hair preset to a groom",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|apply|preset|style",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_apply_preset, 2,
    true
};
static const MethodRegistration reg_hair_apply_preset(desc_hair_apply_preset);

static const MethodParam params_hair_bake[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_hair_bake = {
    "hair.bake", "hair",
    "Bake a hair groom to its cached geometry",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|bake",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_bake, 1,
    true
};
static const MethodRegistration reg_hair_bake(desc_hair_bake);

static const MethodParam params_hair_comb[] = {
    {"direction", "vec3", true, "", nullptr, nullptr, "vec3", false},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"root_stiffness", "float", false, "", "0.75", nullptr, "number", false},
    {"strength", "float", false, "", "0.5", nullptr, "number", false},
};
static const MethodDescriptor desc_hair_comb = {
    "hair.comb", "hair",
    "Comb hair strands towards a direction with a root stiffness",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|comb|style|direction",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_comb, 4,
    true
};
static const MethodRegistration reg_hair_comb(desc_hair_comb);

static const MethodParam params_hair_create[] = {
    {"mesh", "string", true, "", nullptr, nullptr, "string", false},
    {"child_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"children_per_guide", "int", false, "", nullptr, nullptr, "number", false},
    {"clumpiness", "float", false, "", nullptr, nullptr, "number", false},
    {"curl_frequency", "float", false, "", nullptr, nullptr, "number", false},
    {"curl_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"force_influence", "float", false, "", nullptr, nullptr, "number", false},
    {"frizz", "float", false, "", nullptr, nullptr, "number", false},
    {"gravity", "float", false, "", nullptr, nullptr, "number", false},
    {"guide_count", "int", false, "", nullptr, nullptr, "number", false},
    {"length", "float", false, "", nullptr, nullptr, "number", false},
    {"length_variation", "float", false, "", nullptr, nullptr, "number", false},
    {"name", "string", false, "", "HairGroom", nullptr, "string", false},
    {"physics_damping", "float", false, "", nullptr, nullptr, "number", false},
    {"physics_mass", "float", false, "", nullptr, nullptr, "number", false},
    {"physics_stiffness", "float", false, "", nullptr, nullptr, "number", false},
    {"points_per_strand", "int", false, "", nullptr, nullptr, "number", false},
    {"root_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"roughness", "float", false, "", nullptr, nullptr, "number", false},
    {"subdivisions", "int", false, "", nullptr, nullptr, "number", false},
    {"tip_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"use_bspline", "bool", false, "", nullptr, nullptr, "bool", false},
    {"use_dynamics", "bool", false, "", nullptr, nullptr, "bool", false},
    {"use_tangent_shading", "bool", false, "", nullptr, nullptr, "bool", false},
    {"wave_amplitude", "float", false, "", nullptr, nullptr, "number", false},
    {"wave_frequency", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_hair_create = {
    "hair.create", "hair",
    "Create a hair groom bound to a mesh",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|create|fur|grass",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_create, 26,
    true
};
static const MethodRegistration reg_hair_create(desc_hair_create);

static const MethodParam params_hair_get[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_hair_get = {
    "hair.get", "hair",
    "Return one hair groom's full settings",
    nullptr,
    "read", "Read", false, "any",
    "hair|get",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_get, 1,
    true
};
static const MethodRegistration reg_hair_get(desc_hair_get);

static const MethodParam params_hair_grow[] = {
    {"length_factor", "float", true, "", nullptr, nullptr, "number", false},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_hair_grow = {
    "hair.grow", "hair",
    "Scale hair length by a factor",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|grow|length|style",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_grow, 2,
    true
};
static const MethodRegistration reg_hair_grow(desc_hair_grow);

static const MethodDescriptor desc_hair_list = {
    "hair.list", "hair",
    "List the hair grooms",
    nullptr,
    "read", "Read", false, "any",
    "hair|list|fur|grass|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_hair_list(desc_hair_list);

static const MethodDescriptor desc_hair_list_presets = {
    "hair.list_presets", "hair",
    "List the available hair presets",
    nullptr,
    "read", "Read", false, "any",
    "hair|list|presets|preset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_hair_list_presets(desc_hair_list_presets);

static const MethodParam params_hair_remove[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_hair_remove = {
    "hair.remove", "hair",
    "Delete a hair groom",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|remove",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_remove, 1,
    true
};
static const MethodRegistration reg_hair_remove(desc_hair_remove);

static const MethodParam params_hair_rename[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"new_name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_hair_rename = {
    "hair.rename", "hair",
    "Rename a hair groom",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|rename",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_rename, 2,
    true
};
static const MethodRegistration reg_hair_rename(desc_hair_rename);

static const MethodParam params_hair_reset_simulation[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_hair_reset_simulation = {
    "hair.reset_simulation", "hair",
    "Reset hair dynamics to the rest pose",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|reset|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_reset_simulation, 1,
    true
};
static const MethodRegistration reg_hair_reset_simulation(desc_hair_reset_simulation);

static const MethodParam params_hair_restyle[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_hair_restyle = {
    "hair.restyle", "hair",
    "Restyle a hair groom",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|restyle|style",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_restyle, 1,
    true
};
static const MethodRegistration reg_hair_restyle(desc_hair_restyle);

static const MethodParam params_hair_smooth[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"iterations", "int", false, "", "2", nullptr, "number", false},
    {"strength", "float", false, "", "0.5", nullptr, "number", false},
};
static const MethodDescriptor desc_hair_smooth = {
    "hair.smooth", "hair",
    "Smooth hair strand shapes",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|smooth|style",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_smooth, 3,
    true
};
static const MethodRegistration reg_hair_smooth(desc_hair_smooth);

static const MethodParam params_hair_trim[] = {
    {"length_factor", "float", true, "", nullptr, nullptr, "number", false},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_hair_trim = {
    "hair.trim", "hair",
    "Trim hair strands",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|trim|length|style",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_trim, 2,
    true
};
static const MethodRegistration reg_hair_trim(desc_hair_trim);

static const MethodParam params_hair_update[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"child_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"children_per_guide", "int", false, "", nullptr, nullptr, "number", false},
    {"clumpiness", "float", false, "", nullptr, nullptr, "number", false},
    {"curl_frequency", "float", false, "", nullptr, nullptr, "number", false},
    {"curl_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"force_influence", "float", false, "", nullptr, nullptr, "number", false},
    {"frizz", "float", false, "", nullptr, nullptr, "number", false},
    {"gravity", "float", false, "", nullptr, nullptr, "number", false},
    {"guide_count", "int", false, "", nullptr, nullptr, "number", false},
    {"length", "float", false, "", nullptr, nullptr, "number", false},
    {"length_variation", "float", false, "", nullptr, nullptr, "number", false},
    {"physics_damping", "float", false, "", nullptr, nullptr, "number", false},
    {"physics_mass", "float", false, "", nullptr, nullptr, "number", false},
    {"physics_stiffness", "float", false, "", nullptr, nullptr, "number", false},
    {"points_per_strand", "int", false, "", nullptr, nullptr, "number", false},
    {"root_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"roughness", "float", false, "", nullptr, nullptr, "number", false},
    {"subdivisions", "int", false, "", nullptr, nullptr, "number", false},
    {"tip_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"use_bspline", "bool", false, "", nullptr, nullptr, "bool", false},
    {"use_dynamics", "bool", false, "", nullptr, nullptr, "bool", false},
    {"use_tangent_shading", "bool", false, "", nullptr, nullptr, "bool", false},
    {"visible", "bool", false, "", nullptr, nullptr, "bool", false},
    {"wave_amplitude", "float", false, "", nullptr, nullptr, "number", false},
    {"wave_frequency", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_hair_update = {
    "hair.update", "hair",
    "Update hair groom settings, keeping what you do not send",
    nullptr,
    "write", "SceneWrite", false, "any",
    "hair|update|configure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hair_update, 26,
    true
};
static const MethodRegistration reg_hair_update(desc_hair_update);

static const MethodDescriptor desc_hud_clear = {
    "hud.clear", "hud",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "hud|clear",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_hud_clear(desc_hud_clear);

static const MethodDescriptor desc_hud_configure = {
    "hud.configure", "hud",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "hud|configure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_hud_configure(desc_hud_configure);

static const MethodDescriptor desc_hud_remove_widget = {
    "hud.remove_widget", "hud",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "hud|remove|widget",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_hud_remove_widget(desc_hud_remove_widget);

static const MethodDescriptor desc_hud_set_widget = {
    "hud.set_widget", "hud",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "hud|set|widget",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_hud_set_widget(desc_hud_set_widget);

static const MethodDescriptor desc_hud_status = {
    "hud.status", "hud",
    nullptr,
    nullptr,
    "read", "Read", false, "any",
    "hud|status",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_hud_status(desc_hud_status);

static const MethodParam params_hud_toast[] = {
    {"duration_s", "float", false, "", "3.0", nullptr, "number", false},
    {"text", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_hud_toast = {
    "hud.toast", "hud",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "hud|toast",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_hud_toast, 2,
    false
};
static const MethodRegistration reg_hud_toast(desc_hud_toast);

static const MethodDescriptor desc_input_body_poses = {
    "input.body_poses", "input",
    "Read active body joints, derived analytic proxies and input counters",
    "Read expires identities older than 0.5 seconds. Proxies are joint spheres; contact sampling is configured by game.session contact_targets. Not a rig pose or a Jolt body.",
    "read", "Read", false, "any",
    "input|body|poses",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_input_body_poses(desc_input_body_poses);

static const MethodDescriptor desc_input_clear_body_poses = {
    "input.clear_body_poses", "input",
    "Clear transient people and restart the sender timestamp epoch",
    "Counters remain cumulative. Does not clear the game event queue. No scene geometry is modified.",
    "write", "SceneWrite", false, "any",
    "input|clear|body|poses",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_input_clear_body_poses(desc_input_clear_body_poses);

static const MethodParam params_input_set_body_poses[] = {
    {"t", "float", true, "", nullptr, nullptr, nullptr, true},
    {"persons", "array", true, "", nullptr, nullptr, nullptr, true},
};
static const MethodDescriptor desc_input_set_body_poses = {
    "input.set_body_poses", "input",
    "Submit up to ten room-space body poses to the shared transient input runtime",
    "World metres, Y up. Strictly increasing sender seconds t; clear before restarting sender clock. Each person has unique int32 id >=0, confidence 0..1, and all 15 canonical joints with [x,y,z,confidence]. Coordinates finite within +/-10000 m. Omitted identities expire by receiver steady time after 0.5 s; retained total <=10. Gestures post to the shared game queue. Never records images.",
    "write", "SceneWrite", false, "any",
    "input|set|body|poses",
    "input.body_poses|input.clear_body_poses|game.session",
    nullptr, nullptr, nullptr, nullptr,
    params_input_set_body_poses, 2,
    true
};
static const MethodRegistration reg_input_set_body_poses(desc_input_set_body_poses);

static const MethodDescriptor desc_ipc_admin_audit_clear = {
    "ipc.admin.audit.clear", "ipc",
    "Clear the IPC audit log",
    nullptr,
    "admin", "Admin", false, "any",
    "ipc|admin|audit|clear|security",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_ipc_admin_audit_clear(desc_ipc_admin_audit_clear);

static const MethodParam params_ipc_admin_audit_export[] = {
    {"filepath", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_ipc_admin_audit_export = {
    "ipc.admin.audit.export", "ipc",
    "Export the IPC audit log to a JSONL file",
    nullptr,
    "admin", "Admin|FilesWrite", false, "any",
    "ipc|admin|audit|export|security",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_ipc_admin_audit_export, 1,
    true
};
static const MethodRegistration reg_ipc_admin_audit_export(desc_ipc_admin_audit_export);

static const MethodParam params_ipc_admin_audit_list[] = {
    {"maximum", "int", false, "", "256", nullptr, "number", false},
};
static const MethodDescriptor desc_ipc_admin_audit_list = {
    "ipc.admin.audit.list", "ipc",
    "Return recent IPC audit events: method, caller, outcome and duration",
    nullptr,
    "admin", "Admin", false, "any",
    "ipc|admin|audit|list|security|log",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_ipc_admin_audit_list, 1,
    true
};
static const MethodRegistration reg_ipc_admin_audit_list(desc_ipc_admin_audit_list);

static const MethodDescriptor desc_ipc_admin_sessions_disconnect = {
    "ipc.admin.sessions.disconnect", "ipc",
    "Disconnect one IPC session",
    nullptr,
    "admin", "Admin", false, "any",
    "ipc|admin|sessions|disconnect|security|session",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_ipc_admin_sessions_disconnect(desc_ipc_admin_sessions_disconnect);

static const MethodDescriptor desc_ipc_admin_sessions_disconnect_all = {
    "ipc.admin.sessions.disconnect_all", "ipc",
    "Disconnect every IPC session except the caller",
    nullptr,
    "admin", "Admin", false, "any",
    "ipc|admin|sessions|disconnect|all|security|session",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_ipc_admin_sessions_disconnect_all(desc_ipc_admin_sessions_disconnect_all);

static const MethodParam params_ipc_admin_sessions_get[] = {
    {"connection_id", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_ipc_admin_sessions_get = {
    "ipc.admin.sessions.get", "ipc",
    "Return one IPC session's details",
    nullptr,
    "admin", "Admin", false, "any",
    "ipc|admin|sessions|get|security|session",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_ipc_admin_sessions_get, 1,
    true
};
static const MethodRegistration reg_ipc_admin_sessions_get(desc_ipc_admin_sessions_get);

static const MethodParam params_ipc_admin_sessions_list[] = {
    {"include_closed", "bool", false, "", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_ipc_admin_sessions_list = {
    "ipc.admin.sessions.list", "ipc",
    "List the connected IPC sessions with traffic counters",
    nullptr,
    "admin", "Admin", false, "any",
    "ipc|admin|sessions|list|security|session",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_ipc_admin_sessions_list, 1,
    true
};
static const MethodRegistration reg_ipc_admin_sessions_list(desc_ipc_admin_sessions_list);

static const MethodParam params_ipc_admin_tokens_create[] = {
    {"capabilities", "int", true, "", nullptr, nullptr, "number", false},
    {"display_name", "string", true, "", nullptr, nullptr, "string", false},
    {"allowed_cidrs", "any", false, "", nullptr, nullptr, "string[]", false},
    {"expires_at", "any", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_ipc_admin_tokens_create = {
    "ipc.admin.tokens.create", "ipc",
    "Create a remote IPC token with a capability mask and return the raw secret once",
    nullptr,
    "admin", "Admin", false, "any",
    "ipc|admin|tokens|create|security|token",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_ipc_admin_tokens_create, 4,
    true
};
static const MethodRegistration reg_ipc_admin_tokens_create(desc_ipc_admin_tokens_create);

static const MethodDescriptor desc_ipc_admin_tokens_list = {
    "ipc.admin.tokens.list", "ipc",
    "List the remote IPC access tokens and their capabilities",
    nullptr,
    "admin", "Admin", false, "any",
    "ipc|admin|tokens|list|security|token",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_ipc_admin_tokens_list(desc_ipc_admin_tokens_list);

static const MethodParam params_ipc_admin_tokens_revoke[] = {
    {"token_id", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_ipc_admin_tokens_revoke = {
    "ipc.admin.tokens.revoke", "ipc",
    "Revoke a remote IPC token",
    nullptr,
    "admin", "Admin", false, "any",
    "ipc|admin|tokens|revoke|security|token",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_ipc_admin_tokens_revoke, 1,
    true
};
static const MethodRegistration reg_ipc_admin_tokens_revoke(desc_ipc_admin_tokens_revoke);

static const MethodParam params_ipc_admin_tokens_rotate[] = {
    {"token_id", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_ipc_admin_tokens_rotate = {
    "ipc.admin.tokens.rotate", "ipc",
    "Rotate a token's secret and return the new one once",
    nullptr,
    "admin", "Admin", false, "any",
    "ipc|admin|tokens|rotate|security|token",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_ipc_admin_tokens_rotate, 1,
    true
};
static const MethodRegistration reg_ipc_admin_tokens_rotate(desc_ipc_admin_tokens_rotate);

static const MethodParam params_ipc_admin_tokens_update[] = {
    {"capabilities", "int", true, "", nullptr, nullptr, "number", false},
    {"token_id", "string", true, "", nullptr, nullptr, "string", false},
    {"allowed_cidrs", "any", false, "", nullptr, nullptr, "string[]", false},
    {"expires_at", "any", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_ipc_admin_tokens_update = {
    "ipc.admin.tokens.update", "ipc",
    "Update a token's name, capabilities, expiry or address allowlist",
    nullptr,
    "admin", "Admin", false, "any",
    "ipc|admin|tokens|update|security|token",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_ipc_admin_tokens_update, 4,
    true
};
static const MethodRegistration reg_ipc_admin_tokens_update(desc_ipc_admin_tokens_update);

static const MethodParam params_lights_add[] = {
    {"type", "string", true, "Light type", nullptr, "point|directional|spot|area", "string", false},
    {"position", "vec3", true, "", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_lights_add = {
    "lights.add", "lights",
    "Add a light of the given type at a world position and return its name",
    nullptr,
    "write", "SceneWrite", true, "any",
    "lights|add|lighting|create|illuminate",
    "lights.set_intensity|lights.set_color|world.set_mode",
    nullptr, nullptr, nullptr, nullptr,
    params_lights_add, 2,
    true
};
static const MethodRegistration reg_lights_add(desc_lights_add);

static const MethodParam params_lights_delete[] = {
    {"index", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_lights_delete = {
    "lights.delete", "lights",
    "Delete a light by index",
    nullptr,
    "write", "SceneWrite", true, "any",
    "lights|delete|lighting|remove",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_lights_delete, 1,
    true
};
static const MethodRegistration reg_lights_delete(desc_lights_delete);

static const MethodParam params_lights_get[] = {
    {"index", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_lights_get = {
    "lights.get", "lights",
    "Return every property of one light",
    nullptr,
    "read", "Read", false, "LightInfo",
    "lights|get|lighting",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_lights_get, 1,
    true
};
static const MethodRegistration reg_lights_get(desc_lights_get);

static const MethodDescriptor desc_lights_list = {
    "lights.list", "lights",
    "List the scene lights with index, name, type and position",
    nullptr,
    "read", "Read", false, "LightSummary[]",
    "lights|list|lighting",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_lights_list(desc_lights_list);

static const MethodParam params_lights_rename[] = {
    {"index", "int", true, "", nullptr, nullptr, "number", false},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_lights_rename = {
    "lights.rename", "lights",
    "Rename a light",
    nullptr,
    "write", "SceneWrite", false, "any",
    "lights|rename|lighting",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_lights_rename, 2,
    true
};
static const MethodRegistration reg_lights_rename(desc_lights_rename);

static const MethodParam params_lights_set_cast_shadows[] = {
    {"cast_shadows", "bool", true, "", nullptr, nullptr, "bool", false},
    {"index", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_lights_set_cast_shadows = {
    "lights.set_cast_shadows", "lights",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "lights|set|cast|shadows",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_lights_set_cast_shadows, 2,
    false
};
static const MethodRegistration reg_lights_set_cast_shadows(desc_lights_set_cast_shadows);

static const MethodParam params_lights_set_color[] = {
    {"color", "vec3", true, "", nullptr, nullptr, "vec3", false},
    {"index", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_lights_set_color = {
    "lights.set_color", "lights",
    "Set a light's RGB colour",
    nullptr,
    "write", "SceneWrite", false, "any",
    "lights|set|color|lighting|colour",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_lights_set_color, 2,
    true
};
static const MethodRegistration reg_lights_set_color(desc_lights_set_color);

static const MethodParam params_lights_set_direction[] = {
    {"direction", "vec3", true, "", nullptr, nullptr, "vec3", false},
    {"index", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_lights_set_direction = {
    "lights.set_direction", "lights",
    "Set the direction a directional or spot light points in",
    nullptr,
    "write", "SceneWrite", false, "any",
    "lights|set|direction|lighting|aim",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_lights_set_direction, 2,
    true
};
static const MethodRegistration reg_lights_set_direction(desc_lights_set_direction);

static const MethodParam params_lights_set_distance_falloff[] = {
    {"distance_falloff", "float", true, "", nullptr, nullptr, "number", false},
    {"index", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_lights_set_distance_falloff = {
    "lights.set_distance_falloff", "lights",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "lights|set|distance|falloff",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_lights_set_distance_falloff, 2,
    false
};
static const MethodRegistration reg_lights_set_distance_falloff(desc_lights_set_distance_falloff);

static const MethodParam params_lights_set_intensity[] = {
    {"index", "int", true, "", nullptr, nullptr, "number", false},
    {"intensity", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_lights_set_intensity = {
    "lights.set_intensity", "lights",
    "Set a light's intensity",
    nullptr,
    "write", "SceneWrite", false, "any",
    "lights|set|intensity|lighting|brightness|exposure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_lights_set_intensity, 2,
    true
};
static const MethodRegistration reg_lights_set_intensity(desc_lights_set_intensity);

static const MethodParam params_lights_set_param[] = {
    {"param", "string", true, "Which light property to set. Not every key applies to every light type - a key the light does not have is refused, not ignored.", nullptr, "intensity|radius|width|height|spot_angle|spot_falloff", "string", false},
    {"index", "int", true, "", nullptr, nullptr, "number", false},
    {"value", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_lights_set_param = {
    "lights.set_param", "lights",
    "Set one numeric light parameter by name (radius, spot_angle, spot_falloff, width, height)",
    "spot_angle and spot_falloff apply to spot lights only; width and height to area lights only. The call fails rather than silently ignoring a mismatch.",
    "write", "SceneWrite", false, "any",
    "lights|set|param|lighting|softness|cone",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_lights_set_param, 3,
    true
};
static const MethodRegistration reg_lights_set_param(desc_lights_set_param);

static const MethodParam params_lights_set_position[] = {
    {"index", "int", true, "", nullptr, nullptr, "number", false},
    {"position", "vec3", true, "", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_lights_set_position = {
    "lights.set_position", "lights",
    "Move a light to a world position",
    nullptr,
    "write", "SceneWrite", false, "any",
    "lights|set|position|lighting|move",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_lights_set_position, 2,
    true
};
static const MethodRegistration reg_lights_set_position(desc_lights_set_position);

static const MethodParam params_lights_set_visible[] = {
    {"index", "int", true, "", nullptr, nullptr, "number", false},
    {"visible", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_lights_set_visible = {
    "lights.set_visible", "lights",
    "Show or hide a light without deleting it",
    nullptr,
    "write", "SceneWrite", false, "any",
    "lights|set|visible|lighting|visibility",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_lights_set_visible, 2,
    true
};
static const MethodRegistration reg_lights_set_visible(desc_lights_set_visible);

static const MethodParam params_material_assign[] = {
    {"material_name", "string", true, "", nullptr, nullptr, "string", false},
    {"object_name", "string", true, "", nullptr, nullptr, "string", false},
    {"source_material_name", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_material_assign = {
    "material.assign", "material",
    "Assign an existing material to an object",
    nullptr,
    "write", "SceneWrite", false, "any",
    "material|assign|shading|apply",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_material_assign, 3,
    true
};
static const MethodRegistration reg_material_assign(desc_material_assign);

static const MethodParam params_material_clear_texture[] = {
    {"material_name", "string", true, "", nullptr, nullptr, "string", false},
    {"slot", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_material_clear_texture = {
    "material.clear_texture", "material",
    "Clear one material texture slot",
    nullptr,
    "write", "SceneWrite", false, "any",
    "material|clear|texture|shading",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_material_clear_texture, 2,
    true
};
static const MethodRegistration reg_material_clear_texture(desc_material_clear_texture);

static const MethodParam params_material_create[] = {
    {"type", "string", true, "principled, volumetric, or substance:<canonical catalogue name> (e.g. substance:Sand). Substance presets create editable visual materials and do not change physics.", nullptr, nullptr, "string", false},
    {"clone_from", "string", false, "", "", nullptr, "string", false},
    {"name", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_material_create = {
    "material.create", "material",
    "Create a material of the given type and return its name",
    "Substance presets require an exact catalogue name (Water, Sand, Iron, Paper, etc.); unknown names fail before material allocation. They suggest colors/roughness/transmission only, without phase or chemistry changes. The returned unique name is the scene material handle.",
    "write", "SceneWrite", false, "any",
    "material|create|shading",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_material_create, 3,
    true
};
static const MethodRegistration reg_material_create(desc_material_create);

static const MethodParam params_material_get[] = {
    {"object_name", "string", true, "", nullptr, nullptr, "string", false},
    {"param", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_material_get = {
    "material.get", "material",
    "Read one material parameter of an object",
    nullptr,
    "read", "Read", false, "any",
    "material|get|shading",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_material_get, 2,
    true
};
static const MethodRegistration reg_material_get(desc_material_get);

static const MethodParam params_material_get_param[] = {
    {"material_name", "string", true, "", nullptr, nullptr, "string", false},
    {"param", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_material_get_param = {
    "material.get_param", "material",
    "Read one material parameter directly by material name (not through an object)",
    "material.get reads through an OBJECT and averages nothing but still names an object; this names the material ASSET, which is what you want when several materials share one flat mesh (e.g. a carafe's glass body + brass cap + rubber foot) and you need the one that actually has that name.",
    "read", "Read", false, "any",
    "material|get|param|shading",
    "material.set_param|material.get|material.info",
    nullptr, nullptr, nullptr, nullptr,
    params_material_get_param, 2,
    true
};
static const MethodRegistration reg_material_get_param(desc_material_get_param);

static const MethodParam params_material_info[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_material_info = {
    "material.info", "material",
    "Return a material's full parameter set",
    nullptr,
    "read", "Read", false, "MaterialInfo",
    "material|info|shading",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_material_info, 1,
    true
};
static const MethodRegistration reg_material_info(desc_material_info);

static const MethodDescriptor desc_material_list = {
    "material.list", "material",
    "List every material in the scene",
    nullptr,
    "read", "Read", false, "string[]",
    "material|list|shading",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_material_list(desc_material_list);

static const MethodParam params_material_of_object[] = {
    {"object_name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_material_of_object = {
    "material.of_object", "material",
    "List the materials used by one object",
    nullptr,
    "read", "Read", false, "string[]",
    "material|of|object|shading",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_material_of_object, 1,
    true
};
static const MethodRegistration reg_material_of_object(desc_material_of_object);

static const MethodParam params_material_set[] = {
    {"param", "string", true, "Which Principled BSDF property to set. Colour keys (base_color, emission, resin_color, dust_color_a/b, resin_dirt_color, subsurface_color, subsurface_radius) need an RGB value; the rest need a scalar. roughness, metallic, specular, transmission, opacity and subsurface are clamped to [0,1]; ior to [1,10]; subsurface_ior to [1,3]; subsurface_anisotropy to [-0.99,0.99]; subsurface_scale must be positive; subsurface_method 0=random walk 1=fast; subsurface_max_steps integer [8,256] (too low darkens).", nullptr, "base_color|bubble_film|bubble_ior|dust_color_a|dust_color_b|dust_style|emission|emission_strength|ior|is_bubble|metallic|opacity|resin_color|resin_density|resin_dirt|resin_dirt_color|resin_inclusion|resin_inclusion_scale|resin_object_space|resin_roughness|resin_shard|resin_shard_hue|roughness|shard_shape|specular|subsurface|subsurface_anisotropy|subsurface_color|subsurface_ior|subsurface_max_steps|subsurface_method|subsurface_radius|subsurface_scale|transmission|uv_offset_x|uv_offset_y|uv_scale_x|uv_scale_y", "string", false},
    {"object_name", "string", true, "", nullptr, nullptr, "string", false},
    {"value", "float", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_material_set = {
    "material.set", "material",
    "Set one material parameter on an object (base_color, roughness, metallic, emission, ior, transmission, ...)",
    "Colour parameters take a 3-element array, scalars take a number. An unknown parameter name is an error, not a silent no-op.",
    "write", "SceneWrite", false, "any",
    "material|set|shading|colour|roughness|metallic|emission",
    "material.get|material.info",
    nullptr, nullptr, nullptr, nullptr,
    params_material_set, 3,
    true
};
static const MethodRegistration reg_material_set(desc_material_set);

static const MethodParam params_material_set_param[] = {
    {"param", "string", true, "Which Principled BSDF property to set. Colour keys (base_color, emission, resin_color, dust_color_a/b, resin_dirt_color, subsurface_color, subsurface_radius) need an RGB value; the rest need a scalar. roughness, metallic, specular, transmission, opacity and subsurface are clamped to [0,1]; ior to [1,10]; subsurface_ior to [1,3]; subsurface_anisotropy to [-0.99,0.99]; subsurface_scale must be positive; subsurface_method 0=random walk 1=fast; subsurface_max_steps integer [8,256] (too low darkens).", nullptr, "base_color|bubble_film|bubble_ior|dust_color_a|dust_color_b|dust_style|emission|emission_strength|ior|is_bubble|metallic|opacity|resin_color|resin_density|resin_dirt|resin_dirt_color|resin_inclusion|resin_inclusion_scale|resin_object_space|resin_roughness|resin_shard|resin_shard_hue|roughness|shard_shape|specular|subsurface|subsurface_anisotropy|subsurface_color|subsurface_ior|subsurface_max_steps|subsurface_method|subsurface_radius|subsurface_scale|transmission|uv_offset_x|uv_offset_y|uv_scale_x|uv_scale_y", "string", false},
    {"material_name", "string", true, "", nullptr, nullptr, "string", false},
    {"value", "float", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_material_set_param = {
    "material.set_param", "material",
    "Set one material parameter directly by material name (base_color, roughness, metallic, emission, ior, transmission, ...)",
    "material.set edits through an OBJECT: every Principled BSDF that object's flat meshes reference gets the same value, which is wrong the instant one object carries several DIFFERENT materials — a carafe's glass body + brass cap + rubber foot is one flat mesh, three materials, and object.set would smear transmission=1 onto the cap and foot too. This edits exactly the named material asset and nothing else that happens to share its object. Colour parameters take a 3-element array, scalars take a number; an unknown parameter name is an error, not a silent no-op. Not undoable, unlike material.set.",
    "write", "SceneWrite", false, "any",
    "material|set|param|shading|colour|roughness|metallic|emission",
    "material.get_param|material.set|material.set_texture",
    nullptr, nullptr, nullptr, nullptr,
    params_material_set_param, 3,
    true
};
static const MethodRegistration reg_material_set_param(desc_material_set_param);

static const MethodParam params_material_set_texture[] = {
    {"material_name", "string", true, "", nullptr, nullptr, "string", false},
    {"path", "string", true, "", nullptr, nullptr, "string", false},
    {"slot", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_material_set_texture = {
    "material.set_texture", "material",
    "Bind an image file to a material texture slot",
    nullptr,
    "write", "SceneWrite", false, "any",
    "material|set|texture|shading|image",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_material_set_texture, 3,
    true
};
static const MethodRegistration reg_material_set_texture(desc_material_set_texture);

static const MethodParam params_material_textures[] = {
    {"material_name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_material_textures = {
    "material.textures", "material",
    "List a material's populated texture slots with the identity of each bound texture",
    "Returns {slot, texture} pairs. 'texture' is the texture's identity - a file path, or an 'embedded_<import>_<slot>_<type>' cache key for a texture that lived inside the model file. Two materials reporting the SAME texture share one decoded image: intended when a map is reused, a defect when the two materials came from different source files.",
    "read", "Read", false, "any",
    "material|textures|shading|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_material_textures, 1,
    true
};
static const MethodRegistration reg_material_textures(desc_material_textures);

static const MethodDescriptor desc_matter_exchanges = {
    "matter.exchanges", "matter",
    "Report physical matter transfers that ran in the latest simulation step",
    "Mass uses kg, energy uses joules and momentum uses kg*m/s. Empty with traced=true means the solver stepped without a transfer. kinds include melting/freezing (mass that changed phase this step, m*dF, with the latent heat actually paid through the parcel temperature) and condensation (gas inventory vapour onto a liquid surface parcel; source is the gas domain). In the air: condensation '<domain>:vapour' -> '<domain>:fog' and vaporization back, latent heat to/from the air; precipitation '<domain>:fog' -> '<domain>' is fog water becoming liquid parcels (no phase change).",
    "read", "Read", false, "any",
    "matter|exchanges|exchange|mass|energy|momentum|conservation|phase|melting|mist|freezing|condensation|latent|fog|precipitation",
    "sim_graph.couplings|msf.fields|substance.list",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_matter_exchanges(desc_matter_exchanges);

static const MethodParam params_mesh_asset_validate[] = {
    {"object", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_asset_validate = {
    "mesh.asset.validate", "mesh",
    nullptr,
    nullptr,
    "read", "Read", false, "any",
    "mesh|asset|validate",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_asset_validate, 1,
    false
};
static const MethodRegistration reg_mesh_asset_validate(desc_mesh_asset_validate);

static const MethodParam params_mesh_bevel[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
    {"width", "float", true, "Bevel width in OBJECT-LOCAL units; must be positive", "0.0", nullptr, "number", false},
    {"segments", "int", false, "Profile segments; 1 is a flat chamfer, more rounds it", "1", nullptr, "number", false},
    {"round", "bool", false, "Use a rounded profile instead of a flat chamfer", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_mesh_bevel = {
    "mesh.bevel", "mesh",
    "Bevel the selected edges into a chamfer or rounded profile",
    "Needs an EDGE selection. This is the operator that produces rounded hard edges; subdivision is not a substitute, as catmull_clark at level 2 turns a box into a blob while a bevel keeps the silhouette and softens only the edge. MEASURED: the distance is in OBJECT-LOCAL units, not metres - it is multiplied by the object's scale on its way to world space, so on an object scaled 0.2 in Y a request of 0.5 moves the face 0.1 m. This matches edit-mode convention; read scene.object_info's world_size if you need the world result.",
    "write", "SceneWrite", true, "any",
    "mesh|bevel|edge|chamfer|round|topology|model",
    "mesh.loop_cut|mesh.edit.select_by_box",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_bevel, 4,
    true
};
static const MethodRegistration reg_mesh_bevel(desc_mesh_bevel);

static const MethodParam params_mesh_dissolve_edges[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_dissolve_edges = {
    "mesh.dissolve_edges", "mesh",
    "Dissolve the selected interior edges, merging their faces",
    "Needs an EDGE selection. Edges whose removal would leave invalid topology are refused as a group rather than partially applied.",
    "write", "SceneWrite", true, "any",
    "mesh|dissolve|edges|edge|merge|cleanup|topology",
    "mesh.dissolve_vertices|mesh.loop_cut",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_dissolve_edges, 1,
    true
};
static const MethodRegistration reg_mesh_dissolve_edges(desc_mesh_dissolve_edges);

static const MethodParam params_mesh_dissolve_vertices[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_dissolve_vertices = {
    "mesh.dissolve_vertices", "mesh",
    "Dissolve the selected vertices, merging the faces around them",
    "Needs a VERTEX selection.",
    "write", "SceneWrite", true, "any",
    "mesh|dissolve|vertices|vertex|merge|cleanup|topology",
    "mesh.dissolve_edges|mesh.merge_vertices",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_dissolve_vertices, 1,
    true
};
static const MethodRegistration reg_mesh_dissolve_vertices(desc_mesh_dissolve_vertices);

static const MethodParam params_mesh_edit_begin[] = {
    {"object", "string", true, "Object to edit", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_edit_begin = {
    "mesh.edit.begin", "mesh",
    "Build the editable cache for an object and make it the active edit target",
    "Every operator does this implicitly; call it only to inspect or select before editing. Returns the same state block as mesh.edit.get_state.",
    "write", "SceneWrite", false, "any",
    "mesh|edit|begin|topology|select",
    "mesh.edit.get_state|mesh.edit.select",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_edit_begin, 1,
    true
};
static const MethodRegistration reg_mesh_edit_begin(desc_mesh_edit_begin);

static const MethodParam params_mesh_edit_clear_selection[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_edit_clear_selection = {
    "mesh.edit.clear_selection", "mesh",
    "Clear the mesh edit selection in every domain",
    "",
    "write", "SceneWrite", false, "any",
    "mesh|edit|clear|selection|select|deselect",
    "mesh.edit.select|mesh.edit.get_state",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_edit_clear_selection, 1,
    true
};
static const MethodRegistration reg_mesh_edit_clear_selection(desc_mesh_edit_clear_selection);

static const MethodParam params_mesh_edit_get_selection[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
    {"domain", "string", true, "Element domain", "", "vertex|edge|face", "string", false},
};
static const MethodDescriptor desc_mesh_edit_get_selection = {
    "mesh.edit.get_selection", "mesh",
    "Return the selected element ids in one domain",
    "Element ids are indices into the editable cache and are INVALIDATED by any operator that changes topology - read mesh.edit.get_state again instead of reusing a list across operations.",
    "read", "Read", false, "any",
    "mesh|edit|get|selection|select|ids|read",
    "mesh.edit.select|mesh.edit.get_state",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_edit_get_selection, 2,
    true
};
static const MethodRegistration reg_mesh_edit_get_selection(desc_mesh_edit_get_selection);

static const MethodParam params_mesh_edit_get_state[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_edit_get_state = {
    "mesh.edit.get_state", "mesh",
    "Report topology and selection counts for the mesh edit target",
    "half_edge_valid false means the operators fall back to the legacy triangle-soup path, where several of them refuse outright - without reading it you cannot tell an unsupported selection from a mesh whose topology never built. An empty object with no active edit target is a valid answer, not an error.",
    "read", "Read", false, "any",
    "mesh|edit|get|state|topology|selection|counts",
    "mesh.edit.select|mesh.edit.select_by_normal|mesh.edit.get_state",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_edit_get_state, 1,
    true
};
static const MethodRegistration reg_mesh_edit_get_state(desc_mesh_edit_get_state);

static const MethodParam params_mesh_edit_select[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
    {"domain", "string", true, "Element domain", "", "vertex|edge|face", "string", false},
    {"ids", "array", false, "Element ids; required unless 'all' is true", nullptr, nullptr, nullptr, false},
    {"mode", "string", false, "How the ids combine with the current selection", "set", "set|add|remove", "string", false},
    {"all", "bool", false, "Select every element in the domain, ignoring 'ids'", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_mesh_edit_select = {
    "mesh.edit.select", "mesh",
    "Select mesh elements by id, or select every element in a domain",
    "Pass 'all': true instead of 'ids' for a whole domain. Element ids are indices into the editable cache and are INVALIDATED by any operator that changes topology - read mesh.edit.get_state again instead of reusing a list across operations.",
    "write", "SceneWrite", false, "any",
    "mesh|edit|select|selection|vertex|edge|face",
    "mesh.edit.select_by_normal|mesh.edit.select_by_box|mesh.edit.get_selection",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_edit_select, 5,
    true
};
static const MethodRegistration reg_mesh_edit_select(desc_mesh_edit_select);

static const MethodParam params_mesh_edit_select_by_box[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
    {"domain", "string", false, "Element domain", "face", "vertex|edge|face", "string", false},
    {"mode", "string", false, "How the matches combine with the current selection", "set", "set|add|remove", "string", false},
    {"world_space", "bool", false, "Compare in world space (default) rather than object space", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_mesh_edit_select_by_box = {
    "mesh.edit.select_by_box", "mesh",
    "Select elements fully contained in an axis-aligned box",
    "Containment is total, not overlap: an edge needs both endpoints inside and a face needs every vertex inside, because a partially covered element is one the operators reject. world_space compares against the object's world transform, so a rotated object still selects correctly.",
    "write", "SceneWrite", false, "any",
    "mesh|edit|select|by|box|region|volume",
    "mesh.edit.select|mesh.edit.select_by_normal",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_edit_select_by_box, 4,
    true
};
static const MethodRegistration reg_mesh_edit_select_by_box(desc_mesh_edit_select_by_box);

static const MethodParam params_mesh_edit_select_by_normal[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
    {"max_angle", "float", false, "Maximum angle in degrees between normal and direction", "30.0", nullptr, "number", false},
    {"mode", "string", false, "How the matches combine with the current selection", "set", "set|add|remove", "string", false},
};
static const MethodDescriptor desc_mesh_edit_select_by_normal = {
    "mesh.edit.select_by_normal", "mesh",
    "Select faces whose normal points within an angle of a direction",
    "This is how an automated caller reaches 'the top face' without knowing any face id. Faces only; the normal is area-weighted (Newell) so a non-planar ngon still resolves. 'matched' reports how many faces qualified BEFORE the mode was applied.",
    "write", "SceneWrite", false, "any",
    "mesh|edit|select|by|normal|direction|face|top",
    "mesh.edit.select|mesh.edit.select_by_box",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_edit_select_by_normal, 3,
    true
};
static const MethodRegistration reg_mesh_edit_select_by_normal(desc_mesh_edit_select_by_normal);

static const MethodParam params_mesh_extrude[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
    {"distance", "float", true, "Extrude distance in OBJECT-LOCAL units; must be non-zero, negative pushes inward", "0.0", nullptr, "number", false},
};
static const MethodDescriptor desc_mesh_extrude = {
    "mesh.extrude", "mesh",
    "Extrude the selected faces along their normal",
    "Needs a FACE selection. The extruded faces' original triangles are consumed as the new volume's bottom cap rather than left inside it. Returns the post-edit state, so the new element counts arrive without a second call. MEASURED: the distance is in OBJECT-LOCAL units, not metres - it is multiplied by the object's scale on its way to world space, so on an object scaled 0.2 in Y a request of 0.5 moves the face 0.1 m. This matches edit-mode convention; read scene.object_info's world_size if you need the world result.",
    "write", "SceneWrite", true, "any",
    "mesh|extrude|face|topology|model",
    "mesh.inset|mesh.bevel|mesh.edit.select_by_normal",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_extrude, 2,
    true
};
static const MethodRegistration reg_mesh_extrude(desc_mesh_extrude);

static const MethodParam params_mesh_inset[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
    {"amount", "float", true, "Inset distance in OBJECT-LOCAL units; must be positive", "0.0", nullptr, "number", false},
};
static const MethodDescriptor desc_mesh_inset = {
    "mesh.inset", "mesh",
    "Inset the selected faces, producing a border ring and a smaller centre face",
    "Needs a FACE selection. Typically paired with mesh.extrude to build a rim. MEASURED: the distance is in OBJECT-LOCAL units, not metres - it is multiplied by the object's scale on its way to world space, so on an object scaled 0.2 in Y a request of 0.5 moves the face 0.1 m. This matches edit-mode convention; read scene.object_info's world_size if you need the world result.",
    "write", "SceneWrite", true, "any",
    "mesh|inset|face|topology|model",
    "mesh.extrude|mesh.bevel",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_inset, 2,
    true
};
static const MethodRegistration reg_mesh_inset(desc_mesh_inset);

static const MethodParam params_mesh_loop_cut[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
    {"t", "float", false, "Cut position along the ring, strictly between 0 and 1", "0.5", nullptr, "number", false},
};
static const MethodDescriptor desc_mesh_loop_cut = {
    "mesh.loop_cut", "mesh",
    "Insert a loop cut across the selected quad edge ring",
    "Needs an EDGE selection on a supported quad ring; t is the position along the ring and must lie strictly between 0 and 1.",
    "write", "SceneWrite", true, "any",
    "mesh|loop|cut|edge|ring|topology|model",
    "mesh.bevel|mesh.dissolve_edges",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_loop_cut, 2,
    true
};
static const MethodRegistration reg_mesh_loop_cut(desc_mesh_loop_cut);

static const MethodParam params_mesh_merge_vertices[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_merge_vertices = {
    "mesh.merge_vertices", "mesh",
    "Merge the selected vertices into their common centre",
    "Needs a VERTEX selection. Merges by SELECTION, unlike mesh.weld_vertices which merges by distance.",
    "write", "SceneWrite", true, "any",
    "mesh|merge|vertices|vertex|collapse|cleanup",
    "mesh.weld_vertices|mesh.dissolve_vertices",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_merge_vertices, 1,
    true
};
static const MethodRegistration reg_mesh_merge_vertices(desc_mesh_merge_vertices);

static const MethodParam params_mesh_operation_commit_positions[] = {
    {"object", "string", false, "", "", nullptr, "string", false},
    {"positions", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_mesh_operation_commit_positions = {
    "mesh.operation.commit_positions", "mesh",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "mesh|operation|commit|positions",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_operation_commit_positions, 2,
    false
};
static const MethodRegistration reg_mesh_operation_commit_positions(desc_mesh_operation_commit_positions);

static const MethodParam params_mesh_operation_plan[] = {
    {"backend", "string", false, "", "auto", nullptr, "string", false},
    {"object", "string", false, "", "", nullptr, "string", false},
    {"tool", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_operation_plan = {
    "mesh.operation.plan", "mesh",
    nullptr,
    nullptr,
    "read", "Read", false, "any",
    "mesh|operation|plan",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_operation_plan, 3,
    false
};
static const MethodRegistration reg_mesh_operation_plan(desc_mesh_operation_plan);

static const MethodDescriptor desc_mesh_operation_self_test = {
    "mesh.operation.self_test", "mesh",
    nullptr,
    nullptr,
    "read", "Read", false, "any",
    "mesh|operation|self|test",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_mesh_operation_self_test(desc_mesh_operation_self_test);

static const MethodParam params_mesh_profile_loft_commit[] = {
    {"object", "string", true, "Destination mesh object name", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_profile_loft_commit = {
    "mesh.profile.loft.commit", "mesh",
    "Commit an undoable flat DNA SoA mesh generated from multiple spline sections",
    nullptr,
    "write", "SceneWrite", true, "any",
    "mesh|profile|loft|commit|spline",
    "mesh.profile.loft.preview|mesh.profile.loft.self_test",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_profile_loft_commit, 1,
    true
};
static const MethodRegistration reg_mesh_profile_loft_commit(desc_mesh_profile_loft_commit);

static const MethodDescriptor desc_mesh_profile_loft_preview = {
    "mesh.profile.loft.preview", "mesh",
    "Preview a loft between multiple closed spline sections",
    nullptr,
    "read", "Read", false, "any",
    "mesh|profile|loft|preview|spline",
    "mesh.profile.loft.commit|mesh.profile.loft.self_test",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_mesh_profile_loft_preview(desc_mesh_profile_loft_preview);

static const MethodDescriptor desc_mesh_profile_loft_self_test = {
    "mesh.profile.loft.self_test", "mesh",
    "Run the deterministic profile loft core self-test",
    nullptr,
    "read", "Read", false, "any",
    "mesh|profile|loft|self|test",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_mesh_profile_loft_self_test(desc_mesh_profile_loft_self_test);

static const MethodParam params_mesh_profile_revolve_commit[] = {
    {"object", "string", false, "Destination mesh object name", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_profile_revolve_commit = {
    "mesh.profile.revolve.commit", "mesh",
    "Commit an undoable partial or full revolve mesh",
    "Uses the same open/closed profile, axis and angle contract as preview.",
    "write", "SceneWrite", true, "any",
    "mesh|profile|revolve|commit|screw|axis",
    "mesh.profile.revolve.preview|mesh.profile.revolve.self_test",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_profile_revolve_commit, 1,
    true
};
static const MethodRegistration reg_mesh_profile_revolve_commit(desc_mesh_profile_revolve_commit);

static const MethodDescriptor desc_mesh_profile_revolve_preview = {
    "mesh.profile.revolve.preview", "mesh",
    "Preview a partial or full revolve around a selected axis",
    "The radial side profile may be open or closed. start_angle/end_angle are radians; partial ranges keep their angular seams open.",
    "read", "Read", false, "any",
    "mesh|profile|revolve|preview|screw|axis",
    "mesh.profile.revolve.commit|mesh.profile.revolve.self_test",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_mesh_profile_revolve_preview(desc_mesh_profile_revolve_preview);

static const MethodDescriptor desc_mesh_profile_revolve_self_test = {
    "mesh.profile.revolve.self_test", "mesh",
    "Run full closed and partial open-profile revolve core tests",
    nullptr,
    "read", "Read", false, "any",
    "mesh|profile|revolve|self|test|screw",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_mesh_profile_revolve_self_test(desc_mesh_profile_revolve_self_test);

static const MethodParam params_mesh_profile_sweep_commit[] = {
    {"object", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_profile_sweep_commit = {
    "mesh.profile.sweep.commit", "mesh",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "mesh|profile|sweep|commit",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_profile_sweep_commit, 1,
    false
};
static const MethodRegistration reg_mesh_profile_sweep_commit(desc_mesh_profile_sweep_commit);

static const MethodDescriptor desc_mesh_profile_sweep_preview = {
    "mesh.profile.sweep.preview", "mesh",
    nullptr,
    nullptr,
    "read", "Read", false, "any",
    "mesh|profile|sweep|preview",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_mesh_profile_sweep_preview(desc_mesh_profile_sweep_preview);

static const MethodDescriptor desc_mesh_profile_sweep_self_test = {
    "mesh.profile.sweep.self_test", "mesh",
    nullptr,
    nullptr,
    "read", "Read", false, "any",
    "mesh|profile|sweep|self|test",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_mesh_profile_sweep_self_test(desc_mesh_profile_sweep_self_test);

static const MethodParam params_mesh_tools_describe[] = {
    {"tool", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_tools_describe = {
    "mesh.tools.describe", "mesh",
    nullptr,
    nullptr,
    "read", "Read", false, "any",
    "mesh|tools|describe",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_tools_describe, 1,
    false
};
static const MethodRegistration reg_mesh_tools_describe(desc_mesh_tools_describe);

static const MethodParam params_mesh_tools_list[] = {
    {"include_unavailable", "bool", false, "", "false", nullptr, "bool", false},
    {"workspace", "string", false, "", "edit", nullptr, "string", false},
};
static const MethodDescriptor desc_mesh_tools_list = {
    "mesh.tools.list", "mesh",
    nullptr,
    nullptr,
    "read", "Read", false, "any",
    "mesh|tools|list",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_tools_list, 2,
    false
};
static const MethodRegistration reg_mesh_tools_list(desc_mesh_tools_list);

static const MethodParam params_mesh_weld_vertices[] = {
    {"object", "string", false, "Object to edit; empty uses the active mesh edit object", "", nullptr, "string", false},
    {"distance", "float", true, "Weld threshold in OBJECT-LOCAL units; must be positive", "0.0", nullptr, "number", false},
};
static const MethodDescriptor desc_mesh_weld_vertices = {
    "mesh.weld_vertices", "mesh",
    "Weld selected vertices that lie within a distance of each other",
    "Needs a VERTEX selection. The threshold is an absolute distance, not a fraction of the mesh. MEASURED: the distance is in OBJECT-LOCAL units, not metres - it is multiplied by the object's scale on its way to world space, so on an object scaled 0.2 in Y a request of 0.5 moves the face 0.1 m. This matches edit-mode convention; read scene.object_info's world_size if you need the world result.",
    "write", "SceneWrite", true, "any",
    "mesh|weld|vertices|vertex|merge|distance|cleanup",
    "mesh.merge_vertices|mesh.dissolve_vertices",
    nullptr, nullptr, nullptr, nullptr,
    params_mesh_weld_vertices, 2,
    true
};
static const MethodRegistration reg_mesh_weld_vertices(desc_mesh_weld_vertices);

static const MethodParam params_modifiers_add[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"levels", "int", false, "", "1", nullptr, "number", false},
    {"name", "string", false, "", "", nullptr, "string", false},
    {"render_levels", "int", false, "", "2", nullptr, "number", false},
    {"type", "string", false, "", "catmull_clark", nullptr, "string", false},
};
static const MethodDescriptor desc_modifiers_add = {
    "modifiers.add", "modifiers",
    "Add a modifier to an object and return the new stack entry",
    nullptr,
    "write", "SceneWrite", false, "any",
    "modifiers|add|mesh|modifier|subdivide|create",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_modifiers_add, 5,
    true
};
static const MethodRegistration reg_modifiers_add(desc_modifiers_add);

static const MethodParam params_modifiers_apply[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"index", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_modifiers_apply = {
    "modifiers.apply", "modifiers",
    "Apply a modifier destructively into the mesh",
    nullptr,
    "write", "SceneWrite", false, "any",
    "modifiers|apply|mesh|modifier|bake",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_modifiers_apply, 2,
    true
};
static const MethodRegistration reg_modifiers_apply(desc_modifiers_apply);

static const MethodParam params_modifiers_get_stack[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_modifiers_get_stack = {
    "modifiers.get_stack", "modifiers",
    "List an object's modifier stack",
    nullptr,
    "read", "Read", false, "any",
    "modifiers|get|stack|mesh|modifier",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_modifiers_get_stack, 1,
    true
};
static const MethodRegistration reg_modifiers_get_stack(desc_modifiers_get_stack);

static const MethodParam params_modifiers_remove[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"index", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_modifiers_remove = {
    "modifiers.remove", "modifiers",
    "Remove a modifier from an object",
    nullptr,
    "write", "SceneWrite", false, "any",
    "modifiers|remove|mesh|modifier",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_modifiers_remove, 2,
    true
};
static const MethodRegistration reg_modifiers_remove(desc_modifiers_remove);

static const MethodParam params_modifiers_set_param[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"index", "int", false, "", "0", nullptr, "number", false},
    {"levels", "float", false, "", nullptr, nullptr, "number", false},
    {"name", "string", false, "", "", nullptr, "string", false},
    {"render_levels", "float", false, "", nullptr, nullptr, "number", false},
    {"smooth_angle", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_modifiers_set_param = {
    "modifiers.set_param", "modifiers",
    "Set a modifier parameter: enabled, levels, render_levels or smooth_angle",
    nullptr,
    "write", "SceneWrite", false, "any",
    "modifiers|set|param|mesh|modifier|configure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_modifiers_set_param, 7,
    true
};
static const MethodRegistration reg_modifiers_set_param(desc_modifiers_set_param);

static const MethodDescriptor desc_msf_fields = {
    "msf.fields", "msf",
    "Report the live material state fields (temperature, surface water kg/m2, char, mass) per object",
    "This is the measurement side of burning and melting: mass loss, integrity and mass-conservation error are reported here.",
    "read", "Read", false, "any",
    "msf|fields|substance|thermal|burn|melt|measure|verify|temperature|surface_water",
    "substance.list",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_msf_fields(desc_msf_fields);

static const MethodDescriptor desc_msf_water_budget = {
    "msf.water_budget", "msf",
    "Report the last frame's surface-water budget: kg absorbed from liquid, evaporated, vented to the atmosphere, and the latent heat paid",
    "Water on surfaces is mass (kg/m2). stale=true means a wet surface waited for a fresh host copy and the budget did not run that frame.",
    "read", "Read", false, "any",
    "msf|water|budget|substance|thermal|evaporation|measure|verify|ledger",
    "msf.fields",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_msf_water_budget(desc_msf_water_budget);

static const MethodParam params_nodes_add[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"type_id", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_nodes_add = {
    "nodes.add", "nodes",
    "Add a node of the given type to a graph",
    nullptr,
    "write", "SceneWrite", false, "any",
    "nodes|add|graph|create",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_add, 3,
    true
};
static const MethodRegistration reg_nodes_add(desc_nodes_add);

static const MethodParam params_nodes_apply[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_nodes_apply = {
    "nodes.apply", "nodes",
    "Evaluate a node graph and apply its result, reporting errors and warnings",
    nullptr,
    "write", "SceneWrite", false, "any",
    "nodes|apply|graph|evaluate|bake",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_apply, 2,
    true
};
static const MethodRegistration reg_nodes_apply(desc_nodes_apply);

static const MethodParam params_nodes_apply_graph_json[] = {
    {"graph_type", "string", true, "", nullptr, "material|simulation", "string", true},
    {"graph_name", "string", true, "", nullptr, nullptr, "string", true},
    {"document", "object", true, "", nullptr, nullptr, nullptr, true},
    {"scope", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_nodes_apply_graph_json = {
    "nodes.apply_graph_json", "nodes",
    "Stage and install a complete material or simulation node graph",
    "Studio. A material graph resolves the named material. Simulation uses the specified scope and graph name. Installation validates before replacing the graph.",
    "write", "SceneWrite", false, "any",
    "nodes|apply|graph|json",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_apply_graph_json, 4,
    true
};
static const MethodRegistration reg_nodes_apply_graph_json(desc_nodes_apply_graph_json);

static const MethodParam params_nodes_create_graph[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_nodes_create_graph = {
    "nodes.create_graph", "nodes",
    "Create a node graph in a domain",
    nullptr,
    "write", "SceneWrite", false, "any",
    "nodes|create|graph",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_create_graph, 2,
    true
};
static const MethodRegistration reg_nodes_create_graph(desc_nodes_create_graph);

static const MethodParam params_nodes_get_param[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"pin_index", "int", true, "", nullptr, nullptr, "number", false},
    {"node_id", "any", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_nodes_get_param = {
    "nodes.get_param", "nodes",
    "Read one node parameter",
    nullptr,
    "read", "Read", false, "any",
    "nodes|get|param|graph",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_get_param, 4,
    true
};
static const MethodRegistration reg_nodes_get_param(desc_nodes_get_param);

static const MethodParam params_nodes_get_property[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"property", "string", true, "", nullptr, nullptr, "string", false},
    {"node_id", "any", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_nodes_get_property = {
    "nodes.get_property", "nodes",
    "Read one node property",
    nullptr,
    "read", "Read", false, "any",
    "nodes|get|property|graph",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_get_property, 4,
    true
};
static const MethodRegistration reg_nodes_get_property(desc_nodes_get_property);

static const MethodParam params_nodes_graphs[] = {
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_nodes_graphs = {
    "nodes.graphs", "nodes",
    "List the node graphs that exist",
    nullptr,
    "read", "Read", false, "any",
    "nodes|graphs|graph|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_graphs, 1,
    true
};
static const MethodRegistration reg_nodes_graphs(desc_nodes_graphs);

static const MethodParam params_nodes_link[] = {
    {"from_output", "int", true, "", nullptr, nullptr, "number", false},
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"to_input", "int", true, "", nullptr, nullptr, "number", false},
    {"from_node", "any", false, "", nullptr, nullptr, "number", false},
    {"to_node", "any", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_nodes_link = {
    "nodes.link", "nodes",
    "Connect one node's output to another node's input",
    nullptr,
    "write", "SceneWrite", false, "any",
    "nodes|link|graph|connect|wire",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_link, 6,
    true
};
static const MethodRegistration reg_nodes_link(desc_nodes_link);

static const MethodParam params_nodes_link_by_key[] = {
    {"from_output", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"to_input", "string", true, "", nullptr, nullptr, "string", false},
    {"from_node", "any", false, "", nullptr, nullptr, "number", false},
    {"to_node", "any", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_nodes_link_by_key = {
    "nodes.link_by_key", "nodes",
    "Connect nodes using stable input and output port keys",
    nullptr,
    "write", "SceneWrite", false, "any",
    "nodes|link|by|key|graph|connect|wire|port",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_link_by_key, 6,
    true
};
static const MethodRegistration reg_nodes_link_by_key(desc_nodes_link_by_key);

static const MethodParam params_nodes_list[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_nodes_list = {
    "nodes.list", "nodes",
    "List the nodes of a graph with their inputs and outputs",
    nullptr,
    "read", "Read", false, "any",
    "nodes|list|graph",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_list, 2,
    true
};
static const MethodRegistration reg_nodes_list(desc_nodes_list);

static const MethodParam params_nodes_list_params[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"node_id", "any", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_nodes_list_params = {
    "nodes.list_params", "nodes",
    "List a node's parameters, their types, values and whether they are driven by a link",
    nullptr,
    "read", "Read", false, "any",
    "nodes|list|params|graph",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_list_params, 3,
    true
};
static const MethodRegistration reg_nodes_list_params(desc_nodes_list_params);

static const MethodParam params_nodes_list_ports[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"node_id", "any", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_nodes_list_ports = {
    "nodes.list_ports", "nodes",
    "List stable node ports, exposure tiers, visibility and connection state",
    nullptr,
    "read", "Read", false, "any",
    "nodes|list|ports|graph",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_list_ports, 3,
    true
};
static const MethodRegistration reg_nodes_list_ports(desc_nodes_list_ports);

static const MethodParam params_nodes_list_properties[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"node_id", "any", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_nodes_list_properties = {
    "nodes.list_properties", "nodes",
    "List a node's non-parameter properties",
    "Types: float|int|bool|string, vector2/3/4 for flat number arrays (Noise c1/c2), and rows for lists of numeric rows (Color Ramp 'stops' [[pos,r,g,b],...], Float Curve 'points' [[x,y],...]). A list of objects is addressed by index: RGB Curves 'curves.0.points'.",
    "read", "Read", false, "any",
    "nodes|list|properties|graph",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_list_properties, 3,
    true
};
static const MethodRegistration reg_nodes_list_properties(desc_nodes_list_properties);

static const MethodParam params_nodes_remove[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"node_id", "any", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_nodes_remove = {
    "nodes.remove", "nodes",
    "Remove a node from a graph",
    nullptr,
    "write", "SceneWrite", false, "any",
    "nodes|remove|graph",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_remove, 3,
    true
};
static const MethodRegistration reg_nodes_remove(desc_nodes_remove);

static const MethodParam params_nodes_remove_graph[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_nodes_remove_graph = {
    "nodes.remove_graph", "nodes",
    "Delete a node graph",
    "Removing a material graph also drops its compiled per-pixel program from the material (CPU + Vulkan RT re-uploaded); the folded constants stay as ordinary material values.",
    "write", "SceneWrite", false, "any",
    "nodes|remove|graph",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_remove_graph, 2,
    true
};
static const MethodRegistration reg_nodes_remove_graph(desc_nodes_remove_graph);

static const MethodParam params_nodes_set_param[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"pin_index", "int", true, "", nullptr, nullptr, "number", false},
    {"node_id", "any", false, "", nullptr, nullptr, "number", false},
    {"value", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_nodes_set_param = {
    "nodes.set_param", "nodes",
    "Set one node parameter",
    nullptr,
    "write", "SceneWrite", false, "any",
    "nodes|set|param|graph|configure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_set_param, 5,
    true
};
static const MethodRegistration reg_nodes_set_param(desc_nodes_set_param);

static const MethodParam params_nodes_set_port_visible[] = {
    {"direction", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"port_key", "string", true, "", nullptr, nullptr, "string", false},
    {"node_id", "any", false, "", nullptr, nullptr, "number", false},
    {"visible", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_nodes_set_port_visible = {
    "nodes.set_port_visible", "nodes",
    "Show or hide an optional node port without changing evaluation",
    nullptr,
    "write", "SceneWrite", false, "any",
    "nodes|set|port|visible|graph|ports|configure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_set_port_visible, 6,
    true
};
static const MethodRegistration reg_nodes_set_port_visible(desc_nodes_set_port_visible);

static const MethodParam params_nodes_set_property[] = {
    {"graph_name", "string", true, "", nullptr, nullptr, "string", false},
    {"graph_type", "string", true, "", nullptr, nullptr, "string", false},
    {"property", "string", true, "", nullptr, nullptr, "string", false},
    {"node_id", "any", false, "", nullptr, nullptr, "number", false},
    {"value", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_nodes_set_property = {
    "nodes.set_property", "nodes",
    "Set one node property",
    "A rows property (Color Ramp 'stops', curve 'points') is replaced whole with [[...],[...]]; every row must have the existing width. The node's own deserializer validates: if it drops, caps (Color Ramp keeps 8 stops), sorts or clamps rows, the call fails and the previous value is restored. Vector properties take 2-4 numbers. Run nodes.apply afterwards for a material graph.",
    "write", "SceneWrite", false, "any",
    "nodes|set|property|graph|configure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_nodes_set_property, 5,
    true
};
static const MethodRegistration reg_nodes_set_property(desc_nodes_set_property);

static const MethodDescriptor desc_nodes_types = {
    "nodes.types", "nodes",
    "List every node type with its category and description",
    nullptr,
    "read", "Read", false, "any",
    "nodes|types|catalogue",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_nodes_types(desc_nodes_types);

static const MethodDescriptor desc_observe_check_invariants = {
    "observe.check_invariants", "observe",
    "Check scene invariants (finite bounds, grounded on terrain, no interpenetration) and list violations",
    "checks array of strings from bounds_finite|grounded_on_terrain|no_interpenetration (default all three). ground_tolerance >=0 (0.5) is the allowed gap above terrain, max_violations 1..512 (64) caps the reported list. Read only; use after game.input_inject or physics steps to catch objects that fell through, floated or exploded.",
    "read", "Read", false, "any",
    "observe|check|invariants|validation|terrain|collision|qa",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_observe_check_invariants(desc_observe_check_invariants);

static const MethodDescriptor desc_observe_spatial = {
    "observe.spatial", "observe",
    "Read a bounded spatial listing of scene objects around a point, with frustum, visibility and physics filters",
    "Filters: prefix name prefix, in_frustum_only, visible_only, physics_only (booleans, default false), radius around center (0 = no radius limit), center [x,y,z] (default camera position), max_items 1..2048 (256). Returns {total_objects, count, truncated, objects[]}. Read only; does not modify the scene.",
    "read", "Read", false, "any",
    "observe|spatial|objects|frustum|visibility|physics",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_observe_spatial(desc_observe_spatial);

static const MethodParam params_paint_add_layer[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"insert_at", "int", false, "", "-1", nullptr, "number", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
    {"name", "string", false, "", "Paint Layer", nullptr, "string", false},
};
static const MethodDescriptor desc_paint_add_layer = {
    "paint.add_layer", "paint",
    "Add a paint layer to an object's texture set",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|add|layer|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_add_layer, 4,
    true
};
static const MethodRegistration reg_paint_add_layer(desc_paint_add_layer);

static const MethodParam params_paint_apply_mask[] = {
    {"layer_index", "int", true, "", nullptr, nullptr, "number", false},
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"preset", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
    {"seed", "int", false, "", "1337", nullptr, "number", false},
    {"strength", "float", false, "", "1.0", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_apply_mask = {
    "paint.apply_mask", "paint",
    "Apply a mask preset to a paint layer",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|apply|mask|texture|wear|dirt",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_apply_mask, 6,
    true
};
static const MethodRegistration reg_paint_apply_mask(desc_paint_apply_mask);

static const MethodParam params_paint_bake_height_to_normal[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"clear_height", "bool", false, "", "false", nullptr, "bool", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
    {"strength", "float", false, "", "4.0", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_bake_height_to_normal = {
    "paint.bake_height_to_normal", "paint",
    "Bake a paint height channel into the normal channel",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|bake|height|to|normal|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_bake_height_to_normal, 4,
    true
};
static const MethodRegistration reg_paint_bake_height_to_normal(desc_paint_bake_height_to_normal);

static const MethodParam params_paint_clear_channel[] = {
    {"channel", "string", true, "", nullptr, nullptr, "string", false},
    {"layer_index", "int", true, "", nullptr, nullptr, "number", false},
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_clear_channel = {
    "paint.clear_channel", "paint",
    "Clear one channel of a paint layer",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|clear|channel|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_clear_channel, 4,
    true
};
static const MethodRegistration reg_paint_clear_channel(desc_paint_clear_channel);

static const MethodParam params_paint_duplicate_layer[] = {
    {"layer_index", "int", true, "", nullptr, nullptr, "number", false},
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_duplicate_layer = {
    "paint.duplicate_layer", "paint",
    "Duplicate a paint layer",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|duplicate|layer|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_duplicate_layer, 3,
    true
};
static const MethodRegistration reg_paint_duplicate_layer(desc_paint_duplicate_layer);

static const MethodParam params_paint_ensure[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
    {"resolution", "int", false, "", "1024", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_ensure = {
    "paint.ensure", "paint",
    "Create or return the paint target (texture set) for an object",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|ensure|texture|setup",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_ensure, 3,
    true
};
static const MethodRegistration reg_paint_ensure(desc_paint_ensure);

static const MethodParam params_paint_export_channel[] = {
    {"channel", "string", true, "", nullptr, nullptr, "string", false},
    {"filepath", "string", true, "", nullptr, nullptr, "string", false},
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"layer_index", "int", false, "", "-1", nullptr, "number", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_export_channel = {
    "paint.export_channel", "paint",
    "Export a paint layer channel to an image file",
    nullptr,
    "write", "FilesWrite", false, "any",
    "paint|export|channel|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_export_channel, 5,
    true
};
static const MethodRegistration reg_paint_export_channel(desc_paint_export_channel);

static const MethodParam params_paint_fill[] = {
    {"channel", "string", true, "", nullptr, nullptr, "string", false},
    {"color", "vec3", true, "", nullptr, nullptr, "vec3", false},
    {"layer_index", "int", true, "", nullptr, nullptr, "number", false},
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_fill = {
    "paint.fill", "paint",
    "Fill a paint layer channel with a value or colour",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|fill|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_fill, 5,
    true
};
static const MethodRegistration reg_paint_fill(desc_paint_fill);

static const MethodParam params_paint_flatten[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_flatten = {
    "paint.flatten", "paint",
    "Flatten every paint layer into one",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|flatten|texture|layer",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_flatten, 2,
    true
};
static const MethodRegistration reg_paint_flatten(desc_paint_flatten);

static const MethodParam params_paint_get[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_get = {
    "paint.get", "paint",
    "Return an object's paint target: layers, channels and resolution",
    nullptr,
    "read", "Read", false, "any",
    "paint|get|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_get, 2,
    true
};
static const MethodRegistration reg_paint_get(desc_paint_get);

static const MethodParam params_paint_import_channel[] = {
    {"channel", "string", true, "", nullptr, nullptr, "string", false},
    {"filepath", "string", true, "", nullptr, nullptr, "string", false},
    {"layer_index", "int", true, "", nullptr, nullptr, "number", false},
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_import_channel = {
    "paint.import_channel", "paint",
    "Import an image into a paint layer channel",
    nullptr,
    "write", "FilesRead|SceneWrite", false, "any",
    "paint|import|channel|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_import_channel, 5,
    true
};
static const MethodRegistration reg_paint_import_channel(desc_paint_import_channel);

static const MethodDescriptor desc_paint_list_mask_presets = {
    "paint.list_mask_presets", "paint",
    "List the available paint mask presets",
    nullptr,
    "read", "Read", false, "any",
    "paint|list|mask|presets|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_paint_list_mask_presets(desc_paint_list_mask_presets);

static const MethodParam params_paint_merge_down[] = {
    {"layer_index", "int", true, "", nullptr, nullptr, "number", false},
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_merge_down = {
    "paint.merge_down", "paint",
    "Merge a paint layer into the one below it",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|merge|down|texture|layer",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_merge_down, 3,
    true
};
static const MethodRegistration reg_paint_merge_down(desc_paint_merge_down);

static const MethodParam params_paint_move_layer[] = {
    {"from_index", "int", true, "", nullptr, nullptr, "number", false},
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"to_index", "int", true, "", nullptr, nullptr, "number", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_move_layer = {
    "paint.move_layer", "paint",
    "Reorder a paint layer in the stack",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|move|layer|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_move_layer, 4,
    true
};
static const MethodRegistration reg_paint_move_layer(desc_paint_move_layer);

static const MethodParam params_paint_remove_layer[] = {
    {"layer_index", "int", true, "", nullptr, nullptr, "number", false},
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_remove_layer = {
    "paint.remove_layer", "paint",
    "Remove a paint layer",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|remove|layer|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_remove_layer, 3,
    true
};
static const MethodRegistration reg_paint_remove_layer(desc_paint_remove_layer);

static const MethodParam params_paint_update_layer[] = {
    {"layer_index", "int", true, "", nullptr, nullptr, "number", false},
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"blend_mode", "string", false, "", nullptr, nullptr, "string", false},
    {"locked", "bool", false, "", nullptr, nullptr, "bool", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
    {"opacity", "float", false, "", nullptr, nullptr, "number", false},
    {"visible", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_paint_update_layer = {
    "paint.update_layer", "paint",
    "Set a paint layer's name, opacity, blend mode, visibility or lock",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|update|layer|texture",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_update_layer, 8,
    true
};
static const MethodRegistration reg_paint_update_layer(desc_paint_update_layer);

static const MethodParam params_paint_wet_add_surface[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
    {"resolution", "int", false, "", "1024", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_wet_add_surface = {
    "paint.wet_add_surface", "paint",
    "Make an object's material a GPU wet paint surface (paint atlas page baked from its UVs)",
    "Ensures the mesh paint target (base colour texture bound to the material, like paint.ensure) and bakes each texel's world position, normal and downhill flow once. Particle contacts and wet_dab splats land by WORLD distance, so seams need no special care. Adding a surface rebuilds the atlas and clears existing wet paint. resolution 32..4096 (default 1024). Paint is session state: it is not saved with the project. material_id -1 (default) adds EVERY material slot of the object as its own surface and the result lists them in `surfaces`; a slot whose material another painted object uses refuses the whole add (nothing is half added). Before 2026-11-19 -1 meant the first triangle's slot only, so multi-slot objects painted on one slot.",
    "write", "SceneWrite", false, "any",
    "paint|wet|add|surface|gpu|atlas|player|game|splat",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_wet_add_surface, 3,
    true
};
static const MethodRegistration reg_paint_wet_add_surface(desc_paint_wet_add_surface);

static const MethodDescriptor desc_paint_wet_clear_surfaces = {
    "paint.wet_clear_surfaces", "paint",
    "Drop every GPU wet paint surface and release the device atlas",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|wet|clear|surfaces|gpu|reset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_paint_wet_clear_surfaces(desc_paint_wet_clear_surfaces);

static const MethodDescriptor desc_paint_wet_coverage = {
    "paint.wet_coverage", "paint",
    "Painted fraction of the wet paint surfaces (GPU reduction), per surface and total, with mean colour",
    "covered = layer alpha >= 0.5 on texels covered by a triangle (the 2-texel UV gutter is excluded). wet_texels = wetness > 0.001. A measurement call: one dispatch plus a small download. roughness_texels / normal_texels = texels whose published roughness / normal differs from the original channel by more than one 8-bit step; both are 0 on a colour-only surface and after paint.wet_reset.",
    "read", "Read", false, "any",
    "paint|wet|coverage|measure|game|score",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_paint_wet_coverage(desc_paint_wet_coverage);

static const MethodParam params_paint_wet_dab[] = {
    {"position", "vec3", true, "", nullptr, nullptr, "vec3", false},
    {"amount", "float", false, "", "0.8", nullptr, "number", false},
    {"color", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"facing", "bool", false, "", nullptr, nullptr, "bool", false},
    {"normal", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"radius", "float", false, "", "0.1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_wet_dab = {
    "paint.wet_dab", "paint",
    "Drop one wet paint splat at a world position (radius in metres, sRGB colour, strength)",
    "Queued and stamped on the device at the next tick. With normal given, only texels facing it are painted (default facing=true when normal is present). This is the hand/foot/game-rule entry point and the test probe for the wet model.",
    "write", "SceneWrite", false, "any",
    "paint|wet|dab|splat|stamp|game|test",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_wet_dab, 6,
    true
};
static const MethodRegistration reg_paint_wet_dab(desc_paint_wet_dab);

static const MethodParam params_paint_wet_demo[] = {
    {"operation", "string", false, "configure/status/pop/pointer/interaction/body/hidden/start/stop/burst/reset/reset_balloons/set_collider/wind", "status", nullptr, "string", false},
    {"config", "object", false, "", "{}", nullptr, nullptr, false},
};
static const MethodDescriptor desc_paint_wet_demo = {
    "paint.wet_demo", "paint",
    "Prepare and run the seeded balloon paint room, or read every-frame burst cost windows",
    "Shared core for Python rt.paint.wet_demo and IPC. operation configure takes config surfaces (four flat mesh names), resolution 32..2048, seed 0..2147483647, balloons 3..24, particles_per_balloon 32..8192 (product <=131072), interval_min/max seconds (2 <= min <= max <=30), autostart boolean. Prepares CPU/GPU atlas once before any event, reserves pools and warms collisions. Requires the four BalloonPaintRed/Blue/Yellow/Green fixture systems with four analytic colliders and no domains. status reads CPU counters without GPU wait; start/stop control automatic scheduling; burst config count integer 1..3 triggers a one-shot group of random balloons. pop bursts ONE chosen balloon: config is exactly one of balloon (id from status) or screen ([x, y] in 0..1 of the window, origin top-left; the nearest inflated balloon within 0.4 m of the camera ray through that point). The result adds popped = that balloon id, or -1 when nothing was under the point or the balloon is not inflated (not an error, no event). Player mouse input uses operation pointer (action down/move/up/wheel/cancel, optional screen and owner; wheel delta -100..100). interaction config mode pop|carry changes controls without rebuilding pools; configure interaction_mode defaults carry for mesh visuals, pop for particle fallback; explicit legacy pop remains supported. Carry is mesh-only; wheel moves camera depth, up moves then pops at the accepted world position, cancel never pops. Pointer returns held/owner/depth/moved/popped, other operations retain full status. Status adds interaction and balloons[].held. F5 debug camera keeps mouse input. Static flat meshes constrain carry with a cached swept sphere; world pointer accepts position [x,y,z] instead of screen, optional balloon id on down, and uses the same collision/move/pop core. Operation body takes optional boolean enabled; configure body_controls defaults false and is saved. With body controls enabled, fresh world l_wrist/r_wrist packets drive single-hand touch (0.24s), two-hand opposite-side grip (0.12s), midpoint carry and deliberate two-hand separation release (0.15s). Missing/low-confidence hands freeze and cancel after 0.8s, never pop; held identity cannot be stolen. Status body_interaction exposes phases and counters. Real and synthetic input.set_body_poses use this same path. A popped balloon comes back at a new position after config respawn_seconds (0.25..60, default 3.5) game seconds. Flat mesh balloons inflate from 8 percent size with a gentle overshoot and squash/stretch over config birth_seconds (0..3, default 0.75; 0 is instant). Appearance only: burst size and paint budget stay unchanged. Status balloons add birth_active and visual_scale (local XYZ multipliers relative to target size). Birth runs with bob/drift disabled and returns exactly to identity; the legacy particle fallback stays instant, with or without autostart. stop leaves droplets and wet paint settling. reset_balloons renews only popped balloons without clearing paint, cancels pending finale cascade/reset, and preserves the automatic mode. Events contain following-three-game-second maxima recorded every simulation clock tick; simulation_ms excludes texture publication/render/present, frame_interval_ms is the supplied clock dt, not a GPU timer. Windows may overlap. configure without surfaces (and without resolution) paints the scene's existing wet paint surfaces with their own settings and splat rules - the form the project's game design (paint.wet_design) saves; configure with surfaces builds those surfaces itself with the room look and replaces all wet surfaces. A project saves the prepared demo under game_design; a .balloons.json sidecar is only the fallback when the project has none. Paint itself is never serialized. preparation failure stops partial configuration. All operations require SceneWrite at the command endpoint. set_collider (2026-11-16, works before configure): config {object, mode none|aabb|obb|mesh_sdf, sdf_resolution_mode 0|1|2 = 32/64/128} writes the SAME existing simulation collider (ParticleColliderDesc, source_name = object, so it follows the object) into all four droplet systems as '<object> PaintCollider'; none removes it. It is saved with the particle systems, not in the game design. mesh_sdf cooks asynchronously per system; configure refuses while any enabled collider of the droplet systems is still cooking (GPU-required pools), and a project load waits for the cook before preparing the demo (paint.wet_design status 'waiting for collider SDF: <name>'). Every result carries colliders: [{name, object, mode, enabled, sdf_resolution_mode, ready, in_all_systems, managed}] - every collider of the droplet systems, hand-made ones included. config pop_sound = an audio source id: each popped balloon plays its asset once at the balloon position through audio.play_at (independent voices, so simultaneous pops do not cut each other, slight random pitch 0.92..1.08); status reports pop_sounds_played / pop_sounds_dropped / pop_sound_error, and a missing or dropped sound never fails a pop. reset (2026-11-16): clean room - wet paint cleared, every popped balloon respawned, pools kept (no re-warm); drops still in flight land within their 2.8 s lifetime, so the paint is cleared once more 3 s later. Without a prepared demo it only clears the paint. The Player F9 attendant key and the game session's end (action room.reset) use the same reset. config size_min/size_max (0.3..2.0, default 1/1): every respawn picks a size; the balloon mesh is its geometry times size (the mesh transform's own scale is dropped, rotation kept, so sizes never compound across save/load), the pick radius scales with it, drops = particles_per_balloon * size^2 (min 32; the budget is balloons * particles_per_balloon * size_max^2 <= 131072), spawn spread scales with size and the pop sound pitch is size^-0.7 (times the 0.92..1.08 spread). Per-drop splat radius stays the global paint.wet_set_splat radius. idle_reset_seconds (0 = off, else 10..3600): reset after that long without a PLAYER pop (pop / burst operations) once something was popped; attract-mode pops paint but do not count as activity. Status adds per-balloon size, per-event drops/size, resets, dirty, idle_seconds. config colors (2026-11-17): 2..8 LINEAR [r,g,b] 0..1 (as material base_color); default 8 vivid colours (red, orange, yellow, lime, turquoise, blue, purple, hot pink) with secondary channels near 0 (linear 0.08 is 31 % on screen). Colour c drops come from droplet system kSystems[c % 4] (a system carries several profiles, named 'Paint Drops #RRGGBB' so a changed palette never reuses an old profile); the paint colour is the drop profile's colour. Status adds palette; balloon color is an index into it. Surprise balloons (2026-11-17): config surprise_chance 0..0.5 (default 0.1) - each respawn rolls; a surprise mesh balloon is gold metal (base_color [1,0.62,0.08] linear, metallic 1; every respawn sets metallic back to 0 for a normal one), a particle balloon uses the 'Balloon Surprise Gold' profile. Its pop throws 1.5x drops, each in a random palette colour (rainbow paint; a drop goes to the droplet system that holds its colour's profile), spawns 220 confetti cards in the BalloonConfetti CPU system (quads, light gravity, strong drag, NO collision events so confetti never paints; since 2026-11-17 it bounces off the room, see sparkles) and plays surprise_sound (an audio source id) or, without one, pop_sound 1.25x higher. Status adds per-balloon surprise, per-event surprise, surprise_pops. Shared room goal (2026-11-17): config room_goal (0 = off, else 0.05..1, default 0.5) = the fraction of paintable texels that counts as a full room; coverage is measured twice a second (paint.wet_coverage's reduction) and room_progress = ratio / room_goal. At 25/50/75 % a show of 1/2/3 confetti bursts in the air, at 100 % confetti rain over the room, four bursts and every inflated balloon popping in a cascade (0.18 s apart); celebrate_sound (audio source id, optional) plays at the room centre, pitch rising per level. finale_reset_seconds (0 = never, else 3..120, default 10) then resets the room (paint, balloons, progress). No flashes. Each show is an event {type: milestone, level, room_progress}. Status adds room_progress, milestones (0..4), shows, finale_cascade_left. Floating (2026-11-17): float_amplitude (0..0.5 m, default 0.08) bob and drift_speed (0..1 m/s, default 0.12; divided by sqrt(size)) wander steering off the spawn volume's walls and other balloons; mesh balloons only, transforms pushed at 30 Hz (translation + size scale, never the material); status motion_ms_max / motion_pushes. Spawn volume: spawn_min/spawn_max [x,y,z] (together, >= 0.2 m per axis) or, without them, automatic from the union of the wet paint surfaces' bounds - 0.9 m in from the walls, 0.8 m above the floor, 1.0 m under the ceiling (fallback: the old fixed 8 m room box). Status spawn_min/spawn_max/spawn_auto. Body play area (2026-11-29): with body_controls on and Player tracking a calibrated floor (Input::bodyPlayArea), balloons are born and drift inside that floor 0.35 m in from its edges, between max(0.5, body_reach_height - 0.7) and body_reach_height (config, 0.8..2.5 m, default 1.7); authored spawn_positions are ignored then. Status spawn_now {min, max, source room_auto|config|play_area}. Sparkles (2026-11-17): config sparkles (integer 0..400, default 90, 0 = off) firework sparks per surprise pop and per milestone burst, in the CPU system BalloonSparkles (additive, white-hot core cooling to a random palette colour or gold, emission only decays - no strobe), and sparkle_trails (boolean, default true): 30 times a second every live spark leaves a 0.3 s fading dot in BalloonSparkleTrails. Confetti and sparkles BOUNCE off mirrored copies of every collider of the first droplet system (confetti restitution 0.12 friction 0.7, sparkles 0.35/0.3; replaced on configure and on set_collider; mesh_sdf cooks per system) and record no events, so they never paint; trails have no colliders. 2026-11-18: sparkles and trails draw ONLY as additive billboards (render_in_raytrace false - the RT instance bridge gave the system one orange material that saturated to white and hid the colour); heads 0.11 m, trails in the spark's own colour 0.45 s; a head whose velocity jumps more than gravity+drag explain (> 1.5 m/s, at most 2 per spark) bounced and throws 6 impact sparks off the surface; heads shed glitter (12 % per trail tick, 2.2..3.2 s, four dimming glints ~1.3..1.8 Hz, own phase each). The demo replaces its profile curves on configure (a saved project keeps no stale look). Status effects adds glitter_spawned, impacts, impact_sparks. Paint drop sparks (2026-11-18): config drop_sparks 0..1 (default 0.25, 0 = off) = chance that a sampled paint drop contact throws 3 sparks off the surface in the drop's colour (no trails, at most 96 sparks per frame). Contacts come from the drop GHOSTS (see drop_trails): a ghost that vanishes before its lifetime ended died on a collider, so its drop landed there; sparks fly back opposite the arrival direction (ghosts exist when drop_trails or drop_sparks > 0). Since 2026-11-18 nothing is read from the GPU: the first version downloaded the droplets' device event slots each frame (31 ms on the first pop in a fresh process, ~5 ms every frame after - synchronous transfers on the simulation context waited for frame work). The effects now live in Paint/BalloonEffects.cpp; mirrored SDF colliders SHARE the droplet collider's cooked grid (no second bake). Status effects adds drop_contacts_seen (ghost deaths), drop_sparks_spawned. Each event adds stage maxima: demo_tick_ms_max, fx_contacts_ms_max, fx_drop_trails_ms_max, fx_sparkles_ms_max, effects_step_ms_max, droplet_step_ms_max (next to paint_ms_max). Colour-true look (2026-11-18): every spark, trail, drop spark and glitter profile is ALPHA blended in the palette colour (no white core) with emission above 1 - the shader outputs rgb * emission and the palette's secondary channels are ~0, so the hue holds: heads/impact/drop sparks 3, sparkle trails 2, drop trails 1.6, each decaying to 0.3x with age; glitter pulses 1..4. The additive white-hot look read as white in a lit room; emission 1 lost the glow. Confetti shrinks away over its last 20 %. config drop_trails (boolean, default true): paint drops leave 0.3 s trail dots in their colour - every 8th drop the demo spawns gets an invisible CPU twin in BalloonDropGhosts (the droplets' gravity and drag, Die on the mirrored colliders, emitter_only so it simulates but is never drawn, at most 600 alive) and the trail follows the twin, two dots per 1/30 s; nothing is read back from the GPU (the first version used syncHostState on the droplet systems every frame: +36 ms simulation with 3 balloons in the air). Status effects adds drop_trail_spawned, ghosts_spawned and a BalloonDropGhosts row in systems. BUDGETS (2026-11-18, supersede the numbers above): the first cut peaked at 12.8k live trail particles and +12 ms simulation in the Player (3 balloons at once; frame rate halved). Now: sparkle trail dots 0.2 s (impact 0.12 s), drop trail dots 0.15 s and ~256 per tick, glitter 5 % per head per trail tick living 1.2..1.8 s with TWO glints (1.1..1.7 Hz), 4 sparks per sparkle bounce, at most 48 drop sparks per frame, and a hard cap: no trail dot or glitter is spawned while BalloonSparkleTrails holds 3000 live particles. The finale confetti rain starts 0.3..0.6 m above spawn_max inside spawn_min/max x/z (it used to start at a fixed y 3.0..3.3, above a low ceiling). Status effects = {systems: {BalloonConfetti|BalloonSparkles|BalloonSparkleTrails: {alive, min_y (lowest live particle, null when none), colliders, colliders_ready}}, sparkles_spawned, trail_spawned}. Pop shape (2026-11-18): drops no longer leave as an even sphere. config burst_clumpiness 0..1 (default 0.7; 0 = even fine spray only) and burst_jets_max integer 3..24 (default 10). Each pop draws (from the demo seed) a tear direction (that side up to 1.4x faster, far side 0.6x), a fine-spray share ~(1-clumpiness)*U(0.75,1.25)+0.06, 1..3 heavy slow blobs (2..5 % of the drops each, falling, size 1.3..1.9), and 3..burst_jets_max ligaments whose drop shares are gamma(0.6)-distributed (very unequal); along a ligament tip beads fly faster and larger, beads come in geometric clumps of 1..8 co-moving drops (a clump lands as one thick splat, since the splat radius is fixed). A surprise balloon colours a whole clump alike. Speeds are capped at 12 m/s. Per-balloon event entries add burst {jets, blobs, clumps, jet_drops, blob_drops, spray_drops, heaviest_jet_share, tear}. Code: Paint::balloonBurstPattern (BalloonEffects.cpp).",
    "write", "SceneWrite", false, "any",
    "paint|wet|demo|balloon|burst|player|game|startup|atlas|performance",
    "paint.wet_status|paint.wet_coverage|player.display|project.open",
    nullptr, nullptr, nullptr, nullptr,
    params_paint_wet_demo, 2,
    true
};
static const MethodRegistration reg_paint_wet_demo(desc_paint_wet_demo);

static const MethodDescriptor desc_paint_wet_design = {
    "paint.wet_design", "paint",
    "The project's game design: wet paint surfaces + settings, splat rules and balloon demo exactly as the next save writes them",
    "Read-only. design is the document saved under the project key game_design (null when the scene has no wet paint surface and no prepared demo): wet_paint.surfaces [{object, material_id, resolution, settings}], wet_paint.splat, balloon_demo (the demo config without surfaces/resolution; on load the demo paints the surfaces restored from wet_paint). There is no second copy: it is read from the live atlas and demo, so paint.wet_add_surface / wet_set_settings / wet_set_splat / wet_demo configure and the Studio Game Design panel all change it. pending = a just-opened project's document is queued and the shared simulation clock applies it on its next tick (Studio and Player); status = the last apply report ('applied: N paint surface(s)' or the objects that could not be restored, e.g. renamed). The project's game_design wins over a .balloons.json sidecar; the sidecar is only read by the Player when the project has none. Paint itself is session state and is never saved.",
    "read", "Read", false, "any",
    "paint|wet|design|game|project|save|load",
    "paint.wet_demo|paint.wet_status|project.save|project.open",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_paint_wet_design(desc_paint_wet_design);

static const MethodParam params_paint_wet_get_settings[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_wet_get_settings = {
    "paint.wet_get_settings", "paint",
    "Read a wet paint surface's model parameters (the brush wet subset)",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|wet|get|settings",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_wet_get_settings, 2,
    true
};
static const MethodRegistration reg_paint_wet_get_settings(desc_paint_wet_get_settings);

static const MethodDescriptor desc_paint_wet_get_splat = {
    "paint.wet_get_splat", "paint",
    "Read how particle contacts become wet paint (radius, amount, source system)",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|wet|get|splat|particle|settings",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_paint_wet_get_splat(desc_paint_wet_get_splat);

static const MethodParam params_paint_wet_remove_surface[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_wet_remove_surface = {
    "paint.wet_remove_surface", "paint",
    "Stop treating an object's material as a GPU wet paint surface",
    "The object's material gets its original textures back: the base colour (and any roughness/height/normal channel) paint textures that paint.wet_add_surface bound are released, so the object's own base_color shows again and the paint on it is gone. Before 2026-11-16 they stayed bound, and an object that had been a surface once (a balloon mesh picked by mistake) rendered with its white paint texture while material.get reported the colour set on it. material_id -1 (default) removes every material slot of the object.",
    "write", "SceneWrite", false, "any",
    "paint|wet|remove|surface|gpu",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_wet_remove_surface, 2,
    true
};
static const MethodRegistration reg_paint_wet_remove_surface(desc_paint_wet_remove_surface);

static const MethodDescriptor desc_paint_wet_reset = {
    "paint.wet_reset", "paint",
    "Clear all wet paint back to each surface's original base colour",
    nullptr,
    "write", "SceneWrite", false, "any",
    "paint|wet|reset|clean|session",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_paint_wet_reset(desc_paint_wet_reset);

static const MethodParam params_paint_wet_resize_surfaces[] = {
    {"resolution", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_wet_resize_surfaces = {
    "paint.wet_resize_surfaces", "paint",
    "Resize all registered game wet paint surfaces together",
    "resolution 32..4096. Uses the Paint Edit texture resize service, preserves surface settings, rebuilds the atlas and clears transient wet paint. Same-size requests are no-ops. Fails for no surfaces, unavailable flat mesh/texture, pending project load or active render job. Preflight errors leave surfaces unchanged; a later resize/rebake failure reports affected objects and may leave partial results. Saved game_design surface resolutions are restored on project load.",
    "write", "SceneWrite", false, "any",
    "paint|wet|resize|surfaces|game|resolution",
    "paint.wet_status|paint.wet_design",
    nullptr, nullptr, nullptr, nullptr,
    params_paint_wet_resize_surfaces, 1,
    true
};
static const MethodRegistration reg_paint_wet_resize_surfaces(desc_paint_wet_resize_surfaces);

static const MethodParam params_paint_wet_set_settings[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"reveal_opacity", "bool", false, "Hide unpainted areas; paint coverage reveals opacity; reset hides again", "false", nullptr, "bool", false},
    {"reveal_picture", "string", false, "Image path of a hidden picture over the UV page; paint of matching hue reveals it until reset; empty = off; '@base' = the surface's own base texture is the picture and the wall shows picture_blank", "", nullptr, "string", false},
    {"picture_tolerance", "float", false, "Hue tolerance in degrees (5..90) for a paint colour to reveal a picture region", "30.0", nullptr, "number", false},
    {"picture_hint", "float", false, "Faint preview of the hidden regions, 0..1", "0.0", nullptr, "number", false},
    {"picture_outline", "float", false, "Opacity 0..1 of the always-visible picture pixels (outlines, white/grey) until paint reveals them; 0 = invisible picture", "1.0", nullptr, "number", false},
    {"picture_blank", "any", false, "Array of 3 numbers 0..1 (sRGB): the flat wall colour used when reveal_picture is '@base'", nullptr, nullptr, nullptr, false},
    {"absorption", "float", false, "", "0.18", nullptr, "number", false},
    {"brush_radius", "float", false, "", "5.0", nullptr, "number", false},
    {"deposit_rate", "float", false, "", "0.65", nullptr, "number", false},
    {"diffusion", "float", false, "", "0.24", nullptr, "number", false},
    {"drip_head", "float", false, "", "0.45", nullptr, "number", false},
    {"dry_roughness", "float", false, "", "0.30", nullptr, "number", false},
    {"falloff", "float", false, "", "0.65", nullptr, "number", false},
    {"height_contribution", "float", false, "", "0.35", nullptr, "number", false},
    {"height_normal_channel", "bool", false, "", "false", nullptr, "bool", false},
    {"lifetime_seconds", "float", false, "", "12.0", nullptr, "number", false},
    {"material_id", "int", false, "", "-1", nullptr, "number", false},
    {"normal_strength", "float", false, "", "0.5", nullptr, "number", false},
    {"oil", "bool", false, "", "false", nullptr, "bool", false},
    {"paint_load", "float", false, "", "0.85", nullptr, "number", false},
    {"pickup_rate", "float", false, "", "0.35", nullptr, "number", false},
    {"roughness_channel", "bool", false, "", "false", nullptr, "bool", false},
    {"runoff", "float", false, "", "0.35", nullptr, "number", false},
    {"wet_roughness", "float", false, "", "0.12", nullptr, "number", false},
    {"wetness", "float", false, "", "0.65", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_wet_set_settings = {
    "paint.wet_set_settings", "paint",
    "Set a wet paint surface's model parameters: wetness, lifetime, diffusion, runoff, absorption, drip head, oil",
    "Same names, ranges and meaning as the mesh paint brush wet fields; the device applies tickWetPaint's derived terms (oil factors, lifetime runoff factor). brush_radius (pixels at 1024) only scales the downhill transport trail. Every key optional. Defaults differ from the brush in one place: lifetime_seconds is 12 (brush 2.5) so runoff is visible. Optional PBR outputs (off by default, colour-only costs nothing extra): roughness_channel moves the material roughness toward wet_roughness while wet and dry_roughness once dry, only in the BODY of the paint: the blend weight is smoothstep(0.25, 0.85, coverage), so the thin rim of a splat keeps the original roughness and the glossy area is not wider than the visible colour. height_normal_channel raises the paint thickness into the existing Paint height mask (height_contribution 0..1) and derives the normal from it with the mesh paint height->normal rule (normal_strength 0..8, default 0.5; the raised height uses the same body mask as roughness), combined with the original normal map. Turning either on binds generated Roughness / Mask / Normal paint textures to the material and bakes the scalar roughness factor and normal strength into them, so the unpainted look is unchanged; turning it on over existing paint seeds the height from that paint. The textures stay bound after the channel is turned off or the surface removed.",
    "write", "SceneWrite", false, "any",
    "paint|wet|set|settings|runoff|drip|diffusion|dry",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_wet_set_settings, 26,
    true
};
static const MethodRegistration reg_paint_wet_set_settings(desc_paint_wet_set_settings);

static const MethodParam params_paint_wet_set_splat[] = {
    {"amount", "float", false, "", "0.8", nullptr, "number", false},
    {"consume_particles", "bool", false, "", "true", nullptr, "bool", false},
    {"facing_min", "float", false, "", "0.0", nullptr, "number", false},
    {"max_events_per_tick", "int", false, "", "4096", nullptr, "number", false},
    {"min_speed", "float", false, "", "0.0", nullptr, "number", false},
    {"particle_system", "string", false, "", "", nullptr, "string", false},
    {"radius", "float", false, "", "0.12", nullptr, "number", false},
};
static const MethodDescriptor desc_paint_wet_set_splat = {
    "paint.wet_set_splat", "paint",
    "Set how particle contacts become wet paint: world radius, amount, minimum speed, facing, source system",
    "A particle system must record collision events (particle.set_collision record_events=true). Device-resident systems on the simulation compute context are stamped straight from their event buffer, which is then consumed (counter reset) - no download. Colour = the particle's appearance LUT at its age. particle_system empty = every recording system. At most 64 sources reach one 32x32 tile per tick; the rest count as sources_dropped.",
    "write", "SceneWrite", false, "any",
    "paint|wet|set|splat|particle|collision|events|settings",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_paint_wet_set_splat, 7,
    true
};
static const MethodRegistration reg_paint_wet_set_splat(desc_paint_wet_set_splat);

static const MethodDescriptor desc_paint_wet_status = {
    "paint.wet_status", "paint",
    "GPU wet paint counters: surfaces, last tick's active/ticked tiles and stamped texels, publish path",
    "stats_delayed = dispatching ticks whose stats (dirty rectangles, active tiles, in-tick coverage) were read ONE TICK LATER from a delayed readback (2026-11-18: the tick no longer synchronizes; on the single queue that waited for the render frame in flight) - so active_tiles/stamped_texels describe the previous dispatching tick; stats_readbacks_lost = delayed stats that never arrived (their dirty rectangles were not published). Publish copies are one batch per backend submitted without waiting. status idle = nothing wet and nothing arriving (no dispatch, no readback). idle_ticks counts them; event_sources = particle systems whose device contacts the last tick stamped (2026-11-18: a recording system counts only while it has live particles or had them at the previous tick - before, any recording system kept every tick a full tick, 7.5..13 ms per frame in the Player with nothing wet). coverage_cached = coverage answers from cache: unchanged paint (every tick since was idle), or - for the periodic readers only (room goal, game session; never paint.wet_coverage, which stays exact) - the last measurement while paint changes; coverage_in_tick = those requests measured inside the next tick's own readback instead of a separate dispatch + synchronize + download (the device queue is shared with rendering, so every synchronize also waits for the frame in flight). publish_mode device_copy = the composite went device-to-device into the material texture; host_download = the render backend is on another VkDevice and every dirty rectangle came through the host (publish_bytes_downloaded counts it). device_event_dispatches counts stamps read straight from particle device buffers; host_events_applied counts CPU-reference contacts sent as dabs. pbr_dispatches counts roughness/height/normal resolve passes (0 while every surface is colour-only), pbr_device_copies the channel rectangles copied device-to-device (colour copies stay in publish_device_copies), pbr_buffer_bytes the extra atlas storage and pbr_texture_bytes the bound channel texture pixels. geometry_rebakes (2026-11-17): surfaces re-baked because their object was moved, scaled or edited. Texel world positions are baked from the flat mesh geometry (which carries its transform); a geometry fingerprint (vertex count, position sum, bounds) is compared twice a second and a changed surface is re-baked and the atlas rebuilt (wet state of the atlas restarts). Before this, a raised/scaled object kept painting where it used to be - silently. status 'rebake_failed: <object>: <reason>' when a re-bake finds no UV-covered texel. surfaces[].canvas_mode (2026-11-24, docs/dev/WET_PAINT_CANVAS_UV.md): 'composite' = the canvas page is base + picture + paint bound as the albedo (identity UV transform); 'overlay' = the material has a base colour texture (surfaces[].base_texture) AND a non-identity UV transform (tiling/scale/offset/rotation, e.g. material.set uv_scale_x): the transform tiles only that base and the premultiplied canvas sits over it at the raw UV, so paint and the hidden picture cover the wall once. The mode follows the material (checked twice a second); switching resets that surface's paint. A transform on a canvas WITHOUT a base texture is reset to identity (it could only tile the paint).",
    "read", "Read", false, "any",
    "paint|wet|status|gpu|measure|cost|tiles",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_paint_wet_status(desc_paint_wet_status);

static const MethodParam params_particle_add_appearance[] = {
    {"blend", "string", false, "", nullptr, nullptr, "string", false},
    {"color_ramp", "any", false, "", nullptr, nullptr, nullptr, false},
    {"emission_curve", "any", false, "", nullptr, nullptr, nullptr, false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
    {"opacity_curve", "any", false, "", nullptr, nullptr, nullptr, false},
    {"size_curve", "any", false, "", nullptr, nullptr, nullptr, false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_add_appearance = {
    "particle.add_appearance", "particle",
    "Add an appearance profile to a particle system and return it with its new id",
    "blend is additive (fire, sparks) or alpha (smoke, dust); it picks the raster billboard group. Ranges: opacity 0..1, size and emission >= 0, colour >= 0 (HDR allowed), at most 16 keys per curve. Point an emitter at it with particle.set_emitter appearance_profile_id.",
    "write", "SceneWrite", false, "any",
    "particle|add|appearance|particles|profile|create|look",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_add_appearance, 8,
    true
};
static const MethodRegistration reg_particle_add_appearance(desc_particle_add_appearance);

static const MethodParam params_particle_add_emitter[] = {
    {"angular_jitter", "float", false, "", nullptr, nullptr, "number", false},
    {"angular_velocity", "float", false, "", nullptr, nullptr, "number", false},
    {"appearance_profile_id", "float", false, "", nullptr, nullptr, "number", false},
    {"burst_count", "float", false, "", nullptr, nullptr, "number", false},
    {"direction", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"grid_density_deposit", "float", false, "", nullptr, nullptr, "number", false},
    {"grid_fuel_deposit", "float", false, "", nullptr, nullptr, "number", false},
    {"grid_temperature_deposit", "float", false, "", nullptr, nullptr, "number", false},
    {"inherit_velocity", "float", false, "", nullptr, nullptr, "number", false},
    {"lifetime_seconds", "float", false, "", nullptr, nullptr, "number", false},
    {"local_offset", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"mass", "float", false, "", nullptr, nullptr, "number", false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
    {"override_grid_deposit", "bool", false, "", nullptr, nullptr, "bool", false},
    {"parent_object", "string", false, "", nullptr, nullptr, "string", false},
    {"point", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"rate_per_second", "float", false, "", nullptr, nullptr, "number", false},
    {"seed", "float", false, "", nullptr, nullptr, "number", false},
    {"size_jitter", "float", false, "", nullptr, nullptr, "number", false},
    {"source_mode", "string", false, "", nullptr, nullptr, "string", false},
    {"source_name", "string", false, "", nullptr, nullptr, "string", false},
    {"spawn_mode", "string", false, "", nullptr, nullptr, "string", false},
    {"speed", "float", false, "", nullptr, nullptr, "number", false},
    {"spread", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_offset", "float", false, "", nullptr, nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
    {"velocity_space", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_particle_add_emitter = {
    "particle.add_emitter", "particle",
    "Add a particle emitter and return it",
    "The look over life is an appearance profile: pass appearance_profile_id, or omit it and the emitter gets a default profile of its own. start_size/end_size/start_opacity/end_opacity/start_color/end_color were removed in Phase 1.5 and are refused with an error, not ignored.",
    "write", "SceneWrite", false, "any",
    "particle|add|emitter|particles|create|spawn|emit",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_add_emitter, 29,
    true
};
static const MethodRegistration reg_particle_add_emitter(desc_particle_add_emitter);

static const MethodParam params_particle_add_preset[] = {
    {"preset", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_particle_add_preset = {
    "particle.add_preset", "particle",
    "Create an authored particle preset additively (campfire, explosion, fireball, nuclear, ...)",
    "A preset that can only be created from the panel cannot be calibrated by a script. Pair with gas.measure_plume to close the loop: create, step, measure.",
    "write", "SceneWrite", false, "any",
    "particle|add|preset|particles|gas|authoring|create",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_add_preset, 1,
    true
};
static const MethodRegistration reg_particle_add_preset(desc_particle_add_preset);

static const MethodParam params_particle_add_system[] = {
    {"name", "string", false, "", "Particle System", nullptr, "string", false},
};
static const MethodDescriptor desc_particle_add_system = {
    "particle.add_system", "particle",
    "Create an empty independent particle system without applying a preset",
    "The new system becomes active. Add emitters, domains and colliders through the same core operations used by the UI; no preset recipe is installed.",
    "write", "SceneWrite", false, "any",
    "particle|add|system|particles|empty|authoring|create",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_add_system, 1,
    true
};
static const MethodRegistration reg_particle_add_system(desc_particle_add_system);

static const MethodParam params_particle_clear[] = {
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_clear = {
    "particle.clear", "particle",
    "Delete the live particles without touching the emitters",
    nullptr,
    "write", "SceneWrite", false, "any",
    "particle|clear|particles|reset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_clear, 2,
    true
};
static const MethodRegistration reg_particle_clear(desc_particle_clear);

static const MethodParam params_particle_clear_emitter_key[] = {
    {"emitter", "string", true, "", nullptr, nullptr, "string", false},
    {"frame", "int", true, "", nullptr, nullptr, "number", false},
    {"emitter_uid", "float", false, "", nullptr, nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_clear_emitter_key = {
    "particle.clear_emitter_key", "particle",
    "Remove a particle emitter's key on one frame",
    "Target a system with system_id (stable id from particle.list_systems) or system (panel index or name); neither = the ACTIVE system, i.e. the particle panel's selection. An explicit reference that does not resolve fails; it never falls back to the active system.",
    "write", "SceneWrite", false, "any",
    "particle|clear|emitter|key|particles|timeline|keyframe",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_clear_emitter_key, 5,
    true
};
static const MethodRegistration reg_particle_clear_emitter_key(desc_particle_clear_emitter_key);

static const MethodParam params_particle_clear_emitters[] = {
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_clear_emitters = {
    "particle.clear_emitters", "particle",
    "Remove every particle emitter",
    nullptr,
    "write", "SceneWrite", false, "any",
    "particle|clear|emitters|particles|remove",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_clear_emitters, 2,
    true
};
static const MethodRegistration reg_particle_clear_emitters(desc_particle_clear_emitters);

static const MethodDescriptor desc_particle_clear_systems = {
    "particle.clear_systems", "particle",
    "Remove every particle system",
    nullptr,
    "write", "SceneWrite", false, "any",
    "particle|clear|systems|particles|remove",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_particle_clear_systems(desc_particle_clear_systems);

static const MethodParam params_particle_collision_events[] = {
    {"consume", "bool", false, "", "false", nullptr, "bool", false},
    {"max_events", "int", false, "", "64", nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_collision_events = {
    "particle.collision_events", "particle",
    "Read (and optionally consume) the recorded particle contacts: point, normal, collider, colour profile, speed",
    "Events accumulate until consumed (consume=true empties the buffer); pending <= capacity, overflow counts dropped contacts. collider -1 is the system ground plane. On the device path this is a small synchronous download - a measurement / consumer call. Also reports where the last step ran (gpu_status, collision_stage_on_device).",
    "write", "SceneWrite", false, "any",
    "particle|collision|events|contact|hits|paint|splat|measure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_collision_events, 4,
    true
};
static const MethodRegistration reg_particle_collision_events(desc_particle_collision_events);

static const MethodParam params_particle_emitters[] = {
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_emitters = {
    "particle.emitters", "particle",
    "List the particle emitters",
    nullptr,
    "read", "Read", false, "any",
    "particle|emitters|particles|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_emitters, 2,
    true
};
static const MethodRegistration reg_particle_emitters(desc_particle_emitters);

static const MethodParam params_particle_get_appearance[] = {
    {"profile_id", "float", false, "", nullptr, nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_get_appearance = {
    "particle.get_appearance", "particle",
    "Return one appearance profile by profile_id",
    nullptr,
    "read", "Read", false, "any",
    "particle|get|appearance|particles|profile|inspect",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_get_appearance, 3,
    true
};
static const MethodRegistration reg_particle_get_appearance(desc_particle_get_appearance);

static const MethodParam params_particle_get_collision[] = {
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_get_collision = {
    "particle.get_collision", "particle",
    "Read a particle system's contact behaviour: response (bounce|die), event recording and capacity",
    nullptr,
    "read", "Read", false, "any",
    "particle|get|collision|contact|response|events|paint",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_get_collision, 2,
    true
};
static const MethodRegistration reg_particle_get_collision(desc_particle_get_collision);

static const MethodParam params_particle_get_emitter[] = {
    {"emitter", "string", true, "", nullptr, nullptr, "string", false},
    {"emitter_uid", "float", false, "", nullptr, nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_get_emitter = {
    "particle.get_emitter", "particle",
    "Return one particle emitter's full settings",
    nullptr,
    "read", "Read", false, "any",
    "particle|get|emitter|particles",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_get_emitter, 4,
    true
};
static const MethodRegistration reg_particle_get_emitter(desc_particle_get_emitter);

static const MethodParam params_particle_get_physics[] = {
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_get_physics = {
    "particle.get_physics", "particle",
    "Read the particle solver settings",
    nullptr,
    "read", "Read", false, "any",
    "particle|get|physics|particles|solver",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_get_physics, 2,
    true
};
static const MethodRegistration reg_particle_get_physics(desc_particle_get_physics);

static const MethodParam params_particle_get_render[] = {
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_get_render = {
    "particle.get_render", "particle",
    "Read how a system's particles are drawn: carrier-only flag, RT instancing, shape, material look and weighted scene-mesh sources",
    "Target a system with system_id (stable id from particle.list_systems) or system (panel index or name); neither = the ACTIVE system, i.e. the particle panel's selection. An explicit reference that does not resolve fails; it never falls back to the active system. mesh_sources[].resolved is false when the named node no longer exists as a flat mesh; such a source renders nothing.",
    "read", "Read", false, "any",
    "particle|get|render|particles|debris|material|inspect",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_get_render, 2,
    true
};
static const MethodRegistration reg_particle_get_render(desc_particle_get_render);

static const MethodParam params_particle_get_state_sample[] = {
    {"max_count", "int", false, "", "256", nullptr, "number", false},
    {"offset", "int", false, "", "0", nullptr, "number", false},
    {"stride", "int", false, "", "1", nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_get_state_sample = {
    "particle.get_state_sample", "particle",
    "Read a bounded slice of live particle positions, velocities and ages plus whole-population centroid, mean velocity, bounds and NaN count",
    "max_count is clamped to 4096; offset/stride walk alive particles in slot order. Aggregates cover ALL alive particles, so CPU vs GPU runs can be compared without a full dump. Non-finite particles are excluded from the aggregates and counted in nonfinite. On a device-resident system this first brings position/velocity home: an explicit snapshot counted in particle.stats (snapshot_last_reason 'state_sample'), and it makes the next step mirror inside its own submission.",
    "read", "Read", false, "alive_count, capacity, returned, indices, positions, velocities, ages, centroid, mean_velocity, bounds_min, bounds_max, nonfinite",
    "particle|get|state|sample|particles|measure|verify|baseline|compare",
    "particle.stats|particle.step|particle.set_physics",
    nullptr, nullptr, nullptr, nullptr,
    params_particle_get_state_sample, 5,
    true
};
static const MethodRegistration reg_particle_get_state_sample(desc_particle_get_state_sample);

static const MethodParam params_particle_get_system[] = {
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_get_system = {
    "particle.get_system", "particle",
    "Return one particle system's id, name, enabled/visible state and counts",
    "Target a system with system_id (stable id from particle.list_systems) or system (panel index or name); neither = the ACTIVE system, i.e. the particle panel's selection. An explicit reference that does not resolve fails; it never falls back to the active system. A read never creates a system: with no system_id/system and no active system it fails.",
    "read", "Read", false, "any",
    "particle|get|system|particles|inspect",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_get_system, 2,
    true
};
static const MethodRegistration reg_particle_get_system(desc_particle_get_system);

static const MethodParam params_particle_key_emitter[] = {
    {"emitter", "string", true, "", nullptr, nullptr, "string", false},
    {"frame", "int", true, "", nullptr, nullptr, "number", false},
    {"direction", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"emitter_uid", "float", false, "", nullptr, nullptr, "number", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"point", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"rate_per_second", "float", false, "", "0.0", nullptr, "number", false},
    {"speed", "float", false, "", "0.0", nullptr, "number", false},
    {"spread", "float", false, "", "0.0", nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_key_emitter = {
    "particle.key_emitter", "particle",
    "Key a particle emitter's channels (enabled, rate_per_second, speed, spread, point, direction) on a timeline frame",
    "Only the channels you pass are keyed, so two calls can key different channels on one frame. Address the emitter by index, name, 'uid:<n>' or emitter_uid. Target a system with system_id (stable id from particle.list_systems) or system (panel index or name); neither = the ACTIVE system, i.e. the particle panel's selection. An explicit reference that does not resolve fails; it never falls back to the active system.",
    "write", "SceneWrite", false, "any",
    "particle|key|emitter|particles|timeline|keyframe|animate",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_key_emitter, 11,
    true
};
static const MethodRegistration reg_particle_key_emitter(desc_particle_key_emitter);

static const MethodParam params_particle_list_appearances[] = {
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_list_appearances = {
    "particle.list_appearances", "particle",
    "List a particle system's appearance profiles (colour ramp, opacity/size/emission curves, blend)",
    "Curves are [[t, value], ...] and color_ramp is [[t, r, g, b], ...] over normalized age (0 = birth, 1 = death), piecewise linear, stored sorted by t. size is the billboard width in metres; emission multiplies the colour. used_by_emitter_uids names the emitters that reference each profile.",
    "read", "Read", false, "any",
    "particle|list|appearances|particles|appearance|profile|look|inspect",
    "particle.get_appearance|particle.add_appearance|particle.set_appearance|particle.set_emitter",
    nullptr, nullptr, nullptr, nullptr,
    params_particle_list_appearances, 2,
    true
};
static const MethodRegistration reg_particle_list_appearances(desc_particle_list_appearances);

static const MethodDescriptor desc_particle_list_systems = {
    "particle.list_systems", "particle",
    "List the particle systems with their emitter, domain and collider counts",
    nullptr,
    "read", "Read", false, "any",
    "particle|list|systems|particles|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_particle_list_systems(desc_particle_list_systems);

static const MethodParam params_particle_remove_appearance[] = {
    {"profile_id", "float", false, "", nullptr, nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_remove_appearance = {
    "particle.remove_appearance", "particle",
    "Remove an appearance profile no emitter references",
    "Refused while any emitter still references the profile; re-point those emitters first.",
    "write", "SceneWrite", false, "any",
    "particle|remove|appearance|particles|profile|delete",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_remove_appearance, 3,
    true
};
static const MethodRegistration reg_particle_remove_appearance(desc_particle_remove_appearance);

static const MethodParam params_particle_remove_emitter[] = {
    {"emitter", "string", true, "", nullptr, nullptr, "string", false},
    {"emitter_uid", "float", false, "", nullptr, nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_remove_emitter = {
    "particle.remove_emitter", "particle",
    "Remove a particle emitter",
    nullptr,
    "write", "SceneWrite", false, "any",
    "particle|remove|emitter|particles",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_remove_emitter, 4,
    true
};
static const MethodRegistration reg_particle_remove_emitter(desc_particle_remove_emitter);

static const MethodParam params_particle_remove_system[] = {
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_remove_system = {
    "particle.remove_system", "particle",
    "Remove one particle system with its emitters, colliders, domains and render state",
    "Requires system_id or system; there is no active-system default for a delete.",
    "write", "SceneWrite", false, "any",
    "particle|remove|system|particles|delete",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_remove_system, 2,
    true
};
static const MethodRegistration reg_particle_remove_system(desc_particle_remove_system);

static const MethodParam params_particle_set_active_system[] = {
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_set_active_system = {
    "particle.set_active_system", "particle",
    "Move the particle panel's selection focus, which is the default target of every particle call",
    "Selection only: every system keeps simulating regardless of which is active. Prefer passing system_id to each call over relying on this.",
    "write", "SceneWrite", false, "any",
    "particle|set|active|system|particles|select|editor",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_set_active_system, 2,
    true
};
static const MethodRegistration reg_particle_set_active_system(desc_particle_set_active_system);

static const MethodParam params_particle_set_appearance[] = {
    {"blend", "string", false, "", nullptr, nullptr, "string", false},
    {"color_ramp", "any", false, "", nullptr, nullptr, nullptr, false},
    {"emission_curve", "any", false, "", nullptr, nullptr, nullptr, false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
    {"opacity_curve", "any", false, "", nullptr, nullptr, nullptr, false},
    {"profile_id", "float", false, "", nullptr, nullptr, "number", false},
    {"size_curve", "any", false, "", nullptr, nullptr, nullptr, false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_set_appearance = {
    "particle.set_appearance", "particle",
    "Update fields of an appearance profile, keeping what you do not send",
    "A curve you send replaces that whole curve. Every emitter referencing the profile changes look. Only an opacity_curve change clears the simulation frame cache (the particle -> gas deposit is weighted by opacity); colour, size, emission and blend are read at draw time.",
    "write", "SceneWrite", false, "any",
    "particle|set|appearance|particles|profile|configure|look",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_set_appearance, 9,
    true
};
static const MethodRegistration reg_particle_set_appearance(desc_particle_set_appearance);

static const MethodParam params_particle_set_collision[] = {
    {"event_capacity", "int", false, "", "65536", nullptr, "number", false},
    {"record_events", "bool", false, "", "false", nullptr, "bool", false},
    {"response", "string", false, "", "", nullptr, "string", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_set_collision = {
    "particle.set_collision", "particle",
    "Set a particle system's contact behaviour: response bounce|die, record contact events, event capacity",
    "Die removes the particle at the contact (a paint droplet becomes paint). Same on the CPU reference and on the device-resident GPU path, which now resolves plane / sphere / capsule / AABB / OBB / cooked mesh-SDF colliders and the system ground plane; convex and mesh-BVH colliders keep the system on the CPU (gpu_status says which).",
    "write", "SceneWrite", false, "any",
    "particle|set|collision|contact|response|die|bounce|events|paint|gpu",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_set_collision, 5,
    true
};
static const MethodRegistration reg_particle_set_collision(desc_particle_set_collision);

static const MethodParam params_particle_set_emitter[] = {
    {"emitter", "string", true, "", nullptr, nullptr, "string", false},
    {"angular_jitter", "float", false, "", nullptr, nullptr, "number", false},
    {"angular_velocity", "float", false, "", nullptr, nullptr, "number", false},
    {"appearance_profile_id", "float", false, "", nullptr, nullptr, "number", false},
    {"burst_count", "float", false, "", nullptr, nullptr, "number", false},
    {"direction", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"emitter_uid", "float", false, "", nullptr, nullptr, "number", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"grid_density_deposit", "float", false, "", nullptr, nullptr, "number", false},
    {"grid_fuel_deposit", "float", false, "", nullptr, nullptr, "number", false},
    {"grid_temperature_deposit", "float", false, "", nullptr, nullptr, "number", false},
    {"inherit_velocity", "float", false, "", nullptr, nullptr, "number", false},
    {"lifetime_seconds", "float", false, "", nullptr, nullptr, "number", false},
    {"local_offset", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"mass", "float", false, "", nullptr, nullptr, "number", false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
    {"override_grid_deposit", "bool", false, "", nullptr, nullptr, "bool", false},
    {"parent_object", "string", false, "", nullptr, nullptr, "string", false},
    {"point", "vec3", false, "", nullptr, nullptr, nullptr, false},
    {"rate_per_second", "float", false, "", nullptr, nullptr, "number", false},
    {"seed", "float", false, "", nullptr, nullptr, "number", false},
    {"size_jitter", "float", false, "", nullptr, nullptr, "number", false},
    {"source_mode", "string", false, "", nullptr, nullptr, "string", false},
    {"source_name", "string", false, "", nullptr, nullptr, "string", false},
    {"spawn_mode", "string", false, "", nullptr, nullptr, "string", false},
    {"speed", "float", false, "", nullptr, nullptr, "number", false},
    {"spread", "float", false, "", nullptr, nullptr, "number", false},
    {"surface_offset", "float", false, "", nullptr, nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
    {"velocity_space", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_particle_set_emitter = {
    "particle.set_emitter", "particle",
    "Update fields of a particle emitter, keeping what you do not send",
    "appearance_profile_id must name a profile of the same system (particle.list_appearances). The legacy start/end appearance keys are refused: edit the profile with particle.set_appearance.",
    "write", "SceneWrite", false, "any",
    "particle|set|emitter|particles|configure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_set_emitter, 31,
    true
};
static const MethodRegistration reg_particle_set_emitter(desc_particle_set_emitter);

static const MethodParam params_particle_set_physics[] = {
    {"buoyancy", "float", false, "", nullptr, nullptr, "number", false},
    {"cohesion", "float", false, "", nullptr, nullptr, "number", false},
    {"execution_policy", "string", false, "", nullptr, nullptr, "string", false},
    {"gravity_scale", "float", false, "", nullptr, nullptr, "number", false},
    {"grid_density_deposit", "float", false, "", nullptr, nullptr, "number", false},
    {"grid_deposit_fade_with_age", "bool", false, "", nullptr, nullptr, "bool", false},
    {"grid_fuel_deposit", "float", false, "", nullptr, nullptr, "number", false},
    {"grid_temperature_deposit", "float", false, "", nullptr, nullptr, "number", false},
    {"inherit_atmosphere", "bool", false, "", nullptr, nullptr, "bool", false},
    {"max_neighbors_per_particle", "int", false, "", nullptr, nullptr, "number", false},
    {"mode", "string", false, "", nullptr, nullptr, "string", false},
    {"particle_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"pressure_stiffness", "float", false, "", nullptr, nullptr, "number", false},
    {"quality", "string", false, "", nullptr, nullptr, "string", false},
    {"rest_density", "float", false, "", nullptr, nullptr, "number", false},
    {"self_collision_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"solver_iterations", "int", false, "", nullptr, nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
    {"viscosity", "float", false, "", nullptr, nullptr, "number", false},
    {"vorticity", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_particle_set_physics = {
    "particle.set_physics", "particle",
    "Set the particle solver: mode, quality, execution policy (auto|gpu_required|cpu), rest density, viscosity, cohesion, self-collision and grid deposit rates",
    nullptr,
    "write", "SceneWrite", false, "any",
    "particle|set|physics|particles|solver|configure|sph",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_set_physics, 21,
    true
};
static const MethodRegistration reg_particle_set_physics(desc_particle_set_physics);

static const MethodParam params_particle_set_render[] = {
    {"base_color", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"emission_strength", "float", false, "", nullptr, nullptr, "number", false},
    {"emissive", "bool", false, "", nullptr, nullptr, "bool", false},
    {"emitter_only", "bool", false, "", nullptr, nullptr, "bool", false},
    {"inherit_color_from_emitter", "bool", false, "", nullptr, nullptr, "bool", false},
    {"mesh_sources", "any", false, "", nullptr, nullptr, nullptr, false},
    {"render_in_raytrace", "bool", false, "", nullptr, nullptr, "bool", false},
    {"roughness", "float", false, "", nullptr, nullptr, "number", false},
    {"shape", "string", false, "", nullptr, nullptr, "string", false},
    {"size_multiplier", "float", false, "", nullptr, nullptr, "number", false},
    {"sphere_subdivisions", "float", false, "", nullptr, nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_set_render = {
    "particle.set_render", "particle",
    "Set how a system's particles are drawn: shape (sphere|cube|tetra|quad|scene_meshes), size, emission/roughness look and the weighted mesh_sources list",
    "Target a system with system_id (stable id from particle.list_systems) or system (panel index or name); neither = the ACTIVE system, i.e. the particle panel's selection. An explicit reference that does not resolve fails; it never falls back to the active system. mesh_sources replaces the whole list ([{node_name, weight}]) and refuses a node that is not a flat mesh in the scene. emitter_only=true hides the carrier particles entirely. Raster billboards (2026-11-18): every billboard is the flat soft sprite. A lit-bead path for shape sphere + emissive false (up to 8 scene lights per particle, GGX at roughness) exists but is OFF (PARTICLE_LIT_DROPS 0 in shaders/include/particle_appearance_lut.glsl): it read as distinct spheres. The balloon paint demo still sets drop roughness 0.12 (RT material), particle balloons 0.3.",
    "write", "SceneWrite", false, "any",
    "particle|set|render|particles|debris|material|configure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_set_render, 13,
    true
};
static const MethodRegistration reg_particle_set_render(desc_particle_set_render);

static const MethodParam params_particle_set_system[] = {
    {"name", "string", false, "", nullptr, nullptr, "string", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
    {"visible", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_particle_set_system = {
    "particle.set_system", "particle",
    "Rename a particle system or set its visible flag",
    "Target a system with system_id (stable id from particle.list_systems) or system (panel index or name); neither = the ACTIVE system, i.e. the particle panel's selection. An explicit reference that does not resolve fails; it never falls back to the active system. Duplicate names are refused. enabled is read-only: the runtime simulates only while enabled AND visible, and the panel edits visible. blend_mode moved to appearance profiles (particle.set_appearance blend) and is refused here.",
    "write", "SceneWrite", false, "any",
    "particle|set|system|particles|configure|rename",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_set_system, 4,
    true
};
static const MethodRegistration reg_particle_set_system(desc_particle_set_system);

static const MethodParam params_particle_set_system_emitter_only[] = {
    {"system", "string", true, "", nullptr, nullptr, "string", false},
    {"emitter_only", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_particle_set_system_emitter_only = {
    "particle.set_system_emitter_only", "particle",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "particle|set|system|emitter|only",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_set_system_emitter_only, 2,
    false
};
static const MethodRegistration reg_particle_set_system_emitter_only(desc_particle_set_system_emitter_only);

static const MethodParam params_particle_spawn[] = {
    {"position", "vec3", true, "", nullptr, nullptr, "vec3", false},
    {"lifetime_seconds", "float", false, "", "5.0", nullptr, "number", false},
    {"mass", "float", false, "", "1.0", nullptr, "number", false},
    {"size", "float", false, "", "0.05", nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
    {"velocity", "vec3", false, "", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_particle_spawn = {
    "particle.spawn", "particle",
    "Spawn one particle with an explicit position, velocity, size, mass and lifetime",
    nullptr,
    "write", "SceneWrite", false, "any",
    "particle|spawn|particles|manual|inject",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_spawn, 7,
    true
};
static const MethodRegistration reg_particle_spawn(desc_particle_spawn);

static const MethodParam params_particle_stats[] = {
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_stats = {
    "particle.stats", "particle",
    "Report live particle counts, per-stage timings, whether the step ran device-resident or on the CPU and why, where position/velocity live, and every host snapshot of device state",
    "Read gpu_status first: 'gpu_resident' is the only value meaning the device ran the step (spawn scatter, age/kill, forces, integration); host_consumer_* names the stage that keeps the system on the CPU (colliders, self collision, grid domains) and gpu_required refuses the step with that reason. A healthy resident step uploads slot records only: step_download_bytes stays 0 unless a consumer asked for host state during the previous step, in which case the download rides the step (snapshot_mirrored_steps). snapshot_* are CUMULATIVE -- diff two reads; snapshot_sync_count counts consumers that paid their own synchronisation (state_sample, foreign_device, raytrace_instances, backend_switch, capacity_growth, ...). nonfinite_particles is only meaningful when nonfinite_measured is true. step_* count only the particle step's transfers; grid domains report theirs in fluid.step_stats / gas.step_stats. Values describe the LAST step: step once before reading, and do not read while the timeline is also stepping the same runtime.",
    "read", "Read", false, "counts; *_ms stage timers; execution_policy, compute_backend, gpu_status, device_resident, step_blocked; stage_backends {emit, forces, integrate, scene_collision, self_collision}; gpu_step_ms; residency (host|equal|device), resident_capacity, slot_records; step_* transfer bytes/calls/ms; snapshot_sync_count, snapshot_mirrored_steps, snapshot_download_bytes, snapshot_last_reason (cumulative); nonfinite_particles + nonfinite_measured",
    "particle|stats|particles|measure|performance|verify|backend|transfer|residency",
    "particle.step|particle.set_physics|particle.get_state_sample|fluid.step_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_particle_stats, 2,
    true
};
static const MethodRegistration reg_particle_stats(desc_particle_stats);

static const MethodParam params_particle_step[] = {
    {"dt", "float", false, "", "0.0166667", nullptr, "number", false},
    {"system", "string", false, "", "", nullptr, "string", false},
    {"system_id", "int", false, "", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_particle_step = {
    "particle.step", "particle",
    "Advance the particle solver by one timestep",
    nullptr,
    "write", "SceneWrite", false, "any",
    "particle|step|particles|advance",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_particle_step, 3,
    true
};
static const MethodRegistration reg_particle_step(desc_particle_step);

static const MethodParam params_perf_get[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_perf_get = {
    "perf.get", "perf",
    "Read one timing section by name",
    "Returns found:false when the section has never been recorded. It never answers with zeros: a zeroed timing reads as 'measured, and it was free', which turns a missing measurement into a false one. 'rss_measured' false means the working-set fields are absence rather than zero - per-frame sections (loop.*) skip the working-set query so the instrument does not distort the section it measures. See perf.list for the loop.* section map and for why loop.throttle_sleep must be read before any frame-rate conclusion.",
    "read", "Read", false, "PerfSection",
    "perf|get|performance|timing|profile|measure",
    "perf.list",
    nullptr, nullptr, nullptr, nullptr,
    params_perf_get, 1,
    true
};
static const MethodRegistration reg_perf_get(desc_perf_get);

static const MethodDescriptor desc_perf_get_gpu_memory = {
    "perf.get_gpu_memory", "perf",
    "VRAM by device (render / dedicated viewport) and purpose, BLAS compaction savings, and the driver's process-wide usage.",
    "'vram_usage_bytes' is the driver's VK_EXT_memory_budget number for the WHOLE PROCESS; with a dedicated viewport VkDevice and a render VkDevice on one card it cannot say which is full - that is what 'devices' is for. Each device lists its own allocations by category (geometry, accel_struct, scratch, texture, render_target, other) in device-local and host-visible bytes. 'untracked_bytes' = usage minus the sum of tracked device-local bytes: CUDA/OptiX, simulation compute, the exposure meter and driver overhead live there, and a large value means the bytes are NOT in a VulkanDevice allocation. 'vram_measured' false means the zeros are not a reading. 'tracked' false on a device means it is not Vulkan (OptiX/CPU) and has no categories. 'compaction.bytes_before/bytes_after' cover only the BLAS that were compacted; 'skipped_skinned' counts skinned BLAS, which are rebuilt in place and therefore left at build size (refit-only ALLOW_UPDATE BLAS ARE compacted; their MODE_UPDATE reuses the recorded build flags), and 'failures' counts BLAS kept at build size because the copy could not be made. Read it in Solid, then in Rendered after a frame: the viewport device should lose its accel_struct bytes while Rendered is shown (see rayfusion.scene_as 'yielded').",
    "read", "Read", false, "any",
    "perf|get|gpu|memory|vulkan",
    "rayfusion.scene_as|perf.set_blas_compaction",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_perf_get_gpu_memory(desc_perf_get_gpu_memory);

static const MethodParam params_perf_gpu_kernel_timings[] = {
    {"reset", "bool", false, "", "false", nullptr, "bool", false},
    {"wet_paint_fallback", "bool", false, "", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_perf_gpu_kernel_timings = {
    "perf.gpu_kernel_timings", "perf",
    "Device time per compute kernel, measured by GPU timestamp queries",
    "wet_paint_fallback=true selects the independent Vulkan paint context when present. The default selects the scene simulation context. The CPU stage timers in gas.step_stats measure ENQUEUE time once the solver stages stop calling synchronize, so their per-stage rows are not comparable with each other; the work simply lands in whichever later row does synchronize. These numbers come from timestamps the device writes around each dispatch, so they stay true wherever the submission boundary falls. Off by default: enable with perf.set_gpu_kernel_timing, step the frames you want, then read with reset=true. Do not read in the same batch as the stepping that feeds it. supported=false means the compute queue has no timestamp support at all - that is absence, not a measured zero.",
    "read", "Read", false, "supported/enabled flags, total_ms and a descending kernel table (kernel, ms, calls). sim_particle_spawn, sim_particle_ballistic, sim_particle_collide and paint_wet include samples_ms when measured, limited to the first 8192 dispatches per reset.",
    "perf|gpu|kernel|timings|timing|profile|simulation|compute|read",
    "perf.set_gpu_kernel_timing|perf.get_gpu_memory|gas.step_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_perf_gpu_kernel_timings, 2,
    true
};
static const MethodRegistration reg_perf_gpu_kernel_timings(desc_perf_gpu_kernel_timings);

static const MethodDescriptor desc_perf_list = {
    "perf.list", "perf",
    "List every recorded build/render timing section, newest write first",
    "Sections are named by the code that performs the work. BUILD sections: terrain.graph.evaluate/.height/.aux_outputs/.finalize_mesh, terrain.mesh_fill/.create/.update/.publish_fields, terrain.splat_resize, Renderer::rebuildBVH(...), Renderer::rebuildBackendGeometry(GPU), accel.vulkan_solid.raster_geometry. PER-FRAME sections (added 2026-09-03), all prefixed loop.: loop.frame is the whole main-loop iteration and the others are its parts - loop.events (SDL event pump), loop.ui_draw (building every ImGui panel), loop.viewport_render (the backend's renderProgressive; loop.viewport_render_cpu for the legacy CPU path), loop.display_post (original_surface to display surface), loop.imgui_render (building draw lists), loop.present (SDL_RenderClear/Copy/RenderPresent - a vsync wait, if any, lands HERE, so a large value must be read as 'work OR waiting'), loop.throttle_sleep and loop.frame_tail (deferred geometry/BLAS/TLAS rebuilds and the rest of the iteration). WHY THIS EXISTS: before it, only the backend frame and two display copies were timed. Measured on a 695k-triangle interior at 1680x945, the backend frame was 1.2 ms while the loop period was 17.8-26 ms - about 95% of the frame was in code no instrument looked at, so a 142 ms frame could not be decomposed at all. READ loop.throttle_sleep BEFORE CONCLUDING ANYTHING: the main loop deliberately sleeps 16 ms (tier1) or 48 ms (tier2) when the app is not in tier0, and tier0 requires camera_moved, which is set ONLY from mouse/keyboard. An IPC-driven session therefore never reaches tier0, so every frame rate a script measures includes that sleep and is NOT the engine's throughput. Use max_ms to catch the rare slow frame - the mean dissolves it - and call perf.reset first to open a clean window. Each section carries last/total/max ms and a call count. 'rss_measured' says whether the working-set fields mean anything: the loop.* sections set it false because a per-frame scope must not pay for two GetProcessMemoryInfo calls, and their last_rss_delta_mb/rss_after_mb are ABSENCE, not a measurement of zero.",
    "read", "Read", false, "PerfSection[]",
    "perf|list|performance|timing|profile|measure|slow|memory",
    "perf.get|perf.reset|perf.set_logging",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_perf_list(desc_perf_list);

static const MethodDescriptor desc_perf_reset = {
    "perf.reset", "perf",
    "Clear the timing counters before a measured run",
    "Write ordering (seq) stays monotonic across a reset, so a section recorded after it cannot be confused with a stale one. Changes no scene, render or file state - which is why it carries the read capability. Call it before a measured run: max_ms never decays, so one scene-load frame keeps dominating the table until it is cleared.",
    "read", "Read", false, "any",
    "perf|reset|performance|timing|profile",
    "perf.list|perf.get",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_perf_reset(desc_perf_reset);

static const MethodParam params_perf_set_blas_compaction[] = {
    {"enabled", "bool", true, "true compacts static BLAS built from now on; false keeps build-size allocations.", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_perf_set_blas_compaction = {
    "perf.set_blas_compaction", "perf",
    "Process-wide BLAS compaction switch; applies to acceleration structures built afterwards.",
    "Compaction copies each static BLAS into an allocation sized to what the build used; PREFER_FAST_TRACE builds are allocated for the worst case. Traversal and the image are unchanged, the cost is one extra copy submit per few BLAS at build time. The switch survives a backend recreate. It does NOT touch existing structures: switch, then force a rebuild (re-enter Rendered after a geometry change, or reopen the project) and compare perf.get_gpu_memory accel_struct bytes. Kept as a switch so a driver problem in the copy path can be ruled out without a rebuild of the app.",
    "render", "Render", false, "any",
    "perf|set|blas|compaction|memory|vulkan",
    "perf.get_gpu_memory",
    nullptr, nullptr, nullptr, nullptr,
    params_perf_set_blas_compaction, 1,
    true
};
static const MethodRegistration reg_perf_set_blas_compaction(desc_perf_set_blas_compaction);

static const MethodParam params_perf_set_gpu_kernel_timing[] = {
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
    {"wet_paint_fallback", "bool", false, "", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_perf_set_gpu_kernel_timing = {
    "perf.set_gpu_kernel_timing", "perf",
    "Turn GPU timestamp instrumentation of the simulation compute backend on or off",
    "wet_paint_fallback=true selects the independent Vulkan paint context when present. The default selects the scene simulation context. Writes a timestamp pair around every compute dispatch and reads the query pool back after each submission, so it is a diagnostic rather than a permanent tax. Fails when the compute queue reports no timestamp support. Toggling closes the open command buffer first so the query pool and its label list cannot fall out of step.",
    "read", "Read", false, "ok",
    "perf|set|gpu|kernel|timing|profile|simulation|compute|toggle",
    "perf.gpu_kernel_timings|perf.get_gpu_memory",
    nullptr, nullptr, nullptr, nullptr,
    params_perf_set_gpu_kernel_timing, 2,
    true
};
static const MethodRegistration reg_perf_set_gpu_kernel_timing(desc_perf_set_gpu_kernel_timing);

static const MethodParam params_perf_set_logging[] = {
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_perf_set_logging = {
    "perf.set_logging", "perf",
    "Also mirror completed timing sections into the Scene Log",
    "Off by default. The registry is the readable surface - script and IPC callers cannot read the Scene Log, which is exactly why the previous profiler produced no usable numbers.",
    "read", "Read", false, "any",
    "perf|set|logging|performance|timing|profile|log",
    "perf.list",
    nullptr, nullptr, nullptr, nullptr,
    params_perf_set_logging, 1,
    true
};
static const MethodRegistration reg_perf_set_logging(desc_perf_set_logging);

static const MethodParam params_physics_add_body[] = {
    {"object", "string", true, "Object name", nullptr, nullptr, "string", false},
    {"kind", "string", false, "Body family, e.g. rigid", "rigid", nullptr, "string", false},
    {"motion_type", "string", false, "dynamic, kinematic or static", "dynamic", nullptr, "string", false},
    {"mass", "float", false, "Mass in kilograms", "1.0", nullptr, "number", false},
    {"shape", "string", false, "Collision shape, e.g. box, sphere, mesh", "box", nullptr, "string", false},
};
static const MethodDescriptor desc_physics_add_body = {
    "physics.add_body", "physics",
    "Give an object a rigid-body with a mass, motion type and collision shape",
    nullptr,
    "write", "SceneWrite", false, "any",
    "physics|add|body|simulation|rigid|collision|gravity|mass",
    "physics.set_gravity|physics.get_body|physics.step",
    nullptr, nullptr, nullptr, nullptr,
    params_physics_add_body, 5,
    true
};
static const MethodRegistration reg_physics_add_body(desc_physics_add_body);

static const MethodParam params_physics_apply_fracture_impulse[] = {
    {"group", "string", true, "", nullptr, nullptr, "string", true},
    {"direction", "any", false, "", nullptr, nullptr, "number[]", false},
    {"impulse", "float", false, "", "1.0", nullptr, "number", false},
    {"point", "any", false, "", nullptr, nullptr, "number[]", false},
};
static const MethodDescriptor desc_physics_apply_fracture_impulse = {
    "physics.apply_fracture_impulse", "physics",
    "Apply an impulse at a point on a fracture group and report whether it broke",
    nullptr,
    "write", "SceneWrite", false, "any",
    "physics|apply|fracture|impulse|destruction|impact|blast",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_physics_apply_fracture_impulse, 4,
    true
};
static const MethodRegistration reg_physics_apply_fracture_impulse(desc_physics_apply_fracture_impulse);

static const MethodParam params_physics_break_fracture_group[] = {
    {"group", "string", true, "", nullptr, nullptr, "string", true},
    {"strength", "float", false, "", "6.0", nullptr, "number", false},
};
static const MethodDescriptor desc_physics_break_fracture_group = {
    "physics.break_fracture_group", "physics",
    "Break a fracture group apart immediately with a given strength",
    nullptr,
    "write", "SceneWrite", false, "any",
    "physics|break|fracture|group|destruction|collapse",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_physics_break_fracture_group, 2,
    true
};
static const MethodRegistration reg_physics_break_fracture_group(desc_physics_break_fracture_group);

static const MethodParam params_physics_collider_proxy_delete[] = {
    {"proxy_id", "int", true, "", nullptr, nullptr, "number", false},
    {"set_id", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_physics_collider_proxy_delete = {
    "physics.collider.proxy.delete", "physics",
    "Delete one primitive from a kinematic proxy set",
    nullptr,
    "write", "SceneWrite", false, "any",
    "physics|collider|proxy|delete|rig|kinematic",
    "physics.collider.proxy.set|physics.collider.proxy_set.get",
    nullptr, nullptr, nullptr, nullptr,
    params_physics_collider_proxy_delete, 2,
    true
};
static const MethodRegistration reg_physics_collider_proxy_delete(desc_physics_collider_proxy_delete);

static const MethodParam params_physics_collider_proxy_set[] = {
    {"set_id", "int", true, "", nullptr, nullptr, "number", false},
    {"bone", "string", false, "", nullptr, nullptr, "string", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"half_extents", "any", false, "", nullptr, nullptr, nullptr, false},
    {"half_length", "float", false, "", nullptr, nullptr, "number", false},
    {"local_axis", "any", false, "", nullptr, nullptr, nullptr, false},
    {"local_position", "any", false, "", nullptr, nullptr, nullptr, false},
    {"local_rotation", "any", false, "", nullptr, nullptr, nullptr, false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
    {"proxy_id", "int", false, "", nullptr, nullptr, "number", false},
    {"radius", "float", false, "", nullptr, nullptr, "number", false},
    {"shape", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_physics_collider_proxy_set = {
    "physics.collider.proxy.set", "physics",
    "Create or patch one bone-local primitive proxy",
    "Omit proxy_id to create; provide it to patch. Shapes are sphere, capsule and box. Coordinates and dimensions are in bone-local scene units.",
    "write", "SceneWrite", false, "any",
    "physics|collider|proxy|set|rig|kinematic|configure",
    "physics.collider.proxy.delete|physics.collider.proxy_set.sample",
    nullptr, nullptr, nullptr, nullptr,
    params_physics_collider_proxy_set, 12,
    true
};
static const MethodRegistration reg_physics_collider_proxy_set(desc_physics_collider_proxy_set);

static const MethodParam params_physics_collider_proxy_set_auto_fit[] = {
    {"set_id", "int", true, "", nullptr, nullptr, "number", false},
    {"include_detail_bones", "bool", false, "", nullptr, nullptr, "bool", false},
    {"maximum_proxies", "float", false, "", nullptr, nullptr, "number", false},
    {"maximum_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"minimum_bone_length", "float", false, "", nullptr, nullptr, "number", false},
    {"minimum_radius", "float", false, "", nullptr, nullptr, "number", false},
    {"radius_fraction", "float", false, "", nullptr, nullptr, "number", false},
    {"replace_existing", "bool", false, "", nullptr, nullptr, "bool", false},
    {"weighted_bones_only", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_physics_collider_proxy_set_auto_fit = {
    "physics.collider.proxy_set.auto_fit", "physics",
    "Generate capsule, sphere and foot-box proxies from a character skeleton",
    "Auto-fit writes ordinary editable proxies. It is not a second runtime representation. Weighted body bones are used by default; finger, eye, skirt, twist and end/detail bones require include_detail_bones=true. Body bones are ordered before details so maximum_proxies cannot silently remove a foot while keeping fingers. Foot and toe boxes are measured from the rest-pose skinned vertices each joint dominates (weight >= 0.5), so they cover heel, sole and toes instead of centring on the ankle pivot; a joint that dominates no vertex keeps the joint-only fallback box. Verify with physics.collider.proxy_set.solver_stamps (stamped_cells per foot).",
    "write", "SceneWrite", false, "any",
    "physics|collider|proxy|set|auto|fit|rig|kinematic|autofit",
    "physics.collider.proxy.set|physics.collider.proxy_set.sample|physics.collider.proxy_set.solver_stamps",
    nullptr, nullptr, nullptr, nullptr,
    params_physics_collider_proxy_set_auto_fit, 9,
    true
};
static const MethodRegistration reg_physics_collider_proxy_set_auto_fit(desc_physics_collider_proxy_set_auto_fit);

static const MethodParam params_physics_collider_proxy_set_create[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"target_character", "string", true, "", nullptr, nullptr, "string", false},
    {"consumer_mask", "float", false, "", nullptr, nullptr, "number", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"friction", "float", false, "", nullptr, nullptr, "number", false},
    {"restitution", "float", false, "", nullptr, nullptr, "number", false},
    {"target_node_id", "string", false, "", nullptr, nullptr, "string", false},
    {"thickness", "float", false, "", nullptr, nullptr, "number", false},
    {"viewport_visible", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_physics_collider_proxy_set_create = {
    "physics.collider.proxy_set.create", "physics",
    "Create a solver-neutral kinematic proxy set bound to a rig character",
    "Creates an empty set. Add proxies explicitly or call auto_fit. K0 resolves target_character by name; target_node_id is reserved and rejected until K1 stable scene identity support. The same authored producer is intended for fluid, gas, granular and particle consumers.",
    "write", "SceneWrite", false, "any",
    "physics|collider|proxy|set|create|rig|kinematic",
    "physics.collider.proxy_set.auto_fit|physics.collider.proxy.set",
    nullptr, nullptr, nullptr, nullptr,
    params_physics_collider_proxy_set_create, 9,
    true
};
static const MethodRegistration reg_physics_collider_proxy_set_create(desc_physics_collider_proxy_set_create);

static const MethodParam params_physics_collider_proxy_set_delete[] = {
    {"set_id", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_physics_collider_proxy_set_delete = {
    "physics.collider.proxy_set.delete", "physics",
    "Delete a kinematic proxy set",
    nullptr,
    "write", "SceneWrite", false, "any",
    "physics|collider|proxy|set|delete|rig|kinematic",
    "physics.collider.proxy_set.list|physics.collider.proxy_set.create",
    nullptr, nullptr, nullptr, nullptr,
    params_physics_collider_proxy_set_delete, 1,
    true
};
static const MethodRegistration reg_physics_collider_proxy_set_delete(desc_physics_collider_proxy_set_delete);

static const MethodParam params_physics_collider_proxy_set_get[] = {
    {"set_id", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_physics_collider_proxy_set_get = {
    "physics.collider.proxy_set.get", "physics",
    "Read one bone-attached kinematic collider proxy set",
    nullptr,
    "read", "Read", false, "any",
    "physics|collider|proxy|set|get|rig|kinematic|read",
    "physics.collider.proxy_set.list|physics.collider.proxy_set.sample",
    nullptr, nullptr, nullptr, nullptr,
    params_physics_collider_proxy_set_get, 1,
    true
};
static const MethodRegistration reg_physics_collider_proxy_set_get(desc_physics_collider_proxy_set_get);

static const MethodDescriptor desc_physics_collider_proxy_set_list = {
    "physics.collider.proxy_set.list", "physics",
    "List bone-attached kinematic collider proxy sets",
    nullptr,
    "read", "Read", false, "Proxy sets with stable ids, target character, consumer mask, contact material and authored proxies",
    "physics|collider|proxy|set|list|rig|kinematic",
    "physics.collider.proxy_set.get|physics.collider.proxy_set.create",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_physics_collider_proxy_set_list(desc_physics_collider_proxy_set_list);

static const MethodParam params_physics_collider_proxy_set_sample[] = {
    {"set_id", "int", true, "", nullptr, nullptr, "number", false},
    {"dt", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_physics_collider_proxy_set_sample = {
    "physics.collider.proxy_set.sample", "physics",
    "Inspect resolved world transforms and linear/angular velocities for every proxy",
    "Read-only instrumentation: sampling uses a registry snapshot and cannot advance the solver's authoritative motion history. Unresolved bones are reported by reason and never emitted at the origin. The velocity is relative to the solver's motion history at READ time, not the velocity the solver stamped; use physics.collider.proxy_set.solver_stamps for that.",
    "read", "Read", false, "any",
    "physics|collider|proxy|set|sample|rig|kinematic|measure|read",
    "physics.collider.proxy_set.get|physics.collider.proxy_set.auto_fit|physics.collider.proxy_set.solver_stamps",
    nullptr, nullptr, nullptr, nullptr,
    params_physics_collider_proxy_set_sample, 2,
    true
};
static const MethodRegistration reg_physics_collider_proxy_set_sample(desc_physics_collider_proxy_set_sample);

static const MethodParam params_physics_collider_proxy_set_set[] = {
    {"set_id", "int", true, "", nullptr, nullptr, "number", false},
    {"consumer_mask", "float", false, "", nullptr, nullptr, "number", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"friction", "float", false, "", nullptr, nullptr, "number", false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
    {"restitution", "float", false, "", nullptr, nullptr, "number", false},
    {"target_character", "string", false, "", nullptr, nullptr, "string", false},
    {"target_node_id", "string", false, "", nullptr, nullptr, "string", false},
    {"thickness", "float", false, "", nullptr, nullptr, "number", false},
    {"viewport_visible", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_physics_collider_proxy_set_set = {
    "physics.collider.proxy_set.set", "physics",
    "Patch a kinematic proxy set and its shared contact/consumer settings",
    nullptr,
    "write", "SceneWrite", false, "any",
    "physics|collider|proxy|set|set|rig|kinematic|configure",
    "physics.collider.proxy_set.get|physics.collider.proxy.set",
    nullptr, nullptr, nullptr, nullptr,
    params_physics_collider_proxy_set_set, 10,
    true
};
static const MethodRegistration reg_physics_collider_proxy_set_set(desc_physics_collider_proxy_set_set);

static const MethodDescriptor desc_physics_collider_proxy_set_solver_stamps = {
    "physics.collider.proxy_set.solver_stamps", "physics",
    "Read what the solver actually stamped per kinematic proxy and grid domain in its last grid step",
    "Measured inside the step, not re-sampled: stamped_cells counts grid cells whose centre fell inside the proxy, and the velocities are the ones written into solid_vel. A resolved proxy that stamped nothing is still listed with stamped_cells=0, which is the signal for an under-resolved or out-of-domain proxy. The log is replaced every grid step; poll a perf counter such as sim.fluid.voxelize_colliders to know a step has run.",
    "read", "Read", false, "Per particle system: system_id, system_name, steps (0 = never stepped) and stamps[] with domain, consumer_mask, frame, set_id, proxy_id, proxy_name, stamped_cells, linear_velocity, angular_velocity, velocity_valid",
    "physics|collider|proxy|set|solver|stamps|rig|kinematic|fluid|measure|read",
    "physics.collider.proxy_set.sample|physics.collider.proxy_set.auto_fit|fluid.get",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_physics_collider_proxy_set_solver_stamps(desc_physics_collider_proxy_set_solver_stamps);

static const MethodParam params_physics_fracture_cluster_groups[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_physics_fracture_cluster_groups = {
    "physics.fracture_cluster_groups", "physics",
    "List or build the cluster groups of a fractured object",
    nullptr,
    "write", "SceneWrite", false, "any",
    "physics|fracture|cluster|groups|destruction|group",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_physics_fracture_cluster_groups, 1,
    true
};
static const MethodRegistration reg_physics_fracture_cluster_groups(desc_physics_fracture_cluster_groups);

static const MethodParam params_physics_fracture_object[] = {
    {"object", "string", true, "Object to shatter", nullptr, nullptr, "string", true},
    {"site_count", "int", false, "Number of Voronoi sites, i.e. shards", "15", nullptr, "number", false},
    {"pattern", "int", false, "Fracture site distribution pattern", "0", nullptr, "number", false},
    {"cluster_count", "int", false, "Number of shard clusters to form", "4", nullptr, "number", false},
    {"exact_surface", "bool", false, "Clip shards against the exact surface rather than an approximation", "true", nullptr, "bool", false},
    {"preview_gap", "float", false, "Visual gap between shards in metres, for preview only", "0.02", nullptr, "number", false},
    {"seed", "any", false, "Random seed for reproducible shard layouts", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_physics_fracture_object = {
    "physics.fracture_object", "physics",
    "Shatter an object into Voronoi shards and return the shard objects",
    "site_count sets how many shards; exact_surface clips shards against the real surface instead of approximating it. The shards are ordinary objects afterwards - group them with physics.make_fracture_group so they hold together until something breaks them.",
    "write", "SceneWrite", false, "any",
    "physics|fracture|object|destruction|shatter|break|voronoi|shards|debris",
    "physics.make_fracture_group|physics.fracture_cluster_groups|physics.unfracture_object",
    nullptr, nullptr, nullptr, nullptr,
    params_physics_fracture_object, 7,
    true
};
static const MethodRegistration reg_physics_fracture_object(desc_physics_fracture_object);

static const MethodParam params_physics_get_body[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_physics_get_body = {
    "physics.get_body", "physics",
    "Return a rigid body's mass, damping, friction, restitution and motion type",
    nullptr,
    "read", "Read", false, "any",
    "physics|get|body|simulation|rigid",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_physics_get_body, 1,
    true
};
static const MethodRegistration reg_physics_get_body(desc_physics_get_body);

static const MethodParam params_physics_get_fracture_group[] = {
    {"group", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_physics_get_fracture_group = {
    "physics.get_fracture_group", "physics",
    "Report a fracture group's mass, integrity and break thresholds",
    nullptr,
    "read", "Read", false, "any",
    "physics|get|fracture|group|destruction|measure|verify",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_physics_get_fracture_group, 1,
    true
};
static const MethodRegistration reg_physics_get_fracture_group(desc_physics_get_fracture_group);

static const MethodParam params_physics_make_fracture_group[] = {
    {"group", "string", true, "", nullptr, nullptr, "string", true},
    {"break_velocity", "float", false, "", "5.0", nullptr, "number", false},
    {"integrity_exponent", "float", false, "", "1.5", nullptr, "number", false},
    {"integrity_weakening", "bool", false, "", "true", nullptr, "bool", false},
    {"minimum_threshold_scale", "float", false, "", "0.15", nullptr, "number", false},
    {"shard_objects", "any", false, "", nullptr, nullptr, "string[]", false},
    {"source_object", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_physics_make_fracture_group = {
    "physics.make_fracture_group", "physics",
    "Bond shards into a fracture group that holds together until the break threshold is exceeded",
    "break_velocity is a velocity threshold, not an impulse - the group's mass is taken into account when the threshold is evaluated.",
    "write", "SceneWrite", false, "any",
    "physics|make|fracture|group|destruction|bond|threshold|collapse",
    "physics.fracture_object|physics.break_fracture_group|physics.apply_fracture_impulse",
    nullptr, nullptr, nullptr, nullptr,
    params_physics_make_fracture_group, 7,
    true
};
static const MethodRegistration reg_physics_make_fracture_group(desc_physics_make_fracture_group);

static const MethodParam params_physics_remove_body[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_physics_remove_body = {
    "physics.remove_body", "physics",
    "Remove an object's rigid body",
    nullptr,
    "write", "SceneWrite", false, "any",
    "physics|remove|body|simulation|rigid",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_physics_remove_body, 1,
    true
};
static const MethodRegistration reg_physics_remove_body(desc_physics_remove_body);

static const MethodDescriptor desc_physics_reset = {
    "physics.reset", "physics",
    "Reset the rigid-body simulation to its initial state",
    nullptr,
    "write", "SceneWrite", false, "any",
    "physics|reset|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_physics_reset(desc_physics_reset);

static const MethodParam params_physics_set_gravity[] = {
    {"gravity", "vec3", true, "", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_physics_set_gravity = {
    "physics.set_gravity", "physics",
    "Set the world gravity vector in metres per second squared",
    nullptr,
    "write", "SceneWrite", false, "any",
    "physics|set|gravity|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_physics_set_gravity, 1,
    true
};
static const MethodRegistration reg_physics_set_gravity(desc_physics_set_gravity);

static const MethodParam params_physics_step[] = {
    {"dt", "float", false, "", "0.0166667", nullptr, "number", false},
};
static const MethodDescriptor desc_physics_step = {
    "physics.step", "physics",
    "Advance the physics solver by dt and move the playhead with it",
    "Advances the solver AND the timeline playhead, and claims the timeline until the user scrubs, plays or stops. It used to advance only the solver: the playhead stayed put, the frame loop found a rigid state that disagreed with the displayed frame, and it reset the runtime to the rest pose - erasing every scripted step while this call returned success. Check sim.control_state around a measurement to learn whether the claim was taken back.",
    "write", "SceneWrite", false, "any",
    "physics|step|simulation|advance",
    nullptr,
    nullptr, "scene.get_world_transform", "sim.control_state", nullptr,
    params_physics_step, 1,
    true
};
static const MethodRegistration reg_physics_step(desc_physics_step);

static const MethodParam params_physics_unfracture_object[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_physics_unfracture_object = {
    "physics.unfracture_object", "physics",
    "Restore a fractured object back to its unbroken form",
    nullptr,
    "write", "SceneWrite", false, "any",
    "physics|unfracture|object|destruction|undo|restore",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_physics_unfracture_object, 1,
    true
};
static const MethodRegistration reg_physics_unfracture_object(desc_physics_unfracture_object);

static const MethodDescriptor desc_player_display = {
    "player.display", "player",
    "Report the Player's display surface and a one-second frame timing window",
    "Player only (Studio returns an error). frame: fps, frame_ms_avg/max, loop_hz, renders_per_s and per-stage averages (advance = simulation/runtime, render = GPU frame incl. readback into the CPU surface, upload = SDL texture upload, present = HUD + present). render is the actual target (selected render_base x render_scale). resolutions lists supported [width,height] pairs for the current monitor; recommended_resolution is Full HD when supported, otherwise desktop size. Window resize/fullscreen only scale presentation and preserve the selected render resolution.",
    "render", "Render", false, "any",
    "player|display|fps|frame|timing|window|fullscreen|resolution|debug",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_player_display(desc_player_display);

static const MethodParam params_player_operator[] = {
    {"operation", "string", false, "Operation name; defaults to status", "status", nullptr, "string", false},
    {"config", "object", false, "Operation-specific settings object", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_player_operator = {
    "player.operator", "player",
    "Control the Player operator console services: library, cameras and player appearance",
    "Player only; UI and Python rt.player.operator use this same service. operation: status; console.open (config.page: games|settings|display|audio|camera|players)/console.close/console.status (the operator console; returns {open,page}; on Android it is shown only when opened this way); launcher.status/show/select/exit (launcher.exit quits the app via SDL_QUIT; Android kid launcher, the visible library/loading/pause screens as values: status returns {screen: playing|library|loading|pause, games, selected_index, project, muted, phase/progress/error while loading}; show config.screen library|pause|playing; select config.index starts opening that library card exactly like a tap; the Android Back button toggles playing and pause; other platforms fail); language.status/set (set config.locale to a code from language.status.available; persists operator locale, no gameplay changes); game.settings.status/apply/save/preset/restore/clear_paint/renew_balloons (gameplay settings, local per-project profiles, draft presets, restore schedules authored scene reload); library.refresh/add/remove/open (path for add/remove/open); camera.refresh/configure/preview/start/stop (configure rotation 0|90|180|270 = degrees clockwise that make the picture upright; calibration, preview and tracking use the upright size; a device or rotation change drops the calibration, a new mode with the same picture shape rescales the saved corners, another shape drops it; the preview is letterboxed into 640x360 with the aspect kept); calibration.save (v2, docs/dev/PLAYER_BODY_ROOM_MAPPING.md: config corners {back_left, back_right, front_right, front_left: [u,v] unmirrored camera pixels; front = floor edge nearest the camera}, room_size [width, depth] 0.2..30 m, optional camera_pitch_degrees/camera_roll_degrees -90..90; room X left->right, Z back(0)->front; refuses front-not-below-back, swapped left/right and non-convex corners; v1 files are not ready); calibration.placement (per current project: mode auto|manual, center [x,z] and yaw_degrees imply manual, step_scale 1..2 stretches foot positions only, reset true = auto/1; auto follows the scene camera home pose - room front edge faces it, centre where it looks on the floor; refused while the camera runs); status adds room_placement {mode, center, yaw_degrees, step_scale, mirror, saved, auto_source}, play_area {center, size, yaw_degrees} while tracking (null otherwise), calibration_summary {room_size, corners, coverage, camera_pitch_degrees, camera_roll_degrees}; camera mirror is ONE mirror for preview, positions and cutout; camera status while tracking has people, rejected and outside (beyond the calibrated floor + 0.5 m); display.configure/monitor; audio.configure; avatar.bind; appearance.camera; game.start/stop/reset. config is an object; unknown fields/operations fail. Library scans are asynchronous, deduplicated, depth <=6, <=50000 entries per root, <=4096 projects and <=16 roots. library.open schedules project.open outside the UI frame. Camera uses stable Windows MF symbolic device IDs and native modes, never silently switches devices. Preview is shared-memory only. Stop is asynchronous; settings cannot change while a camera worker runs. Tracking requires floor calibration and packaged model/runtime. Camera appearance uses existing video_card; avatar.bind requires character/person_id and a prepared mapping or saved profile. Avatar binding uses the existing external-pose solver. Operator settings are local to player_operator.json. Mutation failures from file I/O or existing services can leave partial results; errors are reported. This multi-operation endpoint requires Admin, SceneWrite, FilesRead and FilesWrite capabilities, including for status.",
    "write", "Admin|SceneWrite|FilesRead|FilesWrite", false, "any",
    "player|operator|console|library|camera|avatar|configuration",
    "player.display|player.set_display|input.body_poses|anim.external_poses",
    nullptr, nullptr, nullptr, nullptr,
    params_player_operator, 2,
    true
};
static const MethodRegistration reg_player_operator(desc_player_operator);

static const MethodParam params_player_set_display[] = {
    {"body_overlay", "bool", false, "", "false", nullptr, "bool", false},
    {"continuous", "bool", false, "", "false", nullptr, "bool", false},
    {"fullscreen", "bool", false, "", "false", nullptr, "bool", false},
    {"height", "int", false, "", "0", nullptr, "number", false},
    {"hud", "bool", false, "", "true", nullptr, "bool", false},
    {"pacing_hz", "float", false, "", "60.0", nullptr, "number", false},
    {"render_height", "int", false, "", "0", nullptr, "number", false},
    {"render_scale", "float", false, "", "1.0", nullptr, "number", false},
    {"render_width", "int", false, "", "0", nullptr, "number", false},
    {"video_card", "bool", false, "", "false", nullptr, "bool", false},
    {"width", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_player_set_display = {
    "player.set_display", "player",
    "Change the Player window, frame pacing or presentation overlays",
    "Player only. All keys optional and validated before any is applied: fullscreen (borderless desktop), width/height (windowed only, >= 320x240; presentation size only), render_width/render_height together select a supported pair from player.display resolutions (same as the F2 list), resetting scale to 1 unless explicitly supplied; render_scale 0.25..1 of the selected render_base, pacing_hz 0 = uncapped or 10..1000, continuous (render every iteration for measurement), hud, body_overlay (show received body skeletons), video_card (show the local masked video stream in the Player presentation). Both overlays default to false. Returns the new display status.",
    "render", "Render", false, "any",
    "player|set|display|fullscreen|resolution|scale|pacing|vsync|fps|hud|overlay|skeleton|video",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_player_set_display, 11,
    true
};
static const MethodRegistration reg_player_set_display(desc_player_set_display);

static const MethodParam params_post_configure_exposure[] = {
    {"settings", "object", true, "Exposure patch: mode, ev, min_ev, max_ev, low_percent, high_percent, key, speed_up, speed_down, center_weight, locked, locked_ev", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_post_configure_exposure = {
    "post.configure_exposure", "post",
    "Atomically configure manual, physical-camera or GPU-histogram exposure",
    "UI and Python call the same service. Mode is manual|physical|auto_histogram. EV in [-24,24]; min_ev <= max_ev. 0 <= low_percent < high_percent <= 100. key in [0.001,1], speed_up/down in (0,20] per second, center_weight in [0,1]. Non-finite values and unknown fields fail without mutation. locked=true captures current applied EV unless locked_ev is supplied. Final render freezes adaptation and rejects edits. No accumulation reset.",
    "write", "SceneWrite", false, "object",
    "post|configure|exposure|histogram",
    nullptr,
    nullptr, nullptr, "post.get_exposure", "display",
    params_post_configure_exposure, 1,
    true
};
static const MethodRegistration reg_post_configure_exposure(desc_post_configure_exposure);

static const MethodDescriptor desc_post_get = {
    "post.get", "post",
    "Read the post-processing settings: exposure, gamma, tone mapping, saturation, vignette and stylize",
    nullptr,
    "read", "Read", false, "any",
    "post|get|grade|look",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_post_get(desc_post_get);

static const MethodDescriptor desc_post_get_exposure = {
    "post.get_exposure", "post",
    "Read exposure settings, applied EV and HDR histogram",
    "Relative scene-linear luminance, not photometric EV100. GPU meters use a deterministic 128x128 sample grid and 256 weighted log2 bins. Raster preview shares the last resolved EV; it does not provide an HDR meter. meter_valid and meter_source report available data.",
    "read", "Read", false, "object",
    "post|get|exposure|histogram",
    "post.configure_exposure|post.reset_exposure",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_post_get_exposure(desc_post_get_exposure);

static const MethodDescriptor desc_post_reset_exposure = {
    "post.reset_exposure", "post",
    "Reset exposure histogram and adaptation history",
    "Invalidates in-flight measurements by generation. Does not change settings or the explicit locked EV. Rejected while a final render is active.",
    "write", "SceneWrite", false, "object",
    "post|reset|exposure",
    nullptr,
    nullptr, nullptr, "post.get_exposure", "display",
    nullptr, 0,
    true
};
static const MethodRegistration reg_post_reset_exposure(desc_post_reset_exposure);

static const MethodParam params_post_set_color_temperature[] = {
    {"color_temperature", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_post_set_color_temperature = {
    "post.set_color_temperature", "post",
    "Set scene-linear Bradford white balance",
    "Finite [4000,25000] Kelvin, daylight-locus source white adapted to D65. 6500 K is exactly neutral. Applied before the view transform. Higher Kelvin warms.",
    "write", "SceneWrite", false, "any",
    "post|set|color|temperature|whitebalance",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_post_set_color_temperature, 1,
    true
};
static const MethodRegistration reg_post_set_color_temperature(desc_post_set_color_temperature);

static const MethodParam params_post_set_exposure[] = {
    {"exposure", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_post_set_exposure = {
    "post.set_exposure", "post",
    "Set post-process exposure",
    "Linear gain in [0,65504]. Multiplies the EV/physical/auto exposure selected by post.configure_exposure. Does not reset sample accumulation.",
    "write", "SceneWrite", false, "any",
    "post|set|exposure|brightness|grade",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_post_set_exposure, 1,
    true
};
static const MethodRegistration reg_post_set_exposure(desc_post_set_exposure);

static const MethodParam params_post_set_gamma[] = {
    {"gamma", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_post_set_gamma = {
    "post.set_gamma", "post",
    "Set post-process gamma",
    nullptr,
    "write", "SceneWrite", false, "any",
    "post|set|gamma|grade",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_post_set_gamma, 1,
    true
};
static const MethodRegistration reg_post_set_gamma(desc_post_set_gamma);

static const MethodParam params_post_set_saturation[] = {
    {"saturation", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_post_set_saturation = {
    "post.set_saturation", "post",
    "Set post-process saturation",
    nullptr,
    "write", "SceneWrite", false, "any",
    "post|set|saturation|grade|colour",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_post_set_saturation, 1,
    true
};
static const MethodRegistration reg_post_set_saturation(desc_post_set_saturation);

static const MethodParam params_post_set_stylize_enabled[] = {
    {"stylize_enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_post_set_stylize_enabled = {
    "post.set_stylize_enabled", "post",
    "Enable or disable the stylize pass",
    nullptr,
    "write", "SceneWrite", false, "any",
    "post|set|stylize|enabled|look|npr",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_post_set_stylize_enabled, 1,
    true
};
static const MethodRegistration reg_post_set_stylize_enabled(desc_post_set_stylize_enabled);

static const MethodParam params_post_set_stylize_strength[] = {
    {"stylize_strength", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_post_set_stylize_strength = {
    "post.set_stylize_strength", "post",
    "Set stylize pass strength",
    nullptr,
    "write", "SceneWrite", false, "any",
    "post|set|stylize|strength|look|npr",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_post_set_stylize_strength, 1,
    true
};
static const MethodRegistration reg_post_set_stylize_strength(desc_post_set_stylize_strength);

static const MethodParam params_post_set_tone_mapping[] = {
    {"tone_mapping", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_post_set_tone_mapping = {
    "post.set_tone_mapping", "post",
    "Select AgX, ACES Fitted, Uncharted, Hejl Filmic, Linear or Reinhard",
    "Shared CPU/CUDA/GLSL scene-linear Rec.709 implementation. ACES is a fitted approximation, not a full ACES/OCIO output transform. None/linear clips without tone mapping. Old AGX/ACES looks are intentionally replaced.",
    "write", "SceneWrite", false, "any",
    "post|set|tone|mapping|tonemap|color",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_post_set_tone_mapping, 1,
    true
};
static const MethodRegistration reg_post_set_tone_mapping(desc_post_set_tone_mapping);

static const MethodParam params_post_set_vignette_enabled[] = {
    {"vignette_enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_post_set_vignette_enabled = {
    "post.set_vignette_enabled", "post",
    "Enable or disable the vignette",
    nullptr,
    "write", "SceneWrite", false, "any",
    "post|set|vignette|enabled|look",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_post_set_vignette_enabled, 1,
    true
};
static const MethodRegistration reg_post_set_vignette_enabled(desc_post_set_vignette_enabled);

static const MethodParam params_post_set_vignette_strength[] = {
    {"vignette_strength", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_post_set_vignette_strength = {
    "post.set_vignette_strength", "post",
    "Set vignette strength",
    nullptr,
    "write", "SceneWrite", false, "any",
    "post|set|vignette|strength|look",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_post_set_vignette_strength, 1,
    true
};
static const MethodRegistration reg_post_set_vignette_strength(desc_post_set_vignette_strength);

static const MethodParam params_prefab_instantiate[] = {
    {"id", "string", false, "", nullptr, nullptr, nullptr, false},
    {"prefab", "object", false, "", nullptr, nullptr, nullptr, false},
    {"prefab_yaml", "string", false, "", nullptr, nullptr, nullptr, false},
    {"arguments", "object", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_prefab_instantiate = {
    "prefab.instantiate", "prefab",
    "Expand and apply a WorldBlueprint mesh prefab by library ID or inline document",
    "Studio authoring. Supply exactly one of id, prefab or prefab_yaml (YAML-subset string). ID identifies an asset in the Studio prefab library (<id>.rtprefab.json or <id>.rtprefab.yaml; both existing is refused as ambiguous). Exact objects of the form {\"$param\": \"name\"} resolve to scalar overrides or defaults. Validation precedes scene mutation.",
    "write", "SceneWrite", false, "any",
    "prefab|instantiate",
    "prefab.list|blueprint.apply|undo|redo",
    nullptr, nullptr, nullptr, nullptr,
    params_prefab_instantiate, 4,
    true
};
static const MethodRegistration reg_prefab_instantiate(desc_prefab_instantiate);

static const MethodDescriptor desc_prefab_list = {
    "prefab.list", "prefab",
    "List bundled Studio prefab IDs",
    "Returns an object containing sorted IDs from the executable-side prefab directory, covering both <id>.rtprefab.json and <id>.rtprefab.yaml files.",
    "read", "Read", false, "any",
    "prefab|list",
    "prefab.instantiate",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_prefab_list(desc_prefab_list);

static const MethodParam params_project_autosave_now[] = {
    {"reason", "string", false, "Tag recorded in last_reason so a later status read says what triggered the write. Defaults to 'manual'.", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_project_autosave_now = {
    "project.autosave_now", "project",
    "Force-writes the session autosave now, ignoring the interval and the modified flag.",
    "Writes the session autosave immediately, ignoring both the interval and the modified flag. Reports the FULL autosave status back, not just success, because the useful question after a failure is 'why did it not write' and the answer is in those fields. Autosave was a lie until 2026-09-16: the preference (auto_save_enabled, default true), the restore path (StartupMode::RestoreAutosave) and the Hub's 'Recover the last autosaved scene session' button all existed and NOTHING EVER WROTE THE FILE, so the recovery offered was of a file that could not exist. The writer also has to protect project identity: ProjectManager::saveProject sets current_file_path, renames an Untitled project after the file, and adds the path to the recent list -- correct for a user save, catastrophic for an autosave, because the user's next Ctrl+S would go to autosave.rtp instead of their project. Since 2026-09-25 the writer calls ProjectManager::saveProjectCopy, which never touches path, name, recent list, is_modified or texture save-dirty flags (swapping them back afterwards stopped being safe once interval writes moved to a background thread: a Ctrl+S mid-write would have saved into autosave.rtp). This forced call writes on the calling thread; interval writes run in the background and are skipped while the timeline plays. The same writer is called on VK_ERROR_DEVICE_LOST before the viewport backend is torn down.",
    "write", "FilesWrite", false, "any",
    "project|autosave|now",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_project_autosave_now, 1,
    true
};
static const MethodRegistration reg_project_autosave_now(desc_project_autosave_now);

static const MethodParam params_project_autosave_set[] = {
    {"enabled", "bool", false, "Turn interval autosave on or off.", nullptr, nullptr, "bool", false},
    {"interval_sec", "float", false, "Seconds between interval writes, 30..86400.", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_project_autosave_set = {
    "project.autosave_set", "project",
    "Set the persisted autosave preference: enabled and/or interval_sec.",
    "Same preference as File > Project Save Options > Autosave and the Template Hub. Unset fields are left alone; interval_sec outside [30, 86400] is rejected, not clamped, and nothing is written when any field is invalid. Returns the full autosave status after the change.",
    "write", "FilesWrite", false, "any",
    "project|autosave|set",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_project_autosave_set, 2,
    true
};
static const MethodRegistration reg_project_autosave_set(desc_project_autosave_set);

static const MethodDescriptor desc_project_autosave_status = {
    "project.autosave_status", "project",
    "Reads the autosave instrument without writing.",
    "Reads the autosave instrument without writing. Read write_count FIRST: if it is 0 while the app has been open longer than interval_sec, autosave is not running at all. Then read skipped_unmodified -- if THAT is growing while write_count stays 0, the broken thing is not autosave but the is_modified flag, which is why the two counters are separate rather than one 'healthy' boolean. seconds_until_next goes negative only between the due moment and the next tick. file_exists plus file_bytes describe the file on disk, so a status that claims success while file_bytes stays 0 means the write path is reporting an outcome it did not achieve. last_reason distinguishes an interval write from the forced one taken on VK_ERROR_DEVICE_LOST. writing=true means an interval write is running in the background right now (the HUD shows 'Autosaving...').",
    "write", "SceneWrite", false, "any",
    "project|autosave|status",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_project_autosave_status(desc_project_autosave_status);

static const MethodDescriptor desc_project_new = {
    "project.new", "project",
    "Start an empty project (File > New): clears the scene, history and UI state; Studio only",
    nullptr,
    "write", "SceneWrite", false, "any",
    "project|new|reset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_project_new(desc_project_new);

static const MethodParam params_project_open[] = {
    {"path", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_project_open = {
    "project.open", "project",
    "Open a project file, replacing the current scene",
    nullptr,
    "write", "FilesRead|SceneWrite", false, "any",
    "project|open|file|load",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_project_open, 1,
    true
};
static const MethodRegistration reg_project_open(desc_project_open);

static const MethodDescriptor desc_project_path = {
    "project.path", "project",
    "Return the current project file path",
    nullptr,
    "read", "Read", false, "any",
    "project|path|file",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_project_path(desc_project_path);

static const MethodParam params_project_save[] = {
    {"path", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_project_save = {
    "project.save", "project",
    "Save the project, optionally to a new path",
    nullptr,
    "write", "FilesWrite", false, "any",
    "project|save|file",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_project_save, 1,
    true
};
static const MethodRegistration reg_project_save(desc_project_save);

static const MethodDescriptor desc_rayfusion_bake_counters = {
    "rayfusion.bake_counters", "rayfusion",
    "Process-wide counters for the sky/IBL bake and RayFusion probe-field invalidations; a rate that tracks the frame counter is a per-frame rebake.",
    "Read two samples a few seconds apart and divide by elapsed frames (viewport.frame_telemetry): a counter that climbs once per frame is the bug, one that stays flat clears it. 'sky_captures' = world_sky_capture dispatches; 'ibl_regenerations' = irradiance+prefilter chain; 'probe_source_changes' = times the probe producer's source image really changed. 'probe_invalidations' counts whole-field drops (every probe re-measured, which reads as a flickering shadow while the field refills); the 'cause_*' counters say which input differed at each drop: sky (baked image), geometry (BLAS set), instances (placement of any instance - a moving body changes this every frame), bounce, producer_switch. A single cause tracking probe_invalidations one-to-one is the culprit. 'probe_soft_refreshes' counts instance-placement-only changes handled by refresh (packets kept, re-measured in place); 'probe_invalidations' now counts only HARD drops (sky, geometry set, bounce, producer) and should stay flat in a running Player. MEASURED 2026-11-19 in the Player before this fix: probe_invalidations 0.506/frame, every one cause_instances, valid 16/4000 - the field was blanked faster than its 16-probe budget refilled it. 'trace_deferred' counts traced batches that were refused (env radiance not ready, TLAS rebuilding) and released for retry; before 2026-11-19 those batches were filled with unoccluded sky and marked valid, leaving a permanently wrong patch of slots - a value that keeps climbing means the trace never becomes ready. 'last_traced' 1 means the traced producer was the one in use at the last service call. Available in the Player.",
    "read", "Read", false, "any",
    "rayfusion|bake|counters|probe|sky|ibl|flicker|status",
    "rayfusion.probe_field|rayfusion.scene_as|viewport.frame_telemetry",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rayfusion_bake_counters(desc_rayfusion_bake_counters);

static const MethodDescriptor desc_rayfusion_core_status = {
    "rayfusion.core_status", "rayfusion",
    "Report RayFusion probe control-plane availability and planned quality budgets",
    "Phase 0.1 only: renderer_available and gi_active are false until GPU tracing and raster composition are connected. planned_* values are budgets, not dispatched rays or measured performance. Reads the existing viewport quality preset; changes no settings.",
    "read", "Read", false, "RayFusionCoreInfo",
    "rayfusion|core|status|gi|probe|development",
    "rayfusion.validate_core|viewport.quality",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rayfusion_core_status(desc_rayfusion_core_status);

static const MethodDescriptor desc_rayfusion_probe_field = {
    "rayfusion.probe_field", "rayfusion",
    "RayFusion probe field as it actually reaches the GPU: grid, fill progress and which producer filled it.",
    "Step 1a. 'producer' is 'sky_bake' while the field is filled from the baked sky irradiance, which means the rendered image is meant to look IDENTICAL to the direct sky read - the counters, not the picture, are what show the pipe is live. 'uploaded' false with 'configured' true means the CPU field exists but no slot has reached the GPU, so shading still falls back to the global sky texture. 'valid' climbs toward 'total' over several frames because scheduling is budget-limited by 'budget_preset'. 'rejected' counts stale or duplicate tickets and should stay flat once the field is full; a climbing 'rejected' means results are arriving against a revision that has already been invalidated. Real indirect light needs probe rays, which need an acceleration structure in the raster viewport - until then this reports a working pipe, not GI. STEP 1b: 'producer' reports what actually ran - 'traced' (rays), 'sky_bake' (the step-1a bake), or 'none' - never the request; 'producer_traced_requested' is the request and 'producer_reason' explains any refusal. 'hit_fraction' is the share of probe rays that hit anything: if it stays 0.0 while geometry is clearly within range, the rays are not seeing the scene at all, and the result then looks EXACTLY like the sky-only producer - a correct-looking image that measures nothing. 'rejected_inside' counts probes born inside geometry; those publish with alpha 0 so the slot stops being re-traced while the shader falls back to the global read instead of going black. 'trace_ms' is the GPU dispatch plus readback for the last batch. Switch producers with rayfusion.set_probe_producer. STEP 1b-beta bounce keys: 'bounce_supported_materials' is the number of materials actually inside the single-diffuse-bounce subset, and it is the one to read first - 'bounce_unsupported_materials' alone cannot be checked against the scene, because a fully textured scene and a gate that rejects everything print the same number. When supported is 0 the bounce cannot change a single pixel and the image is identical to 1b-alpha, which is why 'bounce_reason' says so in words. 'bounce_rejected_textured', 'bounce_rejected_transparent', 'bounce_rejected_layered' and 'bounce_rejected_flagged' name the clause that rejected each material and overlap (a material can trip several), so they do not sum to the unsupported count. 'bounce_rejected_flag_bits' is the OR of the material flags that tripped the flag clause: its low bits are packed texture-channel selectors rather than material features, so a material that looks plain in the material panel can still be rejected here, and this field is what names the bit. STEP 1b-beta TEXTURE slice: 'bounce_shaded_hits' is the acceptance number and the only one measured on the GPU rather than counted off the CPU table -- how many probe rays actually landed on a material this slice could shade, during the last dispatch. 'bounce_hits' greater than zero with 'bounce_shaded_hits' at zero means every ray met an occluder and the published field is byte-identical to the bounce being off; the material counts cannot report that, because they describe what the slice COULD shade, not what it DID. 'bounce_alpha_tested' and 'bounce_alpha_occluded' measure the alpha cutout: shadow and primary rays no longer carry the opaque flag, so a masked leaf or curtain lets light through instead of shadowing like a solid sheet, and the candidate loop that costs is reported rather than assumed. Albedo, emission, opacity, metallic and specular textures are read at the bounce hit through the SAME bindless array and the same packed-channel policy the RT closest-hit uses, with the same UV transform; roughness, normal and height maps are deliberately not read (a diffuse lobe never reads roughness, and a probe texel is a hemisphere average, below the frequency of a normal map). transmission_tex, scalar opacity below 1 and transmission above 0 still fall outside the slice. PER-FRAME CPU COST: 'bounce_prepare_ms' is how long the hit/material/light tables took to rebuild on the CPU. The emissive triangle scan behind it is now gated on an INPUT signature (geometry + instances + materials): measured 2026-09-15 it was 8.89 ms of a 9.21 ms total, every frame, in a scene with zero emissive triangles. 'bounce_emissive_cached' distinguishes 'the cache hit' from 'the scan never ran', which a bare 0.00 ms cannot. Read it beside rayfusion.scene_as 'signature_ms' (the AS change gate, also per frame): together they are what RayFusion spends before a single ray is cast. Measured 2026-09-08 in a foliage scene, the table build re-hashed each mesh's whole material-ID stream once per PLACEMENT, so the cost was multiplied by the instance count and one core sat at 100% while the GPU idled -- on a 16-thread machine that reads as '6% CPU', which is why the number has to be here rather than inferred from task-manager totals. WHY A HIT WAS NOT SHADED: 'bounce_shaded_hits' at zero is true but useless on its own, because five different exits produce the same zero. The named counters split it, and bounce_skipped_disabled + bounce_rejected_unresolved + bounce_rejected_unsupported_hit + bounce_rejected_degenerate + bounce_shaded_hits must equal bounce_hits -- if they do not, there is an unnamed exit left. 'bounce_backface_shaded' is NOT part of that sum: it is a SUBSET of the shaded hits, not an exit. RENAMED 2026-09-15 from 'bounce_skipped_backface' because the behaviour changed, not just the label: the front-face gate was REMOVED. Measured in a closed interior, 681 of 806 hits (84.5%) were back faces and every one of them returned black, so enabling the bounce cost CPU and changed almost nothing. The RT reference never rejected them (closesthit.rchit flips the normal on a back face) and rfBounceRadiance already flipped the normal toward the incoming ray, so the gate was discarding hits the shading function could handle correctly. A high value here now just means the scene is an interior, not that anything is wrong. 'bounce_rejected_unresolved' means the hit instance/index/material address could not be resolved at all -- a table problem, not a material one, and the CPU material counts cannot see it. 'bounce_rejected_unsupported_hit' is the per-RAY twin of the CPU-side material counts: it says the material the ray actually landed on is outside the slice, which is a different question from how many materials in the scene are.",
    "read", "Read", false, "any",
    "rayfusion|probe|field|gi|grid|status|development",
    "rayfusion.core_status|rayfusion.validate_core|viewport.preview_lighting",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rayfusion_probe_field(desc_rayfusion_probe_field);

static const MethodDescriptor desc_rayfusion_reflections = {
    "rayfusion.reflections", "rayfusion",
    "Read per-pixel specular reflection settings and the last measured dispatch",
    "This pass REPLACES the environment radiance lookup rather than adding a metal-only term: the fragment shader writes the split-sum weight (F0*brdf.x + brdf.y) into a G-buffer and the compute pass adds weight * (traced - env(R)). Two consequences that decide how to read these numbers. A ray that MISSES changes nothing at all -- the subtracted term is the same lookup, so the difference is exactly zero and there is no seam between traced and untraced regions by construction. And if the pass never runs, the image is identical to reflections being off, so 'ready' false is never a dark image. Because the weight is a Fresnel term, this is NOT metal-only: varnished wood, painted floor, ceramic and plastic inherit it through the same multiplier, and the gate is on the LOBE (roughness_gate plus weight_gate) -- a metallic>x gate would have excluded exactly those surfaces. 'shaded_hits' is the acceptance number and the only one measured on the GPU: 'rays' above zero with 'shaded_hits' at zero means every ray was rejected and the image is byte-identical to the pass being off, which 'gated_pixels' can never report because it only counts how many pixels WANTED a reflection. 'sky_misses' equal to 'rays' also means the image did not change, but for the opposite reason: there is nothing in the scene to reflect. Counters lag ONE FRAME -- they are zeroed in the frame command buffer, filled by the GPU and read by the CPU next frame, so a test that writes a setting and measures immediately sees the PREVIOUS batch. One bounce only: no mirror inside a mirror, and the hit surface contributes diffuse, emission and one direct light, not its own specular. Clearcoat is a second lobe and stays on the environment lookup.",
    "read", "Read", false, "object",
    "rayfusion|reflections|raster|lighting|specular|reflection|same-frame",
    "rayfusion.set_reflections|rayfusion.screen_gi|viewport.frame_timings",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rayfusion_reflections(desc_rayfusion_reflections);

static const MethodDescriptor desc_rayfusion_scene_as = {
    "rayfusion.scene_as", "rayfusion",
    "Acceleration structure residency in the raster viewport: BLAS/instance counts, bytes and build cost.",
    "Step 2. 'hardware_rt' false means this GPU or driver declined ray tracing, so every ray-based RayFusion step is blocked here and the UI disables them with this reason - 'cannot' and 'has not built yet' are different states and must not be shown the same way. 'as_bytes' is the memory the viewport keeps resident whether or not a ray is traced this frame; that residency, not the tracing, is the cost that has to be budgeted. REBUILD GATE: 'geometry_signature' (the mesh set) and 'instance_signature' (placements) are what trigger work, NOT 'built_geometry_generation' - that global counter is reported for reference only, because scene.delete removes an object from the drawn image without bumping it, and a generation-gated structure kept a DELETED object with no error. A change in the geometry signature rebuilds every BLAS; a change in only the instance signature refreshes the TLAS alone and increments 'tlas_only_refreshes'. 'signature_ms' is what the gate itself costs each frame. 'builds' rising while only the camera moves is a bug. 'instances_skipped' above zero means the instance cap was hit, so part of the raster image is NOT in the traced scene - probe rays read those directions as empty. 'meshes_skipped' counts meshes with no device address or too few vertices. Scatter impostor proxies are excluded on purpose: tracing a camera-facing billboard would put it into the world the rays see. A raster instance whose mesh is gone is skipped rather than traced against a stale BLAS. DELETE IS A HIDE, NOT AN ERASE: scene.delete sets the raster instance mask to 0 and leaves both the mesh and the instance resident so undo is instant, which is why the global geometry generation does not move. Those instances are counted in 'instances_hidden' and are excluded from the TLAS, so 'instance_count' FALLS on delete. 'blas_count' does NOT fall: BLAS residency mirrors raster residency (the hidden mesh still holds its vertex buffer), so it is a memory number, not a scene-content number. VRAM HANDOFF: while the viewport shows Rendered the dedicated viewport device releases this AS so the render backend (same GPU) gets the memory; 'yielded' is true then, 'yields' counts releases, and 'ready' false with that reason is the CORRECT state, not a failure. Returning to a raster mode lifts the gate and the AS rebuilds lazily. 'vram_usage_bytes'/'vram_budget_bytes' are the driver's device-local numbers for the WHOLE PROCESS (every VkDevice); 'vram_measured' false means VK_EXT_memory_budget is missing and the zeros are not a reading. Measure the handoff by reading this in Solid, switching to Rendered, waiting a frame, and reading again: usage must fall by about 'as_bytes'.",
    "read", "Read", false, "any",
    "rayfusion|scene|as|gi|acceleration|blas|tlas|memory|status",
    "rayfusion.probe_field|rayfusion.core_status",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rayfusion_scene_as(desc_rayfusion_scene_as);

static const MethodDescriptor desc_rayfusion_screen_gi = {
    "rayfusion.screen_gi", "rayfusion",
    "Read same-frame diffuse RTGI settings and last recorded dispatch",
    "Reports MEASUREMENT as well as settings: mean_sky_visibility, mean_gi_luminance and full_confidence_fraction, sampled from 1/64 of pixels and ONE FRAME BEHIND (read without stalling the GPU); measured=false means no measurement yet, never 'zero'. full_confidence_fraction is the discriminator: when it is high the consumer skips the ambient fallback entirely, so the sky-visibility term does NOT apply to those pixels and excess brightness lies in the GI radiance instead. GI owns no history buffer, but sample directions rotate with the TAA accumulation index (temporal_seed_rotation), so noise resolves while TAA converges and is frozen when TAA is off. ready means recorded, not GPU-completed. primary_ray_budget excludes secondary visibility rays. Experimental depth-derived geometric normals; requires RT shadows.",
    "read", "Read", false, "object",
    "rayfusion|screen|gi|raster|lighting|diffuse|same-frame",
    "rayfusion.set_screen_gi|viewport.frame_timings",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rayfusion_screen_gi(desc_rayfusion_screen_gi);

static const MethodParam params_rayfusion_set_probe_bounce[] = {
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rayfusion_set_probe_bounce = {
    "rayfusion.set_probe_bounce", "rayfusion",
    "Enable the bounded single diffuse bounce producer for RayFusion probes.",
    "Requires traced producer and ready hit/material tables. enabled must be a boolean; unknown keys are rejected. applied acknowledges the request, active reports the last published field. Read rayfusion.probe_field bounce_requested/ready/active/reason and unsupported material/light counts. Supports untextured opaque diffuse/emission, environment, point/directional lights only; unsupported hits remain opaque occluders. No volume, alpha, glass, area/spot or analytic sky-sun bounce. At most 192 rays per updated probe including secondary and shadow rays, within the existing quality ray ceiling. Developer switch is session-local. Disable for the 1b-alpha visibility comparison.",
    "render", "Render", false, "any",
    "rayfusion|set|probe|bounce",
    "rayfusion.probe_field|rayfusion.set_probe_producer",
    nullptr, nullptr, nullptr, nullptr,
    params_rayfusion_set_probe_bounce, 1,
    true
};
static const MethodRegistration reg_rayfusion_set_probe_bounce(desc_rayfusion_set_probe_bounce);

static const MethodParam params_rayfusion_set_probe_follow_camera[] = {
    {"enabled", "boolean", true, "Follow camera position with a cell dead band", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rayfusion_set_probe_follow_camera = {
    "rayfusion.set_probe_follow_camera", "rayfusion",
    "Scroll the fixed-budget probe window with camera translation",
    "Strict boolean enabled; session-local, default false. Rotation does not move the window. Existing world-cell values survive scrolling; only new cells are scheduled. Turning off freezes the current window. Does not perform scene fitting, density changes or relocation.",
    "render", "Render", false, "any",
    "rayfusion|set|probe|follow|camera",
    "rayfusion.probe_field",
    nullptr, nullptr, nullptr, nullptr,
    params_rayfusion_set_probe_follow_camera, 1,
    true
};
static const MethodRegistration reg_rayfusion_set_probe_follow_camera(desc_rayfusion_set_probe_follow_camera);

static const MethodParam params_rayfusion_set_probe_grid[] = {
    {"counts", "array", false, "Cells per axis [x,y,z], each 1..128; the product may not exceed max_slots", nullptr, nullptr, nullptr, false},
    {"spacing", "float", false, "World units per cell; probes sit at (cell + 0.5) * spacing", nullptr, nullptr, "number", false},
    {"minimum", "array", false, "Lowest cell index [x,y,z] in cells (integers); mutually exclusive with center", nullptr, nullptr, nullptr, false},
    {"center", "array", false, "World point [x,y,z] to place at the middle of the window; mutually exclusive with minimum", nullptr, nullptr, nullptr, false},
    {"auto_fit", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rayfusion_set_probe_grid = {
    "rayfusion.set_probe_grid", "rayfusion",
    "Move or reshape the RayFusion probe window, or hand placement back to auto-fit",
    "'auto_fit' (2026-09-15) is the DEFAULT and owns both shape and placement: the grid is sized to the traced scene bounds and re-fitted when they change. Send auto_fit=false, or any explicit 'counts'/'spacing'/'minimum'/'center', to take placement over -- an explicit grid alongside auto-fit would be accepted, live one frame and be silently rewritten, which reads as 'the request was forgotten' with no error anywhere. Read 'auto_fit_mode' back from rayfusion.probe_field: 'scene' means the whole traced scene fit the slot budget at usable density and follow-camera was turned off; 'camera_local' means it did not (measured 2026-09-15: hit_fraction 3.2%, mean_hit_distance 194 m -- the scene was far too large) so the entire budget is spent on a small volume around the camera instead. Partial edit: every key is optional and what you do not send keeps the value the field already has. The window was a BUILD CONSTANT until now (4x2x4 cells, spacing 3, nailed to the world origin), which is why every RayFusion image question so far has been confounded by coverage: in the measured room scene 6 of the 16 useful probes stood outdoors and hit_fraction read 0.105. A grid that needs a rebuild to change cannot be A/B'd against the thing it is blamed for. 'counts' is cells per axis (1..128 each) and their product may not exceed 'max_slots' from rayfusion.probe_field -- the texel buffer is allocated once for that ceiling so a grid change never reallocates a buffer an in-flight frame is reading. 'spacing' is world units per cell. Placement takes EITHER 'minimum' (the lowest cell index, integers, the same numbers probe_field reports) OR 'center' (world units, placed in the middle of the window and resolved against the FINAL spacing and counts) -- sending both is an error rather than a precedence rule. An explicit placement turns follow_camera OFF, because otherwise following would overwrite it on the next frame and the accepted request would appear to do nothing. Changing counts or spacing rebuilds the slot array and drops every measurement: the cells are different volumes of world, and carrying old packets across would keep a value measured for a different place. Moving only the placement scrolls, so world cells that stay inside the window keep their values and only newly exposed cells are rescheduled. Per-frame RAY cost does not scale with the grid -- it is bounded by the quality budget's probes-per-update -- but a larger window costs convergence time (more frames before valid reaches total) and a larger buffer copy per publish. The reply and rayfusion.probe_field report the APPLIED window, which is still the OLD one until the viewport produces a frame: toggle, move the camera, wait for traced_publishes to climb, THEN read. Scene fitting, density selection and relocating probes out of walls are not done here; this method is the lever those would eventually drive.",
    "render", "Render", false, "any",
    "rayfusion|set|probe|grid",
    "rayfusion.probe_field|rayfusion.set_probe_follow_camera|rayfusion.set_probe_producer",
    nullptr, nullptr, "rayfusion.probe_field", nullptr,
    params_rayfusion_set_probe_grid, 5,
    true
};
static const MethodRegistration reg_rayfusion_set_probe_grid(desc_rayfusion_set_probe_grid);

static const MethodParam params_rayfusion_set_probe_overlay[] = {
    {"enabled", "boolean", true, "Enable depth-tested raster probe markers", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rayfusion_set_probe_overlay = {
    "rayfusion.set_probe_overlay", "rayfusion",
    "Show depth-tested probe markers inside the raster viewport",
    "Strict boolean enabled; session-local, default false. UI/Python/IPC use one service. Applied means accepted, not GPU success. probe_field reports overlay_requested, overlay_ready, overlay_markers and overlay_reason. Markers use scene depth and stay below UI panels; unavailable in Rendered mode. No per-frame marker work while disabled. Missing shader reports reason.",
    "render", "Render", false, "any",
    "rayfusion|set|probe|overlay",
    "rayfusion.probe_field",
    nullptr, nullptr, nullptr, nullptr,
    params_rayfusion_set_probe_overlay, 1,
    true
};
static const MethodRegistration reg_rayfusion_set_probe_overlay(desc_rayfusion_set_probe_overlay);

static const MethodParam params_rayfusion_set_probe_producer[] = {
    {"traced", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rayfusion_set_probe_producer = {
    "rayfusion.set_probe_producer", "rayfusion",
    "Choose which producer fills the RayFusion probe field: traced rays (step 1b) or the sky bake (step 1a).",
    "This is an A/B MEASUREMENT lever on the live image, which is why it is Render and not Read. Step 1b swapped the probe PRODUCER while leaving the consumer (the ambient lookup in the fragment shader) untouched, so any visible difference is attributable to the producer alone - but that argument only holds if the old producer can still be selected on the same scene. Pass traced=false to get the step-1a sky bake back, traced=true for ray-traced visibility. The reply reports 'producer', which is what the field ACTUALLY runs afterwards, and it can differ from the request: with no hardware ray tracing, no built scene AS, or a missing rayfusion_probe_trace.spv, the request is refused and 'producer_reason' says why. Switching invalidates every probe on purpose - a half-swapped field would blend two producers and the comparison would measure the mixture. Read the result back with rayfusion.probe_field.",
    "render", "Render", false, "any",
    "rayfusion|set|probe|producer",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_rayfusion_set_probe_producer, 1,
    true
};
static const MethodRegistration reg_rayfusion_set_probe_producer(desc_rayfusion_set_probe_producer);

static const MethodParam params_rayfusion_set_reflections[] = {
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"follow_quality_preset", "bool", false, "", nullptr, nullptr, "bool", false},
    {"roughness_gate", "any", false, "", nullptr, nullptr, nullptr, false},
    {"samples", "any", false, "", nullptr, nullptr, nullptr, false},
    {"weight_gate", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_rayfusion_set_reflections = {
    "rayfusion.set_reflections", "rayfusion",
    "Replace per-pixel specular reflection settings",
    "Requires material viewport, scene lighting and a prefiltered environment -- the same gate the fragment shader uses to fill the weight, because the subtracted term is only valid on that path. Independent of RT shadows: the G-buffer comes from the main pass. Invalid settings reject atomically; unknown keys reject. samples is per PIXEL (1/2/4) and cost is linear in it. roughness_gate drops glossier pixels; weight_gate drops pixels whose split-sum weight is too small to see. Produce a viewport frame before reading rayfusion.reflections -- the counters describe the last dispatch, not this request.",
    "render", "Render", false, "object",
    "rayfusion|set|reflections|raster|lighting|specular|reflection",
    "rayfusion.reflections|viewport.frame_timings",
    nullptr, nullptr, "rayfusion.reflections", nullptr,
    params_rayfusion_set_reflections, 5,
    true
};
static const MethodRegistration reg_rayfusion_set_reflections(desc_rayfusion_set_reflections);

static const MethodParam params_rayfusion_set_screen_gi[] = {
    {"enabled", "bool", false, "Enable same-frame diffuse RTGI", nullptr, nullptr, "bool", false},
    {"samples", "any", false, "", nullptr, "['1', '2', '4']", nullptr, false},
    {"filter_radius", "any", false, "", nullptr, "['0', '1', '2']", nullptr, false},
    {"max_distance", "float", false, "Finite ray range in world units [0.1,10000]", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_rayfusion_set_screen_gi = {
    "rayfusion.set_screen_gi", "rayfusion",
    "Replace same-frame diffuse RTGI settings",
    "Runtime experiment. Requires material viewport, scene lighting and RT shadows. No GI-owned history buffer, but sample seeds rotate with the TAA accumulation index. Invalid settings reject atomically; unknown keys reject. Unsupported hit BSDFs use the established ambient fallback.",
    "render", "Render", false, "object",
    "rayfusion|set|screen|gi",
    "rayfusion.screen_gi|viewport.frame_timings",
    nullptr, nullptr, "rayfusion.screen_gi", "raster_frame",
    params_rayfusion_set_screen_gi, 4,
    true
};
static const MethodRegistration reg_rayfusion_set_screen_gi(desc_rayfusion_set_screen_gi);

static const MethodDescriptor desc_rayfusion_validate_core = {
    "rayfusion.validate_core", "rayfusion",
    "Run isolated native checks of the RayFusion probe cache and update scheduler",
    "Uses the real C++ core with local fixtures; checks world-cell reuse, ray budgets, stale scene/device/light/geometry completions, cross-field isolation, invalid packets and distance-moment visibility. Does not touch the scene or GPU. passed=true is not a rendered GI validation; gpu_tested remains false. Takes no parameters.",
    "read", "Read", false, "RayFusionCoreValidation",
    "rayfusion|validate|core|gi|probe|validation|qa",
    "rayfusion.core_status",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rayfusion_validate_core(desc_rayfusion_validate_core);

static const MethodDescriptor desc_redo = {
    "redo", "redo",
    "Redo the last undone scene command",
    nullptr,
    "write", "SceneWrite", false, "any",
    "redo|history",
    "undo|redo_description",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_redo(desc_redo);

static const MethodDescriptor desc_redo_description = {
    "redo_description", "redo_description",
    "Name of the command that redo would reapply",
    nullptr,
    "read", "Read", false, "any",
    "redo_description|redo|description|history",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_redo_description(desc_redo_description);

static const MethodDescriptor desc_render_cancel = {
    "render.cancel", "render",
    "Cancel the running single-frame render",
    nullptr,
    "render", "Render", false, "any",
    "render|cancel|abort",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_cancel(desc_render_cancel);

static const MethodDescriptor desc_render_cancel_sequence = {
    "render.cancel_sequence", "render",
    "Cancel the running sequence render",
    nullptr,
    "render", "Render", false, "any",
    "render|cancel|sequence|abort|animation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_cancel_sequence(desc_render_cancel_sequence);

static const MethodDescriptor desc_render_denoiser_stats = {
    "render.denoiser_stats", "render",
    "Viewport denoise cost since the last reset: calls per path, wall milliseconds and repeat/converged call counts",
    "Wall time of the whole viewport denoise block: frame fetch, OIDN, tonemap and copy into the display surface. The GPU (CUDA zero-copy) path ends in a synchronous D2H copy, so its wall time is its GPU cost; it is NOT included in render.gpu_timing_stats, which covers the camera RT dispatch only. mean_ms is null, not 0, when nothing was denoised. repeat_sample_calls counts denoises of a sample count already denoised at the same size, i.e. identical input; converged_calls counts calls after accumulation completed. Read them as a rate against calls before calling the denoiser expensive. Same block also feeds perf.get('loop.denoise'). skipped_by_schedule counts samples the schedule did not denoise; cache_presents is the subset that re-showed the last denoised image (the rest showed the raw frame, converged_only before completion).",
    "read", "Read", false, "any",
    "render|denoiser|stats|denoise|oidn|cost|timing|performance|read",
    "render.reset_denoiser_stats|render.gpu_timing_stats|perf.get",
    "render.reset_denoiser_stats", nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_denoiser_stats(desc_render_denoiser_stats);

static const MethodDescriptor desc_render_get_denoiser = {
    "render.get_denoiser", "render",
    "Read OIDN denoiser settings: viewport, final render and timeline switches, AOV mode, viewport model tier and blend",
    "mode fast = beauty only, quality = beauty + albedo + normal AOVs. quality is the VIEWPORT OIDN model tier; final renders always run high regardless. The panel edits the same RenderSettings fields.",
    "read", "Read", false, "any",
    "render|get|denoiser|denoise|oidn|settings|read",
    "render.set_denoiser|render.denoiser_stats",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_get_denoiser(desc_render_get_denoiser);

static const MethodDescriptor desc_render_get_motion_profile = {
    "render.get_motion_profile", "render",
    "Read the motion bounce profile and whether it is in use right now",
    "active is true while the camera pose changed within settle_ms and the profile is enabled. render.get_settings reports the authored budget and the effective_* budget separately.",
    "read", "Read", false, "any",
    "render|get|motion|profile|bounces|interactive|performance|read",
    "render.set_motion_profile|render.get_settings",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_get_motion_profile(desc_render_get_motion_profile);

static const MethodDescriptor desc_render_get_settings = {
    "render.get_settings", "render",
    "Read the path tracer bounce budget (authored and effective under the motion profile), the Russian roulette start and the active Debug Visualizer view",
    nullptr,
    "render", "Render", false, "any",
    "render|get|settings|bounces|budget|debug|visualizer",
    "render.set_settings|render.volume_stats",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_get_settings(desc_render_get_settings);

static const MethodDescriptor desc_render_gpu_timing_stats = {
    "render.gpu_timing_stats", "render",
    "Read available GPU timestamp results without waiting for pending queries",
    "Read-only explicit refresh; never vkDeviceWaitIdle, vkWaitForFences or QUERY_RESULT_WAIT_BIT. available=false means no initialized Vulkan render device. measured=false and null mean/max distinguish no results from zero cost. Each completed row includes zero-based progressive sample_index, width, height and GPU milliseconds. A capture ends recording at 64 dispatches; pending/failed report incomplete captures. sync_submit_host_wait_* is host wall time in existing synchronous submission fence waits only, not all async waits or GPU-exclusive time. Do not add it to gpu_ms. Timing excludes presentation and separate shader-component attribution. Camera, lighting, volume visibility and resolution should remain fixed for comparisons. async_slot_host_wait_* separately measures existing frame-slot waits; both host categories have measured/count flags and are not additive GPU stage times. capture_index records 0..63 order independently of progressive sample_index.",
    "read", "Read", false, "any",
    "render|gpu|timing|stats|diagnostics|performance|timestamp|read",
    "render.set_gpu_timing|viewport.status|render.volume_stats",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_gpu_timing_stats(desc_render_gpu_timing_stats);

static const MethodDescriptor desc_render_instance_stats = {
    "render.instance_stats", "render",
    "Report TLAS instance preparation per Vulkan backend role (instance count, last build/update path, CPU prepare ms) and the procedural sphere cloud's record count",
    "instance_count is what the last TLAS build/update saw, zero-scale pool slack included. The procedural sphere cloud is ONE TLAS instance; its primitives are sphere_records (pool capacity sphere_pool_capacity). The near grain mesh measurement (fluid.set_splat_geometry near_mesh_*) reads both: mesh grains add TLAS instances, sphere grains add sphere records. Previously visible only in the Volume Performance panel.",
    "render", "Render", false, "InstancePreparationInfo",
    "render|instance|stats|diagnostics|performance|backend|verify",
    "fluid.get|perf.list|render.volume_tables",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_instance_stats(desc_render_instance_stats);

static const MethodParam params_render_motion_stats[] = {
    {"sample", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_render_motion_stats = {
    "render.motion_stats", "render",
    "Motion AOV state per Vulkan device, and optionally one read-back summary of the RT or raster motion image",
    "Contract (RT raygen and raster TAA alike): xy = previous-frame pixel position minus this pixel's centre, in pixels, y down; z = reactive (1 volume primary, 0.5 mostly transmissive primary, 0 otherwise; always 0 on raster); w = 1 when the history was rejected (first frame, off-screen, material/normal/position mismatch). RT: every dispatch is a frame; previous instance transforms apply only to the first dispatch after a TLAS build (object_motion_dispatches counts those). RT skinned_motion_dispatches counts traces with available prior skinned positions. Raster motion is written by its temporal pass while viewport TAA is enabled (raster_reason says why not). sample='rt'|'raster' does one synchronous GPU readback of the full image (stalls a frame) and returns rejected_fraction, reactive_fraction, mean_dx/mean_dy and mean/max motion over accepted pixels; those keys are ABSENT, not zero, when nothing was read. Expected on a still camera: mean_motion_px ~0 and rejected_fraction ~0 once history_valid. The motion of a sample includes only what moved between the last two dispatches - after the camera stops it returns to 0 within one dispatch. B3: raster is active only in Material/RayFusion with TAA; other modes refuse stale raster samples. raster_objects_available reports the global instance previous-model path, including GPU culling compaction. Per-mesh fallback is camera-only. B2 live stationary RT rejection was about 4 percent at thin jittered geometry edges; a zero-rejection threshold is not an acceptance criterion.",
    "read", "Read", false, "any",
    "render|motion|stats|vectors|velocity|temporal|reprojection|disocclusion|history|read",
    "render.set_motion|render.set_settings|viewport.taa",
    nullptr, nullptr, "render.set_settings", nullptr,
    params_render_motion_stats, 1,
    true
};
static const MethodRegistration reg_render_motion_stats(desc_render_motion_stats);

static const MethodDescriptor desc_render_optix_accum_status = {
    "render.optix_accum_status", "render",
    "Counts how often the OptiX accumulation buffer was WIPED, independently of the sample counter.",
    "Answers 'the sample counter climbs but the image never accumulates'. The two numbers are deliberately independent because they can disagree, and that disagreement is the finding. OptixWrapper reallocates and zeroes the float4 accumulation buffer whenever accumulation_valid is false; the resolution-change branch sets exactly that, and it does NOT reset accumulated_samples. So if the render resolution alternates between two values across frames, the buffer is zeroed every frame while the counter keeps counting: progress is reported that the image does not have, and each pass is displayed alone because the kernel takes its prev_samples==0 branch. Read wipe_count against accumulated_samples: a healthy progressive render wipes ONCE per camera move, so wipe_count should stay near 1 while samples climb. If wipe_count tracks the frame count, the buffer is being destroyed every pass. There are THREE wipe routes and they are counted separately because they are different mechanisms and only one of them is visible in wipe_count: the resolution branch and the lazy realloc both free and re-zero the buffer (wipe_count, wipe_resolution), while the camera-change branch uses cudaMemsetAsync instead (wipe_camera). Counting only the realloc would have shown wipe_count=0 while the camera path re-zeroed every single frame -- an instrument going quiet read as proof of absence. Note also that the camera branch DOES reset accumulated_samples while the resolution branch does not, so a climbing sample counter alongside a non-accumulating image points away from camera_changed and toward the resolution branch. Then read wipe_resolution and the last_wipe_from / last_wipe_to pairs: if those two sizes keep swapping, the caller is handing OptiX a different resolution on alternating frames and that is the root, not the accumulation code. available=false simply means the OptiX backend is not active and is not an error.",
    "render", "Render", false, "any",
    "render|optix|accum|status",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_optix_accum_status(desc_render_optix_accum_status);

static const MethodParam params_render_probe[] = {
    {"x", "int", false, "Region origin in pixels", "0", nullptr, "number", false},
    {"y", "int", false, "Region origin in pixels", "0", nullptr, "number", false},
    {"width", "int", false, "Region width in pixels; 0 means to the right edge", "0", nullptr, "number", false},
    {"height", "int", false, "Region height in pixels; 0 means to the bottom edge", "0", nullptr, "number", false},
    {"threshold", "float", false, "Luminance at or below which a pixel counts as black", "0.001", nullptr, "number", false},
};
static const MethodDescriptor desc_render_probe = {
    "render.probe", "render",
    "Measure a region of the last viewport frame: mean/min/max luminance, black fraction, NaN fraction and a histogram",
    "This is the measurement an agent verifies its own work with. `available: false` means no frame was captured - it is not a dark scene. A non-zero nan_fraction means a shader produced invalid pixels.",
    "render", "Render", false, "ProbeInfo",
    "render|probe|measure|verify|luminance|black|nan|check",
    "viewport.capture|viewport.render_frames|viewport.status",
    nullptr, nullptr, nullptr, nullptr,
    params_render_probe, 5,
    true
};
static const MethodRegistration reg_render_probe(desc_render_probe);

static const MethodParam params_render_probe_surface_composition[] = {
    {"point", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_render_probe_surface_composition = {
    "render.probe_surface_composition", "render",
    "Per-substance material composition cell (slot A, slot B as material id + 1, weight of B) a surface shader reads at a world point, read back from each Vulkan device's own buffer, beside the host copy the producer published",
    "point: [x, y, z] world. One row per Vulkan backend (render = Vulkan RT, viewport = the raster device behind Solid/Material/RayFusion). found=false: no surface slot carries a composition address on that device. has_buffer=false: the address does not resolve into a buffer that device owns. address_offset should equal uvw_bytes (the composition follows the material-coordinate residual in one allocation). device != host on one backend means the upload to that device is wrong; device == host but the image wrong means the shader reads it wrong. A host value of 0 in slot A is the built-in dielectric (an unsupported cell takes the fallback).",
    "render", "Render", false, "any",
    "render|probe|surface|composition|volume|sdf|material|debug|verify",
    "render.volume_slots|fluid.surface_parity|fluid.get",
    nullptr, nullptr, nullptr, nullptr,
    params_render_probe_surface_composition, 1,
    true
};
static const MethodRegistration reg_render_probe_surface_composition(desc_render_probe_surface_composition);

static const MethodParam params_render_realtime_denoiser_stats[] = {
    {"synchronize", "boolean", false, "", "True", nullptr, "bool", false},
};
static const MethodDescriptor desc_render_realtime_denoiser_stats = {
    "render.realtime_denoiser_stats", "render",
    "Read SVGF settings, last completed GPU costs and measured history length",
    "synchronize=true waits for the render GPU; use false for polling. GPU costs are last completed timestamps, not CPU recording times. total_ms includes composition/tonemap (the raw backup/restore belongs to the shared raw guard but sits inside the same interval); history_length_mean requires synchronization. available does not imply active: moving and presenting describe the last policy/frame. still_filtered_fraction is the share of pixels still (partly) filtered in the last measured still frame (-1 = not measured for this accumulation; read back one frame slot late, never stalls); still_complete = every pixel reached still_noise, still-frame SVGF stopped until the next accumulation reset. motion_source is why the policy says moving (camera | scene | none); scene_reset_streak counts consecutive camera-still traces that started a new accumulation (scene motion needs >= 2).",
    "read", "Read", false, "any",
    "render|realtime|denoiser|stats",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_render_realtime_denoiser_stats, 1,
    true
};
static const MethodRegistration reg_render_realtime_denoiser_stats(desc_render_realtime_denoiser_stats);

static const MethodDescriptor desc_render_reset_denoiser_stats = {
    "render.reset_denoiser_stats", "render",
    "Zero the viewport denoiser cost counters",
    nullptr,
    "render", "Render", false, "any",
    "render|reset|denoiser|stats",
    "render.denoiser_stats",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_reset_denoiser_stats(desc_render_reset_denoiser_stats);

static const MethodDescriptor desc_render_rt_pipeline_status = {
    "render.rt_pipeline_status", "render",
    "Report whether the ray tracing pipeline is compiling, ready or failed, with compile time and pipeline-cache use",
    "The first Rendered use after a shader change compiles the RT pipeline on a worker thread for up to minutes; meanwhile the viewport draws the previous raster mode and samples stay 0, and a render.start just waits. rt_pipeline_state none|compiling|ready|failed; compile_seconds runs while compiling. cache_hit is null when the driver gave no creation feedback (not a miss). deferred_threads = threads that joined the compile (0 = synchronous call). A failure is not retried until the shaders change. stage_seconds = per-stage driver compile time of the last build [{stage, seconds}] (null = no feedback); stages compile in parallel so they do not sum to compile_seconds -- the largest one bounds it. Use it to find which shader stage dominates the compile.",
    "read", "Read", false, "any",
    "render|rt|pipeline|status|shader|compile|cache",
    "render.status|viewport.status",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_rt_pipeline_status(desc_render_rt_pipeline_status);

static const MethodDescriptor desc_render_sequence_status = {
    "render.sequence_status", "render",
    "Report sequence render progress and current frame",
    nullptr,
    "render", "Render", false, "SequenceInfo",
    "render|sequence|status|progress|animation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_sequence_status(desc_render_sequence_status);

static const MethodParam params_render_set_denoiser[] = {
    {"blend", "float", false, "", nullptr, nullptr, "number", false},
    {"mode", "string", false, "", nullptr, nullptr, "string", false},
    {"quality", "string", false, "", nullptr, nullptr, "string", false},
    {"render_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"schedule", "string", false, "", nullptr, nullptr, "string", false},
    {"timeline_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"viewport_enabled", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_render_set_denoiser = {
    "render.set_denoiser", "render",
    "Set denoiser switches, AOV mode, viewport OIDN model tier and blend; omitted fields keep their value",
    "mode: fast|quality. quality: fast|balanced|high. schedule (viewport only): every_sample | progressive (default: denoise at samples 1, 2, 4, 8, ... and completion, re-show the last denoised image in between) | converged_only. blend in [0, 1]. Invalid values are rejected, not clamped, and nothing is written. Does not reset accumulation; an edit on a converged frame is re-presented.",
    "render", "Render", false, "any",
    "render|set|denoiser|denoise|oidn|settings|quality",
    "render.get_denoiser|render.denoiser_stats|render.reset_denoiser_stats",
    nullptr, nullptr, "render.get_denoiser", nullptr,
    params_render_set_denoiser, 7,
    true
};
static const MethodRegistration reg_render_set_denoiser(desc_render_set_denoiser);

static const MethodParam params_render_set_gpu_timing[] = {
    {"enabled", "bool", true, "true arms a fresh capture; false stops recording and retains final results", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_render_set_gpu_timing = {
    "render.set_gpu_timing", "render",
    "Arm or disable an opt-in 64-dispatch Vulkan camera RT GPU timestamp capture",
    "Default off, transient. No queries, result polling, shader atomics or new waits in normal rendering. Enabling initializes/resets a timestamp query pool and waits once during explicit setup; frames add only two timestamp commands per captured camera dispatch. No automatic accumulation reset or simulation change. Refresh pending results before rearming. Captures every camera RT dispatch path, excluding photon, atmosphere, tonemap and copy commands. Total dispatch elapsed time is not separate solid/shadow shader timing. Volume atomic counters remain independently controlled.",
    "render", "Render", false, "any",
    "render|set|gpu|timing|diagnostics|performance|timestamp|capture",
    "render.gpu_timing_stats|reset_accumulation|render.volume_counters",
    nullptr, nullptr, nullptr, nullptr,
    params_render_set_gpu_timing, 1,
    true
};
static const MethodRegistration reg_render_set_gpu_timing(desc_render_set_gpu_timing);

static const MethodParam params_render_set_motion[] = {
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"halton_jitter", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_render_set_motion = {
    "render.set_motion", "render",
    "Turn the Vulkan RT motion AOV on or off and switch Halton sub-pixel jitter",
    "Both optional. halton_jitter replaces the random primary-ray AA offset with a known 8-phase Halton(2,3) pattern (what a temporal upscaler needs); it resets accumulation and makes converged AA coarser, so it is off by default. Re-enabling the AOV drops its history. Process state: not saved with the project. The raster motion follows viewport.set_taa instead. Disabling the RT motion AOV while realtime mode is svgf is rejected atomically; set_realtime_denoiser mode=off first.",
    "render", "Render", false, "any",
    "render|set|motion|vectors|jitter|halton|temporal",
    "render.motion_stats",
    nullptr, nullptr, "render.motion_stats", nullptr,
    params_render_set_motion, 2,
    true
};
static const MethodRegistration reg_render_set_motion(desc_render_set_motion);

static const MethodParam params_render_set_motion_profile[] = {
    {"diffuse_bounces", "int", false, "", nullptr, nullptr, "number", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"max_bounces", "int", false, "", nullptr, nullptr, "number", false},
    {"settle_ms", "int", false, "", nullptr, nullptr, "number", false},
    {"transmission_bounces", "int", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_render_set_motion_profile = {
    "render.set_motion_profile", "render",
    "Set the bounce budget traced while the camera moves; the authored budget is never overwritten",
    "Bounces 1..64 (sub-budgets clamped to max_bounces), settle_ms 0..5000; out-of-range values are rejected. Motion is detected from the camera pose each frame, so camera.set_position counts. Entering and leaving the profile changes the effective budget and resets accumulation. Measured 2026-10-26 (interior, 1680x945): 10/4/8 = 96 ms/sample, 2/2/2 = 31 ms. Saved with the project.",
    "render", "Render", false, "any",
    "render|set|motion|profile|bounces|interactive|performance",
    "render.get_motion_profile|render.get_settings|render.gpu_timing_stats",
    nullptr, nullptr, "render.get_motion_profile", nullptr,
    params_render_set_motion_profile, 5,
    true
};
static const MethodRegistration reg_render_set_motion_profile(desc_render_set_motion_profile);

static const MethodParam params_render_set_realtime_denoiser[] = {
    {"mode", "string", false, "", nullptr, "['off', 'svgf']", "string", false},
    {"atrous_iterations", "integer", false, "Inclusive range 1..5; invalid values are rejected.", nullptr, nullptr, nullptr, false},
    {"history_max", "integer", false, "Inclusive range 1..64; invalid values are rejected.", nullptr, nullptr, nullptr, false},
    {"firefly_clip", "number", false, "Firefly clamp in sigmas, applied only to pixels that start a new history (no reprojected tap passed the 2x2/3x3 consistency test). Inclusive range 0.1..10; invalid values are rejected.", nullptr, nullptr, "number", false},
    {"still_noise", "number", false, "0 = off; default 0.02. Still camera with viewport OIDN OFF: spatial-only SVGF over the accumulated image, faded out PER PIXEL by measured noise: the raw accumulation's relative standard error (raygen Welford M2, same-material 3x3 mean, trusted from 8 samples) is shown unfiltered at or below this value and fully filtered at twice it. Applies through the converged frame: pixels still above the target stay filtered on the final view (display only; the accumulator is never modified). The earlier forced raw ramp before the target was removed because it handed a clean SVGF image back to a noisy raw interior at the end. Once at most 0.1% of pixels are still filtered the accumulation is complete and still-frame SVGF stops dispatching (realtime_denoiser_stats.still_complete). Range 0..0.5. Replaces static_samples, whose fixed linear fade made shown noise GROW with the sample count on noisy interiors.", nullptr, nullptr, "number", false},
    {"debug_history", "boolean", false, "Diagnostic: SVGF frames show per-pixel temporal history length instead of the image (red = none, yellow = under 4 frames, green ramp = long). Capture with viewport.get_screenshot while moving. Session only, default false.", nullptr, nullptr, "bool", false},
    {"scene_motion", "boolean", false, "Default true. Scene animation counts as motion: when at least 2 consecutive realtime traces each start a new accumulation with the camera still (skinning, timeline, simulation, rigid object edits), SVGF runs its temporal path and FSR may engage. Decided from the PREVIOUS trace, independent of where in the frame the reset happens. false = such frames run the still filter at 1 spp with history wiped every frame (measured on a skinned scene: 11.8 ms/frame at full resolution, mean history 1.0). realtime_denoiser_stats.motion_source reports camera|scene|none.", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_render_set_realtime_denoiser = {
    "render.set_realtime_denoiser", "render",
    "Configure session-only Vulkan SVGF during motion with atomic validation",
    "Requires motion AOV enabled. Disabling SVGF while FSR is on is allowed: FSR then upscales the raw accumulation (upscale_stats input_provider \"none\"). Defaults: svgf (on since B3b), 4 iterations, 24 history, firefly clip 3, still_noise 0.02. Reprojected history is never clamped (B3 measured the old variance_clip darkening moving frames by 11%). Runs while the camera moves, or while scene animation restarts accumulation every frame (scene_motion, default on). Final renders bypass SVGF. Stable accumulation and scheduled OIDN remain unchanged.",
    "render", "Render", false, "any",
    "render|set|realtime|denoiser",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_render_set_realtime_denoiser, 7,
    true
};
static const MethodRegistration reg_render_set_realtime_denoiser(desc_render_set_realtime_denoiser);

static const MethodParam params_render_set_settings[] = {
    {"debug_view", "int", false, "", nullptr, nullptr, "number", false},
    {"diffuse_bounces", "int", false, "", nullptr, nullptr, "number", false},
    {"max_bounces", "int", false, "", nullptr, nullptr, "number", false},
    {"rr_start_bounce", "int", false, "", nullptr, nullptr, "number", false},
    {"transmission_bounces", "int", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_render_set_settings = {
    "render.set_settings", "render",
    "Set the path tracer bounce budget (total, diffuse, transmission; 1..64), the Russian roulette start bounce and/or the Debug Visualizer view (0..17, 6 = Bounce Count, 15 = Acoustic Surface, 16 = Motion Vectors, 17 = Motion History)",
    "Writes the same settings the panel edits; the main loop resets accumulation on change. diffuse/transmission are clamped to max_bounces like the panel does. Raising max_bounces also raises the free-pass cap (max_bounces + 32), so a fix by 'more bounces' does not by itself tell which budget was short -- read render.volume_stats paths_bounce_capped vs paths_pass_capped. rr_start_bounce (1..64, default 3, Vulkan RT only) is the first bounce Russian roulette may end a path; a change resets accumulation. Any edit wakes a converged viewport.",
    "render", "Render", false, "any",
    "render|set|settings|bounces|budget|debug|visualizer|quality",
    "render.get_settings|render.volume_counters",
    nullptr, nullptr, nullptr, nullptr,
    params_render_set_settings, 5,
    true
};
static const MethodRegistration reg_render_set_settings(desc_render_set_settings);

static const MethodParam params_render_set_upscale[] = {
    {"mode", "string", false, "", nullptr, "['off', 'fsr', 'auto']", "string", false},
    {"quality", "string", false, "", nullptr, "['quality', 'balanced', 'performance', 'ultra_performance', 'native_aa']", "string", false},
    {"sharpness", "number", false, "Finite inclusive range 0..1. Omitted fields retain current values.", nullptr, nullptr, "number", false},
    {"rejection_reactive", "boolean", false, "Default true. Raygen's motion-history rejections (motion AOV w) that form a 3x3 cluster (>= 4 of 9, full at 7) are written into FSR's reactive mask, so content that moved without a matching vector (sim particles, deforming surfaces) uses the new frame instead of dragging old history. Isolated rejections (jittered silhouettes) are ignored to keep anti-aliasing. false = reactive from volume/transmission only, which ghosted moving particles under FSR while SVGF alone was clean.", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_render_set_upscale = {
    "render.set_upscale", "render",
    "Configure moving Vulkan FSR upscaling with atomic validation; stable frames remain full resolution",
    "Stores the requested setting in RTP render settings when the project is saved. Player operator preferences are persisted separately. Defaults are off, quality and sharpness 0.2. quality=native_aa runs FSR temporal anti-aliasing with equal render and display extents. Other FSR qualities may reduce the extent on eligible interactive Vulkan RT or Hybrid raster frames. In Hybrid raster, mode=off uses ordinary TAA when enabled. The motion AOV is required for FSR. SVGF is an optional RT input provider; upscale_stats.input_provider identifies it or the raw input. The requested mode remains visible if the device, SDK DLL or context is unavailable. Quality changes reset temporal history at the frame boundary. The SDK DLL is loaded from the application directory. No frame generation.",
    "render", "Render", false, "any",
    "render|set|upscale",
    "render.upscale_stats|render.set_realtime_denoiser|render.motion_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_render_set_upscale, 4,
    true
};
static const MethodRegistration reg_render_set_upscale(desc_render_set_upscale);

static const MethodParam params_render_set_volume_light_cache[] = {
    {"max_cells", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_render_set_volume_light_cache = {
    "render.set_volume_light_cache", "render",
    "Set the Vulkan RT volume light cache resolution (longest-axis cells, 8..256)",
    "max_cells is also capped at one cell per two voxels per volume. A change re-keys every slot, so all cells refill and accumulation resets. Process state, not saved with the project. Out-of-range values are rejected. There is no off switch (removed after acceptance 2026-10-25).",
    "render", "Render", false, "any",
    "render|set|volume|light|cache|performance|shadow",
    "render.volume_light_cache|render.volume_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_render_set_volume_light_cache, 1,
    true
};
static const MethodRegistration reg_render_set_volume_light_cache(desc_render_set_volume_light_cache);

static const MethodParam params_render_set_volume_march_lod[] = {
    {"camera_light_stride", "int", false, "", "0", nullptr, "number", false},
    {"camera_max_steps", "int", false, "", "0", nullptr, "number", false},
    {"secondary_light_stride", "int", false, "", "0", nullptr, "number", false},
    {"secondary_max_steps", "int", false, "", "0", nullptr, "number", false},
    {"secondary_radiance_cache", "bool", false, "", nullptr, nullptr, "bool", false},
    {"secondary_step_scale", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_render_set_volume_march_lod = {
    "render.set_volume_march_lod", "render",
    "Set the Vulkan RT gas march LOD; omitted fields keep their value",
    "Ranges: camera_light_stride and secondary_light_stride 1..16, secondary_step_scale 1..16, secondary_max_steps and camera_max_steps 0 or 4..511, secondary_radiance_cache bool. Out-of-range values are rejected, not clamped. Resets accumulation. Process state, not saved with the project. Use 1/1/1/0 with the radiance cache off and camera_max_steps 0 for the reference image.",
    "render", "Render", false, "any",
    "render|set|volume|march|lod|performance",
    "render.volume_march_lod|render.volume_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_render_set_volume_march_lod, 6,
    true
};
static const MethodRegistration reg_render_set_volume_march_lod(desc_render_set_volume_march_lod);

static const MethodParam params_render_start[] = {
    {"output_path", "string", true, "Absolute path of the image file to write", nullptr, nullptr, "string", false},
    {"spp", "int", true, "Samples per pixel", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_render_start = {
    "render.start", "render",
    "Render one frame at the given sample count and write it to an image file",
    "Blocking work runs on the render job; poll render.status for progress. The written image can be read back, so visual checks can be automated.",
    "write", "Render|FilesWrite", false, "any",
    "render|start|output|image|final|save",
    "render.status|render.cancel|render.start_sequence",
    nullptr, nullptr, nullptr, nullptr,
    params_render_start, 2,
    true
};
static const MethodRegistration reg_render_start(desc_render_start);

static const MethodParam params_render_start_sequence[] = {
    {"end_frame", "int", true, "", nullptr, nullptr, "number", false},
    {"output_dir", "string", true, "", nullptr, nullptr, "string", false},
    {"spp", "int", true, "", nullptr, nullptr, "number", false},
    {"start_frame", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_render_start_sequence = {
    "render.start_sequence", "render",
    "Render a frame range to an output directory",
    nullptr,
    "write", "Render|FilesWrite", false, "any",
    "render|start|sequence|animation|output|batch",
    "render.sequence_status|render.cancel_sequence",
    nullptr, nullptr, nullptr, nullptr,
    params_render_start_sequence, 4,
    true
};
static const MethodRegistration reg_render_start_sequence(desc_render_start_sequence);

static const MethodDescriptor desc_render_status = {
    "render.status", "render",
    "Report render job state, progress and current sample count",
    nullptr,
    "render", "Render", false, "RenderJobInfo",
    "render|status|progress",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_status(desc_render_status);

static const MethodParam params_render_upscale_stats[] = {
    {"synchronize", "boolean", false, "", "True", nullptr, "bool", false},
};
static const MethodDescriptor desc_render_upscale_stats = {
    "render.upscale_stats", "render",
    "Read FSR requested settings, observed runtime/provider, render/display extents, jitter and GPU timings",
    "synchronize=true waits for the GPU and collects completed timestamp queries; false never loads the DLL or probes the GPU. Capability is lazily checked on a requested moving frame. available differs from active; reason is a capability/error reason, inactive_reason explains deliberate full-resolution paths. gpu_ms covers input conversion + FSR + display composition + bridge-position save. input_provider is who produced FSR's colour input on the last dispatch: \"svgf\" or \"none\" (raw accumulation). svgf_filter_ms is temporal+variance+atrous only (0 when the provider is not svgf); do not add SVGF total_ms (its enclosing submission includes FSR again). ffx_version is the queried provider name, not DLL file version. Extent changes discard stale frame slots. SDK preparation: scripts/setup_fidelityfx.ps1.",
    "read", "Read", false, "any",
    "render|upscale|stats",
    "render.set_upscale|render.gpu_timing_stats|render.realtime_denoiser_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_render_upscale_stats, 1,
    true
};
static const MethodRegistration reg_render_upscale_stats(desc_render_upscale_stats);

static const MethodParam params_render_volume_counters[] = {
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
    {"region", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_render_volume_counters = {
    "render.volume_counters", "render",
    "Enable or disable volume instrumentation counters (zeroes them), optionally restricted to a pixel region",
    "region = [x0, y0, x1, y1] normalized to the image; every counter then counts only launches inside it, so a small dark patch is not drowned by background rays. Omitted = whole image. The counters also cover the path tracer's bounce budget (see render.volume_stats).",
    "render", "Render", false, "any",
    "render|volume|counters|diagnostics|performance|bounce|budget|region",
    "render.volume_stats|render.set_settings",
    nullptr, nullptr, nullptr, nullptr,
    params_render_volume_counters, 2,
    true
};
static const MethodRegistration reg_render_volume_counters(desc_render_volume_counters);

static const MethodDescriptor desc_render_volume_light_cache = {
    "render.volume_light_cache", "render",
    "Report the Vulkan RT volume light cache: settings, allocated/used bytes and the cell grid of every volume slot",
    "The cache holds each volume's density integral toward the Nishita sun and scene lights 0..4 (point/spot/directional), filled lazily by the volume closest-hit and read by in-scatter and by surface shadows through gas. It is always on; a miss runs the old march. buffer_bytes 0 = no TLAS yet (RT only). Effectiveness is in render.volume_stats: light_cache_hits/misses/fills; on a static frame misses must fall toward zero. docs/dev/VOLUME_LIGHT_CACHE.md.",
    "read", "Read", false, "any",
    "render|volume|light|cache|performance|shadow|diagnostics",
    "render.set_volume_light_cache|render.volume_stats",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_volume_light_cache(desc_render_volume_light_cache);

static const MethodDescriptor desc_render_volume_march_lod = {
    "render.volume_march_lod", "render",
    "Report the Vulkan RT gas march LOD (in-scatter stride on camera/bounce segments, bounce step scale and cap)",
    "Applies to the straight gas/fog march only (not random walk, fog mixture or SurfaceSDF). camera_light_stride / secondary_light_stride: in-scatter is evaluated every k density samples and held in between; density and transmittance stay per sample. camera_max_steps: step cap on the camera segment in Vulkan RT, including the fog mixture (0 = authored budget); RayFusion keeps the authored budget. secondary_step_scale / secondary_max_steps: density step multiplier and step cap after the first bounce (0 = authored budget). secondary_radiance_cache: bounce rays cross the box on cell-sized lookups of a per-vertex density + source-radiance cache stored in the light cache grid (isotropic phase, no area lights, no material program or companion); a missing vertex falls back to the full march (radiance_cache_marches / radiance_cache_fallbacks in render.volume_stats). 1/1/1/0 with the cache off is the exact full-quality march. Camera vs secondary sample counts are in render.volume_stats (camera_* / secondary_*). docs/dev/RT_GAS_SECONDARY_MARCH.md.",
    "read", "Read", false, "any",
    "render|volume|march|lod|performance",
    "render.set_volume_march_lod|render.volume_stats",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_volume_march_lod(desc_render_volume_march_lod);

static const MethodDescriptor desc_render_volume_slots = {
    "render.volume_slots", "render",
    "List every TLAS volume slot per Vulkan backend (identity key, name, vdb id, published, is_active, source type, density/temperature channels, AABB) and which volume each grid domain owns",
    "Counts (render.volume_tables) cannot separate a retired volume that keeps its slot from one still drawn. Identity test: read before and after an operation; a stable_key change for the same name is identity churn, an unchanged upload_serial means nothing was republished. On a surface-SDF slot has_temperature means foam, not Kelvin. density_device_local and temperature_device_local report the actual tracked allocation heap: 1=device-local, 0=host heap, -1=unknown or not a managed NanoVDB buffer. A backend with no TLAS (the raster viewport) reports packet_order=true slots: no name or stable_key, match them by vdb_id. iso_material_slot is the 1-based surface material the shader reads (0 = built-in dielectric); has_uvw / has_composition say whether the material-coordinate and per-substance mixture fields have an address ON THAT DEVICE (the RT backend and the raster viewport are separate devices); uvw_dim is their grid.",
    "render", "Render", false, "VolumeSlotsInfo",
    "render|volume|slots|diagnostics|backend|verify|identity",
    "render.volume_tables|fluid.get",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_volume_slots(desc_render_volume_slots);

static const MethodDescriptor desc_render_volume_stats = {
    "render.volume_stats", "render",
    "Return volume traversal and path-budget counters accumulated since render.volume_counters",
    "paths_bounce_capped / paths_traced is the share of paths that were still scattering when the bounce budget ran out: a black surface with a high share is budget-starved, not unlit. paths_pass_capped counts the free-pass cap (maxBounces + 32) instead. charged_* partition every bounce spent by kind; medium_passes counts straight gas/fog continuations; they are FREE (inside free_passes) -- ~1 per box crossed is healthy, many per path is short-hop re-entry. arbiter_started_inside / arbiter_inside_found: the gas->liquid arbiter began inside a liquid and whether it found the exit. walk_* split the random walk cost (volume_closesthit volumeRandomWalk): walk_paths walks that scattered, walk_events scattering events (walk_events/walk_paths = mean walk length), walk_probe_traces solid probes after flights (one per event), walk_shadow_traces geometry shadow rays toward the light, walk_shadow_skipped NEE whose in-volume transmittance was ~0 so no ray was traced, walk_event_capped walks cut by random_walk_max_events. Compare traces vs density_samples/shadow_density_samples against render time to tell whether ray tracing or voxel sampling dominates. Metrics v9: shadow_density_samples now also includes mesh/splat BSDF participating-Fog shadow midpoint and integration samples, previously omitted; compare old/new counts with this expanded scope in mind. SurfaceSDF source_type 4 is surface geometry, excluded from this Fog shadow integral, as in RayFusion. shadow_steps <= 0 disables surface Fog shadows too. Metrics v10 adds sdf_main_samples/queries/skipped and sdf_arbiter_samples/queries/skipped: raw SDF search/refinement samples, uncached hierarchy classifications, and proven exterior sample positions omitted. These are separate from fog density/empty counters; interior exits and unsupported bounds retain normal sampling. Counters are opt-in and exclude normal/foam/shadow SDF reads. radiance_cache_marches / radiance_cache_fallbacks: bounce rays that crossed a gas box on the radiance cache vs. fell back to the full march. camera_* / secondary_* split volume_rays, density_samples and shadow_density_samples by whether the trace carried the camera-segment flag (bounce 0, free passes included); each class is counted on its own, so camera + secondary < total means a closest-hit never classified its trace.",
    "render", "Render", false, "any",
    "render|volume|stats|diagnostics|performance|bounce|budget",
    "render.volume_counters|render.get_settings",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_volume_stats(desc_render_volume_stats);

static const MethodDescriptor desc_render_volume_tables = {
    "render.volume_tables", "render",
    "Report the published volume SSBO state per backend (render / raster viewport), including whether the simulation compute device is that backend's own device",
    "The raster viewport can be a SECOND VulkanBackendAdapter with its own VkDevice and its own volume table. A 'viewport' row with instance_count 0 while 'render' is non-zero means the realtime viewport was never handed the volumes and will draw none — render.volume_stats cannot see this, because a pass that never ran counts zero exactly like a scene with no volumes. sim_device_is_this_backends false means live dense gas addresses are suppressed for that backend and it falls back to the per-adapter NanoVDB upload (a frozen grid, not a fault).",
    "render", "Render", false, "VolumeTablesInfo",
    "render|volume|tables|diagnostics|backend|verify",
    "render.volume_stats|viewport.status",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_render_volume_tables(desc_render_volume_tables);

static const MethodDescriptor desc_request_render = {
    "request_render", "request_render",
    "Ask the viewport to render another frame",
    nullptr,
    "render", "Render", false, "any",
    "request_render|request|render|viewport|refresh",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_request_render(desc_request_render);

static const MethodDescriptor desc_reset_accumulation = {
    "reset_accumulation", "reset_accumulation",
    "Restart progressive sample accumulation in the viewport",
    "Post-process changes must NOT reset accumulation - only changes to scene, camera or lighting should.",
    "render", "Render", false, "any",
    "reset_accumulation|reset|accumulation|viewport|samples|refresh",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_reset_accumulation(desc_reset_accumulation);

static const MethodParam params_rig_add_bone[] = {
    {"character", "string", false, "Owned rig identity.", nullptr, nullptr, "string", false},
    {"name", "string", false, "New authored joint name; full key becomes character_name.", nullptr, nullptr, "string", false},
    {"parent", "string", false, "Existing full unique parent joint key.", nullptr, nullptr, "string", false},
    {"rest_transform", "any", false, "Row-major 16-number local rest transform. Translation and proper rotation only; scale/shear/reflection rejected.", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_rig_add_bone = {
    "rig.add_bone", "rig",
    "Append a child joint to an owned unskinned rig without bound clips",
    "Parent is an existing full unique joint key. Preserves existing global bone indices; refreshes all derived rig representations, selects the new joint and increments persisted rig revision. Imported rigs, mesh-bound/weighted rigs and rigs with clips are rejected in this first pass. Service failures return named codes (Python ValueError / IPC code): rig_name_conflict, invalid_rig_name/invalid_bone_name, unknown_rig_template, unknown_character, unknown_parent_bone/unknown_bone, bone_name_conflict, rig_not_owned, rig_edit_requires_unskinned, rig_edit_requires_no_clips, invalid_rest_transform, rig_rest_requires_rigid_transform, scene_locked or history_not_bound. Shape/type errors use Python TypeError/ValueError and IPC invalid_parameter. Validation/staging happens before scene changes. Empty name requests automatic Joint1/Joint2 naming inside the staged core operation. Success selects the new child as the next parent; each addition is one undo command. Explicit duplicate names still return bone_name_conflict. Unskinned staging also scans actual canonical flat scene weight buffers for references to this rig hierarchy indices; references block with rig_edit_requires_unskinned even if weighted metadata is missing, including zero/invalid entries and extra rows. No weighted delete/remap/transfer is implemented.",
    "SceneWrite", "SceneWrite", true, "{ok:true}",
    "rig|add|bone",
    "rig.create|rig.set_rest_transform|rig.list_bones",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_add_bone, 4,
    true
};
static const MethodRegistration reg_rig_add_bone(desc_rig_add_bone);

static const MethodParam params_rig_apply_bone_envelope[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"bone", "string", true, "", nullptr, nullptr, "string", false},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", false},
    {"start_radius", "float", true, "", nullptr, nullptr, "number", false},
    {"end_radius", "float", true, "", nullptr, nullptr, "number", false},
    {"start_extension", "float", true, "", nullptr, nullptr, "number", false},
    {"end_extension", "float", true, "", nullptr, nullptr, "number", false},
    {"falloff", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_rig_apply_bone_envelope = {
    "rig.apply_bone_envelope", "rig",
    "Store one tapered bone envelope and rebuild all authored skin weights",
    "Atomically stores the per-bone start/end radius, axial extensions and falloff, then recomputes every registered flat bind part against all competing envelopes. Strongest-four normalization, backend invalidation, native persistence and one heavy undo step match apply_envelope_weights. Radii .005..0.5 character height; extensions 0..0.75 bone length; falloff .5..8.",
    "write", "SceneWrite", true, "ok",
    "rig|apply|bone|envelope|weights|profile",
    "rig.get_bone_envelope|rig.preview_envelope_weights|rig.get_weight_map",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_apply_bone_envelope, 8,
    true
};
static const MethodRegistration reg_rig_apply_bone_envelope(desc_rig_apply_bone_envelope);

static const MethodParam params_rig_apply_envelope_weights[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", false},
    {"torso_radius", "float", false, "", "0.16", nullptr, "number", false},
    {"limb_radius", "float", false, "", "0.065", nullptr, "number", false},
    {"extremity_radius", "float", false, "", "0.05", nullptr, "number", false},
    {"falloff", "float", false, "", "2.0", nullptr, "number", false},
};
static const MethodDescriptor desc_rig_apply_envelope_weights = {
    "rig.apply_envelope_weights", "rig",
    "Replace authored bound-mesh weights with bounded anatomical capsule weights",
    "Recomputes from canonical flat P_orig using the same deterministic core as preview, then swaps all authored bound-part skin weights atomically in one heavy undo step. CPU, raster, Vulkan and OptiX animation geometry are invalidated; native project geometry persists the resulting weights. Requires the current nonnegative rig_revision from preview/get_binding. Imported skins and missing authored parts reject. Radius/falloff ranges and fallback semantics match preview.",
    "write", "SceneWrite", true, "ok",
    "rig|apply|envelope|weights|capsule|skin",
    "rig.preview_envelope_weights|rig.get_weight_map|rig.weight_stats|rig.get_binding",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_apply_envelope_weights, 6,
    true
};
static const MethodRegistration reg_rig_apply_envelope_weights(desc_rig_apply_envelope_weights);

static const MethodParam params_rig_apply_geodesic_weights[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"resolution", "integer", false, "", "96", nullptr, "number", false},
    {"falloff", "float", false, "", "2.0", nullptr, "number", false},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_rig_apply_geodesic_weights = {
    "rig.apply_geodesic_weights", "rig",
    "Apply geodesic voxel skin weights to every bound mesh in one undo step",
    "Matching rig_revision, authored binding. Replaces the flat skin rows of all bound meshes through the same heavy undo command as rig.apply_envelope_weights, bumps the rig revision, invalidates CPU/GPU skinning, and records algorithm geodesic_voxel_v1 in the native project (rig.get_binding reports it). Envelope radii and per-bone profiles are kept for a later switch back.",
    "write", "SceneWrite", false, "ok",
    "rig|apply|geodesic|weights|skin|voxel|binding",
    "rig.preview_geodesic_weights|rig.get_binding|rig.preview_rom_test",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_apply_geodesic_weights, 4,
    true
};
static const MethodRegistration reg_rig_apply_geodesic_weights(desc_rig_apply_geodesic_weights);

static const MethodParam params_rig_apply_pose_preview[] = {
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_apply_pose_preview = {
    "rig.apply_pose_preview", "rig",
    "Commit a pose preview and Auto Key IK controls or undriven FK bones",
    "Requires an authoring-owned skeleton; mesh binding is optional and only enables deformation preview. Imported rigs remain read-only. Mutations require active pose mode and no render job. Rest transforms and weights are never modified. Frame time uses scene FPS; create_pose_clip.fps controls clip ticks. Matrices are row-major rigid local transforms. Preview replaces the previous preview; frame changes and mode exit discard unkeyed overrides. Keys persist; clip selection and Auto Key are transient.",
    "write", "SceneWrite", true, "ok",
    "rig|apply|pose|preview|FK|bone keys|authoring",
    "rig.set_mode|rig.get_pose_state|rig.preview_pose_locals|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_apply_pose_preview, 1,
    true
};
static const MethodRegistration reg_rig_apply_pose_preview(desc_rig_apply_pose_preview);

static const MethodParam params_rig_auto_landmarks[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"mesh", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_auto_landmarks = {
    "rig.auto_landmarks", "rig",
    "Propose fit landmarks with per-joint confidence; feed the result to rig.preview_fit",
    "Read-only. Same fit space and landmark format as rig.get_fit_setup (+Y up, +Z forward, +X character left), so landmarks go straight into rig.preview_fit then rig.commit_fit. Starts from the template scaled into the mesh bounds. humanoid_sections_v1: head top from the highest points, foot tip/ball/ankle from the lowest band per side, hand tip from the most lateral point above the hips (T or A pose), shoulder/elbow/wrist along shoulder-to-hand, hip/knee along hip-to-ankle, spine/neck/head centred in horizontal sections; every joint is re-centred in its cross-section and scored by section density and how far it moved. Finger joints follow the detected arm direction and length and are marked .45 so the hands always get a look. Other families: each joint centred in the section across its parent bone (generic_sections_v1). forward_check -Z caps every confidence at .3: the mesh faces away from the fit axes. Confidence below .5 is listed in low_confidence; fit-rule joints are derived exactly as preview_fit does. Errors as rig.get_fit_setup.",
    "read", "Read", false, "{character, mesh, rig_revision, method, forward_check, landmarks{bone:[x,y,z]}, joints[{name, role, confidence, source, moved_from_template, fit_editable}], low_confidence[], low_confidence_threshold, mean_confidence, warnings[], axes}",
    "rig|auto|landmarks|fit|detect|humanoid|confidence|alignment",
    "rig.get_fit_setup|rig.preview_fit|rig.commit_fit|rig.preflight",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_auto_landmarks, 2,
    true
};
static const MethodRegistration reg_rig_auto_landmarks(desc_rig_auto_landmarks);

static const MethodParam params_rig_bake_ik_channels[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"start_frame", "integer", true, "", nullptr, nullptr, "number", true},
    {"end_frame", "integer", true, "", nullptr, nullptr, "number", true},
};
static const MethodDescriptor desc_rig_bake_ik_channels = {
    "rig.bake_ik_channels", "rig",
    "Bake saved IK channels into a new bone clip over an inclusive frame range",
    "Same mutation guards as insert_ik_key. Samples original bone clip -> saved IK -> joint limits -> all bone keys at every frame, using current fixed actor placement. Excludes transient live/FK edits. Creates/selects a new named clip with no IK channels; original unchanged. Existing bone channels outside range are copied. At most 1001 frames and 100000 bone samples; frames nonnegative <=1000000, ticks <=1000000. One undo step/native persistence. Errors: rig_ik_bake_limit, rig_ik_channels_empty, rig_pose_clip_name_conflict, invalid_clip_name.",
    "write", "SceneWrite", false, "ok",
    "rig|bake|ik|channels|pose|IK|timeline|contact",
    "rig.get_ik_channels|rig.insert_ik_key|rig.set_ik_contact_interval|rig.bake_ik_channels",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_bake_ik_channels, 4,
    true
};
static const MethodRegistration reg_rig_bake_ik_channels(desc_rig_bake_ik_channels);

static const MethodParam params_rig_bind_mesh[] = {
    {"preview", "any", false, "Unmodified preview payload; generated weights are recomputed", nullptr, nullptr, nullptr, false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
    {"mesh", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_bind_mesh = {
    "rig.bind_mesh", "rig",
    "Bind actual flat mesh parts and publish initial weights as one undoable transaction",
    "Initial bind only: authoring-owned meshless rig and static unskinned actual flat mesh parts. Existing authored clips are preserved and republished to the character controller/Ozz runtime; clips no longer prevent binding. Exact mesh name takes precedence over model:<importName> group. Preserves part names/topology/materials/UV; converts flat local P_orig/N_orig (fallback P/N) through inverse(actor placement)*source base into common rig bind space. All parts share actor Transform; inverse joint-global rest offsets and model inverse identity. Root anatomy role is nondeforming; segment weights belong to parent joint, nearest outgoing segment per joint, inverse squared distance regularized by extent*1e-4 (minimum 1e-9), strongest four merged/normalized via common contract, negligible entries pruned. No visibility/interior or alignment certification. Rejects existing skin, modifiers/geometry graphs/deltas, incomplete or invalid normals/geometry, reflected/singular transforms. Limits: 256 parts, 2M vertices, 100M vertex-segment evaluations, 4096 joints. Requires preview object from rig.preview_bind. Rebuilds weights and validates rig_revision/rig_token/mesh_token; never trusts submitted weights/can_bind. Stale rig/mesh tokens fail rig_bind_stale_preview before canonical/history mutation. Commit swaps cloned DNA geometry, transforms, owned context, global bone snapshot and affected source memberships. Refreshes CPU BVH and OptiX/Vulkan/raster influence geometry, invalidates animation groups; undo/redo restore state and schedule the same refresh. Explicit part registry persists to native project; missing/deleted part identity retained, not manufactured. No weighted rebind or second bind append. Errors additionally rig_bind_invalid_preview, rig_already_bound, api_not_bound, history_not_bound, scene_locked, rig_bind_failed. Python rt.rig.bind_mesh(character,mesh,preview).",
    "SceneWrite", "SceneWrite", true, "{ok: bool}",
    "rig|bind|mesh",
    "rig.preview_bind|rig.get_binding|rig.weight_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_bind_mesh, 3,
    true
};
static const MethodRegistration reg_rig_bind_mesh(desc_rig_bind_mesh);

static const MethodParam params_rig_cancel_pose_preview[] = {
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_cancel_pose_preview = {
    "rig.cancel_pose_preview", "rig",
    "Discard a pose preview and restore the committed pose",
    "Requires an authoring-owned skeleton; mesh binding is optional and only enables deformation preview. Imported rigs remain read-only. Mutations require active pose mode and no render job. Rest transforms and weights are never modified. Preview state is transient and keys remain canonical AnimationData.",
    "write", "SceneWrite", false, "ok",
    "rig|cancel|pose|preview|FK|bone keys|authoring",
    "rig.set_mode|rig.get_pose_state|rig.preview_pose_locals|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_cancel_pose_preview, 1,
    true
};
static const MethodRegistration reg_rig_cancel_pose_preview(desc_rig_cancel_pose_preview);

static const MethodParam params_rig_clear_ik_channels[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"control", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_clear_ik_channels = {
    "rig.clear_ik_channels", "rig",
    "Remove all saved IK keys and contact intervals for one limb",
    "Same mutation guards as insert_ik_key. Clears only selected clip/control and its live override, preserving bone channels and clip duration. One undo step. Missing channel fails rig_edit_no_change.",
    "write", "SceneWrite", false, "ok",
    "rig|clear|ik|channels|pose|IK|timeline|contact|bake",
    "rig.get_ik_channels|rig.insert_ik_key|rig.set_ik_contact_interval|rig.bake_ik_channels",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_clear_ik_channels, 3,
    true
};
static const MethodRegistration reg_rig_clear_ik_channels(desc_rig_clear_ik_channels);

static const MethodDescriptor desc_rig_clear_selection = {
    "rig.clear_selection", "rig",
    "Clear the shared skeleton selection",
    "Works with skeleton-only and meshless animated imports. Selection/overlay are transient view state, not authoring edits; no undo. Names are import-prefixed. Joint world transforms are row-major 16 floats from evaluated hierarchy globals, never skin-offset matrices. pose_source is bind, graph, controller or ozz. Bind fallback is explicit per node. Independent skeleton root-motion placement and bind/pose editing are subsequent roadmap work. Clears complete multi-selection, active and anchor; pivot preference is retained. Successful selection releases the selected IK handle and discards its uncommitted preview; committed IK controls, timed channels and contacts remain active. Direct FK edits of IK-driven bones still require returning their control to FK.",
    "write", "SceneWrite", false, "ok",
    "rig|clear|selection|skeleton|joint|meshless|overlay",
    "rig.list_characters|rig.list_bones|rig.select_bone|rig.get_selected_bone",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rig_clear_selection(desc_rig_clear_selection);

static const MethodParam params_rig_commit_fit[] = {
    {"character", "string", false, "Owned unskinned clip-free rig name", nullptr, nullptr, "string", false},
    {"mesh", "string", false, "Exact flat mesh node name or model:<importName> group target", nullptr, nullptr, "string", false},
    {"preview", "any", false, "Preview payload from rig.preview_fit; landmarks are revalidated", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_rig_commit_fit = {
    "rig.commit_fit", "rig",
    "Apply reviewed manual rest landmarks as one undoable rig edit",
    "Requires same character/mesh, unchanged rig revision and exact current flat mesh content token. Recomputes validation; client can_commit cannot bypass it. Rejects outside-bounds/zero-length landmarks. Preserves model-space global joint rotations, converts world positions through inverse actor placement and derives canonical local rest transforms; rebuilds BoneData/skeleton/runtime through existing common stage/undo service. Native snapshot persists resulting hierarchy and anatomy, not transient drafts. No mesh mutation, binding, weights, automatic fit or verified surface interior. Errors: rig_fit_invalid_preview, rig_fit_stale_preview, rig_fit_landmarks_outside_bounds and preview/shared staged rig errors. Imported weighted rigs and clip-bound rigs remain gated. Targets also accept model:<importName> multipart groups from rig.list_fit_targets. Exact existing mesh names take precedence. Group processing preserves independent scene geometry/transforms and hashes combined viewport world positions/indices for stale preview detection. Group errors: unknown_mesh_group, ambiguous_mesh_group, mesh_group_has_no_flat_parts, mesh_group_invalid_geometry, mesh_group_too_large.",
    "SceneWrite", "SceneWrite", true, "{ok:true}",
    "rig|commit|fit",
    "rig.preview_fit",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_commit_fit, 3,
    true
};
static const MethodRegistration reg_rig_commit_fit(desc_rig_commit_fit);

static const MethodParam params_rig_copy_from[] = {
    {"source_character", "string", false, "Existing source import/rig name; meshless and unskinned, may contain animation clips", nullptr, nullptr, "string", false},
    {"character", "string", false, "New distinct owned rig name, ASCII letters/digits/underscore/hyphen, 1-128 characters", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_copy_from = {
    "rig.copy_from", "rig",
    "Create a separate editable rest rig from a meshless unskinned source skeleton",
    "Source canonical hierarchy is authoritative. Copies skeleton joints and required ancestors in parent-first order; source clips, runtime and geometry are untouched. New rig has no clips, mesh, weights or loader. Positive uniform scales are baked into joint positions and proper world rotations are preserved. Nonuniform scale, shear and reflection return rig_copy_unsupported_rest. Invalid/duplicate authored names are sanitized deterministically and reported in bone_map; forests get a synthetic SceneRoot. One undo command; existing native hierarchy serialization persists the owned copy. Exit Rig Edit before copying. Errors: rig_edit_active, invalid_rig_name, rig_name_conflict, unknown_source_character, rig_copy_requires_meshless_unskinned, rig_copy_requires_skeleton_hierarchy, rig_copy_incomplete_hierarchy, invalid_preview_hierarchy, invalid_preview_pose, rig_copy_unsupported_rest, scene_locked. Anatomy references are preserved/remapped. Reparent may return rig_anatomy_chain_disconnected; delete may return rig_bone_anatomy_referenced until metadata references are removed.",
    "SceneWrite", "SceneWrite", true, "{character: string, bone_map: [{source_bone: string, target_bone: string}]}",
    "rig|copy|from",
    "rig.list_characters|rig.list_bones|rig.set_mode|rig.rename_bone|rig.reparent_bone|rig.delete_bone|anim.bind_clip",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_copy_from, 2,
    true
};
static const MethodRegistration reg_rig_copy_from(desc_rig_copy_from);

static const MethodParam params_rig_create[] = {
    {"character", "string", false, "New character identity; must be unique and not overlap another character prefix.", nullptr, nullptr, "string", false},
    {"template_id", "string", false, "", "root", "['root', 'chain3', 'humanoid', 'humanoid_detailed', 'quadruped', 'insect6', 'avian']", "string", false},
    {"height", "float", false, "Positive finite rest layout height <=10000; default 1.8. Catalogue gives family-specific UI suggestions.", "1.8", nullptr, "number", false},
};
static const MethodDescriptor desc_rig_create = {
    "rig.create", "rig",
    "Create an owned meshless rig from a canonical template with undo and project persistence",
    "Creates NodeHierarchy canonical rest state, BoneData, skeletonNodes and ozz bridge together. Stable joint keys use character_name. Character/name use 1-128 ASCII letters, digits, underscore or hyphen. Rejects existing/overlapping character prefixes and flat-mesh node prefixes. No skin weights or mesh binding. Service failures return named codes (Python ValueError / IPC code): rig_name_conflict, invalid_rig_name/invalid_bone_name, unknown_rig_template, unknown_character, unknown_parent_bone/unknown_bone, bone_name_conflict, rig_not_owned, rig_edit_requires_unskinned, rig_edit_requires_no_clips, invalid_rest_transform, rig_rest_requires_rigid_transform, scene_locked or history_not_bound. Shape/type errors use Python TypeError/ValueError and IPC invalid_parameter. Validation/staging happens before scene changes. Template IDs include humanoid (27 joints), humanoid_detailed v2 (70 joints with a nine-joint pelvis-to-head chain and paired four-joint digits), quadruped (26), insect6 (36) and avian (32), alongside root and chain3. The shared builder creates canonical rest hierarchy plus anatomy roles, symmetry pairs, contiguous chains and optional derived fit rules before existing four-representation finish/undo/persistence. Detailed fingers are geometry and envelope-ready deform segments; grouped finger FK, authored joint axes and twist joints remain separate capabilities. Existing templates and saved hierarchy snapshots remain compatible.",
    "SceneWrite", "SceneWrite", true, "{ok:true}",
    "rig|create",
    "rig.add_bone|rig.set_rest_transform|rig.list_bones|project.save|project.open",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_create, 3,
    true
};
static const MethodRegistration reg_rig_create(desc_rig_create);

static const MethodParam params_rig_create_aim_control[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"role", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_create_aim_control = {
    "rig.create_aim_control", "rig",
    "Add a one-bone aim control from a canonical anatomy role",
    "Owned bound rig, matching revision, no render job/preview. role must name an existing canonical anatomy role. The service appends role.aim and derives its local aim axis from the first nonzero direct child, falling back to local +Y; a perpendicular roll-up axis is stored explicitly. The world target controls direction and pole_world controls roll. Local translation is preserved, quaternion blend occurs once, then shared joint limits may leave angular residual. Aim controls support IK/FK blend, target keys and bake; position contacts, spline shape and tip-orientation channels are rejected. Persistent anatomy version 5 stores solver, aim_axis and up_axis. Duplicate/overlapping driven bones fail. Errors include rig_ik_unknown_role, rig_ik_invalid_aim_axes, rig_ik_aim_target_at_origin, rig_ik_overlapping_controls and rig_edit_stale_revision.",
    "write", "SceneWrite", false, "ok",
    "rig|create|aim|control|pose|IK|look|head|wing|target|roll",
    "rig.get_anatomy|rig.create_controls|rig.get_controls|rig.set_ik_target|rig.insert_ik_key|rig.bake_ik_channels",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_create_aim_control, 3,
    true
};
static const MethodRegistration reg_rig_create_aim_control(desc_rig_create_aim_control);

static const MethodParam params_rig_create_chain_control[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"chain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_create_chain_control = {
    "rig.create_chain_control", "rig",
    "Add a multi-joint FABRIK control from a canonical anatomy chain",
    "Owned bound rig, matching revision, no render job/preview. chain names an existing anatomy chain of 4..64 distinct consecutive rigid bones with nonzero segments. Appends a control with that name, preserving limb controls. Duplicate names/overlapping driven bones fail. Shared create_controls service publishes one undo step and persistent anatomy version 4; re-query revision. Target solving fixes the root, preserves local translations/lengths, blends once, then shared joint limits may leave residual. Pole seeds bending when solving a changed endpoint; this is not a spline curve editor. Same target/orientation/FK/key/contact/bake services as limb IK. Errors: rig_ik_unknown_chain, rig_ik_invalid_chain, rig_ik_overlapping_controls, rig_ik_duplicate_control, rig_ik_zero_length, rig_edit_stale_revision.",
    "write", "SceneWrite", false, "ok",
    "rig|create|chain|control|pose|IK|spine|neck|tail|fabrik",
    "rig.get_anatomy|rig.create_controls|rig.get_controls|rig.set_ik_target|rig.bake_ik_channels",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_create_chain_control, 3,
    true
};
static const MethodRegistration reg_rig_create_chain_control(desc_rig_create_chain_control);

static const MethodParam params_rig_create_controls[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"controls", "array|null", false, "null/omitted = derive anatomy limbs; array = replace; [] = clear.", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_rig_create_controls = {
    "rig.create_controls", "rig",
    "Create or replace canonical limb, chain and aim definitions",
    "Owned bound rig, no render job or pending preview. Null/omitted controls derive anatomy _arm/_leg chains; humanoid arms skip clavicle, legs start at index zero. Supply [{name,root,mid,tip}] for explicit custom limbs; add chain:[root,...,tip] for FABRIK (4..64 bones, mid = second bone). Aim rows use solver:aim, the same bone in root/mid/tip, and finite orthonormal aim_axis/up_axis vectors. [] clears definitions unless saved channels reference them. At most 256 controls/4096 joints, rigid bones, no duplicate names or shared driven joints. Errors include rig_ik_invalid_controls, rig_ik_invalid_solver, rig_ik_invalid_aim_axes, rig_ik_invalid_chain, rig_ik_zero_length, rig_ik_overlapping_controls, rig_ik_duplicate_control, rig_ik_invalid_name, unknown_bone, rig_ik_no_limb_chains, rig_edit_stale_revision, rig_revision_overflow and rig_edit_no_change. One undo step persists definitions/revision and resets handles; undo restores prior runtime state. Rest/bind/weights remain unchanged. Re-query revision after success.",
    "write", "SceneWrite", false, "ok",
    "rig|create|controls|pose|IK|setup",
    "rig.get_controls|rig.create_chain_control|rig.create_aim_control|rig.set_mode|rig.set_ik_target|rig.set_ik_fk",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_create_controls, 3,
    true
};
static const MethodRegistration reg_rig_create_controls(desc_rig_create_controls);

static const MethodParam params_rig_create_human_walk_clip[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"fps", "float", true, "", nullptr, nullptr, "number", false},
    {"cadence", "float", true, "", nullptr, nullptr, "number", false},
    {"cycles", "integer", true, "", nullptr, nullptr, "number", false},
    {"stride", "float", true, "", nullptr, nullptr, "number", false},
    {"step_height", "float", true, "", nullptr, nullptr, "number", false},
    {"body_bounce", "float", true, "", nullptr, nullptr, "number", false},
    {"arm_swing", "float", true, "", nullptr, nullptr, "number", false},
    {"body_motion", "float", false, "", "0.75", nullptr, "number", false},
    {"leg_reach", "float", false, "", "0.998", nullptr, "number", false},
    {"stance_knee_deg", "float", false, "", "18.0", nullptr, "number", false},
    {"heel_strike_deg", "float", false, "", "15.0", nullptr, "number", false},
    {"toe_off_deg", "float", false, "", "30.0", nullptr, "number", false},
};
static const MethodDescriptor desc_rig_create_human_walk_clip = {
    "rig.create_human_walk_clip", "rig",
    "Generate a loopable editable humanoid walk clip",
    "Owned bound humanoid in Pose mode, matching revision, no render job or pending preview. Generates every frame through canonical anatomy-derived two-bone limb IK and shared joint limits, then stores ordinary rigid local bone keys. The pelvis height follows a stance-leg knee flexion profile (stance_knee_deg) capped by leg_reach (otherwise the IK clamps and the foot hangs above its target), toes bend during heel rise, chest and arms trail the pelvis, and the foot rolls over heel and ball pivots derived from the toe roles (heel_strike_deg, toe_off_deg); body rotations use the rig-derived character frame and knee poles face the pelvis direction, so a straight or hyperextended fitted knee cannot fold sideways; the pelvis transfers weight laterally, tilts and yaws while mapped spine bones counter-rotate. Optional mapped head and clavicle roles stabilize gaze and involve the shoulder girdle. body_motion 0..1 controls pelvis/torso naturalization and defaults to .75 when omitted. Reusing a name atomically replaces only an editable rig-authored clip for the same character in one undo step; imported clips still return rig_pose_clip_name_conflict. The clip is in-place and actor-placement independent; no persistent IK targets or controls are added. Height fractions: stride .05..0.80, step_height 0..0.25, body_bounce 0..0.15; arm_swing/body_motion 0..1, leg_reach .85..1, stance_knee_deg 0..35, heel_strike_deg 0..30, toe_off_deg 0..60, cadence 20..300 steps/min, cycles 1..8, fps 1..120. Maximum 1000 frames and 100000 frame-joint samples. Native project persistence stores it. Errors include rig_walk_requires_humanoid, rig_walk_requires_humanoid_roles, rig_walk_requires_humanoid_limbs, rig_walk_invalid_recipe, rig_walk_sample_limit, rig_walk_invalid_height, rig_pose_clip_name_conflict, rig_pose_preview_active and rig_edit_stale_revision.",
    "write", "SceneWrite", false, "ok; selects the new authored bone clip",
    "rig|create|human|walk|clip|animation|gait|recipe|generate|humanoid",
    "rig.preview_human_walk|rig.get_pose_state|rig.insert_pose_keys|rig.create_controls",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_create_human_walk_clip, 15,
    true
};
static const MethodRegistration reg_rig_create_human_walk_clip(desc_rig_create_human_walk_clip);

static const MethodParam params_rig_create_mirrored_bone[] = {
    {"character", "string", false, "Owned meshless, unweighted, clip-free rig name", nullptr, nullptr, "string", false},
    {"rig_revision", "float", false, "Expected revision from rig.list_bones; stale operations reject before publication", nullptr, nullptr, "number", false},
    {"axis", "string", false, "Mirror plane normal in canonical rig space: x, y or z", "x", nullptr, "string", false},
    {"offset", "float", false, "Finite plane coordinate in rig units; actor placement does not change this coordinate", "0.", nullptr, "number", false},
    {"bone", "string", false, "One existing unpaired non-root source key", nullptr, nullptr, "string", false},
    {"name", "string", false, "New unprefixed valid bone name; canonical key is character_name", nullptr, nullptr, "string", false},
    {"source_side", "string", false, "left or right; defines pair orientation explicitly", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_create_mirrored_bone = {
    "rig.create_mirrored_bone", "rig",
    "Create one opposite non-root bone and its explicit symmetry pair",
    "One bone, not a subtree clone. Reflect source global rest and preserve handedness. Parent is its paired opposite parent when available, otherwise the same shared parent. Add symmetry metadata; anatomy roles/chains remain explicit, not guessed or copied. Existing indices preserved, one new slot, four representations/runtime/revision rebuilt and current selection becomes new key; one production undo/redo and native hierarchy/anatomy persistence. Shared owned/unweighted/meshless/clip-free gates apply. Errors include rig_mirror_invalid_side, rig_mirror_already_paired, rig_root_edit_blocked, invalid_bone_name, bone_name_conflict, rig_mirror_invalid_plane, rig_mirror_limit, rig_mirror_invalid_transform, unknown_bone, rig_edit_stale_revision and common edit/anatomy/scene lock errors.",
    "SceneWrite", "SceneWrite", false, "{ok:true}",
    "rig|create|mirrored|bone",
    "rig.mirror_rest|rig.get_anatomy|rig.get_next_bone_name",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_create_mirrored_bone, 7,
    true
};
static const MethodRegistration reg_rig_create_mirrored_bone(desc_rig_create_mirrored_bone);

static const MethodParam params_rig_create_pose_clip[] = {
    {"fps", "float", false, "Clip ticks per second, 1..240; does not change the scene FPS.", "24.", nullptr, "number", false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_create_pose_clip = {
    "rig.create_pose_clip", "rig",
    "Create and select an editable native bone-channel clip seeded with rest keys",
    "Requires an authoring-owned skeleton; mesh binding is optional. Creates canonical AnimationData bone channels at rest and selects the clip. Mutations require active pose mode and no render job. FPS controls clip ticks per second; rest transforms and weights are unchanged.",
    "write", "SceneWrite", true, "ok",
    "rig|create|pose|clip|FK|bone keys|authoring",
    "rig.set_mode|rig.get_pose_state|rig.preview_pose_locals|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_create_pose_clip, 3,
    true
};
static const MethodRegistration reg_rig_create_pose_clip(desc_rig_create_pose_clip);

static const MethodParam params_rig_create_rom_clip[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"scale", "float", false, "", "1.0", nullptr, "number", false},
    {"frames_per_motion", "integer", false, "", "12", nullptr, "number", false},
    {"fps", "float", false, "", "24.0", nullptr, "number", false},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_create_rom_clip = {
    "rig.create_rom_clip", "rig",
    "Bake the range-of-motion test into an editable rig clip",
    "Same motions as rig.preview_rom_test, keyed rest / peak / rest with frames_per_motion frames each (peak in the middle), so row.frame_peak in the preview report is where to look. Pose mode, matching rig_revision, no pending preview; replaces a same-name rig-authored clip in one undo step, imported names return rig_pose_clip_name_conflict.",
    "write", "SceneWrite", false, "ok; selects the new authored bone clip",
    "rig|create|rom|clip|range|motion|test|deformation|generate",
    "rig.preview_rom_test|rig.get_pose_state|rig.create_human_walk_clip",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_create_rom_clip, 6,
    true
};
static const MethodRegistration reg_rig_create_rom_clip(desc_rig_create_rom_clip);

static const MethodParam params_rig_delete_bone[] = {
    {"character", "string", false, "Owned rig name", nullptr, nullptr, "string", false},
    {"bone", "string", false, "Existing prefixed bone key", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_delete_bone = {
    "rig.delete_bone", "rig",
    "Delete one unweighted leaf bone and select its parent",
    "Owned, unskinned, clip-free rigs only. Uses one shared staged core and undo command; other rig selection/edit is blocked in scoped Rig Edit. Shared errors: unknown_character, unknown_bone, rig_not_owned, rig_edit_requires_unskinned, rig_edit_requires_no_clips, rig_edit_character_locked, rig_revision_overflow, scene_locked. Cross-rig references return rig_bone_external_reference. Root or non-leaf deletion is rejected (rig_root_edit_blocked, rig_delete_requires_leaf). Erases canonical node and BoneData entries; surviving scene bone indices stay stable. Native serialization and undo/redo preserve topology. No recursive deletion or weight transfer. Anatomy references are preserved/remapped. Reparent may return rig_anatomy_chain_disconnected; delete may return rig_bone_anatomy_referenced until metadata references are removed. Unskinned staging also scans actual canonical flat scene weight buffers for references to this rig hierarchy indices; references block with rig_edit_requires_unskinned even if weighted metadata is missing, including zero/invalid entries and extra rows. No weighted delete/remap/transfer is implemented.",
    "SceneWrite", "SceneWrite", true, "{ok: true}",
    "rig|delete|bone",
    "rig.list_bones|rig.set_mode|rig.rename_bone|rig.reparent_bone|rig.delete_bone",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_delete_bone, 2,
    true
};
static const MethodRegistration reg_rig_delete_bone(desc_rig_delete_bone);

static const MethodParam params_rig_derive_limb_hints[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"overwrite", "bool", false, "", "False", nullptr, "bool", false},
};
static const MethodDescriptor desc_rig_derive_limb_hints = {
    "rig.derive_limb_hints", "rig",
    "Fill limb bend hints and leg foot pivots in the rig anatomy (anatomy v8)",
    "Writes through set_anatomy, so it is one undoable step and persists in native projects. Without overwrite it only fills chains that have no record. Foot pivots (heel/ball/tip offsets from the leg chain's third bone, in its rest frame) come from the chain's toe and toe-tip joints; the heel sits behind the ankle by .3 of the ankle-to-ball distance; chains without toe joints are guessed from leg length and listed in pivots_estimated. Bend hints for humanoid legs/arms use the character forward measured from the feet (ankle to toe), never a fixed axis, so imported rigs facing any direction get knees forward and elbows back; forward_assumed=true means no leg had a toe joint and +Z was used. Other families keep their rest bend only when it is clearly readable (mid joint off the root-tip line by more than 2% of the chain length). IK controls copy the hint when they are created, so recreate controls afterwards; preview_human_walk reads hints and pivots directly and reports foot_pivots_source and foot_pivots_differ_from_toes (true after a refit that moved the toes: re-run with overwrite).",
    "write", "SceneWrite", false, "{character, foot_pivots_set[], bend_hints_set[], pivots_estimated[], forward[3], forward_assumed}",
    "rig|derive|limb|hints|anatomy|bend|hint|knee|elbow|pole|foot|pivot|heel|toe|walk|ik",
    "rig.get_anatomy|rig.set_anatomy|rig.create_controls|rig.preview_human_walk",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_derive_limb_hints, 2,
    true
};
static const MethodRegistration reg_rig_derive_limb_hints(desc_rig_derive_limb_hints);

static const MethodParam params_rig_edit_pose_key[] = {
    {"character", "string", true, "Active Pose character", nullptr, nullptr, "string", false},
    {"bone", "string", true, "Existing prefixed bone key", nullptr, nullptr, "string", false},
    {"channel", "string", true, "position or rotation", nullptr, "position|rotation", "string", false},
    {"source_frame", "int", true, "Exact source frame in 0..1000000", nullptr, nullptr, "number", false},
    {"target_frame", "int", true, "Destination frame in 0..1000000", nullptr, nullptr, "number", false},
    {"value", "array", false, "Optional [x,y,z] or [w,x,y,z]; null preserves value", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_rig_edit_pose_key = {
    "rig.edit_pose_key", "rig",
    "Move or replace one canonical authored bone key",
    "Edits AnimationData through one undoable pose command. Position keys are atomic XYZ vectors and rotation keys are normalized quaternions; Timeline tracks are disposable projections. Null value preserves the key value and changes only time. Destination collisions reject without mutation. A bone driven by timed IK at the source or destination rejects with rig_ik_use_control_keys_or_bake. Requires active Pose, selected editable clip and no pending preview/render job.",
    "write", "SceneWrite", true, "ok",
    "rig|edit|pose|key|curve|graph|timeline",
    "rig.insert_pose_keys|rig.remove_pose_keys|rig.get_pose_state",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_edit_pose_key, 6,
    true
};
static const MethodRegistration reg_rig_edit_pose_key(desc_rig_edit_pose_key);

static const MethodParam params_rig_get_anatomy[] = {
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_anatomy = {
    "rig.get_anatomy", "rig",
    "Read canonical rig anatomy roles, symmetry pairs, chains and fit rules",
    "Returns version 1 anatomy schema. Old projects default to custom family and empty arrays. Read works for any known model; setting requires an owned unskinned clip-free rig. Family is a semantic tag, not auto-rig generation.",
    "Read", "Read", false, "Versioned anatomy object; v7 may include fit_rules and control_rig definitions",
    "rig|get|anatomy",
    "rig.set_anatomy|rig.list_bones",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_anatomy, 1,
    true
};
static const MethodRegistration reg_rig_get_anatomy(desc_rig_get_anatomy);

static const MethodParam params_rig_get_binding[] = {
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_binding = {
    "rig.get_binding", "rig",
    "Report canonical bound part identities and current presence for a rig",
    "Read-only authoring binding registry, not imported skin inventory. Returns character, bound, algorithm (nearest_segment, anatomical_capsule_v1 or null), parts[{mesh,present}], rig_revision. anatomical_capsule_v1 also returns persisted envelope_settings. Uses exact persisted names; ownership takes precedence over original source hierarchy. Deleted/missing parts remain recorded with present=false. Errors unknown_character, api_not_bound, scene_locked, rig_bind_failed. Python rt.rig.get_binding(character).",
    "Read", "Read", false, "RigMeshBindingInfo",
    "rig|get|binding",
    "rig.preview_bind|rig.bind_mesh|rig.weight_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_binding, 1,
    true
};
static const MethodRegistration reg_rig_get_binding(desc_rig_get_binding);

static const MethodParam params_rig_get_bone_envelope[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"bone", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_bone_envelope = {
    "rig.get_bone_envelope", "rig",
    "Read the resolved tapered envelope profile for one bone segment",
    "Returns a stored per-bone override or category-derived defaults. Radii are fractions of canonical character height; start/end extensions are fractions of bone length. Detailed humanoid digit roles default to 30% of extremity_radius, clamped to .005, so closely spaced fingers do not inherit a palm-sized capsule. The bone must own an outgoing deforming segment.",
    "read", "Read", false, "Bone profile, override flag and rig revision",
    "rig|get|bone|envelope|weights|profile|read",
    "rig.apply_bone_envelope|rig.set_envelope_overlay|rig.get_weight_map",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_bone_envelope, 2,
    true
};
static const MethodRegistration reg_rig_get_bone_envelope(desc_rig_get_bone_envelope);

static const MethodParam params_rig_get_controls[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_rig_get_controls = {
    "rig.get_controls", "rig",
    "Inspect owned bound-rig IK, chain and aim controls",
    "Owned bound rig, no render job. Rows report solver, bones, root/mid/tip keys, enabled, blend, contact, target_world, pole_world, tip_world, target_error_world, aim_error_degrees, aim_axis/up_axis, orientation state, spline state/guide, length_actor and placement-scaled length_world. Each row has a display descriptor with semantic, side/color role and target/pole/FK shape, level, scale and channel metadata. The top-level display_contract version 2 declares hybrid_anatomical_clamped visual sizing from length_world, a screen_constant_minimum hit space, Primary/Secondary/Deform levels, built-in shape/color vocabularies and the contact marker. Presentation is derived by the shared RigControlDisplay core from canonical anatomy roles. Two-bone rows also report root/mid fk_handles in world space. Display data does not alter solver state or deform bones. Residual is measured after IK blend and joint rules. Limb definitions persist in anatomy v3, full chains in v4 and aim controls in v5; runtime handle selection is transient. Position contacts apply to limb/chain controls. Timed target keys and bake support all solver types.",
    "read", "Read", false, "character, rig_revision, controls, display_contract, selected_control, handle, coordinate_space, contact_kind, target_keys",
    "rig|get|controls|pose|IK|FK|contact",
    "rig.create_controls|rig.create_chain_control|rig.create_aim_control|rig.select_control|rig.set_ik_target|rig.set_ik_fk|rig.match_ik_to_fk|rig.match_fk_to_ik|rig.set_ik_contact|rig.get_pose_state",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_controls, 1,
    true
};
static const MethodRegistration reg_rig_get_controls(desc_rig_get_controls);

static const MethodParam params_rig_get_driven_controls[] = {
    {"character", "string", true, "Rig character name", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_driven_controls = {
    "rig.get_driven_controls", "rig",
    "Read the data-driven scalar control rig attached to a skeleton",
    "Read-only. Returns persisted control definitions including display anchor/shape, range/default and explicit local-axis bone drivers. Definitions are template-independent; owned custom rigs may author them through anatomy v7.",
    "Read", "Read", false, "{character,rig_revision,controls:[RigDrivenControl]}",
    "rig|get|driven|controls|control rig|scalar controls|authoring",
    "rig.get_anatomy|rig.preview_control_values|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_driven_controls, 1,
    true
};
static const MethodRegistration reg_rig_get_driven_controls(desc_rig_get_driven_controls);

static const MethodDescriptor desc_rig_get_envelope_overlay = {
    "rig.get_envelope_overlay", "rig",
    "Read the transient viewport envelope-overlay state",
    "Read-only transient view state. The overlay is not saved in native projects and does not change skin weights. Capsule geometry is evaluated from the current displayed skeleton pose while radii remain fractions of canonical rest height.",
    "read", "Read", false, "Visibility, character and current torso/limb/extremity radius and falloff values",
    "rig|get|envelope|overlay|weights|viewport|read",
    "rig.set_envelope_overlay|rig.preview_envelope_weights|rig.get_binding",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rig_get_envelope_overlay(desc_rig_get_envelope_overlay);

static const MethodParam params_rig_get_fit_setup[] = {
    {"character", "string", false, "Owned unskinned clip-free rig name", nullptr, nullptr, "string", false},
    {"mesh", "string", false, "Exact flat mesh node name or model:<importName> group target", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_fit_setup = {
    "rig.get_fit_setup", "rig",
    "Prepare read-only coarse alignment and 2D landmark editing data",
    "Uses canonical flat mesh preflight and actual rest hierarchy plus actor placement. Produces height/center-based coarse world-space positions and at most 8192 mesh samples. Joint rows report fit_editable and fit_group. Anatomy v6 fit_rules mark deterministic derived joints; clients edit guides while preview_fit recomputes derived positions. Requires editable owned rig and finite volumetric unskinned mesh. +Y up / +Z forward and rest pose require user confirmation. Draft landmarks are request data, not persisted authoring state.",
    "Read", "Read", false, "RigFitSetup",
    "rig|get|fit|setup",
    "rig.preflight|rig.preview_fit",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_fit_setup, 2,
    true
};
static const MethodRegistration reg_rig_get_fit_setup(desc_rig_get_fit_setup);

static const MethodParam params_rig_get_ik_channels[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_rig_get_ik_channels = {
    "rig.get_ik_channels", "rig",
    "Inspect persistent IK keys and contact intervals in the selected clip",
    "Active owned bound Pose, no render job, selected editable clip required. Version 1/2 schema (v2 adds spline_enabled and two spline_world points), seconds, world-space target/pole/unit quaternion [w,x,y,z], orientation_enabled, enabled and blend. Contacts [start,end) override keys; live controls override saved channels temporarily. Saved channels evaluate in authored playback as well as Pose.",
    "read", "Read", false, "ok",
    "rig|get|ik|channels|pose|IK|timeline|contact|bake",
    "rig.get_ik_channels|rig.insert_ik_key|rig.set_ik_contact_interval|rig.bake_ik_channels",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_ik_channels, 1,
    true
};
static const MethodRegistration reg_rig_get_ik_channels(desc_rig_get_ik_channels);

static const MethodDescriptor desc_rig_get_joint_limit_overlay = {
    "rig.get_joint_limit_overlay", "rig",
    "Inspect transient active-joint axes and limits display/edit settings",
    "Read-only transient session state, not project metadata. Detailed axes/limits display is scoped to the active joint. It does not enable or disable joint enforcement. No envelope display is included.",
    "read", "Read", false, "visible, edit, scope=active_joint",
    "rig|get|joint|limit|overlay|limits|viewport",
    "rig.set_joint_limit_overlay|rig.get_joint_limit_view",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rig_get_joint_limit_overlay(desc_rig_get_joint_limit_overlay);

static const MethodParam params_rig_get_joint_limit_view[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"bone", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_joint_limit_view = {
    "rig.get_joint_limit_view", "rig",
    "Inspect the selected joint's rest-relative rotation frame, limits and IK/FK state",
    "Read-only, no render job. Full bone keys required. neutral_world is the current parent joint global composed with canonical local rest rotation, anchored at the current joint origin; joint_world is the actual evaluated joint transform. Both are row-major 16-float world matrices, independent of inverse skin offsets. Angles in degrees use the same rest-relative swing/twist convention as joint rules; IK-driven state follows active Pose controls. Imported rigs can be inspected but mutations require ownership. Missing hierarchy/parent or unstable transform fails explicitly. No envelope or skin weight editing is implied.",
    "read", "Read", false, "character, bone, rig_revision, owned, has_rule, rule, neutral_world, joint_world, twist_degrees, swing_degrees, outside_limits, ik_driven, pose_source, limit_space",
    "rig|get|joint|limit|view|limits|overlay|hinge|ball|IK|FK",
    "rig.get_joint_profile|rig.set_joint_limits|rig.set_joint_limit_overlay",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_joint_limit_view, 2,
    true
};
static const MethodRegistration reg_rig_get_joint_limit_view(desc_rig_get_joint_limit_view);

static const MethodParam params_rig_get_joint_profile[] = {
    {"character", "string", false, "Exact character name from rig.list_characters.", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_joint_profile = {
    "rig.get_joint_profile", "rig",
    "Read persistent rest-relative joint rules and rig revision",
    "Profile schema version 1: joints array of bone/type/enabled/lock_translation/axis/minimum/maximum/swing. Defaults: free, disabled, lock_translation true, unit axis [1,0,0], twist range [-180,180], swing 180 degrees. Types free/hinge/ball/fixed. Axis is in the joint rest-relative local frame. Ranges must contain neutral zero; no stretch or anatomical certainty is implied. Enabled rules project previews and authored playback; Auto Key records the constrained pose. A fully blocked changed request applies as a successful no-op with no keys/history. Read get_pose_state.limit_hits for projected bones. Queries are read-only; suggestions remain disabled. Set requires owned rig and current nonnegative rig_revision, rejects active Pose preview/render job, preserves rest/weights/clip keys, increments rig revision and is undoable. Native anatomy uses version 2 when rules exist, version 1 otherwise. IK integration, soft limits, elliptical cones and muscle deformation remain later work.",
    "read", "Read", false, "JointProfileState",
    "rig|get|joint|profile|anatomy|limits|hinge|swing twist|constraints",
    "rig.get_joint_profile|rig.suggest_joint_profile|rig.set_joint_profile|rig.get_pose_state|rig.preview_pose_locals",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_joint_profile, 1,
    true
};
static const MethodRegistration reg_rig_get_joint_profile(desc_rig_get_joint_profile);

static const MethodParam params_rig_get_mirrored_landmarks[] = {
    {"character", "string", false, "Owned meshless, unweighted, clip-free rig name", nullptr, nullptr, "string", false},
    {"rig_revision", "float", false, "Expected revision from rig.list_bones; stale operations reject before publication", nullptr, nullptr, "number", false},
    {"axis", "string", false, "Mirror plane normal in canonical rig space: x, y or z", "x", nullptr, "string", false},
    {"offset", "float", false, "Finite plane coordinate in rig units; actor placement does not change this coordinate", "0.", nullptr, "number", false},
    {"landmarks", "any", false, "Complete finite world XYZ map for every canonical hierarchy node", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_rig_get_mirrored_landmarks = {
    "rig.get_mirrored_landmarks", "rig",
    "Return a mirrored copy of a world-space fitting landmark draft",
    "Read-only; returns a new complete map, leaving scene/history/selection and input unchanged. Uses the same anatomy pairing and plane service as rest editing; world reflection is actor * rig reflection * inverse(actor), including translated/rotated/scaled actors. Reflects request source positions, not rest defaults. Bounds containment and zero-length validation remain in preview_fit/commit_fit, so drafts can be manually corrected before Apply. Alignment live mirror and directional buttons call this API; UI starts X offset at mesh bounds center converted to rig space. Named errors include rig_mirror_invalid_plane, rig_mirror_invalid_direction, rig_mirror_limit, rig_mirror_unpaired_bone, rig_mirror_ambiguous_pair, rig_mirror_no_pairs, rig_selection_empty, rig_selection_duplicate_bone, unknown_bone, rig_edit_stale_revision, rig_mirror_invalid_transform and shared anatomy/edit/scene lock errors. Also rig_fit_incomplete_landmarks, rig_fit_invalid_landmark and rig_mirror_failed.",
    "Read", "Read", false, "map<bone,array<float,3>>",
    "rig|get|mirrored|landmarks",
    "rig.get_fit_setup|rig.preview_fit|rig.commit_fit|rig.mirror_rest",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_mirrored_landmarks, 5,
    true
};
static const MethodRegistration reg_rig_get_mirrored_landmarks(desc_rig_get_mirrored_landmarks);

static const MethodDescriptor desc_rig_get_mode = {
    "rig.get_mode", "rig",
    "Read transient viewport rig interaction mode and locked character",
    " Pose mode is supported for owned bound rigs. Scene exits Pose and clears transient overrides; Edit requires exiting Pose first.",
    "Read", "Read", false, "{mode: scene|edit, character: string}",
    "rig|get|mode",
    "rig.set_mode",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rig_get_mode(desc_rig_get_mode);

static const MethodParam params_rig_get_next_bone_name[] = {
    {"seed", "string", false, "ASCII authored name seed; defaults to Joint1", "Joint1", nullptr, "string", false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_next_bone_name = {
    "rig.get_next_bone_name", "rig",
    "Suggest a free authored bone name for an editable owned rig",
    "Returns seed unchanged when free; otherwise increments its trailing integer (or appends 1). Checks canonical hierarchy and global BoneData keys. Read-only suggestion does not reserve the name. Errors include invalid_bone_name, bone_name_exhausted and shared rig eligibility errors.",
    "Read", "Read", false, "string",
    "rig|get|next|bone|name",
    "rig.add_bone",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_next_bone_name, 2,
    true
};
static const MethodRegistration reg_rig_get_next_bone_name(desc_rig_get_next_bone_name);

static const MethodParam params_rig_get_next_name[] = {
    {"seed", "string", false, "", "Rig", nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_next_name = {
    "rig.get_next_name", "rig",
    "Suggest a collision-free scene rig name from an ASCII seed",
    "Uses the same scene/prefix/global bone/flat mesh name collision checks as rig.create. Returns seed if free, otherwise seed1, seed2, etc. Does not reserve names. Creation of multiple rigs is supported; creation/naming require Scene mode. Errors: invalid_rig_name, rig_name_exhausted, rig_edit_active, scene_locked.",
    "Read", "Read", false, "string",
    "rig|get|next|name",
    "rig.create",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_next_name, 1,
    true
};
static const MethodRegistration reg_rig_get_next_name(desc_rig_get_next_name);

static const MethodDescriptor desc_rig_get_overlay_visible = {
    "rig.get_overlay_visible", "rig",
    "Read whether the skeleton viewport overlay is enabled",
    "Works with skeleton-only and meshless animated imports. Selection/overlay are transient view state, not authoring edits; no undo. Names are import-prefixed. Joint world transforms are row-major 16 floats from evaluated hierarchy globals, never skin-offset matrices. pose_source is bind, graph, controller or ozz. Bind fallback is explicit per node. Independent skeleton root-motion placement and bind/pose editing are subsequent roadmap work.",
    "read", "Read", false, "bool",
    "rig|get|overlay|visible|skeleton|joint|meshless",
    "rig.list_characters|rig.list_bones|rig.select_bone|rig.get_selected_bone",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rig_get_overlay_visible(desc_rig_get_overlay_visible);

static const MethodParam params_rig_get_pose_coverage[] = {
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_pose_coverage = {
    "rig.get_pose_coverage", "rig",
    "Read flat bound-mesh weight coverage without changing weights",
    "Requires an authoring-owned skeleton. Meshless rigs return skeleton pose capability with no deformation coverage; bound rigs additionally report flat mesh influence coverage. Read-only.",
    "read", "Read", false, "PoseCoverage",
    "rig|get|pose|coverage|FK|bone keys|authoring",
    "rig.set_mode|rig.get_pose_state|rig.preview_pose_locals|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_pose_coverage, 1,
    true
};
static const MethodRegistration reg_rig_get_pose_coverage(desc_rig_get_pose_coverage);

static const MethodParam params_rig_get_pose_state[] = {
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_pose_state = {
    "rig.get_pose_state", "rig",
    "Read the evaluated local pose, editable clips and rig revision",
    "Requires an authoring-owned skeleton; mesh binding is optional. Reports the evaluated local pose, editable clips, rig revision, constraint hits and keyed_bones_at_frame for the selected clip/current frame. Matrices are row-major rigid local transforms. Rest transforms and skin weights are unchanged.",
    "read", "Read", false, "PoseState",
    "rig|get|pose|state|FK|bone keys|authoring",
    "rig.set_mode|rig.get_pose_state|rig.preview_pose_locals|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_pose_state, 1,
    true
};
static const MethodRegistration reg_rig_get_pose_state(desc_rig_get_pose_state);

static const MethodParam params_rig_get_pose_view[] = {
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_pose_view = {
    "rig.get_pose_view", "rig",
    "Read requested and effective evaluation view for one rig",
    "effective_mode is rest while scoped Rig Edit owns this character; requested mode is preserved for leaving Edit. Transient default is animated. On import/native reopen, valid skinned characters default to Rest; meshless clips retain prior animated defaults. Explicit per-character views are preserved during append/reinitialization. Rest graphs are excluded from autonomous viewport wake and file-animation reset scheduling. Select animated explicitly to resume existing animation.",
    "Read", "Read", false, "{mode: rest|animated, effective_mode: rest|animated}",
    "rig|get|pose|view",
    "rig.set_pose_view",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_pose_view, 1,
    true
};
static const MethodRegistration reg_rig_get_pose_view(desc_rig_get_pose_view);

static const MethodParam params_rig_get_scene_transform[] = {
    {"character", "string", false, "Owned meshless rig name", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_scene_transform = {
    "rig.get_scene_transform", "rig",
    "Read the independent placement matrix of an owned meshless rig",
    "Returns actor placement separately from canonical local rest, sampled joint globals and clips. Available in Scene and Rig Edit. Imported/weighted rigs are not supported by this owned placement service. Errors: unknown_character, rig_placement_requires_meshless_unskinned, scene_locked. Actor placement may include positive uniform scale.",
    "Read", "Read", false, "number[16] (row-major)",
    "rig|get|scene|transform",
    "rig.set_scene_transform|rig.list_bones",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_scene_transform, 1,
    true
};
static const MethodRegistration reg_rig_get_scene_transform(desc_rig_get_scene_transform);

static const MethodDescriptor desc_rig_get_selected_bone = {
    "rig.get_selected_bone", "rig",
    "Read the currently selected skeleton node or null when selection is absent or stale",
    "Works with skeleton-only and meshless animated imports. Selection/overlay are transient view state, not authoring edits; no undo. Names are import-prefixed. Joint world transforms are row-major 16 floats from evaluated hierarchy globals, never skin-offset matrices. pose_source is bind, graph, controller or ozz. Bind fallback is explicit per node. Independent skeleton root-motion placement and bind/pose editing are subsequent roadmap work. Returns active joint of multi-selection; rig.get_selection returns full selection set.",
    "read", "Read", false, "BoneView|null",
    "rig|get|selected|bone|skeleton|joint|meshless|overlay",
    "rig.list_characters|rig.list_bones|rig.select_bone|rig.get_selected_bone",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rig_get_selected_bone(desc_rig_get_selected_bone);

static const MethodDescriptor desc_rig_get_selection = {
    "rig.get_selection", "rig",
    "Read the canonical selection set, active joint and pivot preference",
    "Read-only shared scene selection. bones are unique keys in canonical skeleton order. Empty/absent/stale active yields empty character/active/bones. Missing members are excluded; legacy single active is fallback when older authoring operations changed identity. pivot active or center; choice is transient and remains when selection clears. Active joint drives inspector/gizmo orientation and selected-bone weight map; other selected joints retain highlight. Native save does not persist selection, reopening clears it via existing clearSelection. Errors api_not_bound, scene_locked, rig_selection_failed. Python rt.rig.get_selection(). anchor is the normalized valid range anchor or active fallback; restore via select_bones anchor parameter.",
    "Read", "Read", false, "{character,bones,active,anchor,pivot}",
    "rig|get|selection",
    "rig.select_bones|rig.get_selected_bone|rig.set_selection_pivot",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rig_get_selection(desc_rig_get_selection);

static const MethodParam params_rig_get_template[] = {
    {"template_id", "string", false, "", nullptr, "['root', 'chain3', 'humanoid', 'humanoid_detailed', 'quadruped', 'insect6', 'avian']", "string", false},
    {"height", "float", false, "Positive finite layout height, <=10000; default 1.8", "1.8", nullptr, "number", false},
};
static const MethodDescriptor desc_rig_get_template = {
    "rig.get_template", "rig",
    "Read a scaled template hierarchy and anatomy without creating scene state",
    "Calls the same template builder as rig.create; returned keys use Template_ prefix for inspection. Hierarchy/anatomy serialization contains the canonical hierarchy and anatomy; actual creation uses the requested character prefix. All joints have identity rest rotation, unit scale and template positions. Height is ground-origin to highest joint endpoint, in scene units; insect height includes antennae. No scene/history/selection/runtime mutations. Errors: unknown_rig_template, invalid_rig_height, invalid_rig_template_definition and anatomy validation errors. template_version is recipe provenance: humanoid is v3, humanoid_detailed and quadruped/insect6 are v2; avian/root/chain3 are v1. The 70-joint detailed humanoid adds three spine joints, two neck joints and paired digits. Anatomy v6 fit_rules identify deterministic joints derived between editable guides. Read and create use identical recipes.",
    "Read", "Read", false, "{template_id,template_version,height,nodeHierarchy,anatomy}",
    "rig|get|template",
    "rig.list_templates|rig.create|rig.get_anatomy",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_template, 2,
    true
};
static const MethodRegistration reg_rig_get_template(desc_rig_get_template);

static const MethodParam params_rig_get_weight_map[] = {
    {"bone", "string", false, "", nullptr, nullptr, "string", false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
    {"mesh", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_get_weight_map = {
    "rig.get_weight_map", "rig",
    "Read a selected bone scalar weight field in canonical flat vertex order",
    "Exact individual mesh, character and unique bone key required. Shared RigWeights::boneWeightField reads actual DNA skin_weights; verifies unique canonical ownership (authored binding registry takes precedence), hierarchy membership and unambiguous forward bone index. Missing/empty rows contribute zero; matching duplicate entries sum in double; nonfinite/negative matching values are excluded and counted in invalid_entries. Display values clamp to [0,1], no stored weight normalization/repair or sculpt-mask mutation. Reports mesh, character, bone, bone_index, vertex_count, values, invalid_entries, display_clamped=true. Max 2M vertices. Unknown bone/owner/index/foreign errors: unknown_bone, rig_weight_map_unverified_owner, rig_weight_map_foreign_character, rig_weight_map_invalid_index; limit rig_weight_map_limit; exact mesh errors propagate; api_not_bound, scene_locked, rig_weight_map_failed. Numeric/index diagnostics remain rig.weight_stats, this display map is not a contract/deformation certificate. Python rt.rig.get_weight_map(mesh,character,bone).",
    "Read", "Read", false, "BoneWeightMap",
    "rig|get|weight|map",
    "rig.get_weights|rig.weight_stats|rig.set_weight_map_visible",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_weight_map, 3,
    true
};
static const MethodRegistration reg_rig_get_weight_map(desc_rig_get_weight_map);

static const MethodDescriptor desc_rig_get_weight_map_visible = {
    "rig.get_weight_map_visible", "rig",
    "Read the transient selected-bone weight tint toggle",
    "Same inspector/script/IPC ViewState flag. Defaults false, remains independent of bone overlay visibility and sculpt mask visibility. No mutation/history. Error api_not_bound. Python rt.rig.get_weight_map_visible().",
    "Read", "Read", false, "bool",
    "rig|get|weight|map|visible",
    "rig.set_weight_map_visible",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rig_get_weight_map_visible(desc_rig_get_weight_map_visible);

static const MethodParam params_rig_get_weights[] = {
    {"object", "string", false, "Exact individual flat mesh nodeName", nullptr, nullptr, "string", false},
    {"vertex", "float", false, "Zero-based canonical flat vertex index; nonnegative", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_rig_get_weights = {
    "rig.get_weights", "rig",
    "Read one canonical flat vertex influence list with bone identities",
    "Read-only stored TriangleMesh/DNA skin_weights row, exact individual mesh nodeName only. object parameter names the mesh, vertex is a zero-based nonnegative integer in canonical flat vertex order (not a face/corner selection). Preserves influence order/values, never normalizes. influences records bone_index, unique bone name (null if unknown/ambiguous), weight (null for nonfinite stored values), value_valid, index_known, index_ambiguous, belongs_to_character (null when ownership or index cannot be established). weight_sum includes finite positive values with nonnegative IDs, matching weight_stats finite-sum semantics; values_valid does not certify normalization, duplicate/limit rules or index ownership. Empty/missing row yields empty influences and sum 0; weight_row_present distinguishes them. Reports resolved/unresolved/ambiguous ownership and character, using same core as weight_stats. Nonfinite values are null for safe JSON parity; no scene/rest/pose/selection/history mutation. IPC requires object string and nonnegative integer vertex; bool/float/negative shape errors invalid_parameter. Python uses typed object string/uint64 vertex and may raise binding conversion errors for invalid types or negative/outside uint64 inputs. Shared service errors: invalid_mesh_name, unknown_mesh, ambiguous_mesh_name, mesh_has_no_geometry, rig_vertex_out_of_range, rig_get_weights_failed, api_not_bound, scene_locked. Python rt.rig.get_weights(object, vertex). Initial authored binding registry takes precedence over original source hierarchy/membership; preserves correct owner after multipart binding and native reopen.",
    "Read", "Read", false, "VertexSkinWeights",
    "rig|get|weights",
    "rig.weight_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_get_weights, 2,
    true
};
static const MethodRegistration reg_rig_get_weights(desc_rig_get_weights);

static const MethodParam params_rig_insert_ik_key[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"control", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_insert_ik_key = {
    "rig.insert_ik_key", "rig",
    "Key the effective limb IK control at the current frame",
    "Requires active owned bound Pose, no preview/render job, selected editable clip and matching rig_revision. Captures effective handles/blend/orientation/enabled, replacing an existing key at the same time. Before first key no control; after last hold; positions/pole/blend linear, orientation slerp, spline points linear when both keys carry them, orientation/spline activation stepped; IK ramps between enabled endpoints with positive interpolated blend. Time is frame/Pose fps; clip duration extends. Live override for this limb clears. One undo step, native persistence. Max 256 channels/10000 keys+contacts. Errors: rig_pose_clip_required, rig_ik_unknown_control, rig_edit_stale_revision, rig_pose_time_limit.",
    "write", "SceneWrite", false, "ok",
    "rig|insert|ik|key|pose|IK|timeline|contact|bake",
    "rig.get_ik_channels|rig.insert_ik_key|rig.set_ik_contact_interval|rig.bake_ik_channels",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_insert_ik_key, 3,
    true
};
static const MethodRegistration reg_rig_insert_ik_key(desc_rig_insert_ik_key);

static const MethodParam params_rig_insert_pose_keys[] = {
    {"bones", "array", false, "", nullptr, nullptr, "string[]", false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_insert_pose_keys = {
    "rig.insert_pose_keys", "rig",
    "Insert or replace position and quaternion keys for explicit bones at the current frame",
    "Requires an authoring-owned skeleton; mesh binding is optional. Inserts canonical position/quaternion keys at the current frame without changing rest or weights. When the selected clip has timed IK, driven bone insertion fails rig_ik_use_control_keys_or_bake; use insert_ik_key or bake_ik_channels.",
    "write", "SceneWrite", true, "ok",
    "rig|insert|pose|keys|FK|bone keys|authoring",
    "rig.set_mode|rig.get_pose_state|rig.preview_pose_locals|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_insert_pose_keys, 2,
    true
};
static const MethodRegistration reg_rig_insert_pose_keys(desc_rig_insert_pose_keys);

static const MethodParam params_rig_list_bones[] = {
    {"character", "string", false, "Import name from rig.list_characters", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_list_bones = {
    "rig.list_bones", "rig",
    "Inspect skeleton joints and helper nodes with their current world transforms",
    "Works with skeleton-only and meshless animated imports. Selection/overlay are transient view state, not authoring edits; no undo. Names are import-prefixed. Joint world transforms are row-major 16 floats from evaluated hierarchy globals, never skin-offset matrices. pose_source is bind, graph, controller or ozz. Bind fallback is explicit per node. Independent skeleton root-motion placement and bind/pose editing are subsequent roadmap work. Rows now include local_rest_transform, authoring_owned, rig_revision, template_id and separate in_bonedata/in_skeleton_nodes/in_node_hierarchy/in_ozz_skeleton flags. scene_transform reports actor placement; owned meshless world_transform includes it. Scene selection of any joint can place its entire owned rig. template_version is saved recipe provenance; legacy missing versions are 1.",
    "read", "Read", false, "BoneView[]",
    "rig|list|bones|skeleton|joint|meshless|overlay",
    "rig.list_characters|rig.list_bones|rig.select_bone|rig.get_selected_bone",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_list_bones, 1,
    true
};
static const MethodRegistration reg_rig_list_bones(desc_rig_list_bones);

static const MethodDescriptor desc_rig_list_characters = {
    "rig.list_characters", "rig",
    "List imports containing a skeleton, including rigs without mesh or clips",
    "Works with skeleton-only and meshless animated imports. Selection/overlay are transient view state, not authoring edits; no undo. Names are import-prefixed. Joint world transforms are row-major 16 floats from evaluated hierarchy globals, never skin-offset matrices. pose_source is bind, graph, controller or ozz. Bind fallback is explicit per node. Independent skeleton root-motion placement and bind/pose editing are subsequent roadmap work.",
    "read", "Read", false, "string[]",
    "rig|list|characters|skeleton|joint|meshless|overlay",
    "rig.list_characters|rig.list_bones|rig.select_bone|rig.get_selected_bone",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rig_list_characters(desc_rig_list_characters);

static const MethodDescriptor desc_rig_list_fit_targets = {
    "rig.list_fit_targets", "rig",
    "List individual flat mesh and multipart imported-character targets for manual fitting",
    "Individual targets are exact flat node names. Multipart groups use model:<importName> and include canonical flat scene meshes associated via model flat members or exact NodeHierarchy keys. Groups preserve separate scene parts; all are sampled into a temporary world-space diagnostic flat snapshot, never inserted into scene or bound. No subset filtering yet; choose an individual body mesh when accessories affect bounds. Existing skin on any group part blocks owned unskinned fitting.",
    "Read", "Read", false, "[{target,label,kind,part_count}]",
    "rig|list|fit|targets",
    "rig.preflight|rig.get_fit_setup",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rig_list_fit_targets(desc_rig_list_fit_targets);

static const MethodDescriptor desc_rig_list_templates = {
    "rig.list_templates", "rig",
    "List shared rig template catalogue with anatomy family, version and joint counts",
    "Read-only, scene-independent catalogue: root, chain3, humanoid, humanoid_detailed, quadruped, insect6 and avian. Layout is +Y up, +Z forward, +X character-left. default_height is a UI suggestion; rig.create/get_template retain height=1.8 historical default unless supplied. Templates are rest skeleton layouts with neutral rotations; fitting, binding and control creation remain explicit later operations. Humanoid basic v3 has 27 joints; humanoid_detailed v2 has 70 joints with denser spine/neck and paired digits. Its anatomy fit_rules derive intermediate spine, neck and phalanx positions from editable guides. Existing saved rigs retain their concrete hierarchy.",
    "Read", "Read", false, "[{template_id,template_version,label,family,joint_count,default_height,up_axis,forward_axis,left_axis}]",
    "rig|list|templates",
    "rig.get_template|rig.create",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_rig_list_templates(desc_rig_list_templates);

static const MethodParam params_rig_match_fk_to_ik[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"control", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_match_fk_to_ik = {
    "rig.match_fk_to_ik", "rig",
    "Bake a visible two-bone IK result into FK and switch fully to FK",
    "Active owned bound Pose, no render job, matching revision. Only canonical two-bone limb controls are accepted. Copies the achieved root/mid/tip local rotations into the FK input, clears contact and disables IK, preserving the visible pose. Apply commits through the shared pose transaction; Cancel restores the prior state. Chain/aim controls fail rig_ik_match_requires_two_bone.",
    "write", "SceneWrite", false, "ok; transient pose preview",
    "rig|match|fk|to|ik|pose|IK|FK|snap",
    "rig.get_controls|rig.match_ik_to_fk|rig.apply_pose_preview|rig.cancel_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_match_fk_to_ik, 3,
    true
};
static const MethodRegistration reg_rig_match_fk_to_ik(desc_rig_match_fk_to_ik);

static const MethodParam params_rig_match_ik_to_fk[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"control", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_match_ik_to_fk = {
    "rig.match_ik_to_fk", "rig",
    "Match a two-bone IK control to the visible FK pose and switch fully to IK",
    "Active owned bound Pose, no render job, matching revision. Only canonical two-bone limb controls are accepted. Captures the visible tip position, bend plane and world tip orientation, disables contact, enables orientation hold and switches to full IK without changing the visible pose. Apply commits through the shared pose transaction; Cancel restores the prior state. Chain/aim controls fail rig_ik_match_requires_two_bone.",
    "write", "SceneWrite", false, "ok; transient pose preview",
    "rig|match|ik|to|fk|pose|IK|FK|snap",
    "rig.get_controls|rig.match_fk_to_ik|rig.apply_pose_preview|rig.cancel_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_match_ik_to_fk, 3,
    true
};
static const MethodRegistration reg_rig_match_ik_to_fk(desc_rig_match_ik_to_fk);

static const MethodParam params_rig_mirror_pose[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"bones", "array", true, "", nullptr, nullptr, "string[]", false},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", false},
    {"direction", "string", false, "", "selected", nullptr, "string", false},
    {"axis", "string", false, "", "x", nullptr, "string", false},
};
static const MethodDescriptor desc_rig_mirror_pose = {
    "rig.mirror_pose", "rig",
    "Preview paired rest-relative FK motion on the opposite side",
    "Active owned bound Pose, no render job or pending preview; switch IK to FK first. Copies local rest-relative motion through joint rest orientation bases across actor-local x/y/z, preserving target rest origins/lengths. Uses anatomy pairs, no name guessing. selected requires one side per pair; both sides fail rig_mirror_ambiguous_pair. Directional copy with empty bones selects all pairs. Apply commits one history step, Auto Key writes changed channels; Cancel discards preview. Matching nonnegative revision required.",
    "write", "SceneWrite", false, "ok; transient preview",
    "rig|mirror|pose|FK",
    "rig.get_anatomy|rig.apply_pose_preview|rig.cancel_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_mirror_pose, 5,
    true
};
static const MethodRegistration reg_rig_mirror_pose(desc_rig_mirror_pose);

static const MethodParam params_rig_mirror_rest[] = {
    {"character", "string", false, "Owned meshless, unweighted, clip-free rig name", nullptr, nullptr, "string", false},
    {"rig_revision", "float", false, "Expected revision from rig.list_bones; stale operations reject before publication", nullptr, nullptr, "number", false},
    {"axis", "string", false, "Mirror plane normal in canonical rig space: x, y or z", "x", nullptr, "string", false},
    {"offset", "float", false, "Finite plane coordinate in rig units; actor placement does not change this coordinate", "0.", nullptr, "number", false},
};
static const MethodDescriptor desc_rig_mirror_rest = {
    "rig.mirror_rest", "rig",
    "Copy mirrored paired rest transforms in one canonical rig edit",
    "Uses anatomy symmetry metadata, never bone-name guessing. Axis/offset are rig-space coordinates. Reflect immutable source joint globals and reflect a basis axis to preserve proper handedness, then solve target locals against updated parents; selected parent/child targets receive reflection once. Untargeted descendants inherit their parent changes. Targets become current selection. Stable existing indices, all derived representations/revision/runtime refresh and one production undo/redo; no new geometry/weights. Rejects weighted/bound/imported/non-owned rigs, clips, stale revision and no-op. Selected both sides of a pair is ambiguous; directional mode filters requested side, [] copies all pairs. Named errors include rig_mirror_invalid_plane, rig_mirror_invalid_direction, rig_mirror_limit, rig_mirror_unpaired_bone, rig_mirror_ambiguous_pair, rig_mirror_no_pairs, rig_selection_empty, rig_selection_duplicate_bone, unknown_bone, rig_edit_stale_revision, rig_mirror_invalid_transform and shared anatomy/edit/scene lock errors.",
    "SceneWrite", "SceneWrite", false, "{ok:true}",
    "rig|mirror|rest",
    "rig.get_anatomy|rig.get_mirrored_landmarks|rig.create_mirrored_bone",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_mirror_rest, 4,
    true
};
static const MethodRegistration reg_rig_mirror_rest(desc_rig_mirror_rest);

static const MethodParam params_rig_preflight[] = {
    {"mesh", "string", false, "Exact flat mesh node name or model:<importName> group target", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_preflight = {
    "rig.preflight", "rig",
    "Inspect canonical flat mesh geometry before anatomical landmark setup",
    "Read-only snapshot over TriangleMesh/DNA viewport positions with object final transform: unskinned local P_orig (fallback P), skinned current P. Static P can be a baked cache and is not transformed again when P_orig exists. No Triangle facades. Requires unique exact mesh nodeName. Reports counts, transformed bounds, nonfinite vertices, invalid/out-of-range/numerically invalid triangles, exact zero-area faces, trailing indices and existing skin. can_start_landmarks only checks finite volumetric unskinned geometry; fit_ready is always false. Axes, rest pose, symmetry, interior and watertightness are not evaluated. No fit, bind, weights, scene/history/selection mutation. Re-run after mesh changes. Errors: invalid_mesh_name, unknown_mesh, ambiguous_mesh_name, mesh_has_no_geometry, mesh_has_no_positions, mesh_position_buffer_incomplete, invalid_mesh_transform, rig_preflight_failed, scene_locked. Targets also accept model:<importName> multipart groups from rig.list_fit_targets. Exact existing mesh names take precedence. Group processing preserves independent scene geometry/transforms and hashes combined viewport world positions/indices for stale preview detection. Group errors: unknown_mesh_group, ambiguous_mesh_group, mesh_group_has_no_flat_parts, mesh_group_invalid_geometry, mesh_group_too_large. Reports blockers and group part_count/parts. Isolated zero-area faces are warnings for manual setup when valid faces remain; nonfinite/out-of-range/trailing indices and no valid faces still block. This does not relax future bind/weight validation.",
    "Read", "Read", false, "MeshPreflightReport",
    "rig|preflight",
    "rig.create|rig.get_template",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_preflight, 1,
    true
};
static const MethodRegistration reg_rig_preflight(desc_rig_preflight);

static const MethodParam params_rig_preview_bind[] = {
    {"character", "string", false, "Exact owned rig character", nullptr, nullptr, "string", false},
    {"mesh", "string", false, "Exact flat part or model: group target", nullptr, nullptr, "string", false},
    {"axes_confirmed", "bool", false, "Caller has inspected axes and rest alignment", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_rig_preview_bind = {
    "rig.preview_bind", "rig",
    "Preview initial nearest-segment weights for an aligned owned rig and actual flat mesh parts",
    "Initial bind only: authoring-owned meshless, clip-free rig and static unskinned actual flat mesh parts. Exact mesh name takes precedence over model:<importName> group. Preserves part names/topology/materials/UV; converts flat local P_orig/N_orig (fallback P/N) through inverse(actor placement)*source base into common rig bind space. All parts share actor Transform; inverse joint-global rest offsets and model inverse identity. Root anatomy role is nondeforming; segment weights belong to parent joint, nearest outgoing segment per joint, inverse squared distance regularized by extent*1e-4 (minimum 1e-9), strongest four merged/normalized via common contract, negligible entries pruned. No visibility/interior or alignment certification. Rejects animation, skin, modifiers/geometry graphs/deltas, incomplete or invalid normals/geometry, reflected/singular transforms. Limits: 256 parts, 2M vertices, 100M vertex-segment evaluations, 4096 joints. Existing canEditRig guards apply. Read-only; no scene/history/backend mutation. axes_confirmed defaults false and must be true. Aggregate counts/sums, outside bounds warning and up to 16 sampled rows per part; can_bind true is not a quality certificate. Tokens cover canonical rig/rest/placement/indices/root roles and selected mesh local P_orig/N_orig (fallback P/N)/indices/base. Python rt.rig.preview_bind(character,mesh,axes_confirmed=False). Errors include rig_bind_axes_unconfirmed, rig_bind_limit, rig_bind_requires_segments, rig_bind_requires_unskinned_mesh, rig_bind_requires_static_mesh, rig_bind_source_has_animation, rig_bind_requires_normals, rig_bind_invalid_normals, rig_bind_invalid_geometry, rig_bind_invalid_transform, rig_bind_invalid_rest, rig_bind_invalid_indices, rig_bind_zero_length_segment, mesh_already_bound, rig_bind_mesh_pending_delete, rig_bind_invalid_mesh_name, rig_bind_empty_weights, rig_bind_failed; shared name/rig/preflight errors also propagate.",
    "Read", "Read", false, "RigBindPreview",
    "rig|preview|bind",
    "rig.bind_mesh|rig.get_binding|rig.preview_fit",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_preview_bind, 3,
    true
};
static const MethodRegistration reg_rig_preview_bind(desc_rig_preview_bind);

static const MethodParam params_rig_preview_control_values[] = {
    {"character", "string", true, "Active Pose-mode rig name", nullptr, nullptr, "string", false},
    {"values", "object", true, "Object mapping control IDs to scalar values", nullptr, nullptr, nullptr, false},
    {"rig_revision", "uint", true, "Nonnegative revision from rig.get_pose_state or rig.get_driven_controls", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_rig_preview_control_values = {
    "rig.preview_control_values", "rig",
    "Preview sparse scalar control values through the generic control-rig evaluator",
    "Requires active Pose mode. Values map persisted control IDs to finite values inside each definition's range. Evaluation starts from the committed pose, applies explicit local-axis drivers atomically and then uses the existing IK and joint-limit evaluation. Rest and weights are unchanged. Apply uses the normal undo and Auto Key path. Errors include rig_control_values_invalid, rig_control_values_empty, rig_control_unknown, rig_control_value_out_of_range, rig_control_unknown_bone and rig_edit_stale_revision.",
    "SceneWrite", "SceneWrite", true, "ok",
    "rig|preview|control|values|control rig|scalar controls|bone keys|authoring",
    "rig.get_driven_controls|rig.apply_pose_preview|rig.cancel_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_preview_control_values, 3,
    true
};
static const MethodRegistration reg_rig_preview_control_values(desc_rig_preview_control_values);

static const MethodParam params_rig_preview_envelope_weights[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"torso_radius", "float", false, "", "0.16", nullptr, "number", false},
    {"limb_radius", "float", false, "", "0.065", nullptr, "number", false},
    {"extremity_radius", "float", false, "", "0.05", nullptr, "number", false},
    {"falloff", "float", false, "", "2.0", nullptr, "number", false},
};
static const MethodDescriptor desc_rig_preview_envelope_weights = {
    "rig.preview_envelope_weights", "rig",
    "Preview bounded anatomical capsule weights on an authored bound rig",
    "Read-only recomputation over canonical flat P_orig positions of every part in the authored binding registry. Each parent-owned bone segment receives a height-relative capsule radius selected from anatomy roles: torso, limb, hand/foot extremity or detailed-hand digit. Digit radius is max(.005, extremity_radius * .3) until a per-bone profile overrides it. Influence is zero outside the capsule, falls smoothly inside, keeps the strongest four and normalizes through the shared weight contract. Vertices outside every capsule use the nearest segment and are counted as fallback_vertices, so preview never invents unweighted rows. Edit Bone UI enables the separate transient viewport overlay after a successful preview; the IPC operation itself leaves view state unchanged. Does not support arbitrary imported skins or parts missing canonical bind positions. Limits: 256 parts, 2M vertices and 4096 joints. Settings: torso_radius .02..0.50, limb_radius .01..0.30, extremity_radius .005..0.20 of character height; falloff .5..8.",
    "read", "Read", false, "Envelope report with counts, radii and fallback vertices; scene unchanged",
    "rig|preview|envelope|weights|capsule|skin",
    "rig.apply_envelope_weights|rig.get_weight_map|rig.weight_stats|rig.get_binding",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_preview_envelope_weights, 5,
    true
};
static const MethodRegistration reg_rig_preview_envelope_weights(desc_rig_preview_envelope_weights);

static const MethodParam params_rig_preview_fit[] = {
    {"character", "string", false, "Owned unskinned clip-free rig name", nullptr, nullptr, "string", false},
    {"mesh", "string", false, "Exact flat mesh node name or model:<importName> group target", nullptr, nullptr, "string", false},
    {"landmarks", "any", false, "Every canonical node key maps to three finite world-space coordinates", nullptr, nullptr, nullptr, false},
    {"axes_confirmed", "bool", false, "Caller confirms +Y up, +Z forward and rest pose", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_rig_preview_fit = {
    "rig.preview_fit", "rig",
    "Validate world-space fit guides, resolve derived joints and return a commit preview",
    "Read-only. Legacy anatomy requires complete finite manual landmarks. Anatomy v6 requires every non-derived guide and deterministically replaces fit-rule targets by linear interpolation; supplied derived values cannot affect preview or commit. Reports resolved landmarks, segment lengths and bounds containment, not surface interior or automatic fit residual. can_commit is false for any outside-bounds point. Errors include rig_fit_axes_unconfirmed, rig_fit_incomplete_landmarks, rig_fit_invalid_landmark, rig_fit_zero_length_bone and rig_anatomy_fit_rule_dependency.",
    "Read", "Read", false, "RigFitPreview",
    "rig|preview|fit",
    "rig.get_fit_setup|rig.commit_fit",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_preview_fit, 4,
    true
};
static const MethodRegistration reg_rig_preview_fit(desc_rig_preview_fit);

static const MethodParam params_rig_preview_geodesic_weights[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"resolution", "integer", false, "", "96", nullptr, "number", false},
    {"falloff", "float", false, "", "2.0", nullptr, "number", false},
    {"rig_revision", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_rig_preview_geodesic_weights = {
    "rig.preview_geodesic_weights", "rig",
    "Preview geodesic voxel skin weights (distance through the body, Dionne & de Lasa)",
    "Read-only, same full computation as apply. Requires an authored binding. All registered bound meshes are voxelized together at bind positions (resolution voxels along the largest extent, 32..256): triangles are rasterized as surface, the outside is flood-filled from the padded border and the rest is interior; closed_volume false means the mesh leaked and only the surface shell carries distance (still usable). Each deforming bone (same segments as the envelope weights, root role excluded) grows a 26-neighbour Dijkstra distance through solid voxels only, up to half the rig height; a vertex keeps its four nearest bones and weight = max(d, half a voxel)^-falloff, then the shared strongest-four contract. bones_outside_mesh counts bones whose segment touched no solid voxel (seeded from the nearest one); fallback_vertices were reached by no bone and got their straight-line nearest bone. Takes seconds on a full character; measure the result with rig.preview_rom_test.",
    "read", "Read", false, "{character, rig_revision, algorithm geodesic_voxel_v1, resolution, falloff, voxel_size, grid[3], surface_voxels, interior_voxels, closed_volume, vertex_count, part_count, bone_count, fallback_vertices, bones_outside_mesh, influence_counts[]}",
    "rig|preview|geodesic|weights|skin|voxel|binding|heat|automatic",
    "rig.apply_geodesic_weights|rig.preview_envelope_weights|rig.preview_rom_test|rig.weight_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_preview_geodesic_weights, 4,
    true
};
static const MethodRegistration reg_rig_preview_geodesic_weights(desc_rig_preview_geodesic_weights);

static const MethodParam params_rig_preview_human_walk[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "float", true, "", nullptr, nullptr, "number", true},
    {"fps", "float", true, "", nullptr, nullptr, "number", false},
    {"cadence", "float", true, "", nullptr, nullptr, "number", false},
    {"cycles", "integer", true, "", nullptr, nullptr, "number", false},
    {"stride", "float", true, "", nullptr, nullptr, "number", false},
    {"step_height", "float", true, "", nullptr, nullptr, "number", false},
    {"body_bounce", "float", true, "", nullptr, nullptr, "number", false},
    {"arm_swing", "float", true, "", nullptr, nullptr, "number", false},
    {"body_motion", "float", false, "", "0.75", nullptr, "number", false},
    {"leg_reach", "float", false, "", "0.998", nullptr, "number", false},
    {"stance_knee_deg", "float", false, "", "18.0", nullptr, "number", false},
    {"heel_strike_deg", "float", false, "", "15.0", nullptr, "number", false},
    {"toe_off_deg", "float", false, "", "30.0", nullptr, "number", false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_preview_human_walk = {
    "rig.preview_human_walk", "rig",
    "Validate and describe a humanoid in-place walk recipe",
    "Read-only validation for the first quick-motion recipe. Requires active Pose on an owned bound humanoid with canonical pelvis, left/right ankle roles and left/right arm/leg chains. Recipe values are height fractions, except cadence in steps/minute, fps and cycles. body_motion 0..1 controls pelvis/torso naturalization and defaults to .75 when omitted. Runs the same per-frame evaluation as create_human_walk_clip without storing keys, so metrics describe exactly what would be baked. v2: the pelvis height follows a stance-leg knee flexion profile (about 5 deg at contact, stance_knee_deg 0..35 loading flexion, nearly straight before heel rise) and leg_reach (.85..1, default .998) only caps any hip-to-ankle distance; the per-frame drop is then dilated and box-blurred over .08 of a cycle so the pelvis never thuds down at contact while every cap still holds. body_bounce is added on top and should normally stay 0: a centimetre of bounce outweighs the millimetres the knee profile changes leg length by and pins the knee to the cap. Toes bend to stay on the ground while the heel rises (toe_bend) and the chest/arms trail the pelvis by upper_body_lag of a cycle; and the foot rolls over ground pivots (heel rocker heel_strike_deg 0..30, heel rise about the ball to toe_off_deg 0..60). Pivots come from the toe/toe_tip roles (heel is placed behind the ankle); foot_pivots_estimated is true when a toe role is missing. metrics: max_reach_ratio (hip-to-target over leg length after the pelvis solve), unreachable_frames, foot_target_error_max and _fraction (solved ankle vs target after joint limits; non-zero means the foot hangs short of its target), ground_penetration_max (heel/ball/tip below their rest ground), pelvis_drop_min/max. Body deltas (pelvis, spine, chest, head, clavicles) are expressed in the character frame derived from the rig (up, ankle-to-toe forward, shoulder left) and converted into each bone parent space (body_frame=character), so imported rigs with oriented bones turn about the same axes as the template. Knee poles come from the pelvis-facing direction, not the rest bend (knee_pole=character_forward). Also reports pelvis sway and availability of upper-spine counter rotation, head stabilization and shoulder-girdle motion from optional mapped roles. It does not mutate pose, clips, controls or history. No root motion, path, footprints, terrain query or contact channel yet.",
    "write", "SceneWrite", false, "Recipe plan with frames, duration, world-scaled motion values and requirements",
    "rig|preview|human|walk|animation|gait|recipe|humanoid",
    "rig.create_human_walk_clip|rig.get_anatomy|rig.get_pose_state|rig.get_controls",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_preview_human_walk, 15,
    true
};
static const MethodRegistration reg_rig_preview_human_walk(desc_rig_preview_human_walk);

static const MethodParam params_rig_preview_pose_locals[] = {
    {"local_transforms", "any", false, "Object mapping bone names to absolute local row-major rigid matrices.", nullptr, nullptr, nullptr, false},
    {"rig_revision", "float", false, "Nonnegative revision from get_pose_state; stale revisions reject without mutation.", nullptr, nullptr, "number", false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_preview_pose_locals = {
    "rig.preview_pose_locals", "rig",
    "Preview explicit absolute local rigid matrices with revision validation",
    "Requires an authoring-owned skeleton; mesh binding is optional. Absolute row-major rigid local matrices replace the transient preview for supplied bones after revision validation. Rest, weights and committed keys are unchanged until apply/key operations.",
    "write", "SceneWrite", false, "ok",
    "rig|preview|pose|locals|FK|bone keys|authoring",
    "rig.set_mode|rig.get_pose_state|rig.preview_pose_locals|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_preview_pose_locals, 3,
    true
};
static const MethodRegistration reg_rig_preview_pose_locals(desc_rig_preview_pose_locals);

static const MethodParam params_rig_preview_pose_transform[] = {
    {"world_delta", "any", false, "Row-major rigid world delta; selected parent/child transforms apply once.", nullptr, nullptr, nullptr, false},
    {"rig_revision", "float", false, "Nonnegative revision from get_pose_state; stale revisions reject without mutation.", nullptr, nullptr, "number", false},
    {"bones", "array", false, "", nullptr, nullptr, "string[]", false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_preview_pose_transform = {
    "rig.preview_pose_transform", "rig",
    "Preview a rigid world delta on explicit bones with revision validation",
    "Requires an authoring-owned skeleton; mesh binding is optional. Applies a rigid world-space delta to the transient bone preview after revision validation. Rest, weights and committed keys remain unchanged.",
    "write", "SceneWrite", false, "ok",
    "rig|preview|pose|transform|FK|bone keys|authoring",
    "rig.set_mode|rig.get_pose_state|rig.preview_pose_locals|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_preview_pose_transform, 4,
    true
};
static const MethodRegistration reg_rig_preview_pose_transform(desc_rig_preview_pose_transform);

static const MethodParam params_rig_preview_rom_test[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "float", true, "", nullptr, nullptr, "number", true},
    {"scale", "float", false, "", "1.0", nullptr, "number", false},
    {"frames_per_motion", "integer", false, "", "12", nullptr, "number", false},
    {"fps", "float", false, "", "24.0", nullptr, "number", false},
    {"name", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_preview_rom_test = {
    "rig.preview_rom_test", "rig",
    "Range-of-motion test: bend every limb and spine joint and measure how the bound skin deforms",
    "Read-only, any mode; requires an authored binding (rig_rom_requires_authored_binding). Motions per limb chain: root swing +-60, spread +-45, twist +-45 about axes built from the bone and its bend hint (character forward without one), middle joint bend 110 folding away from the hint, end joint twist +-60 and flex +-45; every spine/neck/head role flexes +-30, side-bends +-25 and twists +-35 about the character frame measured from the feet. scale (.1..1.5) multiplies all angles; authored joint limits clamp each pose (limited=true). The skin is evaluated on the CPU as pose * inverse(rest) over bind positions and the stored flat skin rows (renormalized like the CPU skinner), and every rest-valid triangle reports its area ratio: below .5 pinched (collapse, candy-wrapper), above 2 stretched; folded counts triangles whose normal turned against the one their dominant bone would carry. Each row names the motion, bone, angle, worst mesh/vertex/bone and its peak frame in the matching rig.create_rom_clip clip. unknown_influences > 0 means skin rows reference indices this rig does not own. Cost is motions x vertices; limit 4e8.",
    "read", "Read", false, "{kind, motions, meshes, vertices, triangles, thresholds, summary{min_area_ratio, pinched_motions, stretched_motions, folded_motions, limited_motions, unknown_influences}, worst[10], rows[]}",
    "rig|preview|rom|test|range|motion|deformation|weights|skin|pinch|candy|wrapper|fold|quality",
    "rig.create_rom_clip|rig.weight_stats|rig.apply_envelope_weights|rig.apply_bone_envelope|rig.derive_limb_hints",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_preview_rom_test, 6,
    true
};
static const MethodRegistration reg_rig_preview_rom_test(desc_rig_preview_rom_test);

static const MethodParam params_rig_remove_ik_key[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "float", true, "", nullptr, nullptr, "number", true},
    {"control", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_remove_ik_key = {
    "rig.remove_ik_key", "rig",
    "Remove one IK control key at the current frame",
    "Requires active owned bound Pose, no preview/render job, selected editable clip and matching rig_revision. Removes only the exact current-frame key for the named control; contact intervals and keys at other times remain unchanged. Empty channels are removed. Missing keys fail rig_edit_no_change. One undo step and native persistence.",
    "write", "SceneWrite", false, "ok",
    "rig|remove|ik|key|pose|IK|timeline",
    "rig.get_ik_channels|rig.insert_ik_key|rig.clear_ik_channels",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_remove_ik_key, 3,
    true
};
static const MethodRegistration reg_rig_remove_ik_key(desc_rig_remove_ik_key);

static const MethodParam params_rig_remove_pose_keys[] = {
    {"bones", "array", false, "", nullptr, nullptr, "string[]", false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_remove_pose_keys = {
    "rig.remove_pose_keys", "rig",
    "Remove position and quaternion keys for explicit bones at the current frame",
    "Requires active owned bound Pose, no preview/render job and a selected editable clip. Removes exact current-frame position and rotation keys atomically for every requested bone; other frames and clip duration remain unchanged. Duplicate/unknown bones reject without mutation. Missing keys fail rig_edit_no_change. One undo step and native persistence.",
    "write", "SceneWrite", true, "ok",
    "rig|remove|pose|keys|FK|bone keys|timeline",
    "rig.insert_pose_keys|rig.get_pose_state|rig.remove_ik_key",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_remove_pose_keys, 2,
    true
};
static const MethodRegistration reg_rig_remove_pose_keys(desc_rig_remove_pose_keys);

static const MethodParam params_rig_rename_bone[] = {
    {"character", "string", false, "Owned rig name", nullptr, nullptr, "string", false},
    {"bone", "string", false, "Existing prefixed bone key", nullptr, nullptr, "string", false},
    {"name", "string", false, "New authored name, 1-128 ASCII letters/digits/underscore/hyphen", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_rename_bone = {
    "rig.rename_bone", "rig",
    "Rename an owned rig bone while preserving its scene index",
    "Owned, unskinned, clip-free rigs only. Uses one shared staged core and undo command; other rig selection/edit is blocked in scoped Rig Edit. Shared errors: unknown_character, unknown_bone, rig_not_owned, rig_edit_requires_unskinned, rig_edit_requires_no_clips, rig_edit_character_locked, rig_revision_overflow, scene_locked. Cross-rig references return rig_bone_external_reference. Authored ASCII name, not the prefixed key. Updates canonical hierarchy and BoneData keys/parent references, selects renamed bone and rebuilds skeleton/ozz. Errors: invalid_bone_name, bone_name_conflict, rig_edit_no_change. Anatomy references are preserved/remapped. Reparent may return rig_anatomy_chain_disconnected; delete may return rig_bone_anatomy_referenced until metadata references are removed. Unskinned staging also scans actual canonical flat scene weight buffers for references to this rig hierarchy indices; references block with rig_edit_requires_unskinned even if weighted metadata is missing, including zero/invalid entries and extra rows. No weighted delete/remap/transfer is implemented.",
    "SceneWrite", "SceneWrite", true, "{ok: true}",
    "rig|rename|bone",
    "rig.list_bones|rig.set_mode|rig.rename_bone|rig.reparent_bone|rig.delete_bone",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_rename_bone, 3,
    true
};
static const MethodRegistration reg_rig_rename_bone(desc_rig_rename_bone);

static const MethodParam params_rig_reparent_bone[] = {
    {"character", "string", false, "Owned rig name", nullptr, nullptr, "string", false},
    {"bone", "string", false, "Existing prefixed bone key", nullptr, nullptr, "string", false},
    {"parent", "string", false, "Existing prefixed parent bone key in the same rig", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_reparent_bone = {
    "rig.reparent_bone", "rig",
    "Change an owned bone parent while preserving world rest pose",
    "Owned, unskinned, clip-free rigs only. Uses one shared staged core and undo command; other rig selection/edit is blocked in scoped Rig Edit. Shared errors: unknown_character, unknown_bone, rig_not_owned, rig_edit_requires_unskinned, rig_edit_requires_no_clips, rig_edit_character_locked, rig_revision_overflow, scene_locked. Cross-rig references return rig_bone_external_reference. Parent must belong to the same rig. Selected bone and descendants retain world rest pose; local rest is recomputed. Root moves, self-parenting and descendant cycles are rejected. Errors: unknown_parent_bone, rig_root_edit_blocked, rig_parent_cycle, rig_edit_no_change. Anatomy references are preserved/remapped. Reparent may return rig_anatomy_chain_disconnected; delete may return rig_bone_anatomy_referenced until metadata references are removed. Unskinned staging also scans actual canonical flat scene weight buffers for references to this rig hierarchy indices; references block with rig_edit_requires_unskinned even if weighted metadata is missing, including zero/invalid entries and extra rows. No weighted delete/remap/transfer is implemented.",
    "SceneWrite", "SceneWrite", true, "{ok: true}",
    "rig|reparent|bone",
    "rig.list_bones|rig.set_mode|rig.rename_bone|rig.reparent_bone|rig.delete_bone",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_reparent_bone, 3,
    true
};
static const MethodRegistration reg_rig_reparent_bone(desc_rig_reparent_bone);

static const MethodParam params_rig_select_bone[] = {
    {"character", "string", false, "Import name from rig.list_characters", nullptr, nullptr, "string", false},
    {"bone", "string", false, "Node name from rig.list_bones; helper nodes are also selectable", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_select_bone = {
    "rig.select_bone", "rig",
    "Select one named skeleton node in the shared hierarchy and viewport state",
    "Works with skeleton-only and meshless animated imports. Selection/overlay are transient view state, not authoring edits; no undo. Names are import-prefixed. Joint world transforms are row-major 16 floats from evaluated hierarchy globals, never skin-offset matrices. pose_source is bind, graph, controller or ozz. Bind fallback is explicit per node. Independent skeleton root-motion placement and bind/pose editing are subsequent roadmap work. Replaces multi-selection with one active bone through shared RigSelection; no additive behavior. Successful selection releases the selected IK handle and discards its uncommitted preview; committed IK controls, timed channels and contacts remain active. Direct FK edits of IK-driven bones still require returning their control to FK.",
    "write", "SceneWrite", false, "ok",
    "rig|select|bone|skeleton|joint|meshless|overlay",
    "rig.list_characters|rig.list_bones|rig.select_bone|rig.get_selected_bone",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_select_bone, 2,
    true
};
static const MethodRegistration reg_rig_select_bone(desc_rig_select_bone);

static const MethodParam params_rig_select_bones[] = {
    {"bones", "array", false, "Array of unique bone name strings", nullptr, nullptr, "string[]", false},
    {"active", "string", false, "Active member or empty for automatic choice", "", nullptr, "string", false},
    {"mode", "any", false, "", nullptr, "['replace', 'add', 'toggle', 'range']", nullptr, false},
    {"anchor", "any", false, "Optional anchor member override for restoring a selection snapshot; empty uses click/range behavior", nullptr, nullptr, nullptr, false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_select_bones = {
    "rig.select_bones", "rig",
    "Select multiple unique joints of one rig with an active joint",
    "Shared RigSelection service and transient scene ViewState, no geometry edit/history/project dirty mark. Unique bone names from rig.list_bones; max 4096. Modes replace/add/toggle/range; add/toggle on another character start a new single-rig set (scoped Edit rejects other character). Duplicate/unknown bone requests fail atomically. Optional active must belong to resulting set; otherwise default last requested or existing active/last canonical selected when toggled off. Range requires exactly one target; inclusive full depth-first hierarchy order including collapsed branches, from stable selection anchor. Output selection enumeration follows canonical skeleton order. Empty replace clears selection; old rig.select_bone replaces with one active bone. Clear selection clears the complete set. UI Ctrl toggle, Shift range, Rig Edit Shift-blank drag box replaces; Ctrl+Shift box adds. Active orange, other selected green, outgoing segment identity remains its starting joint. Errors rig_selection_invalid_mode, rig_selection_duplicate_bone, rig_selection_active_not_selected, rig_selection_invalid_range, rig_selection_invalid_hierarchy, rig_selection_limit, unknown_bone, unknown_character, rig_edit_character_locked, api_not_bound, scene_locked, rig_selection_failed. Python rt.rig.select_bones(character,bones,active=\"\",mode=\"replace\"). Optional anchor override must be a resulting member (rig_selection_anchor_not_selected); read rig.get_selection.anchor for exact selection restoration. Successful selection releases the selected IK handle and discards its uncommitted preview; committed IK controls, timed channels and contacts remain active. Direct FK edits of IK-driven bones still require returning their control to FK.",
    "SceneWrite", "SceneWrite", false, "{ok: bool}",
    "rig|select|bones",
    "rig.get_selection|rig.select_bone|rig.set_selection_pivot|rig.transform_rest",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_select_bones, 5,
    true
};
static const MethodRegistration reg_rig_select_bones(desc_rig_select_bones);

static const MethodParam params_rig_select_control[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"control", "string", true, "", nullptr, nullptr, "string", false},
    {"handle", "string", false, "", "target", nullptr, "string", false},
};
static const MethodDescriptor desc_rig_select_control = {
    "rig.select_control", "rig",
    "Select an IK target, pole, aim roll, orientation or spline handle",
    "Active Pose, no render job or pending preview. Transient selection, no undo/project modification. Empty control returns to bone FK gizmo. Handle is target or pole (Translate), orientation (Rotate), or spline_0/spline_1 (Translate, chain controls only). For aim controls target sets direction and pole is the roll-up handle; independent orientation is unsupported. Errors: rig_pose_mode_required, rig_pose_preview_active, rig_ik_unknown_control, rig_ik_invalid_handle. Successful bone selection returns to the FK bone gizmo, discards an uncommitted IK preview and preserves committed IK/contacts. Re-select a control to resume its target gizmo.",
    "write", "SceneWrite", false, "ok",
    "rig|select|control|pose|IK|selection|viewport",
    "rig.get_controls|rig.set_ik_target|rig.select_bone",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_select_control, 3,
    true
};
static const MethodRegistration reg_rig_select_control(desc_rig_select_control);

static const MethodParam params_rig_select_pose_clip[] = {
    {"character", "string", false, "", nullptr, nullptr, "string", false},
    {"clip", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_select_pose_clip = {
    "rig.select_pose_clip", "rig",
    "Select an editable native clip and clear transient pose overrides",
    "Requires an authoring-owned skeleton; mesh binding is optional. Selects only a rigAuthoring clip owned by the character and clears transient FK/IK preview state.",
    "write", "SceneWrite", false, "ok",
    "rig|select|pose|clip|FK|bone keys|authoring",
    "rig.set_mode|rig.get_pose_state|rig.preview_pose_locals|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_select_pose_clip, 2,
    true
};
static const MethodRegistration reg_rig_select_pose_clip(desc_rig_select_pose_clip);

static const MethodParam params_rig_set_anatomy[] = {
    {"anatomy", "any", false, "Full canonical anatomy object version 1..7; use rig.get_anatomy to preserve existing fields", nullptr, nullptr, nullptr, false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_set_anatomy = {
    "rig.set_anatomy", "rig",
    "Replace a rig anatomy definition through validated shared authoring core",
    "One undo command; native project persistence stores anatomy beside canonical hierarchy. Versioned schemas 1..7 are accepted with strict unknown-field rejection. V6 fit_rules derive deterministic joints. V7 control_rig adds template-independent scalar controls with explicit display anchors, ranges and local-axis bone drivers. All referenced bones must exist; rename rekeys anchors/drivers and referenced bones cannot be deleted accidentally. Owned unskinned clip-free eligibility and scoped edit lock apply. Errors include rig_anatomy_invalid_fit_rule, rig_anatomy_invalid_driven_control, rig_anatomy_invalid_control_driver and existing anatomy/edit errors.",
    "SceneWrite", "SceneWrite", true, "{ok: true}",
    "rig|set|anatomy",
    "rig.get_anatomy|rig.rename_bone|rig.reparent_bone|rig.delete_bone|rig.copy_from",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_anatomy, 2,
    true
};
static const MethodRegistration reg_rig_set_anatomy(desc_rig_set_anatomy);

static const MethodParam params_rig_set_envelope_overlay[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"visible", "boolean", true, "", nullptr, nullptr, "bool", false},
    {"torso_radius", "float", false, "", "0.16", nullptr, "number", false},
    {"limb_radius", "float", false, "", "0.065", nullptr, "number", false},
    {"extremity_radius", "float", false, "", "0.05", nullptr, "number", false},
    {"falloff", "float", false, "", "2.0", nullptr, "number", false},
};
static const MethodDescriptor desc_rig_set_envelope_overlay = {
    "rig.set_envelope_overlay", "rig",
    "Show or hide anatomical influence capsules in the viewport",
    "Transient display control shared with Edit Bone UI. When visible=true, validates an authored bound rig and draws every parent-owned capsule: cyan for ordinary segments and amber for the active bone. It follows the current displayed pose, performs no weight mutation and creates no undo entry. Settings use the same ranges as preview_envelope_weights.",
    "write", "SceneWrite", false, "ok",
    "rig|set|envelope|overlay|weights|viewport|display",
    "rig.get_envelope_overlay|rig.preview_envelope_weights|rig.get_binding",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_envelope_overlay, 6,
    true
};
static const MethodRegistration reg_rig_set_envelope_overlay(desc_rig_set_envelope_overlay);

static const MethodParam params_rig_set_ik_contact[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"control", "string", true, "", nullptr, nullptr, "string", false},
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rig_set_ik_contact = {
    "rig.set_ik_contact", "rig",
    "Preview a world-position contact captured from the achieved limb pose",
    "Active owned bound Pose, no render job, matching revision. true captures achieved tip position/current pole, enables full IK and pins position across frame scrub/root FK edits. false releases the scrub pin, retaining current-frame IK; blend=0 returns to FK with pose preserved. Apply creates one undo step; Auto Key writes control channels for IK edits and undriven FK bone channels; use bake for solved IK bones. Optional tip orientation is controlled by set_ik_orientation and recaptured with the contact. No inferred ground; timed contacts use set_ik_contact_interval. Contacts clear on mode exit/clip selection; key controls or bake solved bones for native persistence. Inspect residual and limit_hits.",
    "write", "SceneWrite", false, "ok; transient pose preview",
    "rig|set|ik|contact|pose|IK|plant",
    "rig.get_controls|rig.set_ik_target|rig.apply_pose_preview|rig.cancel_pose_preview|rig.insert_pose_keys",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_ik_contact, 4,
    true
};
static const MethodRegistration reg_rig_set_ik_contact(desc_rig_set_ik_contact);

static const MethodParam params_rig_set_ik_contact_interval[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"start_frame", "integer", true, "", nullptr, nullptr, "number", true},
    {"end_frame", "integer", true, "", nullptr, nullptr, "number", true},
};
static const MethodDescriptor desc_rig_set_ik_contact_interval = {
    "rig.set_ik_contact_interval", "rig",
    "Capture the current achieved limb pose for a timed contact",
    "Same mutation guards as insert_ik_key. Frames become seconds using Pose fps. Captures CURRENT achieved world tip and pole, optional achieved orientation; full IK, half-open [start_frame,end_frame). Exact same interval replaces capture; overlapping intervals fail rig_ik_contact_overlap; adjacent intervals valid. End must exceed start. Outside interval keyed controls resume, otherwise FK. One undo step and native persistence; clears limb live pin. Errors include rig_ik_invalid_contact_interval.",
    "write", "SceneWrite", false, "ok",
    "rig|set|ik|contact|interval|pose|IK|timeline|bake",
    "rig.get_ik_channels|rig.insert_ik_key|rig.set_ik_contact_interval|rig.bake_ik_channels",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_ik_contact_interval, 4,
    true
};
static const MethodRegistration reg_rig_set_ik_contact_interval(desc_rig_set_ik_contact_interval);

static const MethodParam params_rig_set_ik_fk[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"control", "string", true, "", nullptr, nullptr, "string", false},
    {"blend", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_rig_set_ik_fk = {
    "rig.set_ik_fk", "rig",
    "Preview IK/FK blend with matched activation and pose-preserving FK return",
    "Active owned bound Pose, no render job, matching revision. Finite blend 0..1. Activation matches current target/pole, avoiding positional snap. 0 disables IK/contact and copies achieved limb rotations into FK input. Local quaternions blend once. Apply/cancel/Auto Key use common pose transaction. Direct FK edits of driven joints fail rig_ik_bone_driven; un-driven pelvis/root remain editable for world contacts. Pose mirror requires FK (rig_ik_switch_to_fk). Errors include rig_ik_invalid_blend, rig_ik_unknown_control and rig_edit_stale_revision.",
    "write", "SceneWrite", false, "ok; transient pose preview",
    "rig|set|ik|fk|pose|IK|FK|blend",
    "rig.get_controls|rig.set_ik_target|rig.apply_pose_preview|rig.cancel_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_ik_fk, 4,
    true
};
static const MethodRegistration reg_rig_set_ik_fk(desc_rig_set_ik_fk);

static const MethodParam params_rig_set_ik_orientation[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"control", "string", true, "", nullptr, nullptr, "string", false},
    {"orientation_world", "array", true, "", nullptr, nullptr, nullptr, false},
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rig_set_ik_orientation = {
    "rig.set_ik_orientation", "rig",
    "Preview a world-space hand/foot tip orientation",
    "Active owned bound Pose, matching revision, no render job. orientation_world is a finite unit quaternion [w,x,y,z]; enabled=true activates IK. Rotation blends once with IK/FK blend after positional solving and before joint limits. Apply creates one undo step; Auto Key writes IK control keys; bake writes solved tip bone keys. Live orientation is transient; position contacts retain it while scrubbing. No timed control channels yet. Errors include rig_ik_invalid_orientation, rig_edit_stale_revision, rig_ik_unknown_control.",
    "write", "SceneWrite", false, "ok; transient pose preview",
    "rig|set|ik|orientation|pose|IK",
    "rig.get_controls|rig.select_control|rig.apply_pose_preview|rig.cancel_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_ik_orientation, 5,
    true
};
static const MethodRegistration reg_rig_set_ik_orientation(desc_rig_set_ik_orientation);

static const MethodParam params_rig_set_ik_spline[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"control", "string", true, "", nullptr, nullptr, "string", false},
    {"points_world", "array", true, "Two [x,y,z] interior world points; empty only to disable/clear shape.", nullptr, nullptr, nullptr, false},
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rig_set_ik_spline = {
    "rig.set_ik_spline", "rig",
    "Preview a cubic spline guide for a multi-joint IK control",
    "Active owned bound Pose, no render job, matching rig_revision. Requires a multi-joint chain control. points_world contains exactly two finite world-space cubic Bezier interior points; [] allowed only when enabled=false. Root is the live chain anchor, end is target_world. Enabling activates IK and uses full blend if it was zero. A 257-sample curve seeds arc-length chain stations, then bounded FABRIK preserves bone lengths and anchor and blends once before joint limits. Shape is a guide, not exact curve adherence. Unreachable endpoints straighten to reach; collapsed curves fail rig_ik_degenerate_spline when solving. Default handles approximate current end tangents, so review activation preview. Apply creates one undo step; Auto Key and insert_ik_key store spline state/points in version 2 IK channels. Existing version 1 channels load unchanged. Contacts retain curve points; bake writes solved bones. Errors: rig_ik_invalid_spline, rig_ik_spline_requires_chain, rig_ik_degenerate_spline, rig_edit_stale_revision.",
    "write", "SceneWrite", false, "ok; transient pose preview",
    "rig|set|ik|spline|pose|IK|shape|spine|neck|tail|bezier",
    "rig.get_controls|rig.select_control|rig.insert_ik_key|rig.apply_pose_preview|rig.cancel_pose_preview|rig.bake_ik_channels",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_ik_spline, 5,
    true
};
static const MethodRegistration reg_rig_set_ik_spline(desc_rig_set_ik_spline);

static const MethodParam params_rig_set_ik_target[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", true},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", true},
    {"control", "string", true, "", nullptr, nullptr, "string", false},
    {"target_world", "vec3", true, "", nullptr, nullptr, nullptr, false},
    {"pole_world", "vec3", true, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_rig_set_ik_target = {
    "rig.set_ik_target", "rig",
    "Preview a limb target and bend pole in world space",
    "Active owned bound Pose, no render job, matching revision. target_world/pole_world are finite 3-number world points. First activation matches the current pose, enables IK. Replaceable preview: FK input -> parent-first limb solve -> joint rules -> skin. Blends once, preserves segment lengths/translations. Unreachable targets clamp to reach; collinear pole falls back to current bend then a deterministic perpendicular. Inspect get_controls.target_error_world and get_pose_state.limit_hits. Apply creates one undo step; Auto Key writes IK control channels and undriven FK bones; Cancel discards preview. Noncontact handles reset on frame change; contacts survive scrub during Pose. Native files store definitions, bone keys and explicit IK channels; unkeyed live targets remain transient. Errors include rig_ik_invalid_target, rig_ik_unknown_control, rig_ik_invalid_placement and rig_edit_stale_revision.",
    "write", "SceneWrite", false, "ok; transient pose preview",
    "rig|set|ik|target|pose|IK|pole",
    "rig.get_controls|rig.apply_pose_preview|rig.cancel_pose_preview|rig.set_pose_auto_key",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_ik_target, 5,
    true
};
static const MethodRegistration reg_rig_set_ik_target(desc_rig_set_ik_target);

static const MethodParam params_rig_set_joint_limit_overlay[] = {
    {"visible", "bool", true, "", nullptr, nullptr, "bool", false},
    {"edit", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rig_set_joint_limit_overlay = {
    "rig.set_joint_limit_overlay", "rig",
    "Show selected joint axes/limits and enable viewport limit handles",
    "Transient flags; no project modification or history entry. edit=true requires visible=true, no render job and no pose preview; pauses playback. Edit mode gives angular boundary handles priority over FK/IK/actor gizmos. Viewport handles preview bounds visually; release calls set_joint_limits once, Escape discards. Unknown/unsupported rule or imported rig remains display-only. Rule activation/axis changes use existing joint-profile service. Errors: rig_joint_overlay_hidden, rig_pose_preview_active, scene_locked. No separate UI business logic or persistent preview state.",
    "write", "SceneWrite", false, "ok",
    "rig|set|joint|limit|overlay|limits|viewport|authoring",
    "rig.get_joint_limit_overlay|rig.get_joint_limit_view|rig.set_joint_limits",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_joint_limit_overlay, 2,
    true
};
static const MethodRegistration reg_rig_set_joint_limit_overlay(desc_rig_set_joint_limit_overlay);

static const MethodParam params_rig_set_joint_limits[] = {
    {"character", "string", true, "", nullptr, nullptr, "string", false},
    {"bone", "string", true, "", nullptr, nullptr, "string", false},
    {"minimum", "float", true, "", nullptr, nullptr, "number", false},
    {"maximum", "float", true, "", nullptr, nullptr, "number", false},
    {"swing", "float", true, "", nullptr, nullptr, "number", false},
    {"rig_revision", "integer", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_rig_set_joint_limits = {
    "rig.set_joint_limits", "rig",
    "Atomically update an existing hinge/ball joint's angular limits",
    "Owned rig, no render job or outstanding pose preview, matching nonnegative rig_revision. Existing hinge/ball rule required. Finite degrees: minimum -180..0, maximum 0..180, swing 0..180. Hinge does not use swing for evaluation but stores the validated field. Axis, enabled and lock_translation remain unchanged. Same core/profile history transaction as inspector settings, one undo step; limits persist in native anatomy, evaluator invalidates once. Re-query revision after success. Errors include rig_not_owned, rig_edit_stale_revision, rig_joint_rule_required, rig_joint_limits_not_applicable, rig_joint_invalid_range, rig_joint_no_change, rig_pose_preview_active and scene_locked. Rest/bind/weights are not modified.",
    "write", "SceneWrite", false, "ok",
    "rig|set|joint|limits|hinge|ball|authoring|undo",
    "rig.get_joint_limit_view|rig.get_joint_profile|rig.set_joint_profile",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_joint_limits, 6,
    true
};
static const MethodRegistration reg_rig_set_joint_limits(desc_rig_set_joint_limits);

static const MethodParam params_rig_set_joint_profile[] = {
    {"character", "string", false, "Exact character name from rig.list_characters.", nullptr, nullptr, "string", false},
    {"profile", "any", false, "Complete version 1 profile; omitted existing rows are removed. Unknown fields/bones, duplicate rows, nonfinite numbers, nonunit axes and invalid ranges reject atomically.", nullptr, nullptr, nullptr, false},
    {"rig_revision", "float", false, "Current nonnegative revision from get_joint_profile; stale writes reject.", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_rig_set_joint_profile = {
    "rig.set_joint_profile", "rig",
    "Replace persistent joint rules atomically with validation and undo",
    "Profile schema version 1: joints array of bone/type/enabled/lock_translation/axis/minimum/maximum/swing. Defaults: free, disabled, lock_translation true, unit axis [1,0,0], twist range [-180,180], swing 180 degrees. Types free/hinge/ball/fixed. Axis is in the joint rest-relative local frame. Ranges must contain neutral zero; no stretch or anatomical certainty is implied. Enabled rules project previews and authored playback; Auto Key records the constrained pose. A fully blocked changed request applies as a successful no-op with no keys/history. Read get_pose_state.limit_hits for projected bones. Queries are read-only; suggestions remain disabled. Set requires owned rig and current nonnegative rig_revision, rejects active Pose preview/render job, preserves rest/weights/clip keys, increments rig revision and is undoable. Native anatomy uses version 2 when rules exist, version 1 otherwise. IK integration, soft limits, elliptical cones and muscle deformation remain later work.",
    "write", "SceneWrite", true, "ok",
    "rig|set|joint|profile|anatomy|limits|hinge|swing twist|constraints",
    "rig.get_joint_profile|rig.suggest_joint_profile|rig.set_joint_profile|rig.get_pose_state|rig.preview_pose_locals",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_joint_profile, 3,
    true
};
static const MethodRegistration reg_rig_set_joint_profile(desc_rig_set_joint_profile);

static const MethodParam params_rig_set_mode[] = {
    {"mode", "string", false, "", nullptr, "['scene', 'edit', 'pose']", "string", false},
    {"character", "string", false, "Owned rig required when mode is edit", "", nullptr, "string", false},
};
static const MethodDescriptor desc_rig_set_mode = {
    "rig.set_mode", "rig",
    "Set Scene or scoped Rig Edit viewport interaction mode",
    "Transient, not serialized or undoable. Edit requires an owned unskinned clip-free rig and no active mesh/sculpt/paint edit session. Exit to scene before switching rigs. Errors: unsupported_rig_mode, viewport_edit_mode_conflict, rig_edit_character_locked, rig_not_owned, rig_edit_requires_unskinned, rig_edit_requires_no_clips, unknown_character, scene_locked. Entering Edit also rejects actual flat skin references to owned rig indices even when weighted metadata is missing; rig_edit_requires_unskinned. Pose mode is supported for owned bound rigs. Scene exits Pose and clears transient overrides; Edit requires exiting Pose first.",
    "SceneWrite", "SceneWrite", false, "any",
    "rig|set|mode",
    "rig.get_mode|rig.select_bone|rig.set_rest_transform",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_mode, 2,
    true
};
static const MethodRegistration reg_rig_set_mode(desc_rig_set_mode);

static const MethodParam params_rig_set_overlay_visible[] = {
    {"visible", "bool", false, "Overlay visibility for all visible skeletons", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rig_set_overlay_visible = {
    "rig.set_overlay_visible", "rig",
    "Show or hide the skeleton viewport overlay",
    "Works with skeleton-only and meshless animated imports. Selection/overlay are transient view state, not authoring edits; no undo. Names are import-prefixed. Joint world transforms are row-major 16 floats from evaluated hierarchy globals, never skin-offset matrices. pose_source is bind, graph, controller or ozz. Bind fallback is explicit per node. Independent skeleton root-motion placement and bind/pose editing are subsequent roadmap work.",
    "write", "SceneWrite", false, "ok",
    "rig|set|overlay|visible|skeleton|joint|meshless",
    "rig.list_characters|rig.list_bones|rig.select_bone|rig.get_selected_bone",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_overlay_visible, 1,
    true
};
static const MethodRegistration reg_rig_set_overlay_visible(desc_rig_set_overlay_visible);

static const MethodParam params_rig_set_pose_auto_key[] = {
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rig_set_pose_auto_key = {
    "rig.set_pose_auto_key", "rig",
    "Enable or disable key insertion when a pose preview is applied",
    "Requires an authoring-owned skeleton; mesh binding is optional. Enabling Auto Key requires a selected editable clip. The setting is transient; generated bone keys are canonical AnimationData.",
    "write", "SceneWrite", false, "ok",
    "rig|set|pose|auto|key|FK|bone keys|authoring",
    "rig.set_mode|rig.get_pose_state|rig.preview_pose_locals|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_pose_auto_key, 1,
    true
};
static const MethodRegistration reg_rig_set_pose_auto_key(desc_rig_set_pose_auto_key);

static const MethodParam params_rig_set_pose_frame[] = {
    {"frame", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_rig_set_pose_frame = {
    "rig.set_pose_frame", "rig",
    "Pause playback and move to an integer authoring frame",
    "Requires an authoring-owned skeleton in Pose mode; mesh binding is optional. Pauses playback, moves the shared Timeline frame and discards uncommitted frame-local preview state.",
    "write", "SceneWrite", false, "ok",
    "rig|set|pose|frame|FK|bone keys|authoring",
    "rig.set_mode|rig.get_pose_state|rig.preview_pose_locals|rig.apply_pose_preview",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_pose_frame, 1,
    true
};
static const MethodRegistration reg_rig_set_pose_frame(desc_rig_set_pose_frame);

static const MethodParam params_rig_set_pose_view[] = {
    {"mode", "string", false, "", nullptr, "['rest', 'animated']", "string", false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_set_pose_view = {
    "rig.set_pose_view", "rig",
    "Switch one rig between stored Rest and Animated evaluation views",
    "Transient, not serialized or undoable; does not alter clips or bind data. Rest skips graph/controller/ozz playback and root-motion evaluation for the chosen model. Computes skin matrices from canonical hierarchy rest globals and bind offsets; CPU skinning uses flat TriangleMesh only. Other models continue evaluating. Rig Edit overrides effective view to Rest. Animated resumes assigned clips and refreshes CPU/GPU display even when paused. Source must have canonical skeleton hierarchy for Rest. Errors: invalid_rig_pose_view, unknown_character, rig_pose_view_requires_hierarchy, rig_pose_view_incomplete_bind, rig_pose_view_invalid_bind, invalid_preview_hierarchy, invalid_preview_pose, scene_locked. On import/native reopen, valid skinned characters default to Rest; meshless clips retain prior animated defaults. Explicit per-character views are preserved during append/reinitialization. Rest graphs are excluded from autonomous viewport wake and file-animation reset scheduling. Select animated explicitly to resume existing animation.",
    "SceneWrite", "SceneWrite", false, "any",
    "rig|set|pose|view",
    "rig.get_pose_view|rig.set_mode|anim.sample_clip_binding",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_pose_view, 2,
    true
};
static const MethodRegistration reg_rig_set_pose_view(desc_rig_set_pose_view);

static const MethodParam params_rig_set_rest_transform[] = {
    {"character", "string", false, "Owned rig identity.", nullptr, nullptr, "string", false},
    {"bone", "string", false, "Existing full unique joint key.", nullptr, nullptr, "string", false},
    {"rest_transform", "any", false, "Row-major 16-number local rest transform. Translation and proper rotation only; scale/shear/reflection rejected.", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_rig_set_rest_transform = {
    "rig.set_rest_transform", "rig",
    "Change an owned unskinned clip-free joint local rest position and rotation with undo",
    "Recomputes descendant rest globals/offsets and BoneData/hierarchy/skeletonNodes/ozz caches from canonical NodeHierarchy. Increments persisted revision. Rest transform must be finite and rigid; existing clips must be absent. Service failures return named codes (Python ValueError / IPC code): rig_name_conflict, invalid_rig_name/invalid_bone_name, unknown_rig_template, unknown_character, unknown_parent_bone/unknown_bone, bone_name_conflict, rig_not_owned, rig_edit_requires_unskinned, rig_edit_requires_no_clips, invalid_rest_transform, rig_rest_requires_rigid_transform, scene_locked or history_not_bound. Shape/type errors use Python TypeError/ValueError and IPC invalid_parameter. Validation/staging happens before scene changes. Unskinned staging also scans actual canonical flat scene weight buffers for references to this rig hierarchy indices; references block with rig_edit_requires_unskinned even if weighted metadata is missing, including zero/invalid entries and extra rows. No weighted delete/remap/transfer is implemented.",
    "SceneWrite", "SceneWrite", true, "{ok:true}",
    "rig|set|rest|transform",
    "rig.add_bone|rig.list_bones|project.save|project.open",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_rest_transform, 3,
    true
};
static const MethodRegistration reg_rig_set_rest_transform(desc_rig_set_rest_transform);

static const MethodParam params_rig_set_scene_transform[] = {
    {"scene_transform", "any", false, "16 finite row-major numbers describing translation, proper rotation and positive uniform scale (0.0001 to 10000)", nullptr, nullptr, nullptr, false},
    {"character", "string", false, "Owned meshless rig name", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_set_scene_transform = {
    "rig.set_scene_transform", "rig",
    "Move, rotate or uniformly scale an entire owned meshless rig without editing its rest hierarchy",
    "Scene mode only. Shared service and undo command used by viewport, inspector, Python and IPC. Clips on meshless owned rigs are allowed; local rest, anatomy, bind offsets and clip curves remain unchanged. Native snapshots persist translation/rotation/uniform scale; legacy snapshots default to identity. Positive uniform actor scale in [0.0001, 10000] is supported. Nonuniform scale/shear/reflection are rejected; individual joint rest transforms remain rigid. Errors: unknown_character, rig_not_owned, rig_edit_active, rig_placement_requires_meshless_unskinned, invalid_rig_scene_transform, rig_scene_requires_uniform_scale, rig_revision_overflow, rig_edit_no_change, scene_locked. Placement staging rejects actual flat weight references to owned rig hierarchy indices even if metadata is missing; rig_placement_requires_meshless_unskinned. Per-frame capability queries do not scan all skin buffers.",
    "SceneWrite", "SceneWrite", true, "{ok: true}",
    "rig|set|scene|transform",
    "rig.get_scene_transform|rig.set_rest_transform",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_scene_transform, 2,
    true
};
static const MethodRegistration reg_rig_set_scene_transform(desc_rig_set_scene_transform);

static const MethodParam params_rig_set_selection_pivot[] = {
    {"mode", "string", false, "", nullptr, "['active', 'center']", "string", false},
};
static const MethodDescriptor desc_rig_set_selection_pivot = {
    "rig.set_selection_pivot", "rig",
    "Choose active-joint or selection-center pivot for batch rest gizmos",
    "Transient shared view preference, defaults active. center is arithmetic mean of selected world joint origins; orientation remains active joint basis, local/world axes remain existing viewport choice. Used for rest gizmo in scoped Rig Edit; Scene G/R/S still transforms the whole owned meshless actor. Pivot changes during drag cancel pending rest preview. No geometry/history/project dirty mark, not serialized. Errors rig_selection_invalid_pivot, api_not_bound, scene_locked. Python rt.rig.set_selection_pivot(mode).",
    "SceneWrite", "SceneWrite", false, "{ok: bool}",
    "rig|set|selection|pivot",
    "rig.get_selection|rig.transform_rest",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_selection_pivot, 1,
    true
};
static const MethodRegistration reg_rig_set_selection_pivot(desc_rig_set_selection_pivot);

static const MethodParam params_rig_set_weight_map_visible[] = {
    {"visible", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_rig_set_weight_map_visible = {
    "rig.set_weight_map_visible", "rig",
    "Toggle transient viewport tint for the currently selected bone weights",
    "Same shared API as inspector checkbox. Transient ViewState flag, defaults off, no scene geometry/skin/sculpt protection mask change, no history or project dirty mark; not persisted. Selection changes automatically change displayed bone across owned/imported weighted flat parts. Missing/ambiguous ownership is not guessed. Reuses sculpt scalar triangle tint primitive, reads current deformed flat P/N and object transform. ImGui surface overlay works across viewport modes but has no depth buffer (backface culling only); overlapping surfaces can show through. Bounded display (2M vertices and 120k examined faces) may omit dense parts. No weight painting delivered. Errors api_not_bound, scene_locked; IPC expects boolean visible, invalid_parameter on wrong shape. Python rt.rig.set_weight_map_visible(visible).",
    "SceneWrite", "SceneWrite", false, "{ok: bool}",
    "rig|set|weight|map|visible",
    "rig.get_weight_map_visible|rig.get_weight_map|rig.select_bone",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_set_weight_map_visible, 1,
    true
};
static const MethodRegistration reg_rig_set_weight_map_visible(desc_rig_set_weight_map_visible);

static const MethodParam params_rig_suggest_joint_profile[] = {
    {"character", "string", false, "Exact character name from rig.list_characters.", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_suggest_joint_profile = {
    "rig.suggest_joint_profile", "rig",
    "Propose disabled limb joint rules from explicit anatomy roles and rest geometry",
    "Profile schema version 1: joints array of bone/type/enabled/lock_translation/axis/minimum/maximum/swing. Defaults: free, disabled, lock_translation true, unit axis [1,0,0], twist range [-180,180], swing 180 degrees. Types free/hinge/ball/fixed. Axis is in the joint rest-relative local frame. Ranges must contain neutral zero; no stretch or anatomical certainty is implied. Enabled rules project previews and authored playback; Auto Key records the constrained pose. A fully blocked changed request applies as a successful no-op with no keys/history. Read get_pose_state.limit_hits for projected bones. Queries are read-only; suggestions remain disabled. Set requires owned rig and current nonnegative rig_revision, rejects active Pose preview/render job, preserves rest/weights/clip keys, increments rig revision and is undoable. Native anatomy uses version 2 when rules exist, version 1 otherwise. IK integration, soft limits, elliptical cones and muscle deformation remain later work.",
    "read", "Read", false, "JointProfileProposal",
    "rig|suggest|joint|profile|anatomy|limits|hinge|swing twist|constraints",
    "rig.get_joint_profile|rig.suggest_joint_profile|rig.set_joint_profile|rig.get_pose_state|rig.preview_pose_locals",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_suggest_joint_profile, 1,
    true
};
static const MethodRegistration reg_rig_suggest_joint_profile(desc_rig_suggest_joint_profile);

static const MethodParam params_rig_transform_rest[] = {
    {"bones", "array", false, "Unique selected joint keys, >=1 and <=4096", nullptr, nullptr, "string[]", false},
    {"world_delta", "any", false, "16 row-major finite numbers; rigid world transform about caller-chosen pivot", nullptr, nullptr, nullptr, false},
    {"rig_revision", "float", false, "Expected nonnegative uint64 rig revision from rig.list_bones", nullptr, nullptr, "number", false},
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_transform_rest = {
    "rig.transform_rest", "rig",
    "Apply one rigid world delta to multiple owned unskinned joints as one undo step",
    "Explicit bone names and expected rig_revision from list_bones required. Owned meshless/unskinned/clip-free rest edit gate, including scan of actual flat skin references. Does not require UI Edit but respects another scoped rig edit lock. World_delta is row-major 16 numeric floats and must be finite rigid affine (no scale/reflection). Pure RigBatchRest helper conjugates delta through actor placement, computes all selected original global targets, then derives locals relative to updated parent globals; selected parent+child do not move twice, unselected descendants inherit hierarchy movement. Uses canonical owned NodeHierarchy; common RigEditing::finish rebuilds BoneData/default/parent/index/inverse rest offset, skeletonNodes, ozz/runtime and revision. Stable scene bone IDs; no flat geometry/skin change allowed. Existing RigEditCommand snapshots bone/model plus complete selection for one-step undo/redo; explicit target list becomes selection, existing selected target active retained else last input. UI uses same helper for immutable preview and same API on release; Escape/camera absence/scene load/revision/selection/pivot/operation changes cancel. No-op rejects rig_edit_no_change, stale rig revision rig_edit_stale_revision; empty/duplicate/unknown list rig_selection_empty/rig_selection_duplicate_bone/unknown_bone; limits4096, invalid delta invalid_rest_transform or rig_rest_requires_rigid_transform, invalid parent rig_batch_rest_invalid_parent; existing rig/ownership/skin/clip/overflow gates propagate. api_not_bound/history_not_bound/scene_locked/rig_edit_failed. IPC bool/float/negative revision or invalid matrix/list shape invalid_parameter; Python typed conversion errors may precede service validation. Rest edits persist via native hierarchy/bone snapshot; transient selection/pivot do not. Mirror/batch topology/weighted rebind/pose authoring are not delivered. Python rt.rig.transform_rest(character,bones,world_delta,rig_revision). Existing valid range anchor is retained if it belongs to the target set.",
    "SceneWrite", "SceneWrite", true, "{ok: bool}",
    "rig|transform|rest",
    "rig.select_bones|rig.get_selection|rig.set_rest_transform|rig.list_bones",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_transform_rest, 4,
    true
};
static const MethodRegistration reg_rig_transform_rest(desc_rig_transform_rest);

static const MethodParam params_rig_unbind_mesh[] = {
    {"character", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_unbind_mesh = {
    "rig.unbind_mesh", "rig",
    "Detach all bound mesh parts while preserving the authored skeleton and clips",
    "Owned rigs only. Restores existing parts to bind P_orig/N_orig, clears skin influences and explicit rig membership, but preserves flat topology/materials/UV, actor placement, skeleton hierarchy, anatomy, controls and AnimationData clips. Missing registered parts are removed from the binding registry without manufacturing geometry. One heavy undo step restores geometry, weights, membership and runtime clips. Errors: rig_not_bound, rig_not_owned, ambiguous_character, ambiguous_mesh_name, rig_revision_overflow, api_not_bound, history_not_bound, scene_locked, rig_unbind_failed. Python rt.rig.unbind_mesh(character).",
    "SceneWrite", "SceneWrite", true, "{ok: bool}",
    "rig|unbind|mesh",
    "rig.get_binding|rig.bind_mesh|rig.get_pose_state",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_unbind_mesh, 1,
    true
};
static const MethodRegistration reg_rig_unbind_mesh(desc_rig_unbind_mesh);

static const MethodParam params_rig_weight_stats[] = {
    {"mesh", "string", false, "Exact individual flat mesh nodeName; groups not accepted", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_rig_weight_stats = {
    "rig.weight_stats", "rig",
    "Inspect stored flat mesh skin influence contract",
    "Read-only exact individual TriangleMesh nodeName; no model group or Triangle facade geometry. Existing contract fields retained: max_influences, min/max sums over nonempty rows (null when none), unweighted_vertices, invalid/nonpositive entries, duplicate IDs, descending-order violations, over-four rows, normalization deviations (1e-5), extra rows. contract_valid permits empty rows and checks numeric/top-four format only. fully_weighted is separate. Resolves mesh character through exact canonical nodeHierarchy unique keys or direct flat mesh membership, never authored-name/prefix guessing. ownership=resolved/unresolved/ambiguous; ownership_verified requires a unique owner with hierarchy keys. Checks scene BoneData forward index map, including missing/gap indices and duplicate index assignments; stale reverse caches are not consulted. unknown_bone_entries, ambiguous_bone_entries, foreign_bone_entries are independent; foreign counts require resolved hierarchy ownership. index_range_valid checks known unambiguous indices; bone_indices_verified additionally requires resolved ownership and no foreign entries. weights_valid combines contract_valid, fully_weighted, bone_indices_verified; it does not validate bind matrices or deformation quality. Extra rows fail contract_valid and are not sampled beyond actual DNA vertex count. No mutation/backend invalidation/history. Re-run after edits. Errors: invalid_mesh_name, unknown_mesh, ambiguous_mesh_name, mesh_has_no_geometry, rig_weight_stats_failed, api_not_bound, scene_locked. Python rt.rig.weight_stats(mesh). Initial authored binding registry takes precedence over original source hierarchy/membership; preserves correct owner after multipart binding and native reopen.",
    "Read", "Read", false, "SkinWeightStats",
    "rig|weight|stats",
    "rig.preflight|rig.get_weights",
    nullptr, nullptr, nullptr, nullptr,
    params_rig_weight_stats, 1,
    true
};
static const MethodRegistration reg_rig_weight_stats(desc_rig_weight_stats);

static const MethodParam params_scatter_add_library_source[] = {
    {"group", "string", true, "", nullptr, nullptr, "string", false},
    {"relative_path", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scatter_add_library_source = {
    "scatter.add_library_source", "scatter",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "scatter|add|library|source",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scatter_add_library_source, 2,
    false
};
static const MethodRegistration reg_scatter_add_library_source(desc_scatter_add_library_source);

static const MethodParam params_scatter_add_source[] = {
    {"group", "string", true, "", nullptr, nullptr, "string", false},
    {"mesh", "string", true, "", nullptr, nullptr, "string", false},
    {"align_to_normal", "bool", false, "", "true", nullptr, "bool", false},
    {"rotation_y", "float", false, "", "360.0", nullptr, "number", false},
    {"scale_max", "float", false, "", "1.2", nullptr, "number", false},
    {"scale_min", "float", false, "", "0.8", nullptr, "number", false},
    {"weight", "float", false, "", "1.0", nullptr, "number", false},
};
static const MethodDescriptor desc_scatter_add_source = {
    "scatter.add_source", "scatter",
    "Add a source object that a scatter group may instance",
    nullptr,
    "write", "SceneWrite", false, "any",
    "scatter|add|source|instancing|vegetation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scatter_add_source, 7,
    true
};
static const MethodRegistration reg_scatter_add_source(desc_scatter_add_source);

static const MethodParam params_scatter_clear[] = {
    {"group", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scatter_clear = {
    "scatter.clear", "scatter",
    "Remove the instances of a scatter group, keeping the group",
    nullptr,
    "write", "SceneWrite", false, "any",
    "scatter|clear|instancing|reset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scatter_clear, 1,
    true
};
static const MethodRegistration reg_scatter_clear(desc_scatter_clear);

static const MethodParam params_scatter_create_group[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"target_node", "string", false, "", "", nullptr, "string", false},
    {"target_type", "string", false, "", "mesh", nullptr, "string", false},
};
static const MethodDescriptor desc_scatter_create_group = {
    "scatter.create_group", "scatter",
    "Create a scatter group that instances objects over a target surface",
    nullptr,
    "write", "SceneWrite", false, "any",
    "scatter|create|group|instancing|vegetation|forest|rocks",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scatter_create_group, 3,
    true
};
static const MethodRegistration reg_scatter_create_group(desc_scatter_create_group);

static const MethodParam params_scatter_delete_group[] = {
    {"group", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scatter_delete_group = {
    "scatter.delete_group", "scatter",
    "Delete a scatter group",
    nullptr,
    "write", "SceneWrite", false, "any",
    "scatter|delete|group|instancing|remove",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scatter_delete_group, 1,
    true
};
static const MethodRegistration reg_scatter_delete_group(desc_scatter_delete_group);

static const MethodParam params_scatter_fill[] = {
    {"group", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scatter_fill = {
    "scatter.fill", "scatter",
    "Populate a scatter group and report how many instances were spawned",
    nullptr,
    "write", "SceneWrite", false, "any",
    "scatter|fill|instancing|vegetation|populate|spawn",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scatter_fill, 1,
    true
};
static const MethodRegistration reg_scatter_fill(desc_scatter_fill);

static const MethodParam params_scatter_get_wind[] = {
    {"group", "string", true, "Scatter group id or name", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scatter_get_wind = {
    "scatter.get_wind", "scatter",
    "Return a scatter group's wind animation settings and the wind it actually runs with",
    "With inherit_atmosphere the direction is the climate's and speed/strength are the group's RESPONSE at reference_wind_mps (sway speed x v/v_ref, bend x (v/v_ref)^2); effective_* is what the animation uses. A calm world leaves an inheriting group still. wind_source says 'atmosphere' or 'local'.",
    "read", "Read", false, "any",
    "scatter|get|wind|foliage|atmosphere",
    "scatter.set_wind|world.set_climate",
    nullptr, nullptr, nullptr, nullptr,
    params_scatter_get_wind, 1,
    true
};
static const MethodRegistration reg_scatter_get_wind(desc_scatter_get_wind);

static const MethodDescriptor desc_scatter_list_assets = {
    "scatter.list_assets", "scatter",
    nullptr,
    nullptr,
    "read", "Read", false, "any",
    "scatter|list|assets",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_scatter_list_assets(desc_scatter_list_assets);

static const MethodDescriptor desc_scatter_list_groups = {
    "scatter.list_groups", "scatter",
    "List the scatter groups with their sources, counts and placement settings",
    nullptr,
    "read", "Read", false, "any",
    "scatter|list|groups|instancing|vegetation|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_scatter_list_groups(desc_scatter_list_groups);

static const MethodParam params_scatter_set_settings[] = {
    {"group", "string", true, "Scatter group id or name", nullptr, nullptr, "string", false},
    {"target_count", "int", false, "How many instances to aim for on the next fill", nullptr, nullptr, "number", false},
    {"seed", "int", false, "Placement seed; the same seed reproduces the same layout", nullptr, nullptr, "number", false},
    {"min_distance", "float", false, "Minimum spacing between instances, in metres", nullptr, nullptr, "number", false},
    {"slope_max", "float", false, "Reject ground steeper than this, in degrees", nullptr, nullptr, "number", false},
    {"height_min", "float", false, "Lowest world height that accepts an instance, in metres", nullptr, nullptr, "number", false},
    {"height_max", "float", false, "Highest world height that accepts an instance, in metres", nullptr, nullptr, "number", false},
    {"density_mask", "string", false, "INCLUDE field name; its value is a placement PROBABILITY, so 0.3 thins rather than cuts. Empty string turns it off", nullptr, nullptr, "string", false},
    {"exclusion_mask", "string", false, "EXCLUDE field name; placement is forbidden where the field is >= exclusion_threshold. Empty string turns it off", nullptr, nullptr, "string", false},
    {"exclusion_threshold", "float", false, "Reject at or above this value; drives BOTH exclusion_mask and splat_exclude_channel", nullptr, nullptr, "number", false},
    {"scale_mask", "string", false, "Field name that scales instances. Empty string turns it off", nullptr, nullptr, "string", false},
    {"scale_mask_influence", "float", false, "0 ignores scale_mask, 1 lets it drive scale fully", nullptr, nullptr, "number", false},
    {"splat_include_channel", "int", false, "Splat map channel used as an include weight: -1 off, 0..3 = RGBA", nullptr, nullptr, "number", false},
    {"splat_exclude_channel", "int", false, "Splat map channel used as an exclusion: -1 off, 0..3 = RGBA", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_scatter_set_settings = {
    "scatter.set_settings", "scatter",
    "Patch a scatter group's placement rules and its density / exclusion / scale masks",
    "Only the keys you pass are written; the rest are left alone. The two mask roles are NOT symmetric: density_mask INCLUDES probabilistically (its value is a placement probability, so 0.3 thins a stand), while exclusion_mask FORBIDS placement wherever the field is >= exclusion_threshold. exclusion_threshold is shared by exclusion_mask and splat_exclude_channel. Mask names are terrain analysis fields - get the ones a terrain actually has from terrain.list_fields, and build a combined mask upstream with a Publish Field node rather than expecting more mask slots here. splat channels are -1 (off) or 0..3 (RGBA); an out-of-range channel is refused, not clamped. Read the result back with scatter.list_groups.",
    "write", "SceneWrite", false, "any",
    "scatter|set|settings|foliage|mask|density|exclusion|placement",
    "scatter.list_groups|terrain.list_fields|scatter.fill",
    nullptr, nullptr, nullptr, nullptr,
    params_scatter_set_settings, 14,
    true
};
static const MethodRegistration reg_scatter_set_settings(desc_scatter_set_settings);

static const MethodParam params_scatter_set_wind[] = {
    {"group", "string", true, "Scatter group id or name", nullptr, nullptr, "string", false},
    {"direction", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
    {"inherit_atmosphere", "bool", false, "", nullptr, nullptr, "bool", false},
    {"speed", "float", false, "", nullptr, nullptr, "number", false},
    {"strength", "float", false, "", nullptr, nullptr, "number", false},
    {"turbulence", "float", false, "", nullptr, nullptr, "number", false},
    {"wave_size", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_scatter_set_wind = {
    "scatter.set_wind", "scatter",
    "Set a scatter group's wind animation (enabled, inherit_atmosphere, speed, strength, turbulence, wave_size, direction)",
    "Partial update: omitted keys are left alone; a rejected call changes nothing. Disabling wind restores the rest pose. direction uses its horizontal (x/z) part and is ignored while inherit_atmosphere is on.",
    "write", "SceneWrite", false, "any",
    "scatter|set|wind|foliage|atmosphere",
    "scatter.get_wind",
    nullptr, nullptr, nullptr, nullptr,
    params_scatter_set_wind, 8,
    true
};
static const MethodRegistration reg_scatter_set_wind(desc_scatter_set_wind);

static const MethodParam params_scene_add_primitive[] = {
    {"type", "string", true, "Primitive shape", nullptr, "cube|sphere|plane|cylinder|torus", "string", false},
    {"name", "string", false, "Requested name; a numeric suffix is added if it is taken", "", nullptr, "string", false},
    {"size", "float", false, "Edge length or radius in metres; must be positive", "1.0", nullptr, "number", false},
};
static const MethodDescriptor desc_scene_add_primitive = {
    "scene.add_primitive", "scene",
    "Create a primitive mesh object and return its final name",
    "The name is made unique by suffix, so the returned name may differ from the requested one - always use the returned name afterwards.",
    "write", "SceneWrite", true, "string",
    "scene|add|primitive|create|mesh|cube|sphere|plane|cylinder|torus",
    "scene.delete|scene.set_transform|material.assign",
    nullptr, nullptr, nullptr, nullptr,
    params_scene_add_primitive, 3,
    true
};
static const MethodRegistration reg_scene_add_primitive(desc_scene_add_primitive);

static const MethodParam params_scene_create_mesh[] = {
    {"name", "string", true, "", nullptr, nullptr, nullptr, true},
    {"positions", "array", true, "", nullptr, nullptr, nullptr, true},
    {"indices", "array", true, "", nullptr, nullptr, nullptr, true},
    {"normals", "array", false, "", nullptr, nullptr, nullptr, false},
    {"uvs", "array", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_scene_create_mesh = {
    "scene.create_mesh", "scene",
    "Create a named indexed mesh directly in flat DNA geometry",
    "Studio. Uses the WorldBlueprint v1 mesh compiler and one undoable scene addition. Duplicate names, invalid arrays and degenerate triangles are rejected.",
    "write", "SceneWrite", true, "object",
    "scene|create|mesh",
    "blueprint.apply|blueprint.export|scene.place_on_surface",
    nullptr, nullptr, nullptr, nullptr,
    params_scene_create_mesh, 5,
    true
};
static const MethodRegistration reg_scene_create_mesh(desc_scene_create_mesh);

static const MethodParam params_scene_delete[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scene_delete = {
    "scene.delete", "scene",
    "Delete an object from the scene",
    nullptr,
    "write", "SceneWrite", true, "any",
    "scene|delete|remove",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scene_delete, 1,
    true
};
static const MethodRegistration reg_scene_delete(desc_scene_delete);

static const MethodParam params_scene_duplicate[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scene_duplicate = {
    "scene.duplicate", "scene",
    "Duplicate an object and return the new object's name",
    nullptr,
    "write", "SceneWrite", true, "string",
    "scene|duplicate|copy|clone",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scene_duplicate, 1,
    true
};
static const MethodRegistration reg_scene_duplicate(desc_scene_duplicate);

static const MethodParam params_scene_export_estimate[] = {
    {"geometry", "bool", false, "Count meshes", "true", nullptr, "bool", false},
    {"materials", "bool", false, "Count materials and textures", "true", nullptr, "bool", false},
    {"cameras", "bool", false, "Count the active camera as a glTF camera node", "false", nullptr, "bool", false},
    {"lights", "bool", false, "Count scene lights", "false", nullptr, "bool", false},
    {"animations", "bool", false, "Count animation clips", "true", nullptr, "bool", false},
    {"skinning", "bool", false, "Count skinning data", "true", nullptr, "bool", false},
    {"selected_only", "bool", false, "Estimate the current multi-selection only", "false", nullptr, "bool", false},
    {"bake_terrain_materials", "bool", false, "Assume terrain layers get baked", "true", nullptr, "bool", false},
    {"terrain_bake_resolution", "int", false, "Terrain bake resolution assumed by the estimate", "1024", nullptr, "number", false},
    {"gpu_instancing", "bool", false, "Assume EXT_mesh_gpu_instancing collapses scatter nodes", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_scene_export_estimate = {
    "scene.export_estimate", "scene",
    "Report what an export WOULD cost, without writing anything",
    "The same pre-export estimate the Export Settings panel shows, computed by the same function - so a script can catch the panel drifting away from the writer. It already did: the writer was fixed to read scatter from InstanceManager (on Vulkan scatter is NEVER expanded into world.objects), the panel's estimate was not, and it reported instances=0 for a scene the exporter then wrote a thousand instances of. Compare `instances` here against scene.export_gltf's measured `instances`; a gap means they have drifted again. Note `triangles` counts non-instanced geometry only - add `instance_triangles` for the total. `estimated_peak_mb` covers only geometry the writer must MATERIALISE (legacy Triangle facades); flat SoA meshes stream from where they live and cost no extra heap.",
    "read", "Read", false, "Object with objects, triangles, legacy_triangles, instances, unique_instance_sources, instance_triangles, materialised_instance_triangles, estimated_peak_mb",
    "scene|export|estimate|gltf|cost|preflight|scatter|instances",
    "scene.export_gltf|scatter.list_groups",
    nullptr, nullptr, nullptr, nullptr,
    params_scene_export_estimate, 10,
    true
};
static const MethodRegistration reg_scene_export_estimate(desc_scene_export_estimate);

static const MethodParam params_scene_export_gltf[] = {
    {"path", "string", true, "Output file path; extension must be .glb or .gltf", nullptr, nullptr, "string", false},
    {"geometry", "bool", false, "Write meshes", "true", nullptr, "bool", false},
    {"materials", "bool", false, "Write materials and textures", "true", nullptr, "bool", false},
    {"cameras", "bool", false, "Write the active camera as a glTF camera node", "false", nullptr, "bool", false},
    {"lights", "bool", false, "Write scene lights via KHR_lights_punctual", "false", nullptr, "bool", false},
    {"animations", "bool", false, "Write animation clips as glTF samplers/channels", "true", nullptr, "bool", false},
    {"skinning", "bool", false, "Write the skeleton, JOINTS_0/WEIGHTS_0 and inverse bind matrices", "true", nullptr, "bool", false},
    {"selected_only", "bool", false, "Export only the current multi-selection; fails if nothing is selected", "false", nullptr, "bool", false},
    {"bake_terrain_materials", "bool", false, "Flatten splat-blended terrain layers into export textures", "true", nullptr, "bool", false},
    {"terrain_bake_resolution", "int", false, "Square resolution of each baked terrain texture", "1024", nullptr, "number", false},
    {"gpu_instancing", "bool", false, "Collapse scattered objects sharing one source mesh into EXT_mesh_gpu_instancing nodes", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_scene_export_gltf = {
    "scene.export_gltf", "scene",
    "Export the scene to glTF 2.0 (.glb or .gltf + sidecar .bin) and report measured cost",
    "Written directly from the in-memory flat SoA geometry - no Assimp round trip, no per-triangle facade. Blocks the main thread until the file is closed. The reply carries what was actually written plus a per-phase time breakdown and the writer's own peak heap (peak_writer_mb, NOT process RSS), so export cost is regressable from a script. .glb is capped at 4 GB by its 32-bit chunk length; use .gltf for anything larger.",
    "write", "FilesWrite", false, "Object with path, meshes, primitives, triangles, vertices, nodes, instances, instanced_groups, materials, images, file_bytes, peak_writer_mb and seconds_total/collect/materials/plan/write",
    "scene|export|gltf|glb|save|interchange|asset",
    "scene.import_model|project.save",
    nullptr, nullptr, nullptr, nullptr,
    params_scene_export_gltf, 11,
    true
};
static const MethodRegistration reg_scene_export_gltf(desc_scene_export_gltf);

static const MethodParam params_scene_generate_grains[] = {
    {"type", "string", false, "rock|voronoi|snow|crystal", "voronoi", "rock|voronoi|snow|crystal", nullptr, false},
    {"name", "string", false, "Authoring control", "Grain", nullptr, "string", false},
    {"count", "int", false, "1..64", "12", nullptr, "number", false},
    {"seed", "int", false, "0..2147483647", "1337", nullptr, "number", false},
    {"resolution", "int", false, "2..16; rock mesh resolution or rounded Voronoi edge detail", "4", nullptr, "number", false},
    {"roundness", "float", false, "0..1; rock/voronoi", nullptr, nullptr, "number", false},
    {"roughness", "float", false, "0..0.5; rock displacement or snow irregularity", "0.25", nullptr, "number", false},
    {"aspect", "vec3", false, "each 0.05..5", "[1,1,1]", nullptr, nullptr, false},
    {"arms", "int", false, "3..12; snow", "6", nullptr, "number", false},
    {"branches", "int", false, "0..5 per side; snow", "3", nullptr, "number", false},
    {"branch_length", "float", false, "0.001..0.4, limited by spacing; snow", "0.15", nullptr, "number", false},
    {"thickness", "float", false, "0.005..0.3 relative to arm length; snow", "0.04", nullptr, "number", false},
    {"crystal_sides", "int", false, "3..12", "6", nullptr, "number", false},
    {"tip_height", "float", false, "0..0.9; crystal", "0.3", nullptr, "number", false},
    {"diameter_min", "float", false, "0.00001..100 metres", "0.02", nullptr, "number", false},
    {"diameter_max", "float", false, "diameter_min..100 metres", "diameter_min", nullptr, "number", false},
    {"size_distribution", "string", false, "uniform|log_uniform", "uniform", "uniform|log_uniform", "string", false},
    {"origin", "vec3", false, "finite within +/-1e6 metres", "[0,0,0]", nullptr, nullptr, false},
    {"material", "string", false, "existing material name; mutually exclusive with material_weights", "scene default", nullptr, "string", false},
    {"material_weights", "array", false, "1..32 entries {material: existing name, weight: 0.00001..1000000}", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_scene_generate_grains = {
    "scene.generate_grains", "scene",
    "Generate an editable grain or crystal mesh library in the scene",
    "Independent procedural scene-object generator. Creates editable canonical flat TriangleMesh/DNA geometry as one undo step. Does not select output geometry or bind any emitter, substance or domain. Use Output per-substance geometry selection, or fluid.set_substance_splat_geometry, separately. Generated objects can be used for any scene task. Assignment parameters target_source and domain are not accepted.",
    "write", "SceneWrite", true, "objects, count, requested_count, type, seed, domain, examples[{object, diameter, material_id, triangles}]",
    "scene|generate|grains|mesh|procedural|grain|sand|snow|crystal|voronoi|generator|material|library",
    "scene.add_primitive|scene.object_info|scene.delete|fluid.set_splat_geometry|undo|redo",
    nullptr, nullptr, "scene.object_info|fluid.get", nullptr,
    params_scene_generate_grains, 20,
    true
};
static const MethodRegistration reg_scene_generate_grains(desc_scene_generate_grains);

static const MethodDescriptor desc_scene_get_fbx_reader = {
    "scene.get_fbx_reader", "scene",
    nullptr,
    nullptr,
    "read", "Read", false, "any",
    "scene|get|fbx|reader",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_scene_get_fbx_reader(desc_scene_get_fbx_reader);

static const MethodParam params_scene_get_transform[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scene_get_transform = {
    "scene.get_transform", "scene",
    "Return an object's translation, rotation, scale and full matrix",
    "This is the AUTHORED transform and a solver never writes it: a rigid body can fall for a thousand steps while this keeps returning the spawn pose. To measure physics use scene.get_world_transform.",
    "read", "Read", false, "TransformInfo",
    "scene|get|transform",
    "scene.set_transform|scene.get_world_transform",
    nullptr, nullptr, nullptr, nullptr,
    params_scene_get_transform, 1,
    true
};
static const MethodRegistration reg_scene_get_transform(desc_scene_get_transform);

static const MethodParam params_scene_get_visible[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scene_get_visible = {
    "scene.get_visible", "scene",
    "Report an object's visibility: scene flags plus the instance masks each backend will actually draw/trace",
    "visible/visible_entries come from the scene (Hittable flags). viewport_raster_* / viewport_rt_* / render_rt_* are read back from the Vulkan backends' raster and TLAS masks; -1 means that backend is absent or not Vulkan (no read-back), not zero instances. Hidden in the viewport but still traced in RT shows up only in these counts.",
    "read", "Read", false, "any",
    "scene|get|visible|visibility|outliner|verify|measure",
    "scene.set_visible|scene.object_info",
    nullptr, nullptr, nullptr, nullptr,
    params_scene_get_visible, 1,
    true
};
static const MethodRegistration reg_scene_get_visible(desc_scene_get_visible);

static const MethodParam params_scene_get_world_transform[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scene_get_world_transform = {
    "scene.get_world_transform", "scene",
    "Return an object's SIMULATED world pose: the solver's motion composed onto the authored transform",
    "The rigid solver bakes its motion into the mesh vertices and never writes a transform, so scene.get_transform reports the spawn pose for a body that has been falling for hundreds of steps. Every physics measurement - free fall, buoyancy draft, restitution, settling - has to read this one. The result carries simulated: false when no solver has contributed, which is not the same as the body having stayed still.",
    "read", "Read", false, "any",
    "scene|get|world|transform|physics|simulated|pose|measure|verify",
    "scene.get_transform|physics.step|physics.add_body",
    nullptr, nullptr, "scene.get_transform", nullptr,
    params_scene_get_world_transform, 1,
    true
};
static const MethodRegistration reg_scene_get_world_transform(desc_scene_get_world_transform);

static const MethodParam params_scene_import_model[] = {
    {"path", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scene_import_model = {
    "scene.import_model", "scene",
    "Import a model file (glTF/FBX/OBJ) into the scene",
    nullptr,
    "write", "FilesRead|SceneWrite", false, "any",
    "scene|import|model|load|asset|mesh",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scene_import_model, 1,
    true
};
static const MethodRegistration reg_scene_import_model(desc_scene_import_model);

static const MethodParam params_scene_import_vdb[] = {
    {"path", "string", true, "", nullptr, nullptr, "string", false},
    {"orientation", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_scene_import_vdb = {
    "scene.import_vdb", "scene",
    "Import an OpenVDB volume file into the scene and return its placement",
    "Same import the VDB panel runs: a volume larger than 50 units is scaled to 5, centred on X/Z and sat on Y = 0; a temperature grid gets the fire shader preset, otherwise smoke. orientation 0 = auto (EmberGen axis conversion), 1 = keep file axes, 2 = Z-up to Y-up. gpu_uploaded false means CPU-only, not a failure.",
    "write", "FilesRead|SceneWrite", false, "any",
    "scene|import|vdb|load|asset|volume|smoke|cloud|fire",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scene_import_vdb, 2,
    true
};
static const MethodRegistration reg_scene_import_vdb(desc_scene_import_vdb);

static const MethodDescriptor desc_scene_list_objects = {
    "scene.list_objects", "scene",
    "List every object in the scene by name",
    "Covers both flat SoA meshes and legacy facade objects, so it is the reliable inventory call.",
    "read", "Read", false, "string[]",
    "scene|list|objects|inventory|browse",
    "scene.object_info|scene.object_exists",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_scene_list_objects(desc_scene_list_objects);

static const MethodParam params_scene_object_exists[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scene_object_exists = {
    "scene.object_exists", "scene",
    "Report whether an object with this name exists",
    nullptr,
    "read", "Read", false, "bool",
    "scene|object|exists",
    "scene.list_objects",
    nullptr, nullptr, nullptr, nullptr,
    params_scene_object_exists, 1,
    true
};
static const MethodRegistration reg_scene_object_exists(desc_scene_object_exists);

static const MethodParam params_scene_object_info[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scene_object_info = {
    "scene.object_info", "scene",
    "Report an object's triangle/vertex counts and its local and world bounding box",
    "has_bounds false means the object carries no geometry, and the bound fields are then ABSENT rather than zeroed - a zeroed box would read as a point at the origin. world_size/world_center are derived from the world box and are what an assembly check needs (does this leg actually reach that rail). 'meshes' counts how many meshes carry the name: a multi-material import is one object spread over several meshes, and the counts are the aggregate, not a first-hit sample. 'visible' is the outliner eye (true only if every entry carrying the name is visible); scene.get_visible has the per-backend breakdown.",
    "write", "SceneWrite", false, "ObjectInfo",
    "scene|object|info",
    "scene.list_objects",
    nullptr, nullptr, nullptr, nullptr,
    params_scene_object_info, 1,
    true
};
static const MethodRegistration reg_scene_object_info(desc_scene_object_info);

static const MethodParam params_scene_pick_gpu[] = {
    {"u", "number", true, "normalized X in [0,1]", nullptr, nullptr, "number", false},
    {"v", "number", true, "normalized Y in [0,1], measured UP from the bottom", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_scene_pick_gpu = {
    "scene.pick_gpu", "scene",
    "Pick the object under a screen position using the GPU, reading what the raster viewport actually drew",
    "Immune by construction to the CPU-geometry failure class that scene.pick_ray measures: it draws an object-ID target with the SAME vertex and instance buffers, the SAME draw loop and the SAME (unjittered) viewProj the raster frame used, then reads back one pixel. u,v are normalized screen coordinates in [0,1] with v UP -- never pixels, so the caller never has to know the viewport resolution. The pass runs only on this call and touches nothing the normal frame uses; cost is one frame of vertex work with the raster clipped to a single pixel. Read the three result fields separately and do NOT collapse them: 'ok' says the call ran, 'hit' says there was geometry at that pixel (false is a legitimate answer, not a failure), and 'reason' explains a non-run. The result is resolved by IDENTITY, never by name: the shader writes (mesh slot, instance slot) and the backend converts that to an index into the raster instance list, reported as 'instance_index'. This matters because the OptiX GPU pick was switched off precisely for resolving id -> name -> selection cache, and that cache was stale. GPU culling is deliberately bypassed, since the compacted instance buffer makes gl_InstanceIndex unmappable back to a scene instance.",
    "read", "Read", false, "any",
    "scene|pick|gpu",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scene_pick_gpu, 2,
    true
};
static const MethodRegistration reg_scene_pick_gpu(desc_scene_pick_gpu);

static const MethodParam params_scene_pick_ray[] = {
    {"u", "float", true, "", nullptr, nullptr, "number", false},
    {"v", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_scene_pick_ray = {
    "scene.pick_ray", "scene",
    "Diagnose viewport object picking at a screen position without changing the selection",
    "Answers 'why did the click select the wrong object'. Selection is now GPU-first: the click path calls scene.pick_gpu's backend (an ID render pass on the raster viewport device) for IDENTITY, then hits ONLY the named object on the CPU for the surface record and the distance. This method is the CPU half's instrument and stays meaningful: compare its linear_object against scene.pick_gpu at the same u,v, because a disagreement between them is now a disagreement between what is DRAWN and what would be SELECTED. The legacy OptiX pick buffer (getPickedObjectId, ensurePickBuffers, params.pick_buffer and its kernel writes) has been removed outright, so there is exactly one GPU pick path and it is the raster one this method is compared against. This method builds the camera ray from normalized screen coordinates (u,v in [0,1], v up -- NOT pixels, so the caller never has to know the current viewport resolution) and then asks the two picking paths SEPARATELY: the CPU BVH, and a linear scan over scene.world.objects that ignores the BVH entirely. Read 'paths_agree' first. FALSE means the BVH disagrees with brute force, which is what a stale BVH looks like: its AABB pruning drops a small object and returns a larger neighbour, and because the interactive path queries the BVH FIRST and only falls back to the scan when the BVH misses, the wrong answer wins and the scan that would have corrected it never runs. Both hits missing is NOT agreement and is reported as paths_agree false. 'world_objects' catches the other root: if it is small or zero the objects never reached world.objects at all (flat SoA seen only through the facade, or scatter not expanded on Vulkan) and no picking path can find them. 'ray_divergence_deg' separates a third cause -- the render ray carries lens distortion and a random aperture sample while the raster viewport draws a deterministic pinhole, so with depth_of_field on the two differ per click and small objects are missed at random; 'interactive_fallback_ray' says which one selection would actually have used. Then read 'linear_handles_agree'. The interactive selection tries rec.triangle (facade) FIRST and rec.tri_mesh (flat SoA) second, and resolves the facade branch through a tri_to_index lookup; in this repo geometry is always flat SoA and the facade is the legacy path, so when both handles are populated and they name different objects the hit is correct while the SELECTION is wrong -- the exact shape of 'a small object is picked but the wrong one gets selected'. Two empty handles are not agreement and are reported as false. Read 'gate_blocks_selection' BEFORE any of the above: the ray can be perfectly healthy while selection is dead, because the click never reaches the pick code. Measured 2026-09-16 -- selection stopped working entirely in a session while this method reported paths_agree true, divergence 0 and a correct hit; the user had to restart the app because the gate could not be asked. The gate fields are the STICKY ones, the ones that stay true and are only cleared by a scene or project reload, which is what 'reopening fixed it' actually means: rigView.edit_mode (rig edit owns the mouse and handleMouseSelection returns immediately), hud_captured_mouse (an overlay swallowed the click and the flag is only reset on the next click that is also swallowed) and is_dragging. Per-frame values like WantCaptureMouse and ImGuizmo::IsOver are deliberately NOT published: sampled outside an actual click they are meaningless, and reporting them as the gate would be an instrument describing something it did not measure. Unlike scene.raycast, which takes an origin and direction you already know, this one constructs the ray the viewport would and reports the disagreement.",
    "read", "Read", false, "any",
    "scene|pick|ray",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scene_pick_ray, 2,
    true
};
static const MethodRegistration reg_scene_pick_ray(desc_scene_pick_ray);

static const MethodParam params_scene_place_on_surface[] = {
    {"name", "string", true, "", nullptr, nullptr, nullptr, true},
    {"origin", "vec3", true, "", nullptr, nullptr, nullptr, true},
    {"direction", "vec3", true, "", nullptr, nullptr, nullptr, true},
    {"filter", "string", false, "", "mesh_and_terrain", "mesh_and_terrain|terrain_only|ground_plane", nullptr, false},
    {"offset", "float", false, "", "0", nullptr, nullptr, false},
    {"align_to_normal", "bool", false, "", "true", nullptr, nullptr, false},
};
static const MethodDescriptor desc_scene_place_on_surface = {
    "scene.place_on_surface", "scene",
    "Place a flat mesh pivot on a raycast surface",
    "Studio. Casts against other authored flat meshes and terrain with the standard ground-plane fallback. Optional alignment rotates the local +Y axis toward the hit normal. The signed offset is along the normal. One undoable transform.",
    "write", "SceneWrite", true, "object",
    "scene|place|on|surface",
    "scene.raycast|scene.create_mesh|undo|redo",
    nullptr, nullptr, nullptr, nullptr,
    params_scene_place_on_surface, 6,
    true
};
static const MethodRegistration reg_scene_place_on_surface(desc_scene_place_on_surface);

static const MethodParam params_scene_raycast[] = {
    {"origin", "vec3", false, "Ray origin in world space", nullptr, nullptr, nullptr, false},
    {"direction", "vec3", false, "Ray direction; normalized internally, must be non-zero", nullptr, nullptr, nullptr, false},
    {"filter", "string", false, "mesh_and_terrain (default) | terrain_only | ground_plane. An unknown value is REFUSED, not defaulted: silently widening a terrain_only query would report a mesh hit that looks correct", "mesh_and_terrain", nullptr, "string", false},
};
static const MethodDescriptor desc_scene_raycast = {
    "scene.raycast", "scene",
    "Reports what a ray hits: scene geometry, terrain, or the Y=0 ground plane. This is the VALUE behind the viewport's draw-on-surface tools - without it that workflow is reachable only by clicking, and therefore not testable.",
    "Returns hit, kind (mesh|terrain|ground_plane|none), object (hit mesh name; empty for terrain and the ground plane), position, normal and distance. The mesh and terrain hits are compared by distance, so a mesh behind the terrain does not win.",
    "read", "Read", false, "any",
    "scene|raycast",
    "spline.append_point|terrain.sample_height|scene.list_objects",
    nullptr, nullptr, nullptr, nullptr,
    params_scene_raycast, 3,
    true
};
static const MethodRegistration reg_scene_raycast(desc_scene_raycast);

static const MethodParam params_scene_set_fbx_reader[] = {
    {"reader", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_scene_set_fbx_reader = {
    "scene.set_fbx_reader", "scene",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "scene|set|fbx|reader",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_scene_set_fbx_reader, 1,
    false
};
static const MethodRegistration reg_scene_set_fbx_reader(desc_scene_set_fbx_reader);

static const MethodParam params_scene_set_transform[] = {
    {"name", "string", true, "Object name", nullptr, nullptr, "string", false},
    {"matrix", "matrix", false, "Row-major 4x4 matrix; wins over the component form when both are sent", nullptr, nullptr, nullptr, false},
    {"translation", "vec3", false, "World position in metres", nullptr, nullptr, "vec3", false},
    {"rotation", "vec3", false, "Euler angles in degrees", nullptr, nullptr, "vec3", false},
    {"scale", "vec3", false, "Per-axis scale factors", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_scene_set_transform = {
    "scene.set_transform", "scene",
    "Set an object's transform, either as a matrix or as translation/rotation/scale components",
    "Send `matrix`, or any combination of translation/rotation/scale - components you omit keep their current value. Rotation is in degrees.",
    "write", "SceneWrite", true, "any",
    "scene|set|transform|move|rotate|scale|position|placement",
    "scene.get_transform",
    nullptr, nullptr, nullptr, nullptr,
    params_scene_set_transform, 5,
    true
};
static const MethodRegistration reg_scene_set_transform(desc_scene_set_transform);

static const MethodParam params_scene_set_visible[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"visible", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_scene_set_visible = {
    "scene.set_visible", "scene",
    "Show or hide an object without deleting it (the outliner eye)",
    "Same path as the outliner toggle: every scene entry carrying the name (flat meshes, facades and their parentMesh, instances) flips, then the viewport AND render backend instance masks are updated. Showing a pending-delete object is refused. Not undoable; marks the project modified and resets accumulation.",
    "write", "SceneWrite", false, "any",
    "scene|set|visible|visibility|hide|show|outliner|isolate|cost",
    "scene.get_visible|scene.object_info",
    nullptr, nullptr, "scene.get_visible", nullptr,
    params_scene_set_visible, 2,
    true
};
static const MethodRegistration reg_scene_set_visible(desc_scene_set_visible);

static const MethodParam params_script_run_file[] = {
    {"path", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_script_run_file = {
    "script.run_file", "script",
    "Run a Python script file inside the application",
    nullptr,
    "write", "Scripts|FilesRead", false, "any",
    "script|run|file|python|automation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_script_run_file, 1,
    true
};
static const MethodRegistration reg_script_run_file(desc_script_run_file);

static const MethodParam params_sculpt_get[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_sculpt_get = {
    "sculpt.get", "sculpt",
    "Report an object's sculpt state: vertex count and mask range",
    nullptr,
    "read", "Read", false, "any",
    "sculpt|get|mesh",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sculpt_get, 1,
    true
};
static const MethodRegistration reg_sculpt_get(desc_sculpt_get);

static const MethodParam params_sculpt_mask_operation[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"operation", "string", true, "", nullptr, nullptr, "string", false},
    {"seed", "int", false, "", "1337", nullptr, "number", false},
    {"undo", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_sculpt_mask_operation = {
    "sculpt.mask_operation", "sculpt",
    "Run an operation over the sculpt mask (invert, clear, grow, ...)",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sculpt|mask|operation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sculpt_mask_operation, 4,
    true
};
static const MethodRegistration reg_sculpt_mask_operation(desc_sculpt_mask_operation);

static const MethodParam params_sculpt_paint_mask[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"radius", "float", true, "", nullptr, nullptr, "number", false},
    {"value", "float", true, "", nullptr, nullptr, "number", false},
    {"points", "any", false, "", nullptr, nullptr, nullptr, false},
    {"strength", "float", false, "", "1.0", nullptr, "number", false},
    {"undo", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_sculpt_paint_mask = {
    "sculpt.paint_mask", "sculpt",
    "Paint the sculpt mask on a mesh",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sculpt|paint|mask",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sculpt_paint_mask, 6,
    true
};
static const MethodRegistration reg_sculpt_paint_mask(desc_sculpt_paint_mask);

static const MethodParam params_sculpt_stroke[] = {
    {"object", "string", true, "", nullptr, nullptr, "string", false},
    {"tool", "string", true, "", nullptr, nullptr, "string", false},
    {"points", "array", true, "Stroke path: list of [x, y, z] world points. Required - a stroke with no points does nothing.", nullptr, nullptr, nullptr, false},
    {"direction", "vec3", false, "", nullptr, nullptr, "vec3", false},
    {"falloff", "float", false, "", "0.75", nullptr, "number", false},
    {"radius", "float", false, "", "0.25", nullptr, "number", false},
    {"seed", "int", false, "", "1337", nullptr, "number", false},
    {"strength", "float", false, "", "0.05", nullptr, "number", false},
    {"undo", "bool", false, "", "true", nullptr, "bool", false},
    {"use_mask", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_sculpt_stroke = {
    "sculpt.stroke", "sculpt",
    "Apply a sculpt brush stroke to a mesh",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sculpt|stroke|mesh|deform|brush",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sculpt_stroke, 10,
    true
};
static const MethodRegistration reg_sculpt_stroke(desc_sculpt_stroke);

static const MethodDescriptor desc_select_all_objects = {
    "select.all_objects", "select",
    "Select every object in the scene",
    nullptr,
    "write", "SceneWrite", false, "any",
    "select|all|objects|selection",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_select_all_objects(desc_select_all_objects);

static const MethodDescriptor desc_select_clear = {
    "select.clear", "select",
    "Clear the selection",
    nullptr,
    "write", "SceneWrite", false, "any",
    "select|clear|selection",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_select_clear(desc_select_clear);

static const MethodParam params_select_deselect_object[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_select_deselect_object = {
    "select.deselect_object", "select",
    "Remove one object from the selection",
    nullptr,
    "write", "SceneWrite", false, "any",
    "select|deselect|object|selection",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_select_deselect_object, 1,
    true
};
static const MethodRegistration reg_select_deselect_object(desc_select_deselect_object);

static const MethodParam params_select_light[] = {
    {"index", "int", true, "", nullptr, nullptr, "number", false},
    {"additive", "bool", false, "", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_select_light = {
    "select.light", "select",
    "Select a light by index, optionally adding to the current selection",
    nullptr,
    "write", "SceneWrite", false, "any",
    "select|light|selection",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_select_light, 2,
    true
};
static const MethodRegistration reg_select_light(desc_select_light);

static const MethodDescriptor desc_select_list = {
    "select.list", "select",
    "List the currently selected objects and lights",
    nullptr,
    "read", "Read", false, "SelectionEntry[]",
    "select|list|selection",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_select_list(desc_select_list);

static const MethodParam params_select_object[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"additive", "bool", false, "", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_select_object = {
    "select.object", "select",
    "Select an object by name, optionally adding to the current selection",
    nullptr,
    "write", "SceneWrite", false, "any",
    "select|object|selection",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_select_object, 2,
    true
};
static const MethodRegistration reg_select_object(desc_select_object);

static const MethodDescriptor desc_sim_control_state = {
    "sim.control_state", "sim",
    "Who is currently driving the solvers, and an epoch that changes whenever anything re-poses them",
    "Read epoch before and after a measurement. If it changed, the solvers were re-posed under you - the user scrubbed, playback ran, or a reset fired - and the numbers you just read are not a physics result. Without this a reverted pose and a body that never moved read exactly the same. driver says which of those it was; script_driving is true while physics.step holds the timeline, which it keeps only until the user scrubs, plays or stops. dropped_seeds names any fluid domain whose one-shot fluid.seed() (no persistent=true) the most recent auto-reset wiped and did NOT refill -- that auto-reset fires from a config-signature change ANYWHERE in the scene (e.g. an unrelated fluid.create_domain), so a domain's particles can go to zero with no error at all; check this field when that happens instead of assuming a reader fault. last_rewind: null until the setup-signature watcher first sees a change; then {frame, first_changed_part, absorbed, fluid_affected}. first_changed_part is the first signature section that differed from the last matching tick (e.g. \"domain 'X' grid/gas\", \"fluid 'X' thermal/solver/seed\", \"emitters / colliders\"). absorbed=true: the seed-start drift guard kept the bake (a write-back right after the first seeded step), no rewind ran. rewind_history: the last 8 such records, oldest first (a later edit's rewind does not overwrite an earlier drift). Fluid sections are split into \"fluid 'X' thermal\" and \"fluid 'X' solver/seed\".",
    "read", "Read", false, "any",
    "sim|control|state|simulation|epoch|driver|timeline|measure|verify|fluid|seed",
    "physics.step|timeline.set_frame|timeline.get_frame|scene.get_world_transform|fluid.seed|fluid.create_domain",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_sim_control_state(desc_sim_control_state);

static const MethodParam params_sim_create_unified_domain[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", true},
    {"bounds_min", "vec3", true, "", nullptr, nullptr, nullptr, true},
    {"bounds_max", "vec3", true, "", nullptr, nullptr, nullptr, true},
    {"voxel_size", "float", false, "", "0.1", nullptr, nullptr, false},
    {"gas_enabled", "bool", false, "", "true", nullptr, "bool", false},
    {"liquid_enabled", "bool", false, "", "true", nullptr, "bool", false},
    {"default_substance", "string", false, "", "Water", nullptr, nullptr, false},
};
static const MethodDescriptor desc_sim_create_unified_domain = {
    "sim.create_unified_domain", "sim",
    "Create an authored unified Matter domain",
    "Studio. Gas and liquid share one canonical domain descriptor. Active solver initialization follows the existing runtime lifecycle.",
    "write", "SceneWrite", false, "any",
    "sim|create|unified|domain",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_create_unified_domain, 7,
    true
};
static const MethodRegistration reg_sim_create_unified_domain(desc_sim_create_unified_domain);

static const MethodDescriptor desc_sim_get_mode = {
    "sim.get_mode", "sim",
    "Read timeline/live simulation mode and playback/cache state",
    "Returns the same read-only state as timeline.transport. timeline mode bakes/scrubs and stops when playback stops; live mode free-runs while playback is paused.",
    "read", "Read", false, "any",
    "sim|get|mode|simulation|read",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_sim_get_mode(desc_sim_get_mode);

static const MethodParam params_sim_move_domain[] = {
    {"delta", "vec3", true, "", nullptr, nullptr, "vec3", false},
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_sim_move_domain = {
    "sim.move_domain", "sim",
    "Translate a gas or fluid grid domain and carry its unparented flow sources with it",
    "READ 'sources_carried'. Moving a domain used to move only the box: its emitters stayed at their old world positions, so the re-simulated smoke reappeared where it always had been -- which reads as a STALE CACHE rather than as stale emitters. Two symptoms, one cause, and the wrong story is the easier one to believe. A move that reports sources_carried = 0 on a domain that visibly owns emitters means those emitters are PARENTED: a parented source follows its parent object, not the domain, because one position cannot have two authorities. Keyframed source positions are translated too - moving only the live position looks correct until the next timeline evaluation writes the old keyed world position straight back. One method covers BOTH domain types because gas and fluid share SimulationGridDomainDesc; separate gas/fluid movers would be two bodies that must not diverge. The call also republishes the domain state (the solver and the RT volume read that, not the descriptor, and while the timeline is parked no step runs to publish it) and drops the frame cache, whose baked frames belong to the old box.",
    "write", "SceneWrite", false, "any",
    "sim|move|domain|gas|fluid|emitter",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_move_domain, 2,
    true
};
static const MethodRegistration reg_sim_move_domain(desc_sim_move_domain);

static const MethodParam params_sim_set_mode[] = {
    {"mode", "string", true, "", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_sim_set_mode = {
    "sim.set_mode", "sim",
    "Select timeline bake/scrub or live free-run simulation",
    "mode must be exactly timeline or live; unknown values reject before mutation. Uses the same core as both Simulation Mode panels, drains GPU consumers on change and releases manual-step ownership. Same-mode requests are no-ops. Final render jobs reject mutations. Returns timeline.transport state; does not change playing.",
    "write", "SceneWrite", false, "any",
    "sim|set|mode|simulation|write",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_set_mode, 1,
    true
};
static const MethodRegistration reg_sim_set_mode(desc_sim_set_mode);

static const MethodParam params_sim_cache_bake[] = {
    {"cache_dir", "string", true, "", nullptr, nullptr, "string", false},
    {"end_frame", "int", true, "", nullptr, nullptr, "number", false},
    {"fps", "float", false, "", "24.0", nullptr, "number", false},
    {"start_frame", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_sim_cache_bake = {
    "sim_cache.bake", "sim_cache",
    "Bake a frame range of the simulation to the cache",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sim_cache|sim|cache|bake|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_cache_bake, 4,
    true
};
static const MethodRegistration reg_sim_cache_bake(desc_sim_cache_bake);

static const MethodParam params_sim_cache_clear[] = {
    {"ram_only", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_sim_cache_clear = {
    "sim_cache.clear", "sim_cache",
    "Clear the simulation cache",
    "ram_only:true drops the RAM timeline frames but keeps the disk bake bound, so the next timeline read streams from disk. Playback prefers RAM (which carries more state than the disk format), so a disk-format test must use it.",
    "write", "SceneWrite", false, "any",
    "sim_cache|sim|cache|clear|simulation|reset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_cache_clear, 1,
    true
};
static const MethodRegistration reg_sim_cache_clear(desc_sim_cache_clear);

static const MethodDescriptor desc_sim_cache_status = {
    "sim_cache.status", "sim_cache",
    "Report the simulation cache: valid range, frames in RAM, cache directory and the config signature",
    "The config signature is what decides whether a bake is still valid; when it changes, cached frames belong to a different setup. A live force-field edit keeps the past on purpose (only frames after the current one are dropped): predates_edit_frame >= 0 says cached frames up to it were simulated with the OLD setup and replaying from 0 shows it; predates_edit_reason names the edit. -1 = none. A full reset clears it.",
    "read", "Read", false, "any",
    "sim_cache|sim|cache|status|simulation|bake|verify",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_sim_cache_status(desc_sim_cache_status);

static const MethodParam params_sim_graph_add_node[] = {
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"type", "string", true, "", nullptr, nullptr, "string", false},
    {"owner", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_sim_graph_add_node = {
    "sim_graph.add_node", "sim_graph",
    "Add a node of the given type to a simulation graph",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sim_graph|sim|graph|add|node|simulation|nodes|create",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_graph_add_node, 3,
    true
};
static const MethodRegistration reg_sim_graph_add_node(desc_sim_graph_add_node);

static const MethodParam params_sim_graph_apply[] = {
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"allow_restart", "bool", false, "", "false", nullptr, "bool", false},
    {"owner", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_sim_graph_apply = {
    "sim_graph.apply", "sim_graph",
    "Apply an evaluated simulation graph, reporting what was applied, refused or held",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sim_graph|sim|graph|apply|simulation|nodes|commit",
    "sim_graph.evaluate",
    nullptr, nullptr, nullptr, nullptr,
    params_sim_graph_apply, 3,
    true
};
static const MethodRegistration reg_sim_graph_apply(desc_sim_graph_apply);

static const MethodParam params_sim_graph_clear[] = {
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"owner", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_sim_graph_clear = {
    "sim_graph.clear", "sim_graph",
    "Remove every node from a simulation graph",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sim_graph|sim|graph|clear|simulation|nodes|reset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_graph_clear, 2,
    true
};
static const MethodRegistration reg_sim_graph_clear(desc_sim_graph_clear);

static const MethodDescriptor desc_sim_graph_clear_overrides = {
    "sim_graph.clear_overrides", "sim_graph",
    "Drop the overrides a simulation graph is holding",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sim_graph|sim|graph|clear|overrides|simulation|nodes|reset",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_sim_graph_clear_overrides(desc_sim_graph_clear_overrides);

static const MethodParam params_sim_graph_connect[] = {
    {"from_node", "int", true, "", nullptr, nullptr, "number", false},
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"to_node", "int", true, "", nullptr, nullptr, "number", false},
    {"from_pin", "int", false, "", "0", nullptr, "number", false},
    {"owner", "string", false, "", "", nullptr, "string", false},
    {"to_pin", "int", false, "", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_sim_graph_connect = {
    "sim_graph.connect", "sim_graph",
    "Connect two nodes in a simulation graph",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sim_graph|sim|graph|connect|simulation|nodes|wire",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_graph_connect, 6,
    true
};
static const MethodRegistration reg_sim_graph_connect(desc_sim_graph_connect);

static const MethodDescriptor desc_sim_graph_couplings = {
    "sim_graph.couplings", "sim_graph",
    "Report declared versus actually running couplings between simulation domains",
    "declared_not_running and running_not_declared are the two ways a graph and the live solvers can disagree.",
    "read", "Read", false, "any",
    "sim_graph|sim|graph|couplings|simulation|nodes|coupling|verify|diagnostics",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_sim_graph_couplings(desc_sim_graph_couplings);

static const MethodParam params_sim_graph_create[] = {
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"owner", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_sim_graph_create = {
    "sim_graph.create", "sim_graph",
    "Create a simulation node graph for a scope and owner",
    "Scope and owner are mandatory and identify what the graph drives; a graph is not global.",
    "write", "SceneWrite", false, "any",
    "sim_graph|sim|graph|create|simulation|nodes|scope",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_graph_create, 2,
    true
};
static const MethodRegistration reg_sim_graph_create(desc_sim_graph_create);

static const MethodParam params_sim_graph_delete[] = {
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"owner", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_sim_graph_delete = {
    "sim_graph.delete", "sim_graph",
    "Delete a simulation node graph",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sim_graph|sim|graph|delete|simulation|nodes|remove",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_graph_delete, 2,
    true
};
static const MethodRegistration reg_sim_graph_delete(desc_sim_graph_delete);

static const MethodParam params_sim_graph_domain_intersections[] = {
    {"domain", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_sim_graph_domain_intersections = {
    "sim_graph.domain_intersections", "sim_graph",
    "Report which force fields and colliders geometrically overlap a domain's box",
    "A MEASUREMENT, not a declared link - neither force fields nor colliders carry a domain field, because force is spatial. Bounding-volume overlap, not exact clipping: an obb collider's box ignores rotation (over-reports only, never hides a real intersection); mesh_sdf/convex/mesh_bvh colliders report measurable=false rather than a guessed non-intersection.",
    "read", "Read", false, "any",
    "sim_graph|sim|graph|domain|intersections|simulation|nodes|forcefield|collider|measure|diagnostics",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_graph_domain_intersections, 1,
    true
};
static const MethodRegistration reg_sim_graph_domain_intersections(desc_sim_graph_domain_intersections);

static const MethodParam params_sim_graph_evaluate[] = {
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"owner", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_sim_graph_evaluate = {
    "sim_graph.evaluate", "sim_graph",
    "Evaluate a simulation graph and report the commands it would issue, without applying them",
    "The graph DECLARES; the solver REPORTS. Evaluate first, then apply - that split is what makes a graph inspectable.",
    "read", "Read", false, "any",
    "sim_graph|sim|graph|evaluate|simulation|nodes|dry-run|inspect",
    "sim_graph.apply|sim_graph.couplings",
    nullptr, nullptr, nullptr, nullptr,
    params_sim_graph_evaluate, 2,
    true
};
static const MethodRegistration reg_sim_graph_evaluate(desc_sim_graph_evaluate);

static const MethodDescriptor desc_sim_graph_list = {
    "sim_graph.list", "sim_graph",
    "List the simulation node graphs with their scope, owner and whether the owner still exists",
    "owner_missing means the graph outlived the entity it was written for - it will not run.",
    "read", "Read", false, "any",
    "sim_graph|sim|graph|list|simulation|nodes|inventory|scope",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_sim_graph_list(desc_sim_graph_list);

static const MethodParam params_sim_graph_nodes[] = {
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"owner", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_sim_graph_nodes = {
    "sim_graph.nodes", "sim_graph",
    "List a simulation graph's nodes, their channels, sources and restart requirements",
    nullptr,
    "read", "Read", false, "any",
    "sim_graph|sim|graph|nodes|simulation",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_graph_nodes, 2,
    true
};
static const MethodRegistration reg_sim_graph_nodes(desc_sim_graph_nodes);

static const MethodParam params_sim_graph_set_node[] = {
    {"key", "string", true, "", nullptr, nullptr, "string", false},
    {"node", "int", true, "", nullptr, nullptr, "number", false},
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"value", "string", true, "", nullptr, nullptr, "string", false},
    {"owner", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_sim_graph_set_node = {
    "sim_graph.set_node", "sim_graph",
    "Set a text-valued key on a simulation node",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sim_graph|sim|graph|set|node|simulation|nodes|configure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_graph_set_node, 5,
    true
};
static const MethodRegistration reg_sim_graph_set_node(desc_sim_graph_set_node);

static const MethodParam params_sim_graph_set_node_value[] = {
    {"key", "string", true, "", nullptr, nullptr, "string", false},
    {"node", "int", true, "", nullptr, nullptr, "number", false},
    {"scope", "string", true, "", nullptr, nullptr, "string", false},
    {"value", "float", true, "", nullptr, nullptr, "number", false},
    {"owner", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_sim_graph_set_node_value = {
    "sim_graph.set_node_value", "sim_graph",
    "Set a numeric key on a simulation node",
    nullptr,
    "write", "SceneWrite", false, "any",
    "sim_graph|sim|graph|set|node|value|simulation|nodes|configure",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_sim_graph_set_node_value, 5,
    true
};
static const MethodRegistration reg_sim_graph_set_node_value(desc_sim_graph_set_node_value);

static const MethodDescriptor desc_spline_animation_self_test = {
    "spline.animation.self_test", "spline",
    "Run the deterministic spline transform, control-point and radius interpolation self-test",
    nullptr,
    "read", "Read", false, "{ok:bool,details:string}",
    "spline|animation|self|test|selftest|validation",
    "spline.keyframe.insert|spline.keyframe.list",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_spline_animation_self_test(desc_spline_animation_self_test);

static const MethodParam params_spline_append_point[] = {
    {"name", "string", true, "Spline object name, as reported by spline.list", nullptr, nullptr, "string", false},
    {"position", "vec3", false, "Point position in the spline's LOCAL space", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_spline_append_point = {
    "spline.append_point", "spline",
    "Appends a control point at the tail of an open spline, valid from ZERO points. spline.extrude needs two existing points to derive a tangent, so it can extend a curve but never build one.",
    "Returns the inserted index. Pair with scene.raycast to reproduce the viewport draw-on-surface flow from script. Keyframe topology propagation runs only once the curve has more than two points, because the first two create the curve rather than change its shape.",
    "write", "SceneWrite", false, "any",
    "spline|append|point",
    "spline.create|spline.extrude|scene.raycast|spline.get",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_append_point, 2,
    true
};
static const MethodRegistration reg_spline_append_point(desc_spline_append_point);

static const MethodParam params_spline_create[] = {
    {"primitive", "string", false, "Initial spline shape", "open_line", "circle|rectangle|open_line|open_arc", "string", false},
    {"name", "string", false, "Requested object name; made unique when necessary", "Spline", nullptr, "string", false},
    {"plane", "string", false, "Authoring plane", "xy", "xy|xz|yz", "string", false},
};
static const MethodDescriptor desc_spline_create = {
    "spline.create", "spline",
    "Create an editable spline source through the canonical scene-object service",
    "Returns the unique scene name. The operation is undoable and produces the same SplineObject used by the viewport UI, Python and Geometry Nodes. primitive also accepts 'empty' (no points) and plane also accepts 'free' - the pair that starts a drawn route, since a profile is planar but a path is not.",
    "write", "SceneWrite", true, "string",
    "spline|create|curve|authoring|undo",
    "spline.list|spline.get|scene.delete|nodes.create_graph",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_create, 3,
    true
};
static const MethodRegistration reg_spline_create(desc_spline_create);

static const MethodParam params_spline_extrude[] = {
    {"name", "string", true, "Spline object name", nullptr, nullptr, "string", false},
    {"endpoint", "int", true, "0 for first endpoint or last point index", nullptr, nullptr, "number", false},
    {"position", "float[3]", true, "New control point position", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_spline_extrude = {
    "spline.extrude", "spline",
    "Extrude an open spline endpoint to a new control point",
    "Only endpoint 0 or the final point is accepted, and closed splines are rejected.",
    "write", "SceneWrite", false, "{index:int}",
    "spline|extrude|endpoint|profile",
    "spline.get|spline.insert_point",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_extrude, 3,
    true
};
static const MethodRegistration reg_spline_extrude(desc_spline_extrude);

static const MethodParam params_spline_get[] = {
    {"name", "string", true, "Spline object name", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_spline_get = {
    "spline.get", "spline",
    "Read the versioned JSON authoring payload of a spline",
    "The payload includes curve type, plane, closed state, render transform, pivot_offset, optional cubic B-Spline knots and all point/handle data.",
    "read", "Read", false, "SplinePayload",
    "spline|get|serialize|profile|curve",
    "spline.set|spline.list",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_get, 1,
    true
};
static const MethodRegistration reg_spline_get(desc_spline_get);

static const MethodParam params_spline_insert_point[] = {
    {"name", "string", true, "Spline object name", nullptr, nullptr, "string", false},
    {"segment", "int", true, "Zero-based segment start index", nullptr, nullptr, "number", false},
    {"t", "float", true, "Segment parameter in [0,1]", "0.5", nullptr, "number", false},
};
static const MethodDescriptor desc_spline_insert_point = {
    "spline.insert_point", "spline",
    "Insert a control point on a spline segment at normalized parameter t",
    "Bezier insertion preserves the curve with De Casteljau; Linear insertion splits the segment; cubic B-Spline insertion uses shape-preserving Boehm knot insertion.",
    "write", "SceneWrite", false, "{index:int}",
    "spline|insert|point|subdivide|bezier|linear",
    "spline.subdivide|spline.get",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_insert_point, 3,
    true
};
static const MethodRegistration reg_spline_insert_point(desc_spline_insert_point);

static const MethodParam params_spline_keyframe_insert[] = {
    {"name", "string", true, "Spline object name", nullptr, nullptr, "string", false},
    {"frame", "int", true, "Non-negative timeline frame", nullptr, nullptr, "number", false},
    {"object_transform", "bool", false, "Capture the spline object's location, rotation and scale", "True", nullptr, "bool", false},
    {"points", "bool", false, "Capture all control positions, handles, radius/user data and colors", "True", nullptr, "bool", false},
};
static const MethodDescriptor desc_spline_keyframe_insert = {
    "spline.keyframe.insert", "spline",
    "Capture spline object transform and control-point deformation at a timeline frame",
    "Point keys include Linear, Bezier and B-Spline controls, Bezier handles, radius/user data and color. Point count, curve type, open/closed state and knot topology must remain stable between keys.",
    "write", "SceneWrite", false, "bool",
    "spline|keyframe|insert|animation|deform|hose|cable|radius",
    "spline.keyframe.list|spline.keyframe.remove|timeline.set_frame|spline.get",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_keyframe_insert, 4,
    true
};
static const MethodRegistration reg_spline_keyframe_insert(desc_spline_keyframe_insert);

static const MethodParam params_spline_keyframe_list[] = {
    {"name", "string", true, "Spline object name", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_spline_keyframe_list = {
    "spline.keyframe.list", "spline",
    "List spline animation keys and the channels captured at each frame",
    nullptr,
    "read", "Read", false, "SplineKeyInfo[]",
    "spline|keyframe|list|animation",
    "spline.keyframe.insert|spline.keyframe.remove|timeline.set_frame",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_keyframe_list, 1,
    true
};
static const MethodRegistration reg_spline_keyframe_list(desc_spline_keyframe_list);

static const MethodParam params_spline_keyframe_remove[] = {
    {"name", "string", true, "Spline object name", nullptr, nullptr, "string", false},
    {"frame", "int", true, "Timeline frame containing the key", nullptr, nullptr, "number", false},
    {"object_transform", "bool", false, "Remove the object transform portion", "True", nullptr, "bool", false},
    {"points", "bool", false, "Remove the control-point deformation portion", "True", nullptr, "bool", false},
};
static const MethodDescriptor desc_spline_keyframe_remove = {
    "spline.keyframe.remove", "spline",
    "Remove spline transform and/or point channels from one timeline key",
    "Other keyframe domains stored at the same frame are preserved.",
    "write", "SceneWrite", false, "bool",
    "spline|keyframe|remove|animation",
    "spline.keyframe.insert|spline.keyframe.list",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_keyframe_remove, 4,
    true
};
static const MethodRegistration reg_spline_keyframe_remove(desc_spline_keyframe_remove);

static const MethodDescriptor desc_spline_list = {
    "spline.list", "spline",
    "List editable 2D spline sources and their curve types",
    "Returns names, plane, closed state and control-point counts. This is a read-only scene query.",
    "read", "Read", false, "SplineInfo[]",
    "spline|list|curve|profile|control-point|authoring",
    "spline.get|spline.set|spline.insert_point|spline.subdivide|spline.extrude",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_spline_list(desc_spline_list);

static const MethodParam params_spline_set[] = {
    {"name", "string", true, "Spline object name", nullptr, nullptr, "string", false},
    {"spline", "object", true, "Versioned spline payload object", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_spline_set = {
    "spline.set", "spline",
    "Replace a spline authoring payload with validated JSON data",
    "Rejects unknown curve types, malformed points, invalid transforms, pivot_offset or knot vectors, and B-Splines with fewer than four controls.",
    "write", "SceneWrite", false, "bool",
    "spline|set|serialize|edit|profile",
    "spline.get|spline.insert_point|spline.subdivide",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_set, 2,
    true
};
static const MethodRegistration reg_spline_set(desc_spline_set);

static const MethodParam params_spline_skin_clear[] = {
    {"spline", "string", true, "Spline source owning the live skin display", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_spline_skin_clear = {
    "spline.skin.clear", "spline",
    "Remove a spline's non-destructive skin display",
    "Deletes only the linked preview host and graph; the editable spline source remains unchanged.",
    "write", "SceneWrite", false, "any",
    "spline|skin|clear|preview|remove",
    "spline.skin.create|spline.skin.finalize",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_skin_clear, 1,
    true
};
static const MethodRegistration reg_spline_skin_clear(desc_spline_skin_clear);

static const MethodParam params_spline_skin_create[] = {
    {"spline", "string", true, "Open spline path object", nullptr, nullptr, "string", false},
    {"output", "string", false, "Requested output mesh name; blank derives one from the spline", "", nullptr, "string", false},
    {"radius", "float", false, "Global bevel radius", "0.1", nullptr, "number", false},
    {"path_samples", "int", false, "Samples along the spline", "48", nullptr, "number", false},
    {"radial_segments", "int", false, "Circular cross-section segments", "12", nullptr, "number", false},
    {"cap_start", "bool", false, "Cap the first endpoint", "True", nullptr, "bool", false},
    {"cap_end", "bool", false, "Cap the final endpoint", "True", nullptr, "bool", false},
    {"use_point_radius", "bool", false, "Multiply bevel radius by interpolated per-point Curve Radius", "True", nullptr, "bool", false},
    {"custom_profile", "string", false, "Optional closed spline used as the swept cross-section", "", nullptr, "string", false},
    {"taper_start", "float", false, "Radius scale at the first control", "1.0", nullptr, "number", false},
    {"taper_end", "float", false, "Radius scale at the final control", "1.0", nullptr, "number", false},
    {"taper_falloff", "float", false, "Taper interpolation exponent", "1.0", nullptr, "number", false},
    {"twist_start_degrees", "float", false, "Profile rotation at the first control", "0.0", nullptr, "number", false},
    {"twist_end_degrees", "float", false, "Profile rotation at the final control", "0.0", nullptr, "number", false},
    {"wave_amplitude", "float", false, "Wave displacement amplitude", "0.0", nullptr, "number", false},
    {"wave_cycles", "float", false, "Wave cycles along the controls", "1.0", nullptr, "number", false},
    {"wave_phase_degrees", "float", false, "Wave phase in degrees", "0.0", nullptr, "number", false},
    {"wave_noise", "float", false, "Deterministic noise amplitude", "0.0", nullptr, "number", false},
    {"wave_seed", "int", false, "Deterministic noise seed", "0", nullptr, "number", false},
    {"wave_axis", "int", false, "Local offset axis: 0=X, 1=Y, 2=Z", "1", nullptr, "number", false},
};
static const MethodDescriptor desc_spline_skin_create = {
    "spline.skin.create", "spline",
    "Create or update a non-destructive skin display on an open spline",
    "Reuses one linked preview host while parameters change. Builds Spline Object to Taper to Twist to Wave/Noise to Curve to Mesh to Output; an optional closed custom_profile drives the cross-section.",
    "write", "SceneWrite", false, "any",
    "spline|skin|create|bevel|cable|tube|curve-to-mesh|geometry-nodes",
    "spline.get|spline.keyframe.insert|geometry_cache.bake|nodes.set_property",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_skin_create, 20,
    true
};
static const MethodRegistration reg_spline_skin_create(desc_spline_skin_create);

static const MethodParam params_spline_skin_finalize[] = {
    {"spline", "string", true, "Open spline source owning the live skin display", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_spline_skin_finalize = {
    "spline.skin.finalize", "spline",
    "Convert a spline's live skin display into an ordinary mesh",
    "Evaluates the current frame, removes the procedural Geometry Graph link and keeps the existing flat preview host as the final mesh.",
    "write", "SceneWrite", false, "any",
    "spline|skin|finalize|preview|convert|apply|mesh",
    "spline.skin.create|spline.skin.clear|geometry_cache.bake",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_skin_finalize, 1,
    true
};
static const MethodRegistration reg_spline_skin_finalize(desc_spline_skin_finalize);

static const MethodParam params_spline_subdivide[] = {
    {"name", "string", true, "Spline object name", nullptr, nullptr, "string", false},
    {"segments", "int[]", true, "Segment start indices", nullptr, nullptr, "number[]", false},
    {"cuts", "int", true, "Cuts per segment, from 1 to 128", "1", nullptr, "number", false},
};
static const MethodDescriptor desc_spline_subdivide = {
    "spline.subdivide", "spline",
    "Subdivide one or more spline segments with a fixed cut count",
    "Segments are processed in descending index order so a batch request remains stable. The operation is validated as one mutation.",
    "write", "SceneWrite", false, "{last_index:int}",
    "spline|subdivide|batch|curve",
    "spline.insert_point|spline.get",
    nullptr, nullptr, nullptr, nullptr,
    params_spline_subdivide, 3,
    true
};
static const MethodRegistration reg_spline_subdivide(desc_spline_subdivide);

static const MethodParam params_substance_adopt_object[] = {
    {"object", "string", true, "Canonical flat mesh node name", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_substance_adopt_object = {
    "substance.adopt_object", "substance",
    "Promote an unambiguous legacy collider material to the scene object",
    "Shared object-level authority independent of domains and render shaders. See docs/dev/OBJECT_SUBSTANCE_BINDINGS.md. Legacy conflicts are explicit; assignment does not create a collider or enable simulation.",
    "write", "SceneWrite", true, "object",
    "substance|adopt|object|physical_material",
    "substance.list|substance.get|substance.get_object",
    nullptr, nullptr, nullptr, nullptr,
    params_substance_adopt_object, 1,
    true
};
static const MethodRegistration reg_substance_adopt_object(desc_substance_adopt_object);

static const MethodParam params_substance_clear_object[] = {
    {"object", "string", true, "Canonical flat mesh node name", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_substance_clear_object = {
    "substance.clear_object", "substance",
    "Clear shared object material authority and retain collider compatibility values",
    "Shared object-level authority independent of domains and render shaders. See docs/dev/OBJECT_SUBSTANCE_BINDINGS.md. Legacy conflicts are explicit; assignment does not create a collider or enable simulation.",
    "write", "SceneWrite", true, "object",
    "substance|clear|object|physical_material",
    "substance.list|substance.get|substance.get_object",
    nullptr, nullptr, nullptr, nullptr,
    params_substance_clear_object, 1,
    true
};
static const MethodRegistration reg_substance_clear_object(desc_substance_clear_object);

static const MethodParam params_substance_derive[] = {
    {"based_on", "string", true, "", nullptr, nullptr, "string", false},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_substance_derive = {
    "substance.derive", "substance",
    "Create a project substance identical to based_on (how a built-in is edited)",
    "Saved with the project. The name is the identity (particle substance tag); renaming means deriving a new one. Rejected if the name or its tag collides.",
    "write", "SceneWrite", false, "any",
    "substance|derive|copy|custom|material",
    "substance.set|substance.remove",
    nullptr, nullptr, nullptr, nullptr,
    params_substance_derive, 2,
    true
};
static const MethodRegistration reg_substance_derive(desc_substance_derive);

static const MethodParam params_substance_get[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_substance_get = {
    "substance.get", "substance",
    "Read resolved fields, inheritance, catalogue identity and shared edit scope of a substance",
    "Kelvin, J/kg, m^2/s, kg/m^3. A project substance stores only overridden fields; the rest follow based_on. catalogue matches substance.list. edit_scope is read_only_builtin or shared_project_profile. affected_references lists recorded scene/history uses and inheriting project profiles; it is a reference list, not an object count. Family/tier metadata are read-only, not fields accepted by substance.set.",
    "read", "Read", false, "any",
    "substance|get|material|fields|thermal|combustion|viscosity",
    "substance.list|substance.set",
    nullptr, nullptr, nullptr, nullptr,
    params_substance_get, 1,
    true
};
static const MethodRegistration reg_substance_get(desc_substance_get);

static const MethodParam params_substance_get_object[] = {
    {"object", "string", true, "Canonical flat mesh node name", nullptr, nullptr, "string", true},
};
static const MethodDescriptor desc_substance_get_object = {
    "substance.get_object", "substance",
    "Resolve an object substance and report legacy collider conflicts",
    "Shared object-level authority independent of domains and render shaders. See docs/dev/OBJECT_SUBSTANCE_BINDINGS.md. Legacy conflicts are explicit; assignment does not create a collider or enable simulation.",
    "read", "Read", false, "object",
    "substance|get|object|physical_material",
    "substance.list|substance.get|substance.get_object",
    nullptr, nullptr, nullptr, nullptr,
    params_substance_get_object, 1,
    true
};
static const MethodRegistration reg_substance_get_object(desc_substance_get_object);

static const MethodDescriptor desc_substance_list = {
    "substance.list", "substance",
    "List foundation, example/test and project substance profiles with shared family metadata",
    "Built-ins are read-only (based_on empty). catalogue contains family, family_label, tier (foundation|example|test|project), root_profile, representative, values_kind and acoustic definition flags. Families group authoring, not solver phase. There are 26 concrete built-ins; six duplicate Generic profiles were removed. Foundation marks 12 real starting examples, not copies. model_notes describes known constitutive approximations. See docs/dev/BUILTIN_PRESET_CORRECTIONS.md for physical default changes. Meltable profiles require liquid_cold_viscosity >= liquid_kinematic_viscosity; invalid patches are rejected atomically. category remains liquid|granular|solid|fuel. Names are accepted by object, collider, source and domain bindings.",
    "read", "Read", false, "any",
    "substance|list|material|library|category|derive",
    "substance.get|substance.derive|fluid.set_substance_material",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_substance_list(desc_substance_list);

static const MethodDescriptor desc_substance_list_objects = {
    "substance.list_objects", "substance",
    "List flat scene nodes and their shared physical substance bindings",
    "Shared object-level authority independent of domains and render shaders. See docs/dev/OBJECT_SUBSTANCE_BINDINGS.md. Legacy conflicts are explicit; assignment does not create a collider or enable simulation.",
    "read", "Read", false, "array",
    "substance|list|objects|object|physical_material",
    "substance.list|substance.get|substance.get_object",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_substance_list_objects(desc_substance_list_objects);

static const MethodParam params_substance_remove[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_substance_remove = {
    "substance.remove", "substance",
    "Remove a project substance that nothing references",
    "Refused while a flow source, collider, domain binding or another derived substance names it; the error lists them. Built-ins cannot be removed.",
    "write", "SceneWrite", false, "any",
    "substance|remove|delete",
    "substance.list",
    nullptr, nullptr, nullptr, nullptr,
    params_substance_remove, 1,
    true
};
static const MethodRegistration reg_substance_remove(desc_substance_remove);

static const MethodParam params_substance_set[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"fields", "object", true, "Field name -> value, as in substance.get fields; null drops the override", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_substance_set = {
    "substance.set", "substance",
    "Set fields of a project substance; null drops an override",
    "fields is an object keyed as in substance.get fields. Transactional: one out-of-range or unknown field rejects the patch. Built-ins are refused. Invalidates the simulation bake. granular_transport accepts dem|mpm (null reverts inheritance). It is consumed by both birth mass and runtime ownership. Editing it while a referencing domain has carriers is rejected transactionally; reset the domain first. The guard also covers descendants of the edited substance. Grain material for DEM (granular_transport=dem): grain_friction, grain_rolling_friction, grain_twisting_friction, grain_restitution, grain_tangential_stiffness_ratio, grain_packing_fraction (fixed at a grain's birth: reset live grains first), grain_real_radius_m, grain_water_capacity_fraction (0 = never wet), grain_absorption_rate_per_s, grain_drying_rate_per_s, grain_contact_angle_deg; liquid_surface_tension_n_m on liquids. Snow compaction (MPM): granular_compaction_hardening xi (0 = off) and granular_compaction_limit theta_c; MPM reads them from the domain's Default Substance.",
    "write", "SceneWrite", false, "any",
    "substance|set|edit|override|material",
    "substance.get|substance.derive",
    nullptr, nullptr, nullptr, nullptr,
    params_substance_set, 2,
    true
};
static const MethodRegistration reg_substance_set(desc_substance_set);

static const MethodParam params_substance_set_object[] = {
    {"object", "string", true, "Canonical flat mesh node name", nullptr, nullptr, "string", true},
    {"binding", "object", true, "substance name and optional overrides: override_ignition, ignition_kelvin, burn_rate_scale, fuel_capacity_scale", nullptr, nullptr, nullptr, true},
};
static const MethodDescriptor desc_substance_set_object = {
    "substance.set_object", "substance",
    "Assign the shared physical substance of a flat scene object",
    "Shared object-level authority independent of domains and render shaders. See docs/dev/OBJECT_SUBSTANCE_BINDINGS.md. Legacy conflicts are explicit; assignment does not create a collider or enable simulation.",
    "write", "SceneWrite", true, "object",
    "substance|set|object|physical_material",
    "substance.list|substance.get|substance.get_object",
    nullptr, nullptr, nullptr, nullptr,
    params_substance_set_object, 2,
    true
};
static const MethodRegistration reg_substance_set_object(desc_substance_set_object);

static const MethodParam params_templates_delete_user[] = {
    {"id", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_templates_delete_user = {
    "templates.delete_user", "templates",
    "Delete a user template",
    nullptr,
    "write", "SceneWrite", false, "any",
    "templates|delete|user|template|remove",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_templates_delete_user, 1,
    true
};
static const MethodRegistration reg_templates_delete_user(desc_templates_delete_user);

static const MethodParam params_templates_get[] = {
    {"id", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_templates_get = {
    "templates.get", "templates",
    "Return one template's metadata",
    nullptr,
    "read", "Read", false, "any",
    "templates|get|template",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_templates_get, 1,
    true
};
static const MethodRegistration reg_templates_get(desc_templates_get);

static const MethodDescriptor desc_templates_hide_hub = {
    "templates.hide_hub", "templates",
    "Hide the Template Hub window",
    nullptr,
    "write", "SceneWrite", false, "any",
    "templates|hide|hub|template|ui",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_templates_hide_hub(desc_templates_hide_hub);

static const MethodDescriptor desc_templates_is_hub_visible = {
    "templates.is_hub_visible", "templates",
    "Report whether the Template Hub is visible",
    nullptr,
    "write", "SceneWrite", false, "any",
    "templates|is|hub|visible|template|ui",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_templates_is_hub_visible(desc_templates_is_hub_visible);

static const MethodParam params_templates_list[] = {
    {"include_invalid", "bool", false, "", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_templates_list = {
    "templates.list", "templates",
    "List the available scene templates",
    nullptr,
    "read", "Read", false, "any",
    "templates|list|template|starter|scene",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_templates_list, 1,
    true
};
static const MethodRegistration reg_templates_list(desc_templates_list);

static const MethodParam params_templates_open[] = {
    {"conflict_policy", "string", false, "", "reject", nullptr, "string", false},
    {"id", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_templates_open = {
    "templates.open", "templates",
    "Open a template as the current scene",
    nullptr,
    "write", "SceneWrite", false, "any",
    "templates|open|template|load|start",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_templates_open, 2,
    true
};
static const MethodRegistration reg_templates_open(desc_templates_open);

static const MethodParam params_templates_prepare[] = {
    {"conflict_policy", "string", false, "", "reject", nullptr, "string", false},
    {"id", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_templates_prepare = {
    "templates.prepare", "templates",
    "Run a template's preflight without opening it",
    nullptr,
    "read", "Read", false, "any",
    "templates|prepare|template|preflight|validate",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_templates_prepare, 2,
    true
};
static const MethodRegistration reg_templates_prepare(desc_templates_prepare);

static const MethodDescriptor desc_templates_refresh = {
    "templates.refresh", "templates",
    "Rescan the template directories",
    nullptr,
    "read", "Read", false, "any",
    "templates|refresh|template|reload",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_templates_refresh(desc_templates_refresh);

static const MethodParam params_templates_save_user[] = {
    {"category", "string", false, "", "user", nullptr, "string", false},
    {"description", "string", false, "", "", nullptr, "string", false},
    {"display_name", "string", false, "", "", nullptr, "string", false},
};
static const MethodDescriptor desc_templates_save_user = {
    "templates.save_user", "templates",
    "Save the current scene as a user template",
    nullptr,
    "write", "SceneWrite", false, "any",
    "templates|save|user|template",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_templates_save_user, 3,
    true
};
static const MethodRegistration reg_templates_save_user(desc_templates_save_user);

static const MethodDescriptor desc_templates_show_hub = {
    "templates.show_hub", "templates",
    "Show the Template Hub window",
    nullptr,
    "write", "SceneWrite", false, "any",
    "templates|show|hub|template|ui",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_templates_show_hub(desc_templates_show_hub);

static const MethodParam params_templates_validate[] = {
    {"id", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_templates_validate = {
    "templates.validate", "templates",
    "Validate a template and report the errors that would block it",
    nullptr,
    "read", "Read", false, "any",
    "templates|validate|template",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_templates_validate, 1,
    true
};
static const MethodRegistration reg_templates_validate(desc_templates_validate);

static const MethodParam params_terrain_apply_preset[] = {
    {"preset", "string", true, "Preset name", nullptr, "default|snow_layer|snowy_mountain_valley|river_network|biome_temperate|biome_lush|biome_alpine|biome_arid|biome_boreal|biome_foliage|geology_foundation", "string", false},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"add_satmap", "bool", false, "Also add and wire a matching SatMap colorizer", "False", nullptr, "bool", false},
    {"replace_graph", "bool", false, "", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_terrain_apply_preset = {
    "terrain.apply_preset", "terrain",
    "Apply a built-in terrain node preset and report links it could not wire",
    "Returns wiring_faults: links the setup asked for and did not get. A refused link leaves the graph looking complete while the consumer falls back to a synthesized value, so an empty wiring_faults list is the only evidence the setup actually connected everything. wiring_fault_count > 0 means the resulting splat/biome masks are partly synthesized, not driven by the graph.",
    "write", "SceneWrite", false, "any",
    "terrain|apply|preset|landscape|mountain|snow|river",
    nullptr,
    nullptr, nullptr, "nodes.list", nullptr,
    params_terrain_apply_preset, 4,
    true
};
static const MethodRegistration reg_terrain_apply_preset(desc_terrain_apply_preset);

static const MethodParam params_terrain_apply_satmap_preset[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"preset", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_apply_satmap_preset = {
    "terrain.apply_satmap_preset", "terrain",
    "Build a SatMap node recipe from flow, slope, curvature and other terrain fields",
    nullptr,
    "write", "SceneWrite", false, "any",
    "terrain|apply|satmap|preset|landscape|color|flow|slope|curvature",
    "terrain.list_satmap_presets|terrain.evaluate",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_apply_satmap_preset, 2,
    true
};
static const MethodRegistration reg_terrain_apply_satmap_preset(desc_terrain_apply_satmap_preset);

static const MethodParam params_terrain_calculate_flow[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_calculate_flow = {
    "terrain.calculate_flow", "terrain",
    "Reconstruct final-height flow diagnostics and report likely inland stalls",
    "Reconstructs a diagnostic accumulation field from the final heightmap, then returns channel cells with no greater-accumulation neighbour as inland_terminations. This does not inspect Watershed Analysis's authoritative direction/receiver raster (Hydraulic Erosion stopped publishing one when the compact port contract moved flow direction to its authoritative owner), so it detects wholesale depression-routing failures but is not an exact river-topology measurement. Use terrain.flow_authority to identify the graph's real source.",
    "write", "SceneWrite", false, "any",
    "terrain|calculate|flow|landscape|water|hydrology|measurement",
    "terrain.erosion_stats|terrain.erode",
    nullptr, nullptr, "terrain.erosion_stats", nullptr,
    params_terrain_calculate_flow, 1,
    true
};
static const MethodRegistration reg_terrain_calculate_flow(desc_terrain_calculate_flow);

static const MethodParam params_terrain_cancel_evaluation[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_cancel_evaluation = {
    "terrain.cancel_evaluation", "terrain",
    "Cancel the running terrain evaluation",
    nullptr,
    "write", "SceneWrite", false, "any",
    "terrain|cancel|evaluation|landscape|abort",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_cancel_evaluation, 1,
    true
};
static const MethodRegistration reg_terrain_cancel_evaluation(desc_terrain_cancel_evaluation);

static const MethodParam params_terrain_carve_river[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"river", "string", true, "", nullptr, nullptr, "string", false},
    {"asymmetric_banks", "bool", false, "", "true", nullptr, "bool", false},
    {"deep_pools", "bool", false, "", "true", nullptr, "bool", false},
    {"depth_multiplier", "float", false, "", "1.0", nullptr, "number", false},
    {"mode", "string", false, "", "natural", nullptr, "string", false},
    {"noise_strength", "float", false, "", "0.3", nullptr, "number", false},
    {"point_bars", "bool", false, "", "true", nullptr, "bool", false},
    {"post_erosion", "bool", false, "", "false", nullptr, "bool", false},
    {"post_erosion_iterations", "int", false, "", "12", nullptr, "number", false},
    {"riffles", "bool", false, "", "true", nullptr, "bool", false},
    {"smoothness", "float", false, "", "0.5", nullptr, "number", false},
    {"undo", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_terrain_carve_river = {
    "terrain.carve_river", "terrain",
    "Carve a river channel along a path into the terrain",
    nullptr,
    "write", "SceneWrite", false, "any",
    "terrain|carve|river|landscape|water|erosion",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_carve_river, 13,
    true
};
static const MethodRegistration reg_terrain_carve_river(desc_terrain_carve_river);

static const MethodParam params_terrain_create[] = {
    {"size", "float", false, "World-space extent in metres", "1000.0", nullptr, "number", false},
    {"resolution", "int", false, "Heightmap resolution in samples per side", "1024", nullptr, "number", false},
    {"height_scale", "float", false, "Vertical scale in metres", "100.0", nullptr, "number", false},
    {"mesh_resolution", "int", false, "", "0", nullptr, "number", false},
    {"name", "string", false, "", "Terrain", nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_create = {
    "terrain.create", "terrain",
    "Create a terrain heightfield of a given world size and resolution",
    "resolution is the FIELD grid: heights and every analysis product (slope, flow, erosion, analysisFields) live at that resolution. mesh_resolution is the separate VERTEX grid; 0 follows the field. Set it at creation rather than decimating afterwards - creating at 4096 and decimating still pays one full-resolution acceleration-structure build (measured 5.6 s Vulkan solid raster + 2.8 s Embree). With a 1024 mesh over a 4096 field the same build is 0.42 s + 0.15 s.",
    "write", "SceneWrite", false, "any",
    "terrain|create|landscape|mountain|ground|heightmap",
    "terrain.set_mesh_resolution|terrain.get|perf.list",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_create, 5,
    true
};
static const MethodRegistration reg_terrain_create(desc_terrain_create);

static const MethodParam params_terrain_erode[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"type", "string", false, "Erosion model", "hydraulic", "hydraulic|thermal|fluvial|wind", "string", false},
    {"iterations", "int", false, "Droplet count for the hydraulic model; 0 uses the model's own default", "0", nullptr, "number", false},
    {"strength", "float", false, "Erosion strength", "0.2", nullptr, "number", false},
    {"talus_angle", "float", false, "Repose angle for thermal erosion", "0.5", nullptr, "number", false},
    {"fluvial_cycle", "int", false, "Enable the landscape-evolution cycle (1/0); omit to keep the solver setting", "-1", nullptr, "number", false},
    {"fluvial_quality", "string", false, "Convergence budget preset. Sets iteration count, relaxation passes, transport steps and pyramid depth ONLY - never the shape parameters - so raising it refines the same landscape instead of producing a different one. Applied before any explicit budget parameter in the same call, so you can pick a preset and override one dial of it.", "", "draft|balanced|high", "string", false},
    {"fluvial_iterations", "int", false, "Cycle iterations. Refines the solve; does NOT change how much material moves", "-1", nullptr, "number", false},
    {"fluvial_time_step", "float", false, "Whole-cycle time multiplier: this is the dial for how much material moves", "-1.0", nullptr, "number", false},
    {"rain_rate", "float", false, "Runoff depth per unit time; only its ratio to settling_velocity matters", "-1.0", nullptr, "number", false},
    {"orographic_rain", "float", false, "Windward/lee rain split, 0..1. The second symmetry breaker after drainage area", "-1.0", nullptr, "number", false},
    {"rain_wind_degrees", "float", false, "Prevailing wind bearing in degrees for orographic rain", "-1000.0", nullptr, "number", false},
    {"incision_k", "float", false, "Stream-power coefficient, in metres of incision at 1 km2 catchment and slope 1", "-1.0", nullptr, "number", false},
    {"stream_power_m", "float", false, "Drainage-area exponent, near 0.5. This is what makes rivers cut faster than rills", "-1.0", nullptr, "number", false},
    {"stream_power_n", "float", false, "Slope exponent, near 1.0", "-1.0", nullptr, "number", false},
    {"transport_k", "float", false, "Sediment transport capacity coefficient, same units as incision_k", "-1.0", nullptr, "number", false},
    {"sediment_cover", "float", false, "Cover effect 0..1: a bed already carrying its capacity is armoured", "-1.0", nullptr, "number", false},
    {"settling_velocity", "float", false, "How readily suspended load drops. Larger settles sooner and shortens deltas", "-1.0", nullptr, "number", false},
    {"sediment_route_steps", "int", false, "Cells of downstream sediment travel per iteration", "-1", nullptr, "number", false},
    {"drainage_refresh_interval", "int", false, "Iterations between depression-fill and drainage-area re-solves", "-1", nullptr, "number", false},
    {"drainage_fill_passes", "int", false, "GPU depression-fill budget per pyramid level. Too low leaves spurious lakes", "-1", nullptr, "number", false},
    {"drainage_accumulate_passes", "int", false, "GPU area-accumulation budget. Too low under-counts long trunk rivers", "-1", nullptr, "number", false},
    {"drainage_coarsest_size", "int", false, "Coarsest pyramid grid for the GPU drainage solve", "-1", nullptr, "number", false},
    {"flat_gradient", "float", false, "Slope in m/m assumed for a depression-filled FLAT. A flat has no gradient of its own, so this is what water steers by there; 0 disables it and flat channels go back to straight, grid-locked and unable to incise", "-1.0", nullptr, "number", false},
    {"flat_resolve_passes", "int", false, "GPU flat-resolution budget, one cell per pass: the widest flat in cells that resolves. Check unresolved_flat_cells in the stats, not the render", "-1", nullptr, "number", false},
    {"mass_wasting", "int", false, "Enable in-loop landslides (1/0). Off means valley walls never collapse", "-1", nullptr, "number", false},
    {"repose_angle_degrees", "float", false, "Angle of repose for mass wasting", "-1.0", nullptr, "number", false},
    {"mass_wasting_rate", "float", false, "Fraction of the excess above repose shed per pass, 0..1", "-1.0", nullptr, "number", false},
    {"mass_wasting_steps", "int", false, "Talus relaxation passes per iteration", "-1", nullptr, "number", false},
    {"hillslope_diffusion", "float", false, "Creep coefficient in m2 over the whole cycle; rounds ridges, keeps channels", "-1.0", nullptr, "number", false},
    {"incision_safety", "float", false, "Anti-pit limit: max fraction of the drop to the receiver cut in one step", "-1.0", nullptr, "number", false},
    {"deposition_safety", "float", false, "Anti-spike limit: max fraction of the rise to the donor built in one step", "-1.0", nullptr, "number", false},
    {"max_step_meters", "float", false, "Absolute per-step height change limit; 0 selects half a cell", "-1.0", nullptr, "number", false},
    {"lake_epsilon_meters", "float", false, "Fill residue below this is not treated as standing water", "-1.0", nullptr, "number", false},
    {"headwater_area_km2", "float", false, "Catchment area at which a cell counts as a channel", "-1.0", nullptr, "number", false},
    {"backend", "string", false, "Compute backend; auto picks GPU when available", "auto", nullptr, "string", false},
    {"alluvium_consolidation", "float", false, "", "-1.0", nullptr, "number", false},
    {"alluvium_rate", "float", false, "", "-1.0", nullptr, "number", false},
    {"alluvium_slope_degrees", "float", false, "", "-1.0", nullptr, "number", false},
    {"alluvium_steps", "int", false, "", "-1", nullptr, "number", false},
    {"amount", "float", false, "", "0.3", nullptr, "number", false},
    {"avulsion_interval", "int", false, "", "-1", nullptr, "number", false},
    {"direction", "float", false, "", "45.0", nullptr, "number", false},
    {"seed", "int", false, "", "1337", nullptr, "number", false},
    {"undo", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_terrain_erode = {
    "terrain.erode", "terrain",
    "Run an erosion pass over a terrain; the hydraulic model brackets its droplet stages with the fluvial cycle - drainage-area feedback, lake spill and outlet incision, downstream sediment transport",
    "Every fluvial_* parameter defaults to leaving the solver setting alone, so tuning one dial does not reset the other twenty. The cycle is what produces a river hierarchy and deltas; with fluvial_cycle=0 erosion falls back to the local-slope droplet walk, which is statistically isotropic and leaves closed basins undrained. Check the result with terrain.erosion_stats rather than by eye.",
    "write", "SceneWrite", false, "any",
    "terrain|erode|landscape|erosion|weathering|realism|river|delta|lake|sediment",
    "terrain.erosion_stats|terrain.calculate_flow|terrain.evaluate",
    nullptr, nullptr, "terrain.erosion_stats", nullptr,
    params_terrain_erode, 45,
    true
};
static const MethodRegistration reg_terrain_erode(desc_terrain_erode);

static const MethodDescriptor desc_terrain_erosion_stats = {
    "terrain.erosion_stats", "terrain",
    "Read the sediment mass ledger and drainage diagnostics of the last erosion run",
    "This is how an erosion result is checked without a screenshot, and the field to read FIRST is max_drainage_area_fraction: the largest catchment as a share of the map. Single digits mean the drainage graph is in fragments and no trunk river exists - a state that still renders as a convincing river network, which is why looking at the picture has repeatedly sent debugging the wrong way. max_drainage_area_km2 alone is NOT interpretable: 0.03 km2 is a shredded network on a 1 km terrain and a healthy trunk on a 100 m one. lake_cells and lake_area_fraction count ANY standing water including the depression-fill ladder's few-ulp lift, so they can report a quarter of the map and mean nothing; act on deep_lake_cells / deep_lake_area_fraction (10 cm threshold) and deepest_lake_meters instead. A high deep_lake_area_fraction on sloping terrain means the surface fed to the solver is genuinely full of pits - suspect the droplet stage, not the fill. mass_error_fraction away from zero means sediment transport is leaking. cycle_iterations == 0 is not a measurement, it is a cleared default.",
    "read", "Read", false, "any",
    "terrain|erosion|stats|landscape|hydrology|measurement|validation|mass-balance|drainage|lakes",
    "terrain.erode|terrain.calculate_flow|terrain.flow_authority|terrain.evaluate",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_terrain_erosion_stats(desc_terrain_erosion_stats);

static const MethodParam params_terrain_evaluate[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_evaluate = {
    "terrain.evaluate", "terrain",
    "Evaluate the terrain node graph and bake the result into the heightfield",
    nullptr,
    "write", "SceneWrite", false, "any",
    "terrain|evaluate|landscape|bake|apply",
    "terrain.evaluation_status|terrain.cancel_evaluation",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_evaluate, 1,
    true
};
static const MethodRegistration reg_terrain_evaluate(desc_terrain_evaluate);

static const MethodParam params_terrain_evaluation_status[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_evaluation_status = {
    "terrain.evaluation_status", "terrain",
    "Report terrain evaluation progress and the node being processed",
    nullptr,
    "write", "SceneWrite", false, "any",
    "terrain|evaluation|status|landscape|progress",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_evaluation_status, 1,
    true
};
static const MethodRegistration reg_terrain_evaluation_status(desc_terrain_evaluation_status);

static const MethodParam params_terrain_export_heightmap[] = {
    {"filepath", "string", true, "", nullptr, nullptr, "string", false},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_export_heightmap = {
    "terrain.export_heightmap", "terrain",
    "Export a terrain heightfield to an image file",
    nullptr,
    "write", "FilesWrite", false, "any",
    "terrain|export|heightmap|landscape",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_export_heightmap, 2,
    true
};
static const MethodRegistration reg_terrain_export_heightmap(desc_terrain_export_heightmap);

static const MethodParam params_terrain_field_stats[] = {
    {"terrain", "string", true, "Terrain name, as reported by terrain.list", nullptr, nullptr, "string", false},
    {"field", "string", true, "Live field name, as reported by terrain.list_fields", nullptr, nullptr, "string", false},
    {"histogram_bins", "int", false, "0 omits the histogram; otherwise 2..256 bins over the finite min/max range", "0", nullptr, "number", false},
    {"samples", "array", false, "Optional list of integer [x, y] field-grid coordinates", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_terrain_field_stats = {
    "terrain.field_stats", "terrain",
    "Measure the values and coverage of one live terrain analysis field",
    "Reads the published field grid itself, not node settings or mesh attributes. Use this before judging a mask visually: min/max/mean and nonzero_fraction expose empty, saturated and constant fields; non_finite_count exposes poisoned data. histogram_bins is 0 to omit or 2..256. samples contains integer [x, y] field-grid coordinates and out-of-range coordinates are refused.",
    "read", "Read", false, "any",
    "terrain|field|stats|mask|measurement|histogram|sample|diagnostic",
    "terrain.list_fields|terrain.get|scatter.set_settings",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_field_stats, 4,
    true
};
static const MethodRegistration reg_terrain_field_stats(desc_terrain_field_stats);

static const MethodParam params_terrain_flow_authority[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_flow_authority = {
    "terrain.flow_authority", "terrain",
    "Report which discharge field the graph's Flow node classified",
    "Two quantities were both called flow: DISCHARGE, the physical field the erosion sim measures against the terrain it is carving, and CHANNEL, a 0-1 selection of which cells read as a watercourse. Flow is now the single authority - measured discharge goes into it and every consumer reads out of it. source == 'derived_erosion_unwired' is the state nothing else reports: the graph HAS an erosion sim whose discharge is not wired into Flow, so channels come from bare geometry (no lakes, no infiltration, no erosion history) while the render shows the eroded surface, and the result still looks like a river network.",
    "write", "SceneWrite", false, "any",
    "terrain|flow|authority|landscape|hydrology|measurement",
    "terrain.calculate_flow|terrain.erosion_stats|terrain.apply_preset",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_flow_authority, 1,
    true
};
static const MethodRegistration reg_terrain_flow_authority(desc_terrain_flow_authority);

static const MethodParam params_terrain_get[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_get = {
    "terrain.get", "terrain",
    "Return one terrain's size, resolution, height scale and node-graph state",
    nullptr,
    "read", "Read", false, "any",
    "terrain|get|landscape",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_get, 1,
    true
};
static const MethodRegistration reg_terrain_get(desc_terrain_get);

static const MethodParam params_terrain_import_heightmap[] = {
    {"filepath", "string", true, "", nullptr, nullptr, "string", false},
    {"height_scale", "float", false, "", "100.0", nullptr, "number", false},
    {"max_resolution", "int", false, "", "2048", nullptr, "number", false},
    {"name", "string", false, "", "TerrainImported", nullptr, "string", false},
    {"size", "float", false, "", "1000.0", nullptr, "number", false},
};
static const MethodDescriptor desc_terrain_import_heightmap = {
    "terrain.import_heightmap", "terrain",
    "Import a heightmap image into a terrain",
    nullptr,
    "write", "FilesRead|SceneWrite", false, "any",
    "terrain|import|heightmap|landscape",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_import_heightmap, 5,
    true
};
static const MethodRegistration reg_terrain_import_heightmap(desc_terrain_import_heightmap);

static const MethodParam params_terrain_landform_stats[] = {
    {"name", "string", true, "Terrain name", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_landform_stats = {
    "terrain.landform_stats", "terrain",
    "Measure the realised shape of a terrain: slope distribution, landform width, local-relief spread and hypsometry",
    "Measured on the BAKED heightfield, never read back from a generator's own settings, so it can see the gap between what a node was asked for and what the terrain became. relief_window_meters / relief_window_relief are the relief-vs-window ladder itself; broad_growth is the relief added by its last doubling and is the sharpest read on whether the tile has landforms at its own scale - near 1.0 the field is already uncorrelated at a quarter of the tile and the map is one texture repeated (measured 1.05 with Feature Size 600 m on a 4096 m terrain, against 1.37 at 2048 m). landform_scale_meters is the ladder's growth knee, octave-quantised and NOT expected to equal the authored Feature Size. cliff_fraction is the area over 40 degrees - ground too steep to hold soil, so the share that must read as bare rock - and roughness_slope_ratio is cell-scale roughness on the steepest fifth over the gentlest fifth. Read those two TOGETHER: a terrain with no steep ground still scores a high ratio because its steepest fifth is only its least flat fifth. local_relief_ratio near 1 means every part of the map is equally rugged - no massifs, no basins. lowland_fraction below midland_fraction means the hypsometry is gaussian rather than depositional. spectrum_kink is macro-micro coherence in one number: the largest departure of any octave from the fitted power law. A landscape whose layers agree has ONE law from the grid to the landform, so a detail pass that does not match what it sits on, or a band guard quietly dropping octaves, shows up here and ONLY here - slope, relief and hypsometry all stay healthy while it is there. Under about 0.05 the scales are one landscape; spectrum_kink_meters names the window and spectrum_kink_signed says whether that scale is starved of detail (negative) or carrying too much (positive). realised_hurst is fitted only below landform_scale_meters; include the saturated windows and any exponent is dragged toward 0.5 regardless of the field.",
    "read", "Read", false, "any",
    "terrain|landform|stats|landscape|measure|diagnostic|shape|slope|relief",
    "terrain.slope_area_fit|terrain.flow_authority|terrain.get",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_landform_stats, 1,
    true
};
static const MethodRegistration reg_terrain_landform_stats(desc_terrain_landform_stats);

static const MethodDescriptor desc_terrain_list = {
    "terrain.list", "terrain",
    "List the terrain objects",
    nullptr,
    "read", "Read", false, "any",
    "terrain|list|landscape|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_terrain_list(desc_terrain_list);

static const MethodParam params_terrain_list_fields[] = {
    {"terrain", "string", true, "Terrain name, as reported by terrain.list", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_list_fields = {
    "terrain.list_fields", "terrain",
    "List the named analysis fields a terrain is currently publishing",
    "Measures the LIVE terrain: a name appears only because an output node (Terrain Fields Output, or a Publish Field node) actually wrote it during this evaluation. It is not a catalogue of what the node library could produce, so an empty result means the graph has not published anything yet - not that the feature is missing. These are the valid mask names for scatter.set_settings.",
    "read", "Read", false, "any",
    "terrain|list|fields|field|mask|introspection",
    "scatter.set_settings|terrain.list_layers",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_list_fields, 1,
    true
};
static const MethodRegistration reg_terrain_list_fields(desc_terrain_list_fields);

static const MethodParam params_terrain_list_layers[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_list_layers = {
    "terrain.list_layers", "terrain",
    "List the eight terrain layer slots and what drives each one",
    "Slots 0-3 are weighted by the splat map and normalized against each other - they partition the surface. Slots 4-7 are weighted by the semantic map (Flow, Wetness, Ice, Hardness) and composited OVER that blend by their own unnormalized weight. bound=false on a semantic slot means the built-in shading still applies to that channel. TWO dead cases to check on a bound overlay: channel_coverage 0 means the graph never fills that channel (Auto Splat's semantic output writes Flow and hard-zeroes the other three, while Surface Composer writes all four); channel_constant true means min==max, a flat fill that reports full coverage yet selects nothing and washes the material evenly over the terrain - this is how an unwired Surface Composer Hardness input presents, falling back to a constant 0.45. Hardness is produced by Lithology or Strata.",
    "read", "Read", false, "any",
    "terrain|list|layers|landscape|material|layer|splat|semantic",
    "terrain.set_layer|material.list",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_list_layers, 1,
    true
};
static const MethodRegistration reg_terrain_list_layers(desc_terrain_list_layers);

static const MethodDescriptor desc_terrain_list_rivers = {
    "terrain.list_rivers", "terrain",
    "List the rivers carved into a terrain",
    nullptr,
    "read", "Read", false, "any",
    "terrain|list|rivers|landscape|river|inventory",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_terrain_list_rivers(desc_terrain_list_rivers);

static const MethodDescriptor desc_terrain_list_satmap_presets = {
    "terrain.list_satmap_presets", "terrain",
    "List data-driven multi-field SatMap preset recipes",
    nullptr,
    "read", "Read", false, "any",
    "terrain|list|satmap|presets|landscape|color|preset|flow|curvature",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_terrain_list_satmap_presets(desc_terrain_list_satmap_presets);

static const MethodParam params_terrain_paint_splat[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"dabs", "array", true, "Stroke path: list of [world_x, world_z] pairs, all of which must land on the tile.", nullptr, nullptr, nullptr, false},
    {"channel", "int", false, "Splat channel / layer index 0..3", "0", nullptr, "number", false},
    {"dt", "float", false, "Seconds one dab represents; the panel feeds one frame", "0.0166667", nullptr, "number", false},
    {"radius", "float", false, "", "5.0", nullptr, "number", false},
    {"strength", "float", false, "", "1.0", nullptr, "number", false},
    {"undo", "bool", false, "", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_terrain_paint_splat = {
    "terrain.paint_splat", "terrain",
    "Paint one terrain splat channel (layer) along a list of world-space dabs",
    "Fails rather than initialising when the terrain has no splat map or layers: an auto-created layer stack would hide the missing setup step. coverage_before/after are the mean weight of the painted channel over the whole splat map, which is what separates 'the stroke ran' from 'the stroke painted'; a stroke fully outside the tile is refused, not silently ignored.",
    "write", "SceneWrite", false, "any",
    "terrain|paint|splat|landscape|brush",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_paint_splat, 7,
    true
};
static const MethodRegistration reg_terrain_paint_splat(desc_terrain_paint_splat);

static const MethodParam params_terrain_remove[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_remove = {
    "terrain.remove", "terrain",
    "Delete a terrain",
    nullptr,
    "write", "SceneWrite", false, "any",
    "terrain|remove|landscape",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_remove, 1,
    true
};
static const MethodRegistration reg_terrain_remove(desc_terrain_remove);

static const MethodParam params_terrain_road_assign_profile[] = {
    {"spline", "string", true, "SplineObject name, as reported by spline.list", nullptr, nullptr, "string", false},
    {"profile", "string", true, "Profile id: footpath | dirt_road | main_road. An unknown id is REFUSED, never substituted - carving a main road where a footpath was asked for looks entirely plausible", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_road_assign_profile = {
    "terrain.road.assign_profile", "terrain",
    "Marks an existing SplineObject as a road under the named profile. Stores NO curve geometry - the curve stays owned by the spline.* surface.",
    "A spline that does not exist is refused: an assignment pointing at a missing curve would look identical to a working one in every listing. This is also what removes the graph explosion - Road Network reads the registry, so N roads are one node.",
    "write", "SceneWrite", false, "any",
    "terrain|road|assign|profile",
    "terrain.road.clear_profile|terrain.road.get_assignment|spline.list",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_road_assign_profile, 2,
    true
};
static const MethodRegistration reg_terrain_road_assign_profile(desc_terrain_road_assign_profile);

static const MethodParam params_terrain_road_build_mesh[] = {
    {"spline", "string", true, "SplineObject name of an assigned road", nullptr, nullptr, "string", false},
    {"object", "string", false, "Scene object to write. Empty reuses the object this assignment already owns, or creates <spline>_RoadSurface", "", nullptr, "string", false},
    {"include_shoulder", "bool", false, "Include the shoulder in the ribbon. The ditch is never meshed - a ditch is terrain", "true", nullptr, "bool", false},
    {"surface_offset", "float", false, "Metres above the graded surface. At zero the continuous ribbon and the discretised heightfield interpenetrate and the road reads as torn", nullptr, nullptr, "number", false},
    {"uv_meters_per_tile", "float", false, "Metres of road per V tile", nullptr, nullptr, "number", false},
    {"skip_tunnels", "bool", false, "Split the ribbon at tunnel spans instead of drawing a deck through the mountain", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_terrain_road_build_mesh = {
    "terrain.road.build_mesh", "terrain",
    "Generates the optional road surface mesh from the solved route - the very samples that carved the terrain, never a second sampling of the curve.",
    "A rebuild REPLACES the geometry of the object the assignment owns, so repeated generation cannot leave a stack of stale roads behind. Publishes flat TriangleMesh / DNA SoA geometry. The terrain-only road stays valid without it: the mesh is a view of the route, never the authority for it.",
    "write", "SceneWrite", false, "object, vertex_count, triangle_count, span_count, length_meters, replaced_existing",
    "terrain|road|build|mesh|geometry",
    "terrain.road.clear_mesh|terrain.road.get_route",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_road_build_mesh, 6,
    true
};
static const MethodRegistration reg_terrain_road_build_mesh(desc_terrain_road_build_mesh);

static const MethodParam params_terrain_road_clear_carve_override[] = {
    {"spline", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_road_clear_carve_override = {
    "terrain.road.clear_carve_override", "terrain",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "terrain|road|clear|carve|override",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_road_clear_carve_override, 1,
    false
};
static const MethodRegistration reg_terrain_road_clear_carve_override(desc_terrain_road_clear_carve_override);

static const MethodParam params_terrain_road_clear_mesh[] = {
    {"spline", "string", true, "SplineObject name of an assigned road", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_road_clear_mesh = {
    "terrain.road.clear_mesh", "terrain",
    "Deletes the generated road surface and forgets the ownership record.",
    "The ownership record is cleared even when the object is already gone, so the next build is not blocked by a pointer to nothing. The terrain-only road is unaffected.",
    "write", "SceneWrite", false, "any",
    "terrain|road|clear|mesh",
    "terrain.road.build_mesh",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_road_clear_mesh, 1,
    true
};
static const MethodRegistration reg_terrain_road_clear_mesh(desc_terrain_road_clear_mesh);

static const MethodParam params_terrain_road_clear_profile[] = {
    {"spline", "string", true, "SplineObject name", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_road_clear_profile = {
    "terrain.road.clear_profile", "terrain",
    "Removes a road assignment. The SplineObject itself is untouched.",
    nullptr,
    "write", "SceneWrite", false, "any",
    "terrain|road|clear|profile",
    "terrain.road.assign_profile|terrain.road.list_assignments",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_road_clear_profile, 1,
    true
};
static const MethodRegistration reg_terrain_road_clear_profile(desc_terrain_road_clear_profile);

static const MethodParam params_terrain_road_get_assignment[] = {
    {"spline", "string", true, "SplineObject name", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_road_get_assignment = {
    "terrain.road.get_assignment", "terrain",
    "Reads one road assignment back, including whether its curve still exists.",
    "Returns spline_object, profile_id, crossing_mode, enabled, has_override and curve_exists. A setter with no readback cannot be tested.",
    "read", "Read", false, "any",
    "terrain|road|get|assignment",
    "terrain.road.assign_profile|terrain.road.get_diagnostics",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_road_get_assignment, 1,
    true
};
static const MethodRegistration reg_terrain_road_get_assignment(desc_terrain_road_get_assignment);

static const MethodDescriptor desc_terrain_road_get_diagnostics = {
    "terrain.road.get_diagnostics", "terrain",
    "Reports assignment health: counts, assignments whose SplineObject is gone, and assignments naming a profile this build does not have.",
    "Returns assignment_count, enabled_count, dangling and unknown_profiles. A road that silently stops grading because its curve was deleted is the failure nobody files, so it is surfaced here and on the Road Network node.",
    "read", "Read", false, "any",
    "terrain|road|get|diagnostics",
    "terrain.road.list_assignments|terrain.field_stats",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_terrain_road_get_diagnostics(desc_terrain_road_get_diagnostics);

static const MethodParam params_terrain_road_get_route[] = {
    {"spline", "string", true, "SplineObject name of an assigned road", nullptr, nullptr, "string", false},
    {"max_samples", "int", false, "0 (default) returns only the counters. A positive value returns that many samples, decimated with both endpoints kept", "0", nullptr, "number", false},
};
static const MethodDescriptor desc_terrain_road_get_route = {
    "terrain.road.get_route", "terrain",
    "Reads the SOLVED route of one assigned road out of the terrain graph: sample positions, road and ground height, and the crossing each sample resolved to.",
    "This is the measurement surface for crossings: bridge_samples, ford_samples and tunnel_samples are how a script proves a declared crossing actually resolved, and crossing_diagnostic names one that could not. It fails explicitly when no Road Network node has carved this assignment yet - an empty route and an unevaluated graph must not read the same.",
    "read", "Read", false, "spline_object, terrain, sample_count, bridge_samples, ford_samples, tunnel_samples, length_meters, peak_cut_meters, peak_fill_meters, revision, crossing_diagnostic, samples[]",
    "terrain|road|get|route|measurement",
    "terrain.road.build_mesh|terrain.road.set_crossing_mode|terrain.field_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_road_get_route, 2,
    true
};
static const MethodRegistration reg_terrain_road_get_route(desc_terrain_road_get_route);

static const MethodDescriptor desc_terrain_road_list_assignments = {
    "terrain.road.list_assignments", "terrain",
    "Lists every road assignment in the scene.",
    "Same fields as terrain.road.get_assignment, one row per assignment.",
    "read", "Read", false, "any",
    "terrain|road|list|assignments",
    "terrain.road.get_assignment|terrain.road.get_diagnostics",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_terrain_road_list_assignments(desc_terrain_road_list_assignments);

static const MethodDescriptor desc_terrain_road_list_profiles = {
    "terrain.road.list_profiles", "terrain",
    "Lists the built-in road profiles. 'Path' and 'road' are the SAME measurement under a different profile, not two solvers - a footpath is narrow, steep-capable and barely moves earth; a main road buys a shallow grade with earthworks.",
    "Returns id, display_name and the carve parameters each profile sets: road_width, shoulder_width, grading_falloff, foliage_margin, max_grade_percent, max_cut_meters, max_fill_meters. Ids: footpath, dirt_road, main_road.",
    "read", "Read", false, "any",
    "terrain|road|list|profiles",
    "terrain.road.assign_profile|terrain.road.list_assignments",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_terrain_road_list_profiles(desc_terrain_road_list_profiles);

static const MethodParam params_terrain_road_set_carve_override[] = {
    {"spline", "string", true, "", nullptr, nullptr, "string", false},
    {"crown_meters", "float", false, "", nullptr, nullptr, "number", false},
    {"ditch_depth", "float", false, "", nullptr, nullptr, "number", false},
    {"ditch_width", "float", false, "", nullptr, nullptr, "number", false},
    {"elevation_offset", "float", false, "", nullptr, nullptr, "number", false},
    {"foliage_margin", "float", false, "", nullptr, nullptr, "number", false},
    {"grading_falloff", "float", false, "", nullptr, nullptr, "number", false},
    {"max_cut_meters", "float", false, "", nullptr, nullptr, "number", false},
    {"max_fill_meters", "float", false, "", nullptr, nullptr, "number", false},
    {"max_grade_percent", "float", false, "", nullptr, nullptr, "number", false},
    {"road_width", "float", false, "", nullptr, nullptr, "number", false},
    {"shoulder_width", "float", false, "", nullptr, nullptr, "number", false},
    {"use_point_width", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_terrain_road_set_carve_override = {
    "terrain.road.set_carve_override", "terrain",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "terrain|road|set|carve|override",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_road_set_carve_override, 13,
    false
};
static const MethodRegistration reg_terrain_road_set_carve_override(desc_terrain_road_set_carve_override);

static const MethodParam params_terrain_road_set_crossing_mode[] = {
    {"spline", "string", true, "SplineObject name", nullptr, nullptr, "string", false},
    {"mode", "string", true, "auto | terrain | bridge | ford | tunnel. An unknown mode is refused. auto bridges over water when the Road Network node's Water pin is connected and otherwise behaves exactly as terrain; bridge also spans wherever the required fill exceeds max_fill_meters; tunnel bores wherever the required cut exceeds max_cut_meters; ford follows the bed and needs a Water field, reporting crossing_diagnostic when it has none", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_road_set_crossing_mode = {
    "terrain.road.set_crossing_mode", "terrain",
    "Sets how a road resolves where the ground cannot carry it. The solver applies the mode PER ROUTE SAMPLE, so only the span that needs a crossing gets one.",
    "Bridge and tunnel spans leave the terrain untouched and are straightened between their abutments; a tunnel also publishes no surface masks at all, so a forest still grows over it. Measure the result with terrain.road.get_route.",
    "write", "SceneWrite", false, "any",
    "terrain|road|set|crossing|mode",
    "terrain.road.get_route|terrain.road.get_assignment",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_road_set_crossing_mode, 2,
    true
};
static const MethodRegistration reg_terrain_road_set_crossing_mode(desc_terrain_road_set_crossing_mode);

static const MethodParam params_terrain_road_set_enabled[] = {
    {"spline", "string", true, "SplineObject name", nullptr, nullptr, "string", false},
    {"enabled", "bool", false, "false leaves the assignment in place but stops it carving", "true", nullptr, "bool", false},
};
static const MethodDescriptor desc_terrain_road_set_enabled = {
    "terrain.road.set_enabled", "terrain",
    "Enables or disables one road without losing its profile assignment.",
    nullptr,
    "write", "SceneWrite", false, "any",
    "terrain|road|set|enabled",
    "terrain.road.get_assignment|terrain.road.get_diagnostics",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_road_set_enabled, 2,
    true
};
static const MethodRegistration reg_terrain_road_set_enabled(desc_terrain_road_set_enabled);

static const MethodParam params_terrain_sample_height[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"world_x", "float", true, "", nullptr, nullptr, "number", false},
    {"world_z", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_terrain_sample_height = {
    "terrain.sample_height", "terrain",
    "Sample terrain height at a world position",
    nullptr,
    "read", "Read", false, "any",
    "terrain|sample|height|landscape|measure|probe|placement",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_sample_height, 3,
    true
};
static const MethodRegistration reg_terrain_sample_height(desc_terrain_sample_height);

static const MethodParam params_terrain_sculpt[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"dabs", "array", true, "Stroke path: list of [world_x, world_z] pairs. One dab is a click, several are a drag; every dab must land on the tile or the call is refused.", nullptr, nullptr, nullptr, false},
    {"mode", "string", false, "", "raise", "raise|lower|flatten|smooth|stamp", "string", false},
    {"dt", "float", false, "Seconds one dab represents; the panel feeds one frame", "0.0166667", nullptr, "number", false},
    {"strength", "float", false, "Metres of height change per second at full falloff", "0.5", nullptr, "number", false},
    {"radius", "float", false, "Brush radius in metres", "5.0", nullptr, "number", false},
    {"curve", "float", false, "Falloff exponent, 0.25..4", "2.0", nullptr, "number", false},
    {"flatten_target", "float", false, "", "0.0", nullptr, "number", false},
    {"stamp_rotation", "float", false, "", "0.0", nullptr, "number", false},
    {"stamp_texture", "string", false, "", "", nullptr, "string", false},
    {"undo", "bool", false, "", "true", nullptr, "bool", false},
    {"use_fixed_height", "bool", false, "", "false", nullptr, "bool", false},
};
static const MethodDescriptor desc_terrain_sculpt = {
    "terrain.sculpt", "terrain",
    "Run a terrain sculpt stroke (raise|lower|flatten|smooth|stamp) over a list of world-space dabs",
    "The panel brush and this method share TerrainManager::sculpt, so this is the only way to regression-test terrain sculpting. Read height_delta, NOT ok: the height field is metres/scale_y and a graph-authored landform routinely exceeds 1.0, so a bug that clamps the field reports success while flattening the ground under the brush. dt is the seconds one dab represents (the panel feeds 1/60); strength is metres per second at full falloff, so a visible bump needs either a large strength or many dabs. flatten samples its target from the surface under the first dab unless use_fixed_height is set.",
    "write", "SceneWrite", false, "any",
    "terrain|sculpt|landscape|brush|authoring",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_sculpt, 12,
    true
};
static const MethodRegistration reg_terrain_sculpt(desc_terrain_sculpt);

static const MethodParam params_terrain_set_layer[] = {
    {"slot", "int", true, "0-3 splat-weighted, 4-7 semantic overlay (4=Flow 5=Wetness 6=Ice 7=Hardness)", nullptr, nullptr, "number", false},
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"material", "string", false, "Material name to bind; \"\" clears the slot; omit to leave unchanged", nullptr, nullptr, nullptr, false},
    {"uv_scale", "float", false, "Tiling scale; omit to leave unchanged", nullptr, nullptr, nullptr, false},
    {"overlay_strength", "float", false, "Overlay dial [0,1] for slots 4-7; omit to leave unchanged", nullptr, nullptr, nullptr, false},
    {"overlay_ignore_cover", "bool", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_terrain_set_layer = {
    "terrain.set_layer", "terrain",
    "Bind or edit one terrain layer slot",
    "Omit a field to leave it unchanged. material=\"\" CLEARS the slot; clearing a semantic overlay restores the built-in shading for that channel. overlay_strength applies to slots 4-7 only and is refused on 0-3, which are normalized against each other and have no independent strength.",
    "write", "SceneWrite", false, "any",
    "terrain|set|layer|landscape|material|splat|semantic|river",
    "terrain.list_layers",
    nullptr, nullptr, "terrain.list_layers", nullptr,
    params_terrain_set_layer, 6,
    true
};
static const MethodRegistration reg_terrain_set_layer(desc_terrain_set_layer);

static const MethodParam params_terrain_set_mesh_resolution[] = {
    {"name", "string", true, "Terrain name", nullptr, nullptr, "string", false},
    {"mesh_resolution", "int", true, "Vertices per side for the mesh grid, or 0 to follow the field resolution", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_terrain_set_mesh_resolution = {
    "terrain.set_mesh_resolution", "terrain",
    "Set the terrain vertex-grid resolution independently of the field (analysis) resolution",
    "0 means the mesh follows the field, which is the historical behaviour. The field grid (heights, slope, flow, erosion, every analysisFields entry) is untouched; only the triangle count changes, and analysis fields are resampled onto the coarser vertex grid rather than dropped. Measured at 4096^2: mesh fill is 380 ms but the acceleration structures built from its 33.5 M triangles cost 6.4 s (Vulkan solid raster) + 2.6 s (Embree), and that cost is linear in triangle count - a 1024 mesh over a 4096 field is roughly 18x cheaper end to end. Normals are still sampled from the field, so shading detail largely survives; the silhouette does not. A value above the field resolution is REFUSED rather than clamped.",
    "write", "SceneWrite", false, "TerrainInfo",
    "terrain|set|mesh|resolution|lod|performance|triangles|decimate",
    "terrain.get|terrain.create|perf.list",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_set_mesh_resolution, 2,
    true
};
static const MethodRegistration reg_terrain_set_mesh_resolution(desc_terrain_set_mesh_resolution);

static const MethodParam params_terrain_set_paint_resolution[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
    {"paint_resolution", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_terrain_set_paint_resolution = {
    "terrain.set_paint_resolution", "terrain",
    nullptr,
    nullptr,
    "write", "SceneWrite", false, "any",
    "terrain|set|paint|resolution",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_set_paint_resolution, 2,
    false
};
static const MethodRegistration reg_terrain_set_paint_resolution(desc_terrain_set_paint_resolution);

static const MethodParam params_terrain_slope_area_fit[] = {
    {"name", "string", true, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_terrain_slope_area_fit = {
    "terrain.slope_area_fit", "terrain",
    "Fit the slope-area relation over the channel network to test for real fluvial form",
    "Stream-power erosion gives S = k * A^-theta, so on log-log axes channel cells fall on a straight line. Noise, diffusion and sculpted relief scatter instead. This is the only measurement that separates 'an erosion pass ran' from 'the erosion pass produced fluvial form' - both render as plausible terrain. Read r_squared BEFORE concavity_index: a confident theta fitted to scatter is exactly the number that ends a debugging session early. Real landscapes sit near theta 0.4-0.6. MEASURED: the flow field is filled by terrain.calculate_flow ONLY. Evaluating the node graph does not fill it - the buffer ends up allocated, correctly sized and entirely zero, which used to sail past the size guard and answer too_few_channels, an empty input dressed as a statement about the landscape. Call terrain.calculate_flow first; status flow_field_empty now names that case and flow_peak reports what the fit actually read. status no_flow_field means the buffer is missing or the wrong size.",
    "write", "SceneWrite", false, "any",
    "terrain|slope|area|fit|landscape|hydrology|erosion|measurement|validation",
    "terrain.calculate_flow|terrain.erosion_stats|terrain.flow_authority",
    nullptr, nullptr, nullptr, nullptr,
    params_terrain_slope_area_fit, 1,
    true
};
static const MethodRegistration reg_terrain_slope_area_fit(desc_terrain_slope_area_fit);

static const MethodDescriptor desc_timeline_get_frame = {
    "timeline.get_frame", "timeline",
    "Return the current timeline frame",
    nullptr,
    "read", "Read", false, "any",
    "timeline|get|frame|time|playhead",
    "timeline.set_frame",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_timeline_get_frame(desc_timeline_get_frame);

static const MethodDescriptor desc_timeline_pause = {
    "timeline.pause", "timeline",
    "Pause ordinary UI timeline playback",
    "Same core as the Pause button: drains simulation and render consumers before changing playback and synchronizes audio. Leaves the playhead in place. In live mode, paused playback still permits free-run simulation; use sim.set_mode timeline to freeze simulation. Final render jobs reject the operation. Returns timeline.transport state.",
    "write", "SceneWrite", false, "any",
    "timeline|pause|simulation|write",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_timeline_pause(desc_timeline_pause);

static const MethodDescriptor desc_timeline_play = {
    "timeline.play", "timeline",
    "Start ordinary UI timeline playback",
    "Same core as the Play button: releases manual-step ownership, resumes audio transport and restarts at the start frame if already at the end with loop disabled. Uses the real viewport frame loop; does not call fluid.run. Final render jobs reject the operation. Returns timeline.transport state.",
    "write", "SceneWrite", false, "any",
    "timeline|play|simulation|write",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_timeline_play(desc_timeline_play);

static const MethodParam params_timeline_set_frame[] = {
    {"frame", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_timeline_set_frame = {
    "timeline.set_frame", "timeline",
    "Move the timeline playhead to a frame",
    "This is how simulations are advanced from a script: stepping the frame runs the solvers that are live for that frame.",
    "write", "SceneWrite", false, "any",
    "timeline|set|frame|time|playhead|simulate|advance",
    "timeline.get_frame|sim_cache.bake",
    nullptr, nullptr, nullptr, nullptr,
    params_timeline_set_frame, 1,
    true
};
static const MethodRegistration reg_timeline_set_frame(desc_timeline_set_frame);

static const MethodDescriptor desc_timeline_transport = {
    "timeline.transport", "timeline",
    "Read real timeline playback, simulation mode and cache state",
    "Read-only. playing/frame describe the UI timeline; mode is timeline or live. script_driving identifies manual-step ownership. cache contains valid, baking, ram_frames, has_range, first_frame, last_frame and budget_reached. Does not step or restore the scene.",
    "read", "Read", false, "any",
    "timeline|transport|simulation|read",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_timeline_transport(desc_timeline_transport);

static const MethodParam params_undo[] = {
    {"transaction_id", "string", false, "", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_undo = {
    "undo", "undo",
    "Undo the last recorded scene command",
    "If transaction_id is supplied in Studio, undo succeeds only when that exact transaction is the current undo head. A stale ID never falls back to unconditional undo.",
    "write", "SceneWrite", false, "any",
    "undo|history",
    "redo|undo_description",
    nullptr, nullptr, nullptr, nullptr,
    params_undo, 1,
    true
};
static const MethodRegistration reg_undo(desc_undo);

static const MethodDescriptor desc_undo_description = {
    "undo_description", "undo_description",
    "Name of the command that undo would revert",
    nullptr,
    "read", "Read", false, "any",
    "undo_description|undo|description|history",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_undo_description(desc_undo_description);

static const MethodDescriptor desc_version = {
    "version", "version",
    "Return the RayTrophi Studio version string",
    nullptr,
    "read", "Read", false, "any",
    "version",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_version(desc_version);

static const MethodDescriptor desc_viewport_automatic_cutout = {
    "viewport.automatic_cutout", "viewport",
    nullptr,
    nullptr,
    "render", "Render", false, "any",
    "viewport|automatic|cutout",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    false
};
static const MethodRegistration reg_viewport_automatic_cutout(desc_viewport_automatic_cutout);

static const MethodParam params_viewport_capture[] = {
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_viewport_capture = {
    "viewport.capture", "viewport",
    "Turn viewport frame capture on or off",
    "Capture must be on before render.probe or the state summary can measure anything.",
    "render", "Render", false, "any",
    "viewport|capture|measure|verify|enable",
    "render.probe|viewport.render_frames",
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_capture, 1,
    true
};
static const MethodRegistration reg_viewport_capture(desc_viewport_capture);

static const MethodDescriptor desc_viewport_device_recovery_status = {
    "viewport.device_recovery_status", "viewport",
    "Whether the Vulkan viewport came back after a TDR, and why it has not yet.",
    "Answers 'after a TDR the viewport never comes back, not even if I switch modes by hand'. Two separate defects produced that, and the fields separate them. First: the device-lost handler tore the viewport backend down and then fell through, in the SAME loop iteration with no continue or return between them, to an unconditional initializeViewportBackendIfAvailable() -- opening a new VkDevice while the driver was still resetting. Second: that function begins with `if (g_viewport_backend) return true`, so a non-null pointer is taken as proof of a working device; once a poisoned backend was stored, every later attempt short-circuited and no manual mode switch could ever rebuild it. Recovery is now behind a time gate and the main loop retries on its own rather than waiting for the user to change backends. Read consecutive_losses against max_streak FIRST: automatic recovery is budgeted precisely because the loop it enables can be self-feeding -- if the raster work is what trips the TDR, rebuilding the viewport reproduces the TDR, and a time gate only slows that down rather than stopping it. When consecutive_losses reaches max_streak, given_up goes true and nothing is retried until a manual viewport mode change or viewport.retry_device_recovery re-arms it; given_up=true with viewport_alive=false is therefore a DELIBERATE stop, not a hang. The streak counts losses that follow a successful rebuild, not failed rebuild attempts, because those are different faults: a rebuild that fails means the device will not come back, while a rebuild that succeeds and is then lost again means the viewport work itself is killing it. The streak clears only after a rebuilt viewport has survived 30 seconds, so an unrelated TDR hours later is not charged to an old streak. Read viewport_alive with rebuild_pending, never alone: alive=true plus pending=true means a backend object exists but recovery has not been confirmed. gate_remaining_ms > 0 means we are deliberately waiting for the driver to reset and the absence of a rebuild is correct, not a hang. rebuild_attempts climbing while viewport_alive stays false means the device is genuinely refusing to come back, which is a different problem from never having tried.",
    "render", "Render", false, "any",
    "viewport|device|recovery|status",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_device_recovery_status(desc_viewport_device_recovery_status);

static const MethodDescriptor desc_viewport_frame_telemetry = {
    "viewport.frame_telemetry", "viewport",
    "Report raster/Realtime viewport frame presentation telemetry: per-stage host timings, async frame-slot counters and stale-present count",
    "'available' false means NO raster frame has ever been presented (Rendered mode, no Vulkan viewport backend, or nothing drawn yet) - the missing fields are ABSENCE, not zeros. GEOMETRY SUBMISSION: 'gpu_culling' false while 'global_instance_buffer' is true means the scene is drawn with NO frustum culling and NO scatter proxy - every instance of every mesh, wherever the camera looks. That combination is a FAULT that looks CORRECT on screen and only shows up as cost, so check it before trusting any raster timing. 'visible_triangles'/'full_triangles'/'proxy_triangles'/'full_instances'/'proxy_instances' are read back from the GPU when gpu_culling is on and are therefore ONE FRAME BEHIND; identical on a still camera, one frame late while it moves. 'scatter_triangle_target' is a TARGET, not a hard cap: GPU culling converges a distance threshold toward it across frames, so a fast camera move can exceed it for a frame or two. 'async_present' false means the driver refused persistent frame slots and the old synchronous readback path is live; 'image_readback_ms' is non-zero ONLY there. COUNTERS COUNT BLOCKS, NOT CALLS (corrected 2026-09-02; earlier numbers are not comparable). 'stale_presents' means NO new frame could be consumed during a whole render pass - the viewer really is seeing pixels from before this pass. It used to be incremented by the opportunistic second consume that runs right after submit, which can essentially never succeed, so it tracked frame count in healthy async operation and read as 'the ring is permanently behind'. A one-frame delivery delay is what the async ring BUYS, not a fault. 'slot_waits' likewise counts only waits that actually blocked on an unsignalled fence; read it together with 'slot_wait_ms', which is the honest number and stays 0.0 when nothing blocked. viewport.capture(enabled=true) FORCES synchronous presentation so a probe reads the frame just recorded, so timings taken with capture on are not the interactive timings. 'resource_drains' counts host blocks caused by RESOURCE MUTATION (a buffer/descriptor edit that had to wait for submitted frames), and as of 2026-09-02 it increments ONLY when the wait actually blocked on an unsignalled fence - it used to count every call, including waits on already-signalled fences, so it reported a CALL COUNT and not a cost. Read it per submitted frame: above about 1 per frame means some edit path mutates GPU-read state every frame and the two-slot ring is producing no overlap at all, which shows up as 'stale_presents' tracking 'frames_submitted'. Numbers from before that fix are not comparable. 'host_read_ms' was ALSO looking at the wrong place until 2026-09-02: it timed only the opportunistic post-submit consume (which essentially never succeeds), so it read 0.00 and made the GPU-to-CPU readback look free. It now covers the top-of-pass consume that performs the real invalidate + full-frame memcpy. Any architecture decision about removing the readback needs THIS number, measured at the target resolution - the copy scales with pixel count, so a figure taken at 1680x945 does not describe 4K. DISPLAY PATH (added 2026-09-02): every timing above ends when the backend's renderProgressive returns, and the frame is NOT finished there - the main loop still rebuilds the display surface and uploads it to the SDL texture. Those two passes are 'display_post_ms' and 'display_texture_upload_ms', with 'display_loop_period_ms' as the real main-loop period; they are published ONLY on frames that were actually presented (skipped idle/background frames would otherwise average in as free). They are reported even when 'available' is false, because Rendered mode goes down the SAME display path - check 'display_available'. 'display_post_was_noop_copy' true means color processing was a no-op and the pass degenerated to a plain full-frame copy: still a full-frame cost, but REMOVABLE work rather than needed work. MEASURED 2026-09-02 at 3840x2160, material shading, Vulkan viewport: host_read_ms 3.06 + present_ms 2.79 = 5.84 ms of a 10.57 ms frame (55%), i.e. two 31.6 MB CPU copies per frame; the copy scales with pixel count, so numbers taken at 1080p are ~1/4 of these and must not be compared across resolutions.",
    "render", "Render", false, "any",
    "viewport|frame|telemetry|realtime|performance|measure|latency|present",
    "viewport.status|perf.list|render.probe",
    nullptr, nullptr, "viewport.status", nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_frame_telemetry(desc_viewport_frame_telemetry);

static const MethodDescriptor desc_viewport_frame_timings = {
    "viewport.frame_timings", "viewport",
    "Per-pass CPU and GPU cost of the raster viewport frame over the window since the last reset",
    "raster_main_gpu_samples contains available main pass durations (ms) with unique frame_serial values in the rolling window. An empty array means no measured main pass. The field is omitted when GPU timestamps are unsupported. HOW TO USE IT: viewport.reset_frame_timings, then DRIVE THE CAMERA (camera.set_position/set_target) for as many frames as you want to average, then read this. The raster viewport renders ONLY when it is marked dirty, so a still camera produces an empty window - measured 2026-09-09, 24 s of a still camera gave 0 raster frames while the display loop kept re-presenting one old image, and a wall-clock FPS A/B over it correctly reported 'noise'. The app also draws NOTHING while its window is not focused. Neither is a bug; both make a measurement silently empty, and 'warnings' names them. WHAT THE STAGES MEAN: shadow_atlas, sky, depth_prepass, rt_shadow, main_pass, volume_sdf, transmission, post, overlay - in frame order. GPU marks are written at BOTTOM_OF_PIPE, so a stage is 'time until this boundary retired', NOT 'what this pass would cost alone'. They sum to the frame exactly; they do not attribute an isolated cost, and deleting a 10 ms stage does not promise a 10 ms frame. ZERO IS TWO DIFFERENT ANSWERS: 'frames_ran' 0 with 0 ms means the stage was SKIPPED every frame - which is a RESULT, not missing data. That is exactly what shadow_atlas reports once the RT shadow handoff takes the light (cross-check applied.rt_cascades_replaced). A stage that ran and cost nothing has frames_ran > 0. GPU NUMBERS LAG: marks are read without waiting, so the newest retired slot is one or two frames back and 'frames_with_gpu' trails 'frames'. Over a window that is irrelevant; on the first few frames after a reset it is why gpu_* can be absent. 'gpu_supported' false means this device or queue cannot timestamp at all - every gpu_* is ABSENT, not zero, and the cpu_* half is still real. 'applied' IS PART OF THE MEASUREMENT: it is what the measured frames ACTUALLY did, sampled from those same frames - never the request side. depth_prepass and gpu_culling in particular have both shipped here as requested-but-not-applied. If any of it changed DURING the window, 'warnings' says so and the means average two different machines: reset and measure again rather than comparing them. 'window_wall_ms' far exceeding frames x frame_cpu_mean_ms means these were individually driven frames, not a sustained frame rate - quote them as ms/frame, never as FPS.",
    "render", "Render", false, "any",
    "viewport|frame|timings|timing|profile|gpu|cpu|cost|measure|benchmark|stage|pass",
    "viewport.reset_frame_timings|viewport.frame_telemetry|viewport.rt_shadow",
    "viewport.reset_frame_timings", nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_frame_timings(desc_viewport_frame_timings);

static const MethodDescriptor desc_viewport_get_af = {
    "viewport.get_af", "viewport",
    "Report the AF grid state, its point count, and why it is inactive if it is",
    "'active' is not the setting: the overlay also needs the Camera HUD on, a camera, a scene BVH (AF measures distance by casting rays), and no sequence render in progress - each closed gate is named in 'inactive_reason'. 'point_count' is derived from area_mode (25 for Zone21, otherwise 9) so selected_point can be validated before writing it.",
    "render", "Render", false, "any",
    "viewport|get|af|camera|focus|autofocus",
    "viewport.set_af|camera.get",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_get_af(desc_viewport_get_af);

static const MethodDescriptor desc_viewport_get_depth_of_field = {
    "viewport.get_depth_of_field", "viewport",
    "Report realtime depth-of-field settings plus whether it is ACTUALLY blurring",
    "'enabled' is the setting; 'active' is the measurement, and they are not the same question. 'active' is false whenever any gate is closed - the setting is off, the shading mode is not Material, the camera is orthographic, or the lens is shut (aperture 0) - and 'inactive_reason' names which one. A bare false would let a caller record 'measured no blur' when the truth is 'could not blur'.",
    "render", "Render", false, "any",
    "viewport|get|depth|of|field|camera|post",
    "viewport.set_depth_of_field|camera.get",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_get_depth_of_field(desc_viewport_get_depth_of_field);

static const MethodDescriptor desc_viewport_get_gizmo_occlusion = {
    "viewport.get_gizmo_occlusion", "viewport",
    "Report gizmo depth testing: setting, whether it ran, and last frame's ray/segment counts",
    "Counters are the LAST drawn frame's: rays are BVH casts (cache misses; a still camera costs ~0), segments drawn, hidden_pieces drawn faint. budget_exhausted=true means the per-frame ray budget ran out and the remaining segments drew unoccluded. active=false names the gate (setting off, no camera, no BVH, gizmos hidden).",
    "render", "Render", false, "any",
    "viewport|get|gizmo|occlusion|depth|diagnostics",
    "viewport.set_gizmo_occlusion",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_get_gizmo_occlusion(desc_viewport_get_gizmo_occlusion);

static const MethodDescriptor desc_viewport_get_presentation_status = {
    "viewport.get_presentation_status", "viewport",
    "Read the Vulkan interactive presentation tier and RayFusion AS status",
    "Reports the requested and active tiers, fallback reason, RT capabilities, AS counters, direct-present and capture counts, and raster FSR status.",
    "render", "Render", false, "any",
    "viewport|get|presentation|status",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_get_presentation_status(desc_viewport_get_presentation_status);

static const MethodDescriptor desc_viewport_get_screenshot = {
    "viewport.get_screenshot", "viewport",
    "Return the captured viewport frame as a base64 JPEG, for a vision-capable model to look at",
    "Requires viewport.capture(enabled=true) and at least one rendered frame; an empty result means NOT CAPTURED, never 'the screen is empty'. Looking is not measuring - pair it with render.probe when the question is numeric (is there a black band, did the frame change), because a model reading a JPEG cannot tell 0.001 luminance from 0.",
    "render", "Render", false, "any",
    "viewport|get|screenshot|image|vision|look|see",
    "viewport.capture|render.probe|viewport.render_frames",
    "viewport.capture|viewport.render_frames", nullptr, "render.probe", nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_get_screenshot(desc_viewport_get_screenshot);

static const MethodDescriptor desc_viewport_preview_lighting = {
    "viewport.preview_lighting", "viewport",
    "Report realtime/material raster lighting mode, shadow allocation, world background and Nishita direct-sun status",
    "Canonical modes are 'scene' and 'three_point'. The default 'scene' reads the renderer's own light buffer; 'three_point' is the fixed material-inspection rig. Scene draws canonical world color/HDRI/Nishita behind geometry and uses it for ambient/specular. Both HDRI and Physical Sky use generated diffuse irradiance, GGX roughness prefilter mips and a split-sum BRDF LUT when world_ibl_ready is true; world_ibl_source says which producer filled them ('hdri' = uploaded environment texture, 'sky' = Physical Sky baked to an equirect, 'none' = neither), and world_ibl_fallback reports the bounded per-fragment cone path. world_sky_capture_supported false means the bake shader is missing, so Physical Sky cannot leave that fallback. The sun disc is excluded from the bake because the sun is delivered as an analytic directional light; near-mirror surfaces still sample it directly. Nishita contributes a direct sun with its own directional atlas tile. 'shadowed_light_count' counts scene lights only; 'world_sun_shadow' reports the reserved sun tile. A gap from 'scene_light_count' means later lights still illuminate without an atlas tile. A gap between 'scene_light_count' and 'scene_light_total' means the preview light loop itself is clamped. 'material_preview_active' false means the mode is stored but the material raster viewport is not on screen. DISPLAY TRANSFORM: Rendered and raster preview use PostProcess/ColorMath.h. display_* reports the GPU transport; post.get reports user gain, while post.get_exposure reports the resolved adaptive gain. None/linear means clipping; Reinhard is explicit. Raster preview uses the resolved EV from the Rendered HDR meter and does not meter its own display-encoded image. ★ 'world_background_source' is what the sky pass ACTUALLY draws, read from the adapter that drives the raster viewport and NOT OR-ed across backends: 'color' (world is a flat colour), 'hdri', 'sky', 'solid_fallback' (HDRI mode but no environment texture reached this adapter -- the background degrades to the flat world colour) or 'sky_analytic_fallback' (Physical Sky mode but no atmosphere LUT on this device -- a crude gradient). The two *_fallback values are the failure mode where Vulkan RT renders every world mode correctly while the realtime viewport sits on a solid background; world_ibl_ready cannot tell them apart because it is OR-ed over both adapters. It is 'not_drawn' whenever the preset is not 'scene': three_point skips the sky pass entirely, so there is no background to measure and reporting 'color' there would turn 'could not measure' into 'measured a flat colour'.",
    "render", "Render", false, "any",
    "viewport|preview|lighting|scene|lights|measure",
    "viewport.set_preview_lighting|viewport.set_shading|lights.list",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_preview_lighting(desc_viewport_preview_lighting);

static const MethodDescriptor desc_viewport_quality = {
    "viewport.quality", "viewport",
    "Report the raster viewport quality preset and, as a value, whether scatter proxy substitution is active",
    "Read values rather than matching on the preset name. 'scatter_lod_split' changes geometry submission. Scene shadows keep one fixed 4096 atlas so preset changes never destroy an image referenced by an in-flight frame; shadow_tile_resolution, shadow_tile_capacity, shadow_light_budget and shadow_pcf_samples report the live bounded contract. directional_shadow_cascades is 2 for Performance and 3 otherwise; directional lights and the Physical Sky sun consume that many atlas tiles and select the smallest camera-centred projection containing the receiver. A scene light beyond the budget still illuminates but has no atlas shadow. 'scene_pbr_shader' reports the comparison shader (GGX for Scene). The material parity strings are an explicit capability contract: opaque_core_parity is RT-aligned; material_graph_surface is bounded because pointiness/named attributes/AO/time inputs are neutral in raster; clearcoat is an iridescent lobe using the RT thin-film model; subsurface is a radius/scale profile approximation; translucency is a bounded thin-surface approximation; surface_anisotropy is unsupported because the current ABI fields are also legacy water wave controls; transparency is unsorted_alpha; transmission is screen_space_thickness with frozen opaque color/depth, bounded screen-space reflection, closed-mesh front/back thickness, RT texture/graph/IOR/Fresnel/Beer/roughness/dispersion semantics and environment fallback; overlapping or off-screen continuation/reflection remains bounded; resin_interior is a procedural bounded approximation; sdf_surface=shared_nanovdb_depth_pbr means realtime reads Vulkan RT's same field/transform/iso threshold and writes real raster depth, while lighting and environment continuation remain bounded rather than recursive. 'raster_viewport_available' false means the preset is stored but nothing on this machine reads it. Volume shadow budgets are volume_shadow_tile_resolution, volume_shadow_depth_layers and volume_shadow_steps (32/8/16 Performance, 128/12/48 Balanced or Auto, 256/16/64 Quality or Full). They describe configured budgets, not shader availability or measured GPU cost. Scene lighting shares a layered optical-depth shadow atlas between raster surfaces, SDF receivers and gas/VDB; lights outside the existing shadow budget remain unshadowed on surfaces. Up to 16 intersecting media are integrated per shadow ray; scalar transmittance and fixed depth layers are bounded approximations.",
    "render", "Render", false, "any",
    "viewport|quality|lod|proxy|scatter|measure",
    "viewport.set_quality|viewport.frame_telemetry",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_quality(desc_viewport_quality);

static const MethodDescriptor desc_viewport_raster_depth_prepass = {
    "viewport.raster_depth_prepass", "viewport",
    "Is the raster depth prepass requested?",
    "This is the REQUEST. viewport.frame_telemetry depth_prepass reports whether the pass actually ran; the two differ when the prepass pipeline failed to build, in which case the viewport silently falls back to the old single-pass path and a warning is logged.",
    "render", "Render", false, "any",
    "viewport|raster|depth|prepass",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_raster_depth_prepass(desc_viewport_raster_depth_prepass);

static const MethodParam params_viewport_render_frames[] = {
    {"count", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_viewport_render_frames = {
    "viewport.render_frames", "viewport",
    "Render a fixed number of viewport frames and report timing and convergence",
    "Use this to converge the viewport deliberately before probing it, instead of guessing how long to wait. Over IPC the captured frame is refreshed between calls by the display loop, so viewport.capture -> viewport.render_frames -> render.probe works. It does NOT work inside a single script.run_file: the script holds the main thread, the display loop never runs, and viewport.status frame_available stays false however many frames were rendered - measured 2026-08-19.",
    "render", "Render", false, "any",
    "viewport|render|frames|measure|converge|samples|wait",
    "render.probe|viewport.capture|viewport.status",
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_render_frames, 1,
    true
};
static const MethodRegistration reg_viewport_render_frames(desc_viewport_render_frames);

static const MethodDescriptor desc_viewport_reset_frame_timings = {
    "viewport.reset_frame_timings", "viewport",
    "Clear the per-pass raster timing window before a measured run",
    "Always call this first: the window is a MEASUREMENT of one configuration, and without a reset it still holds frames from whatever the viewport was doing before - a lifetime average across settings changes is the one thing a per-pass timing must never be. It also marks the viewport dirty so the first frame after it is real rather than an empty window. Then drive the camera and read viewport.frame_timings.",
    "render", "Render", false, "any",
    "viewport|reset|frame|timings|timing|profile|measure|benchmark",
    "viewport.frame_timings",
    nullptr, "viewport.frame_timings", nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_reset_frame_timings(desc_viewport_reset_frame_timings);

static const MethodDescriptor desc_viewport_retry_device_recovery = {
    "viewport.retry_device_recovery", "viewport",
    "Re-arms automatic viewport recovery after it gave up on repeated device losses.",
    "Clears the given_up state and schedules one more rebuild attempt. Deliberately manual: automatic recovery stops after max_streak consecutive losses because the loop can feed itself -- if the raster viewport is what trips the TDR, rebuilding it trips the TDR again, and each round resets the display driver. So calling this while the scene that caused the loss is still loaded most likely means another driver reset; change what the viewport is drawing first, or accept that cost knowingly. A manual viewport mode change in the UI re-arms recovery the same way, so a user at the panel is never stuck without IPC.",
    "render", "Render", false, "any",
    "viewport|retry|device|recovery",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_retry_device_recovery(desc_viewport_retry_device_recovery);

static const MethodDescriptor desc_viewport_rt_shadow = {
    "viewport.rt_shadow", "viewport",
    "RT shadow mask state: supported, requested, built, ray count and reason",
    "'enabled' is the REQUEST; 'ready' is what actually built. They differ whenever ray query is unsupported on the device, rayfusion_rt_shadow.spv is missing, the scene acceleration structure has not been built yet, or a material graph is bound - 'reason' says which. 'rays' is one ray per mask pixel, i.e. the per-frame ray count. 'cascades_replaced' is the number of cascade shadow VIEWS the ray pass took over this frame, and it is the only number that shows the cost actually MOVED rather than being added: rays rising while this stays 0 means both paths ran. Zero with ready=true is usually volumes in the scene - the SDF surface shader, the volume shader and the deep transmittance atlas never read the screen mask, so the cascades stay up for them and nothing is saved. IPC WRITE-THEN-MEASURE: toggling and reading in the same batch reports the PREVIOUS frame; put a frame between the write and the read.",
    "render", "Render", false, "any",
    "viewport|rt|shadow",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_rt_shadow(desc_viewport_rt_shadow);

static const MethodDescriptor desc_viewport_scene_load_guard = {
    "viewport.scene_load_guard", "viewport",
    "Report whether the scene-load Solid guard is active",
    "ON (the default) means opening a project or template drops Material/Rendered to Solid before touching the scene. Tearing a loaded scene down while a heavy viewport mode is bound loses the Vulkan device. OFF means openings run in whatever mode is bound - reproduce-the-fault mode, and every load logs a warning.",
    "render", "Render", false, "any",
    "viewport|scene|load|guard|shading|project|open|diagnostic",
    "viewport.set_scene_load_guard|viewport.frame_telemetry|project.open",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_scene_load_guard(desc_viewport_scene_load_guard);

static const MethodParam params_viewport_set_af[] = {
    {"area_mode", "int", true, "", nullptr, nullptr, "number", false},
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
    {"focus_mode", "int", true, "", nullptr, nullptr, "number", false},
    {"selected_point", "int", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_viewport_set_af = {
    "viewport.set_af", "viewport",
    "Configure the viewfinder AF point grid, its area mode and the focus mode",
    "NOT a monitoring overlay: AF WRITES the camera. In AF-C (focus_mode 2) the selected point re-measures the scene every frame and overwrites camera.focus_distance, so a focus distance you set over IPC will be reverted while it is on - set focus_mode 0 (MF) first if you want to own the value. area_mode 0=Single 1=Zone9 2=Zone21 3=Wide 4=CenterWeighted; the grid is 3x3 for every mode except Zone21, which is 5x5, so selected_point is in [0,8] or [0,24] and an out-of-range index is REJECTED, not clamped. Nothing is drawn unless the Camera HUD is on; read viewport.get_af 'active' and 'inactive_reason' rather than inferring from an unchanged image.",
    "render", "Render", false, "any",
    "viewport|set|af|camera|focus|autofocus|viewfinder",
    "viewport.get_af|camera.set_focus_distance|camera.set_depth_of_field|viewport.get_depth_of_field",
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_set_af, 4,
    true
};
static const MethodRegistration reg_viewport_set_af(desc_viewport_set_af);

static const MethodParam params_viewport_set_automatic_cutout[] = {
    {"enabled", "bool", false, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_viewport_set_automatic_cutout = {
    "viewport.set_automatic_cutout", "viewport",
    nullptr,
    nullptr,
    "render", "Render", false, "any",
    "viewport|set|automatic|cutout",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_set_automatic_cutout, 1,
    false
};
static const MethodRegistration reg_viewport_set_automatic_cutout(desc_viewport_set_automatic_cutout);

static const MethodParam params_viewport_set_depth_of_field[] = {
    {"enabled", "bool", false, "", "true", nullptr, "bool", false},
    {"max_coc_pixels", "float", false, "", "24.0", nullptr, "number", false},
    {"max_taps", "int", false, "", "32", nullptr, "number", false},
};
static const MethodDescriptor desc_viewport_set_depth_of_field = {
    "viewport.set_depth_of_field", "viewport",
    "Enable realtime raster depth of field and set its cost ceilings",
    "THE BLUR STRENGTH IS NOT HERE. The circle of confusion comes from the camera's own 'aperture' and 'focus_distance' with the same thin-lens formula the path tracer uses, so Rendered and Realtime cannot drift apart; 'max_coc_pixels' and 'max_taps' are COST ceilings. The default camera has aperture 0, so enabling this alone changes nothing - open a lens with camera.set_aperture first and set camera.set_focus_distance. Runs ONLY in Material shading mode (viewport.set_shading mode='material') and only on a perspective camera; Solid/Matcap content is display-referred and never enters the HDR pass. Values are REJECTED, not clamped. Read viewport.get_depth_of_field 'active' and 'inactive_reason' to see which of those gates is closed instead of guessing from an unchanged image.",
    "render", "Render", false, "any",
    "viewport|set|depth|of|field|camera|post",
    "viewport.get_depth_of_field|camera.set_aperture|camera.set_focus_distance|viewport.set_shading",
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_set_depth_of_field, 3,
    true
};
static const MethodRegistration reg_viewport_set_depth_of_field(desc_viewport_set_depth_of_field);

static const MethodParam params_viewport_set_gizmo_occlusion[] = {
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
    {"hidden_alpha", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_viewport_set_gizmo_occlusion = {
    "viewport.set_gizmo_occlusion", "viewport",
    "Turn scene gizmo depth testing on/off and set how faint occluded parts draw",
    "Domain, collider, seed-box and force-field gizmo lines are tested against the scene BVH (volumes ignored): parts behind geometry draw at hidden_alpha (0..1, rejected outside, not clamped). enabled=false is x-ray: every gizmo on top. Transform handles stay on top either way.",
    "render", "Render", false, "any",
    "viewport|set|gizmo|occlusion|depth|xray|overlay",
    "viewport.get_gizmo_occlusion",
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_set_gizmo_occlusion, 2,
    true
};
static const MethodRegistration reg_viewport_set_gizmo_occlusion(desc_viewport_set_gizmo_occlusion);

static const MethodParam params_viewport_set_presentation_tier[] = {
    {"tier", "string", true, "", nullptr, "automatic|fast_raster|hybrid_rayfusion_rt|full_vulkan_rt", "string", true},
};
static const MethodDescriptor desc_viewport_set_presentation_tier = {
    "viewport.set_presentation_tier", "viewport",
    "Select an interactive Vulkan presentation policy",
    "Fast raster gates RayFusion AS maintenance and its consumers. Hybrid requires hardware RT and ray query. Full RT directly presents on Windows Player when Vulkan 1.3 KHR and the swapchain are available. Other cases fall back to hybrid or fast raster with a reason. Automatic restores prior RT shadow control.",
    "render", "Render", false, "any",
    "viewport|set|presentation|tier",
    "viewport.get_presentation_status",
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_set_presentation_tier, 1,
    true
};
static const MethodRegistration reg_viewport_set_presentation_tier(desc_viewport_set_presentation_tier);

static const MethodParam params_viewport_set_preview_lighting[] = {
    {"preset", "string", true, "Canonical mode name. Realtime/real_lights aliases map to scene; legacy classic/studio/outdoor aliases map to three_point.", nullptr, "three_point|scene", "string", false},
};
static const MethodDescriptor desc_viewport_set_preview_lighting = {
    "viewport.set_preview_lighting", "viewport",
    "Set realtime/material raster lighting to the default scene path or the three-point inspection rig",
    "'scene' uses scene lights plus the canonical world background/ambient; 'three_point' isolates material inspection from scene lighting. Directional, point, spot and area lights share a bounded shadow atlas; Nishita adds a direct world sun with one reserved directional tile. Physical Sky uses the Vulkan atmosphere LUT when available and an analytic fallback otherwise. HDRI uses generated irradiance, GGX prefilter mips and a BRDF LUT when ready, with an explicitly reported raw-environment fallback. Resets accumulation and only takes visible effect in 'material' shading mode.",
    "render", "Render", false, "any",
    "viewport|set|preview|lighting|scene|lights|shading",
    "viewport.preview_lighting|viewport.set_shading|viewport.get_screenshot",
    nullptr, nullptr, "viewport.preview_lighting", nullptr,
    params_viewport_set_preview_lighting, 1,
    true
};
static const MethodRegistration reg_viewport_set_preview_lighting(desc_viewport_set_preview_lighting);

static const MethodParam params_viewport_set_quality[] = {
    {"preset", "string", true, "Canonical preset name. 'no_proxy' and 'full (no proxy)' are accepted aliases for full because that is what the panel combo reads.", nullptr, "auto|performance|balanced|quality|full", "string", false},
};
static const MethodDescriptor desc_viewport_set_quality = {
    "viewport.set_quality", "viewport",
    "Set the raster viewport quality preset; 'full' disables scatter proxy substitution entirely",
    "The preset controls both geometry and bounded Scene quality. Performance/Balanced/Quality select 256/512/1024 shadow tiles, 4/8/16 shadowed scene lights and 9/9/25 receiver PCF samples; Auto currently maps to Balanced. The atlas remains 4096 and is not reallocated. 'full' additionally turns scatter proxy substitution OFF so every visible instance draws its own mesh; frustum culling stays on. Rebuilds the raster scene and resets accumulation, so render frames again before probing.",
    "render", "Render", false, "any",
    "viewport|set|quality|lod|proxy|scatter|full|performance",
    "viewport.quality|viewport.frame_telemetry|viewport.render_frames",
    nullptr, nullptr, "viewport.quality|viewport.frame_telemetry", nullptr,
    params_viewport_set_quality, 1,
    true
};
static const MethodRegistration reg_viewport_set_quality(desc_viewport_set_quality);

static const MethodParam params_viewport_set_raster_depth_prepass[] = {
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_viewport_set_raster_depth_prepass = {
    "viewport.set_raster_depth_prepass", "viewport",
    "Turn the alpha-tested depth prepass in the raster viewport on or off",
    "ON by default. The prepass does two jobs: early-Z rejects hidden fragments before the 1562-line scene shader runs, and it writes the per-pixel depth a ray-traced shadow pass needs as its ray origin. Measured motivation on a forest scene: fusion 427.6 ms/frame vs solid 17.5 ms at 2.6x MORE triangles, i.e. ~98% of the frame was fragment shading times 18.4 triangles per pixel. Switchable on purpose - a fix that cannot be turned off kills the measurement that would judge it. Read viewport.frame_telemetry depth_prepass for what ACTUALLY ran; the lever is only the request.",
    "render", "Render", false, "any",
    "viewport|set|raster|depth|prepass",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_set_raster_depth_prepass, 1,
    true
};
static const MethodRegistration reg_viewport_set_raster_depth_prepass(desc_viewport_set_raster_depth_prepass);

static const MethodParam params_viewport_set_raster_gpu_instancing[] = {
    {"enabled", "boolean", true, "True (default) allows the global instance buffer, GPU culling and LOD proxies; False forces the per-mesh fallback", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_viewport_set_raster_gpu_instancing = {
    "viewport.set_raster_gpu_instancing", "viewport",
    "Turn the raster viewport's GPU instancing, culling and LOD proxies on or off",
    "A/B lever, ON by default. OFF forces the per-mesh instance-buffer fallback -- which is what the REALTIME viewport ran unconditionally until 2026-09-08, because its buildRasterGeometry override carried a copy of the base class's tail and silently dropped the rebuildRasterInstanceLayout() call. One missing call cost two things at once, both measured on a 1000-instance foliage scene: (1) GPU culling and the scatter LOD proxies never engaged, so 45.9M triangles were submitted every frame while the proxies carried 30k of them against a 29.6M triangle target; (2) setRasterVisibleInstances fell to the per-mesh upload whose first statement is a full frame-ring drain, measured at 0.98 drains PER FRAME, so there was no CPU/GPU overlap at all. THE SCENE LOOKS CORRECT EITHER WAY -- this is a speed difference with no visual tell, which is exactly why it survived and why the switch has to exist: a fix that cannot be turned off destroys the measurement that would judge it. Read the outcome from viewport.frame_telemetry rather than from the image: 'gpu_culling' and 'global_instance_buffer' say whether it engaged, 'cull_mesh_count' is 0 whenever it did not, 'visible_triangles'/'proxy_triangles' say what was actually submitted, and 'resource_drains' delta over N frames says whether the pipeline is still draining every frame. This method reports the REQUEST; the telemetry reports what engaged, and they differ whenever the cull resources failed to build. Turning it off logs a warning, because a slow-but-correct viewport months later has no other trace.",
    "render", "Render", false, "any",
    "viewport|set|raster|gpu|instancing",
    "viewport.frame_telemetry|viewport.set_quality|viewport.set_shading",
    nullptr, nullptr, "viewport.frame_telemetry", nullptr,
    params_viewport_set_raster_gpu_instancing, 1,
    true
};
static const MethodRegistration reg_viewport_set_raster_gpu_instancing(desc_viewport_set_raster_gpu_instancing);

static const MethodParam params_viewport_set_rt_shadow[] = {
    {"enabled", "bool", true, "", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_viewport_set_rt_shadow = {
    "viewport.set_rt_shadow", "viewport",
    "Turn the screen-space RT shadow mask pass on or off",
    "OFF by default; turn it on wherever ray query is supported. The mask is consumed by the raster MESH shader (rtPreviewShadow returns the screen visibility for the covered light), and the cascade views for that light are then NOT drawn at all - read 'cascades_replaced' from viewport.rt_shadow to confirm the handoff happened. Exactly ONE light is covered: the first visible directional light, else the Nishita world sun. Point, spot and area lights keep their cascades, which is why they look identical with this on and off. WHAT IS GIVEN UP: fragments the screen mask declines - impostors, transparent replay, and any fragment whose depth does not match the prepass - lose that light's shadow instead of falling back to the atlas. WHEN NOTHING IS SAVED: with volumes in the scene the cascades stay up, because the SDF surface shader, the volume shader and the deep transmittance atlas read the atlas and have no screen mask. Motivation: the cascade shadow term measured 113 ms/frame, while a ray budget on this scene's own TLAS gave >=334 Mrays/s - about 5 ms for one ray per pixel at 1680x945. In a foliage scene the cascade cost is dominated by the alpha pipeline: one opacity texture fetch and discard per leaf fragment, per cascade. Requires a depth prepass and turns one on.",
    "render", "Render", false, "any",
    "viewport|set|rt|shadow",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_set_rt_shadow, 1,
    true
};
static const MethodRegistration reg_viewport_set_rt_shadow(desc_viewport_set_rt_shadow);

static const MethodParam params_viewport_set_scene_load_guard[] = {
    {"enabled", "bool", true, "true restores the guard (openings drop to Solid). false reproduces the fault; leave it false only for the duration of a measurement.", nullptr, nullptr, "bool", false},
};
static const MethodDescriptor desc_viewport_set_scene_load_guard = {
    "viewport.set_scene_load_guard", "viewport",
    "Turn the scene-load Solid guard on or off (off = deliberately reproduce the device-lost fault)",
    "Turn it OFF only to reproduce the project-open device-lost on purpose. With the guard ON the faulty path is never taken, so the stale-descriptor tripwire can never fire and its silence proves NOTHING - the switch and the thing being measured would otherwise be the same switch. Read the outcome as values from viewport.frame_telemetry: stale_descset_rebuilds > 0 names the root cause class, device_lost true means the driver was lost anyway. Deliberately not exposed in any panel: leaving the faulty path selectable from a menu would turn the rule into a preference.",
    "render", "Render", false, "any",
    "viewport|set|scene|load|guard|shading|project|open|diagnostic|device_lost",
    "viewport.scene_load_guard|viewport.frame_telemetry|project.open",
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_set_scene_load_guard, 1,
    true
};
static const MethodRegistration reg_viewport_set_scene_load_guard(desc_viewport_set_scene_load_guard);

static const MethodParam params_viewport_set_shading[] = {
    {"mode", "string", true, "Canonical mode name. 'preview' is accepted as an alias for material because the panel button reads Preview.", nullptr, "solid|material|rendered|matcap", "string", false},
    {"matcap_preset", "int", false, "0..9, meaningful in matcap mode; -1 leaves it unchanged.", "-1", nullptr, "number", false},
};
static const MethodDescriptor desc_viewport_set_shading = {
    "viewport.set_shading", "viewport",
    "Switch the viewport shading mode (solid, material, rendered, matcap) and optionally the matcap preset",
    "Resets accumulation like the panel buttons do, so probe AFTER switching - otherwise you measure the frame from the mode you left. Fails loudly when a mode is unavailable instead of silently falling back to rendered.",
    "render", "Render", false, "any",
    "viewport|set|shading|display|solid|rendered|matcap|preview",
    "viewport.shading|viewport.render_frames|render.probe",
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_set_shading, 2,
    true
};
static const MethodRegistration reg_viewport_set_shading(desc_viewport_set_shading);

static const MethodParam params_viewport_set_skinned_as_policy[] = {
    {"max_defer_frames", "float", false, "", nullptr, nullptr, "number", false},
    {"min_screen_px", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_viewport_set_skinned_as_policy = {
    "viewport.set_skinned_as_policy", "viewport",
    "Tune frustum/screen-size priority of budgeted skinned RayFusion BLAS refits",
    "Process-wide; applies only when the presentation tier is not automatic (budgeted mode). Partial: omitted keys keep their value; out-of-range values are rejected, not clamped. min_screen_px (0..4096, default 8): in-frustum skinned meshes projected smaller than this are deferred. max_defer_frames (0..600, default 15): starvation bound in raster frames; a slot behind its pose this long is refitted first whatever its visibility; 0 disables deferral. Off-frustum slots are deferred, never dropped. Returns viewport.get_presentation_status; read skin_refits_deferred_offscreen/_small/_budget (cumulative slot-frames), skin_refit_max_staleness_frames (last plan) and skin_refit_peak_staleness_frames.",
    "render", "Render", false, "any",
    "viewport|set|skinned|as|policy",
    "viewport.get_presentation_status",
    nullptr, nullptr, nullptr, nullptr,
    params_viewport_set_skinned_as_policy, 2,
    true
};
static const MethodRegistration reg_viewport_set_skinned_as_policy(desc_viewport_set_skinned_as_policy);

static const MethodParam params_viewport_set_taa[] = {
    {"enabled", "bool", false, "Master switch. Off restores the un-jittered, history-free image.", "true", nullptr, "bool", false},
    {"samples", "int", false, "Stopping condition: how many jittered samples to accumulate before the viewport goes idle. 1-256.", "16", nullptr, "number", false},
};
static const MethodDescriptor desc_viewport_set_taa = {
    "viewport.set_taa", "viewport",
    "Replace realtime raster temporal anti-aliasing settings",
    "Changing either field RESETS the accumulated history, so the next read of viewport.taa reports accumulated_samples near zero -- that is the reset, not a failure. 'samples' is rejected outside [1, 256] rather than clamped, because a silently clamped dial means the caller records a number it never actually measured. Turning TAA off does not just remove the blending: it also removes the sub-pixel jitter, so edges go back to hard 1:1 aliasing AND the screen-space GI/reflection noise stops being averaged over frames. Those two symptoms have one cause and one switch.",
    "render", "Render", false, "ok",
    "viewport|set|taa|antialiasing|aa|jitter|temporal|noise|denoise|realtime|raster",
    "viewport.taa|viewport.set_quality|viewport.set_depth_of_field",
    nullptr, nullptr, "viewport.taa", nullptr,
    params_viewport_set_taa, 2,
    true
};
static const MethodRegistration reg_viewport_set_taa(desc_viewport_set_taa);

static const MethodDescriptor desc_viewport_shading = {
    "viewport.shading", "viewport",
    "Report which viewport shading mode is on screen and whether the interactive raster viewport exists",
    "interactive_available false means this build has no raster viewport (no Vulkan), so 'rendered' is the only selectable mode - a rejected viewport.set_shading there is the machine, not a bad request.",
    "render", "Render", false, "any",
    "viewport|shading|display|measure",
    "viewport.set_shading|viewport.status",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_shading(desc_viewport_shading);

static const MethodDescriptor desc_viewport_status = {
    "viewport.status", "viewport",
    "Report viewport backend, shading mode, resolution, sample count, capture state and whether a frame is available",
    nullptr,
    "render", "Render", false, "ViewportStatusInfo",
    "viewport|status|measure|verify|backend|samples",
    "viewport.capture|render.probe",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_status(desc_viewport_status);

static const MethodDescriptor desc_viewport_taa = {
    "viewport.taa", "viewport",
    "Read realtime raster temporal anti-aliasing state plus how many samples have ACTUALLY accumulated",
    "'enabled' is the REQUEST and 'accumulated_samples' is the MEASUREMENT; they answer different questions and the pipe can be off in four places that all coexist with enabled=true (raster_taa.spv missing, the compute pipeline failed to build, the history images could not be allocated, or the raster viewport is not the mode on screen). 'inactive_reason' names which one. Reading this right after a camera move gives 0 or 1: that is correct, not a failure -- accumulation restarts whenever the image changes, because a history that no longer matches the image is a ghost, not an average. 'converged' true means the viewport has stopped asking for extra frames, which is also where its GPU cost drops back to idle: TAA is not free while it converges and this field is the honest place to see that. 'target_samples' is a STOPPING CONDITION rather than a quality dial -- raising it buys a cleaner still image and pays for it in how long the GPU keeps working after the camera stops. 'last_ms' is the TAA dispatch plus the full-resolution copy back into the HDR target that the post pass reads.",
    "render", "Render", false, "enabled, target_samples, accumulated_samples, converged, supported, last_ms, inactive_reason",
    "viewport|taa|antialiasing|aa|jitter|temporal|noise|denoise|realtime|raster",
    "viewport.set_taa|viewport.frame_timings|rayfusion.screen_gi|rayfusion.reflections",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_viewport_taa(desc_viewport_taa);

static const MethodParam params_water_get_wind[] = {
    {"surface", "string", true, "Water surface id or name", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_water_get_wind = {
    "water.get_wind", "water",
    "Return an ocean/lake surface's wind (authored and effective, speed in m/s, direction in degrees)",
    "With inherit_atmosphere the water shader receives the climate's wind (speed floored at 0.1 m/s; a dead-calm climate keeps the authored direction). Rivers have no wind: flow is authored. Direction: 0 = +X, 90 = +Z.",
    "read", "Read", false, "any",
    "water|get|wind|ocean|atmosphere",
    "water.set_wind|world.set_climate",
    nullptr, nullptr, nullptr, nullptr,
    params_water_get_wind, 1,
    true
};
static const MethodRegistration reg_water_get_wind(desc_water_get_wind);

static const MethodParam params_water_set_wind[] = {
    {"surface", "string", true, "Water surface id or name", nullptr, nullptr, "string", false},
    {"direction_degrees", "float", false, "", nullptr, nullptr, "number", false},
    {"inherit_atmosphere", "bool", false, "", nullptr, nullptr, "bool", false},
    {"speed_mps", "float", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_water_set_wind = {
    "water.set_wind", "water",
    "Set an ocean/lake surface's wind (inherit_atmosphere, speed_mps, direction_degrees)",
    "Partial update. Rejects inherit_atmosphere on a river. Pushes the GPU material like a panel edit.",
    "write", "SceneWrite", false, "any",
    "water|set|wind|ocean|atmosphere",
    "water.get_wind",
    nullptr, nullptr, nullptr, nullptr,
    params_water_set_wind, 4,
    true
};
static const MethodRegistration reg_water_set_wind(desc_water_set_wind);

static const MethodParam params_world_apply_cloud_preset[] = {
    {"preset", "string", true, "Preset name", nullptr, nullptr, "string", false},
};
static const MethodDescriptor desc_world_apply_cloud_preset = {
    "world.apply_cloud_preset", "world",
    "Replace cloud formations with a named preset (keeps common material and quality)",
    "Names are listed by world.get_clouds presets, including towering_cumulus and storm. These two presets use three linked base/tower/anvil regions with local optical modifiers. The preset replaces layer modifiers and angles but preserves the common material and quality.",
    "write", "SceneWrite", false, "any",
    "world|apply|cloud|preset|environment|sky|clouds",
    "world.get_clouds|world.set_clouds",
    nullptr, nullptr, nullptr, nullptr,
    params_world_apply_cloud_preset, 1,
    true
};
static const MethodRegistration reg_world_apply_cloud_preset(desc_world_apply_cloud_preset);

static const MethodDescriptor desc_world_atmosphere_stats = {
    "world.atmosphere_stats", "world",
    "Per Vulkan device (render / viewport): LUT ready, aerial froxel available/active and its rebuild count",
    "froxel_dispatches counts froxel rebuilds recorded into frame command buffers. It must climb when the camera moves or the medium changes and stay FLAT while nothing changes -- a counter that climbs on a still camera means a rebuild every frame. froxel_active=false with froxel_available=true means the world wants no aerial/fog (both off) or the view is orthographic. Two rows even when both roles are one object.",
    "read", "Read", false, "AtmosphereStatsInfo",
    "world|atmosphere|stats|environment|aerial|fog|diagnostics",
    "world.get_aerial|world.set_aerial|render.probe",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_world_atmosphere_stats(desc_world_atmosphere_stats);

static const MethodDescriptor desc_world_cloud_stats = {
    "world.cloud_stats", "world",
    "Per-backend cloud resource counters (textures built, noise/weather generations, sample dispatches) and the live lightning events with their lit-base flash lights",
    "Lazy by design: with every layer off, noise_ready/weather_ready stay false and nothing is generated. weather_generations must stay flat while only the wind/time moves (drift moves the lookup, not the map); it climbs only on seed/extent/cluster-size changes. `renderer` names what draws the picture (legacy_volume until Faz 3b). Each Vulkan backend row carries `lightning`: 4 lanes as the shaders receive them now (active, pulse_radiance, start/end, growth, ground_strike, kind (ground|cloud|upward|cloud_vertical: in a storm column, between its charge regions -- up to the anvil or down to the base), glow_radius_m, flash_position/flash_radius_m/flash_radiance = the cloud-base disc that lights ground and rain; radius 0 during the stepped leader; channel_brightness; segments = the CPU-built channel network [[a],[b],weight 1=main,leader progress] that the bolt, the in-cloud light and the lit base all read). Pulse is averaged over the atmosphere frame exposure shutter_s (world.get_clouds top level). Time-driven: poll to catch a flash. Top-level `storms`: the live storm cells at the current cloud time (position, radius, life 0..1, phase growing|mature|dissipating, coverage, tower, convective/stratiform rain, lightning weight, manual, manual_index, age_s) -- exactly the GPU cell map's input. Each lightning lane also carries `strike`: where a ground strike attached by the rolling-sphere rule -- {kind terrain|mesh|scatter, object, position, striking_distance_m (45-140 m per event), contact_height_m, candidates}; null = not a ground strike, lightning.attach_to_scene off, or nothing under it (the bolt then ends at lightning.ground_altitude_m). geometry_revision 3. backends[].volumes: generator_ready, requested, requested_slots, atlas_slots (0 = placeholder: volumes off or the budget did not fit), atlas_bytes, live_slots, repaints_last_update / repaints_total (a slot is repainted only when its quantized shape inputs change), allocations, boxes[] {atlas_slot, cell_id, min (x, bottom ALTITUDE, z), size, tower, radius_m, life}. backends[].near_state_dispatches: how many times the near-camera drop state (rate, form mix, cloud shadow at the camera) was evaluated on the GPU -- once per cloud update / camera move, never per pixel; it stays flat with near drops off or no precipitation (docs/dev/ATMOSPHERE_NEAR_PRECIP.md).",
    "read", "Read", false, "any",
    "world|cloud|stats|clouds|measure|diagnostics|atmosphere",
    "world.sample_clouds|world.get_clouds",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_world_cloud_stats(desc_world_cloud_stats);

static const MethodDescriptor desc_world_ensure_sun_light = {
    "world.ensure_sun_light", "world",
    "Add a 'Sun' directional light aligned with the world sun if the scene has no directional light",
    "The Physical Sky sun reaches surfaces ONLY through a directional scene light, in both Vulkan backends. A hidden directional counts as present. created=false, name='' when one already exists. Undoable. Sun sync then keeps the light and the sky sun aligned.",
    "write", "SceneWrite", false, "any",
    "world|ensure|sun|light|environment|sky",
    "world.set_mode|lights.list|world.set_sun_elevation",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_world_ensure_sun_light(desc_world_ensure_sun_light);

static const MethodDescriptor desc_world_get = {
    "world.get", "world",
    "Return world mode, background colour, sun angles and atmosphere settings",
    nullptr,
    "read", "Read", false, "WorldState",
    "world|get|environment|sky",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_world_get(desc_world_get);

static const MethodDescriptor desc_world_get_aerial = {
    "world.get_aerial", "world",
    "Return aerial perspective + height fog settings (air toggle, fog density/height/falloff/distance/albedo/anisotropy)",
    "One medium, integrated into the aerial froxel by both Vulkan backends (docs/dev/ATMOSPHERE_SYSTEM.md Faz 1b). The air haze has no strength or distance knob: its amount is the atmosphere's (world.set_atmosphere air/dust density, world.set_climate humidity). Fog density profile: sigma(y) = fog_density * exp(-fog_falloff * max(y - fog_height, 0)) in 1/m, scene Y in metres, only within fog_distance of the camera.",
    "read", "Read", false, "WorldAerialInfo",
    "world|get|aerial|environment|atmosphere|fog|haze",
    "world.set_aerial|world.atmosphere_stats|world.get_atmosphere|world.get_climate",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_world_get_aerial(desc_world_get_aerial);

static const MethodDescriptor desc_world_get_atmosphere = {
    "world.get_atmosphere", "world",
    "Return the physical atmosphere the sky LUT is baked from",
    "Separate from world.get on purpose: world.get is the SUN plus the two intensities, this is the MEDIUM. Every field here feeds makeAtmosphereLUTParamsGPU, so every one of them dirties the transmittance/SkyView LUT when it changes.",
    "read", "Read", false, "WorldAtmosphereInfo",
    "world|get|atmosphere|environment|sky|nishita",
    "world.set_atmosphere|world.get",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_world_get_atmosphere(desc_world_get_atmosphere);

static const MethodDescriptor desc_world_get_climate = {
    "world.get_climate", "world",
    "Return the world climate: surface temperature (K), lapse rate, humidity, pressure and wind",
    "The climate is the single owner of ambient temperature, humidity, pressure and wind (docs/dev/ATMOSPHERE_SYSTEM.md). Renderers read a packet mirrored from it. applied_mie_humidity_scale and applied_temperature_c are read back from that RENDER PACKET, not from the climate: if they disagree with surface_relative_humidity / surface_temperature_k the mirror stopped syncing. applied_mie_humidity_scale is what the sky LUT multiplies aerosol (Mie) extinction by, (1-RH)^-0.5 with RH capped at 0.95; 1.0 = dry aerosol.",
    "read", "Read", false, "WorldClimateInfo",
    "world|get|climate|environment|atmosphere|temperature|humidity|wind",
    "world.set_climate|world.sample_climate|world.get_atmosphere",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_world_get_climate(desc_world_get_climate);

static const MethodDescriptor desc_world_get_clouds = {
    "world.get_clouds", "world",
    "Return the cloud authority (layers, cirrus, weather map, quality) plus drift, time and preset names",
    "Schema = atmosphere::cloudsToJson (docs/dev/ATMOSPHERE_CLOUDS.md). Physical units: base_altitude_m / thickness_m (m, above sea level), extinction_per_m (1/m; cumulus ~0.05 -> a 1 km column is opaque), droplet_diameter_um (5..50, drives the phase), coverage 0..1 (fraction of sky), type 0 stratus .. 0.5 cumulus .. 1 cumulonimbus. Read-only extras: time_seconds, wind_offset_m (drift from the CLIMATE wind -- wind is not a cloud field), revision, any_enabled, presets. The legacy nishita.cloud_* fields are a packet derived from this and are not writable.",
    "read", "Read", false, "any",
    "world|get|clouds|environment|sky|atmosphere|weather",
    "world.set_clouds|world.apply_cloud_preset|world.sample_clouds|world.cloud_stats|world.set_climate",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_world_get_clouds(desc_world_get_clouds);

static const MethodDescriptor desc_world_get_thermal = {
    "world.get_thermal", "world",
    "Return the ambient thermal condition every uncoupled substance relaxes toward",
    "Distinct from world.get: that is the render sky, this is WorldThermalState -- the room temperature (ambient_kelvin), the Kelvin-per-normalized-unit calibration a substance's MSF temperature is read against (kelvin_per_unit), the passive-cooling multiplier (convection_coefficient) and the pyrolysis rate scale (oxygen_availability). Formerly no scripting surface existed for any of this -- see docs/dev/SIMULATION_NODE_OBJECT_MODEL.md section 7 item 1. ATMOSPHERE (Faz 2): with inherit_atmosphere the room is the world climate's temperature at the scene origin -- read effective_ambient_kelvin / ambient_source ('atmosphere'|'local'), NOT ambient_kelvin, which then only holds the kept local value. reference_kelvin is the calibration zero (normalized 0 == this many Kelvin), deliberately separate from the ambient so a keyed climate cannot re-interpret stored temperatures. drying_scale is (1 - RH) when inheriting, else 1.",
    "read", "Read", false, "WorldThermalInfo",
    "world|get|thermal|simulation|ambient|msf",
    "world.set_thermal|sim_graph.list",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_world_get_thermal(desc_world_get_thermal);

static const MethodDescriptor desc_world_get_weather = {
    "world.get_weather", "world",
    "Return the weather derived from the climate: cloud base (LCL), genus, coverage, depth, freezing level, precipitation mm/h, snow, lightning rate",
    "Read-only (docs/dev/ATMOSPHERE_WEATHER.md §2). Inputs: world.set_climate (surface_temperature_k, surface_relative_humidity, lapse_rate_k_per_m, instability 0..1, surface_pressure_pa) and world.set_clouds {derive_from_climate}. Sea-level pressure acts as the synoptic system: synoptic_lift = +1 at ~983 hPa (low: more cover, deeper convection, more storm cells, broad stratiform rain) .. -1 at ~1038 hPa (high: cover x0.3, tops capped ~1.5 km above the base, storms suppressed, rain x0.2); 0 at 1013 hPa. While derive_from_climate is true, cloud layer 0 base/thickness/type/coverage follow these values; a cloud preset turns it off.",
    "read", "Read", false, "any",
    "world|get|weather|environment|sky|clouds|atmosphere|climate",
    "world.set_climate|world.get_clouds|world.set_clouds",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_world_get_weather(desc_world_get_weather);

static const MethodDescriptor desc_world_local_weather_stats = {
    "world.local_weather_stats", "world",
    "Published local weather: fog map placement, revision, drivers and coverage, terrain field, fog texels on each GPU",
    "fog_map.drivers are the scene-wide inputs (night, burn_off, calm, humidity, layer_cover, cloud_base_y); max_extinction_per_m (= the fog layer's majorant), band_y (scene y range the fog layer occupies) and fogged_fraction say whether any fog exists. backends[].fog_revision_on_gpu behind fog_map.revision = that device has not received the map yet (it rides the next cloud upload); cloud_rendering false = the device draws no cloud field at all. Settings: world.set_clouds {local_weather:{terrain_suitability, fog_enabled, fog_strength}}. fog_map.source = weather|authored; with authored (local_weather.fog_manual) fog_map.authored holds the values used and fog_map.drivers are NOT the map's input.",
    "read", "Read", false, "any",
    "world|local|weather|stats|atmosphere|fog|measure|verify",
    "world.sample_weather_local|world.set_clouds",
    nullptr, nullptr, nullptr, nullptr,
    nullptr, 0,
    true
};
static const MethodRegistration reg_world_local_weather_stats(desc_world_local_weather_stats);

static const MethodParam params_world_sample_climate[] = {
    {"position", "vec3", true, "Scene position [x, y, z] in metres.", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_world_sample_climate = {
    "world.sample_climate", "world",
    "Sample the climate at a scene position: temperature, humidity, pressure, air density, wind",
    "ISA model: temperature falls by the lapse rate up to the 11 km tropopause and is constant above; pressure follows the barometric formula; air density = p / (287.05 * T). altitude_m = position.y + the sky's altitude offset (world.get_atmosphere altitude), scene units are metres. Humidity and wind do not vary with altitude yet. Pure read, does not dirty anything. This is the entry point physics systems will read ambient conditions through.",
    "read", "Read", false, "ClimateSampleInfo",
    "world|sample|climate|environment|atmosphere|physics",
    "world.get_climate|world.set_climate",
    nullptr, nullptr, nullptr, nullptr,
    params_world_sample_climate, 1,
    true
};
static const MethodRegistration reg_world_sample_climate(desc_world_sample_climate);

static const MethodParam params_world_sample_clouds[] = {
    {"backend", "string", false, "", nullptr, nullptr, "string", false},
    {"mode", "string", false, "", nullptr, nullptr, "string", false},
    {"points", "any", false, "", nullptr, nullptr, nullptr, false},
    {"segments", "any", false, "", nullptr, nullptr, nullptr, false},
    {"steps", "int", false, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_world_sample_clouds = {
    "world.sample_clouds", "world",
    "Measure the cloud field on the GPU: density (1/m), precipitation (mm/h / form / near-camera drop state) at points, or transmittance along segments",
    "Runs the SAME cloudDensity() the renderers use (shaders/cloud_common.glsl) -- no CPU mirror. mode density|base_density need points [[x,y,z],...] in scene metres; transmittance needs segments [[[ax,ay,az],[bx,by,bz]],...] and integrates with `steps` midpoint samples. mode precipitation returns the local rain/snow rate (mm/h, cloudPrecipAt: layer 0 weather-map B channel under cloud, slanted by wind, virga cut) at points. mode precipitation_form returns the dominant precipitation FORM per point as an id plus `forms` names (none|rain|drizzle|snow|sleet|graupel|hail|freezing_rain|ice_pellets): it follows the column through the climate temperature profile (snow above the freezing level, a sleet band, rain below; freezing rain / ice pellets under an inversion; graupel/hail in storm-cell updrafts; drizzle from shallow stratiform cloud) -- docs/dev/ATMOSPHERE_PRECIP_TYPES.md. backend render|viewport picks the device (both must agree: same shader, same packet). Works with clouds off (measures 0). mode volume_sdf returns the storm cell VOLUME signed distance at points (m, negative inside the cloud surface; 1e6 outside every volume box or with volumes off) -- docs/dev/ATMOSPHERE_CLOUD_VOLUMES.md; compare it with the generator's shape, density only says how much cloud the marcher sees. mode near_precip returns per point the state the near-camera drops are DRAWN from (shaders/near_precip.glsl, the same function the RT callable and RayFusion cloud_scene call; docs/dev/ATMOSPHERE_NEAR_PRECIP.md): points[] {rate_mm_h, dominant_form, forms [{form, share, number_density_per_m3, drawn}] (the two largest shares; the second is drawn above 5%), number_density_per_m3 (drawn total), streak_length_m (= |fall + surface wind| x shutter_s), fall_speed_mps, radius_m, near_range_m = curtain_start_m (camera rays' curtain march starts there; 0 = near drops off)} plus top-level shutter_s. Sample at the camera position to see why drops are (not) there: no rate at the camera = no drops, by design (rain comes from the atmosphere only; the old manual weather overlay is gone).",
    "read", "Read", false, "any",
    "world|sample|clouds|measure|verify|atmosphere",
    "world.cloud_stats|world.get_clouds",
    nullptr, nullptr, nullptr, nullptr,
    params_world_sample_clouds, 5,
    true
};
static const MethodRegistration reg_world_sample_clouds(desc_world_sample_clouds);

static const MethodParam params_world_sample_weather_local[] = {
    {"points", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_world_sample_weather_local = {
    "world.sample_weather_local", "world",
    "Local weather at points: storm-birth suitability, recent rain, rain now and the local fog drawn there",
    "docs/dev/ATMOSPHERE_LOCAL_WINDS_FOG.md §2-4. points [[x,y,z],...] in scene metres. suitability = odds an automatic storm cell is born here (terms: orographic = wind pushed up the slope, lee, ridge above the ~1.5 km local mean, heating = sun-facing slope); 1 everywhere without a terrain. recent_rain = exponentially weighted cell rain of the last hour (8 samples, 450 s apart), rain_now = cell rain potential now -- cells only, the GPU weather map's stratiform rain is not included. fog = the ENVELOPE of the published fog map: radiation fog (night, calm, humid, clear sky, pooling in hollows up to radiation_top_y) and mist over recently rained-on ground (mist_per_m at mist_ground_y, thinning upward over 250 m). The cloud march draws the fog as layer slot 4 and shapes it with the cloud noise (banks, undulating lid, wisps), always <= this envelope: measure the drawn density with world.sample_clouds mode density. extinction_per_m is the envelope at the point's own y. Time is quantized to 10 s (time_quantum_s), like the map. air_temperature_c is the canonical climate at scene y plus altitude offset; frozen_surface_share = 1-smoothstep(0,2,air_temperature_c), a thermal suitability signal, not stored coverage/mass. Available identically in Python and IPC.",
    "read", "Read", false, "any",
    "world|sample|weather|local|atmosphere|fog|measure|verify",
    "world.local_weather_stats|world.cloud_stats|world.set_clouds",
    nullptr, nullptr, nullptr, nullptr,
    params_world_sample_weather_local, 1,
    true
};
static const MethodRegistration reg_world_sample_weather_local(desc_world_sample_weather_local);

static const MethodParam params_world_set_aerial[] = {
    {"aerial_perspective", "bool", false, "Air scattering between the camera and surfaces on/off.", "true", nullptr, "bool", false},
    {"fog_enabled", "bool", false, "Height fog on/off.", "false", nullptr, "bool", false},
    {"fog_density", "float", false, "Fog extinction per METRE at and below fog_height (0.0001 light, 0.001 dense over km views). >= 0.", "0.0", nullptr, "number", false},
    {"fog_height", "float", false, "Top of the uniform fog layer, scene Y in metres.", "0.0", nullptr, "number", false},
    {"fog_falloff", "float", false, "Exponential thinning above fog_height, per metre. >= 0.", "0.0", nullptr, "number", false},
    {"fog_distance", "float", false, "Fog only exists within this many metres of the camera; sky pixels are fogged out to here. > 0.", "0.0", nullptr, "number", false},
    {"fog_albedo", "vec3", false, "Single-scattering albedo [r, g, b], each 0..1.", nullptr, nullptr, "vec3", false},
    {"fog_anisotropy", "float", false, "Henyey-Greenstein g of the fog droplets, within (-0.95, 0.95); higher = brighter around the sun.", "0.0", nullptr, "number", false},
};
static const MethodDescriptor desc_world_set_aerial = {
    "world.set_aerial", "world",
    "Set aerial perspective toggle and height fog (density 1/m, height m, falloff 1/m, distance m, albedo, anisotropy)",
    "Every field optional. Out-of-range values are REJECTED, not clamped. The retired keys aerial_density, aerial_min_distance, aerial_max_distance, fog_color and fog_sun_scatter are rejected with an error: the artistic haze ramp is gone and the fog is now a lit medium. With the Nishita sky the fog is lit by the sun (transmittance LUT, Henyey-Greenstein fog_anisotropy) and the sky; in other world modes fog_albedo is used as the fog radiance. Does not dirty the sky LUT; it rebuilds the froxel (verify with world.atmosphere_stats froxel_dispatches).",
    "write", "SceneWrite", false, "any",
    "world|set|aerial|environment|atmosphere|fog|haze",
    "world.get_aerial|world.atmosphere_stats",
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_aerial, 8,
    true
};
static const MethodRegistration reg_world_set_aerial(desc_world_set_aerial);

static const MethodParam params_world_set_atmosphere[] = {
    {"air_density", "any", false, "Rayleigh scattering multiplier (Blender 'Air'). 1 = Earth. Must be >= 0.", nullptr, nullptr, nullptr, false},
    {"dust_density", "any", false, "Mie/aerosol scattering multiplier (Blender 'Dust'). Must be >= 0.", nullptr, nullptr, nullptr, false},
    {"ozone_density", "any", false, "Ozone column multiplier; drives blue-hour saturation. Must be >= 0.", nullptr, nullptr, nullptr, false},
    {"ozone_absorption_scale", "any", false, "Scales the ozone absorption coefficients on top of ozone_density. Must be >= 0.", nullptr, nullptr, nullptr, false},
    {"altitude", "any", false, "Viewer height above sea level in METRES; the SkyView LUT is baked from this camera altitude.", nullptr, nullptr, nullptr, false},
    {"mie_anisotropy", "any", false, "Henyey-Greenstein g for the Mie phase function; forward scattering as it approaches 1. Must be within (-1, 1).", nullptr, nullptr, nullptr, false},
    {"planet_radius", "any", false, "Ground sphere radius in METRES (Earth = 6360000). Must be >= 1000.", nullptr, nullptr, nullptr, false},
    {"atmosphere_height", "any", false, "Atmosphere shell thickness above the ground in METRES (Earth = 60000). Must be >= 1000.", nullptr, nullptr, nullptr, false},
    {"rayleigh_scattering", "vec3", false, "Per-channel Rayleigh scattering coefficients as [r, g, b], in 1/metre.", nullptr, nullptr, "vec3", false},
    {"mie_scattering", "vec3", false, "Per-channel Mie scattering coefficients as [r, g, b], in 1/metre.", nullptr, nullptr, "vec3", false},
    {"rayleigh_density", "any", false, "Rayleigh SCALE HEIGHT in metres (Earth = 8000). The name says density, the unit is a height. Must be >= 1.", nullptr, nullptr, nullptr, false},
    {"mie_density", "any", false, "Mie SCALE HEIGHT in metres (Earth = 1200). Same naming trap as rayleigh_density. Must be >= 1.", nullptr, nullptr, nullptr, false},
    {"literal", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_world_set_atmosphere = {
    "world.set_atmosphere", "world",
    "Set the physical atmosphere parameters of the Nishita sky",
    "Every field optional: omit a key to leave it unchanged. Out-of-range values are REJECTED, not clamped, because a silently clamped planet radius or scale height reads as 'the sky looks odd' rather than as an error. Any changed field marks the atmosphere LUT dirty; the runtime rebuilds it on the GPU compute path (throttled to about 15 Hz while a value is being dragged) and falls back to a CPU bake only when that pipeline is missing. UNITS ARE ABSOLUTE: planet_radius/atmosphere_height/altitude are METRES, rayleigh_density and mie_density are SCALE HEIGHTS in metres (NOT densities, despite the field names). humidity and temperature are NOT accepted here any more: they are climate state, set them with world.set_climate (temperature in KELVIN); passing the old keys is an error, not a silent no-op.",
    "write", "SceneWrite", false, "any",
    "world|set|atmosphere|environment|sky|nishita|scattering",
    "world.get_atmosphere|world.set_atmosphere_intensity|world.set_sun_elevation",
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_atmosphere, 13,
    true
};
static const MethodRegistration reg_world_set_atmosphere(desc_world_set_atmosphere);

static const MethodParam params_world_set_atmosphere_intensity[] = {
    {"atmosphere_intensity", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_world_set_atmosphere_intensity = {
    "world.set_atmosphere_intensity", "world",
    "Set the strength of atmospheric scattering in the physical sky",
    nullptr,
    "write", "SceneWrite", false, "any",
    "world|set|atmosphere|intensity|environment|sky|haze|fog",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_atmosphere_intensity, 1,
    true
};
static const MethodRegistration reg_world_set_atmosphere_intensity(desc_world_set_atmosphere_intensity);

static const MethodParam params_world_set_background_color[] = {
    {"background_color", "vec3", true, "", nullptr, nullptr, "vec3", false},
};
static const MethodDescriptor desc_world_set_background_color = {
    "world.set_background_color", "world",
    "Set the flat background colour used in solid world mode",
    nullptr,
    "write", "SceneWrite", false, "any",
    "world|set|background|color|environment|sky|colour",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_background_color, 1,
    true
};
static const MethodRegistration reg_world_set_background_color(desc_world_set_background_color);

static const MethodParam params_world_set_climate[] = {
    {"surface_temperature_k", "any", false, "Surface air temperature in KELVIN (15 C = 288.15). Must be within 150..400.", nullptr, nullptr, nullptr, false},
    {"lapse_rate_k_per_m", "any", false, "Temperature drop per METRE of altitude (ISA = 0.0065). Negative = inversion. Must be within -0.02..0.02 and must not cool the air below 100 K by 11 km.", nullptr, nullptr, nullptr, false},
    {"surface_relative_humidity", "any", false, "Relative humidity 0..1.", nullptr, nullptr, nullptr, false},
    {"surface_pressure_pa", "any", false, "Surface pressure in PASCAL (sea level 101325). Must be within 30000..120000.", nullptr, nullptr, nullptr, false},
    {"wind_direction", "vec3", false, "Direction the wind blows TOWARD as [x, y, z]; projected onto the horizontal plane and normalized. Must have an x/z component.", nullptr, nullptr, "vec3", false},
    {"wind_speed_mps", "any", false, "Surface wind speed in m/s, 0..150.", nullptr, nullptr, nullptr, false},
    {"instability", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_world_set_climate = {
    "world.set_climate", "world",
    "Set the world climate (temperature in KELVIN, humidity 0..1, pressure Pa, wind m/s)",
    "Every field optional; omit a key to leave it unchanged. Out-of-range values are REJECTED, not clamped. Replaces the old world.set_atmosphere humidity/temperature (which was CELSIUS). Humidity and temperature feed the sky LUT (humidity grows aerosol haze, temperature scales both scale heights), so changing either dirties the LUT; wind feeds the weather shaders. Verify with world.get_climate applied_* fields, which read the render packet.",
    "write", "SceneWrite", false, "any",
    "world|set|climate|environment|atmosphere|temperature|humidity|wind",
    "world.get_climate|world.sample_climate",
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_climate, 7,
    true
};
static const MethodRegistration reg_world_set_climate(desc_world_set_climate);

static const MethodParam params_world_set_clouds[] = {
    {"layers", "any", false, "", nullptr, nullptr, nullptr, false},
};
static const MethodDescriptor desc_world_set_clouds = {
    "world.set_clouds", "world",
    "Patch cloud layers (formation roles/groups and optical modifiers), cirrus, weather, quality and common material",
    "Partial objects merge; layers merge per element. Layer fields include base_raggedness (0..1: flat base -> hanging lobes + fractus), rotation_degrees (-360..360), formation_role (integer 0 generic, 1 storm base, 2 tower, 3 anvil), formation_group (integer 0 independent, 1..3 linked), use_custom_material and material. Common material and local material share density_multiplier, scattering_coefficient/color, absorption_coefficient, override_anisotropy/anisotropy, emission_color/strength. Enabled local optics multiply density/scattering/colour, add absorption/emission, and optionally override phase. precipitation {rate_mm_h, form auto|rain|drizzle|snow|sleet|graupel|hail|freezing_rain|ice_pellets (auto = from the climate temperature profile per point), ground_fraction; read-only derived: air_temperature_c (sea level), lapse_rate_k_per_m, snow (frozen at the scene ground)}; a legacy snow:true without form reads as form snow. storms (docs/dev/ATMOSPHERE_STORMS.md): {enabled, derive_from_climate, center_m, extent_m, max_cells 0..16, cell_radius_m, lifetime_s, intensity, stratiform_rain, turrets 0..1 (updraft towers vs one uniform column), rotation -1..1 (mesocyclone, + = counter-clockwise from above), column (bool, default true: each cell is its own cloud from the lowest layer base to column_top_m + 800 m overshoot, with anvil, wall cloud and mammatus; the layers step aside inside cells -- docs/dev/ATMOSPHERE_CELL_CLOUDS.md), column_top_m 2000..20000 (tropopause / anvil level), anvil, wall_cloud, mammatus 0..1, cells:[{position_m, radius_m, intensity, birth_s, lifetime_s (0 = always mature)}] <= 8}; cells replace wholesale; storms.freeze_automatic:true is an ACTION applied after the rest of the patch: the automatic cells alive now become authored cells (same birth, position, radius, peak, life; up to 8) and the automatic lanes stop (max_cells 0, derive_from_climate false); lightning only from mature cells, rain only under cells plus the stratiform share. lightning.upward_fraction (0..1): share of ground strikes that are upward lightning (leader from the ground, branches open toward the cloud). Legacy lightning.center_m/extent_m are read into storms. quality.realtime_interleave (1..4): RayFusion marches 1 of N x N cloud pixels per frame into a full-resolution history. Invalid values or overlapping enabled layers are rejected without changing state. Read-only keys from world.get_clouds are ignored for round-trips. lightning.attach_to_scene (default true): ground strikes end on the scene surface the leader reaches first (terrain, meshes, scattered trees); lightning.ground_altitude_m is then only the fallback where nothing lies under the strike. volumes {enabled, slots 1..16, voxel_m 20..400, skin_m 5..500, min_tower 0..1} (docs/dev/ATMOSPHERE_CLOUD_VOLUMES.md): developed storm cells (tower >= min_tower) become GPU-generated signed-distance volumes in the storm column's span (needs storms.enabled + storms.column); inside a volume box the volume replaces the column shell, other cells keep the shell. world.get_clouds also reports read-only column_levels {lcl_m, freezing_m, tropopause_m, valid}. precipitation.near_enabled / precipitation.near_range_m (2..60 m) switch and size the near-camera drop field (the same precipitation as the shafts, drawn as streaks/flakes; docs/dev/ATMOSPHERE_NEAR_PRECIP.md); top-level shutter_s (0..0.5 s) is the ONE frame exposure of the atmosphere: rain streak length = speed x shutter_s and the lightning pulse is averaged over it (formerly lightning.shutter_s, still read from old files). local_weather.fog_manual (bool) + valley_fog, valley_fog_lift, post_rain_mist (0..1): AUTHORED local fog -- e.g. a morning valley fog with no rain: replaces the weather drivers (night x calm x humid x clear sky -> valley_fog; sunrise burn-off -> valley_fog_lift; recent rain -> post_rain_mist); pooling in hollows, depth, shape and light stay the terrain's and the march's. Off (default) = the fog follows the weather. Keyable (lerped).",
    "write", "SceneWrite", false, "any",
    "world|set|clouds|environment|sky|atmosphere",
    "world.get_clouds|world.apply_cloud_preset",
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_clouds, 1,
    true
};
static const MethodRegistration reg_world_set_clouds(desc_world_set_clouds);

static const MethodParam params_world_set_mode[] = {
    {"mode", "string", true, "Background model", nullptr, "solid|hdri|nishita", "string", false},
};
static const MethodDescriptor desc_world_set_mode = {
    "world.set_mode", "world",
    "Switch the world background between flat colour, HDRI and physical sky",
    "Switching INTO nishita calls world.ensure_sun_light: the sky sun never lights surfaces by itself (Vulkan RT and RayFusion alike), so a scene without a directional light gets an undoable 'Sun' directional aligned with the world sun. Only on the switch -- a Sun deleted afterwards stays deleted.",
    "write", "SceneWrite", false, "any",
    "world|set|mode|environment|sky|background|hdri",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_mode, 1,
    true
};
static const MethodRegistration reg_world_set_mode(desc_world_set_mode);

static const MethodParam params_world_set_sun_azimuth[] = {
    {"sun_azimuth", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_world_set_sun_azimuth = {
    "world.set_sun_azimuth", "world",
    "Set the sun compass angle of the physical sky",
    nullptr,
    "write", "SceneWrite", false, "any",
    "world|set|sun|azimuth|environment|sky|direction",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_sun_azimuth, 1,
    true
};
static const MethodRegistration reg_world_set_sun_azimuth(desc_world_set_sun_azimuth);

static const MethodParam params_world_set_sun_elevation[] = {
    {"sun_elevation", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_world_set_sun_elevation = {
    "world.set_sun_elevation", "world",
    "Set the sun elevation angle of the physical sky",
    nullptr,
    "write", "SceneWrite", false, "any",
    "world|set|sun|elevation|environment|sky|time-of-day",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_sun_elevation, 1,
    true
};
static const MethodRegistration reg_world_set_sun_elevation(desc_world_set_sun_elevation);

static const MethodParam params_world_set_sun_intensity[] = {
    {"sun_intensity", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_world_set_sun_intensity = {
    "world.set_sun_intensity", "world",
    "Set the sun intensity of the physical sky",
    nullptr,
    "write", "SceneWrite", false, "any",
    "world|set|sun|intensity|environment|sky|brightness",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_sun_intensity, 1,
    true
};
static const MethodRegistration reg_world_set_sun_intensity(desc_world_set_sun_intensity);

static const MethodParam params_world_set_sun_size[] = {
    {"sun_size", "float", true, "", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_world_set_sun_size = {
    "world.set_sun_size", "world",
    "Set the sun's angular size; larger values give softer shadows",
    nullptr,
    "write", "SceneWrite", false, "any",
    "world|set|sun|size|environment|sky|shadow|softness",
    nullptr,
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_sun_size, 1,
    true
};
static const MethodRegistration reg_world_set_sun_size(desc_world_set_sun_size);

static const MethodParam params_world_set_thermal[] = {
    {"ambient_kelvin", "float", false, "Room temperature everything relaxes toward, in Kelvin. Must be positive.", nullptr, nullptr, "number", false},
    {"kelvin_per_unit", "float", false, "Kelvin per normalized solver unit -- the calibration MSF temperature reads through. Must be positive.", nullptr, nullptr, "number", false},
    {"convection_coefficient", "float", false, "Scales every substance's passive cooling toward ambient: 1 = authored, higher = draughty, 0 = a perfect thermos.", nullptr, nullptr, "number", false},
    {"oxygen_availability", "float", false, "0..1, scales pyrolysis burn rate; 0 smothers combustion entirely. Clamped, not rejected, if out of range.", nullptr, nullptr, "number", false},
    {"inherit_atmosphere", "bool", false, "true: the ambient follows world.set_climate (default false = the local ambient_kelvin). Turning it on moves the room from 293 K to the climate temperature.", nullptr, nullptr, "bool", false},
    {"reference_kelvin", "float", false, "Calibration zero: normalized temperature 0 == this many Kelvin. Must be positive. Changing it re-interprets every stored normalized temperature -- a calibration edit, like kelvin_per_unit.", nullptr, nullptr, "number", false},
};
static const MethodDescriptor desc_world_set_thermal = {
    "world.set_thermal", "world",
    "Set the ambient thermal condition every uncoupled substance relaxes toward",
    "Every field optional: omit a key to leave it unchanged. oxygen_availability is clamped to 0..1 rather than rejected. A domain's own thermal_override_enabled (SimulationGridDomainDesc) still wins over this where it is set -- this call changes only the default a domain has not overridden.",
    "write", "SceneWrite", false, "any",
    "world|set|thermal|simulation|ambient|msf",
    "world.get_thermal",
    nullptr, nullptr, nullptr, nullptr,
    params_world_set_thermal, 6,
    true
};
static const MethodRegistration reg_world_set_thermal(desc_world_set_thermal);

} // namespace
