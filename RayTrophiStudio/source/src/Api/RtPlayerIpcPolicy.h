#pragma once

#include <string>

// One target policy for transport identity, dispatch and discovery
// registration. Expand this list only when the corresponding Player service is
// connected.
namespace rtipc_product {
#ifdef RT_PLAYER
inline constexpr bool isPlayer = true;
inline constexpr const char *appName = "RayTrophi Player";
inline constexpr const wchar_t *pipeName = LR"(\\.\pipe\RayTrophiPlayer)";
// POSIX/Android: abstract unix socket name (no leading NUL here; the transport
// adds it). Reach it from the PC with: adb forward tcp:<port>
// localabstract:RayTrophiPlayer
inline constexpr const char *localSocketName = "RayTrophiPlayer";
#else
inline constexpr bool isPlayer = false;
inline constexpr const char *appName = "RayTrophi Studio";
inline constexpr const wchar_t *pipeName = LR"(\\.\pipe\RayTrophiStudio)";
inline constexpr const char *localSocketName = "RayTrophiStudio";
#endif

inline bool supportsMethod(const std::string &method) {
  return !isPlayer || method == "agent.discover" ||
         method == "agent.describe" || method == "agent.list_methods" ||
         method == "agent.search_capabilities" ||
         method == "agent.get_state_summary" || method == "project.open" ||
         method == "project.path" || method == "camera.get" ||
         method == "camera.orbit" || method == "camera.dolly" ||
         method == "camera.get_lens_weather" ||
         method == "camera.set_lens_weather" ||
         method == "camera.reset_lens_weather" ||
         method == "camera.sample_lens_weather" ||
         method == "viewport.capture" || method == "viewport.get_screenshot" ||
         method == "viewport.frame_telemetry" || method == "viewport.status" ||
         // RayFusion probe field + sky bake counters (read-only): the Player
         // builds the same probe field, and a flicker there must be measurable.
         method == "rayfusion.probe_field" ||
         method == "rayfusion.core_status" || method == "rayfusion.scene_as" ||
         method == "rayfusion.raster_controls" || method == "rayfusion.set_raster_controls" ||
         method == "rayfusion.bake_counters" ||
         method == "rayfusion.reflections" || method == "rayfusion.set_reflections" ||
         method == "rayfusion.screen_gi" || method == "rayfusion.set_screen_gi" ||
         // Read-only scene values: the simulation clock moves bodies in the
         // Player, and a test that cannot read the simulated pose cannot
         // verify it (rigid motion is baked into vertices, not transforms).
         method == "scene.list_objects" ||
         method == "scene.get_world_transform" ||
         // Materials: the shared Renderer::updateBackendMaterial path uploads
         // to the Player's single viewport device; game rules and paint change
         // them.
         method == "material.list" || method == "material.get" ||
         method == "material.of_object" || method == "material.set" ||
         // Display surface and frame timing (window, render scale, pacing,
         // FPS).
         method == "player.display" || method == "player.set_display" ||
         method == "player.operator" ||
         // The runtime viewer consumes the shared world dirty flags before
         // rendering.
         method == "world.get" || method == "world.set_mode" ||
         method == "world.spawn" || method == "world.despawn" ||
         method == "world.spawned" || method == "world.plants" ||
         method == "world.record_change" || method == "world.changes" ||
         method == "world.time.get" || method == "world.time.set" ||
         method == "world.night.get" || method == "world.night.set" ||
         method == "world.light_volume.get" || method == "world.light_volume.set" ||
         method == "inventory.get" || method == "inventory.status" ||
         method == "inventory.add" || method == "inventory.remove" ||
         method == "inventory.transfer" || method == "inventory.configure" ||
         method == "inventory.pickup" || method == "inventory.drop" ||
         method == "inventory.load_definitions" ||
         method == "fauna.species" || method == "fauna.get" ||
         method == "fauna.status" || method == "fauna.sample" ||
         method == "fauna.set" || method == "fauna.disturb" ||
         method == "fauna.behavior.probe" ||
         method == "fauna.birds.get" || method == "fauna.birds.set" ||
         method == "fauna.birds.status" || method == "fauna.birds.around" ||
         method == "fauna.fish.get" || method == "fauna.fish.set" ||
         method == "fauna.fish.status" || method == "fauna.fish.around" ||
         method == "fauna.animals.get" || method == "fauna.animals.set" ||
         method == "fauna.animals.status" || method == "fauna.animals.around" ||
         method == "fauna.habitat_regions.get" || method == "fauna.habitat_regions.set" ||
         method == "fauna.around" ||
         method == "ecosystem.preview" || method == "ecosystem.why" ||
         method == "world.set_background_color" ||
         method == "world.get_aerial" || method == "world.set_aerial" ||
         method == "world.atmosphere_stats" || method == "world.get_clouds" ||
         method == "world.set_clouds" || method == "world.apply_cloud_preset" ||
         method == "world.cloud_stats" ||
         // One-shot lightning (game rules call it in-process; this is the test
         // door).
         method == "world.trigger_lightning" ||
         // Shared scene grading, consumed by the existing raster post pass.
         method == "post.get" || method == "post.set_exposure" ||
         method == "post.set_gamma" || method == "post.set_saturation" ||
         method == "post.set_color_temperature" ||
         method == "post.set_tone_mapping" ||
         method == "post.set_vignette_enabled" ||
         method == "post.set_vignette_strength" ||
         method == "post.get_exposure" || method == "post.configure_exposure" ||
         method == "post.reset_exposure" ||
         // Per-stage host timings of the shared raster frame (read + reset).
         method == "viewport.frame_timings" ||
         method == "viewport.reset_frame_timings" || method == "perf.list" ||
         method == "perf.gpu_kernel_timings" ||
         method == "perf.set_gpu_kernel_timing" ||
         // RT shadow request/readiness: the shared raster pass falls back to
         // cascades without ray query; a test must reach that path on RT GPUs.
         method == "viewport.rt_shadow" || method == "viewport.set_rt_shadow" ||
         // Depth prepass request/effect: a GPU without ray query depends on it
         // (workshop measured 13.4 ms without, 6.3 ms with).
         method == "water.status" ||
         method == "viewport.raster_path" ||
         method == "viewport.set_raster_path" ||
         method == "viewport.raster_depth_prepass" ||
         method == "viewport.set_raster_depth_prepass" ||
         // Material shader cost profile (measurement only, not saved).
         method == "viewport.shading_profile" ||
         method == "viewport.set_shading_profile" ||
         method == "viewport.hiz_occlusion" ||
         method == "viewport.shadow_cascades" ||
         method == "viewport.set_shadow_cascades" ||
         method == "viewport.reload_shaders" ||
         method == "viewport.set_hiz_occlusion" ||
         method == "streaming.geometry.status" ||
         method == "streaming.geometry.configure" ||
         method == "viewport.streaming_status" ||
         method == "viewport.configure_streaming" ||
         method == "viewport.meshlet_stats" ||
         method == "viewport.gpu_wind" ||
         method == "viewport.set_gpu_wind" ||
         method == "viewport.mega_buffer_stats" ||
         method == "viewport.mega_buffer_upload" ||
         method == "viewport.set_mega_buffer_live" ||
         method == "viewport.mega_buffer_sync_scene" ||
         method == "viewport.texture_streaming_status" ||
         method == "viewport.configure_texture_streaming" ||
         method == "viewport.low_power_compat" ||
         method == "viewport.set_low_power_compat" ||
         // Shading cost levers for on-device A/B (PLAYER_ANDROID_PERF_PLAN):
         // without them every hypothesis on the tablet cost one APK round.
         // Quality sets the BRDF tier, PCF taps and the shadowed-light budget;
         // preview lighting the light model; TAA its resolve. Lights: the
         // Player services g_lights_dirty (RuntimeSceneViewer), so an
         // intensity of 0 really removes a light from the frame.
         // viewport.set_shading stays out: Solid/Matcap are not built here.
         method == "viewport.quality" || method == "viewport.set_quality" ||
         method == "terrain.get_lod" || method == "terrain.set_lod" ||
         method == "scatter.get_lod" || method == "scatter.set_lod" ||
         method == "scatter.get_shadow" || method == "scatter.set_shadow" ||
         method == "scatter.wind_hierarchy" || method == "scatter.wind_probe" ||
         method == "viewport.preview_lighting" ||
         method == "viewport.set_preview_lighting" ||
         method == "viewport.taa" || method == "viewport.set_taa" ||
         method == "viewport.get_presentation_status" ||
         method == "viewport.set_presentation_tier" ||
         method == "viewport.set_skinned_as_policy" ||
         method == "render.motion_stats" || method == "render.set_motion" ||
         method == "render.rt_sampling" || method == "render.set_rt_sampling" ||
         method == "render.gpu_timing_stats" ||
         method == "render.set_gpu_timing" ||
         method == "render.upscale_stats" || method == "render.set_upscale" ||
         // Direct Full RT consumes realtime_denoiser every frame
         // (RuntimeSceneViewer); without these SVGF there was reachable only
         // through the project file and direct_rt_svgf was untestable.
         method == "render.realtime_denoiser_stats" ||
         method == "render.set_realtime_denoiser" ||
         method == "render.restir_gi_stats" ||
         method == "render.set_restir_gi" || method == "lights.list" ||
         method == "lights.get" || method == "lights.set_intensity" ||
         method == "lights.set_cast_shadows" ||
         method == "lights.set_distance_falloff" ||
         method == "lights.set_influence" ||
         method == "viewport.light_relevance" ||
         // Scene audio state (read-only): the Player ticks audio on its game
         // clock.
         method == "audio.status" || method == "audio.list" ||
         method == "audio.source_runtime" || method == "audio.mixer_get" ||
         // Playback actions game rules use (a pop sound, a splash). Manual
         // emitters stay silent until played - same as in Studio.
         method == "audio.play" || method == "audio.play_all" ||
         method == "audio.play_at" || method == "audio.stop" ||
         method == "audio.stop_all" ||
         // GPU wet paint (step 3/4): surfaces, dabs, splat rules, reset,
         // coverage.
         method.rfind("paint.wet_", 0) == 0 ||
         method == "paint.impact" ||
         method == "input.set_body_poses" || method == "input.body_poses" ||
         method == "input.clear_body_poses" || method == "input.body_proxies" ||
         method == "input.body_proxy_config" || method == "perception.status" ||
         method == "perception.set_streams" || method == "game.session" ||
         method == "game.rules" || method == "game.modules" ||
         method == "game.set_module_enabled" ||
         method == "game.player_camera" || method == "game.camera_shake" ||
         method == "game.post_event" || method == "game.input_inject" ||
         method == "game.input_map" || method == "game.identity" ||
         method == "game.blackboard" || method == "game.components" ||
         method == "game.rules_v2" || method == "game.effects" ||
         method == "game.surface_query" || method == "game.runtime_tier" ||
         method == "game.navigation" || method == "game.npc" ||
         method == "game.rl" || method == "game.script" ||
         method == "prefab.linked" ||
         // Domain scheduler & probe (G1a/G2): the Player is where sleep/wake
         // and probes must be tested; tuning on a device is the use case
         // (authored values are not persisted by the Player).
         method == "sim.runtime_status" || method == "sim.runtime_config" ||
         method == "sim.domain_policy" || method == "sim.domain_wake" ||
         method == "sim.domain_sleep" || method == "sim.probe" ||
         method == "sim.domain_commit_outcome" ||
         method == "sim.domain_snapshot" || method == "game.trace" ||
         method == "scene.load" || method == "game.save_progress" ||
         method == "game.load_progress" || method == "game.list_progress" ||
         method == "game.delete_progress" || method == "observe.spatial" ||
         method == "observe.check_invariants" || method == "observe.snapshot" ||
         method == "agent.get_diagnostics" || method == "hud.status" ||
         method == "hud.configure" || method == "hud.menu" ||
         method == "hud.set_widget" || method == "hud.remove_widget" ||
         method == "hud.clear" || method == "hud.toast" ||
         method == "hud.animate" || method == "hud.briefing" ||
         method == "anim.set_external_pose" ||
         method == "anim.external_poses" ||
         method == "anim.clear_external_pose" || method == "anim.characters" ||
         method == "anim.character" || method == "rig.list_bones" ||
         // Existing Studio playback services; authoring/import remains in
         // Studio.
         method == "anim.clips" || method == "anim.play" ||
         method == "anim.stop" || method == "anim.status" ||
         method == "anim.set_paused" || method == "anim.set_time" ||
         method == "anim.set_speed" || method == "anim.graph_status" ||
         method == "anim.set_graph_param" ||
         method == "anim.trigger_graph_param" ||
         method == "anim.state_machines" || method == "anim.force_state" ||
         method == "rig.face.get" || method == "rig.face.set" ||
         method == "rig.anatomy.get" || method == "rig.anatomy.set" ||
         method == "anim.physical.secondary" ||
         method == "anim.physical.configure" ||
         method == "anim.physical.impact" ||
         method == "anim.physical.status" ||
         method == "anim.physical.reset" ||
         method == "anim.attach_to_bone" ||
         method == "anim.detach_from_bone" ||
         method == "anim.list_bone_attachments" ||
         method == "anim.clear_bone_attachments" ||
         // Runtime physics (Jolt world is shared with the Player game runtime).
         method == "physics.list_constraints" || method == "physics.raycast" ||
         method == "physics.overlap_sphere" ||
         method == "physics.add_constraint" ||
         method == "physics.remove_constraint" ||
         method == "physics.set_constraint_motor" ||
         method == "physics.apply_impulse" ||
         method == "physics.set_velocity" ||
         // Pre-cut fracture groups (the cutter itself stays Studio-only).
         method == "physics.break_fracture_group" ||
         method == "physics.get_fracture_group" ||
         method == "physics.apply_fracture_impulse" || method == "game.pools" ||
         method == "game.combat" || method == "game.hazards" ||
         method == "game.dynamic_textures" ||
         method == "game.input_record" || method == "game.state" ||
         method == "game.objectives" ||
         method == "mech.create" || method == "mech.get" ||
         method == "mech.set_part" || method == "mech.set_channel" ||
         method == "mech.get_channels" || method == "mech.state" ||
         method == "mech.remove" || method == "mech.load" ||
         method == "mech.save" || method == "mech.set_mode" ||
         method.rfind("physics.collider.proxy_set.", 0) == 0 ||
         method == "physics.collider.proxy.set" ||
         method == "physics.collider.proxy.delete";
}

} // namespace rtipc_product
