#!/usr/bin/env python3
"""Audit the remote-IPC capability table against every dispatch module.

RtIpc.cpp and focused RtIpc*.cpp modules use hand-written
`if (method == "...")` chains, while RtIpcSecurity.cpp::requiredCapabilities
classifies methods with a namespace table. Nothing links them, so they drift:
a method missing from the table
gets 0 required capabilities and authorize() rejects it fail-closed, which
looks exactly like an unrelated permission problem from the client side.
(That is how `lights.` / `nodes.` / `modifiers.` / `anim.` were lost behind
singular `light.` / `node.` / `modifier.` prefixes for 14 write methods.)

The namespace table is parsed out of the source rather than duplicated here,
so this script keeps working when namespaces are added. The handful of
special cases above it are mirrored — keep them in sync if they change.

Usage:  python scripts/audit_ipc_capabilities.py
Exit code 1 if anything is unreachable or the table has dead entries.
"""

import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = os.path.join(ROOT, "RayTrophiStudio", "source", "src", "Api")
IPC_FILES = [
    os.path.join(API, name)
    for name in os.listdir(API)
    if name.startswith("RtIpc") and name.endswith(".cpp")
    and name not in {"RtIpcSecurity.cpp", "RtIpcAudit.cpp",
                     "RtIpcSession.cpp", "RtIpcTransportLocal.cpp",
                     "RtIpcTransportTls.cpp", "RtIpcPanel.cpp"}
]
SECURITY = os.path.join(API, "RtIpcSecurity.cpp")
RECIPES = os.path.join(API, "RtIpcWorkflowRecipes.cpp")

# `batch` is authorized per child call instead of at the top level
# (RtIpc.cpp, "batch" branch), so a 0 here is correct, not a finding.
EXEMPT = {"batch"}
# Step actions in RtIpcWorkflowRecipes.cpp that intentionally name an agent-side
# tool rather than an IPC method.
RECIPE_NON_IPC_ACTIONS = {"write_to_file"}


def read(path):
    return io.open(path, encoding="utf-8", errors="replace").read()


def dispatched_methods(source):
    return sorted(set(re.findall(r'method\s*==\s*"([^"]+)"', source)))


def namespace_table(source):
    """Pull the `namespaces[]` array out of requiredCapabilities()."""
    match = re.search(r"namespaces\[\]\s*=\s*\{(.*?)\};", source, re.S)
    if not match:
        sys.exit("could not find namespaces[] in " + SECURITY)
    return re.findall(r'"([^"]+)"', match.group(1))


def required(method, namespaces):
    """Mirror of RtIpcSecurity.cpp::requiredCapabilities (name-level only)."""
    if method in ("terrain.tracks.get", "terrain.tracks.stats"):
        return "Read"
    if method in ("terrain.tracks.set", "terrain.tracks.clear"):
        return "SceneWrite"
    if method in ("control.list", "control.get"):
        return "Read"
    if method.startswith("control."):
        return "SceneWrite"
    if method in ("mech.get", "mech.get_channels", "mech.state", "mech.get_chase_camera"):
        return "Read"
    if method == "mech.load":
        return "SceneWrite|FilesRead"
    if method == "mech.save":
        return "SceneWrite|FilesWrite"
    if method.startswith("mech."):
        return "SceneWrite"
    if method == "terrain.get_lod":
        return "Read"
    if method == "terrain.set_lod":
        return "SceneWrite"
    if method in ("audio.physical_bake_start", "audio.physical_bake_apply",
                  "audio.physical_bake_cancel", "audio.physical_history_finish"):
        return "SceneWrite|FilesRead|FilesWrite"
    if method == "player.operator":
        return "Admin|SceneWrite|FilesRead|FilesWrite"
    if method == "game.android_release":
        return "SceneWrite|FilesRead|FilesWrite"
    if method in {"uv.capabilities", "uv.targets", "uv.info", "uv.layout"}:
        return "Read"
    if method == "camera.sample_lens_weather":
        return "Read"
    if method.startswith("audio."):
        operation = method[6:]
        if operation in ("acoustics_boundary", "acoustics_debug", "acoustics_trace",
                         "acoustics_preview_status", "acoustics_get", "physical_bake_status",
                         "physical_history_status", "physical_replay_status"):
            return "Read"
        if operation in {"waveform", "design_destination", "design_waveform"}:
            return "Read|FilesRead"
        if operation in {"synth_generate", "design_save"}:
            return "SceneWrite|FilesRead|FilesWrite"
        if operation == "export_start":
            return "Read|FilesRead|FilesWrite"
        if operation == "export_cancel":
            return "Read|FilesWrite"
        if operation in {"list", "get", "status", "domains", "mixer_get", "analysis_get", "physical_catalogue",
                         "arrange_status", "track_list", "clip_list", "export_status", "capture_status", "workspace_get", "synth_presets", "telemetry_get", "design_job_status", "design_status", "design_destination", "design_catalogue", "design_analyze", "design_effect_visual"}:
            return "Read"
        if operation in {"append", "asset_import", "asset_relink", "play", "play_all",
                         "transport_batch", "preview",
                         "preview_file", "environment_setup", "create", "update",
                         "duplicate", "thunder_setup", "thunder_update", "thunder_event",
                         "resume_automatic", "playback_update", "clip_create", "clip_update",
                         "arrange_preview", "track_create", "track_update", "track_remove", "track_reorder",
                         "clip_batch", "clip_duplicate", "clip_trim", "clip_split", "clip_resize",
                         "capture_start", "capture_finish", "design_job_start", "design_render", "design_undo", "design_redo", "design_reuse"}:
            return "SceneWrite|FilesRead"
        return "SceneWrite"
    if method in ("fluid.visual_samples", "fluid.grain_reference", "fluid.matter_models", "fluid.grain_settings",
                  "fluid.inspect_fog_fields", "fluid.get_lanes",
                  "fluid.particle_extremes", "fluid.gas_cell_extremes",
                  "fluid.surface_parity", "fluid.sample_solid_phi"):
        return "Read"
    if method == "ipc.admin.audit.export":
        return "Admin|FilesWrite"
    if method.startswith("ipc.admin."):
        return "Admin"
    if method == "script.run_file":
        return "Scripts|FilesRead"
    if method in ("addons.enable", "addons.disable", "addons.reload"):
        return "Addons"
    if method == "project.new":
        return "SceneWrite"
    if method in ("project.open", "scene.load", "scene.import_model", "scene.import_vdb",
                  "terrain.import_heightmap", "paint.import_channel",
                  "game.load_progress", "game.dynamic_textures"):
        return "FilesRead|SceneWrite"
    # One method, `operation` picks save/load: graded for the worst operation.
    if method in ("model.build", "model.patch", "model.add", "model.set"):
        return "SceneWrite|FilesWrite"
    if method in ("wear.apply", "wear.clear"):
        return "SceneWrite"
    if method in ("wear.get", "wear.presets"):
        return "Read"
    if method in ("model.view", "model.save"):
        return "Read|FilesWrite"
    if method in ("model.inspect", "model.help", "model.library"):
        return "Read"
    if method == "vegetation.catalog_preferences":
        return "FilesRead|FilesWrite"
    if method == "vegetation.presets":
        return "FilesRead"
    if method == "vegetation.load_preset":
        return "SceneWrite|FilesRead"
    if method == "vegetation.save_preset":
        return "SceneWrite|FilesWrite"
    if method == "vegetation.repair":
        return "SceneWrite|FilesRead|FilesWrite"
    if method == "vegetation.build":
        return "SceneWrite|FilesWrite"
    if method == "vegetation.add_to_scene":
        return "SceneWrite|FilesRead"
    if method in ("vegetation.scene_apply", "vegetation.scatter", "vegetation.draft"):
        return "SceneWrite"
    if method.startswith("vegetation."):
        return "Read"
    if method == "project.texture_bake_status":
        return "Read"
    if method == "project.texture_bake":
        return "SceneWrite|FilesRead|FilesWrite"
    if method == "project.save_player":
        return "FilesRead|FilesWrite"
    if method == "game.input_record":
        return "SceneWrite|FilesRead|FilesWrite"
    # Progress saves live in the per-game pref folder, never a caller path.
    if method in ("game.save_progress", "game.delete_progress"):
        return "FilesWrite"
    # audio.*: these read a sound file from disk while changing scene audio
    # state (or starting playback); mirrors the audio block in RtIpcSecurity.cpp.
    if method in ("audio.append", "audio.asset_import", "audio.asset_relink",
                  "audio.play", "audio.preview", "audio.preview_file"):
        return "FilesRead|SceneWrite"
    # scene.export_gltf sits in the "scene." namespace but reads the scene and
    # writes a FILE, so it must be named here or the namespace table below would
    # mirror it as SceneWrite and disagree with RtIpcSecurity.cpp.
    if method in ("project.save", "project.autosave_now", "project.autosave_set",
                  "terrain.export_heightmap",
                  "paint.export_channel", "scene.export_gltf", "scene.export_usd"):
        return "FilesWrite"
    # Read-only RT pipeline compile state; mirrors the explicit line ahead of
    # the render. namespace in RtIpcSecurity.cpp.
    if method == "render.rt_pipeline_status":
        return "Read"
    if method in ("render.gpu_timing_stats", "render.rt_sampling"):
        return "Read"
    if method == "render.volume_light_cache":
        return "Read"
    if method == "render.volume_march_lod":
        return "Read"
    if method in ("render.get_denoiser", "render.denoiser_stats", "render.get_motion_profile",
                  "render.motion_stats", "render.realtime_denoiser_stats", "render.upscale_stats", "render.restir_gi_stats"):
        return "Read"
    if method.startswith("render."):
        # These two write an image file; the C++ says Render|FilesWrite and a
        # token without FilesWrite is refused at call time, so reporting plain
        # Render would promise a call the engine will reject.
        if method in ("render.start", "render.start_sequence"):
            return "Render|FilesWrite"
        return "Render"
    if method in ("request_render", "reset_accumulation"):
        return "Render"
    # perf.* timing counters. list/get fall through to the Read heuristics; the
    # two mutators change nothing observable as state (a diagnostic counter and
    # a Scene Log mirror), so the C++ classifies them Read explicitly.
    if method in ("perf.reset", "perf.set_logging"):
        return "Read"
    # GPU kernel timing: a diagnostic pair. Neither name ends in .get/.list and
    # "set_" would otherwise read as a mutator, so both are named explicitly on
    # both sides of this mirror.
    if method in ("perf.gpu_kernel_timings", "perf.set_gpu_kernel_timing"):
        return "Read"
    if method == "perf.set_blas_compaction":
        return "Render"
    if method == "spline.animation.self_test":
        return "Read"
    # Measures what is under a ray, mutates nothing. Without this the "scene."
    # namespace below would call it SceneWrite.
    if method in ("scene.usd_status", "scene.raycast", "blueprint.patch", "blueprint.export", "blueprint.from_yaml",
                  "prefab.list"):
        return "Read"
    # Secim teshisi: kamera isinini kurar, iki secim yolunu ayri ayri sorar ve
    # cevaplarini raporlar. Secimi DEGISTIRMEZ, o yuzden "scene." varsayilani
    # olan SceneWrite yanlis olurdu.
    if method == "scene.pick_ray":
        return "Read"
    # GPU secimi: obje-ID hedefi cizip tek piksel okur, secimi degistirmez.
    if method == "scene.pick_gpu":
        return "Read"
    # Reports what an export WOULD cost. Writes neither the scene nor a file, so
    # it is neither SceneWrite (the "scene." namespace default) nor FilesWrite
    # (what scene.export_gltf needs).
    if method == "scene.export_estimate":
        return "Read"
    if method == "geometry_cache.self_test":
        return "Read"
    if method in ("rayfusion.core_status", "rayfusion.validate_core",
                  "rayfusion.probe_field", "rayfusion.scene_as", "rayfusion.bake_counters", "rayfusion.screen_gi",
                  "rayfusion.reflections", "rayfusion.raster_controls"):
        return "Read"
    # Selecting the probe producer changes what the viewport renders.
    # ... and so does moving the window that decides WHERE it is measured.
    if method in ("rayfusion.set_probe_producer", "rayfusion.set_probe_bounce", "rayfusion.set_probe_shadow_fill", "rayfusion.set_probe_cascades",
                  "rayfusion.set_probe_overlay", "rayfusion.set_probe_follow_camera",
                  "rayfusion.set_probe_grid", "rayfusion.set_screen_gi",
                  "rayfusion.set_reflections", "rayfusion.set_raster_controls"):
        return "Render"
    if method in ("mesh.profile.sweep.preview", "mesh.profile.sweep.self_test",
                  "mesh.profile.revolve.preview", "mesh.profile.revolve.self_test",
                  "mesh.profile.loft.preview", "mesh.profile.loft.self_test"):
        return "Read"
    if method in ("mesh.profile.sweep.commit", "mesh.profile.revolve.commit",
                  "mesh.profile.loft.commit"):
        return "SceneWrite"
    if method in ("mesh.asset.validate", "mesh.operation.plan",
                  "mesh.operation.self_test", "mesh.tools.describe"):
        return "Read"
    if method == "anim.physical.secondary":
        return "SceneWrite"
    if method == "mesh.shapes.list":
        return "Read"
    if method in ("mesh.shapes.add", "mesh.shapes.set_weight"):
        return "SceneWrite"
    if method == "rig.face.get":
        return "Read"
    if method == "rig.face.set":
        return "SceneWrite"
    if method == "rig.anatomy.get":
        return "Read"
    if method == "rig.anatomy.set":
        return "SceneWrite"
    if method == "mesh.operation.commit_positions":
        return "SceneWrite"
    # Polygon editing. get_state/get_selection build the editable cache to
    # answer but report rather than change, so they stay Read; the selection
    # setters stage what the next operator will reshape and carry SceneWrite
    # with the operators themselves.
    if method in ("mesh.edit.get_state", "mesh.edit.get_selection"):
        return "Read"
    if method in ("mesh.edit.begin", "mesh.edit.select", "mesh.edit.select_by_normal",
                  "mesh.edit.select_by_box", "mesh.edit.clear_selection",
                  "mesh.extrude", "mesh.inset", "mesh.bevel", "mesh.loop_cut",
                  "mesh.dissolve_edges", "mesh.dissolve_vertices",
                  "mesh.merge_vertices", "mesh.weld_vertices", "mesh.boolean"):
        return "SceneWrite"
    # viewport.* drives and measures the engine (not the rt.ui panel-drawing
    # exception). Must come BEFORE the ".status" read heuristic below, or only
    # the query half of the namespace is classified and the command half falls
    # through to None — which is how this mirror first went stale.
    if method.startswith("viewport.") or method.startswith("streaming.geometry."):
        return "Render"
    # player.* sets and measures the Player's display surface, like viewport.*.
    if method.startswith("player."):
        return "Render"
    # sim.control_state reports who is driving the solvers and changes
    # nothing. An agent must be able to read it to know whether its own
    # measurement was invalidated, so gating it above Read would make the
    # honest path the privileged one.
    if method in ("sim.control_state", "sim.runtime_status", "sim.probe"):
        return "Read"
    if method in ("timeline.transport", "sim.get_mode"):
        return "Read"
    if method in ("timeline.play", "timeline.pause", "sim.set_mode"):
        return "SceneWrite"
    if method in ("physics.raycast", "physics.overlap_sphere",
                  "physics.get_fluid_coupling"):
        return "Read"
    if method in ("physics.collider.proxy_set.list",
                  "physics.collider.proxy_set.get",
                  "physics.collider.proxy_set.sample",
                  "physics.collider.proxy_set.solver_stamps"):
        return "Read"
    # sim_graph.*: queries are Read, everything that builds the graph is
    # SceneWrite. Same ordering lesson as viewport.* — the read heuristics below
    # would otherwise classify only part of the namespace.
    if method in ("sim_graph.nodes", "sim_graph.evaluate",
                  "sim_graph.couplings", "sim_graph.domain_intersections",
                  "sim_graph.list"):
        return "Read"
    if method.startswith("sim_graph."):
        return "SceneWrite"
    if method in ("material.info", "material.of_object", "material.textures",
                  "nodes.graphs", "attr.stats", "terrain.erosion_stats",
                  "terrain.landform_stats",
                  "terrain.field_stats",
                  "input.body_poses", "input.body_proxies", "game.rules", "game.modules", "game.surface_query",
                  "anim.external_poses",
                  "paint.wet_status", "paint.wet_coverage", "paint.wet_design",
                  "forcefield.evaluate", "particle.stats",
                  "particle.emitters", "anim.characters", "anim.character",
                  "anim.clips", "anim.graph_status", "anim.state_machines",
                  "anim.preview_clip_binding", "anim.sample_clip_binding",
                  "rig.preview_bind", "rig.preview_fit", "rig.preflight",
                  "rig.weight_stats", "rig.suggest_joint_profile",
                  "rig.preview_envelope_weights", "rig.preview_rom_test", "rig.preview_motion", "rig.list_motions", "rig.list_bodies",
                  "material.memory", "gas.measure_plume", "gas.field_stats", "gas.step_stats",
                  "rig.auto_landmarks", "rig.preview_geodesic_weights",
                  "anim.source_clips", "anim.source_channels", "msf.fields",
                  "msf.water_budget", "matter.exchanges",
                  "templates.refresh", "templates.validate",
                  "templates.prepare",
                  "world.atmosphere_stats", "world.sample_climate",
                  "world.cloud_stats", "world.sample_clouds",
                  "world.sample_weather_local", "world.local_weather_stats", "world.spawned", "world.changes", "world.plants",
                  "fauna.species", "fauna.sample", "fauna.behavior.probe", "fauna.animals.around", "fauna.birds.around", "fauna.fish.around", "fauna.around",
                  "ecosystem.preview", "ecosystem.why",
                  "observe.spatial", "observe.check_invariants"):
        return "Read"
    if method in ("fauna.author.families", "fauna.author.build", "fauna.author.preview",
                  "fauna.author.capture_edits"):
        return "Read"
    if method in ("fauna.author.add_editable", "fauna.author.apply_edits"):
        return "SceneWrite"
    if method == "fauna.author.export":
        return "Read|FilesWrite"
    if method in ("asset.sources", "asset.search", "asset.info", "asset.jobs", "asset.credits"):
        return "Read"
    if method in ("asset.fetch", "asset.cancel", "asset.settings"):
        return "Read|FilesWrite"
    if method == "asset.add":
        return "SceneWrite|FilesRead|FilesWrite"
    if method == "observe.snapshot":
        return "Read|FilesWrite"
    if method == "sim.domain_snapshot":
        return "SceneWrite|FilesRead|FilesWrite"
    if method in ("scatter.wind_hierarchy", "scatter.wind_probe"):
        return "Read"
    if method in ("water.query", "water.query_batch", "water.cascade_info",
                  "water.shore_status", "water.wave_probe", "water.dynamic_status",
                  "water.rt_status", "water.river_flow"):
        return "Read"
    # agent.chat_send posts into the user's chat panel under a sender name the
    # caller chooses, and agent.send_prompt queues work for another agent, so
    # neither is part of the read-only agent.* surface.
    if method in ("agent.chat_send", "agent.send_prompt"):
        return "AgentChat"
    if (method in ("version", "project.path", "undo_description",
                   "redo_description")
            or ".get" in method or ".list" in method or ".status" in method
            or ".types" in method or ".object_exists" in method
            or ".sample_height" in method or method.startswith("agent.")):
        return "Read"
    if any(method.startswith(prefix) for prefix in namespaces):
        return "SceneWrite"
    return None


def bindings_without_stl():
    """Python binding files with a std container default but no pybind11/stl.h.

    pybind11 converts defaults while registering, so one such file throws at start-up and takes the
    whole embedded interpreter down (2026-12-27, RtPythonHairCards.cpp).
    """
    bad = []
    for name in sorted(os.listdir(API)):
        if name.startswith("RtPython") and name.endswith(".cpp"):
            source = read(os.path.join(API, name))
            if (re.search(r'arg\("\w+"\)\s*=\s*std::(vector|map|optional|nullopt|array|set)', source)
                    and "pybind11/stl.h" not in source):
                bad.append(name)
    return bad


def main():
    methods = dispatched_methods("\n".join(read(path) for path in IPC_FILES))
    namespaces = namespace_table(read(SECURITY))

    unreachable = [m for m in methods
                   if required(m, namespaces) is None and m not in EXEMPT]
    dead = [p for p in namespaces
            if not any(m.startswith(p) for m in methods)]
    drift = mirror_drift(namespaces)

    print("%d dispatched methods, %d namespace prefixes" %
          (len(methods), len(namespaces)))
    if unreachable:
        print("\nUNREACHABLE over remote IPC (requiredCapabilities == 0):")
        for m in unreachable:
            print("  " + m)
    if dead:
        print("\nDEAD namespace prefixes (no method uses them):")
        for p in dead:
            print("  " + p)
    if drift:
        print("\nMIRROR DRIFT - required() disagrees with RtIpcSecurity.cpp, so "
              "the generated descriptors state the wrong capability:")
        for method, cpp, mirrored in drift:
            print("  %-32s C++=%-20s required()=%s" % (method, cpp, mirrored))
    broken_recipes = audit_workflow_recipes(set(methods))
    if broken_recipes:
        print("\nBROKEN WORKFLOW RECIPES in RtIpcWorkflowRecipes.cpp "
              "(referenced method is not dispatched):")
        for recipe_id, field, method_name in broken_recipes:
            print("  %-24s %-15s -> %s" % (recipe_id, field, method_name))
    # Second pass: the descriptor table that answers agent.describe is generated
    # from these same dispatch sources. If it is stale, a method exists over IPC
    # but has no schema - which reads to an agent as "this capability does not
    # exist" and is exactly the drift this script was written to catch.
    import gen_ipc_descriptors
    descriptors_stale = gen_ipc_descriptors.main(["--check"]) != 0
    # Pin the domain material contract as well as file freshness. A descriptor
    # can be freshly generated and still advertise an input that only errors.
    import json
    overlay = json.loads(read(gen_ipc_descriptors.OVERLAY))
    records = gen_ipc_descriptors.build(overlay, namespaces)
    domain_record = next(r for r in records if r["method"] == "fluid.set_param")
    keys = {p["name"] for p in domain_record["params"]}
    material_drift = "default_substance" not in keys or bool(
        keys & {"preset", "chemistry_preset", "viscosity", "kinematic_viscosity"})
    if material_drift:
        print("DOMAIN MATERIAL DRIFT - fluid.set_param must expose default_substance "
              "and omit retired material setters")

    no_stl = bindings_without_stl()
    for name in no_stl:
        print("MISSING pybind11/stl.h: %s has a std container default; embedded Python will not start" % name)

    if (not unreachable and not dead and not drift and not broken_recipes
            and not no_stl and not descriptors_stale and not material_drift):
        print("OK - every dispatched method is classified, mirror agrees with "
              "RtIpcSecurity.cpp, no dead prefixes, workflow recipes valid, "
              "descriptors current.")
        return 0
    return 1



# ---------------------------------------------------------------------------
# Mirror drift
# ---------------------------------------------------------------------------
# ★★★ `required()` above is a HAND-WRITTEN copy of RtIpcSecurity.cpp's
# requiredCapabilities(). Two sources of truth, and on 2026-08-19 they had
# already drifted: the C++ listed six sim_graph read methods, the mirror listed
# three, so the generated descriptor table told agents `sim_graph.couplings`
# needs SceneWrite while the engine accepted it with Read. The descriptor lied
# about permissions, and nothing noticed — the audit only compared dispatch
# against the mirror, never the mirror against the code it mirrors.
#
# This does not replace the mirror; it makes the drift LOUD. Every method the
# C++ names explicitly is extracted with the capability it returns, and the
# mirror has to agree.

# One quantifier only: the earlier nested form backtracked exponentially on long `||` lists.
EXPLICIT_RULE_RE = re.compile(
    r'\bif\s*(\([^;{}]*?)\{?\s*\breturn\s+([A-Za-z]+(?:\s*\|\s*[A-Za-z]+)*)\s*;',
    re.S)


def explicit_cpp_rules(source):
    """(method, capability) pairs the C++ states by name, in source order."""
    body = source[source.index("uint32_t requiredCapabilities"):]
    body = re.sub(r"//[^\n]*", "", body[:body.index("\n}\n")])   # a ';' in a comment would split a rule
    rules = []
    for match in EXPLICIT_RULE_RE.finditer(body):
        names = re.findall(r'method\s*==\s*"([^"]+)"', match.group(1))
        capability = "|".join(part.strip() for part in match.group(2).split("|"))
        for name in names:
            rules.append((name, capability))
    return rules


def mirror_drift(namespaces):
    source = read(SECURITY)
    disagreements = []
    seen = set()
    for method, cpp_capability in explicit_cpp_rules(source):
        if method in seen:      # first rule wins in C++ too
            continue
        seen.add(method)
        mirrored = required(method, namespaces)
        if mirrored is None:
            disagreements.append((method, cpp_capability, "not classified"))
        elif set(mirrored.split("|")) != set(cpp_capability.split("|")):
            disagreements.append((method, cpp_capability, mirrored))
    return disagreements


# ---------------------------------------------------------------------------
# Workflow recipe method validation
# ---------------------------------------------------------------------------

def _parse_cpp_brace_list(source, open_pos):
    """Parse nested C++ initializer `{...}` starting at `open_pos` into lists/strings."""
    items = []
    pos = open_pos + 1
    n = len(source)
    while pos < n:
        ch = source[pos]
        if ch.isspace() or ch == ",":
            pos += 1
        elif ch == "/" and pos + 1 < n and source[pos + 1] == "/":
            end = source.find("\n", pos + 2)
            pos = n if end < 0 else end + 1
        elif ch == "/" and pos + 1 < n and source[pos + 1] == "*":
            end = source.find("*/", pos + 2)
            pos = n if end < 0 else end + 2
        elif ch == "{":
            sub, pos = _parse_cpp_brace_list(source, pos)
            items.append(sub)
        elif ch == "}":
            return items, pos + 1
        elif ch == '"':
            pos += 1
            chars = []
            while pos < n and source[pos] != '"':
                if source[pos] == "\\" and pos + 1 < n:
                    chars.append(source[pos + 1])
                    pos += 2
                else:
                    chars.append(source[pos])
                    pos += 1
            pos += 1  # closing quote
            items.append("".join(chars))
        else:
            pos += 1
    raise ValueError("unterminated brace initializer in " + RECIPES)


def audit_workflow_recipes(known_methods):
    """Return (recipe_id, field, method) for any non-existent method in RtIpcWorkflowRecipes.cpp."""
    source = read(RECIPES)
    match = re.search(r"\bm_recipes\s*=\s*\{", source)
    if not match:
        sys.exit("could not find m_recipes = { ... } in " + RECIPES)
    recipes, _ = _parse_cpp_brace_list(source, match.end() - 1)
    if not recipes:
        sys.exit("parsed 0 recipes from " + RECIPES)

    broken = []
    for recipe in recipes:
        if not isinstance(recipe, list) or len(recipe) < 6:
            sys.exit("unexpected WorkflowRecipe structure in " + RECIPES)
        recipe_id = recipe[0]
        steps = recipe[4]
        key_methods = recipe[5]
        for step in steps:
            if not isinstance(step, list) or len(step) < 5:
                sys.exit("unexpected WorkflowStep structure in recipe " + str(recipe_id))
            action = step[0]
            on_failure = step[4]
            if action and action not in RECIPE_NON_IPC_ACTIONS and action not in known_methods:
                broken.append((recipe_id, "step.action", action))
            if on_failure.startswith("describe "):
                described = on_failure[len("describe "):].strip()
                if described not in known_methods:
                    broken.append((recipe_id, "step.on_failure", described))
        for method_name in key_methods:
            if method_name not in known_methods:
                broken.append((recipe_id, "key_methods", method_name))
    return broken

if __name__ == "__main__":
    import check_file_growth
    result = main()
    sys.exit(check_file_growth.main() or result)
