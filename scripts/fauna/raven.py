#!/usr/bin/env python3
"""Living World K3: Raven (47 cm) -> 3 LOD GLBs + closed-wing check + 6 cyclic clips.

Usage:
  # Step 1: closed-wing visual check (3 angles) before writing clips
  blender -b --factory-startup -P scripts/fauna/raven.py -- <temp_copy/Raven.glb> <out_dir> --closed-only <preview_dir>

  # Step 2: full export (LOD0/1/2 + clips)
  blender -b --factory-startup -P scripts/fauna/raven.py -- <temp_copy/Raven.glb> <out_dir>

Reads a TEMPORARY COPY of E:/3d model_arsiv/animals/Raven.glb. Never touches the archive.
Drops Icosphere, recolors purple-blue texture to natural raven black with subtle blue-violet
sheen and dark brown eyes, binds clean max-4 bone weights, adds TEXCOORD_1.x = 0.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1 :]
SRC_GLB = os.path.abspath(argv[0])
OUT_DIR = Path(argv[1]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLOSED_ONLY_DIR = Path(argv[argv.index("--closed-only") + 1]).resolve() if "--closed-only" in argv else None

TARGET_BODY_LEN_M = 0.47  # 47 cm beak tip to tail tip
FPS = 30


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS


def load_raven(glb_path: str):
    bpy.ops.import_scene.gltf(filepath=glb_path)
    # Remove helper objects (Cube, Icosphere)
    for obj in list(bpy.data.objects):
        if obj.type == "MESH" and obj.name.lower() in ("cube", "icosphere"):
            bpy.data.objects.remove(obj, do_unlink=True)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    mesh = next(o for o in bpy.data.objects if o.type == "MESH")
    arm.name = "Raven"
    mesh.name = "RavenBody"

    # Connect spine.002 (tail) under spine.004 (torso) so one root moves the whole bird
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    if "spine.002" in eb and "spine.004" in eb and eb["spine.002"].parent is None:
        eb["spine.002"].parent = eb["spine.004"]
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm, mesh


def normalize_raven(arm, mesh) -> None:
    """Scale so beak-to-tail body length is 47 cm, feet at z = 0."""
    bpy.context.view_layer.update()
    pts = [mesh.matrix_world @ v.co for v in mesh.data.vertices]
    # Body length along Y (beak at -Y, tail at +Y)
    beak_y = (arm.matrix_world @ arm.data.bones["beak.002.T"].tail_local).y
    tail_y = (arm.matrix_world @ arm.data.bones["spine"].tail_local).y
    body_len = max(abs(tail_y - beak_y), 0.1)
    scale = TARGET_BODY_LEN_M / body_len
    min_z = min(p.z for p in pts)

    xf = Matrix.Scale(scale, 4) @ Matrix.Translation(Vector((0.0, 0.0, -min_z)))
    arm.matrix_world = xf @ arm.matrix_world
    bpy.context.view_layer.update()

    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.context.view_layer.update()

    # Add TEXCOORD_1.x = 0 (no fur shells on birds)
    me = mesh.data
    if len(me.uv_layers) == 0:
        me.uv_layers.new(name="UVMap")
    else:
        me.uv_layers[0].name = "UVMap"
    if "Fur" in me.uv_layers:
        me.uv_layers.remove(me.uv_layers["Fur"])
    fur = me.uv_layers.new(name="Fur")
    for item in fur.data:
        item.uv = (0.0, 0.0)
    me.uv_layers.active = me.uv_layers["UVMap"]


def recolor_raven_natural() -> None:
    """Convert purple-blue Raven_Mat to natural raven black with subtle blue-violet sheen & dark brown eyes."""
    img = next((im for im in bpy.data.images if im.size[0] >= 512), None)
    if img is None:
        return
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    rgba = buf.reshape((h, w, 4))
    rgb = rgba[:, :, :3]
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    # Preserve feather micro-detail while pulling bright purple-blue down into natural glossy raven black
    # Subtle blue-violet iridescence on feather highlights
    detail = np.clip(lum / max(float(np.median(lum[lum > 0.02])), 1e-4), 0.35, 1.85)
    raven_base = np.array([0.045, 0.048, 0.062], dtype=np.float32)  # rich dark black with cool blue-violet hint
    sheen = np.clip((lum - 0.22) * 1.4, 0.0, 1.0)[:, :, None] * np.array([0.04, 0.045, 0.09], dtype=np.float32)
    new_rgb = np.clip(raven_base[None, None, :] * detail[:, :, None] + sheen, 0.015, 0.28)

    # Darken very saturated bright blue/purple patches toward glossy dark feather
    sat = rgb.max(axis=-1) - rgb.min(axis=-1)
    is_eye_like = (rgb[:, :, 0] > 0.35) & (rgb[:, :, 1] > 0.20) & (rgb[:, :, 2] < 0.25)
    brown_eye = np.array([0.14, 0.08, 0.045], dtype=np.float32)
    new_rgb = np.where(is_eye_like[:, :, None], brown_eye[None, None, :], new_rgb)
    # Keep slight edge clarity on beak/legs
    is_dark_beak = (sat < 0.12) & (lum < 0.18)
    new_rgb = np.where(is_dark_beak[:, :, None], np.clip(lum[:, :, None] * 0.65, 0.02, 0.12), new_rgb)

    rgba[:, :, :3] = new_rgb
    img.pixels.foreach_set(rgba.ravel())
    img.pack()

    for mat in bpy.data.materials:
        if mat and mat.use_nodes:
            bs = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bs:
                bs.inputs["Roughness"].default_value = 0.42
                bs.inputs["Specular IOR Level"].default_value = 0.55
                bs.inputs["Metallic"].default_value = 0.08
    print(f"[K3] Recolored raven texture ({w}x{h}) to natural glossy black.")


def point_to_segment_dist(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    l2 = ab.length_squared
    if l2 < 1e-10:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / l2))
    return (p - (a + ab * t)).length


def bind_weights(arm, mesh) -> None:
    """Bind clean, side-respecting max-4 bone weights via segment distance."""
    me = mesh.data
    bones = list(arm.data.bones)
    segs = [(b.name, b.head_local.copy(), b.tail_local.copy()) for b in bones]

    mesh.vertex_groups.clear()
    vg_map = {b.name: mesh.vertex_groups.new(name=b.name) for b in bones}

    for v in me.vertices:
        p = v.co
        # Filter bones by body side (L = +X, R = -X) for clean left/right wing/leg separation
        dists = []
        for name, a, b in segs:
            if abs(p.x) > 0.02:
                if name.endswith(".L") and p.x < 0.0:
                    continue
                if name.endswith(".R") and p.x > 0.0:
                    continue
            d = point_to_segment_dist(p, a, b)
            # Slightly prefer wing bones for far-out wing vertices
            if abs(p.x) > 0.12 and ("Wing" in name or "w_feather" in name):
                d *= 0.72
            dists.append((d, name))
        dists.sort(key=lambda x: x[0])
        top = dists[:4]
        # Inverse-cube falloff for crisp, organic skinning without muddy cross-bleeding
        raw = [(name, 1.0 / (max(d, 0.002) ** 3.0)) for d, name in top]
        total = sum(w for _, w in raw) or 1.0
        for name, w in raw:
            if w / total > 0.005:
                vg_map[name].add([v.index], w / total, "REPLACE")

    # Renormalize strictly to 1.0 with <= 4 influences
    for v in me.vertices:
        gs = sorted([(g.group, g.weight) for g in v.groups], key=lambda x: -x[1])[:4]
        tot = sum(w for _, w in gs) or 1.0
        for g in list(v.groups):
            mesh.vertex_groups[g.group].remove([v.index])
        for gi, w in gs:
            mesh.vertex_groups[gi].add([v.index], w / tot, "REPLACE")

    for mod in list(mesh.modifiers):
        if mod.type == "ARMATURE":
            mesh.modifiers.remove(mod)
    amod = mesh.modifiers.new("Armature", "ARMATURE")
    amod.object = arm
    mesh.parent = arm
    print(f"[K3] Bound {len(me.vertices)} verts across {len(bones)} bones (<=4 influences).")


def closed_wing_rot_map() -> dict[str, Euler]:
    """Fold both open wings back and slightly down along the flanks (closed perched pose)."""
    rm: dict[str, Euler] = {}
    for side, s in ((".L", 1.0), (".R", -1.0)):
        rm["shoulder" + side] = Euler((math.radians(-10.0), math.radians(-14.0 * s), math.radians(-22.0 * s)))
        rm["Wing" + side] = Euler((math.radians(24.0), math.radians(-58.0 * s), math.radians(-54.0 * s)))
        rm["Wing.001" + side] = Euler((math.radians(12.0), math.radians(12.0 * s), math.radians(118.0 * s)))
        rm["Wing.002" + side] = Euler((math.radians(-6.0), math.radians(8.0 * s), math.radians(-136.0 * s)))
        for fn in ("w_feather.001", "w_feather.002", "w_feather.003", "w_feather.004"):
            rm[fn + side] = Euler((0.0, math.radians(-10.0 * s), math.radians(-16.0 * s)))
    return rm


def key_pose(arm, frame: int, rot_map: dict[str, Euler], root_loc: Vector | None = None) -> None:
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        e = rot_map.get(pb.name)
        pb.rotation_quaternion = e.to_quaternion() if e else Quaternion()
        pb.keyframe_insert("rotation_quaternion", frame=frame)
        if pb.name == "spine.004":
            pb.location = root_loc if root_loc is not None else Vector((0.0, 0.0, 0.0))
            pb.keyframe_insert("location", frame=frame)


def render_closed_check(arm, mesh, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rm = closed_wing_rot_map()
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = rm[pb.name].to_quaternion() if pb.name in rm else Quaternion()
    bpy.context.view_layer.update()

    scn = bpy.context.scene
    scn.render.engine = "BLENDER_WORKBENCH"
    scn.render.resolution_x = 512
    scn.render.resolution_y = 384
    scn.render.image_settings.file_format = "PNG"
    if hasattr(scn.display, "shading"):
        scn.display.shading.light = "STUDIO"
        scn.display.shading.color_type = "TEXTURE"
        scn.display.shading.show_backface_culling = False

    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0, 0, 0))
    plane = bpy.context.object
    pm = bpy.data.materials.new("Ground")
    pm.diffuse_color = (0.30, 0.36, 0.25, 1.0)
    plane.data.materials.append(pm)

    center = Vector((0.0, 0.0, 0.22))
    cam_d = bpy.data.cameras.new("Cam")
    cam_o = bpy.data.objects.new("Cam", cam_d)
    scn.collection.objects.link(cam_o)
    scn.camera = cam_o
    cam_d.lens = 50.0
    cam_d.clip_start = 0.01

    views = [
        ("side", Vector((0.95, 0.0, 0.32))),
        ("front", Vector((0.0, -0.95, 0.30))),
        ("top34", Vector((0.68, -0.60, 0.72))),
    ]
    for name, loc in views:
        cam_o.location = loc
        cam_o.rotation_euler = (center - loc).to_track_quat("-Z", "Y").to_euler()
        scn.render.filepath = str(out_dir / f"k3_raven_closed_{name}.png")
        bpy.ops.render.render(write_still=True)
        print(f"[K3] Rendered closed-wing check: {scn.render.filepath}")

    bpy.data.objects.remove(plane, do_unlink=True)
    bpy.data.objects.remove(cam_o, do_unlink=True)
    bpy.data.cameras.remove(cam_d, do_unlink=True)


def build_clips(arm) -> None:
    """Build 6 cyclic clips matching K2/K3: fly (1 beat), glide, idle, walk (hop), graze, alert."""
    arm.animation_data_create()
    closed = closed_wing_rot_map()

    def open_wings(flap_deg: float, wrist_deg: float, pitch_deg: float) -> dict[str, Euler]:
        rm: dict[str, Euler] = {}
        for side, s in ((".L", 1.0), (".R", -1.0)):
            rm["shoulder" + side] = Euler((math.radians(pitch_deg * 0.4), math.radians(-flap_deg * 0.3 * s), 0.0))
            rm["Wing" + side] = Euler((math.radians(pitch_deg), math.radians(-flap_deg * s), 0.0))
            rm["Wing.001" + side] = Euler((math.radians(pitch_deg * 0.5), math.radians(-wrist_deg * s), 0.0))
            rm["Wing.002" + side] = Euler((0.0, math.radians(-wrist_deg * 0.7 * s), 0.0))
        return rm

    # 1. fly: exact 1 wing beat (20 frames = 0.67 s)
    act = bpy.data.actions.new("fly")
    act.use_fake_user = True
    arm.animation_data.action = act
    for f in range(21):
        ang = 2.0 * math.pi * f / 20.0
        rm = open_wings(38.0 * math.sin(ang), 24.0 * math.sin(ang - 0.6), 14.0 * math.cos(ang))
        rm["spine.004"] = Euler((math.radians(-42.0 + 3.0 * math.sin(ang)), 0.0, 0.0))
        rm["spine.002"] = Euler((math.radians(22.0 + 4.0 * math.sin(ang)), 0.0, 0.0))
        for s in (".L", ".R"):
            rm["thigh" + s] = Euler((math.radians(48.0), 0.0, 0.0))
            rm["shin" + s] = Euler((math.radians(-30.0), 0.0, 0.0))
        key_pose(arm, f, rm, Vector((0.0, 0.0, 0.03 * math.sin(ang))))

    # 2. glide: soaring wings flat
    act = bpy.data.actions.new("glide")
    act.use_fake_user = True
    arm.animation_data.action = act
    for f in range(25):
        ang = 2.0 * math.pi * f / 24.0
        rm = open_wings(4.0 * math.sin(ang), 2.0, 4.0)
        rm["spine.004"] = Euler((math.radians(-44.0), 0.0, 0.0))
        rm["spine.002"] = Euler((math.radians(24.0), 0.0, 0.0))
        for s in (".L", ".R"):
            rm["thigh" + s] = Euler((math.radians(52.0), 0.0, 0.0))
            rm["shin" + s] = Euler((math.radians(-34.0), 0.0, 0.0))
        key_pose(arm, f, rm)

    # 3. idle: perched, closed wings, subtle breathing & look-around
    act = bpy.data.actions.new("idle")
    act.use_fake_user = True
    arm.animation_data.action = act
    for f in range(61):
        ang = 2.0 * math.pi * f / 60.0
        rm = dict(closed)
        yaw = 22.0 if 12 <= f < 28 else (-20.0 if 32 <= f < 46 else 0.0)
        rm["neck.002"] = Euler((math.radians(3.0 * math.sin(ang)), 0.0, math.radians(yaw)))
        rm["spine.004"] = Euler((math.radians(1.5 * math.sin(ang)), 0.0, 0.0))
        key_pose(arm, f, rm)

    # 4. walk: crow hop (two-foot forward bounce)
    act = bpy.data.actions.new("walk")
    act.use_fake_user = True
    arm.animation_data.action = act
    for f in range(19):
        t = f / 18.0
        hop = math.sin(math.pi * t) ** 1.4
        rm = dict(closed)
        rm["spine.004"] = Euler((math.radians(-8.0 * hop), 0.0, 0.0))
        for s in (".L", ".R"):
            rm["thigh" + s] = Euler((math.radians(16.0 * (1.0 - hop)), 0.0, 0.0))
            rm["shin" + s] = Euler((math.radians(-18.0 * (1.0 - hop)), 0.0, 0.0))
        key_pose(arm, f, rm, Vector((0.0, 0.0, 0.045 * hop)))

    # 5. graze: pecking at ground
    act = bpy.data.actions.new("graze")
    act.use_fake_user = True
    arm.animation_data.action = act
    for f in range(37):
        ang = 2.0 * math.pi * f / 36.0
        peck = max(0.0, math.sin(ang * 2.0))
        rm = dict(closed)
        rm["spine.004"] = Euler((math.radians(24.0 * peck), 0.0, 0.0))
        rm["neck.001"] = Euler((math.radians(26.0 * peck), 0.0, 0.0))
        rm["neck.002"] = Euler((math.radians(18.0 * peck), 0.0, 0.0))
        rm["beak.002.B"] = Euler((math.radians(-12.0 * peck), 0.0, 0.0))
        key_pose(arm, f, rm)

    # 6. alert: upright posture, head turns sharply
    act = bpy.data.actions.new("alert")
    act.use_fake_user = True
    arm.animation_data.action = act
    for f in range(41):
        ang = 2.0 * math.pi * f / 40.0
        yaw = 34.0 if 8 <= f < 20 else (-34.0 if 22 <= f < 34 else 0.0)
        rm = dict(closed)
        rm["spine.004"] = Euler((math.radians(-12.0), 0.0, 0.0))
        rm["neck.001"] = Euler((math.radians(-8.0), 0.0, math.radians(yaw * 0.4)))
        rm["neck.002"] = Euler((math.radians(-4.0 + 3.0 * math.sin(ang)), 0.0, math.radians(yaw)))
        key_pose(arm, f, rm)

    arm.animation_data.action = bpy.data.actions["idle"]


def export_lod(arm, mesh, out_glb: Path, decimate_ratio: float, tex_size: int) -> int:
    dup_arm = arm.copy()
    dup_arm.data = arm.data.copy()
    bpy.context.scene.collection.objects.link(dup_arm)
    dup_arm.name = "Raven"

    dup_me = mesh.copy()
    dup_me.data = mesh.data.copy()
    bpy.context.scene.collection.objects.link(dup_me)
    dup_me.parent = dup_arm
    for mod in dup_me.modifiers:
        if mod.type == "ARMATURE":
            mod.object = dup_arm

    copied = {}
    for slot in dup_me.material_slots:
        if not slot.material or not slot.material.use_nodes:
            continue
        mat = slot.material.copy()
        slot.material = mat
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image:
                if node.image.name not in copied:
                    im = node.image.copy()
                    if im.size[0] > tex_size or im.size[1] > tex_size:
                        im.scale(tex_size, tex_size)
                    copied[node.image.name] = im
                node.image = copied[node.image.name]

    if decimate_ratio < 0.999:
        dec = dup_me.modifiers.new("LOD", "DECIMATE")
        dec.ratio = decimate_ratio
        dec.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = dup_me
        bpy.ops.object.modifier_apply(modifier="LOD")

    tris = sum(max(1, len(p.vertices) - 2) for p in dup_me.data.polygons)
    bpy.ops.object.select_all(action="DESELECT")
    dup_arm.select_set(True)
    dup_me.select_set(True)
    bpy.context.view_layer.objects.active = dup_arm
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_animation_mode="ACTIONS",
        export_yup=True,
        export_image_format="AUTO",
        export_force_sampling=True,
        export_optimize_animation_size=True,
        export_all_influences=False,
        export_tangents=False,
    )
    print(f"[K3] Exported {out_glb.name}: tris={tris}, tex<={tex_size}, size={out_glb.stat().st_size // 1024} KB")
    bpy.data.objects.remove(dup_me, do_unlink=True)
    bpy.data.objects.remove(dup_arm, do_unlink=True)
    return tris


def main() -> int:
    reset_scene()
    arm, mesh = load_raven(SRC_GLB)
    normalize_raven(arm, mesh)
    recolor_raven_natural()
    bind_weights(arm, mesh)

    if CLOSED_ONLY_DIR is not None:
        render_closed_check(arm, mesh, CLOSED_ONLY_DIR)
        return 0

    build_clips(arm)
    export_lod(arm, mesh, OUT_DIR / "raven.glb", 1.0, 2048)
    export_lod(arm, mesh, OUT_DIR / "raven_lod1.glb", 700.0 / 2652.0, 512)
    export_lod(arm, mesh, OUT_DIR / "raven_lod2.glb", 38.0 / 2652.0, 128)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
