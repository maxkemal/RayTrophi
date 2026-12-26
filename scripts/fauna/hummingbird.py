#!/usr/bin/env python3
"""Living World K1: Hummingbird (9 cm) -> 3 LOD GLBs + 4 cyclic clips.

Usage:
  blender -b --factory-startup -P scripts/fauna/hummingbird.py -- <temp_copy.blend> <out_dir>

Reads a TEMPORARY COPY of E:/3d model_arsiv/animals/hummingbird.blend via
bpy.data.libraries.load (avoids Blender 5.3 crash on legacy UI/workspace).
Never overwrites the archive.

Exports:
  <out_dir>/hummingbird.glb       (LOD0, <= 3500 tris, 2048 tex)
  <out_dir>/hummingbird_lod1.glb  (LOD1, ~700 tris,    512 tex)
  <out_dir>/hummingbird_lod2.glb  (LOD2, <= 40 tris,   128 tex)

Conventions:
  - Metres, facing +Z in GLB (-Y in Blender), perched bottom at y = 0 in GLB.
  - Max 4 bone weights per vertex.
  - TEXCOORD_1.x = 0.0 (no fur shells on birds).
  - COLOR_0.a = 1.0 on iridescent throat gorget, 0.0 elsewhere.
  - Clips: fly (exact 1 figure-8 wing beat), glide, graze, idle (closed wings).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1 :]
SRC_BLEND = os.path.abspath(argv[0])
OUT_DIR = Path(argv[1]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_LEN_M = 0.09  # 9 cm beak-tip to tail-tip
FPS = 30


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS


def load_hummingbird(blend_path: str):
    with bpy.data.libraries.load(blend_path, link=False) as (df, dt):
        dt.objects = ["hummingbird", "Armature"]
    for obj in dt.objects:
        if obj is not None:
            bpy.context.scene.collection.objects.link(obj)
    arm = bpy.data.objects["Armature"]
    mesh_obj = bpy.data.objects["hummingbird"]
    # Remove legacy particle system modifier (use textures instead of particle feathers)
    for mod in list(mesh_obj.modifiers):
        if mod.type == "PARTICLE_SYSTEM":
            mesh_obj.modifiers.remove(mod)
    # Remove legacy actions from source
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)
    return arm, mesh_obj


def normalize_transform(arm, mesh_obj) -> None:
    """Scale to 9 cm, face -Y (GLB +Z), lowest point at z = 0 (GLB y = 0)."""
    scn = bpy.context.scene
    scn.frame_set(0)
    dg = bpy.context.evaluated_depsgraph_get()
    em = mesh_obj.evaluated_get(dg)
    me = em.to_mesh()
    me.transform(em.matrix_world)
    pts = [v.co.copy() for v in me.vertices]
    em.to_mesh_clear()

    # Check forward direction using Bone.002 (head) vs Bone.004 (tail)
    head_p = arm.matrix_world @ arm.data.bones["Bone.002"].tail_local
    tail_p = arm.matrix_world @ arm.data.bones["Bone.004"].tail_local
    fwd_xy = Vector((head_p.x - tail_p.x, head_p.y - tail_p.y, 0.0))
    if fwd_xy.length > 1e-5:
        yaw = math.atan2(-1.0, 0.0) - math.atan2(fwd_xy.y, fwd_xy.x)
        rot_z = Matrix.Rotation(yaw, 4, "Z")
    else:
        rot_z = Matrix.Identity(4)

    # Apply rot_z mentally to find exact span & min Z
    rpts = [rot_z @ p for p in pts]
    span_len = max(
        max(p.y for p in rpts) - min(p.y for p in rpts),
        max(p.z for p in rpts) - min(p.z for p in rpts),
    )
    scale = TARGET_LEN_M / max(span_len, 1e-4)

    # Center XY at midpoint, bottom at z = 0
    mid_x = 0.5 * (min(p.x for p in rpts) + max(p.x for p in rpts))
    mid_y = 0.5 * (min(p.y for p in rpts) + max(p.y for p in rpts))
    min_z = min(p.z for p in rpts)

    arm.matrix_world = Matrix.Scale(scale, 4) @ Matrix.Translation(Vector((-mid_x, -mid_y, -min_z))) @ rot_z @ arm.matrix_world
    bpy.context.view_layer.update()

    # Bake object scale/rotation cleanly into data
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.context.view_layer.update()

    # Clamp vertex weights to max 4 normalized influences
    for v in mesh_obj.data.vertices:
        if len(v.groups) > 4:
            top = sorted([(g.group, g.weight) for g in v.groups], key=lambda x: -x[1])[:4]
            total = sum(w for _, w in top) or 1.0
            for g in list(v.groups):
                mesh_obj.vertex_groups[g.group].remove([v.index])
            for gi, w in top:
                mesh_obj.vertex_groups[gi].add([v.index], w / total, "REPLACE")


def add_uv1_and_throat_mask(mesh_obj) -> int:
    """Add TEXCOORD_1.x = 0 (no fur) and COLOR_0.a = 1 on iridescent throat gorget."""
    me = mesh_obj.data
    if len(me.uv_layers) == 0:
        me.uv_layers.new(name="UVMap")
    else:
        me.uv_layers[0].name = "UVMap"
    if "Fur" in me.uv_layers:
        me.uv_layers.remove(me.uv_layers["Fur"])
    fur_uv = me.uv_layers.new(name="Fur")
    for item in fur_uv.data:
        item.uv = (0.0, 0.0)
    me.uv_layers.active = me.uv_layers["UVMap"]

    # Iridescent throat gorget mask in COLOR_0.a (1.0 on front/lower throat, 0.0 elsewhere)
    for ca in list(me.color_attributes):
        me.color_attributes.remove(ca)
    col = me.color_attributes.new(name="Color", type="BYTE_COLOR", domain="POINT")

    zs = [v.co.z for v in me.vertices]
    ys = [v.co.y for v in me.vertices]
    z_min, z_max = min(zs), max(zs)
    y_min, y_max = min(ys), max(ys)
    z_span = max(z_max - z_min, 1e-4)
    y_span = max(y_max - y_min, 1e-4)

    ng = {g.index: g.name for g in mesh_obj.vertex_groups}
    throat_count = 0
    for i, v in enumerate(me.vertices):
        w_neck = sum(g.weight for g in v.groups if ng.get(g.group) in ("Bone.001", "Bone.002"))
        # Forward-facing lower neck/chin gorget (facing -Y, mid-upper Z, excluding long bill tip)
        ny = (v.co.y - y_min) / y_span
        nz = (v.co.z - z_min) / z_span
        is_throat = (
            w_neck > 0.35
            and 0.16 <= ny <= 0.42
            and 0.46 <= nz <= 0.72
            and abs(v.co.x) <= 0.011
            and v.normal.y < -0.15
        )
        if is_throat:
            throat_count += 1
        col.data[i].color = (1.0, 1.0, 1.0, 1.0 if is_throat else 0.0)
    me.update()
    print(f"[K1] Added TEXCOORD_1=0 and COLOR_0.a throat mask ({throat_count} verts).")
    return throat_count


def ensure_clean_material(mesh_obj, tex_size: int) -> None:
    """Keep primary textured material clean & resize textures for the target LOD."""
    me = mesh_obj.data
    # Drop unused particle-only material slots if they have zero faces
    used = {p.material_index for p in me.polygons}
    for i in range(len(me.materials) - 1, -1, -1):
        if i not in used:
            bpy.context.view_layer.objects.active = mesh_obj
            mesh_obj.active_material_index = i
            bpy.ops.object.material_slot_remove()
    for im in bpy.data.images:
        if im.size[0] > tex_size or im.size[1] > tex_size:
            im.scale(tex_size, tex_size)
    # Remove any non-image heavy shader links so glTF exports clean PBR
    for mat in me.materials:
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bs = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bs:
            bs.inputs["Roughness"].default_value = 0.42
            bs.inputs["Metallic"].default_value = 0.18


def key_pose(arm, frame: int, rot_map: dict[str, Euler], root_loc: Vector | None = None) -> None:
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        e = rot_map.get(pb.name)
        pb.rotation_quaternion = e.to_quaternion() if e else Quaternion()
        pb.keyframe_insert("rotation_quaternion", frame=frame)
        if pb.name == "Bone":
            pb.location = root_loc if root_loc is not None else Vector((0.0, 0.0, 0.0))
            pb.keyframe_insert("location", frame=frame)


def build_clips(arm) -> None:
    """Build 4 cyclic clips: fly (1 figure-8 wing beat), glide, graze, idle."""
    arm.animation_data_create()

    # Source rest pose already has the hummingbird wings spread open!
    # So: offset = (0, 0, 0) is OPEN wing; folding backward & down tucks it neatly along the flank.
    def wings_rel(flap_deg: float, sweep_deg: float, pitch_deg: float, flex_deg: float = 0.0):
        return {
            "Bone_L": Euler((math.radians(pitch_deg), math.radians(-flap_deg), math.radians(sweep_deg))),
            "Bone_L.001": Euler((math.radians(pitch_deg * 0.4), math.radians(-flap_deg * 0.2), math.radians(flex_deg))),
            "Bone_L.002": Euler((0.0, math.radians(-flap_deg * 0.15), math.radians(flex_deg * 0.6))),
            "Bone_R": Euler((math.radians(pitch_deg), math.radians(flap_deg), math.radians(-sweep_deg))),
            "Bone_R.001": Euler((math.radians(pitch_deg * 0.4), math.radians(flap_deg * 0.2), math.radians(-flex_deg))),
            "Bone_R.002": Euler((0.0, math.radians(flap_deg * 0.15), math.radians(-flex_deg * 0.6))),
        }

    # 1. fly: EXACT 1 horizontal figure-8 wing beat (12 frames = 0.4 s)
    act_fly = bpy.data.actions.new("fly")
    act_fly.use_fake_user = True
    arm.animation_data.action = act_fly
    n_fly = 12
    for f in range(n_fly + 1):
        t = f / n_fly
        ang = 2.0 * math.pi * t
        sweep = 38.0 * math.sin(ang)           # forward/back stroke
        flap = 22.0 * math.sin(2.0 * ang)      # figure-8 vertical component
        pitch = 26.0 * math.cos(ang)           # pronation/supination flip
        rm = wings_rel(flap, sweep, pitch, flex_deg=8.0 * math.sin(ang))
        rm["Bone"] = Euler((math.radians(4.0 + 2.0 * math.sin(ang)), 0.0, 0.0))
        rm["Bone.003"] = Euler((math.radians(-6.0 + 5.0 * math.sin(ang)), 0.0, 0.0))
        key_pose(arm, f, rm, Vector((0.0, 0.0, 0.002 * math.sin(2.0 * ang))))

    # 2. glide: forward flight, body horizontal, wings spread flat
    act_glide = bpy.data.actions.new("glide")
    act_glide.use_fake_user = True
    arm.animation_data.action = act_glide
    n_glide = 24
    for f in range(n_glide + 1):
        t = f / n_glide
        ang = 2.0 * math.pi * t
        rm = wings_rel(6.0 * math.sin(ang), 4.0 * math.cos(ang), 4.0, flex_deg=4.0)
        rm["Bone"] = Euler((math.radians(34.0 + 1.5 * math.sin(ang)), 0.0, 0.0))
        rm["Bone.001"] = Euler((math.radians(-16.0), 0.0, 0.0))
        rm["Bone.002"] = Euler((math.radians(-12.0), 0.0, 0.0))
        rm["Bone.003"] = Euler((math.radians(10.0), 0.0, 0.0))
        key_pose(arm, f, rm)

    # 3. graze: flower feeding — hovering, bill pulsing forward-back
    act_graze = bpy.data.actions.new("graze")
    act_graze.use_fake_user = True
    arm.animation_data.action = act_graze
    n_graze = 24
    for f in range(n_graze + 1):
        t = f / n_graze
        ang = 2.0 * math.pi * t
        pulse = 0.5 - 0.5 * math.cos(2.0 * ang)
        sweep = 36.0 * math.sin(2.0 * ang)
        flap = 20.0 * math.sin(4.0 * ang)
        pitch = 24.0 * math.cos(2.0 * ang)
        rm = wings_rel(flap, sweep, pitch, flex_deg=8.0 * math.sin(2.0 * ang))
        rm["Bone"] = Euler((math.radians(6.0 + 8.0 * pulse), 0.0, 0.0))
        rm["Bone.001"] = Euler((math.radians(-6.0 * pulse), 0.0, 0.0))
        rm["Bone.002"] = Euler((math.radians(-6.0 * pulse), 0.0, 0.0))
        rm["Bone.003"] = Euler((math.radians(-6.0 - 6.0 * pulse), 0.0, 0.0))
        key_pose(arm, f, rm, Vector((0.0, -0.006 * pulse, 0.002 * math.sin(ang))))

    # 4. idle: perched, wings FOLDED neatly against flanks, snappy head turns
    act_idle = bpy.data.actions.new("idle")
    act_idle.use_fake_user = True
    arm.animation_data.action = act_idle
    n_idle = 60

    def step_yaw(f: int) -> float:
        if f < 10:
            return 0.0
        if f < 22:
            return 28.0
        if f < 34:
            return -32.0
        if f < 46:
            return 14.0
        return 0.0

    for f in range(n_idle + 1):
        t = f / n_idle
        ang = 2.0 * math.pi * t
        yaw = step_yaw(f)
        # Fold wings gently back & downward onto the flanks (no body pass-through!)
        rm = {
            "Bone": Euler((math.radians(1.5 * math.sin(ang)), 0.0, 0.0)),
            "Bone_L": Euler((math.radians(52.0), math.radians(18.0), math.radians(18.0))),
            "Bone_L.001": Euler((math.radians(14.0), math.radians(8.0), math.radians(10.0))),
            "Bone_L.002": Euler((math.radians(8.0), 0.0, math.radians(6.0))),
            "Bone_R": Euler((math.radians(52.0), math.radians(-18.0), math.radians(-18.0))),
            "Bone_R.001": Euler((math.radians(14.0), math.radians(-8.0), math.radians(-10.0))),
            "Bone_R.002": Euler((math.radians(8.0), 0.0, math.radians(-6.0))),
            "Bone.002": Euler((math.radians(4.0 * math.sin(ang * 2.0)), 0.0, math.radians(yaw))),
            "Bone.003": Euler((math.radians(-2.0 * math.sin(ang)), 0.0, 0.0)),
        }
        key_pose(arm, f, rm)

    arm.animation_data.action = act_idle
    if act_idle.slots:
        arm.animation_data.action_slot = act_idle.slots[0]


def export_lod(arm, mesh_obj, out_glb: Path, decimate_ratio: float, tex_size: int) -> int:
    # Duplicate mesh & rig cleanly so source LOD0 stays intact
    bpy.ops.object.select_all(action="DESELECT")
    dup_arm = arm.copy()
    dup_arm.data = arm.data.copy()
    bpy.context.scene.collection.objects.link(dup_arm)
    dup_arm.name = "Hummingbird"

    dup_me = mesh_obj.copy()
    dup_me.data = mesh_obj.data.copy()
    bpy.context.scene.collection.objects.link(dup_me)
    dup_me.parent = dup_arm
    for mod in dup_me.modifiers:
        if mod.type == "ARMATURE":
            mod.object = dup_arm

    # Make textures local & resized for this LOD
    copied_imgs = {}
    for slot in dup_me.material_slots:
        if not slot.material or not slot.material.use_nodes:
            continue
        mat = slot.material.copy()
        slot.material = mat
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image:
                key = node.image.name
                if key not in copied_imgs:
                    im = node.image.copy()
                    if im.size[0] > tex_size or im.size[1] > tex_size:
                        im.scale(tex_size, tex_size)
                    copied_imgs[key] = im
                node.image = copied_imgs[key]

    if decimate_ratio < 0.999:
        dec = dup_me.modifiers.new("LOD", "DECIMATE")
        dec.ratio = decimate_ratio
        dec.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = dup_me
        bpy.ops.object.modifier_apply(modifier="LOD")

    # Ensure max 4 influences after decimation
    for v in dup_me.data.vertices:
        if len(v.groups) > 4:
            top = sorted([(g.group, g.weight) for g in v.groups], key=lambda x: -x[1])[:4]
            total = sum(w for _, w in top) or 1.0
            for g in list(v.groups):
                dup_me.vertex_groups[g.group].remove([v.index])
            for gi, w in top:
                dup_me.vertex_groups[gi].add([v.index], w / total, "REPLACE")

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
        export_vertex_color="ACTIVE",
        export_all_vertex_colors=True,
    )
    print(f"[K1] Exported {out_glb.name}: tris={tris}, tex<={tex_size}, size={out_glb.stat().st_size // 1024} KB")

    bpy.data.objects.remove(dup_me, do_unlink=True)
    bpy.data.objects.remove(dup_arm, do_unlink=True)
    return tris


def main() -> int:
    reset_scene()
    arm, mesh_obj = load_hummingbird(SRC_BLEND)
    normalize_transform(arm, mesh_obj)
    ensure_clean_material(mesh_obj, 2048)
    add_uv1_and_throat_mask(mesh_obj)
    build_clips(arm)

    # Save work .blend in OUT_DIR? No, keep models folder clean: only GLBs in assets/fauna/models!
    export_lod(arm, mesh_obj, OUT_DIR / "hummingbird.glb", 1.0, 2048)
    export_lod(arm, mesh_obj, OUT_DIR / "hummingbird_lod1.glb", 700.0 / 3498.0, 512)
    export_lod(arm, mesh_obj, OUT_DIR / "hummingbird_lod2.glb", 38.0 / 3498.0, 128)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
