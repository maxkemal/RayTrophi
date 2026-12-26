#!/usr/bin/env python3
"""Living World K2: Myna Bird (25 cm) rig + closed-wing check (3 angles).

Usage:
  blender -b --factory-startup -P scripts/fauna/myna.py -- <temp_copy/Myna Bird.fbx> <out_dir> --closed-only <preview_dir>

Reads a TEMPORARY COPY of E:/3d model_arsiv/animals/Myna Bird.fbx. Never touches the archive.
Builds skeleton: root, body, neck, head, jaw, tail fan, L/R shoulder/elbow/wrist/hand + 4 feather bones,
L/R leg/ankle/toes. Binds max-4 weights and renders closed-wing check before writing any clips.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1 :]
SRC_FBX = os.path.abspath(argv[0])
OUT_DIR = Path(argv[1]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLOSED_ONLY_DIR = Path(argv[argv.index("--closed-only") + 1]).resolve() if "--closed-only" in argv else None

TARGET_LEN_M = 0.25  # 25 cm beak tip to tail tip


def load_and_normalize(fbx_path: str):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=fbx_path)
    for o in list(bpy.data.objects):
        if o.type == "MESH" and o.name.lower() == "cube":
            bpy.data.objects.remove(o, do_unlink=True)
    mesh = next(o for o in bpy.data.objects if o.type == "MESH")
    mesh.name = "MynaBody"

    # Raw FBX faces +X -> rotate -90 deg around Z so it faces -Y (GLB +Z)
    rot = Matrix.Rotation(math.radians(-90.0), 4, "Z")
    pts = [rot @ (mesh.matrix_world @ v.co) for v in mesh.data.vertices]
    body_len = max(max(p.y for p in pts) - min(p.y for p in pts), 0.1)
    scale = TARGET_LEN_M / body_len
    min_z = min(p.z for p in pts)
    mid_x = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
    mid_y = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))

    mesh.matrix_world = Matrix.Scale(scale, 4) @ Matrix.Translation(Vector((-mid_x, -mid_y, -min_z))) @ rot @ mesh.matrix_world
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # TEXCOORD_1.x = 0 (no fur shells on birds)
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
    return mesh


def build_rig(mesh):
    """Build articulated Myna skeleton with shoulder/elbow/wrist/hand + 4 feather bones per wing."""
    arm_data = bpy.data.armatures.new("Myna")
    arm = bpy.data.objects.new("Myna", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def bone(name: str, head, tail, parent: str | None = None):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent:
            b.parent = eb[parent]
        return b

    # Core spine / head / jaw / tail fan
    bone("root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.04))
    bone("body", (0.0, 0.02, 0.095), (0.0, -0.04, 0.115), "root")
    bone("neck", (0.0, -0.04, 0.115), (0.0, -0.075, 0.132), "body")
    bone("head", (0.0, -0.075, 0.132), (0.0, -0.105, 0.140), "neck")
    bone("jaw", (0.0, -0.098, 0.130), (0.0, -0.125, 0.122), "head")
    bone("tail", (0.0, 0.055, 0.078), (0.0, 0.085, 0.058), "body")
    for i, ang in enumerate((-28.0, -14.0, 0.0, 14.0, 28.0)):
        r = math.radians(ang)
        bone(f"tail_f{i}", (0.008 * math.sin(r), 0.075, 0.068), (0.045 * math.sin(r), 0.125, 0.045), "tail")

    # Legs + toes
    for side, s in ((".L", 1.0), (".R", -1.0)):
        bone("thigh" + side, (0.020 * s, 0.015, 0.078), (0.022 * s, 0.020, 0.042), "body")
        bone("ankle" + side, (0.022 * s, 0.020, 0.042), (0.022 * s, 0.002, 0.015), "thigh" + side)
        bone("toe_mid" + side, (0.022 * s, 0.002, 0.015), (0.022 * s, -0.028, 0.005), "ankle" + side)
        bone("toe_back" + side, (0.022 * s, 0.002, 0.015), (0.022 * s, 0.025, 0.005), "ankle" + side)

        # Wing chain matching the raised open V-pose of Myna Bird.fbx
        bone("shoulder" + side, (0.024 * s, -0.025, 0.118), (0.048 * s, -0.015, 0.145), "body")
        bone("elbow" + side, (0.048 * s, -0.015, 0.145), (0.078 * s, -0.005, 0.178), "shoulder" + side)
        bone("wrist" + side, (0.078 * s, -0.005, 0.178), (0.105 * s, 0.002, 0.212), "elbow" + side)
        bone("hand" + side, (0.105 * s, 0.002, 0.212), (0.125 * s, 0.010, 0.238), "wrist" + side)
        # 4 primary/secondary feather bones fanned along trailing edge
        bone("feather0" + side, (0.055 * s, 0.012, 0.145), (0.058 * s, 0.058, 0.130), "elbow" + side)
        bone("feather1" + side, (0.078 * s, 0.015, 0.175), (0.088 * s, 0.062, 0.158), "wrist" + side)
        bone("feather2" + side, (0.100 * s, 0.016, 0.205), (0.118 * s, 0.058, 0.188), "hand" + side)
        bone("feather3" + side, (0.118 * s, 0.016, 0.228), (0.135 * s, 0.048, 0.222), "hand" + side)

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def point_to_segment_dist(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    l2 = ab.length_squared
    if l2 < 1e-10:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / l2))
    return (p - (a + ab * t)).length


def bind_weights(arm, mesh) -> None:
    me = mesh.data
    bones = [b for b in arm.data.bones if b.name != "root"]
    segs = [(b.name, b.head_local.copy(), b.tail_local.copy()) for b in bones]
    mesh.vertex_groups.clear()
    vg_map = {b.name: mesh.vertex_groups.new(name=b.name) for b in arm.data.bones}

    for v in me.vertices:
        p = v.co
        dists = []
        for name, a, b in segs:
            if abs(p.x) > 0.012:
                if name.endswith(".L") and p.x < 0.0:
                    continue
                if name.endswith(".R") and p.x > 0.0:
                    continue
            d = point_to_segment_dist(p, a, b)
            dists.append((d, name))
        dists.sort(key=lambda x: x[0])
        top = dists[:4]
        raw = [(name, 1.0 / (max(d, 0.001) ** 3.0)) for d, name in top]
        tot = sum(w for _, w in raw) or 1.0
        for name, w in raw:
            if w / tot > 0.005:
                vg_map[name].add([v.index], w / tot, "REPLACE")

    amod = mesh.modifiers.new("Armature", "ARMATURE")
    amod.object = arm
    mesh.parent = arm
    print(f"[K2] Bound {len(me.vertices)} verts across {len(arm.data.bones)} bones (<=4 influences).")


def render_closed_check(arm, mesh, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Attempt folding the raised fused V-wing down & back against the flank
    rm = {}
    for side, s in ((".L", 1.0), (".R", -1.0)):
        rm["shoulder" + side] = Euler((math.radians(-18.0), math.radians(-58.0 * s), math.radians(-26.0 * s)))
        rm["elbow" + side] = Euler((math.radians(12.0), math.radians(18.0 * s), math.radians(64.0 * s)))
        rm["wrist" + side] = Euler((math.radians(-8.0), math.radians(10.0 * s), math.radians(-78.0 * s)))
        rm["hand" + side] = Euler((0.0, 0.0, math.radians(-30.0 * s)))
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

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0, 0, 0))
    plane = bpy.context.object
    pm = bpy.data.materials.new("Ground")
    pm.diffuse_color = (0.30, 0.36, 0.25, 1.0)
    plane.data.materials.append(pm)

    center = Vector((0.0, 0.0, 0.11))
    cam_d = bpy.data.cameras.new("Cam")
    cam_o = bpy.data.objects.new("Cam", cam_d)
    scn.collection.objects.link(cam_o)
    scn.camera = cam_o
    cam_d.lens = 50.0
    cam_d.clip_start = 0.005

    for name, loc in [
        ("side", Vector((0.48, 0.0, 0.16))),
        ("front", Vector((0.0, -0.48, 0.14))),
        ("top34", Vector((0.36, -0.32, 0.36))),
    ]:
        cam_o.location = loc
        cam_o.rotation_euler = (center - loc).to_track_quat("-Z", "Y").to_euler()
        scn.render.filepath = str(out_dir / f"k2_myna_closed_{name}.png")
        bpy.ops.render.render(write_still=True)
        print(f"[K2] Rendered closed-wing check: {scn.render.filepath}")


def main() -> int:
    mesh = load_and_normalize(SRC_FBX)
    arm = build_rig(mesh)
    bind_weights(arm, mesh)
    if CLOSED_ONLY_DIR is not None:
        render_closed_check(arm, mesh, CLOSED_ONLY_DIR)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
