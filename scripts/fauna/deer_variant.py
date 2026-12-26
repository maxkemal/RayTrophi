#!/usr/bin/env python3
"""Living World M4: create female red deer GLB variant from red_deer.blend.

Usage (Blender background mode):
  blender --background "E:\\3d model_arsiv\\RayTrophi_hayvanlar\\red_deer\\red_deer.blend" \
          --python scripts/fauna/deer_variant.py -- \
          --out RayTrophiStudio/assets/fauna/models/red_deer_female.glb \
          --preview-dir docs/dev/.captures

Never overwrites the input .blend file.
Removes Deer_Antler faces, caps any resulting holes in the head, trims the neck mane,
scales to 85% height, preserves all animation actions, and exports GLB.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Output GLB path")
    parser.add_argument("--scale", type=float, default=0.85, help="Uniform scale override")
    parser.add_argument("--species-json", default="", help="Optional species JSON to read shoulder_m from")
    parser.add_argument("--base-shoulder", type=float, default=1.15, help="Base model shoulder height (m)")
    parser.add_argument("--neck-slim", type=float, default=0.90, help="Lateral neck slim factor (0.78 for roe deer)")
    parser.add_argument("--coat-mode", choices=("keep", "roe"), default="keep", help="Coat texture mode")
    parser.add_argument("--texture-out", default="", help="Output path for separate coat PNG (when coat-mode=roe)")
    parser.add_argument("--preview-dir", default="", help="Optional temp dir for pose PNGs")
    return parser.parse_args(argv)


def remove_antlers_and_cap_holes(body: bpy.types.Object) -> tuple[int, int]:
    mesh = body.data
    antler_slot = -1
    for i, slot in enumerate(body.material_slots):
        if slot.material and "antler" in slot.material.name.lower():
            antler_slot = i
            break
    if antler_slot < 0:
        print("[M4] No Deer_Antler material slot found; leaving mesh untouched.")
        return 0, 0

    body_slot = 0 if antler_slot != 0 else (1 if len(body.material_slots) > 1 else 0)

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    # Record pre-existing boundary edges so we only cap holes created by antler removal.
    existing_boundary = {e for e in bm.edges if e.is_boundary}

    antler_faces = [f for f in bm.faces if f.material_index == antler_slot]
    removed = len(antler_faces)
    if antler_faces:
        bmesh.ops.delete(bm, geom=antler_faces, context="FACES")

    # Remove loose verts left over from antlers.
    loose_verts = [v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

    # Detect new boundary edges left where antlers attached to the skull.
    new_boundary = [e for e in bm.edges if e.is_boundary and e not in existing_boundary]
    filled_faces = 0
    if new_boundary:
        res = bmesh.ops.holes_fill(bm, edges=new_boundary, sides=0)
        for f in res.get("faces", []):
            f.material_index = body_slot
            f.smooth = True
            filled_faces += 1

    # Remove empty antler material slot and remap indices > antler_slot down by 1.
    if body_slot > antler_slot:
        body_slot -= 1
    for f in bm.faces:
        if f.material_index > antler_slot:
            f.material_index -= 1
        elif f.material_index == antler_slot:
            f.material_index = body_slot

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    # Remove the material slot cleanly via Blender API.
    if 0 <= antler_slot < len(body.material_slots):
        bpy.context.view_layer.objects.active = body
        if body.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.select_all(action="DESELECT")
        body.select_set(True)
        body.active_material_index = antler_slot
        bpy.ops.object.material_slot_remove()

    mesh.update()
    print(f"[M4] Removed {removed} antler faces, capped {filled_faces} hole faces.")
    return removed, filled_faces


def ensure_fur_uv(body: bpy.types.Object, fur_scale: float = 1.0) -> None:
    """Ensure TEXCOORD_1 ('Fur') exists and stores scaled fur length in metres."""
    mesh = body.data
    if "Fur" not in mesh.uv_layers:
        ng = {g.index: g.name for g in body.vertex_groups}

        def base_len(n: str) -> float:
            if n.startswith("Neck") and not n.startswith("NeckFix"):
                return 0.042
            if n in ("Chest", "NeckFix1", "NeckFix2", "ChestL", "ChestR"):
                return 0.026
            if n.startswith("Tail"):
                return 0.035
            if n.startswith(("Pelvis", "Spine")):
                return 0.015
            if "Collarbone" in n:
                return 0.018
            if n in ("LegFL1", "LegFR1", "LegBL1", "LegBR1"):
                return 0.014
            if n in ("LegFL2", "LegFR2", "LegBL2", "LegBR2"):
                return 0.007
            if n in ("LegFL3", "LegFR3", "LegBL3", "LegBR3"):
                return 0.004
            if n.startswith("Ear") or n == "Head":
                return 0.008
            return 0.0

        lengths = [sum(base_len(ng[g.group]) * g.weight for g in v.groups) for v in mesh.vertices]
        uv = mesh.uv_layers.new(name="Fur")
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                vi = mesh.loops[li].vertex_index
                uv.data[li].uv = (lengths[vi] * fur_scale, 0.0)
        if "UVMap" in mesh.uv_layers:
            mesh.uv_layers.active = mesh.uv_layers["UVMap"]
    else:
        uv_layer = mesh.uv_layers["Fur"].data
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                uv_layer[li].uv.x *= fur_scale
    mesh.update()


def paint_roe_coat_png(body: bpy.types.Object, out_png: Path, species_coat: tuple[float, float, float]) -> None:
    """Create a separate reddish-brown roe deer PNG with a white rump patch, preserving hair grain."""
    import numpy as np

    mat = next((m for m in body.data.materials if m and m.node_tree), None)
    if mat is None:
        raise RuntimeError("No textured material found for roe coat recoloring")
    nt = mat.node_tree
    tex_node = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.name == "color"), None)
    if tex_node is None:
        tex_node = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image), None)
    if tex_node is None or tex_node.image is None:
        raise RuntimeError("No source base color image found on deer material")

    src_img = tex_node.image
    w, h = src_img.size[0], src_img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    src_img.pixels.foreach_get(buf)
    rgba = buf.reshape((h, w, 4))

    # Keep micro hair grain contrast from original luminance (centered around 1.0)
    rgb = rgba[:, :, :3]
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    med = float(np.median(lum[lum > 0.02])) if np.any(lum > 0.02) else 0.25
    grain = np.clip(lum / max(med, 1e-4), 0.72, 1.32)

    # Uniform rich reddish-brown summer roe coat preserving fine hair grain
    coat = np.array(species_coat, dtype=np.float32)
    coat_srgb = np.clip(np.power(np.clip(coat, 0.0, 1.0), 1.0 / 2.2) * np.array([0.88, 0.68, 0.50], dtype=np.float32), 0.0, 1.0)
    new_rgb = np.clip(coat_srgb[None, None, :] * grain[:, :, None], 0.0, 1.0)

    # Paint soft-edged white rump patch ("beyaz ayna") only on the rear face of the rump
    mesh = body.data
    uv_layer = mesh.uv_layers.active.data
    ys = [v.co.y for v in mesh.vertices]
    y_max = max(ys)
    y_min = min(ys)
    y_thresh = y_max - 0.075 * (y_max - y_min)
    zs = [v.co.z for v in mesh.vertices]
    z_max = max(zs)
    z_min = min(zs)
    z_lo = z_min + 0.48 * (z_max - z_min)
    z_hi = z_min + 0.78 * (z_max - z_min)

    rump_mask = np.zeros((h, w), dtype=np.float32)
    for poly in mesh.polygons:
        c = poly.center
        # Only rear-facing rump polygons near the tail mirror
        if c.y >= y_thresh and z_lo <= c.z <= z_hi and abs(c.x) <= 0.13 and poly.normal.y > 0.35:
            us = [uv_layer[li].uv.x for li in poly.loop_indices]
            vs = [uv_layer[li].uv.y for li in poly.loop_indices]
            x0 = max(0, int(min(us) * w) - 2)
            x1 = min(w, int(max(us) * w) + 3)
            y0 = max(0, int(min(vs) * h) - 2)
            y1 = min(h, int(max(vs) * h) + 3)
            if x1 > x0 and y1 > y0:
                rump_mask[y0:y1, x0:x1] = 1.0

    for _ in range(5):
        p = np.pad(rump_mask, 3, mode="edge")
        rump_mask = (
            p[:-6, 3:-3] + p[6:, 3:-3] + p[3:-3, :-6] + p[3:-3, 6:] + p[3:-3, 3:-3] * 2.0
        ) / 6.0
    rump_mask = np.clip(rump_mask, 0.0, 1.0)
    white_rump = np.array([0.93, 0.90, 0.84], dtype=np.float32) * np.clip(0.86 + 0.14 * grain, 0.75, 1.0)[:, :, None]
    final_rgb = new_rgb * (1.0 - rump_mask[:, :, None]) + white_rump * rump_mask[:, :, None]

    out_png.parent.mkdir(parents=True, exist_ok=True)
    new_img = bpy.data.images.new("roe_deer_color", width=w, height=h, alpha=False, float_buffer=False)
    new_img.colorspace_settings.name = "sRGB"
    out_rgba = np.ones((h, w, 4), dtype=np.float32)
    out_rgba[:, :, :3] = np.clip(final_rgb, 0.0, 1.0)
    new_img.pixels.foreach_set(out_rgba.ravel())
    new_img.filepath_raw = str(out_png)
    new_img.file_format = "PNG"
    new_img.save()
    new_img.pack()
    tex_node.image = new_img
    print(f"[M7] Painted separate roe deer coat PNG: {out_png} ({w}x{h}, rump_px={int((rump_mask > 0.3).sum())})")


def trim_neck_mane(body: bpy.types.Object, slim_factor: float = 0.90) -> int:
    """Shorten neck mane fur length (if a UV/second layer stores it) and slim neck slightly."""
    mesh = body.data
    neck_vg_indices = {
        vg.index for vg in body.vertex_groups if "neck" in vg.name.lower() or "mane" in vg.name.lower()
    }
    if not neck_vg_indices:
        print("[M4] No neck vertex groups found; skipping mane trim.")
        return 0

    neck_verts: set[int] = set()
    for v in mesh.vertices:
        w = sum(g.weight for g in v.groups if g.group in neck_vg_indices)
        if w > 0.25:
            neck_verts.add(v.index)

    # Slim neck mane fur attribute in second UV layer if present.
    trimmed_uv = 0
    if len(mesh.uv_layers) > 1:
        uv_layer = mesh.uv_layers[1].data
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                vi = mesh.loops[li].vertex_index
                if vi in neck_verts:
                    uv = uv_layer[li].uv
                    uv.x *= 0.45
                    trimmed_uv += 1

    # Gently pull lower-neck mane vertices inward toward the neck centroid line.
    if neck_verts:
        ys = [mesh.vertices[i].co.x for i in neck_verts]
        cx = sum(ys) / len(ys)
        for i in neck_verts:
            co = mesh.vertices[i].co
            co.x = cx + (co.x - cx) * slim_factor

    mesh.update()
    print(f"[M4] Trimmed neck mane on {len(neck_verts)} verts (uv_loops={trimmed_uv}).")
    return len(neck_verts)


def ensure_nla_tracks(armature: bpy.types.Object) -> list[str]:
    names: list[str] = []
    if not armature.animation_data:
        armature.animation_data_create()
    ad = armature.animation_data
    # Clear existing tracks to avoid duplicates in export.
    while ad.nla_tracks:
        ad.nla_tracks.remove(ad.nla_tracks[0])
    for act in sorted(bpy.data.actions, key=lambda a: a.name):
        track = ad.nla_tracks.new()
        track.name = act.name
        start = int(act.frame_range[0])
        track.strips.new(act.name, start, act)
        track.mute = False
        names.append(act.name)
    print(f"[M4] Packed {len(names)} actions onto NLA tracks: {names}")
    return names


def render_previews(preview_dir: Path, armature: bpy.types.Object) -> None:
    preview_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 640
    scene.render.resolution_y = 480
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene.display, "shading"):
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "MATERIAL"

    # Temporary camera focused on the female deer (3/4 front-side view).
    cam_data = bpy.data.cameras.new("M4_TempCam")
    cam_obj = bpy.data.objects.new("M4_TempCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.location = Vector((2.6, -2.6, 1.35))
    direction = Vector((0.0, 0.0, 0.72)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    for pose_name in ("idle", "walk", "rest"):
        act = bpy.data.actions.get(pose_name)
        if not act:
            continue
        armature.animation_data.action = act
        mid_frame = int((act.frame_range[0] + act.frame_range[1]) * 0.5)
        scene.frame_set(mid_frame)
        out_png = preview_dir / f"m4_female_{pose_name}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        print(f"[M4] Rendered preview: {out_png}")

    scene.camera = None
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data, do_unlink=True)


def main() -> int:
    args = parse_args()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    armature = bpy.data.objects.get("Deer")
    body = bpy.data.objects.get("DeerBody")
    if armature is None or body is None:
        raise RuntimeError("Expected 'Deer' armature and 'DeerBody' mesh in red_deer.blend")

    scale = args.scale
    species_coat = (0.46, 0.27, 0.14)
    if args.species_json:
        import json
        sp = json.loads(Path(args.species_json).read_text(encoding="utf-8"))
        if "shoulder_m" in sp and args.base_shoulder > 0:
            scale = float(sp["shoulder_m"]) / float(args.base_shoulder)
        if "look" in sp and isinstance(sp["look"].get("coat"), list) and len(sp["look"]["coat"]) == 3:
            species_coat = tuple(float(c) for c in sp["look"]["coat"])
        print(f"[M7] Loaded species {sp.get('id')}: scale={scale:.4f} (shoulder={sp.get('shoulder_m')}m), coat={species_coat}")

    remove_antlers_and_cap_holes(body)
    ensure_fur_uv(body, fur_scale=scale)
    trim_neck_mane(body, slim_factor=args.neck_slim)

    if args.coat_mode == "roe":
        tex_out = Path(args.texture_out).resolve() if args.texture_out else out_path.with_name("roe_deer_color.png")
        paint_roe_coat_png(body, tex_out, species_coat)

    # Apply uniform scale on the root armature.
    armature.scale = (scale, scale, scale)
    bpy.context.view_layer.update()

    ensure_nla_tracks(armature)

    if args.preview_dir:
        render_previews(Path(args.preview_dir).resolve(), armature)

    # Clear active action so NLA tracks export cleanly as individual clips.
    armature.animation_data.action = None
    bpy.ops.object.select_all(action="DESELECT")
    armature.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = armature

    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_skins=True,
        export_animations=True,
        export_nla_strips=True,
        export_nla_strips_merged_animation_name="",
        export_def_bones=False,
    )
    print(f"[M4] Exported female GLB: {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
