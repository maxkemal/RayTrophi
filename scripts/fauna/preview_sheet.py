#!/usr/bin/env python3
"""Living World M8: furred contact-sheet preview generator for any animal GLB.

Reuses scripts/fauna/fur_shells.py and scripts/fauna/shot.py.
Renders every clip in the GLB x N frames (default 3) with shell fur and stitches
them into a single PNG contact sheet (rows = clips, cols = frames).

Usage:
  python scripts/fauna/preview_sheet.py RayTrophiStudio/assets/fauna/models/red_deer.glb \
         --out "%TEMP%/rt_fauna_preview/sheet_red_deer.png"
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BLENDER_CANDIDATES = [
    r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
    "blender",
]

INNER_SCRIPT = r'''
import json, os, sys
from pathlib import Path
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
glb_path, out_dir, meta_path = argv[0], argv[1], argv[2]
scripts_dir = os.path.dirname(os.path.abspath(meta_path)) if False else argv[3]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb_path)

arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
if arm is None:
    raise RuntimeError(f"No armature found in {glb_path}")
arm.name = "Deer"

meshes = [o for o in bpy.data.objects if o.type == "MESH"]
if not meshes:
    raise RuntimeError(f"No mesh found in {glb_path}")
body = max(meshes, key=lambda o: len(o.data.vertices))

# Identify the real Fur UV layer by name or by max u <= 0.25 (metres), never by guessing slot order.
uvs = body.data.uv_layers
if len(uvs) >= 2:
    # Detect which UV layer stores small metre-scale fur lengths (max u < 0.35 and v ~ 0)
    fur_idx = -1
    for idx, layer in enumerate(uvs):
        if "fur" in layer.name.lower():
            fur_idx = idx
            break
    if fur_idx < 0:
        scores = []
        for idx, layer in enumerate(uvs):
            us = [layer.data[k].uv.x for k in range(0, len(layer.data), max(1, len(layer.data) // 128))]
            vs = [abs(layer.data[k].uv.y) for k in range(0, len(layer.data), max(1, len(layer.data) // 128))]
            scores.append((max(vs) + max(0.0, max(us) - 0.35), idx))
        fur_idx = min(scores)[1]
    color_idx = 0 if fur_idx != 0 else 1
    uvs[color_idx].name = "UVMap"
    uvs[fur_idx].name = "Fur"
elif len(uvs) == 1:
    uvs[0].name = "UVMap"
    uvs.new(name="Fur")
if "UVMap" in uvs:
    uvs.active = uvs["UVMap"]

# Apply armature scale onto world mesh copy so fur_shells.py (local-space vertices) matches scaled variants.
if (arm.scale - Vector((1.0, 1.0, 1.0))).length > 1e-4:
    # Keep clip visual scale exact by multiplying fur shell object matrix after each shells() call.
    body_world_mat = body.matrix_world.copy()
else:
    body_world_mat = None

# Ensure body material's base-color image texture node is named 'color'.
for slot in body.material_slots:
    mat = slot.material
    if not mat or not mat.use_nodes:
        continue
    nt = mat.node_tree
    bs = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bs and bs.inputs["Base Color"].is_linked:
        src = bs.inputs["Base Color"].links[0].from_node
        if src.type == "TEX_IMAGE":
            src.name = "color"
    elif bs and not any(n.name == "color" for n in nt.nodes):
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.name = "color"
        img = bpy.data.images.new("fallback_coat", width=4, height=4)
        col = list(bs.inputs["Base Color"].default_value)
        img.pixels.foreach_set(col * 16)
        tex.image = img
        nt.links.new(tex.outputs[0], bs.inputs["Base Color"])

# Make sure the main skin/body material (most polygons, not antler/eye) is slot 0 (fur_shells reads materials[0]).
if body.data.materials and len(body.data.materials) > 1:
    counts = [0] * len(body.data.materials)
    for p in body.data.polygons:
        if 0 <= p.material_index < len(counts):
            counts[p.material_index] += 1
    def _is_skin(idx: int) -> int:
        m = body.data.materials[idx]
        nm = (m.name if m else "").lower()
        bad = ("antler" in nm) or ("eye" in nm) or ("horn" in nm) or ("claw" in nm)
        has_tex = bool(m and m.use_nodes and any(n.name == "color" for n in m.node_tree.nodes))
        return (0 if bad else 1, 1 if has_tex else 0, counts[idx])
    best = max(range(len(body.data.materials)), key=_is_skin)
    if best != 0:
        body.data.materials[0], body.data.materials[best] = body.data.materials[best], body.data.materials[0]
        for p in body.data.polygons:
            if p.material_index == 0:
                p.material_index = best
            elif p.material_index == best:
                p.material_index = 0

clips = sorted(a.name for a in bpy.data.actions)
if os.environ.get("CLIPS"):
    wanted = [c.strip() for c in os.environ["CLIPS"].split(",") if c.strip()]
    clips = [c for c in wanted if c in clips]
if not clips:
    raise RuntimeError(f"No matching actions in {glb_path}")

# Auto-frame camera using the first idle/non-rest clip bounding box.
scn = bpy.context.scene
ref_clip = "idle" if "idle" in clips else clips[0]
act = bpy.data.actions[ref_clip]
arm.animation_data.action = act
if act.slots:
    arm.animation_data.action_slot = act.slots[0]
scn.frame_set(int(act.frame_range[0]))
dg = bpy.context.evaluated_depsgraph_get()
eb = body.evaluated_get(dg)
me = eb.to_mesh()
me.transform(eb.matrix_world)
xs = [v.co.x for v in me.vertices]
ys = [v.co.y for v in me.vertices]
zs = [v.co.z for v in me.vertices]
eb.to_mesh_clear()

cx = 0.5 * (min(xs) + max(xs))
cy = 0.5 * (min(ys) + max(ys))
cz = 0.5 * (min(zs) + max(zs))
span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 0.3)

os.environ["CLIPS"] = ",".join(clips)
os.environ["ZOOM"] = f"{span * 1.18:.4f}"
os.environ["CZ"] = f"{cz * 0.90:.4f}"
os.environ["TY"] = f"{cy:.4f}"

# Write clip metadata for contact sheet stitching
Path(meta_path).write_text(json.dumps({"clips": clips, "n": int(os.environ.get("N", "3"))}), encoding="utf-8")

# Reuse fur_shells.py (which reuses shot.py) directly!
fur_script = os.path.join(scripts_dir, "fur_shells.py")
sys.argv = [fur_script, "--", out_dir]
old_file = globals().get("__file__")
globals()["__file__"] = fur_script
with open(fur_script, "r", encoding="utf-8") as fh:
    fur_code = fh.read()
# Ensure fur shell object inherits body world transform for scaled variants (red_deer_female, roe_deer)
fur_code = fur_code.replace(
    "fo.visible_shadow=False;",
    "fo.visible_shadow=False; fo.matrix_world=body.matrix_world.copy();",
)
# Also clamp fur length and skip non-body materials (e.g., Deer_Antler)
fur_code = fur_code.replace(
    "F=[p for p in me.polygons if max(L[v] for v in p.vertices)>.0015]",
    "F=[p for p in me.polygons if p.material_index==0 and max(L[v] for v in p.vertices)>.0015]",
)
fur_code = fur_code.replace(
    "L[v]=max(L[v],fu[i].uv[0])",
    "L[v]=max(L[v],min(fu[i].uv[0], 0.095))",
)
exec(compile(fur_code, fur_script, "exec"), globals())
if old_file is not None:
    globals()["__file__"] = old_file
'''


def find_blender() -> str:
    for c in BLENDER_CANDIDATES:
        if os.path.isfile(c) or shutil.which(c):
            return c
    raise FileNotFoundError("Could not find Blender executable.")


def stitch_contact_sheet(tiles_dir: Path, clips: list[str], n: int, out_png: Path, title: str) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        # Pure numpy/Blender fallback shouldn't be needed on Windows dev box with Pillow
        raise RuntimeError("Pillow (PIL) is required to stitch contact sheets.")

    sample = None
    for cl in clips:
        p = tiles_dir / f"s_{cl}_0.png"
        if p.exists():
            sample = Image.open(p)
            break
    if sample is None:
        raise RuntimeError(f"No rendered tiles found in {tiles_dir}")

    tw, th = sample.size
    header_h = 46
    label_w = 110
    sheet_w = label_w + tw * n
    sheet_h = header_h + th * len(clips)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 8), title, fill=(235, 240, 245))
    for i in range(n):
        draw.text((label_w + i * tw + tw // 2 - 22, 26), f"frame {i}", fill=(180, 190, 205))

    for row, cl in enumerate(clips):
        y = header_h + row * th
        draw.text((12, y + th // 2 - 6), cl, fill=(220, 226, 235))
        for col in range(n):
            tile_path = tiles_dir / f"s_{cl}_{col}.png"
            if tile_path.exists():
                im = Image.open(tile_path).convert("RGB")
                sheet.paste(im, (label_w + col * tw, y))
            else:
                draw.rectangle([label_w + col * tw, y, label_w + (col + 1) * tw - 1, y + th - 1], outline=(200, 60, 60))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", help="Path to input GLB model")
    parser.add_argument("--out", required=True, help="Output contact-sheet PNG path")
    parser.add_argument("--clips", default="", help="Optional comma-separated clip list (default: all)")
    parser.add_argument("--n", type=int, default=3, help="Frames per clip (default: 3)")
    parser.add_argument("--shells", type=int, default=12, help="Fur shell count (default: 12)")
    parser.add_argument("--tile-w", type=int, default=320, help="Tile width in pixels")
    parser.add_argument("--tile-h", type=int, default=240, help="Tile height in pixels")
    parser.add_argument("--az", type=float, default=90.0, help="Camera azimuth degrees (90 = side)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    glb_path = Path(args.glb).resolve()
    out_png = Path(args.out).resolve()
    scripts_dir = Path(__file__).resolve().parent
    blender = find_blender()

    with tempfile.TemporaryDirectory(prefix="rt_preview_sheet_") as tmp:
        tmp_path = Path(tmp)
        inner_py = tmp_path / "run_sheet.py"
        meta_json = tmp_path / "meta.json"
        inner_py.write_text(INNER_SCRIPT, encoding="utf-8")

        env = os.environ.copy()
        env["N"] = str(args.n)
        env["SHELLS"] = str(args.shells)
        env["W"] = str(args.tile_w)
        env["H"] = str(args.tile_h)
        env["AZ"] = str(args.az)
        if args.clips:
            env["CLIPS"] = args.clips

        cmd = [
            blender,
            "-b",
            "--factory-startup",
            "-P",
            str(inner_py),
            "--",
            str(glb_path),
            str(tmp_path),
            str(meta_json),
            str(scripts_dir),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-2000:], file=sys.stderr)
            print(res.stderr[-2000:], file=sys.stderr)
            return res.returncode

        import json
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        title = f"{glb_path.name}  ({len(meta['clips'])} clips x {meta['n']} frames, {args.shells} fur shells)"
        stitch_contact_sheet(tmp_path, meta["clips"], meta["n"], out_png, title)

    dt = time.perf_counter() - t0
    print(f"SHEET {out_png} ({out_png.stat().st_size // 1024} KB) in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
