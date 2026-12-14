"""Inspect Street Lights Pack A1 and export one arm lamp as portable mesh JSON.

Run with Blender 5.3 in background mode.  The FBX importer is intentionally kept
inside this small script so the generated JSON has no Blender-specific schema.
"""
import argparse
import json
from pathlib import Path
import sys

import bpy


DEFAULT_ROOT = Path(r"E:\3d model_arsiv\lights\Street_Lights_Pack_A1")
DEFAULT_OUT = Path("docs/dev/.captures/street_light_mesh.json")


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def import_fbx(path):
    bpy.ops.import_scene.fbx(filepath=str(path), automatic_bone_orientation=False)
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def inspect(path):
    clear_scene()
    objects = import_fbx(path)
    for material in bpy.data.materials:
        print("MATERIAL", material.name, "nodes", [n.bl_idname for n in material.node_tree.nodes] if material.use_nodes else [])
    print("MODEL", path.name)
    for obj in objects:
        obj.data.update()
        print("OBJECT", obj.name, "verts", len(obj.data.vertices), "faces", len(obj.data.polygons),
              "bounds", [round(v, 4) for v in obj.dimensions],
              "materials", [m.name for m in obj.data.materials if m])


def classify(material_name):
    if material_name == "Light":
        return "bulb"
    if material_name == "Street_Light_Glass":
        return "glass"
    return "body"


def export(path, out):
    clear_scene()
    objects = import_fbx(path)
    parts = {"body": [], "glass": [], "bulb": []}
    all_positions = []
    for obj in objects:
        mesh = obj.data
        mesh.calc_loop_triangles()
        uv_layer = mesh.uv_layers.active.data if mesh.uv_layers.active else None
        grouped = {"body": [], "glass": [], "bulb": []}
        for tri in mesh.loop_triangles:
            mat = mesh.materials[tri.material_index] if tri.material_index < len(mesh.materials) else None
            part = classify(mat.name if mat else "")
            grouped[part].append(tri)
        for part, triangles in grouped.items():
            if not triangles:
                continue
            verts, normals, uvs, indices = [], [], [], []
            for tri in triangles:
                for loop_index in tri.loops:
                    loop = mesh.loops[loop_index]
                    vertex = mesh.vertices[loop.vertex_index]
                    co = obj.matrix_world @ vertex.co
                    no = (obj.matrix_world.to_3x3() @ loop.normal).normalized()
                    uv = uv_layer[loop_index].uv if uv_layer else (0.0, 0.0)
                    # FBX arrives with Blender Z-up. Convert to engine Y-up.
                    verts.append([float(co.x), float(co.z), float(-co.y)])
                    normals.append([float(no.x), float(no.z), float(-no.y)])
                    uvs.append([round(float(uv.x), 6), round(float(uv.y), 6)])
                    indices.append(len(indices))
            parts[part].append({"name": obj.name, "material": "Light" if part == "bulb" else
                                ("Street_Light_Glass" if part == "glass" else "Street_Light_A"),
                                "positions": verts, "normals": normals, "uvs": uvs,
                                "indices": indices})
            all_positions.extend(verts)
    min_y = min(p[1] for p in all_positions)
    base = [p for p in all_positions if p[1] <= min_y + 0.12]
    cx = (min(p[0] for p in base) + max(p[0] for p in base)) * 0.5
    cz = (min(p[2] for p in base) + max(p[2] for p in base)) * 0.5
    for entries in parts.values():
        for entry in entries:
            entry["positions"] = [[round(v[0] - cx, 6), round(v[1] - min_y, 6),
                                    round(v[2] - cz, 6)] for v in entry["positions"]]
    result = {"parts": [p for key in ("body", "glass", "bulb") for p in parts[key]]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    print("EXPORTED", out, "parts", len(result["parts"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", type=str, default="Street_Light_A_05.fbx")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    folder = args.root / "Street_Lights_Pack_A1_fbx"
    for path in sorted(folder.glob("Street_Light_A_*.fbx")):
        inspect(path)
    chosen = folder / args.model
    if not chosen.is_file():
        raise FileNotFoundError(chosen)
    export(chosen, args.out)


if __name__ == "__main__":
    main()
