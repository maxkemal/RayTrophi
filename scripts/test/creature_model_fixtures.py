#!/usr/bin/env python3
"""Generate small, deterministic rigged glTF fixtures for creature-model tests."""

from __future__ import annotations

import argparse
import base64
import json
import math
import struct
from pathlib import Path
from typing import Iterable, Sequence


class BinaryBuffer:
    def __init__(self) -> None:
        self.data = bytearray()

    def add(self, values: Iterable[float], fmt: str) -> tuple[int, int]:
        self.data.extend(b"\0" * ((4 - len(self.data) % 4) % 4))
        start = len(self.data)
        packed = struct.pack("<" + fmt, *values)
        self.data.extend(packed)
        return start, len(packed)


def box_mesh(width: float, height: float, depth: float) -> tuple[list[tuple[float, float, float]], list[int]]:
    x, y, z = width / 2.0, height / 2.0, depth / 2.0
    vertices = [
        (-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z),
        (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z),
    ]
    triangles = [
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2,
        0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
    ]
    return vertices, triangles


def append_box(vertices: list[tuple[float, float, float]], indices: list[int],
               width: float, height: float, depth: float,
               center: tuple[float, float, float]) -> int:
    base = len(vertices)
    box_vertices, box_indices = box_mesh(width, height, depth)
    vertices.extend((x + center[0], y + center[1], z + center[2]) for x, y, z in box_vertices)
    indices.extend(base + index for index in box_indices)
    return base


def quadruped_mesh() -> tuple[list[tuple[float, float, float]], list[int], set[int]]:
    vertices: list[tuple[float, float, float]] = []
    indices: list[int] = []
    animated: set[int] = set()
    # Put the four feet first so vertex zero is a translated, fully weighted tip.
    for x in (-0.43, 0.43):
        for z in (-0.23, 0.23):
            base = append_box(vertices, indices, 0.20, 0.75, 0.20, (x, 0.12, z))
            animated.update(base + i for i in (0, 1, 4, 5))
    append_box(vertices, indices, 1.25, 0.75, 0.62, (0.0, 0.72, 0.0))
    return vertices, indices, animated


def winged_mesh() -> tuple[list[tuple[float, float, float]], list[int], set[int]]:
    # Wings begin at the body's side and extend outward without overlapping it.
    vertices = [
        (-1.35, 0.20, -0.24), (-1.35, 0.20, 0.24), (-0.25, 0.20, 0.24), (-0.25, 0.20, -0.24),
        (1.35, 0.20, -0.24), (1.35, 0.20, 0.24), (0.25, 0.20, 0.24), (0.25, 0.20, -0.24),
    ]
    triangles = [0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6]
    body_base = len(vertices)
    body_vertices, body_indices = box_mesh(0.5, 0.8, 0.5)
    vertices.extend((x, y + 0.2, z) for x, y, z in body_vertices)
    triangles.extend(body_base + index for index in body_indices)
    return vertices, triangles, {0, 1, 4, 5}


def large_mesh() -> tuple[list[tuple[float, float, float]], list[int]]:
    vertices = []
    columns, rows = 50, 100
    for row in range(rows):
        for column in range(columns):
            vertices.append(((column - 24.5) * 0.04, 0.01 * math.sin(column * 0.3),
                             (row - 49.5) * 0.04))
    indices = []
    for row in range(rows - 1):
        for column in range(columns - 1):
            top_left = row * columns + column
            top_right = top_left + 1
            bottom_left = top_left + columns
            bottom_right = bottom_left + 1
            indices.extend((top_left, bottom_left, top_right, top_right, bottom_left, bottom_right))
    return vertices, indices


def make_fixture(path: Path, vertices: Sequence[tuple[float, float, float]], indices: Sequence[int],
                 clips: Sequence[str], material: tuple[float, float, float, float],
                 animated_indices: set[int] | None = None) -> None:
    animated_indices = animated_indices or {0}
    blob = BinaryBuffer()
    positions = blob.add((value for vertex in vertices for value in vertex), "f" * (len(vertices) * 3))
    normals = blob.add((value for _ in vertices for value in (0.0, 1.0, 0.0)), "f" * (len(vertices) * 3))
    uvs = blob.add((value for i in range(len(vertices)) for value in ((i % 16) / 15.0, (i // 16) % 16 / 15.0)),
                   "f" * (len(vertices) * 2))
    joints = blob.add((value for i in range(len(vertices))
                       for value in ((1, 0, 0, 0) if i in animated_indices else (0, 0, 0, 0))),
                      "B" * (len(vertices) * 4))
    weights = blob.add((value for _ in vertices for value in (1.0, 0.0, 0.0, 0.0)),
                       "f" * (len(vertices) * 4))
    index_data = blob.add(indices, "H" * len(indices))
    inverse_bind = blob.add((value for _ in range(2) for value in (1.0, 0.0, 0.0, 0.0,
                                                                    0.0, 1.0, 0.0, 0.0,
                                                                    0.0, 0.0, 1.0, 0.0,
                                                                    0.0, 0.0, 0.0, 1.0)), "f" * 32)
    times = blob.add((0.0, 0.5, 1.0), "f" * 3)
    translations = blob.add((0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0), "f" * 9)

    views = []
    accessors = []

    def accessor(offset_size: tuple[int, int], component: int, count: int, kind: str,
                 target: int | None = None, minimum: Sequence[float] | None = None,
                 maximum: Sequence[float] | None = None) -> int:
        offset, size = offset_size
        view = {"buffer": 0, "byteOffset": offset, "byteLength": size}
        if target is not None:
            view["target"] = target
        views.append(view)
        entry = {"bufferView": len(views) - 1, "componentType": component,
                 "count": count, "type": kind}
        if minimum is not None:
            entry["min"] = list(minimum)
        if maximum is not None:
            entry["max"] = list(maximum)
        accessors.append(entry)
        return len(accessors) - 1

    position_min = tuple(min(vertex[index] for vertex in vertices) for index in range(3))
    position_max = tuple(max(vertex[index] for vertex in vertices) for index in range(3))
    position_accessor = accessor(positions, 5126, len(vertices), "VEC3", 34962,
                                 position_min, position_max)
    normal_accessor = accessor(normals, 5126, len(vertices), "VEC3", 34962)
    uv_accessor = accessor(uvs, 5126, len(vertices), "VEC2", 34962)
    joints_accessor = accessor(joints, 5121, len(vertices), "VEC4", 34962)
    weights_accessor = accessor(weights, 5126, len(vertices), "VEC4", 34962)
    index_accessor = accessor(index_data, 5123, len(indices), "SCALAR", 34963)
    inverse_accessor = accessor(inverse_bind, 5126, 2, "MAT4")
    time_accessor = accessor(times, 5126, 3, "SCALAR", minimum=(0.0,), maximum=(1.0,))
    translation_accessor = accessor(translations, 5126, 3, "VEC3")

    animations = []
    for clip in clips:
        animations.append({
            "name": clip,
            "extras": {"loop": True, "duration_seconds": 1.0},
            "samplers": [{"input": time_accessor, "output": translation_accessor, "interpolation": "LINEAR"}],
            "channels": [{"sampler": 0, "target": {"node": 2, "path": "translation"}}],
        })

    document = {
        "asset": {"version": "2.0", "generator": "RayTrophi creature model fixtures"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Creature", "mesh": 0, "skin": 0},
            {"name": "RootJoint", "children": [2]},
            {"name": "AnimatedJoint", "translation": [0.0, 0.0, 0.0]},
        ],
        "skins": [{"name": "CreatureRig", "joints": [1, 2], "skeleton": 1,
                    "inverseBindMatrices": inverse_accessor}],
        "meshes": [{"name": "CreatureMesh", "primitives": [{
            "attributes": {"POSITION": position_accessor, "NORMAL": normal_accessor, "TEXCOORD_0": uv_accessor,
                           "JOINTS_0": joints_accessor, "WEIGHTS_0": weights_accessor},
            "indices": index_accessor, "material": 0,
        }]}],
        "materials": [{"name": "CreatureMaterial", "pbrMetallicRoughness": {
            "baseColorFactor": list(material), "metallicFactor": 0.0, "roughnessFactor": 0.8,
        }}],
        "animations": animations,
        "buffers": [{"byteLength": len(blob.data), "uri": "data:application/octet-stream;base64," +
                     base64.b64encode(blob.data).decode("ascii")}],
        "bufferViews": views,
        "accessors": accessors,
    }
    path.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Temporary output directory")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    quadruped_vertices, quadruped_indices, quadruped_animated = quadruped_mesh()
    make_fixture(args.directory / "quadruped.gltf", quadruped_vertices, quadruped_indices,
                 ("idle", "walk"), (0.55, 0.32, 0.16, 1.0), quadruped_animated)
    wing_vertices, wing_indices, wing_animated = winged_mesh()
    make_fixture(args.directory / "winged.gltf", wing_vertices, wing_indices,
                 ("fly", "glide"), (0.20, 0.48, 0.85, 1.0), wing_animated)
    original = json.loads((args.directory / "quadruped.gltf").read_text(encoding="utf-8"))
    for key, value in (("byteLength", 2**32), ("byteOffset", 2**32 - 1)):
        broken = dict(original, bufferViews=[dict(original["bufferViews"][0], **{key: value}),
                                             *original["bufferViews"][1:]])
        (args.directory / (key + ".gltf")).write_text(json.dumps(broken), encoding="utf-8")
    original["animations"][0]["channels"][0]["target"]["node"] = 0
    (args.directory / "unbound.gltf").write_text(json.dumps(original), encoding="utf-8")
    make_fixture(args.directory / "large.gltf", *large_mesh(),
                 ("idle", "walk", "run", "graze", "rest", "alert"), (0.32, 0.62, 0.24, 1.0))


if __name__ == "__main__":
    main()
