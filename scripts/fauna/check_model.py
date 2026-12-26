#!/usr/bin/env python3
"""Living World M3: pure-Python GLB model checker (no Blender, no external deps).

Checks:
  - Missing canonical clips (idle, walk, run, graze, rest, alert, fly, glide, swim)
  - Open edges (welded by position to avoid false hits on UV seams)
  - Per-vertex joint weight sum (|sum - 1.0| > 1e-3) and >4 bone influences
  - Fur length range (TEXCOORD_1.x min/max if present)
  - Vertices sinking below ground (y < -0.005 m) per clip and sampled frame (LBS)
  - Loop start/end difference per clip (max vertex position delta)
  - Foot sliding estimate on walk/run (optionally compared against --stride)
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any

CANONICAL_CLIPS = ("idle", "walk", "run", "graze", "rest", "alert", "fly", "glide", "swim")

FAMILY_RULES: dict[str, dict[str, Any]] = {
    "arthropod": {"budgets": (8500, 700, 80), "required_clips": ("idle",)},
    "fish": {"budgets": (4000, 600, 60), "required_clips": ("idle", "swim")},
    "quadruped": {"budgets": (16000, 5000, 1500), "required_clips": ("idle",)},
    "bird": {"budgets": (15000, 1100, 60), "required_clips": ("idle", "fly")},
    "amphibian": {"budgets": (16000, 5000, 1500), "required_clips": ("idle",)},
    "reptile": {"budgets": (16000, 5000, 1500), "required_clips": ("idle",)},
}

COMPONENT_TYPES = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}

TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def load_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError("file too small to be a GLB")
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"unsupported GLB header magic={hex(magic)} version={version}")
    offset = 12
    gltf: dict[str, Any] | None = None
    blob = b""
    while offset + 8 <= min(len(data), total_len):
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            blob = chunk
    if gltf is None:
        raise ValueError("GLB missing JSON chunk")
    return gltf, blob


def read_accessor(gltf: dict[str, Any], blob: bytes, acc_idx: int) -> list[tuple[float | int, ...]]:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    count = int(acc["count"])
    comp_fmt, comp_size = COMPONENT_TYPES[acc["componentType"]]
    num_comp = TYPE_COUNTS[acc["type"]]
    normalized = bool(acc.get("normalized", False))
    base = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", comp_size * num_comp))
    fmt = "<" + comp_fmt * num_comp
    out: list[tuple[float | int, ...]] = []
    norm_div = 1.0
    if normalized:
        if comp_fmt == "B":
            norm_div = 255.0
        elif comp_fmt == "H":
            norm_div = 65535.0
        elif comp_fmt == "b":
            norm_div = 127.0
        elif comp_fmt == "h":
            norm_div = 32767.0
    for i in range(count):
        vals = struct.unpack_from(fmt, blob, base + i * stride)
        if normalized:
            vals = tuple(max(-1.0, float(v) / norm_div) for v in vals)
        out.append(vals)
    return out


# ---- Minimal 4x4 matrix math (column-major glTF convention) ----

def mat4_identity() -> list[float]:
    return [1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0]


def mat4_mul(a: list[float], b: list[float]) -> list[float]:
    out = [0.0] * 16
    for col in range(4):
        for row in range(4):
            out[col * 4 + row] = (
                a[0 * 4 + row] * b[col * 4 + 0]
                + a[1 * 4 + row] * b[col * 4 + 1]
                + a[2 * 4 + row] * b[col * 4 + 2]
                + a[3 * 4 + row] * b[col * 4 + 3]
            )
    return out


def mat4_from_trs(t: tuple[float, float, float],
                  q: tuple[float, float, float, float],
                  s: tuple[float, float, float]) -> list[float]:
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    sx, sy, sz = s
    return [
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx, (2.0 * (xz - wy)) * sx, 0.0,
        (2.0 * (xy - wz)) * sy, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy, 0.0,
        (2.0 * (xz + wy)) * sz, (2.0 * (yz - wx)) * sz, (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        t[0], t[1], t[2], 1.0,
    ]


def mat4_from_node(node: dict[str, Any]) -> list[float]:
    if "matrix" in node:
        return [float(v) for v in node["matrix"]]
    t = tuple(float(v) for v in node.get("translation", (0.0, 0.0, 0.0)))
    q = tuple(float(v) for v in node.get("rotation", (0.0, 0.0, 0.0, 1.0)))
    s = tuple(float(v) for v in node.get("scale", (1.0, 1.0, 1.0)))
    return mat4_from_trs(t, q, s)  # type: ignore[arg-type]


def mat4_transform_point(m: list[float], p: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = p
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


def quat_slerp(a: tuple[float, float, float, float],
               b: tuple[float, float, float, float],
               t: float) -> tuple[float, float, float, float]:
    dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    bx, by, bz, bw = b
    if dot < 0.0:
        dot = -dot
        bx, by, bz, bw = -bx, -by, -bz, -bw
    if dot > 0.9995:
        rx = a[0] + (bx - a[0]) * t
        ry = a[1] + (by - a[1]) * t
        rz = a[2] + (bz - a[2]) * t
        rw = a[3] + (bw - a[3]) * t
    else:
        theta = math.acos(max(-1.0, min(1.0, dot)))
        s = math.sin(theta)
        wa = math.sin((1.0 - t) * theta) / s
        wb = math.sin(t * theta) / s
        rx = a[0] * wa + bx * wb
        ry = a[1] * wa + by * wb
        rz = a[2] * wa + bz * wb
        rw = a[3] * wa + bw * wb
    inv = 1.0 / max(1e-8, math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw))
    return (rx * inv, ry * inv, rz * inv, rw * inv)


def sample_track(times: list[float], vals: list[tuple[float, ...]], t: float, is_quat: bool):
    if t <= times[0]:
        return vals[0]
    if t >= times[-1]:
        return vals[-1]
    lo, hi = 0, len(times) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if times[mid] <= t:
            lo = mid
        else:
            hi = mid
    span = max(1e-8, times[hi] - times[lo])
    u = (t - times[lo]) / span
    if is_quat:
        return quat_slerp(vals[lo], vals[hi], u)  # type: ignore[arg-type]
    return tuple(vals[lo][k] + (vals[hi][k] - vals[lo][k]) * u for k in range(len(vals[lo])))


def inspect_model(path: Path, samples_per_clip: int = 8, stride_m: float | None = None) -> None:
    gltf, blob = load_glb(path)
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    skins = gltf.get("skins", [])
    animations = gltf.get("animations", [])

    # Clips
    clip_names = [a.get("name", f"anim_{i}") for i, a in enumerate(animations)]
    clip_lower = {n.lower() for n in clip_names}
    missing = [c for c in CANONICAL_CLIPS if c not in clip_lower]

    # Collect mesh primitives stats
    total_verts = 0
    total_tris = 0
    edge_counts: Counter[tuple[tuple[int, int, int], tuple[int, int, int]]] = Counter()
    bad_weight_verts = 0
    max_weight_err = 0.0
    over4_bones = 0
    fur_min = float("inf")
    fur_max = float("-inf")
    fur_count = 0

    skin_prims: list[dict[str, Any]] = []

    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = read_accessor(gltf, blob, attrs["POSITION"])
            total_verts += len(pos)
            # Quantize to 0.1 mm to weld UV-seam duplicates when detecting open edges.
            qpos = [(round(float(p[0]) * 10000), round(float(p[1]) * 10000), round(float(p[2]) * 10000)) for p in pos]
            if "indices" in prim:
                idx_raw = read_accessor(gltf, blob, prim["indices"])
                indices = [int(v[0]) for v in idx_raw]
            else:
                indices = list(range(len(pos)))
            total_tris += len(indices) // 3
            for i in range(0, len(indices) - 2, 3):
                a, b, c = qpos[indices[i]], qpos[indices[i + 1]], qpos[indices[i + 2]]
                if a == b or b == c or c == a:
                    continue
                for u, v in ((a, b), (b, c), (c, a)):
                    edge_counts[(u, v) if u < v else (v, u)] += 1

            # Weights & >4 bones
            j0 = read_accessor(gltf, blob, attrs["JOINTS_0"]) if "JOINTS_0" in attrs else None
            w0 = read_accessor(gltf, blob, attrs["WEIGHTS_0"]) if "WEIGHTS_0" in attrs else None
            w1 = read_accessor(gltf, blob, attrs["WEIGHTS_1"]) if "WEIGHTS_1" in attrs else None
            if w0 is not None:
                for vi in range(len(pos)):
                    s = sum(float(x) for x in w0[vi])
                    if w1 is not None:
                        s += sum(float(x) for x in w1[vi])
                        if any(float(x) > 1e-4 for x in w1[vi]):
                            over4_bones += 1
                    err = abs(s - 1.0)
                    if err > 1e-3:
                        bad_weight_verts += 1
                        if err > max_weight_err:
                            max_weight_err = err

            # Fur length range in TEXCOORD_1.x
            if "TEXCOORD_1" in attrs:
                uv1 = read_accessor(gltf, blob, attrs["TEXCOORD_1"])
                for u in uv1:
                    val = float(u[0])
                    fur_count += 1
                    if val < fur_min:
                        fur_min = val
                    if val > fur_max:
                        fur_max = val

            if j0 is not None and w0 is not None and skins:
                skin_prims.append({"pos": pos, "j0": j0, "w0": w0})

    open_edges = sum(1 for c in edge_counts.values() if c == 1)

    print(f"=== M3 check_model: {path.name} ({path.stat().st_size / (1024 * 1024):.2f} MB) ===")
    print(f"  mesh: verts={total_verts} tris={total_tris} open_edges={open_edges}")
    print(f"  weights: bad_sum(>1e-3)={bad_weight_verts} max_err={max_weight_err:.5f} over_4_bones={over4_bones}")
    if fur_count > 0:
        print(f"  fur(TEXCOORD_1.x): count={fur_count} min={fur_min:.4f}m max={fur_max:.4f}m")
    else:
        print("  fur(TEXCOORD_1.x): none")
    print(f"  clips({len(clip_names)}): {clip_names}")
    print(f"  missing_canonical({len(missing)}): {missing}")

    # Build parent table for skeleton skinning checks.
    if not skins or not skin_prims or not animations:
        print("  skinning: skipped (no skin/animations)")
        return

    skin = skins[0]
    joints = [int(j) for j in skin["joints"]]
    inv_binds_raw = read_accessor(gltf, blob, skin["inverseBindMatrices"])
    inv_binds = [[float(v) for v in row] for row in inv_binds_raw]

    parent = [-1] * len(nodes)
    for ni, node in enumerate(nodes):
        for ch in node.get("children", []):
            parent[int(ch)] = ni

    # Topological order via memoized DFS
    def eval_worlds(locals_m: list[list[float]]) -> list[list[float]]:
        worlds: list[list[float] | None] = [None] * len(nodes)

        def get_w(i: int) -> list[float]:
            if worlds[i] is None:
                if parent[i] >= 0:
                    worlds[i] = mat4_mul(get_w(parent[i]), locals_m[i])
                else:
                    worlds[i] = locals_m[i]
            return worlds[i]  # type: ignore[return-value]

        for i in range(len(nodes)):
            get_w(i)
        return worlds  # type: ignore[return-value]

    # Sample up to 600 vertices across skin primitives for fast pure-Python skinning check.
    stride_v = max(1, sum(len(sp["pos"]) for sp in skin_prims) // 600)
    sampled_verts: list[tuple[tuple[float, float, float], tuple[int, ...], tuple[float, ...]]] = []
    for sp in skin_prims:
        for i in range(0, len(sp["pos"]), stride_v):
            p = sp["pos"][i]
            j = sp["j0"][i]
            w = sp["w0"][i]
            sampled_verts.append((
                (float(p[0]), float(p[1]), float(p[2])),
                (int(j[0]), int(j[1]), int(j[2]), int(j[3])),
                (float(w[0]), float(w[1]), float(w[2]), float(w[3])),
            ))

    base_trs = []
    for node in nodes:
        base_trs.append((
            tuple(float(v) for v in node.get("translation", (0.0, 0.0, 0.0))),
            tuple(float(v) for v in node.get("rotation", (0.0, 0.0, 0.0, 1.0))),
            tuple(float(v) for v in node.get("scale", (1.0, 1.0, 1.0))),
        ))

    for anim in animations:
        name = anim.get("name", "unnamed")
        samplers = anim.get("samplers", [])
        channels = anim.get("channels", [])
        tracks = []
        duration = 0.0
        for ch in channels:
            tgt = ch.get("target", {})
            if "node" not in tgt or tgt.get("path") not in ("translation", "rotation", "scale"):
                continue
            smp = samplers[int(ch["sampler"])]
            times = [float(x[0]) for x in read_accessor(gltf, blob, smp["input"])]
            vals = read_accessor(gltf, blob, smp["output"])
            if times:
                duration = max(duration, times[-1])
                tracks.append((int(tgt["node"]), str(tgt["path"]), times, vals))

        def skin_at(t: float) -> list[tuple[float, float, float]]:
            trs = list(base_trs)
            for ni, path_k, times, vals in tracks:
                tt, qq, ss = trs[ni]
                if path_k == "translation":
                    tt = sample_track(times, vals, t, False)  # type: ignore[assignment]
                elif path_k == "rotation":
                    qq = sample_track(times, vals, t, True)  # type: ignore[assignment]
                elif path_k == "scale":
                    ss = sample_track(times, vals, t, False)  # type: ignore[assignment]
                trs[ni] = (tt, qq, ss)
            locals_m = [
                mat4_from_trs(trs[i][0], trs[i][1], trs[i][2]) if "matrix" not in nodes[i] else mat4_from_node(nodes[i])
                for i in range(len(nodes))
            ]
            worlds = eval_worlds(locals_m)
            skin_m = [mat4_mul(worlds[joints[ji]], inv_binds[ji]) for ji in range(len(joints))]
            out_pts: list[tuple[float, float, float]] = []
            for p, js, ws in sampled_verts:
                ox = oy = oz = 0.0
                for k in range(4):
                    wk = ws[k]
                    if wk <= 0.0:
                        continue
                    tp = mat4_transform_point(skin_m[js[k]], p)
                    ox += tp[0] * wk
                    oy += tp[1] * wk
                    oz += tp[2] * wk
                out_pts.append((ox, oy, oz))
            return out_pts

        n_frames = max(2, samples_per_clip)
        min_y = float("inf")
        worst_frame = 0
        below_count = 0
        frames_pts: list[list[tuple[float, float, float]]] = []
        for fi in range(n_frames):
            t = duration * (fi / max(1, n_frames - 1)) if duration > 0.0 else 0.0
            pts = skin_at(t)
            frames_pts.append(pts)
            f_min_y = min(p[1] for p in pts)
            f_below = sum(1 for p in pts if p[1] < -0.005)
            below_count += f_below
            if f_min_y < min_y:
                min_y = f_min_y
                worst_frame = fi

        # Loop start/end vertex delta
        loop_err = 0.0
        if len(frames_pts) >= 2:
            for a, b in zip(frames_pts[0], frames_pts[-1]):
                d = math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
                if d > loop_err:
                    loop_err = d

        # Foot sliding estimate on walk/run
        slide_info = ""
        if name.lower() in ("walk", "run") and len(frames_pts) >= 2:
            max_slide = 0.0
            for fi in range(1, len(frames_pts)):
                prev_f = frames_pts[fi - 1]
                cur_f = frames_pts[fi]
                for a, b in zip(prev_f, cur_f):
                    if a[1] < 0.04 and b[1] < 0.04:
                        dz = math.hypot(b[0] - a[0], b[2] - a[2])
                        if dz > max_slide:
                            max_slide = dz
            if stride_m is not None and duration > 0.0:
                ref_step = stride_m / max(1, n_frames - 1)
                slide_info = f" foot_delta={max_slide:.4f}m (ref_step={ref_step:.4f}m)"
            else:
                slide_info = f" foot_delta={max_slide:.4f}m"

        print(
            f"  clip[{name:6s}]: dur={duration:.2f}s min_y={min_y:.4f}m (frame {worst_frame}) "
            f"below_-5mm={below_count} loop_err={loop_err:.4f}m{slide_info}"
        )


def check_family_budget(path: Path, family: str, lod: int) -> tuple[bool, dict[str, Any]]:
    if family not in FAMILY_RULES:
        raise ValueError(f"Unknown family '{family}'. Expected one of: {', '.join(FAMILY_RULES)}")
    if lod not in (0, 1, 2):
        raise ValueError(f"Invalid LOD {lod}; expected 0, 1, or 2")
    gltf, _ = load_glb(path)
    tris = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                tris += int(gltf["accessors"][prim["indices"]]["count"]) // 3
            elif "POSITION" in prim.get("attributes", {}):
                tris += int(gltf["accessors"][prim["attributes"]["POSITION"]]["count"]) // 3
    clips = sorted({(a.get("name") or "").lower() for a in gltf.get("animations", [])})
    rule = FAMILY_RULES[family]
    limit = rule["budgets"][lod]
    missing_req = [c for c in rule["required_clips"] if c not in clips]
    ok = (tris > 0) and (tris <= limit) and (not missing_req)
    return ok, {
        "file": str(path),
        "family": family,
        "lod": lod,
        "triangles": tris,
        "budget": limit,
        "clips": clips,
        "missing_required_clips": missing_req,
        "ok": ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path, help="Path to GLB file")
    parser.add_argument("--samples", type=int, default=8, help="Frames sampled per clip")
    parser.add_argument("--stride", type=float, default=None, help="Expected stride length in meters")
    parser.add_argument("--family", choices=sorted(FAMILY_RULES.keys()), default=None,
                        help="Validate triangle budget and required clips for a Creature Studio family")
    parser.add_argument("--lod", type=int, default=0, choices=(0, 1, 2),
                        help="LOD level (0..2) used with --family")
    parser.add_argument("--json", action="store_true", help="Print machine-readable family report")
    args = parser.parse_args()
    if args.family:
        ok, report = check_family_budget(args.glb, args.family, args.lod)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            inspect_model(args.glb, samples_per_clip=args.samples, stride_m=args.stride)
            status = "PASS" if ok else "FAIL"
            print(
                f"  family[{args.family} LOD{args.lod}]: {status} "
                f"tris={report['triangles']}/{report['budget']} "
                f"missing_required={report['missing_required_clips']}"
            )
        return 0 if ok else 1
    inspect_model(args.glb, samples_per_clip=args.samples, stride_m=args.stride)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
