"""Scatter triangle inventory: which group costs how much, at what distance.

Reads instance transforms straight from a project (.rtp + .rtp.bin sidecar,
packed16/raw codecs as InstanceManager.cpp writes them), so the distance
distribution needs no running app. Per-source triangle counts and local
bounds come from Studio IPC (scene.object_info) when --studio is given and
Studio has the same project open; without it the table shows instance
distribution only.

For each camera and distance band it reports instances, triangles (instances x
source triangles), and the projected on-screen height in pixels of the
average plant -- the number a LOD/impostor threshold is chosen from.

  python -B scripts/test/rt_scatter_inventory.py <project.rtp> --camera 32,1.43,43
  python -B scripts/test/rt_scatter_inventory.py <project.rtp> --studio --out inv.json
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

BANDS = (0.0, 10.0, 25.0, 50.0, 100.0, 200.0, math.inf)


def band_label(lo, hi):
    return f"{lo:g}-{'inf' if math.isinf(hi) else f'{hi:g}'}m"


def decode_group(group, blob):
    """-> (positions Nx3, scales Nx3, source_index N) from one group's record."""
    count = struct.unpack_from("<I", blob, 0)[0]
    codec = group.get("instances_binary_codec", "raw")
    if codec == "packed16":
        q = np.frombuffer(blob, dtype="<u2", count=count * 10, offset=4).reshape(count, 10)
        n = q.astype(np.float64) / 65535.0

        def deq(cols, key):
            lo = np.array(group[f"instances_{key}_min"], dtype=np.float64)
            hi = np.array(group[f"instances_{key}_max"], dtype=np.float64)
            return lo + n[:, cols] * (hi - lo)

        return deq(slice(0, 3), "position"), deq(slice(6, 9), "scale"), q[:, 9].astype(int)
    if codec == "raw":
        rec = np.dtype([("p", "<f4", 3), ("r", "<f4", 3), ("s", "<f4", 3), ("i", "<i4")])
        a = np.frombuffer(blob, dtype=rec, count=count, offset=4)
        return a["p"].astype(np.float64), a["s"].astype(np.float64), a["i"].astype(int)
    raise ValueError(f"unknown instance codec {codec!r}")


def load_groups(project: Path):
    doc = json.loads(project.read_text(encoding="utf-8"))
    sidecar = project.with_name(project.name + ".bin")
    groups = []
    with sidecar.open("rb") as f:
        for g in doc.get("instances", []):
            if g.get("instances_storage") != "binary":
                continue
            f.seek(g["instances_binary_offset"])
            blob = f.read(g["instances_binary_size"])
            pos, scale, src = decode_group(g, blob)
            groups.append({"name": g["name"], "sources": [s["name"] for s in g["sources"]],
                           "wind": bool(g.get("wind", {}).get("enabled")),
                           "positions": pos, "scales": scale, "source_index": src})
    return groups


def studio_source_info(names):
    from rt_ipc import RtIpc  # Studio pipe (default)

    ipc = RtIpc()
    info = {}
    try:
        for name in names:
            try:
                o = ipc.call("scene.object_info", name=name)
            except Exception as error:  # a source missing from the scene is a finding
                info[name] = {"error": str(error)}
                continue
            height = None
            if o.get("has_bounds"):
                height = o["local_max"][1] - o["local_min"][1]
            info[name] = {"triangles": o.get("triangles", 0), "height_m": height}
    finally:
        ipc.close()
    return info


def inventory(groups, cameras, fov_deg, image_height, source_info):
    k = image_height / (2.0 * math.tan(math.radians(fov_deg) * 0.5))
    report = {"cameras": {}, "groups": []}
    for g in groups:
        tris = np.array([source_info.get(s, {}).get("triangles", 0) or 0 for s in g["sources"]],
                        dtype=np.float64)
        heights = np.array([source_info.get(s, {}).get("height_m") or 0.0 for s in g["sources"]])
        idx = np.clip(g["source_index"], 0, len(g["sources"]) - 1)
        inst_tris = tris[idx]
        inst_h = heights[idx] * g["scales"][:, 1]
        report["groups"].append({
            "name": g["name"], "instances": int(len(idx)), "wind": g["wind"],
            "sources": {s: source_info.get(s, {}) for s in g["sources"]},
            "triangles_total": int(inst_tris.sum()),
        })
        for cam_name, cam in cameras.items():
            d = np.linalg.norm(g["positions"] - cam, axis=1)
            rows = report["cameras"].setdefault(cam_name, {})
            row = rows.setdefault(g["name"], [])
            for lo, hi in zip(BANDS[:-1], BANDS[1:]):
                m = (d >= lo) & (d < hi)
                px = (inst_h[m] * k / np.maximum(d[m], 0.1)) if m.any() else np.array([0.0])
                row.append({"band": band_label(lo, hi), "instances": int(m.sum()),
                            "triangles": int(inst_tris[m].sum()),
                            "median_px": round(float(np.median(px)), 1) if m.any() else None})
    return report


def print_table(report, have_tris):
    for cam, groups in report["cameras"].items():
        print(f"\n== camera {cam} ==  (per band: instances" +
              (" / Mtri / median px" if have_tris else "") + ")")
        bands = [b["band"] for b in next(iter(groups.values()))]
        print("group".ljust(17) + "".join(b.rjust(22) for b in bands))
        totals = [0] * len(bands)
        for name, row in sorted(groups.items(), key=lambda kv: -sum(b["triangles"] for b in kv[1])):
            cells = []
            for i, b in enumerate(row):
                totals[i] += b["triangles"]
                if have_tris:
                    cells.append(f"{b['instances']}/{b['triangles'] / 1e6:.2f}/"
                                 f"{b['median_px'] if b['median_px'] is not None else '-'}")
                else:
                    cells.append(str(b["instances"]))
            print(name.ljust(17) + "".join(c.rjust(22) for c in cells))
        if have_tris:
            print("TOTAL Mtri".ljust(17) + "".join(f"{t / 1e6:.2f}".rjust(22) for t in totals))


def self_test():
    g = {"instances_binary_codec": "packed16",
         "instances_position_min": [0, 0, 0], "instances_position_max": [10, 1, 20],
         "instances_scale_min": [1, 1, 1], "instances_scale_max": [3, 3, 3]}
    blob = struct.pack("<I", 1) + struct.pack("<10H", 65535, 0, 32768, 0, 0, 0, 0, 65535, 0, 2)
    p, s, i = decode_group(g, blob)
    assert abs(p[0, 0] - 10) < 1e-6 and abs(p[0, 2] - 10.0) < 1e-3 and abs(s[0, 1] - 3) < 1e-6
    assert i[0] == 2
    print("PASS offline scatter inventory decode")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path, nargs="?")
    ap.add_argument("--camera", action="append", default=[],
                    help="x,y,z (repeatable); default: origin")
    ap.add_argument("--fov", type=float, default=73.0, help="vertical FOV degrees")
    ap.add_argument("--height", type=int, default=720, help="render height px")
    ap.add_argument("--studio", action="store_true",
                    help="read source triangles/bounds from Studio IPC")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    self_test()
    if not a.project:
        return
    groups = load_groups(a.project)
    cams = {c: np.array([float(v) for v in c.split(",")]) for c in (a.camera or ["0,0,0"])}
    names = sorted({s for g in groups for s in g["sources"]})
    info = studio_source_info(names) if a.studio else {}
    rep = inventory(groups, cams, a.fov, a.height, info)
    rep["source_info"] = info
    print_table(rep, bool(info))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
