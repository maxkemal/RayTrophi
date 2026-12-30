"""Eye-region crease and fold audit for quadruped body cages (GÖZ-1).

Measures 1-level Catmull-Clark subdivided body cages around the left eye
(radius = 2.6 * eye.radius, 70.2 mm for horse) across all 11 quadrupeds:
  - Flipped faces (dihedral > 120 deg) and sharp folds (> 90 deg)
  - Non-eyelid edges > 45 deg and > 25 deg (reported)
  - Non-head (neck, trunk, legs) vertex bit-exactness against HEAD

Usage:
    python -B scripts/test/check_eye_crease.py
    python -B scripts/test/check_eye_crease.py --self-test
    python -B scripts/test/check_eye_crease.py --render docs/dev/.captures/goz1_review/eye_closeup.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CHAR_SCRIPTS = ROOT / "scripts" / "character"
if str(CHAR_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(CHAR_SCRIPTS))

import body_cage as bc  # noqa: E402
import rig_motion as rm  # noqa: E402

QUADRUPEDS = (
    "bear", "cat", "dog", "fox", "hare", "horse",
    "jackal", "lynx", "puma", "red_deer", "wolf",
)


def measure_eye_region(pts: np.ndarray, faces: list, groups: list, eye: dict) -> dict:
    """Subdivide cage once and measure dihedral angles around the left eye."""
    faces_o = bc.orient(faces)
    res = bc.subdivide(pts, np.zeros((len(pts), 1)), faces_o)
    pts1, quads1 = res[0], np.array(res[2], dtype=int)
    grp1 = [g for g, f in zip(groups, faces_o) for _ in range(len(f))]
    o = np.array(eye["center"], dtype=float)
    rad = float(eye["radius"]) * 2.6
    v0, v1, v2, v3 = pts1[quads1[:, 0]], pts1[quads1[:, 1]], pts1[quads1[:, 2]], pts1[quads1[:, 3]]
    n = np.cross(v2 - v0, v3 - v1)
    nn = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    edges: dict[tuple[int, int], list[int]] = {}
    for qi, q in enumerate(quads1):
        for k in range(4):
            a, b = int(q[k]), int(q[(k + 1) % 4])
            edges.setdefault((a, b) if a < b else (b, a), []).append(qi)
    gt25 = gt45 = gt90 = flipped = 0
    max_ang = 0.0
    for (a, b), qs in edges.items():
        if len(qs) != 2:
            continue
        q0, q1 = qs
        if grp1[q0] != 0 or grp1[q1] != 0:
            continue
        mid = 0.5 * (pts1[a] + pts1[b])
        if float(np.linalg.norm(mid - o)) > rad:
            continue
        ang = float(np.degrees(np.arccos(np.clip(float(nn[q0] @ nn[q1]), -1.0, 1.0))))
        if ang > max_ang:
            max_ang = ang
        if ang > 25.0:
            gt25 += 1
        if ang > 45.0:
            gt45 += 1
        if ang > 90.0:
            gt90 += 1
        if ang > 120.0:
            flipped += 1
    return {
        "radius_mm": rad * 1000.0,
        "gt25": gt25,
        "gt45": gt45,
        "gt90": gt90,
        "flipped": flipped,
        "max_deg": max_ang,
        "pts1": pts1,
        "quads1": quads1,
        "grp1": grp1,
        "normals1": nn,
    }


def check_non_head_invariance(species: str, pts_now: np.ndarray, rig: rm.Rig) -> float:
    """Verify neck/trunk/leg cage vertices match HEAD bit-for-bit."""
    head_z = float(rig.rest["neck.3"][2])
    raw_head = subprocess.check_output(
        ["git", "show", f"HEAD:RayTrophiStudio/assets/characters/bodies/{species}.json"],
        cwd=ROOT, text=True, encoding="utf-8",
    )
    body_head = json.loads(raw_head)
    pts_head, _, _, _, _ = bc.build(rig, body_head)
    if len(pts_head) != len(pts_now):
        return 999.0
    # Non-head vertices lie strictly behind neck.3 (or below head) and outside eye radius.
    eye_o = np.array(body_head["eye"]["center"], dtype=float)
    d_left = np.linalg.norm(pts_head - eye_o, axis=1)
    d_right = np.linalg.norm(pts_head - np.array([-eye_o[0], eye_o[1], eye_o[2]]), axis=1)
    mask = (pts_head[:, 2] < head_z) & (d_left > 0.12) & (d_right > 0.12)
    if not mask.any():
        return 0.0
    return float(np.max(np.linalg.norm(pts_now[mask] - pts_head[mask], axis=1))) * 1000.0


def render_closeups(results: list[dict], out_path: Path) -> None:
    """Render smooth-shaded eye close-ups for horse + worst 3 species."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    worst3 = sorted([r for r in results if r["species"] != "horse"],
                    key=lambda r: (r["gt90"], r["max_deg"]), reverse=True)[:3]
    selected = [next(r for r in results if r["species"] == "horse")] + worst3

    fig, axes = plt.subplots(1, len(selected), figsize=(4.5 * len(selected), 4.5), dpi=140)
    light = np.array([0.55, 0.65, 0.52])
    light /= np.linalg.norm(light)
    for ax, r in zip(axes, selected):
        pts, quads, grp, nn = r["pts1"], r["quads1"], r["grp1"], r["normals1"]
        o = np.array(r["eye"]["center"], dtype=float)
        rad = r["eye"]["radius"] * 3.0
        v0, v1, v2, v3 = pts[quads[:, 0]], pts[quads[:, 1]], pts[quads[:, 2]], pts[quads[:, 3]]
        ctr = 0.25 * (v0 + v1 + v2 + v3)
        keep = (np.linalg.norm(ctr - o, axis=1) < rad) & (ctr[:, 0] > 0.0)
        idx = np.where(keep)[0]
        # Painter's sort along +X (viewing from left side +X toward -X)
        order = idx[np.argsort(ctr[idx, 0])]
        polys, colors = [], []
        for qi in order:
            q = quads[qi]
            poly = np.column_stack([(pts[q, 2] - o[2]) * 1000.0, (pts[q, 1] - o[1]) * 1000.0])
            polys.append(poly)
            n = nn[qi]
            shade = 0.28 + 0.72 * max(0.0, float(n @ light))
            if grp[qi] == 2:
                colors.append((0.18 * shade, 0.14 * shade, 0.14 * shade, 1.0))
            else:
                colors.append((0.76 * shade, 0.72 * shade, 0.68 * shade, 1.0))
        pc = PolyCollection(polys, facecolors=colors, edgecolors="none")
        ax.add_collection(pc)
        lim = rad * 1000.0 * 0.85
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_facecolor("#1e2024")
        ax.set_title(
            f"{r['species']}\n>90={r['gt90']} >45={r['gt45']} max={r['max_deg']:.1f}°",
            fontsize=10,
        )
        ax.set_xlabel("Z rel (mm)")
        ax.set_ylabel("Y rel (mm)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_self_test() -> int:
    """Verify synthetic closed box passes and a folded box face triggers >90/flipped FAIL."""
    pts = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=float) * 0.04
    faces = [
        [0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
        [2, 3, 7, 6], [1, 2, 6, 5], [0, 4, 7, 3],
    ]
    eye = {"center": [0.02, 0.02, 0.02], "radius": 0.03}
    r_ok = measure_eye_region(pts, faces, [0] * 6, eye)
    assert r_ok["gt90"] == 0 and r_ok["flipped"] == 0, r_ok
    pts_fold = pts.copy()
    pts_fold[5] = [0.01, 0.01, 0.01]
    pts_fold[6] = [0.01, 0.03, 0.01]
    r_fold = measure_eye_region(pts_fold, faces, [0] * 6, eye)
    assert r_fold["gt90"] > 0 and r_fold["flipped"] > 0, r_fold
    print("PASS self-test: closed_box=0 folds, folded_box=caught (>90 & flipped > 0)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--render", type=Path, default=None)
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()

    t0 = time.perf_counter()
    results = []
    total_gt90 = total_flip = 0
    max_non_head = 0.0
    print(f"{'species':9} {'R_mm':>5} {'>90':>4} {'flip':>4} {'>45':>4} {'>25':>4} {'max_deg':>8} {'body_diff_mm':>12}")
    print("-" * 58)
    for sp in QUADRUPEDS:
        rig = rm.Rig(json.loads((rm.ASSETS / f"rigs/{sp}.json").read_text(encoding="utf-8")))
        body = json.loads((rm.ASSETS / f"bodies/{sp}.json").read_text(encoding="utf-8"))
        pts, _, faces, _, grp = bc.build(rig, body)
        m = measure_eye_region(pts, faces, grp, body["eye"])
        diff_mm = check_non_head_invariance(sp, pts, rig)
        max_non_head = max(max_non_head, diff_mm)
        total_gt90 += m["gt90"]
        total_flip += m["flipped"]
        m["species"] = sp
        m["eye"] = body["eye"]
        results.append(m)
        print(
            f"{sp:9} {m['radius_mm']:5.1f} {m['gt90']:4d} {m['flipped']:4d} "
            f"{m['gt45']:4d} {m['gt25']:4d} {m['max_deg']:7.1f}° {diff_mm:11.4f}"
        )

    if args.render is not None:
        render_closeups(results, args.render)

    elapsed = time.perf_counter() - t0
    ok = (total_gt90 == 0 and total_flip == 0 and max_non_head < 1e-6)
    worst = max(results, key=lambda r: (r["gt90"], r["max_deg"]))
    print(
        f"{'PASS' if ok else 'FAIL'} eye crease | species=11 gt90={total_gt90} flip={total_flip} "
        f"horse={next(r for r in results if r['species']=='horse')['max_deg']:.1f}deg "
        f"worst={worst['species']}({worst['max_deg']:.1f}deg) non_head_diff={max_non_head:.4f}mm | elapsed={elapsed:.2f}s"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
