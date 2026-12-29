"""Offline validation for horse full-body surface anatomy patches (G-1).

Validates schema, rig joint references, relief limits, dense centerline skin
proximity, left-right mirror symmetry, and reports unnamed skin coverage gaps.
"""
import argparse
import copy
import json
import math
import pathlib
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/character"))

import body_cage as bc  # noqa: E402
import rig_motion as rm  # noqa: E402

SURFACE_JSON = ROOT / "RayTrophiStudio/assets/characters/anatomy/horse_surface.json"
BODY_JSON = rm.ASSETS / "bodies/horse.json"

SCHEMA_ID = "raytrophi.surface_anatomy.v1"
REQUIRED_REGIONS = ("neck", "shoulder_chest", "forelimb", "trunk", "head", "hind")
VALID_KINDS = ("muscle", "tendon", "groove", "bone_landmark")
VALID_CONFIDENCE = ("kesin", "yaklaşık")

SAMPLES_PER_SEGMENT = 16
MAX_SKIN_DIST_MM = 40.0
MAX_BULGE_MM = 20.0
MAX_GROOVE_MM = 4.0
MAX_MIRROR_ERR_MM = 0.05
MAX_SKIN_SYM_ERR_MM = 1.0
GAP_CLEARANCE_MM = 35.0


def _resolve_joint(template, side):
    return template.replace("{side}", side)


def _is_finite_vec3(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return False
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
               for v in value)


def _world_point_mm(rig, node, side):
    jname = _resolve_joint(node["joint"], side)
    if jname not in rig.rest:
        raise KeyError(f"unknown joint '{jname}'")
    local_mm = np.asarray(node["local_mm"], dtype=float)
    if side == "right":
        local_mm = np.array([-local_mm[0], local_mm[1], local_mm[2]], dtype=float)
    return rig.rest[jname] * 1000.0 + local_mm


def _sample_patch_mm(rig, patch, side, samples_per_segment=SAMPLES_PER_SEGMENT):
    nodes = [patch["origin"], *patch.get("via", []), patch["insertion"]]
    ctrl_mm = np.asarray([_world_point_mm(rig, n, side) for n in nodes], dtype=float)
    if len(ctrl_mm) < 2:
        return ctrl_mm, ctrl_mm.copy()
    t = np.linspace(0.0, 1.0, samples_per_segment)[:, None]
    segments = [
        (1.0 - t) * ctrl_mm[i] + t * ctrl_mm[i + 1]
        for i in range(len(ctrl_mm) - 1)
    ]
    return ctrl_mm, np.vstack(segments)


def _classify_zone(point_mm):
    _, y, z = float(point_mm[0]), float(point_mm[1]), float(point_mm[2])
    if z >= 900.0:
        return "head"
    if y < 960.0:
        if z >= 100.0:
            return "forelimb"
        if z < -220.0:
            return "hind_lower"
        return "trunk_lower"
    if z >= 520.0 and y >= 1220.0:
        return "neck"
    if z < -220.0:
        return "hind_upper"
    if z < 260.0:
        return "trunk_upper" if y >= 1220.0 else "trunk_lower"
    return "shoulder_chest"


def _compute_unnamed_gaps(skin_pts_mm, left_strips):
    mask = (
        (skin_pts_mm[:, 0] >= 20.0)
        & (skin_pts_mm[:, 1] >= 220.0)
        & (skin_pts_mm[:, 1] <= 1920.0)
        & (skin_pts_mm[:, 2] >= -760.0)
        & (skin_pts_mm[:, 2] <= 1280.0)
    )
    filtered = skin_pts_mm[mask]
    if len(filtered) == 0:
        return 0, []

    if not left_strips:
        clearance = np.full(len(filtered), np.inf, dtype=float)
    else:
        clearance = np.full(len(filtered), np.inf, dtype=float)
        for samples_mm, width_mm in left_strips:
            dists = cKDTree(samples_mm).query(filtered)[0]
            clearance = np.minimum(clearance, dists - 0.5 * width_mm)

    gap_mask = clearance > GAP_CLEARANCE_MM
    gap_pts = filtered[gap_mask]
    gap_clr = clearance[gap_mask]
    if len(gap_pts) == 0:
        return 0, []

    buckets = {}
    for pt, clr in zip(gap_pts, gap_clr):
        zone = _classify_zone(pt)
        buckets.setdefault(zone, []).append((pt, float(clr)))

    zones = []
    for zone, items in buckets.items():
        pts_arr = np.asarray([it[0] for it in items], dtype=float)
        clr_arr = np.asarray([it[1] for it in items], dtype=float)
        centroid = pts_arr.mean(axis=0)
        zones.append({
            "zone": zone,
            "count": int(len(items)),
            "centroid_mm": [round(float(centroid[0]), 1),
                            round(float(centroid[1]), 1),
                            round(float(centroid[2]), 1)],
            "max_clearance_mm": round(float(clr_arr.max()), 1),
        })
    zones.sort(key=lambda item: (-item["count"], -item["max_clearance_mm"], item["zone"]))
    return int(len(gap_pts)), zones


def _validate_patch_schema(patch, rig_joints, seen_ids, failures):
    if not isinstance(patch, dict):
        failures.append("patch entry is not a dict")
        return None
    pid = patch.get("id", "<missing>")
    if not isinstance(pid, str) or not pid.strip():
        failures.append(f"{pid}: 'id' must be a non-empty string")
    elif pid in seen_ids:
        failures.append(f"{pid}: duplicate patch id")
        return None
    seen_ids.add(pid)

    required_fields = (
        "id", "name", "region", "bilateral", "kind",
        "origin", "insertion", "via",
        "width_mm", "bulge_mm", "groove_mm",
        "driver_joints", "source", "confidence",
    )
    for key in required_fields:
        if key not in patch:
            failures.append(f"{pid}: missing required field '{key}'")

    if not isinstance(patch.get("name"), str) or not patch.get("name", "").strip():
        failures.append(f"{pid}: 'name' must be a non-empty string")
    region = patch.get("region")
    if region not in REQUIRED_REGIONS:
        failures.append(f"{pid}: invalid region '{region}'")
    bilateral = patch.get("bilateral")
    if not isinstance(bilateral, bool):
        failures.append(f"{pid}: 'bilateral' must be a bool")
        bilateral = True
    kind = patch.get("kind")
    if kind not in VALID_KINDS:
        failures.append(f"{pid}: invalid kind '{kind}'")
    if not isinstance(patch.get("source"), str):
        failures.append(f"{pid}: 'source' must be a string")
    if patch.get("confidence") not in VALID_CONFIDENCE:
        failures.append(f"{pid}: invalid confidence '{patch.get('confidence')}'")

    try:
        width_mm = float(patch.get("width_mm", 0.0))
        if not math.isfinite(width_mm) or width_mm <= 0.0:
            failures.append(f"{pid}: width_mm must be > 0 (got {patch.get('width_mm')})")
    except (TypeError, ValueError):
        failures.append(f"{pid}: invalid width_mm '{patch.get('width_mm')}'")
        width_mm = 0.0

    try:
        bulge_mm = float(patch.get("bulge_mm", -1.0))
        if not math.isfinite(bulge_mm) or bulge_mm < 0.0 or bulge_mm > MAX_BULGE_MM:
            failures.append(f"{pid}: bulge_mm {bulge_mm:.2f} outside [0, {MAX_BULGE_MM:.1f}]")
    except (TypeError, ValueError):
        failures.append(f"{pid}: invalid bulge_mm '{patch.get('bulge_mm')}'")
        bulge_mm = 0.0

    try:
        groove_mm = float(patch.get("groove_mm", -1.0))
        if not math.isfinite(groove_mm) or groove_mm < 0.0 or groove_mm > MAX_GROOVE_MM:
            failures.append(f"{pid}: groove_mm {groove_mm:.2f} outside [0, {MAX_GROOVE_MM:.1f}]")
    except (TypeError, ValueError):
        failures.append(f"{pid}: invalid groove_mm '{patch.get('groove_mm')}'")
        groove_mm = 0.0

    drivers = patch.get("driver_joints")
    if not isinstance(drivers, list) or len(drivers) == 0:
        failures.append(f"{pid}: driver_joints must be a non-empty list")
        drivers = []

    via = patch.get("via", [])
    if not isinstance(via, list):
        failures.append(f"{pid}: 'via' must be a list")
        via = []

    nodes = []
    for label, node in [("origin", patch.get("origin")), ("insertion", patch.get("insertion"))] + [
        (f"via[{i}]", v) for i, v in enumerate(via)
    ]:
        if not isinstance(node, dict):
            failures.append(f"{pid}: {label} must be a dict")
            continue
        if not isinstance(node.get("joint"), str) or not node.get("joint"):
            failures.append(f"{pid}: {label}.joint must be a non-empty string")
        if not _is_finite_vec3(node.get("local_mm")):
            failures.append(f"{pid}: {label}.local_mm must be 3 finite numbers")
        nodes.append((label, node))

    sides = ("left", "right") if bilateral else ("left",)
    joints_ok = True
    for side in sides:
        for dj in drivers:
            if not isinstance(dj, str) or not dj:
                failures.append(f"{pid}/{side}: invalid driver joint '{dj}'")
                joints_ok = False
                continue
            if not bilateral and "{side}" in dj:
                failures.append(f"{pid}: non-bilateral driver joint '{dj}' uses '{{side}}'")
                joints_ok = False
                continue
            jname = _resolve_joint(dj, side)
            if jname not in rig_joints:
                failures.append(f"{pid}/{side}: unknown driver joint '{jname}'")
                joints_ok = False
        for label, node in nodes:
            jraw = node.get("joint")
            if not isinstance(jraw, str) or not jraw:
                joints_ok = False
                continue
            if not bilateral and "{side}" in jraw:
                failures.append(f"{pid}: non-bilateral {label} joint '{jraw}' uses '{{side}}'")
                joints_ok = False
                continue
            jname = _resolve_joint(jraw, side)
            if jname not in rig_joints:
                failures.append(f"{pid}/{side}: unknown {label} joint '{jname}'")
                joints_ok = False

    return {
        "id": pid,
        "region": region,
        "bilateral": bilateral,
        "width_mm": width_mm,
        "bulge_mm": bulge_mm,
        "groove_mm": groove_mm,
        "geom_ready": joints_ok and len(nodes) == len(via) + 2,
    }


def validate(data, rig, skin_pts_mm):
    """Validate surface anatomy data against rig joints and rest skin mesh."""
    failures = []
    skin_pts_mm = np.asarray(skin_pts_mm, dtype=float)
    skin_tree = cKDTree(skin_pts_mm)
    rig_joints = set(rig.names)

    if not isinstance(data, dict):
        return False, {}, ["top-level JSON must be an object"]

    if data.get("schema") != SCHEMA_ID:
        failures.append(f"schema must be '{SCHEMA_ID}' (got '{data.get('schema')}')")
    if not isinstance(data.get("rig"), str) or not data.get("rig"):
        failures.append("missing or invalid top-level 'rig'")
    if data.get("units") != "mm":
        failures.append(f"units must be 'mm' (got '{data.get('units')}')")
    if data.get("sides") != ["left", "right"]:
        failures.append(f"sides must be ['left', 'right'] (got {data.get('sides')!r})")

    regions_val = data.get("regions")
    if isinstance(regions_val, dict):
        declared_regions = set(regions_val.keys())
    elif isinstance(regions_val, list):
        declared_regions = set(regions_val)
    else:
        declared_regions = set()
        failures.append("missing or invalid top-level 'regions' field")

    if declared_regions:
        missing_decl = sorted(set(REQUIRED_REGIONS) - declared_regions)
        if missing_decl:
            failures.append(f"top-level 'regions' missing required regions: {missing_decl}")

    patches = data.get("patches")
    if not isinstance(patches, list) or len(patches) == 0:
        failures.append("top-level 'patches' must be a non-empty list")
        patches = []

    seen_ids = set()
    region_counts = {r: 0 for r in REQUIRED_REGIONS}
    max_endpoint_dist = 0.0
    max_centerline_dist = 0.0
    max_bulge = 0.0
    max_groove = 0.0
    max_sym_err = 0.0
    max_skin_sym_err = 0.0
    left_strips = []

    for patch in patches:
        meta = _validate_patch_schema(patch, rig_joints, seen_ids, failures)
        if meta is None:
            continue
        pid = meta["id"]
        if meta["region"] in region_counts:
            region_counts[meta["region"]] += 1
        max_bulge = max(max_bulge, meta["bulge_mm"])
        max_groove = max(max_groove, meta["groove_mm"])

        if not meta["geom_ready"]:
            continue

        try:
            left_ctrl, left_samples = _sample_patch_mm(rig, patch, "left")
            left_ctrl_dists = skin_tree.query(left_ctrl)[0]
            left_sample_dists = skin_tree.query(left_samples)[0]
            max_endpoint_dist = max(max_endpoint_dist, float(left_ctrl_dists.max()))
            max_centerline_dist = max(max_centerline_dist, float(left_sample_dists.max()))

            if left_ctrl_dists.max() > MAX_SKIN_DIST_MM:
                failures.append(
                    f"{pid}/left: endpoint distance {left_ctrl_dists.max():.1f}mm > {MAX_SKIN_DIST_MM:.1f}mm"
                )
            elif left_sample_dists.max() > MAX_SKIN_DIST_MM:
                failures.append(
                    f"{pid}/left: centerline distance {left_sample_dists.max():.1f}mm > {MAX_SKIN_DIST_MM:.1f}mm"
                )

            if meta["width_mm"] > 0.0:
                left_strips.append((left_samples, meta["width_mm"]))

            if meta["bilateral"]:
                right_ctrl, right_samples = _sample_patch_mm(rig, patch, "right")
                right_ctrl_dists = skin_tree.query(right_ctrl)[0]
                right_sample_dists = skin_tree.query(right_samples)[0]
                max_endpoint_dist = max(max_endpoint_dist, float(right_ctrl_dists.max()))
                max_centerline_dist = max(max_centerline_dist, float(right_sample_dists.max()))

                if right_ctrl_dists.max() > MAX_SKIN_DIST_MM:
                    failures.append(
                        f"{pid}/right: endpoint distance {right_ctrl_dists.max():.1f}mm > {MAX_SKIN_DIST_MM:.1f}mm"
                    )
                elif right_sample_dists.max() > MAX_SKIN_DIST_MM:
                    failures.append(
                        f"{pid}/right: centerline distance {right_sample_dists.max():.1f}mm > {MAX_SKIN_DIST_MM:.1f}mm"
                    )

                mirrored_ctrl = left_ctrl.copy()
                mirrored_ctrl[:, 0] *= -1.0
                mirrored_samples = left_samples.copy()
                mirrored_samples[:, 0] *= -1.0

                ctrl_err = float(np.linalg.norm(right_ctrl - mirrored_ctrl, axis=1).max())
                sample_err = float(np.linalg.norm(right_samples - mirrored_samples, axis=1).max())
                point_sym_err = max(ctrl_err, sample_err)
                skin_sym_err = float(np.max(np.abs(left_sample_dists - right_sample_dists)))
                max_sym_err = max(max_sym_err, point_sym_err)
                max_skin_sym_err = max(max_skin_sym_err, skin_sym_err)

                if point_sym_err > MAX_MIRROR_ERR_MM:
                    failures.append(
                        f"{pid}: mirror symmetry error {point_sym_err:.3f}mm > {MAX_MIRROR_ERR_MM:.2f}mm"
                    )
                if skin_sym_err > MAX_SKIN_SYM_ERR_MM:
                    failures.append(
                        f"{pid}: skin distance symmetry diff {skin_sym_err:.2f}mm > {MAX_SKIN_SYM_ERR_MM:.1f}mm"
                    )
            else:
                midline_err = float(np.max(np.abs(left_samples[:, 0])))
                max_sym_err = max(max_sym_err, midline_err)
                if midline_err > MAX_MIRROR_ERR_MM:
                    failures.append(
                        f"{pid}: non-bilateral patch off-midline by {midline_err:.2f}mm > {MAX_MIRROR_ERR_MM:.2f}mm"
                    )
        except (KeyError, TypeError, ValueError) as exc:
            failures.append(f"{pid}: geometry evaluation failed: {exc}")

    missing_patch_regions = [r for r, count in region_counts.items() if count == 0]
    if missing_patch_regions:
        failures.append(f"patches missing required regions: {missing_patch_regions}")

    gap_count, unnamed_gaps = _compute_unnamed_gaps(skin_pts_mm, left_strips)

    report = {
        "patch_count": len(patches),
        "region_counts": region_counts,
        "max_endpoint_skin_dist_mm": round(max_endpoint_dist, 2),
        "max_centerline_skin_dist_mm": round(max_centerline_dist, 2),
        "max_bulge_mm": round(max_bulge, 2),
        "max_groove_mm": round(max_groove, 2),
        "max_symmetry_err_mm": round(max_sym_err, 3),
        "max_skin_symmetry_err_mm": round(max_skin_sym_err, 3),
        "unnamed_gap_vertex_count": gap_count,
        "unnamed_gaps": unnamed_gaps,
    }
    return len(failures) == 0, report, failures


def _build_valid_synthetic_data():
    def _patch(pid, name, region, origin_j, origin_mm, ins_j, ins_mm, driver, bilateral=True):
        return {
            "id": pid,
            "name": name,
            "region": region,
            "bilateral": bilateral,
            "kind": "muscle",
            "origin": {"joint": origin_j, "local_mm": origin_mm},
            "insertion": {"joint": ins_j, "local_mm": ins_mm},
            "via": [],
            "width_mm": 40.0,
            "bulge_mm": 10.0,
            "groove_mm": 2.0,
            "driver_joints": driver,
            "source": "synthetic self-test",
            "confidence": "yaklaşık",
        }

    return {
        "schema": SCHEMA_ID,
        "rig": "horse",
        "units": "mm",
        "sides": ["left", "right"],
        "regions": list(REQUIRED_REGIONS),
        "patches": [
            _patch("syn_head", "Synth masseter", "head",
                   "head", [116.0, -180.0, 47.0], "head", [105.0, -210.0, 110.0], ["jaw"]),
            _patch("syn_neck", "Synth splenius", "neck",
                   "neck.2", [110.0, 10.0, 0.0], "neck.3", [95.0, 15.0, 0.0], ["neck.2", "neck.3"]),
            _patch("syn_shoulder", "Synth deltoid", "shoulder_chest",
                   "{side}_front.scapula", [140.0, -370.0, -45.0], "{side}_front.upper", [65.0, -40.0, -55.0],
                   ["{side}_front.upper"]),
            _patch("syn_forelimb", "Synth extensor", "forelimb",
                   "{side}_front.lower", [80.0, -30.0, 10.0], "{side}_front.wrist", [40.0, 40.0, 10.0],
                   ["{side}_front.lower", "{side}_front.wrist"]),
            _patch("syn_trunk", "Synth longissimus", "trunk",
                   "spine.1", [140.0, 80.0, 0.0], "spine.3", [140.0, 80.0, 0.0], ["spine.1", "spine.2"]),
            _patch("syn_hind", "Synth gluteus", "hind",
                   "pelvis", [137.0, 4.8, 23.8], "{side}_hind.upper", [62.0, 37.5, -10.0],
                   ["{side}_hind.upper"]),
        ],
    }


def _snap_synthetic_baseline(rig, skin_pts_mm):
    """Ensure every synthetic baseline patch sits cleanly on rest skin."""
    data = _build_valid_synthetic_data()
    tree = cKDTree(skin_pts_mm)
    for p in data["patches"]:
        for key in ("origin", "insertion"):
            node = p[key]
            jname = _resolve_joint(node["joint"], "left")
            wpt = _world_point_mm(rig, node, "left")
            _, idx = tree.query(wpt)
            snapped_local = skin_pts_mm[idx] - rig.rest[jname] * 1000.0
            node["local_mm"] = [round(float(v), 2) for v in snapped_local]
    return data


def _run_self_test(rig, skin_pts_mm):
    base_data = None
    if SURFACE_JSON.exists():
        loaded = json.loads(SURFACE_JSON.read_text(encoding="utf-8"))
        ok_loaded, _, _ = validate(loaded, rig, skin_pts_mm)
        if ok_loaded:
            base_data = loaded

    if base_data is None:
        base_data = _snap_synthetic_baseline(rig, skin_pts_mm)
        ok_base, _, base_failures = validate(base_data, rig, skin_pts_mm)
        if not ok_base:
            print(f"SELF-TEST FAIL: synthetic baseline invalid: {base_failures}")
            return False

    cases = []

    # (a) endpoint > 40 mm from skin
    d_a = copy.deepcopy(base_data)
    d_a["patches"][0]["origin"]["local_mm"] = [500.0, 0.0, 0.0]
    cases.append(("a_endpoint_gt_40mm", d_a))

    # (b) centerline midpoint > 40 mm from skin while both endpoints <= 40 mm
    d_b = copy.deepcopy(base_data)
    d_b["patches"][0]["bilateral"] = False
    d_b["patches"][0]["via"] = []
    d_b["patches"][0]["origin"] = {"joint": "pelvis", "local_mm": [0.0, 163.8, 15.2]}
    d_b["patches"][0]["insertion"] = {"joint": "head", "local_mm": [0.0, 93.9, 11.8]}
    d_b["patches"][0]["driver_joints"] = ["spine.2"]
    cases.append(("b_midpoint_gt_40mm", d_b))

    # (c) invalid driver joint name
    d_c = copy.deepcopy(base_data)
    d_c["patches"][0]["driver_joints"] = ["nonexistent_driver_joint"]
    cases.append(("c_invalid_driver_joint", d_c))

    # (d) bulge_mm = 25.0 (> 20)
    d_d = copy.deepcopy(base_data)
    d_d["patches"][0]["bulge_mm"] = 25.0
    cases.append(("d_bulge_gt_20", d_d))

    # (e) groove_mm = 5.5 (> 4)
    d_e = copy.deepcopy(base_data)
    d_e["patches"][0]["groove_mm"] = 5.5
    cases.append(("e_groove_gt_4", d_e))

    # (f) broken left-right symmetry (non-bilateral patch off-midline at X=100)
    d_f = copy.deepcopy(base_data)
    d_f["patches"].append({
        "id": "asym_off_midline",
        "name": "Asymmetric off-midline patch",
        "region": "trunk",
        "bilateral": False,
        "kind": "muscle",
        "origin": {"joint": "spine.2", "local_mm": [100.0, 70.6, 28.3]},
        "insertion": {"joint": "spine.2", "local_mm": [100.0, 70.6, 0.0]},
        "via": [],
        "width_mm": 30.0,
        "bulge_mm": 8.0,
        "groove_mm": 1.5,
        "driver_joints": ["spine.2"],
        "source": "synthetic self-test",
        "confidence": "yaklaşık",
    })
    cases.append(("f_broken_symmetry", d_f))

    missed = []
    for label, mutated in cases:
        ok, _, fails = validate(mutated, rig, skin_pts_mm)
        if ok:
            missed.append(label)
        else:
            print(f"  caught {label}: {fails[0]}")

    if missed:
        print(f"SELF-TEST FAIL (missed: {missed})")
        return False
    print("SELF-TEST PASS (6/6 corruptions rejected)")
    return True


def _load_rig_and_skin():
    body = json.loads(BODY_JSON.read_text(encoding="utf-8"))
    rig = rm.Rig(json.loads((rm.ASSETS / f"rigs/{body['rig']}.json").read_text(encoding="utf-8")))
    skin_pts_mm = bc.make(rig, body, levels=2)["points"] * 1000.0
    return rig, skin_pts_mm


def main():
    parser = argparse.ArgumentParser(description="Validate horse surface anatomy patches.")
    parser.add_argument("--self-test", action="store_true", help="Run 6 corruption self-tests")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rig, skin_pts_mm = _load_rig_and_skin()

    if args.self_test:
        passed = _run_self_test(rig, skin_pts_mm)
        raise SystemExit(0 if passed else 1)

    data = json.loads(SURFACE_JSON.read_text(encoding="utf-8"))
    ok, report, failures = validate(data, rig, skin_pts_mm)
    elapsed = time.perf_counter() - t0

    print(f"patches={report['patch_count']} regions={report['region_counts']}")
    print(
        f"skin_dist_mm: endpoint_max={report['max_endpoint_skin_dist_mm']:.2f} "
        f"centerline_max={report['max_centerline_skin_dist_mm']:.2f} (limit {MAX_SKIN_DIST_MM:.1f})"
    )
    print(
        f"relief_mm: bulge_max={report['max_bulge_mm']:.2f} (limit {MAX_BULGE_MM:.1f}) "
        f"groove_max={report['max_groove_mm']:.2f} (limit {MAX_GROOVE_MM:.1f})"
    )
    print(
        f"symmetry_err_mm: point_max={report['max_symmetry_err_mm']:.3f} (limit {MAX_MIRROR_ERR_MM:.2f}) "
        f"skin_diff_max={report['max_skin_symmetry_err_mm']:.3f} (limit {MAX_SKIN_SYM_ERR_MM:.1f})"
    )
    print(f"unnamed_gaps (clearance > {GAP_CLEARANCE_MM:.0f}mm): {report['unnamed_gap_vertex_count']} vertices")
    for gap in report["unnamed_gaps"][:8]:
        c = gap["centroid_mm"]
        print(
            f"  gap {gap['zone']}: count={gap['count']} "
            f"centroid=({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f})mm max_clr={gap['max_clearance_mm']:.1f}mm"
        )
    print(f"elapsed={elapsed:.2f}s")

    if not ok:
        for msg in failures:
            print(f"FAIL: {msg}")
        print("FAIL")
        raise SystemExit(1)
    print("PASS")


if __name__ == "__main__":
    main()
