"""Permanent quadruped action second-difference jump check (H-4B).

Measures per-frame second-difference position jumps on quadruped leg joints
across all discovered quadruped rigs and actions, normalized by rest leg
length. Normal actions must stay <= 4% of leg length; impact actions
(hit, recoil, kick) must stay <= 6% of leg length.

Usage:
    python -B scripts/test/check_action_jumps.py
    python -B scripts/test/check_action_jumps.py --self-test
    python -B scripts/test/check_action_jumps.py --species horse,wolf --top 20
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CHAR_SCRIPTS = ROOT / "scripts" / "character"
if str(CHAR_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(CHAR_SCRIPTS))

import rig_actions as ra  # noqa: E402
import rig_motion as rm  # noqa: E402

QUADRUPED_LEGS = ("left_front", "right_front", "left_hind", "right_hind")
LEG_SEGMENTS = (("upper", "lower"), ("lower", "wrist"), ("wrist", "toe"), ("toe", "tip"))
INSPECTED_PARTS = ("lower", "wrist", "toe", "tip")

IMPACT_ACTIONS = frozenset({"hit", "recoil", "kick"})
NORMAL_LIMIT = 0.04
IMPACT_LIMIT = 0.06
EXPECTED_QUADRUPED_COUNT = 11


def is_impact_action(action_name: str) -> bool:
    """Return True if action_name is an impact action allowing 6% jump tolerance."""
    low = action_name.lower()
    return low in IMPACT_ACTIONS or any(tok in IMPACT_ACTIONS for tok in low.split("_"))


def action_limit(action_name: str) -> float:
    """Return maximum allowed second-difference / leg_len ratio for an action."""
    return IMPACT_LIMIT if is_impact_action(action_name) else NORMAL_LIMIT


def discover_quadruped_species() -> list[str]:
    """Discover all quadruped species in RayTrophiStudio/assets/characters/rigs/*.json."""
    rigs_dir = rm.ASSETS / "rigs"
    species: list[str] = []
    for path in sorted(rigs_dir.glob("*.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        if spec.get("plan") == "quadruped":
            species.append(path.stem)
    if len(species) != EXPECTED_QUADRUPED_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_QUADRUPED_COUNT} quadruped rigs in {rigs_dir}, "
            f"found {len(species)}: {species}"
        )
    return species


def load_rig(species: str) -> rm.Rig:
    """Load a quadruped rig by species stem name."""
    rig_path = rm.ASSETS / "rigs" / f"{species}.json"
    return rm.Rig(json.loads(rig_path.read_text(encoding="utf-8")))


def compute_leg_lengths(rig: rm.Rig) -> dict[str, float]:
    """Compute Euclidean rest leg lengths (upper->lower->wrist->toe->tip) in meters."""
    lengths: dict[str, float] = {}
    for leg in QUADRUPED_LEGS:
        total = 0.0
        for a, b in LEG_SEGMENTS:
            ja = f"{leg}.{a}"
            jb = f"{leg}.{b}"
            total += float(np.linalg.norm(rig.rest[jb] - rig.rest[ja]))
        if total <= 0.0:
            raise ValueError(f"Non-positive leg length for {leg}: {total}")
        lengths[leg] = total
    return lengths


def evaluate_action_frames(
    species: str,
    action_name: str,
    rig_names: list[str],
    leg_lengths: dict[str, float],
    frames: list[dict],
) -> list[dict]:
    """Compute peak second-difference jump metrics for each leg joint in one action."""
    if len(frames) < 3:
        return []
    name_set = set(rig_names)
    limit = action_limit(action_name)
    entries: list[dict] = []

    for leg in QUADRUPED_LEGS:
        leg_len = leg_lengths[leg]
        joints = [f"{leg}.{part}" for part in INSPECTED_PARTS if f"{leg}.{part}" in name_set]
        if not joints:
            continue
        positions = np.array([[f["pos"][j] for j in joints] for f in frames], dtype=float)
        second_diff = np.linalg.norm(
            positions[2:] - 2.0 * positions[1:-1] + positions[:-2],
            axis=2,
        )
        for j_idx, joint in enumerate(joints):
            col = second_diff[:, j_idx]
            peak_idx = int(np.argmax(col))
            jump_m = float(col[peak_idx])
            ratio = jump_m / leg_len
            entries.append({
                "species": species,
                "action": action_name,
                "leg": leg,
                "joint": joint,
                "frame": peak_idx + 1,
                "jump_mm": jump_m * 1000.0,
                "leg_len_mm": leg_len * 1000.0,
                "pct_leg": ratio * 100.0,
                "limit_pct": limit * 100.0,
                "ratio": ratio,
                "limit": limit,
                "status": "FAIL" if ratio > limit else "PASS",
            })
    return entries


def _evaluate_species_worker(species: str) -> dict:
    """Solve all actions for one species and return jump measurements."""
    rig = load_rig(species)
    leg_lengths = compute_leg_lengths(rig)
    acts = ra.actions(rig)
    entries: list[dict] = []
    for action_name, act in acts.items():
        frames = ra.solve(rig, act)
        entries.extend(
            evaluate_action_frames(species, action_name, rig.names, leg_lengths, frames)
        )
    return {
        "species": species,
        "action_count": len(acts),
        "entries": entries,
    }


def entry_sort_key(entry: dict) -> tuple[bool, float, float]:
    """Sort failing entries first, then by normalized severity and pct_leg descending."""
    return (
        entry["status"] == "FAIL",
        entry["ratio"] / entry["limit"],
        entry["pct_leg"],
    )


def run_check(species_list: list[str], workers: int | None = None) -> dict:
    """Evaluate selected quadruped species in parallel and aggregate results."""
    t0 = time.perf_counter()
    max_workers = min(len(species_list), workers or (os.cpu_count() or 4))
    all_entries: list[dict] = []
    total_actions = 0

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_evaluate_species_worker, species_list):
            total_actions += res["action_count"]
            all_entries.extend(res["entries"])

    elapsed = time.perf_counter() - t0
    sorted_entries = sorted(all_entries, key=entry_sort_key, reverse=True)
    failing_entries = [e for e in sorted_entries if e["status"] == "FAIL"]
    failing_actions = sorted({(e["species"], e["action"]) for e in failing_entries})
    worst = max(all_entries, key=lambda e: (e["ratio"] / e["limit"], e["pct_leg"])) if all_entries else None
    overall_status = "FAIL" if failing_entries else "PASS"

    return {
        "status": overall_status,
        "species_count": len(species_list),
        "actions_count": total_actions,
        "entries_count": len(sorted_entries),
        "fail_count": len(failing_entries),
        "failed_actions_count": len(failing_actions),
        "worst": worst,
        "elapsed_seconds": elapsed,
        "entries": sorted_entries,
    }


def format_table(entries: list[dict], top_n: int) -> str:
    """Format the top-N worst jump entries as a readable fixed-width table."""
    rows = entries[: max(0, top_n)]
    header = (
        f"{'species':10} {'action':11} {'joint':18} {'frame':>5} "
        f"{'jump_mm':>8} {'pct_leg':>8} {'limit_pct':>9} {'status':6}"
    )
    lines = [header, "-" * len(header)]
    for e in rows:
        lines.append(
            f"{e['species']:10} {e['action']:11} {e['joint']:18} {e['frame']:5d} "
            f"{e['jump_mm']:8.2f} {e['pct_leg']:7.3f}% {e['limit_pct']:8.1f}% {e['status']:6}"
        )
    return "\n".join(lines)


def format_summary(report: dict) -> str:
    """Format the single-line final summary."""
    worst = report["worst"]
    if worst is None:
        worst_desc = "none"
    else:
        worst_desc = (
            f"{worst['species']}.{worst['action']}.{worst['joint']}@f{worst['frame']}="
            f"{worst['jump_mm']:.2f}mm({worst['pct_leg']:.2f}%/{worst['limit_pct']:.1f}%)"
        )
    return (
        f"{report['status']} | species={report['species_count']} "
        f"actions={report['actions_count']} fails={report['fail_count']} "
        f"worst={worst_desc} | elapsed={report['elapsed_seconds']:.2f}s"
    )


def run_self_test() -> int:
    """Verify synthetic smooth, intermediate (4%-6%), and large (>6%) jumps."""
    discovered = discover_quadruped_species()
    assert len(discovered) == EXPECTED_QUADRUPED_COUNT

    rig = load_rig(discovered[0])
    leg_lengths = compute_leg_lengths(rig)
    test_leg = "left_front"
    test_joint = f"{test_leg}.tip"
    leg_len = leg_lengths[test_leg]

    def make_frames(jump_ratio: float, inject_frame: int = 10, n_frames: int = 25) -> list[dict]:
        # Smooth constant-velocity baseline has zero second difference; inject a
        # single-frame displacement of 0.5 * jump_ratio * leg_len so ||p[i+1]-2p[i]+p[i-1]||
        # equals jump_ratio * leg_len at inject_frame (Wait: single-frame spike delta produces
        # second diff of -2*delta at i, and +delta at i-1 and i+1, so max is 2*delta).
        delta = 0.5 * jump_ratio * leg_len
        frames: list[dict] = []
        for idx in range(n_frames):
            pos = {name: np.array([0.0, 0.0, 0.005 * idx], dtype=float) for name in rig.names}
            if idx == inject_frame:
                pos[test_joint] = pos[test_joint] + np.array([0.0, delta, 0.0], dtype=float)
            frames.append({"pos": pos})
        return frames

    def max_status(action_name: str, frames: list[dict]) -> tuple[str, dict]:
        entries = evaluate_action_frames(discovered[0], action_name, rig.names, leg_lengths, frames)
        tip_entry = next(e for e in entries if e["joint"] == test_joint)
        overall = "FAIL" if any(e["status"] == "FAIL" for e in entries) else "PASS"
        return overall, tip_entry

    # 1. Smooth trajectory -> PASS on both normal and impact actions
    smooth_frames = make_frames(0.0)
    st_norm, e_norm = max_status("lie", smooth_frames)
    st_imp, e_imp = max_status("hit", smooth_frames)
    assert st_norm == "PASS" and e_norm["pct_leg"] < 1e-9, e_norm
    assert st_imp == "PASS" and e_imp["pct_leg"] < 1e-9, e_imp

    # 2. Intermediate jump (5% of leg length: between 4% and 6%)
    #    -> FAIL on normal action, PASS on impact actions (hit, recoil, kick)
    mid_frames = make_frames(0.05, inject_frame=10)
    st_mid_norm, e_mid_norm = max_status("lie", mid_frames)
    assert st_mid_norm == "FAIL" and e_mid_norm["frame"] == 10, e_mid_norm
    for imp_act in ("hit", "recoil", "kick"):
        st_mid_imp, e_mid_imp = max_status(imp_act, mid_frames)
        assert st_mid_imp == "PASS" and abs(e_mid_imp["pct_leg"] - 5.0) < 1e-6, (imp_act, e_mid_imp)

    # 3. Large jump (7% of leg length: > 6%) -> FAIL on both normal and impact actions
    big_frames = make_frames(0.07, inject_frame=12)
    st_big_norm, e_big_norm = max_status("roll", big_frames)
    assert st_big_norm == "FAIL" and e_big_norm["frame"] == 12, e_big_norm
    for imp_act in ("hit", "recoil", "kick"):
        st_big_imp, e_big_imp = max_status(imp_act, big_frames)
        assert st_big_imp == "FAIL" and e_big_imp["frame"] == 12, (imp_act, e_big_imp)

    print(
        f"PASS self-test: discovered={len(discovered)} quadrupeds; "
        "smooth=PASS; 5%_mid(normal=FAIL, impact=PASS); 7%_high(normal=FAIL, impact=FAIL)"
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run synthetic jump tests")
    parser.add_argument(
        "--species",
        type=str,
        default=None,
        help="Comma-separated quadruped species filter (e.g. horse,wolf)",
    )
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON report")
    parser.add_argument("--top", type=int, default=15, help="Number of worst entries to print")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    all_species = discover_quadruped_species()
    if args.species:
        requested = [s.strip() for s in args.species.split(",") if s.strip()]
        if not requested:
            raise SystemExit("Error: --species filter was empty")
        unknown = [s for s in requested if s not in all_species]
        if unknown:
            raise SystemExit(
                f"Error: unknown quadruped species {unknown}; valid={all_species}"
            )
        selected_species = requested
    else:
        selected_species = all_species

    report = run_check(selected_species)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(format_table(report["entries"], args.top))
    rl_entries = [e for e in report["entries"] if e["action"] in ("roll", "lie")]
    rl_fails = [e for e in rl_entries if e["status"] == "FAIL"]
    rl_worst = max(rl_entries, key=lambda e: (e["ratio"] / e["limit"], e["pct_leg"])) if rl_entries else None
    rl_desc = (
        f"{rl_worst['species']}.{rl_worst['action']}.{rl_worst['joint']}@f{rl_worst['frame']}="
        f"{rl_worst['jump_mm']:.2f}mm({rl_worst['pct_leg']:.2f}%/{rl_worst['limit_pct']:.1f}%)"
        if rl_worst else "none"
    )
    print(f"ROLL/LIE {'FAIL' if rl_fails else 'PASS'} | fails={len(rl_fails)}/{len(rl_entries)} worst={rl_desc}")
    print(format_summary(report))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
