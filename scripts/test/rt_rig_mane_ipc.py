"""Verify P22b/P24e horse/wolf mane groom, height scaling, drape geometry, and single-step undo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # noqa: E402


def _measure_mane_tail(ipc: RtIpc, groom_name: str, tail_length_expected: float) -> dict:
    info = ipc.call("hair.get", name=groom_name, include_strands=True)
    strands = info.get("strands", [])
    assert strands, f"no strands in {groom_name}"
    mane_draped = 0
    mane_total = 0
    forelock_ok = 0
    inside_points = 0
    total_mane_points = 0
    tail_drops = []
    for s in strands:
        pts = s.get("points", [])
        if len(pts) < 2:
            continue
        root = pts[0]
        tip = pts[-1]
        if root[2] <= -0.35:
            tail_drops.append(root[1] - tip[1])
        else:
            mane_total += 1
            for pt in pts:
                total_mane_points += 1
                # A mane strand that collapses into the inner midline near the neck without dropping outside is flagged.
                if root[2] < 0.40 and abs(pt[0]) < 0.003 and pt[1] < root[1] - 0.02:
                    inside_points += 1
            if tip[1] < root[1] and (abs(tip[0]) > abs(root[0]) or root[2] >= 0.40):
                mane_draped += 1
            if root[2] >= 0.40 and tip[2] >= root[2] * 0.85:
                forelock_ok += 1
    assert mane_total > 0, f"no mane strands in {groom_name}"
    assert inside_points == 0, (
        f"mane points inside neck midline: {inside_points}/{total_mane_points} in {groom_name}"
    )
    drape_ratio = mane_draped / mane_total
    assert drape_ratio >= 0.90, f"mane not draped ({drape_ratio:.2f} < 0.90) in {groom_name}"
    assert forelock_ok > 0, f"missing forelock on forehead in {groom_name}"
    if tail_drops:
        max_drop = max(tail_drops)
        assert max_drop >= 0.80 * tail_length_expected, (
            f"tail drop {max_drop:.3f} < 0.80 * {tail_length_expected:.3f}"
        )
    return {
        "mane_draped_ratio": round(drape_ratio, 3),
        "forelock": forelock_ok,
        "inside_points": inside_points,
        "total_mane_points": total_mane_points,
    }


def main() -> int:
    ipc = RtIpc()
    for tag in ("P22HorseFull", "P22HorseHalf", "P22Wolf"):
        ipc.try_call("rig.delete", character=tag)

    # 1. Horse at default height -> _mane groom exists and drapes downward.
    full_body = ipc.call("rig.create_body", character="P22HorseFull", body="horse")
    full_height = float(full_body["height"])
    g_full = ipc.call(
        "hair.create",
        mesh="P22HorseFull_Body",
        name="HorseFurFull",
        use_mesh_map=True,
        settings={"guide_count": 200, "children_per_guide": 2},
    )
    grooms = {g["name"]: g for g in ipc.call("hair.list")}
    mane_full = grooms.get(f"{g_full['name']}_mane")
    assert mane_full and mane_full["guide_count"] > 0, f"missing horse _mane: {list(grooms)}"
    stats = _measure_mane_tail(ipc, mane_full["name"], tail_length_expected=0.58)

    # Undo removes both the main groom and _mane in one step.
    ipc.call("undo")
    grooms_after_undo = {g["name"] for g in ipc.call("hair.list")}
    assert g_full["name"] not in grooms_after_undo and mane_full["name"] not in grooms_after_undo, grooms_after_undo

    # Re-create full horse fur and compare against 0.5x scaled horse.
    g_full = ipc.call(
        "hair.create",
        mesh="P22HorseFull_Body",
        name="HorseFurFull",
        use_mesh_map=True,
        settings={"guide_count": 200, "children_per_guide": 2},
    )
    ipc.call("rig.create_body", character="P22HorseHalf", body="horse", height=full_height * 0.5)
    g_half = ipc.call(
        "hair.create",
        mesh="P22HorseHalf_Body",
        name="HorseFurHalf",
        use_mesh_map=True,
        settings={"guide_count": 200, "children_per_guide": 2},
    )
    grooms_both = {g["name"]: g for g in ipc.call("hair.list")}
    mane_half = grooms_both.get(f"{g_half['name']}_mane")
    assert mane_half and mane_half["guide_count"] > 0, f"missing half horse _mane: {list(grooms_both)}"
    ratio = mane_half["settings"]["length"] / max(1e-6, mane_full["settings"]["length"])
    assert 0.45 <= ratio <= 0.55, f"expected ~0.5 length ratio, got {ratio}"

    # 2. Wolf -> no _mane groom.
    ipc.call("rig.create_body", character="P22Wolf", body="wolf")
    g_wolf = ipc.call(
        "hair.create",
        mesh="P22Wolf_Body",
        name="WolfFur",
        use_mesh_map=True,
        settings={"guide_count": 200, "children_per_guide": 2},
    )
    grooms_wolf = {g["name"] for g in ipc.call("hair.list")}
    assert f"{g_wolf['name']}_mane" not in grooms_wolf, grooms_wolf

    print(json.dumps({"result": "PASS", "full_mane": mane_full["guide_count"], "half_ratio": round(ratio, 3), **stats}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
