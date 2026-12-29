"""K-C7 regression check: creating and deleting a second character must not reset the first.

Usage (while RayTrophi Studio is open on a disposable scene):
    python scripts/test/rt_k_c7_two_char_ipc.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_ipc  # type: ignore


TOL = 1e-3


def flatten_numeric_values(controls: list[dict]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for c in controls:
        cid = c["id"]
        vals: dict[str, float] = {}
        for k, v in (c.get("values") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals[k] = float(v)
            elif isinstance(v, list):
                for idx, item in enumerate(v):
                    if isinstance(item, (int, float)) and not isinstance(item, bool):
                        vals[f"{k}[{idx}]"] = float(item)
        out[cid] = vals
    return out


def assert_controls_match(
    label: str,
    expected: dict[str, dict[str, float]],
    actual: dict[str, dict[str, float]],
    tol: float = TOL,
) -> None:
    if set(expected.keys()) != set(actual.keys()):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise AssertionError(f"{label}: control keys changed missing={missing} extra={extra}")
    diffs: list[str] = []
    for cid in sorted(expected):
        ev = expected[cid]
        av = actual[cid]
        for k in sorted(set(ev) | set(av)):
            e = ev.get(k, float("nan"))
            a = av.get(k, float("nan"))
            if not (math.isfinite(e) and math.isfinite(a)) or abs(e - a) > tol:
                diffs.append(f"{cid}.{k}: expected={e:.6f} actual={a:.6f} diff={a - e:.6f}")
    if diffs:
        raise AssertionError(f"{label}: {len(diffs)} mismatch(es):\n  " + "\n  ".join(diffs[:12]))


def main() -> int:
    client = rt_ipc.RtIpc()

    def call(method: str, **params):
        res = client.call(method, **params)
        if isinstance(res, dict) and "__error" in res:
            raise RuntimeError(f"{method} failed: {res}")
        return res

    call("project.new")
    created_a = call("rig.create_body", character="qaC", body="wolf", height=0.8)
    assert created_a.get("control_count", 0) > 0, f"qaC has no controls: {created_a}"

    # Pose character A's hind-left paw (matches the K-C7 report scenario).
    call("control.set", character="qaC", control="paw_HL", value={"rx": 27.1, "ty": 0.05})
    before = flatten_numeric_values(call("control.list", character="qaC")["controls"])
    assert abs(before["paw_HL"]["rx"] - 27.1) <= 0.6 or before["paw_HL"]["rx"] > 10.0, (
        f"Unexpected initial qaC paw_HL rx: {before['paw_HL']}"
    )

    # Create character B; character A's pose must remain untouched.
    created_b = call("rig.create_body", character="qaD", body="wolf", height=0.8)
    after_create = flatten_numeric_values(call("control.list", character="qaC")["controls"])
    assert_controls_match("after_create_B", before, after_create)

    # Delete character B's meshes; character A's pose must still remain untouched.
    for item in created_b.get("meshes", []):
        mesh_name = item.get("mesh")
        if mesh_name:
            call("scene.delete", name=mesh_name)
    after_delete = flatten_numeric_values(call("control.list", character="qaC")["controls"])
    assert_controls_match("after_delete_B", before, after_delete)

    print(f"PASS K-C7: {len(before)} controls of qaC stayed within {TOL} after create/delete qaD")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
