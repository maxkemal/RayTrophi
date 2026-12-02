"""Live IPC verification for the measured observe.check_invariants checks,
observe.snapshot and agent.get_diagnostics.

Schema checks only: unmeasured/skipped invariants are accepted when they say so
(measured=false with a reason, or skipped=true). The snapshot is written to the
system temp directory, never into the repository.
"""

import argparse
import math
import os
import tempfile

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc

NEW_CHECKS = ["light_luminance_ok", "zero_raster_as_invariant"]


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def assert_invariants_extra(result, requested):
    assert isinstance(result, dict), result
    for key in ("ok", "checked", "violations", "results", "not_measured", "skipped"):
        assert key in result, f"Missing key {key!r} in {result}"
    assert isinstance(result["ok"], bool), result
    for name in requested:
        res = result["results"].get(name)
        assert isinstance(res, dict), f"No result entry for {name}: {result}"
        accounted = (
            name in result["checked"]
            or name in result["not_measured"]
            or name in result["skipped"]
        )
        assert accounted, f"{name} is neither checked, not_measured nor skipped: {result}"
        assert isinstance(res.get("measured"), bool), res
        if name in result["not_measured"]:
            assert res["measured"] is False and isinstance(res.get("reason"), str), res
        if name in result["skipped"]:
            assert res.get("skipped") is True, res
    # Unmeasured checks must not be able to fail the run on their own.
    for name in result["not_measured"]:
        assert not any(v["check"] == name for v in result["violations"]), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true",
                        help="Connect to an open Player pipe instead of Studio.")
    parser.add_argument("--pipe", default=None, help="Explicit pipe path.")
    args = parser.parse_args()

    ipc = RtIpc(args.pipe or (PLAYER_PIPE_NAME if args.player else PIPE_NAME))
    try:
        res = ipc.call("observe.check_invariants", checks=NEW_CHECKS)
        assert_invariants_extra(res, NEW_CHECKS)
        lum = res["results"]["light_luminance_ok"]
        if lum["measured"]:
            assert _is_num(lum["mean_luminance"]) and 0.0 <= lum["mean_luminance"] <= 1.0, lum
        zr = res["results"]["zero_raster_as_invariant"]
        if res["skipped"].count("zero_raster_as_invariant"):
            assert "active_tier" in zr, zr
        print(f"PASS observe.check_invariants {NEW_CHECKS} "
              f"(ok={res['ok']}, not_measured={res['not_measured']}, skipped={res['skipped']})")

        # reachable_from_spawn: missing target must be an explicit error.
        try:
            ipc.call("observe.check_invariants", checks=["reachable_from_spawn"])
        except Exception as exc:  # noqa: BLE001
            print(f"PASS reachable_from_spawn without target rejected ({exc})")
        else:
            raise AssertionError("reachable_from_spawn without target must fail")

        # With an explicit origin it is measurable regardless of a spawn config.
        reach = ipc.call("observe.check_invariants", checks=["reachable_from_spawn"],
                         **{"from": [0.0, 0.0, 0.0], "target": [3.0, 0.0, 0.0]})
        assert_invariants_extra(reach, ["reachable_from_spawn"])
        rr = reach["results"]["reachable_from_spawn"]
        assert rr.get("method") == "straight_line_ground_probe", rr
        if rr["measured"]:
            assert isinstance(rr["reachable"], bool) and rr["samples"] >= 2, rr
        print(f"PASS reachable_from_spawn (measured={rr['measured']}, "
              f"reachable={rr.get('reachable')})")

        # Base checks still work alongside the new ones.
        mixed = ipc.call("observe.check_invariants",
                         checks=["bounds_finite", "light_luminance_ok"])
        assert "bounds_finite" in mixed["checked"], mixed
        print("PASS observe.check_invariants mixed base+measured")

        # Unknown check names are reported, not silently ignored.
        unk = ipc.call("observe.check_invariants", checks=["no_such_check"])
        assert unk["unknown_checks"] == ["no_such_check"], unk
        print("PASS observe.check_invariants unknown_checks")

        # Snapshot: camera presets must be refused.
        out_path = os.path.join(tempfile.gettempdir(), "rt_observe_snapshot_test.jpg")
        try:
            ipc.call("observe.snapshot", path=out_path, camera="top")
        except Exception:  # noqa: BLE001
            print("PASS observe.snapshot rejects camera presets")
        else:
            raise AssertionError("observe.snapshot must reject camera presets")

        try:
            snap = ipc.call("observe.snapshot", path=out_path, overwrite=True)
        except Exception as exc:  # noqa: BLE001
            assert "capture" in str(exc).lower() or "frame" in str(exc).lower(), exc
            print(f"PASS observe.snapshot (no frame available: {exc})")
        else:
            for key in ("path", "bytes", "width", "height", "probe"):
                assert key in snap, snap
            assert snap["bytes"] > 0 and os.path.getsize(out_path) == snap["bytes"], snap
            assert _is_num(snap["probe"]["mean_luminance"]), snap
            print(f"PASS observe.snapshot ({snap['width']}x{snap['height']}, {snap['bytes']} bytes)")
        finally:
            if os.path.exists(out_path):
                os.remove(out_path)

        diag = ipc.call("agent.get_diagnostics")
        assert isinstance(diag, dict), diag
        for key in ("perf", "rigid_bodies", "scene_object_count", "unavailable"):
            assert key in diag, f"Missing {key!r}: {sorted(diag)}"
        assert isinstance(diag["perf"]["sections"], list), diag["perf"]
        assert diag["rigid_bodies"]["enabled"] <= diag["rigid_bodies"]["total"], diag
        listed = {item["field"] for item in diag["unavailable"]}
        for field in ("rules_v2", "playtest", "presentation", "vram"):
            assert (field in diag) != (field in listed), (
                f"{field} must be either present or listed unavailable: {sorted(diag)}"
            )
        print(f"PASS agent.get_diagnostics (fields={sorted(k for k in diag if k != 'unavailable')}, "
              f"unavailable={sorted(listed)})")
        return 0
    finally:
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
