"""External Studio IPC smoke test for the unified atmosphere operator.

Default mode is read-only and only asks for ``world.atmosphere(status)``.
``--exercise`` requires an already disposable paused scene. It tests rain,
snow, auto-surface, preview and undo. It never opens or saves projects.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any


STATUS_FIELDS = (
    "quality", "resolved", "wind_hz", "steps", "divisor", "interleave", "near_rain",
    "rt_steps", "rt_bounces", "hour", "cycle", "day_minutes", "peak", "noon_azimuth",
    "sun_elevation", "sun_azimuth", "sun_intensity", "direct_intensity", "wind_mps",
    "wind_angle", "temperature_c", "coverage", "cloud_base_m", "cloud_thickness_m",
    "cloud_type", "low_enabled", "low_base_m", "low_thickness_m", "low_coverage",
    "valley_enabled", "valley_fog", "valley_lift", "valley_strength", "storm_enabled",
    "storm_column", "storm_x", "storm_z", "storm_radius_m", "storm_intensity", "storm_rain",
    "lightning_intensity", "ground_fraction", "rain_mm_h", "form", "lightning_per_minute",
    "fog_density", "surface", "amount", "auto_surface", "shelter_material_id", "elapsed_s",
    "timeline", "preview", "preview_seconds",
)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def atmosphere(ipc: Any, operation: str, **config: Any) -> dict[str, Any]:
    """Call the Studio-side world.atmosphere operation, not Player operator."""
    result = ipc.call("world.atmosphere", operation=operation, config=config)
    if not isinstance(result, dict):
        raise AssertionError(f"world.atmosphere({operation}) returned {result!r}")
    return result


def assert_status(status: dict[str, Any]) -> None:
    missing = [key for key in STATUS_FIELDS if key not in status]
    assert not missing, f"atmosphere status is missing Player fields: {missing}"
    assert isinstance(status["preview"], bool), status["preview"]
    assert _number(status["preview_seconds"]), status["preview_seconds"]
    assert status["preview_seconds"] >= 0.0, status["preview_seconds"]
    assert isinstance(status["auto_surface"], bool), status["auto_surface"]
    assert isinstance(status["timeline"], list), status["timeline"]


def _stable_status(status: dict[str, Any]) -> dict[str, Any]:
    """Exclude counters that may move between two read-only IPC replies."""
    result = {key: status[key] for key in STATUS_FIELDS}
    result.pop("elapsed_s", None)
    result.pop("preview_seconds", None)
    return result


def read_only(ipc: Any) -> dict[str, Any]:
    after = atmosphere(ipc, "status")
    assert_status(after)
    return after


def expect_rejected(ipc: Any, operation: str, **config: Any) -> str:
    ok, value = ipc.try_call("world.atmosphere", operation=operation, config=config)
    assert not ok, f"invalid atmosphere input was accepted: {operation} {config}"
    return str(value)


def exercise(ipc: Any) -> dict[str, Any]:
    transport = ipc.call("timeline.transport")
    if (ipc.call("project.path") or ipc.call("scatter.list_groups") or
            ipc.call("scene.list_objects") not in ([], ["Default_Cube"]) or
            transport["playing"] or transport["script_driving"]):
        raise RuntimeError("Use a disposable paused new Studio scene.")
    initial = atmosphere(ipc, "status")
    assert_status(initial)
    assert not any(initial[k] for k in
                   ("preview", "auto_surface", "cycle", "timeline", "can_undo", "has_playback"))
    assert not initial["surface_field"]["active"]

    report: dict[str, Any] = {"initial": initial}
    try:
        rain = atmosphere(ipc, "apply", form="rain", coverage=0.75,
                          rain_mm_h=18.0, surface="wet", amount=0.45,
                          auto_surface=False)
        assert_status(rain)
        assert rain["form"] == "rain" and rain["surface"] == "wet", rain
        assert not rain["auto_surface"], rain
        report["rain"] = rain

        undone = atmosphere(ipc, "undo")
        assert_status(undone)
        assert _stable_status(undone) == _stable_status(initial), "atmosphere undo did not restore"
        report["undo"] = undone

        for day, expected in ((16, "snow"), (190, "none")):
            weather = atmosphere(ipc, "season", day=day)
            assert weather["surface"] == expected and weather["auto_surface"]
        expect_rejected(ipc, "season", day=366)
        expect_rejected(ipc, "project_save", confirm=True)
        expect_rejected(ipc, "preview", enabled=1)
        saved = atmosphere(ipc, "startup", enabled=True)
        assert saved["has_playback"]
        assert not atmosphere(ipc, "undo")["has_playback"]
        snow = atmosphere(ipc, "preset", name="snow")
        assert_status(snow)
        assert snow["form"] == "snow" and snow["surface"] == "snow", snow
        assert snow["auto_surface"], snow
        report["snow"] = snow

        error = expect_rejected(ipc, "apply", temperature_c=1000.0)
        assert "temperature_c" in error, error
        report["bad_input"] = error

        preview_start = atmosphere(ipc, "preview", enabled=True)
        assert_status(preview_start)
        assert preview_start["preview"], preview_start
        assert isinstance(preview_start["preview_seconds"], (int, float)), preview_start
        for _ in range(80):
            time.sleep(0.1)
            preview_mid = atmosphere(ipc, "status")
            if preview_mid["amount"] > snow["amount"] and preview_mid["surface_field"]["active"]:
                break
        assert preview_mid["amount"] > snow["amount"]
        assert preview_mid["surface_field"]["active"]
        assert ipc.call("timeline.transport")["frame"] == transport["frame"]
        assert_status(preview_mid)
        assert preview_mid["preview_seconds"] > preview_start["preview_seconds"], (
            preview_start, preview_mid)
        preview_paused = atmosphere(ipc, "preview", enabled=False)
        time.sleep(0.20)
        preview_after_pause = atmosphere(ipc, "status")
        assert_status(preview_after_pause)
        assert abs(preview_after_pause["preview_seconds"] -
                   preview_paused["preview_seconds"]) < 0.05, (
                       preview_paused, preview_after_pause)
        report["preview"] = {"start": preview_start, "mid": preview_mid,
                              "paused": preview_paused, "after_pause": preview_after_pause}

        disabled = atmosphere(ipc, "preview", enabled=False)
        assert_status(disabled)
        assert not disabled["preview"], disabled
        report["preview_disabled"] = disabled
    finally:
        atmosphere(ipc, "preview", enabled=False)
        if atmosphere(ipc, "status")["has_playback"]:
            atmosphere(ipc, "startup", enabled=False)
        restored = atmosphere(ipc, "reset")
        assert_status(restored)
        assert not restored["preview"], restored
        report["restored"] = restored

    print(json.dumps({"result": "PASS", **report}, indent=2, sort_keys=True))
    return report


def compare_player(studio: Any) -> dict[str, Any]:
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc

    a = read_only(studio)
    player = RtIpc(PLAYER_PIPE_NAME)
    try:
        b = player.call("player.operator", operation="atmosphere.status", config={})
    finally:
        player.close()
    path = studio.call("project.path")
    if isinstance(path, dict):
        path = path.get("path")
    if not path or not b.get("project") or Path(path).resolve() != Path(b["project"]).resolve():
        raise RuntimeError("Open the same RTP in Studio and Player before comparing.")
    if a["preview"] or studio.call("timeline.transport")["playing"] or any(
            row[k] for row in (a, b) for k in ("cycle", "timeline", "auto_surface")):
        raise RuntimeError("Compare stationary settings with clocks and accumulation off.")

    def matches(left, right):
        if _number(left) and _number(right):
            return math.isclose(left, right, abs_tol=1e-4, rel_tol=1e-5)
        return left == right

    device = {"quality", "resolved", "steps", "divisor", "interleave", "wind_hz",
              "rt_steps", "rt_bounces", "near_rain"}
    fields = set(_stable_status(a)) - {"preview"}
    differences = {key: [a[key], b[key]] for key in sorted(fields)
                   if not matches(a[key], b[key])}
    for key in ("active", "rate_mm_h", "object_snow_enabled"):
        pair = [row["surface_field"][key] for row in (a, b)]
        if not matches(*pair):
            differences["surface_field." + key] = pair
    scene = {k: v for k, v in differences.items() if k not in device}
    if scene:
        raise AssertionError({"Studio / Player": scene})
    return {"project": path, "device_overrides": differences}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-player", action="store_true",
                      help="read same-project Studio and Player settings without edits")
    mode.add_argument("--exercise", action="store_true",
                        help="exercise the current disposable paused Studio scene")
    args = parser.parse_args()

    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    from rt_ipc import RtIpc

    ipc = RtIpc()
    try:
        if args.compare_player:
            print(json.dumps({"result": "PASS", **compare_player(ipc)}, indent=2))
        elif args.exercise:
            exercise(ipc)
        else:
            print(json.dumps({"result": "PASS", "status": read_only(ipc)},
                             indent=2, sort_keys=True))
    finally:
        ipc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
