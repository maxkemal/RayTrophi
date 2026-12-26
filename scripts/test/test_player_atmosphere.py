"""Offline contract and opt-in live checks for the Player atmosphere console.

The default invocation only checks source/project registrations.  ``--live``
connects to an already running Player through :mod:`rt_ipc`; it never opens a
project or launches an application.  The live probe does not save settings.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STUDIO_SOURCE = ROOT / "RayTrophiStudio" / "source"
PLAYER_PROJECT = ROOT / "RayTrophiStudio" / "RayTrophiPlayer.vcxproj"
STUDIO_PROJECT = ROOT / "RayTrophiStudio" / "RayTrophiStudio.vcxproj"
ANDROID_SOURCES = ROOT / "android" / "app" / "src" / "main" / "cpp" / "player_sources.cmake"


WEATHER_FIELDS = {
    "cloud_base_m": (float, -500, 20000),
    "cloud_thickness_m": (float, 10, 15000),
    "cloud_type": (float, 0, 1),
    "low_enabled": (bool,),
    "low_base_m": (float, -500, 20000),
    "low_thickness_m": (float, 10, 15000),
    "low_coverage": (float, 0, 1),
    "valley_enabled": (bool,),
    "valley_fog": (float, 0, 1),
    "valley_lift": (float, 0, 1),
    "valley_strength": (float, 0, 10),
    "storm_enabled": (bool,),
    "storm_x": (float, -1e6, 1e6),
    "storm_z": (float, -1e6, 1e6),
    "storm_radius_m": (float, 200, 30000),
    "storm_intensity": (float, 0, 1),
    "storm_rain": (float, 0, 1),
    "storm_column": (bool,),
    "lightning_intensity": (float, 0, 10000),
    "ground_fraction": (float, 0, 1),
    "thunder_enabled": (bool,),
    "thunder_gain": (float, 0, 4),
}


STATUS_FIELDS = {
    **WEATHER_FIELDS,
    "quality": {"scene", "auto", "low", "medium", "high", "ultra", "custom"},
    "steps": (int, 16, 128),
    "divisor": (int, 1, 8),
    "interleave": (int, 1, 4),
    "near_rain": (bool,),
    "hour": (float, 0.0, 24.0),
    "cycle": (bool,),
    "day_minutes": (float, 1.0, 1440.0),
    "sun_elevation": (float, -90.0, 90.0),
    "sun_azimuth": (float, -360.0, 360.0),
    "nishita": (bool,),
    "wind_mps": (float, 0.0, 60.0),
    "rain_mm_h": (float, 0.0, 200.0),
    "coverage": (float, 0.0, 1.0),
    "lightning_per_minute": (float, 0.0, 60.0),
}


def _source_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check_registrations() -> None:
    """Check the shared Player source is wired into all three targets."""
    include_candidates = sorted((STUDIO_SOURCE / "include" / "Core").glob("PlayerAtmosphere*.h"))
    source_candidates = sorted((STUDIO_SOURCE / "src" / "Core").glob("PlayerAtmosphere*.cpp"))
    assert include_candidates, "PlayerAtmosphere*.h is missing"
    assert source_candidates, "PlayerAtmosphere*.cpp is missing"

    operator = _source_text(STUDIO_SOURCE / "src" / "Core" / "PlayerOperator.cpp")
    atmosphere_sources = "\n".join(_source_text(path) for path in source_candidates)
    atmosphere_ui = _source_text(STUDIO_SOURCE / "src" / "UI" / "PlayerOperatorUI.cpp")
    policy = _source_text(STUDIO_SOURCE / "src" / "Api" / "RtPlayerIpcPolicy.h")
    for operation in ("atmosphere.status", "atmosphere.apply", "atmosphere.undo",
                      "atmosphere.reset", "atmosphere.save", "console.open"):
        assert operation in operator or operation in atmosphere_sources, operation
    assert '"atmosphere"' in atmosphere_ui or '"atmosphere"' in atmosphere_sources, \
        "atmosphere console page is not registered"

    registrations = [
        _source_text(PLAYER_PROJECT),
        _source_text(STUDIO_PROJECT),
        _source_text(ANDROID_SOURCES),
    ]
    panel = STUDIO_SOURCE / "src" / "UI" / "PlayerAtmosphereUI.cpp"
    source_candidates.append(panel)
    panel_text = _source_text(panel)
    for field in (*WEATHER_FIELDS, "storm_preset"):
        assert f'"{field}"' in atmosphere_sources, f"missing atmosphere service field: {field}"
        assert f'"{field}"' in panel_text, f"missing atmosphere control: {field}"
    limits = {
        name: (float(lo), float(hi))
        for name, lo, hi in re.findall(
            r'\{\s*"(\w+)"\s*,\s*(-?[\d.]+)f?\s*,\s*(-?[\d.]+)f?\s*\}',
            atmosphere_sources,
        )
    }
    for field, rule in WEATHER_FIELDS.items():
        if rule[0] is float:
            assert limits.get(field) == rule[1:], (field, limits.get(field), rule[1:])
    keys = dict(re.findall(r'tr\(\s*"(player\.atm\.[^"]+)",\s*"([^"]+)"\s*\)', panel_text))
    assert len(keys) >= 60
    for locale in ("en", "tr"):
        catalog = json.loads((STUDIO_SOURCE.parent/"assets"/"i18n"/(locale + ".json")).read_bytes())
        for key, fallback in keys.items():
            assert catalog[key].strip() and (locale != "en" or catalog[key] == fallback), key
    for source in source_candidates:
        relative = source.relative_to(STUDIO_SOURCE).as_posix()
        for project in registrations:
            assert relative in project.replace("\\", "/"), f"{relative} not registered"
    for project in registrations:
        assert "source/src/UI/PlayerOperatorUI.cpp" in project.replace("\\", "/"), \
            "PlayerOperatorUI.cpp not registered"

    # The Player policy authorizes the umbrella endpoint; operation names are
    # intentionally owned by PlayerOperator rather than separate IPC methods.
    assert '"player.operator"' in policy
    print("PASS offline Player atmosphere registrations")


def _assert_status(status: dict) -> None:
    for field, rule in STATUS_FIELDS.items():
        assert field in status, f"missing atmosphere status field: {field}"
        value = status[field]
        if field == "quality":
            assert value in rule, (field, value)
            continue
        expected = rule[0]
        if expected is float:
            assert isinstance(value, (int, float)) and not isinstance(value, bool), \
                (field, type(value), value)
        else:
            assert type(value) is expected, (field, type(value), value)
        if len(rule) == 3:
            assert rule[1] <= value <= rule[2], (field, value)


def _same_status(left: dict, right: dict) -> bool:
    return all(left.get(field) == right.get(field) for field in STATUS_FIELDS)


def live_check(check_cycle: bool) -> None:
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc, RtIpcError

    ipc = RtIpc(PLAYER_PIPE_NAME)

    def command(operation: str = "status", config: dict | None = None) -> dict:
        return ipc.call("player.operator", operation=operation,
                        config={} if config is None else config)

    def console_state(value: dict) -> tuple[bool, str | None]:
        console = value.get("console")
        if isinstance(console, dict):
            return bool(console.get("open", console.get("visible", False))), console.get("page")
        return bool(value.get("console_open", False)), value.get("console_page")

    try:
        operator_before = command("console.status")
        console_was_open, console_page = console_state({"console": operator_before})
        initial = command("atmosphere.status")
        _assert_status(initial)

        # These are moving sources of truth.  A live mutation/undo comparison
        # would race them, so only the schema check is meaningful in this mode.
        if initial["cycle"] or initial.get("auto_surface") or initial.get("timeline"):
            print("SKIP live atmosphere mutation checks: moving atmosphere is active")
            return

        # Include a real change in every rejected patch. No setting, including
        # the storm preset or local audio gain, may leak through on failure.
        for bad in ({"steps": 15}, {"cloud_thickness_m": 9}, {"low_coverage": 1.1},
                    {"valley_lift": -0.1}, {"storm_radius_m": 199}, {"storm_preset": 1},
                    {"lightning_intensity": 10001}, {"ground_fraction": -0.1},
                    {"thunder_gain": 4.1}, {"thunder_enabled": "false"},
                    {"storm_preset": True, "thunder_gain": -0.5}):
            patch = {"divisor": 8 if initial["divisor"] != 8 else 2, **bad}
            try:
                command("atmosphere.apply", patch)
            except RtIpcError:
                after = command("atmosphere.status")
                assert _same_status(initial, after), f"partial mutation from {patch}"
                assert initial["can_undo"] == after["can_undo"], patch
            else:
                command("atmosphere.undo")
                raise AssertionError(f"invalid atmosphere patch was accepted: {patch}")
        print("PASS live atmosphere invalid patch atomicity")

        # Keep the test bands separate from any third layer already authored.
        layers = ipc.call("world.get_clouds")["layers"]
        weather = {
            "valley_enabled": True, "valley_fog": 0.5, "valley_lift": 0.25,
            "valley_strength": 1.5, "storm_enabled": True,
            "storm_x": 125, "storm_z": -1200, "storm_radius_m": 1500,
            "storm_intensity": 0.75, "storm_column": True,
            "lightning_intensity": 8, "ground_fraction": 0.5,
            "thunder_enabled": True, "thunder_gain": 0.25,
        }
        if not any(layer["enabled"] for layer in layers[2:]):
            weather.update(cloud_base_m=1400, cloud_thickness_m=1250, cloud_type=0.75,
                           low_enabled=True, low_base_m=250, low_thickness_m=350,
                           low_coverage=0.5)
        for patch in (weather, {"storm_preset": True}):
            command("atmosphere.apply", patch)
            try:
                changed = command("atmosphere.status")
                _assert_status(changed)
                assert changed["can_undo"] and changed["storm_enabled"], changed
                if "storm_preset" in patch:
                    assert changed["lightning_per_minute"] > 0, changed
                else:
                    for field, expected in patch.items():
                        assert changed[field] == expected, (field, changed[field], expected)
            finally:
                command("atmosphere.undo")
            assert _same_status(initial, command("atmosphere.status")), \
                f"undo did not restore atmosphere after {patch}"
        print("PASS live cloud layers, storm, lightning, thunder and undo")

        low_mutation_pending = False
        try:
            # Quality presets own their dependent values; sending steps/divisor
            # in the same patch intentionally changes the result to custom.
            command("atmosphere.apply", {"quality": "low"})
            low_mutation_pending = True
            changed = command("atmosphere.status")
            _assert_status(changed)
            assert changed["quality"] == "low"
            assert changed["steps"] == 16
            assert changed["divisor"] == 8
            print("PASS live atmosphere low-quality preset")

            command("atmosphere.undo")
            low_mutation_pending = False
            restored = command("atmosphere.status")
            assert _same_status(initial, restored), "atmosphere.undo did not restore status"
            print("PASS live atmosphere undo restoration")
        finally:
            if low_mutation_pending:
                try:
                    command("atmosphere.undo")
                except RtIpcError:
                    pass

        if check_cycle and initial["nishita"]:
            before = command("atmosphere.status")
            cycle_mutation_pending = False
            try:
                # Nishita is read-only.  Only the clock controls are patched.
                command("atmosphere.apply", {"cycle": True, "hour": 0.0,
                                              "day_minutes": 1.0})
                cycle_mutation_pending = True
                time.sleep(1.25)
                after = command("atmosphere.status")
                assert after["cycle"] is True and 0.0 < after["hour"] < 2.0, \
                    (before, after)
                command("atmosphere.undo")
                cycle_mutation_pending = False
                assert _same_status(before, command("atmosphere.status"))
                print("PASS live Nishita cycle advancement")
            finally:
                if cycle_mutation_pending:
                    try:
                        command("atmosphere.undo")
                    except RtIpcError:
                        pass
        elif check_cycle:
            print("SKIP Nishita cycle check: physical sky is disabled")

        # Verify the page route without opening a project, then restore the
        # operator console's prior open/closed state.
        try:
            command("console.open", {"page": "atmosphere"})
            print("PASS live atmosphere console page")
        finally:
            if console_was_open:
                config = {"page": console_page} if isinstance(console_page, str) else {}
                command("console.open", config)
            else:
                command("console.close")
    finally:
        ipc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="probe an already running Player; never launches one")
    parser.add_argument("--check-cycle", action="store_true",
                        help="with --live, verify opt-in Nishita cycle advancement")
    args = parser.parse_args()
    if args.check_cycle and not args.live:
        parser.error("--check-cycle requires --live")
    check_registrations()
    if args.live:
        live_check(args.check_cycle)


if __name__ == "__main__":
    main()
