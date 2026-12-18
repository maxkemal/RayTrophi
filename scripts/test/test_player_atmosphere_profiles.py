"""Inspect the Player atmosphere persistence contract, optionally probe named profiles.

The live mode needs an idle, already open Player project and temporarily creates
one random local profile. Neither mode calls atmosphere.project_save.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import uuid4

from test_player_atmosphere import STUDIO_SOURCE, _assert_status, _same_status


def check_contract() -> None:
    src = STUDIO_SOURCE / "src"
    sources = sorted((src / "Core").glob("PlayerAtmosphere*.*"))
    sources.append(src / "Core" / "PlayerOperator.cpp")
    service = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    for operation in ("profile_list", "profile_save", "profile_load", "profile_delete",
                      "project_save"):
        assert f'"atmosphere.{operation}"' in service, operation
    for key in ("profiles", "name", "overwrite", "confirm", "project", "replace_playback"):
        assert f'"{key}"' in service, key
    assert ".atmosphere.bak" not in service
    assert "unchanged();\n        fs::rename(temp, path);" in service
    print("PASS offline Player atmosphere persistence operations and fields")


def check_saved(before: dict, after: dict) -> None:
    """Compare decoded RTPs so formatting and object order are immaterial."""
    def protected(doc):
        result = dict(doc)
        world = result["world"] = dict(doc["world"])
        nishita = world["nishita"] = dict(world.get("nishita", {}))
        for key in ("sun_elevation", "sun_azimuth", "sun_intensity", "fog_enabled", "fog_density"):
            nishita.pop(key, None)
        atmo = world["atmosphere"] = dict(world.get("atmosphere") or {})
        clouds = atmo.pop("clouds", None) or {}
        atmo.pop("climate", None)
        atmo.pop("playback", None)
        return (result, clouds.get("quality"), clouds.get("shelter_material_id"),
                clouds.get("precipitation", {}).get("near_enabled"))

    assert protected(before) == protected(after), "unrelated project or device settings changed"
    sky = after["world"]["atmosphere"]
    assert isinstance(sky["clouds"]["layers"], list) and sky["climate"]
    assert "auto_surface" in sky["playback"] and "timeline" not in sky["playback"]


def check_guard() -> None:
    sample = {"world": {"atmosphere": {"clouds": {"layers": [], "shelter_material_id": 7},
                                        "climate": {"wind_speed_mps": 4}}},
              "game_design": {"level": 1}}
    updated = json.loads(json.dumps(sample))
    updated["world"]["atmosphere"]["playback"] = {"auto_surface": False}
    check_saved(sample, updated)
    updated["game_design"]["level"] = 2
    try:
        check_saved(sample, updated)
    except AssertionError:
        print("PASS comparison detects changes outside atmosphere")
        return
    raise AssertionError("comparison missed a gameplay change")


def check_profiles(ipc) -> None:
    from rt_ipc import RtIpcError

    def command(operation, **config):
        return ipc.call("player.operator", operation="atmosphere." + operation, config=config)

    initial = command("status")
    _assert_status(initial)
    project = initial["project"]
    assert isinstance(project, str) and project

    def names(status):
        assert status["project"] == project, "Player project changed during profile probe"
        values = status["profiles"]
        assert isinstance(values, list) and all(isinstance(v, str) and v.strip() for v in values)
        assert len(values) == len(set(values)), values
        return set(values)

    original = names(initial)
    assert names(command("profile_list")) == original
    if any(initial.get(k) for k in ("cycle", "timeline", "auto_surface", "can_undo")):
        print("SKIP profile mutations to preserve active playback or pending undo")
        return

    name = "Probe" + uuid4().hex[:12]
    assert name.casefold() not in {s.casefold() for s in original}

    def reject(operation, **config):
        try:
            command(operation, **config)
        except RtIpcError:
            return
        raise AssertionError(f"accepted invalid {operation} config {config}")

    # An unrecognized UUID is never an existing user profile. No project save
    # is attempted, even with deliberately invalid confirmation parameters.
    reject("profile_save", name="")
    reject("profile_save", name="   ")
    reject("profile_load", name="../" + name)
    reject("profile_load", name=name)
    assert names(command("profile_list")) == original
    assert _same_status(command("status"), initial)

    patch = {"wind_mps": 6.5 if initial["wind_mps"] != 6.5 else 3.5,
             "valley_strength": 1.25 if initial["valley_strength"] != 1.25 else 0.5}
    try:
        changed = command("apply", **patch)
        try:
            assert all(changed[k] == v for k, v in patch.items()), changed
            assert names(command("profile_save", name=name)) == original | {name}
        finally:
            restored = command("undo")
        assert _same_status(restored, initial), "saving a profile consumed the edit checkpoint"
        assert names(command("profile_list")) == original | {name}

        # A duplicate rejected from a different weather state must leave the
        # original content intact. Check the explicit overwrite path as well.
        reject("profile_save", name=name)
        reject("profile_save", name=name, overwrite=False)
        for expected in (changed, initial):
            if expected is initial:
                assert names(command("profile_save", name=name, overwrite=True)) == original | {name}
            loaded = command("profile_load", name=name)
            try:
                assert names(loaded) == original | {name}
                assert loaded["can_undo"]
                assert all(loaded[k] == expected[k] for k in patch), loaded
                assert _same_status(loaded, command("status"))
            finally:
                restored = command("undo")
            assert _same_status(restored, initial), "profile load undo changed the initial weather"
    finally:
        if name in names(command("profile_list")):
            assert names(command("profile_delete", name=name)) == original
    assert names(command("profile_list")) == original
    reject("profile_load", name=name)
    print("PASS live named profile save, overwrite protection, load, undo and cleanup")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="use the running Player IPC server")
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    check_contract()
    check_guard()
    if args.compare:
        before, after = args.compare
        check_saved(json.loads(before.read_bytes()), json.loads(after.read_bytes()))
        print("PASS saved RTP unchanged outside atmosphere")
    if args.live:
        from rt_ipc import PLAYER_PIPE_NAME, RtIpc

        ipc = RtIpc(PLAYER_PIPE_NAME)
        try:
            check_profiles(ipc)
        finally:
            ipc.close()


if __name__ == "__main__":
    main()
