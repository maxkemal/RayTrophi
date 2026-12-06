"""External IPC acceptance for the project module inspector.

Run from a separate terminal while Studio (or Player with ``--player``) has a
disposable balloon-demo RTP open.  ``--exercise-disposable`` is mandatory for
the Studio mutation checks: this probe changes authored module settings and
undoes them, but it never saves the currently opened fixture.  ``--scene`` is
an optional expected/current RTP path (and is used for an explicit Player
scene-load check).  ``--roundtrip`` enables a Studio-only save to a *new*
throw-away RTP path, followed by a reload; it refuses to overwrite an existing
file or the opened fixture.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc


FIELD_IDS = {"flowers_enabled", "props_enabled"}


def _paint(status):
    modules = status.get("modules", [])
    for module in modules:
        if module.get("id") == "paint":
            return module
    raise AssertionError(f"paint module missing from module inspector: {status}")


def _status(ipc):
    return ipc.call("game.session", operation="module_inspector.status", config={})


def _values(ipc):
    return dict(_paint(_status(ipc)).get("values", {}))


def _wait_project(ipc, expected, timeout=30.0):
    expected = os.path.normcase(str(Path(expected).resolve()))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = os.path.normcase(str(Path(ipc.call("project.path")).resolve()))
        if current == expected:
            return
        time.sleep(0.1)
    raise AssertionError(f"project did not become {expected}")


def _rejected(ipc, config):
    ok, message = ipc.try_call(
        "game.session", operation="module_inspector.configure", config=config)
    assert not ok, (ok, message)


def _check_schema(ipc, timeout=90.0):
    deadline = time.monotonic() + timeout
    status = _status(ipc)
    while time.monotonic() < deadline:
        if any(item.get("id") == "paint" and item.get("available")
               for item in status.get("modules", [])):
            break
        time.sleep(0.25)
        status = _status(ipc)
    module = _paint(status)
    assert isinstance(module.get("available"), bool), module
    assert module["available"], module
    assert "message" in module, module
    fields = {field.get("id"): field for field in module.get("fields", [])}
    assert set(fields) >= FIELD_IDS, fields
    for field_id in FIELD_IDS:
        field = fields[field_id]
        assert field.get("type") == "boolean", field
        assert field.get("label"), field
    values = module.get("values", {})
    assert set(values) >= FIELD_IDS, values
    assert all(isinstance(values[key], bool) for key in FIELD_IDS), values
    return module


def _check_player(ipc, expected_scene):
    module = _check_schema(ipc)
    before = dict(module["values"])
    _rejected(ipc, {
        "module": "paint",
        "values": {"flowers_enabled": not before["flowers_enabled"]},
    })
    assert _values(ipc) == before, "Player rejected configure but changed values"
    print("PASS Player status schema and Studio-only configure rejection")
    if expected_scene:
        _wait_project(ipc, expected_scene)
        saved = json.loads(expected_scene.read_text(encoding="utf-8-sig"))
        options = (saved.get("game_design") or {}).get("balloon_demo", {}).get("park_life", {})
        for key in FIELD_IDS & options.keys():
            assert before[key] == options[key], (key, before, options)
        print("PASS Player opened expected RTP and read authored module values")


def _check_studio(ipc, roundtrip):
    module = _check_schema(ipc)
    before = dict(module["values"])
    # Invalid fields and invalid types must reject atomically.
    invalid_before = dict(before)
    _rejected(ipc, {
        "module": "paint",
        "values": {"flowers_enabled": not before["flowers_enabled"], "props_enabled": "false"},
    })
    assert _values(ipc) == invalid_before, "invalid boolean was not atomic"
    _rejected(ipc, {
        "module": "paint",
        "values": {"flowers_enabled": not before["flowers_enabled"], "unknown_field": True},
    })
    assert _values(ipc) == invalid_before, "unknown field was not atomic"
    print("PASS invalid values and unknown fields reject atomically")

    target = {key: not value for key, value in before.items() if key in FIELD_IDS}
    configured = ipc.call(
        "game.session", operation="module_inspector.configure",
        config={"module": "paint", "values": target})
    assert _paint(configured)["values"] == target, configured
    assert _values(ipc) == target
    print("PASS Studio configure changed both paint module fields")

    ipc.call("undo")
    assert _values(ipc) == before, (_values(ipc), before)
    ipc.call("redo")
    assert _values(ipc) == target, (_values(ipc), target)
    print("PASS module inspector configure undo/redo")

    if roundtrip:
        destination = Path(roundtrip).expanduser().resolve()
        current = Path(ipc.call("project.path")).resolve()
        assert destination.suffix.lower() == ".rtp", destination
        assert destination != current, "roundtrip path must not be the opened fixture"
        assert not destination.exists(), f"refusing to overwrite {destination}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        ipc.call("project.save", path=str(destination))
        saved = json.loads(destination.read_text(encoding="utf-8-sig"))
        park = saved["game_design"]["balloon_demo"]["park_life"]
        assert {key: park[key] for key in FIELD_IDS} == target, park
        ipc.call("project.new")
        assert not any(item["id"] == "paint" for item in _status(ipc)["modules"])
        ipc.call("project.open", path=str(destination))
        _wait_project(ipc, destination)
        assert _check_schema(ipc)["values"] == target
        print(f"PASS RTP reload restored module values: {destination}")
    else:
        ipc.call("undo")
        assert _values(ipc) == before


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true")
    parser.add_argument("--scene", type=Path,
                        help="Expected/current RTP; Player scene-load guard.")
    parser.add_argument("--roundtrip", type=Path,
                        help="Studio-only new RTP output for save/reload acceptance.")
    parser.add_argument("--exercise-disposable", action="store_true", required=True,
                        help="Acknowledge that Studio authored state is exercised.")
    args = parser.parse_args()
    if args.roundtrip and args.player:
        parser.error("--roundtrip is Studio-only")
    if args.roundtrip and args.roundtrip.exists():
        parser.error(f"--roundtrip already exists; choose a disposable path: {args.roundtrip}")

    ipc = RtIpc(PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    try:
        current = Path(ipc.call("project.path")).resolve()
        if args.player and args.scene and current != args.scene.expanduser().resolve():
            ipc.call("project.open", path=str(args.scene.resolve()))
            _wait_project(ipc, args.scene)
        elif args.scene and current != args.scene.expanduser().resolve():
            raise AssertionError(f"open RTP is {current}, expected {args.scene}")
        if args.player:
            _check_player(ipc, args.scene)
        else:
            _check_studio(ipc, args.roundtrip)
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL module inspector: {exc}")
        return 1
    finally:
        ipc.close()


if __name__ == "__main__":
    sys.exit(main())
