"""Live IPC coverage for vegetation draft preset operations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc, RtIpcError  # noqa: E402


def draft(call, operation: str, **params):
    result = call("vegetation.draft", action=operation, **params)
    if not isinstance(result, dict) or "revision" not in result:
        raise AssertionError(f"invalid draft response for {operation}: {result!r}")
    return result


def expect_error(call, method: str, **params) -> str:
    try:
        call(method, **params)
    except RtIpcError as exc:
        return str(exc).lower()
    raise AssertionError(f"{method} unexpectedly succeeded")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", metavar="NAME")
    parser.add_argument("--bundled", action="store_true", help="Require the original and scan-calibrated samples")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so the draft checks are enabled.")
    ipc = RtIpc()
    call = ipc.call
    original = draft(call, "get")
    original_revision = original["revision"]
    original_species = original.get("species")
    original_parameters = original.get("parameters")
    names = []
    try:
        presets = call("vegetation.presets")
        names = presets.get("presets") if isinstance(presets, dict) else None
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise AssertionError(f"presets must be an array of strings: {presets!r}")

        rejected = presets["rejected"]
        assert isinstance(rejected, dict) and not set(names).intersection(rejected)
        assert all(isinstance(reason, str) and reason for reason in rejected.values())
        if args.bundled:
            examples = {f"{tree}_{stage}" for tree in ("Oak", "ScotsPine", "Willow")
                        for stage in ("Young", "Mature", "OpenGrown")}
            examples.update({"Scan_English_Oak_Forest", "Scan_Norway_Maple",
                             "Scan_Black_Alder", "Scan_Goat_Willow", "Scan_Aleppo_Pine"})
            assert examples <= set(names), (examples.difference(names), rejected)
        stale = expect_error(call, "vegetation.save_preset", revision=original_revision - 1,
                             preset="__stale__")
        if not any(word in stale for word in ("stale", "revision", "draft")):
            raise AssertionError(f"stale revision error unclear: {stale}")
        invalid = expect_error(call, "vegetation.load_preset", revision=original_revision,
                               preset="../invalid")
        if not any(word in invalid for word in ("path", "preset", "name", "invalid")):
            raise AssertionError(f"invalid path error unclear: {invalid}")
        if names:
            duplicate = expect_error(call, "vegetation.save_preset", revision=original_revision,
                                     preset=names[0])
            if not any(word in duplicate for word in ("exist", "duplicate", "preset", "name")):
                raise AssertionError(f"duplicate error unclear: {duplicate}")

        assert draft(call, "get") == original
        schema = call("vegetation.parameters", species=original_species)
        fields = {f["name"]: f for f in schema["parameters"]}
        assert all(f["group"] in schema["groups"] for f in fields.values())
        assert fields["leafSize"]["group"] == "Leaves"
        expect_error(call, "vegetation.draft", action="reset", group="missing",
                     revision=original_revision)
        assert draft(call, "get") == original
        if args.save:
            if original["busy"] or original["undo_count"] or original["redo_count"]:
                raise RuntimeError("Use a fresh idle draft without history for --save.")
            saved = call("vegetation.save_preset", revision=original_revision, preset=args.save)
            assert saved == original
            assert args.save in call("vegetation.presets")["presets"]
            expect_error(call, "vegetation.save_preset", revision=original_revision, preset=args.save)
            changed = draft(call, "shuffle", revision=original_revision)
            assert changed["revision"] > original_revision
            expect_error(call, "vegetation.load_preset", revision=original_revision, preset=args.save)
            assert draft(call, "get") == changed
            loaded = call("vegetation.load_preset", revision=changed["revision"], preset=args.save)
            assert loaded["species"] == original_species
            assert loaded["parameters"] == original_parameters
            undone = draft(call, "undo", revision=loaded["revision"])
            assert undone["parameters"] == changed["parameters"]
            restored = draft(call, "redo", revision=undone["revision"])
            assert restored["parameters"] == original_parameters
            leaf = 0.2 if fields["leafSize"]["default"] != 0.2 else 0.4
            changed = draft(call, "set", revision=restored["revision"],
                            parameters={"leafSize": leaf, "seed": 1729})
            assert "leafSize" in changed["parameters"]
            reset = draft(call, "reset", revision=changed["revision"], group="Leaves")
            assert reset["parameters"] == {"seed": 1729}
            undone = draft(call, "undo", revision=reset["revision"])
            assert undone["parameters"] == changed["parameters"]
            draft(call, "undo", revision=undone["revision"])
    finally:
        current = draft(call, "get")
        if (current.get("species"), current.get("parameters")) != (original_species, original_parameters):
            draft(call, "set", revision=current["revision"], species=original_species,
                  parameters=original_parameters)
        ipc.close()
    print(json.dumps({"ok": True, "presets": names, "saved": args.save}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
