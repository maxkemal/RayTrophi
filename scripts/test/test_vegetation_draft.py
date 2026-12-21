"""External IPC smoke test for the Plant Generator draft history.

Run this from a separate terminal while Studio shows a fresh Plant Generator
with the default English Oak and no draft undo/redo entries.  The test refuses
to mutate any other workspace, because its assertions intentionally start from
that exact state.
"""
from __future__ import annotations

import sys

from rt_ipc import RtIpc, RtIpcError
from vegetation_session_guard import require_clean_draft


SPECIES = "English Oak"


def _assert_default(draft: dict, label: str) -> None:
    assert draft.get("species") == SPECIES, (
        f"{label}: expected fresh {SPECIES}, got {draft.get('species')!r}")
    assert draft.get("parameters") == {}, (
        f"{label}: expected empty overrides, got {draft.get('parameters')!r}")
    assert draft.get("undo_count") == 0, (
        f"{label}: expected undo_count=0, got {draft.get('undo_count')!r}")
    assert draft.get("redo_count") == 0, (
        f"{label}: expected redo_count=0, got {draft.get('redo_count')!r}")
    assert draft.get("focused") is False, (
        f"{label}: expected unfocused draft, got {draft.get('focused')!r}")
    assert draft.get("workspace") == "scene", (
        f"{label}: expected scene workspace, got {draft.get('workspace')!r}")
    assert isinstance(draft.get("revision"), int), (
        f"{label}: missing integer revision")


def _assert_empty_overrides(draft: dict, label: str) -> None:
    assert draft.get("species") == SPECIES, (
        f"{label}: expected {SPECIES}, got {draft.get('species')!r}")
    assert draft.get("parameters") == {}, (
        f"{label}: expected empty overrides, got {draft.get('parameters')!r}")


def _mutate(client: RtIpc, action: str, draft: dict, **params) -> dict:
    params["action"] = action
    params["revision"] = draft["revision"]
    result = client.call("vegetation.draft", **params)
    assert isinstance(result, dict), f"{action}: expected object result"
    assert isinstance(result.get("revision"), int), f"{action}: missing revision"
    assert result["revision"] != draft["revision"], f"{action}: revision did not advance"
    return result


def _workspace(client: RtIpc, workspace: str, draft: dict) -> dict:
    result = client.call(
        "vegetation.draft", action=workspace, revision=draft["revision"])
    assert isinstance(result, dict), f"{workspace}: expected object result"
    assert result.get("workspace") == workspace, (
        f"{workspace}: expected workspace {workspace!r}, got {result.get('workspace')!r}")
    assert isinstance(result.get("revision"), int), (
        f"{workspace}: missing revision")
    return result


def run() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O so the draft safety checks are enabled.")
    client = RtIpc()
    try:
        require_clean_draft(client.call)
        draft = client.call("vegetation.draft", action="open")
        assert client.call("vegetation.draft", action="open") == draft
        assert isinstance(draft, dict), "get: expected object result"
        _assert_default(draft, "refusal guard")

        draft = _mutate(client, "set", draft, parameters={"seed": 7})
        assert draft["species"] == SPECIES
        assert draft["parameters"] == {"seed": 7}
        assert draft["undo_count"] == 1 and draft["redo_count"] == 0
        seed_revision = draft["revision"]

        draft = _mutate(client, "undo", draft)
        _assert_empty_overrides(draft, "undo")
        assert draft["undo_count"] == 0
        assert draft["redo_count"] == 1

        draft = _mutate(client, "redo", draft)
        assert draft["parameters"] == {"seed": 7}
        assert draft["undo_count"] == 1 and draft["redo_count"] == 0

        draft = _mutate(client, "reset", draft)
        _assert_empty_overrides(draft, "reset")
        assert draft["redo_count"] == 0
        assert draft["undo_count"] == 2

        draft = _mutate(client, "undo", draft)
        assert draft["parameters"] == {"seed": 7}
        assert draft["undo_count"] == 1 and draft["redo_count"] == 1

        draft = _mutate(client, "set", draft, parameters={"seed": 11})
        assert draft["parameters"] == {"seed": 11}
        assert draft["redo_count"] == 0, "divergent edit must clear redo history"

        ok, message = client.try_call(
            "vegetation.draft", action="set", revision=draft["revision"],
            parameters={"seed": "not-an-integer"})
        assert not ok, f"invalid parameters unexpectedly accepted: {message}"

        ok, message = client.try_call(
            "vegetation.draft", action="set", revision=seed_revision,
            parameters={"seed": 13})
        assert not ok, f"stale revision unexpectedly accepted: {message}"
        assert client.call("vegetation.draft") == draft, "rejected edits changed draft state"

        for seed in range(100, 161):
            draft = _mutate(client, "set", draft, parameters={"seed": seed})
        assert draft["undo_count"] == 60
        for seed in range(159, 99, -1):
            draft = _mutate(client, "undo", draft)
            assert draft["parameters"] == {"seed": seed}
        assert draft["undo_count"] == 0 and draft["redo_count"] == 60
        ok, _ = client.try_call("vegetation.draft", action="undo", revision=draft["revision"])
        assert not ok, "history exceeded 60 snapshots"

        draft = _mutate(client, "reset", draft)
        _assert_empty_overrides(draft, "history reset")
        assert draft["redo_count"] == 0

        # Workspace is view state, like focus: it requires the optimistic
        # revision, is not undoable, and survives focus/restore.
        history = (draft["undo_count"], draft["redo_count"])
        assert _workspace(client, "scene", draft) == draft
        mesh = _workspace(client, "mesh", draft)
        assert _workspace(client, "mesh", mesh) == mesh
        scene = _workspace(client, "scene", mesh)
        assert scene["revision"] != mesh["revision"]
        assert (scene["undo_count"], scene["redo_count"]) == history
        scene_again = _workspace(client, "scene", scene)
        assert scene_again == scene, "scene workspace should be idempotent"
        ok, _ = client.try_call(
            "vegetation.draft", action="mesh", revision=mesh["revision"])
        assert not ok, "stale workspace revision unexpectedly accepted"
        assert client.call("vegetation.draft") == scene

        focused_scene = _mutate(client, "focus", scene)
        assert focused_scene["workspace"] == "scene"
        restored_scene = _mutate(client, "restore", focused_scene)
        assert restored_scene["workspace"] == "scene"
        assert (restored_scene["undo_count"], restored_scene["redo_count"]) == history
        mesh = _workspace(client, "mesh", restored_scene)
        assert mesh["revision"] != restored_scene["revision"]
        assert (mesh["undo_count"], mesh["redo_count"]) == history
        assert _workspace(client, "mesh", mesh) == mesh
        draft = mesh

        # Focus is view state, not an undoable draft edit. It still carries the
        # optimistic revision so a stale panel cannot overwrite newer focus.
        draft = _mutate(
            client, "set", draft, parameters={"seed": 42, "height": 12})
        edit_undo_count = draft["undo_count"]
        focused = _mutate(client, "focus", draft)
        assert focused.get("focused") is True
        assert focused["parameters"] == {"seed": 42, "height": 12}
        assert focused["undo_count"] == edit_undo_count
        restored = _mutate(client, "restore", focused)
        assert restored.get("focused") is False
        assert restored["parameters"] == focused["parameters"]
        assert restored["undo_count"] == edit_undo_count

        # Shuffle changes only the seed and remains a normal undoable edit.
        shuffled = _mutate(client, "shuffle", restored)
        shuffled_params = shuffled["parameters"]
        schema = client.call("vegetation.parameters", species=SPECIES)
        default = next(f["default"] for f in schema["parameters"] if f["name"] == "seed")
        seed = shuffled_params.get("seed", default)
        assert isinstance(seed, int) and 0 <= seed <= 999999 and seed != 42
        assert {k: v for k, v in shuffled_params.items() if k != "seed"} == {"height": 12}
        assert shuffled["undo_count"] == edit_undo_count + 1
        undone_shuffle = _mutate(client, "undo", shuffled)
        assert undone_shuffle["parameters"] == restored["parameters"]
        redone_shuffle = _mutate(client, "redo", undone_shuffle)
        assert redone_shuffle["parameters"] == shuffled_params

        pine = _mutate(client, "set", redone_shuffle, species="Scots Pine", parameters={})
        assert pine["species"] == "Scots Pine" and pine["parameters"] == {}
        willow = _mutate(client, "set", pine, species="Weeping Willow", parameters={})
        assert willow["species"] == "Weeping Willow" and willow["parameters"] == {}
        ok, _ = client.try_call("vegetation.draft", action="set", revision=willow["revision"],
                                species="Unknown tree", parameters={})
        assert not ok and client.call("vegetation.draft") == willow
        pine = _mutate(client, "undo", willow)
        assert pine["species"] == "Scots Pine"
        oak = _mutate(client, "undo", pine)
        assert oak["species"] == SPECIES and oak["parameters"] == shuffled_params
        pine = _mutate(client, "redo", oak)
        assert pine["species"] == "Scots Pine" and not pine["parameters"]
        oak = _mutate(client, "undo", pine)
        draft = _mutate(client, "reset", oak)
        _assert_empty_overrides(draft, "final reset")
        assert draft["redo_count"] == 0
        print("VEGETATION DRAFT IPC PASSED")
    finally:
        client.close()


if __name__ == "__main__":
    try:
        run()
    except (AssertionError, RtIpcError) as exc:
        print(f"VEGETATION DRAFT IPC REFUSED/FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
