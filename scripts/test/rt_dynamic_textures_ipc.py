"""Probe an already open scene from a separate terminal.

By default, inspect the authored document. --validate checks malformed inputs
with Studio Playtest stopped. --live and --player only observe a running session.
--watch-tuning observes manual changes at Relay 07.
"""

import argparse
import math
from pathlib import Path
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc


METHOD = "game.dynamic_textures"
RELAY = (Path(__file__).resolve().parents[2] / "RayTrophiStudio" / "assets" /
         "scenes" / "son_sinyal" / "Son_Sinyal.rtp")


def authored(client):
    return client.call(METHOD, operation="get_authored")["items"]


def check_rejections(client, items):
    if client.call("game.playtest", operation="status")["active"]:
        raise RuntimeError("Stop Studio Playtest or use --live")
    example = items[0]
    common = {"id": example["id"], "material": example["material"], "intensity": 1.5}
    scope = dict(common, type="oscilloscope", input="probe_channel")
    invalid_fields = {
        "id": ("", "invalid id"), "input": ("", "scene:channel"), "material": ("",),
        "type": ("unknown",),
        "width": (63, 1025, "512"), "height": (31, 513), "fps": (0, 61, False),
        "noise": (-0.01, 1.01), "persistence": (-0.01, 1.01), "scanlines": ("yes",),
        "intensity": (-1, 17), "range": (0, 1000001), "target": (-1000001, 1000001),
    }

    def rejected(candidate, reason):
        assert authored(client) == items, "Authored list changed during the validation probe"
        ok, message = client.try_call(METHOD, operation="configure", config={"items": candidate})
        assert not ok and reason in str(message), (reason, message)
        assert authored(client) == items, f"Rejected request changed the document: {reason}"

    for field, bad_values in invalid_fields.items():
        for value in bad_values:
            rejected([dict(scope, **{field: value}), *items[1:]],
                     "dynamic_texture_invalid_" + field)
    gif = dict(common, type="gif", path="clips/probe.gif", loop=True)
    mp4 = dict(common, type="mp4", path="clips/probe.mp4", loop=True)
    camera = dict(common, type="camera")
    sheet = dict(common, type="sprite_sheet", path="clips/probe.png",
                 columns=2, rows=2, fps=12, loop=True)
    sequence = dict(common, type="png_sequence", paths=["clips/probe.png"], fps=12, loop=False)
    for invalid, suffix in (
        (dict(gif, path="../probe.gif"), "path"),
        (dict(gif, path="C:/probe.gif"), "path"),
        (dict(gif, path=""), "path"),
        (dict(gif, path="clips/probe.png"), "path"),
        (dict(mp4, path="clips/probe.gif"), "path"),
        (dict(mp4, path="clips/probe.png"), "path"),
        (dict(mp4, path="../probe.mp4"), "path"),
        (dict(mp4, path="C:/probe.mp4"), "path"),
        (dict(mp4, path=""), "path"),
        (dict(gif, loop="true"), "loop"),
        (dict(mp4, loop="true"), "loop"),
        (dict(sheet, columns=0), "columns"),
        (dict(sheet, rows=65), "rows"),
        (dict(sheet, columns=64, rows=3), "frames"),
        (dict(sheet, path="../sheet.png"), "path"),
        (dict(sheet, fps=0), "fps"),
        (dict(sequence, paths=[]), "paths"),
        (dict(sequence, paths=["clips/probe.png"] * 129), "paths"),
        (dict(sequence, paths=["../frame.png"]), "path"),
        (dict(sequence, paths=[False]), "path"),
        (dict(sequence, paths=["clips/two.gif"]), "path"),
        (dict(sequence, fps=61), "fps"),
    ):
        rejected([invalid, *items[1:]], "dynamic_texture_invalid_" + suffix)
    for invalid in (dict(scope, loop=True), dict(gif, fps=12),
                    dict(mp4, fps=12), dict(camera, loop=True),
                    dict(camera, path="clips/camera.mp4"),
                    dict(camera, fps=30), dict(camera, width=640),
                    dict(sheet, paths=[]), dict(sequence, path="clips/probe.png")):
        rejected([invalid, *items[1:]], "dynamic_texture_unknown_field")
    rejected([scope] * 17, "dynamic_texture_invalid_items")
    # Keep duplicate probes within the 16-source ceiling even on a full document.
    first = [scope, *items[1:15]]
    rejected([scope, *first], "dynamic_texture_duplicate_id")
    existing_ids = {item["id"] for item in first}
    unique = next(f"probe_{i}" for i in range(len(first) + 1) if f"probe_{i}" not in existing_ids)
    rejected([dict(scope, id=unique), *first], "dynamic_texture_duplicate_material")
    print("PASS Studio rejected malformed and duplicate sources and preserved the document")


def check_clip(item, row, previous):
    count = row["frame_count"]
    index = row["frame_index"]
    assert 1 <= row["width"] <= 1024 and 1 <= row["height"] <= 1024, row
    assert 1 <= count <= 128 and 0 <= index < count, row
    if item["type"] == "sprite_sheet":
        assert count == item["columns"] * item["rows"], (item, row)
    elif item["type"] == "png_sequence":
        assert count == len(item["paths"]), (item, row)
    else:
        assert item["type"] in ("gif", "mp4"), item
    if previous is None:
        return False
    for key in ("width", "height", "frame_count"):
        assert previous[key] == row[key], (previous, row)
    if not item["loop"]:
        assert index >= previous["frame_index"], (previous, row)
    if count == 1 or (not item["loop"] and previous["frame_index"] == count - 1):
        return index == previous["frame_index"]
    return row["frames"] > previous["frames"] and index != previous["frame_index"]


def check_live(client, item, watch_tuning, camera_state=None):
    source_id = item["id"]
    previous = None
    deadline = time.monotonic() + (45 if watch_tuning else 8)
    if watch_tuning:
        print("At the active relay, change frequency with J or K and hold the new setting.",
              flush=True)
    while time.monotonic() < deadline:
        status = client.call(METHOD, operation="status")
        row = next((r for r in status["runtime"] if r["id"] == source_id), None)
        if item["type"] == "camera":
            if not row:
                time.sleep(0.1)
                continue
            assert (row["width"], row["height"]) == (640, 360), row
            assert row["frame_count"] == 0 and row["frame_index"] == 0, row
            if row["error"] == "dynamic_texture_camera_unavailable":
                assert not row["bound"], row
                if camera_state == "on":
                    time.sleep(0.1)
                    continue
                print(f"PASS {source_id} camera unavailable is reported explicitly")
                return
            assert not row["error"], row
            if camera_state == "off" or not row["bound"] or not row["frames"]:
                time.sleep(0.1)
                continue
            if previous is not None and row["frames"] > previous["frames"]:
                print(f"PASS {source_id} camera 640x360, advancing frame stream")
                return
            previous = row
            time.sleep(0.073)
            continue
        if row and row["error"]:
            raise AssertionError(f"{source_id}: {row['error']}")
        if not row or not row["bound"] or not row["frames"]:
            time.sleep(0.1)
            continue
        if item["type"] != "oscilloscope":
            if check_clip(item, row, previous):
                print(f"PASS {source_id} {item['type']} {row['width']}x{row['height']}, "
                      f"{row['frame_count']} frames, index {row['frame_index']}")
                return
            previous = row
            time.sleep(0.073)
            continue
        assert (row["width"], row["height"]) == (item["width"], item["height"]), row
        value = row["input_value"]
        assert math.isfinite(value) and 0 <= row["quality"] <= 1, row
        quality = max(0.0, 1 - abs(value - item["target"]) / item["range"])
        assert math.isclose(row["quality"], quality, abs_tol=1e-6), row
        if item.get("input"):
            state = client.call("game.blackboard", operation="get",
                                config={"scope": "scene", "name": item["input"]})
            if not state.get("exists") or not math.isclose(state["value"], value, rel_tol=1e-6):
                time.sleep(0.1)
                continue
        if previous is None:
            previous = row
        elif row["frames"] > previous["frames"]:
            if not watch_tuning:
                print(f"PASS {source_id} bound, advancing and reading its scene input")
                return
            old_distance = abs(previous["input_value"] - item["target"])
            new_distance = abs(value - item["target"])
            if new_distance != old_distance:
                improvement = row["quality"] - previous["quality"]
                assert improvement * (old_distance - new_distance) > 0, (previous, row)
                print(f"PASS Relay 07 changed channel and quality at frame {row['frames']}")
                return
        time.sleep(0.1)
    raise AssertionError(f"Expected live frame and input progress for {source_id}, last row {row}")


def main():
    if not __debug__:
        raise RuntimeError("Run verification without Python optimizations")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true", help="Use the Player pipe, implies --live")
    parser.add_argument("--live", action="store_true", help="Observe a running Studio Playtest")
    parser.add_argument("--validate", action="store_true", help="Submit rejected Studio requests")
    parser.add_argument("--relay", action="store_true", help="Require the local Son Sinyal project")
    parser.add_argument("--watch-tuning", action="store_true", help="Implies --live and --relay")
    parser.add_argument("--camera", choices=("on", "off"), help="Require a Player camera state")
    args = parser.parse_args()
    if args.camera and (not args.player or args.relay or args.watch_tuning):
        parser.error("--camera requires --player without relay filters")
    if args.validate and (args.live or args.player or args.watch_tuning):
        parser.error("--validate requires Studio with Playtest stopped")
    client = RtIpc(PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    try:
        items = authored(client)
        assert items, "Open a scene containing at least one dynamic texture"
        snapshot = client.call(METHOD, operation="status")
        assert snapshot["items"] == items
        if any(item["id"] == "probe_mp4" for item in items):
            if Path(client.call("project.path")).resolve() == RELAY.with_name("MediaProbeVideo.rtp"):
                video = next(row for row in snapshot["runtime"] if row["id"] == "probe_mp4")
                assert (video["width"], video["height"], video["frame_count"]) == (320, 180, 96), (
                    "Expected visible clip dimensions without decoder padding", video)
        if args.relay or args.watch_tuning:
            opened = Path(client.call("project.path")).resolve()
            assert opened == RELAY.resolve(), f"Expected {RELAY}, got {opened}"
            selected = [item for item in items if item["id"] == "relay_scope"]
            assert len(selected) == 1 and selected[0]["type"] == "oscilloscope", items
            item = selected[0]
            assert item["material"] == "Relay 07 / live scope", item
            assert item["input"] == "ss_relay_channel" and item["target"] == 4, item
        else:
            selected = items
        if args.camera:
            selected = [item for item in selected if item["type"] == "camera"]
            assert selected, "Expected a camera screen"
        if args.live or args.player or args.watch_tuning:
            for item in selected:
                check_live(client, item, args.watch_tuning, args.camera)
        elif args.validate:
            check_rejections(client, items)
        else:
            print("PASS authored/status agreement:", [(s["id"], s["type"]) for s in selected])
    finally:
        client.close()


if __name__ == "__main__":
    main()
