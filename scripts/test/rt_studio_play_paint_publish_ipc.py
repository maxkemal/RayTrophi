"""Check GPU-only wet paint publication on an open disposable Studio game scene."""

import argparse
import time

from rt_ipc import RtIpc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise-disposable", action="store_true", required=True)
    parser.add_argument("--third-person", action="store_true",
                        help="Verify the authored controller and editor camera restoration.")
    args = parser.parse_args()
    ipc = RtIpc()

    def play(operation):
        return ipc.call("game.playtest", operation=operation)

    def demo(operation="status", **config):
        return ipc.call("paint.wet_demo", operation=operation, config=config)

    started_here = False
    try:
        state = demo()
        assert state["prepared"], "Open a prepared paint balloon scene first"
        assert state["balloons"], "Need at least one balloon"
        idle = play("status")
        if args.third_person:
            assert not idle["active"], "Stop the existing Playtest before this check"
            editor_camera = ipc.call("camera.get")
        if not idle["active"]:
            playing = play("start")
            started_here = playing["active"]
            assert started_here, "Could not start Studio Play"
            if args.third_person:
                assert playing["third_person_ready"], playing
                assert ipc.call("camera.get")["position"] != editor_camera["position"]
        before = ipc.call("paint.wet_status")
        ids = [balloon["id"] for balloon in demo()["balloons"] if balloon["inflated"]]
        assert ids, "Need at least one inflated balloon"
        for balloon in ids[:3]:
            demo("pop", balloon=balloon)

        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            time.sleep(0.1)
            after = ipc.call("paint.wet_status")
            for counter in ("publish_host_downloads", "publish_bytes_downloaded"):
                assert after[counter] == before[counter], f"{counter} increased during Play"

        assert play("status")["active"], "Play stopped during the sample"
        copies = after["publish_device_copies"] - before["publish_device_copies"]
        channel_copies = after["pbr_device_copies"] - before["pbr_device_copies"]
        assert copies > 0, "No GPU colour copy observed after a pop"
        assert after["publish_mode"] == "device_copy", after["publish_mode"]
        print(f"PASS {copies} GPU colour copies, {channel_copies} GPU channel copies, no host copies")
        if args.third_person:
            stopped = play("stop")
            started_here = False
            assert not stopped["active"] and not stopped["third_person_ready"], stopped
            assert stopped["mode"] == idle["mode"], stopped
            restored = ipc.call("camera.get")
            for key in ("position", "target", "up"):
                assert restored[key] == editor_camera[key], (key, restored, editor_camera)
            assert demo()["prepared"], "Playtest stop changed balloon preparation"
            print("PASS third-person setup and editor camera restoration")
    finally:
        try:
            if started_here:
                play("stop")
        finally:
            ipc.close()


if __name__ == "__main__":
    main()
