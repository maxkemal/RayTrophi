"""Studio IPC regression for enabling wind on an already loaded linked plant.

Run on a disposable scene in Material Preview. Does not save. Camera nudges
request fresh frames even when the viewport is idle in the background.
"""
import argparse
import time

from rt_ipc import RtIpc


def check(q, group):
    camera = q("camera.get")
    lod = q("scatter.get_lod", group=group)
    wind = q("scatter.get_wind", group=group)
    source = q("vegetation.scatter", group=group, slot=0)
    transport = q("timeline.transport")
    if (wind["enabled"] or transport["playing"] or transport["script_driving"] or
            not source.get("card_material") or not q("viewport.gpu_wind")["enabled"] or
            q("viewport.shading")["mode"] != "material"):
        raise RuntimeError("Use a paused plant scene with GPU wind on and group wind off.")
    counts = {g["name"]: g["instance_count"] for g in q("scatter.list_groups")}
    if len(counts) != 1 or counts.get(group, 0) < 1:
        raise RuntimeError("Expected one populated scatter group.")

    def wait_for(enabled):
        for step in range(50):
            position = list(camera["position"])
            position[0] += (1 + step % 2) * 0.002
            q("camera.set_position", position=position)
            time.sleep(0.1)
            frame = q("viewport.frame_telemetry")
            assert not frame["device_lost"]
            cards = frame["proxy_instances"]
            hierarchy = q("scatter.wind_hierarchy")
            if (cards and frame["proxy_triangles"] == 2 * cards and
                    hierarchy["plants"] == (counts[group] if enabled else 0) and
                    (not enabled or hierarchy["active"])):
                return
        raise AssertionError((enabled, cards, hierarchy["plants"], hierarchy["active"]))

    keys = ("mode", "lod1_px", "lod2_px", "proxy_px", "cull_px")
    try:
        q("scatter.set_lod", group=group, mode="custom", lod1_px=4096.,
          lod2_px=4096., proxy_px=4096., cull_px=0.)
        wait_for(False)
        # No LOD keep change, project reload or manual geometry refresh here.
        q("scatter.set_wind", group=group, enabled=True)
        wait_for(True)
        q("scatter.set_wind", group=group, enabled=False)
        wait_for(False)
    finally:
        for method, params in (
            ("scatter.set_wind", dict(group=group, enabled=False)),
            ("scatter.set_lod", dict(group=group, **{k: lod[k] for k in keys})),
            ("camera.set_position", dict(position=camera["position"])),
        ):
            try:
                q(method, **params)
            except RuntimeError as error:
                print("Restore failed", method, error)
        assert q("camera.get") == camera
        assert q("scatter.get_wind", group=group) == wind
        assert q("scatter.get_lod", group=group) == lod


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    client = RtIpc()
    try:
        check(client.call, args.group)
        print("PASS plant card wind toggle")
    finally:
        client.close()
