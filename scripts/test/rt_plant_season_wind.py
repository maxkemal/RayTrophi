"""External Studio IPC. Run --wind only in a disposable, paused Material scene."""
import argparse
import time
import uuid

from rt_ipc import RtIpc, RtIpcError
from vegetation_session_guard import require_clean_draft


def seasons(q):
    for species in ("Silver Birch", "West Himalayan Spruce", "Short Meadow"):
        def build(day=None):
            params = {"seed": 1}
            if day is not None:
                params["seasonDay"] = day
            return q("vegetation.build", species=species, parameters=params, save=False)

        fields = q("vegetation.parameters", species=species)["parameters"]
        assert any(f["name"] == "seasonDay" and f["default"] == 0 for f in fields)
        assert build()["recipe"] == build(0)["recipe"]
        winter, summer = (build(d)["stats"] for d in (15, 190))
        if species == "Silver Birch":
            assert winter["leaves"] == 0 < summer["leaves"]
            assert build(280)["stats"]["season"]["fall"] > 0
        elif species == "West Himalayan Spruce":
            assert winter["season"]["evergreen"]
            assert winter["leaves"] == summer["leaves"] > 0
        else:
            assert winter["bounds_max"][1] < summer["bounds_max"][1]
        for day in (-1, 1.5, 366):
            try:
                build(day)
            except RtIpcError as error:
                assert "seasonDay" in str(error)
            else:
                raise AssertionError((species, day))
        print("PASS season", species)


def check_stationary_wind(q):
    # Let TAA converge. Probe requests and capture can themselves wake the viewport.
    time.sleep(1.5)
    camera = q("camera.get")
    frames = []
    for _ in range(5):
        frames.append(q("viewport.frame_telemetry")["frames_submitted"])
        if len(frames) < 5:
            time.sleep(0.5)
    after = q("camera.get")
    assert all(camera[k] == after[k] for k in ("position", "target", "fov"))
    assert all(b > a for a, b in zip(frames, frames[1:])), frames
    print("PASS stationary wind", frames)


def wind(q):
    require_clean_draft(q)
    transport = q("timeline.transport")
    if (q("project.path") or q("scatter.list_groups") or
            q("scene.list_objects") not in ([], ["Default_Cube"]) or
            transport["playing"] or transport["script_driving"] or
            q("viewport.shading")["mode"] != "material" or
            not q("viewport.gpu_wind")["enabled"]):
        raise RuntimeError("Use a new paused Material scene with GPU wind enabled.")

    def clock(action):
        return q("vegetation.scatter", group="*", action="wind_" + action)

    assert not clock("status")["playing"]
    for species in ("English Oak", "West Himalayan Spruce", "Compact Boxwood", "Short Meadow"):
        name = "PlantTest_" + uuid.uuid4().hex[:10]
        obj = q("vegetation.scene_apply", name=name, species=species,
                position=[1, 0, -2], parameters={"seed": 1})
        group = "plant:" + obj["source_id"]
        try:
            objects = q("scene.list_objects")
            pose = q("scene.get_transform", name=obj["object"])
            assert not q("scatter.get_wind", group=group)["enabled"]
            q("scatter.set_wind", group=group, enabled=True, strength=0.5,
              speed=1.5, inherit_atmosphere=True)
            assert q("scatter.get_wind", group=group)["wind_source"] == "atmosphere"
            q("undo")
            assert not q("scatter.get_wind", group=group)["enabled"]
            q("redo")
            assert q("scatter.get_wind", group=group)["enabled"]
            try:
                q("scatter.set_wind", group=group, enabled=False, strength=2)
            except RtIpcError:
                assert q("scatter.get_wind", group=group)["enabled"]
            else:
                raise AssertionError("Invalid direct wind accepted")
            q("scatter.set_wind", group=group, inherit_atmosphere=False)
            if species == "English Oak":
                plant = q("vegetation.scene_get", object=obj["object"])
                edit = {k: plant[k] for k in ("species", "object", "source_id", "revision")}
                q("vegetation.scene_apply", **edit, parameters=dict(plant["parameters"], seed=3))
                assert q("scatter.get_wind", group=group)["strength"] == 0.5
                assert q("vegetation.scene_get", object=obj["object"])["wind"]["enabled"]
            assert not q("scatter.list_groups")
            assert q("scene.list_objects") == objects
            assert clock("play")["playing"]
            check_stationary_wind(q)
            times = []
            for _ in range(60):
                time.sleep(0.15)
                report = q("scatter.wind_hierarchy")
                if not report["active"] or not any(s["group"] == group for s in report["sources"]):
                    continue
                if species in ("Short Meadow", "Compact Boxwood") and report["grass_instances"]:
                    break
                if not report["plants"]:
                    continue
                probe = q("scatter.wind_probe", group=group, instance=0, count=1)
                times.extend(s["last_time"] for s in probe["samples"])
                if times and max(times) - min(times) > 0.15:
                    break
            else:
                raise AssertionError((species, report, times))
            assert q("timeline.transport")["frame"] == transport["frame"]
            q("scatter.set_wind", group=group, enabled=False)
            assert not q("scatter.get_wind", group=group)["enabled"]
            assert q("scene.get_transform", name=obj["object"]) == pose
            assert q("scene.list_objects") == objects and not q("scatter.list_groups")
            assert q("vegetation.scene_get", object=obj["object"])["source_id"] == obj["source_id"]
            print("PASS GPU wind", species, report["plants"], report["grass_instances"])
        finally:
            try:
                assert not clock("stop")["playing"]
            finally:
                q("scene.delete", name=obj["object"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wind", action="store_true")
    args = parser.parse_args()
    call = RtIpc().call
    seasons(call)
    if args.wind:
        wind(call)
