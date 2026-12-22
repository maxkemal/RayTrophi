"""Studio IPC. Read-only by default. --exercise needs a disposable paused scene."""
import argparse
import time
from rt_ipc import RtIpc


def check(q, exercise=False):
    saved = q("world.get_weather_effects")
    clouds = q("world.get_clouds")
    print("view", q("viewport.shading")["mode"], "timeline", clouds["time_seconds"],
          "layers", [layer["enabled"] for layer in clouds["layers"]],
          "precipitation", clouds["precipitation"], "cover", saved["type"])
    if not exercise:
        print("surface", saved.get("surface_field", "unavailable"))
        return
    transport = q("timeline.transport")
    if (q("project.path") or saved["enabled"] or "surface_field" not in saved or
            q("scene.list_objects") not in ([], ["Default_Cube"]) or
            transport["playing"] or transport["script_driving"]):
        raise RuntimeError("Expected a new paused Studio scene with surface cover off.")

    def wait(active):
        for _ in range(50):
            current = q("world.get_weather_effects")
            if current["surface_field"]["active"] == active:
                return current
            time.sleep(.1)
        raise AssertionError(current)

    try:
        for kind in (1, 2):
            q("world.set_weather_effects", patch={
                "enabled": True, "type": kind, "surface_response_enabled": True,
                "intensity": .7, "density": .7,
                "surface_accumulation_output": .7 if kind == 2 else 0.,
                "surface_wetness_output": .7 if kind == 1 else 0.,
            })
            status = wait(True)
            assert status["type"] == kind and status["surface_field"]["cells"] == 6720
            assert q("world.get_clouds")["time_seconds"] == clouds["time_seconds"]
            print("PASS Studio surface", kind, status["surface_field"])
            q("world.set_weather_effects", patch=saved)
            wait(False)
    finally:
        q("world.set_weather_effects", patch=saved)
        restored = wait(False)
        assert all(restored[k] == v for k, v in saved.items() if k != "surface_field")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", action="store_true")
    check(RtIpc().call, parser.parse_args().exercise)
