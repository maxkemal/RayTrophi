#!/usr/bin/env python3
"""Night sky: sun sweep, moon phase, light hand-over and bad input. Restores all it changes."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # type: ignore

FIELDS = ("enabled", "moon_age_days", "moon_intensity", "moon_size", "star_intensity",
          "night_brightness", "milky_way")


def main() -> int:
    ipc = RtIpc()
    failed = 0

    def check(name: str, ok: bool, detail: object = "") -> None:
        nonlocal failed
        failed += not ok
        print("PASS" if ok else "FAIL", name, detail)

    world = ipc.call("world.get")
    clock = ipc.call("world.time.get")
    night = ipc.call("world.night.get")
    if world["mode"] != "nishita" and not night["physical_sky"]:
        print("SKIP: the open scene does not use the physical sky")
        return 2
    try:
        if clock["drive_sun"]:
            ipc.call("world.time.set", drive_sun=False)
        ipc.call("world.night.set", enabled=True, moon_age_days=14.765, moon_intensity=1.0,
                 night_brightness=1.0, star_intensity=1.0)
        check("a directional light follows the sky sun", night["scene_light"] >= 0,
              f"scene_light={night['scene_light']} (-1: run world.ensure_sun_light)")
        rows = []
        for elevation in (40, 5, 0, -2, -4, -5.8, -7, -9, -12, -20, -40):
            ipc.call("world.set_sun_elevation", sun_elevation=float(elevation))
            n = ipc.call("world.night.get")
            rows.append(n)
            print(f"  sun {elevation:6.1f}  light {n['active_light']:4} {n['light_strength']:.5f}"
                  f"  night {n['night_factor']:.3f}  moon {n['moon_elevation']:.1f}")
        check("day is untouched", all(n["active_light"] == "sun" and n["light_strength"] == 1
                                      and n["night_factor"] == 0 for n in rows[:3]))
        check("dark at the hand-over", rows[4]["active_light"] == "none" == rows[5]["active_light"])
        check("full moon lights the deep night", rows[-1]["active_light"] == "moon"
              and 0.01 < rows[-1]["light_strength"] < 0.03, rows[-1]["light_strength"])
        dot = sum(a * b for a, b in zip(rows[-1]["moon_direction"], rows[-1]["sun_direction"]))
        check("full moon opposite the sun", dot < -0.99, round(dot, 4))
        new = ipc.call("world.night.set", moon_age_days=0.0)
        check("new moon: dark and beside the sun", new["illuminated_fraction"] < 0.01
              and new["elongation"] < 6 and new["light_strength"] < 1e-3, new["light_strength"])
        before = {k: ipc.call("world.night.get")[k] for k in FIELDS if k != "moon_age_days"}
        for bad in ({"nope": 1}, {"enabled": 1}, {"moon_size": "2"}, {"moon_size": None},
                    {"star_intensity": -1}, {"moon_age_days": 99}, {"moon_epoch_days": 3},
                    {"milky_way": [1]}):
            try:
                ipc.call("world.night.set", **bad)
                check(f"refused {bad}", False)
            except Exception as error:  # the client raises on an IPC error
                check(f"refused {bad}", True, str(error)[:70])
        after = ipc.call("world.night.get")
        check("refused input changed nothing", all(after[k] == v for k, v in before.items()))
        off = ipc.call("world.night.set", enabled=False)
        check("disabled: the sun light is left alone", off["active_light"] == "sun" and off["light_strength"] == 1)
    finally:
        ipc.call("world.set_sun_elevation", sun_elevation=float(world["sun_elevation"]))
        ipc.call("world.set_sun_azimuth", sun_azimuth=float(world["sun_azimuth"]))
        ipc.call("world.night.set", **{k: night[k] for k in FIELDS})
        if clock["drive_sun"]:
            ipc.call("world.time.set", drive_sun=True, hour=clock["hour"], day_of_year=clock["day_of_year"])
    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
