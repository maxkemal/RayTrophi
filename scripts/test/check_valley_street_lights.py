"""Offline RoadValley rule transitions and RTP8 payload regression checks."""
import argparse
import json
import mmap
import operator
import struct
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "son_sinyal"))
from valley_street_lights import PROJECT, DAY, PREFIX, ZONE, read_groups


def check(project, baseline=None):
    root = json.loads(project.read_bytes())
    game = root["game_design"]
    values = game["variables"]
    lights = {l["name"]: l for l in root["lights"]}
    poles = [PREFIX + str(i) for i in range(1, 9)]
    road = [lights[p + "_light"] for p in poles]
    assert all(not l["cast_shadows"] and not l["intensity"] for l in road)
    assert all(l["type"] == 2 and l["direction"] == [0, -1, 0] and l["angle"] == 70
               for l in road)
    library = json.loads(Path(str(project) + ".shared").read_bytes())["materials"]
    materials = {m["name"]: m for m in library["materials"]}
    linked = {poles[i] for i in (1, 4, 6)}
    glow = {}
    rules = [r for r in game["rules_v2"] if r["id"].startswith((PREFIX, "ss-verge-"))]
    timers = {}

    def dispatch(kind, target):
        def matches(c):
            if c["type"] == "event":
                return (c["event"], c["target"]) == (kind, target)
            if c["type"] == "all":
                return all(map(matches, c["conditions"]))
            assert c["type"] == "var"
            op = {"==": operator.eq, "<=": operator.le, ">=": operator.ge, "<": operator.lt}
            return op[c["op"]](values[c["scope"]][c["name"]], c["value"])

        actions = [a for r in rules if matches(r["when"]) for a in r["actions"]]
        for a in actions:
            if a["type"] == "var.set":
                values[a["scope"]][a["name"]] = a["value"]
            elif a["type"] == "light.set":
                lights[a["light"]].update({k: v for k, v in a.items()
                                           if k in ("intensity", "color", "visible", "cast_shadows")})
                pole = a["light"].removesuffix("_light")
                if pole in linked:
                    assert set(a["emission"]) == {pole + "_bulb", pole + "_glass"}
                    glow.update(a["emission"])
                else:
                    assert "emission" not in a
            elif a["type"] == "timer.start":
                timers[a["id"]] = a["duration_s"]
            else:
                assert a["type"] == "timer.stop"
                timers.pop(a["id"], None)
        return actions

    def sample(daylight):
        values["scene"][DAY] = daylight
        return [dispatch("timer.fired", p + ".check") for p in poles]

    dispatch("zone.enter", ZONE)
    visible = [l for l in lights.values() if l.get("visible", True)]
    assert len(visible) == len(lights) - 34 and all(l in visible[:32] for l in road)
    assert lights["Sun"] in visible[:32]
    assert len({timers[p + ".check"] for p in poles}) == 8
    assert not any(k.endswith(".fault") for k in timers)
    assert all(l["influence_box_enabled"] and l["influence_box_min"][2] >= 6.8
               for l in road[5:])
    assert not any(sample(1.))
    sample(.21)
    assert all(l["intensity"] > 0 and l["cast_shadows"] for l in road)
    nominal = glow.copy()
    assert len(nominal) == 6 and min(nominal.values()) > 0
    assert not any(sample(.36))
    for i, first in [(1, 2.4), (4, 7.1), (6, 4.2)]:
        pole = poles[i]
        assert timers[pole + ".fault"] == first
        original = road[i]["intensity"]
        gaps = set()
        for _ in range(8):
            gaps.add(timers.pop(pole + ".fault"))
            dispatch("timer.fired", pole + ".fault")
            assert road[i]["intensity"] < original
            assert road[i]["cast_shadows"]
            for name, strength in nominal.items():
                ratio = road[i]["intensity"] / original if name.startswith(pole + "_") else 1
                assert abs(glow[name] - strength * ratio) < .00001
            assert timers.pop(pole + ".recover") >= .2
            dispatch("timer.fired", pole + ".recover")
            assert road[i]["intensity"] == original
            assert glow == nominal
        assert len(gaps) >= 4
    dispatch("timer.fired", poles[1] + ".fault")
    dispatch("character.hit", poles[1] + "_head")
    assert poles[1] + ".recover" not in timers
    dispatch("timer.fired", poles[1] + ".recover")
    assert road[1]["intensity"] == 0
    assert glow[poles[1] + "_glass"] == glow[poles[1] + "_bulb"] == 0
    sample(1.)
    assert not any(l["intensity"] for l in road)
    assert not any(glow.values()) and not any(l["cast_shadows"] for l in road)
    sample(0.)
    assert sum(l["intensity"] > 0 for l in road) == 7
    values["scene"]["ss_lens_entry.broken"] = True
    dispatch("zone.exit", ZONE)
    assert not any(k.endswith((".fault", ".recover")) for k in timers)
    assert not lights["ss_station_entry_key"]["visible"]
    assert lights["ss_station_duct_key"]["visible"]
    assert not any(l["intensity"] for l in road)
    dispatch("zone.enter", ZONE)
    sample(0.)
    assert not road[1]["intensity"] and poles[1] + ".check" not in timers
    assert len([l for l in lights.values() if l.get("visible", True)]) == len(visible)

    # The original five-pole backup predates the current weather and NPCs.
    # Only compare payloads from the same scene revision.
    backup = baseline / project.name if baseline else None
    with open(str(project) + ".bin", "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as b:
        _, _, groups, end = read_groups(b)
        for p in poles:
            assert p in dict(groups) and p + "_head" in dict(groups)
            _, _, _, count, _, start, _ = dict(groups)[p + "_head"]
            ids = set(struct.unpack_from(f"<{count}H", b, start + count * 32))
            expected = {253, 254}
            if p in linked:
                expected = {materials[p + suffix]["id"] for suffix in ("_glass", "_bulb")}
                assert not expected.intersection({253, 254})
            assert ids == {252} | expected
        if backup is not None:
            old = json.loads(backup.read_bytes())
            assert old["audio"] == root["audio"] and old["world"] == root["world"]
            with open(str(backup) + ".bin", "rb") as src:
                with mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as original:
                    _, _, previous, start = read_groups(original)
                    assert previous == groups and start == end and len(original) == len(b)
                    cursor = 0
                    for name, (_, _, _, count, _, base, _) in groups:
                        if name.removesuffix("_head") not in linked or not name.endswith("_head"):
                            continue
                        offset = base + 32 * count
                        assert original[cursor:offset] == b[cursor:offset]
                        old_ids = struct.unpack_from(f"<{count}H", original, offset)
                        mapping = {252: 252, 253: materials[name[:-5] + "_glass"]["id"],
                                   254: materials[name[:-5] + "_bulb"]["id"]}
                        assert tuple(mapping[x] for x in old_ids) == struct.unpack_from(
                            f"<{count}H", b, offset)
                        cursor = offset + count * 2
                    for offset in range(cursor, len(original), 1024 * 1024):
                        assert original[offset:offset + 1024 * 1024] == b[offset:offset + 1024 * 1024]
            print("PASS pre-upgrade binary comparison")
    print("PASS: 5 road + 3 yard lights, 34 indoor lights, hysteresis, faults, damage, RTP8 payload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, help="Matching pre-upgrade backup directory")
    check(PROJECT, parser.parse_args().baseline)
