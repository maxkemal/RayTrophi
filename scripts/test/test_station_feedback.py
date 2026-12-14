"""Offline regression for Son Sinyal scene feedback and spatial sound routing."""
import json
from pathlib import Path
import wave
import numpy as np


def test_feedback():
    folder = Path(__file__).resolve().parents[2] / "RayTrophiStudio/assets/scenes/son_sinyal"
    root = json.loads((folder / "Son_Sinyal.rtp").read_bytes())
    audio, game = root["audio"], root["game_design"]
    rules = {r["id"]: r for r in game["rules_v2"]}
    sources = {e["id"]: e for e in audio["emitters"]}
    assert len(sources) == len(audio["emitters"])
    assets = {a["id"]: a for a in audio["assets"] if "/station_fx/" in a["path"]}
    assert len(assets) == 10
    used = {a["id"] for r in rules.values() for a in r["actions"] if a["type"] == "audio.play"}
    new = [e for e in sources.values() if e["asset_id"] in assets]
    assert sum(e["loop"] for e in new) == 4
    for e in new:
        assert e["id"] in used and e["spatial"] and e["max_distance"] > e["min_distance"]
    for asset in assets.values():
        with wave.open(str(folder / asset["path"]), "rb") as w:
            assert w.getnframes() == asset["frames"]
            assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1,48000,2)
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float)/32768
            assert .008 < np.std(x) < .4 and np.max(abs(x)) < .98
    lenses = [r for k,r in rules.items() if k.startswith("ss_lens_") and k.endswith("-break")]
    assert len(lenses) == 32
    for rule in lenses:
        assert {Path(assets[sources[a["id"]]["asset_id"]]["path"]).stem
                for a in rule["actions"] if a["type"] == "audio.play"} == {"arc","glass"}
    streak = game["effects"]["ss.tracer"]["actions"]
    assert len(streak) == 10 and all(a["speed"] == 84 for a in streak)
    assert all(a["lifetime_s"] == .092 for a in streak)
    armor = [a for a in game["impact_paint"]["surfaces"] if a["object"].startswith("ss_sentry")]
    assert len(armor) == 8 and all(a["profile"] == "scorched_steel" for a in armor)
    for side, target in (("front", "ss_sentry"), ("east", "ss_sentry_east")):
        mark, = rules[target+"_armor_hit"]["actions"]
        burn, = [a for a in rules["ss-sentry-overload-"+side]["actions"]
                 if a["type"] == "paint.impact"]
        assert burn["radius"] > mark["radius"] > .1
        assert burn["object"] == mark["object"] == "$target"
    for actor in ("player","ss_sentry","ss_sentry_east"):
        trace = rules[actor+".trace_fourth"]
        event, gate = trace["when"]["conditions"]
        assert event["target"] == actor and gate["op"] == "=="
        base, = [r for r in rules.values() if any(a["type"]=="var.add" and
                 a["name"]==gate["name"] for a in r["actions"])]
        assert base["when"] in [event, dict(type="all", conditions=[event])]
        preset = next(a["preset"] for a in base["actions"] if a["type"]=="effect.play")
        fx = game["effects"][preset]["actions"]
        assert {a.get("kind") for a in fx if a["type"]=="vfx.spawn"} == {"explosion","smoke"}
        phase = game["variables"]["scene"][gate["name"]]
        triggered = []
        for i in range(1, 17):
            match = phase == gate["value"]
            phase += base["actions"][-1]["delta"]
            if match:
                phase = trace["actions"][0]["value"]
                triggered.append(i)
        assert triggered == [4,8,12,16]
        assert trace["actions"][1]["preset"] == "ss.tracer"
        contact = rules[actor+".trace_contact"]
        hit, phase_gate = contact["when"]["conditions"]
        assert hit["other"] == actor and phase_gate == gate
        assert hit["event"] == ("character.hit" if actor == "player" else "npc.hit")
        sparks, smoke = contact["actions"]
        assert sparks["position"] == smoke["position"] == "$position"
        assert sparks["system"] == "ss_impact_sparks" and sparks["count"] > 8
        assert smoke["kind"] == "smoke" and smoke["duration_s"] > .5
    print("PASS feedback: 3 independent counters, 32 glass + arc pairs, 10 mono assets")


if __name__ == "__main__":
    test_feedback()
