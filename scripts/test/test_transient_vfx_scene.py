"""Validate the installed station circuits, effect rules and paint canvases offline."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "RayTrophiStudio/assets/scenes/son_sinyal"
sys.path.insert(0, str(DIR))
from author_ops_wall_damage import WALL_TARGETS
from assemble_east_wing import read_groups
import numpy as np


def check():
    base = DIR / "Son_Sinyal.rtp"
    demo = DIR / "Son_Sinyal_VFX.rtp"
    staged = json.loads(demo.read_bytes())
    assert json.loads(base.read_bytes()) == staged
    for suffix in (".bin", ".shared"):
        digest = lambda f: hashlib.sha256(Path(str(f)+suffix).read_bytes()).digest()
        assert digest(base) == digest(demo)
    game = staged["game_design"]
    presets = game["effects"]
    layers = {}
    for name, preset in presets.items():
        for a in preset["actions"]:
            if a["type"] != "vfx.spawn":
                continue
            assert a["position"] == "$position"
            assert 0.05 <= a["duration_s"] <= 60 and 0 <= a["delay_s"] <= 30
            assert 0.05 <= a["radius"] <= 50 and 0 <= a["seed"] < 2**24
            for k, bound in (("wind", 100), ("offset", 1000)):
                assert len(a[k]) == 3 and all(abs(v) <= bound for v in a[k])
            layers.setdefault(name, []).append(a["kind"])
    assert {k for row in layers.values() for k in row} == {
        "fire", "smoke", "steam", "dust", "explosion"}
    rules = {r["id"]:r for r in game["rules_v2"]}
    assert len(rules) == len(game["rules_v2"]) <= 256
    events = {(r["id"], a["preset"]) for r in rules.values()
              for a in r["actions"] if a["type"] == "effect.play"}
    for key, name in {
        "ss-sentry-overload-front": "ss.robot_vent",
        "ss-sentry-overload-east": "ss.robot_vent",
        "ss_ops_pump_0_down": "ss.coolant_release",
        "ss_ops_vault_0_up": "ss.archive_fan",
        "ss_ops_dispatch_0_down": "ss.relay_fault",
        "ss_loading_dust": "ss.dust_settle",
        "ss_valve_hit": "ss.pipe_bleed",
        "ss_live_lead_transfer_hit": "ss.short",
        "ss_live_lead_reserve_hit": "ss.short",
    }.items():
        assert (key, name) in events, key
    for side in ("front", "east"):
        rule = rules["ss-sentry-overload-"+side]
        assert rule["when"]["conditions"][0]["other"] == "player"
        assert rule["max_triggers"] == 1
    data = Path(str(base)+".bin").read_bytes()
    groups = dict(read_groups(data)[2])
    circuits = set()
    for lens in (n for n in groups if n.startswith("ss_lens_")):
        rule = rules[lens+"-break"]
        assert rule["when"]["target"] == lens and rule["max_triggers"] == 1
        assert (rule["id"], "ss.lens_pop") in events
        off = next(a for a in rule["actions"] if a["type"] == "light.set")
        assert not off["visible"] and off["intensity"] == 0
        assert any(a["type"] == "entity.set_visible" and a["entity"] == lens
                   and not a["visible"] for a in rule["actions"])
        circuits.add(off["light"])
    assert circuits == {l["name"] for l in staged["lights"] if l["intensity"] > 0}
    assert len(circuits) == 32
    section = game["impact_paint"]
    rows = section["additional_surfaces"]
    assert len(section["surfaces"]) == 24 and len(rows) == len(WALL_TARGETS)
    assert {a["object"] for a in rows} == set(WALL_TARGETS)
    for row in rows:
        n, slot = row["object"], row["material_id"]
        assert rules["son-sinyal-impact-paint-"+n]["actions"][0]["material_id"] == slot
        _, _, _, v, i, s, j = groups[n]
        mat = np.frombuffer(data, "<u2", v, s+32*v)
        uv = np.frombuffer(data, "<f4", 2*v, s+24*v).reshape(-1,2)
        idx = np.frombuffer(data, "<u4", i, j).reshape(-1,3)
        quads = uv[idx[mat[idx[:,0]] == slot].reshape(-1,6)]
        lo, hi = quads.min(1), quads.max(1)
        assert len(lo) and np.all(hi > lo) and lo.min() > 0 and hi.max() < 1
        overlap = np.all((lo[:,None] < hi) & (hi[:,None] > lo), axis=2)
        assert overlap.sum() == len(lo), n
    print(f"PASS Son Sinyal: {len(circuits)} circuits, {len(rows)} wall canvases, {len(rules)} rules")


if __name__ == "__main__":
    check()
