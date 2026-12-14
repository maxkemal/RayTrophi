"""Offline contracts for weather-aware player and NPC footstep contacts.

The test deliberately reads the authored RoadValley scene and source-side
preset registration.  ``--live`` only performs read-only IPC probes against
an already running Player.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from functools import lru_cache
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_Highlands_RoadValley.rtp"
SYNTH = ROOT / "RayTrophiStudio/source/src/Scene/AudioSynthesis.cpp"
SURFACES = (
    "grass", "rock", "mud", "ice", "snow", "snow_packed", "water",
    "wood", "metal", "concrete", "wet",
)


def fail(message: str) -> None:
    raise AssertionError(message)


@lru_cache(maxsize=1)
def scene_json() -> dict:
    if not SCENE.is_file():
        fail(f"missing RoadValley scene: {SCENE}")
    return json.loads(SCENE.read_text(encoding="utf-8"))


def cue_id(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("id", ""))
    return ""


def test_scene_budget_and_surface_cues() -> None:
    root = scene_json()
    design = root.get("game_design")
    if not isinstance(design, dict):
        fail("RoadValley has no game_design object")
    cues = design.get("audio_cues")
    if not isinstance(cues, list) or not 1 <= len(cues) <= 32:
        fail("RoadValley must stay within 32 prepared cues")
    pcm_bytes = 0
    for cue in cues:
        if not isinstance(cue, dict):
            fail("audio_cues entries must be objects")
        duration = cue.get("duration_seconds", 0.0)
        variants = cue.get("variants", 4)
        if not isinstance(duration, (int, float)) or duration <= 0:
            fail("audio cue duration_seconds must be positive")
        if not isinstance(variants, int) or not 1 <= variants <= 8:
            fail("audio cue variants must be within 1..8")
        pcm_bytes += round(duration * 48000) * variants * 4
    if pcm_bytes > 4 * 1024 * 1024:
        fail(f"authored PCM budget exceeded: {pcm_bytes} bytes")

    cue_by_id = {str(c.get("id")): c for c in cues if isinstance(c, dict)}
    if "" in cue_by_id or len(cue_by_id) != len(cues):
        fail("audio cue IDs must be unique and nonempty")


def test_footstep_rules() -> None:
    design = scene_json()["game_design"]
    rules = design["rules_v2"]
    cue_by_id = {cue["id"]: cue for cue in design["audio_cues"]}
    candidates = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        when = rule.get("when", {})
        if when.get("type") == "any":
            events = {
                condition.get("event")
                for condition in when.get("conditions", [])
                if isinstance(condition, dict)
            }
            if {"character.footstep", "npc.footstep"} <= events:
                candidates.append(rule)
    if len(candidates) != 1:
        fail("expected one shared player/NPC footstep any-rule")
    conditions = candidates[0]["when"]["conditions"]
    assert any(c.get("event") == "npc.footstep" and "target" not in c for c in conditions)
    assert any(c.get("event") == "character.footstep" and c.get("target") == "player"
               for c in conditions)
    actions = candidates[0].get("actions", [])
    cues = [a for a in actions if isinstance(a, dict) and a.get("type") == "audio.cue"]
    if len(cues) != 1:
        fail("shared footstep rule needs one audio.cue action")
    action = cues[0]
    if cue_by_id.get(action.get("id"), {}).get("preset") != "step_ground":
        fail("shared footstep rule needs a step_ground fallback audio.cue")
    if "npc_gain" not in action:
        fail("shared footstep rule needs npc_gain")
    surface_cues = action.get("surface_cues")
    expected = set(SURFACES)
    if not isinstance(surface_cues, dict) or set(surface_cues) - {"ground"} != expected:
        fail(f"audio.cue surface_cues must include {sorted(expected)}")
    for key in expected:
        ident = cue_id(surface_cues[key])
        if not ident or ident not in cue_by_id:
            fail(f"surface cue {key!r} does not resolve to an audio cue")
        preset = str(cue_by_id[ident].get("preset", ""))
        expected_preset = f"step_{key}"
        if preset != expected_preset:
            fail(f"surface cue {key!r} must use preset {expected_preset!r}")


def test_stride_and_presets() -> None:
    design = scene_json()["game_design"]
    controller = design.get("character_controller", {})
    stride = controller.get("footstep_stride")
    if not isinstance(stride, (int, float)) or stride > 0.65 or stride <= 0:
        fail("character_controller.footstep_stride must be in (0, 0.65]")
    source = SYNTH.read_text(encoding="utf-8")
    for key in SURFACES:
        if f'"step_{key}"' not in source:
            fail(f"AudioSynthesis.cpp has no step_{key} preset registration")
    if '"step_ground"' not in source:
        fail("AudioSynthesis.cpp has no step_ground preset registration")


def test_authoring_roundtrip() -> None:
    sys.path.insert(0, str(ROOT / "scripts/son_sinyal"))
    import surface_audio as author

    design = scene_json()["game_design"]
    assert next(r for r in design["rules_v2"] if r["id"] == author.RULE) == author.rule()
    assert [c for c in design["audio_cues"] if c["preset"].startswith("step_")] == author.cues()
    legacy = {
        "game_design": {
            "character_controller": {"footstep_stride": 1.2, "other": True},
            "audio_cues": [{"id": author.FOOTSTEP, "preset": "wood"}],
            "rules_v2": [{"id": author.RULE, "when": {"event": "character.footstep"}}],
        },
        "geometry": {"offset": 12345},
    }
    for pretty in (False, True):
        raw = (json.dumps(legacy, indent=2).replace("\n", "\r\n") if pretty else
               json.dumps(legacy, separators=(",", ":"))).encode()
        updated = author.update(raw)
        assert author.update(updated) == updated
        value = json.loads(updated)
        assert value["geometry"] == legacy["geometry"]
        assert value["game_design"]["character_controller"] == {
            "footstep_stride": 0.65, "other": True}
        assert value["game_design"]["rules_v2"] == [author.rule()]
        assert value["game_design"]["audio_cues"] == author.cues()


def check_idle_steps(client, expected: set[str], origin: list[float]) -> None:
    """Keep the camera stationary so a sound's start position is comparable."""
    heard = {}
    for _ in range(30):
        status = client.call("audio.status")
        for voice in status["thunder_voices"]:
            cue = voice.get("source_id")
            if cue in expected:
                distance = math.dist(origin, voice["position"])
                heard[cue] = max(distance, heard.get(cue, 0.0))
        time.sleep(0.1)
    if math.dist(origin, client.call("camera.get")["position"]) > 0.1:
        fail("Camera moved during --idle. Repeat while stationary.")
    print({"max_step_distance_m": heard})
    for cue, distance in heard.items():
        if distance > 12.1:
            fail(f"{cue} audible at {distance:.2f} m while stationary")


def run_live(idle: bool = False) -> None:
    sys.path.insert(0, str(ROOT / "scripts/test"))
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc  # type: ignore

    client = RtIpc(PLAYER_PIPE_NAME)
    try:
        status = client.call("game.rules_v2", operation="status", config={})
        if not isinstance(status, dict) or "rules" not in status:
            fail("game.rules_v2 status is unavailable")
        rule, = [r for r in status["rules"] if r["id"] == "son-sinyal-player-footstep-audio"]
        assert rule["enabled"] and not rule["last_rejected_reason"], rule
        bank = client.call("game.session", operation="audio_cues.status", config={})["runtime"]
        assert bank["ready"] and 0 < bank["bytes"] <= 4 * 1024 * 1024
        ids = {c["id"] for c in bank["cues"]}
        expected = {c["id"] for c in scene_json()["game_design"]["audio_cues"]
                    if c["preset"].startswith("step_")}
        assert expected <= ids, expected - ids
        camera = client.call("camera.get")
        position = camera.get("position", [])
        if not isinstance(position, list) or len(position) < 3:
            fail("camera.get did not return an active position")
        terrain = client.call("game.surface_query", x=position[0], z=position[2])
        surface = client.call("game.surface_query",
                              position=[position[0], terrain["height"], position[2]],
                              actor="player").get("contact", {})
        required = {"material_tag", "sound_tag", "snow_depth_m", "water_mm",
                    "wetness", "covered"}
        if not required <= set(surface):
            fail(f"game.surface_query.contact missing {sorted(required - set(surface))}")
        print({"surface": surface, "steps": rule["trigger_count"],
               "voices": {c["id"]: (c["played"], c["dropped"])
                          for c in bank["cues"] if c["id"] in expected}})
        if idle:
            check_idle_steps(client, expected, position)
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--idle", action="store_true", help="Sample live voices while stationary")
    args = parser.parse_args()
    test_scene_budget_and_surface_cues()
    test_footstep_rules()
    test_stride_and_presets()
    test_authoring_roundtrip()
    if args.live or args.idle:
        run_live(args.idle)
    print("PASS surface contact contracts")
