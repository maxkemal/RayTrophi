"""Live IPC verification of game debugging (G4): rule-rejection trace, game.debug_overlay
gameplay layer state, and hazard zone authoring parity (game.hazards configure).

Run against an open Studio with an EMPTY scene: the test starts a Playtest, clears Rules v2 and
hazard zones, and leaves both cleared.
"""

import argparse
import time

from rt_ipc import PIPE_NAME, RtIpc


def wait_frames(ipc, since, want=1, timeout=3.0):
    deadline = time.monotonic() + timeout
    out = {"records": [], "cursor": since}
    while time.monotonic() < deadline:
        time.sleep(0.1)
        out = ipc.call("game.trace", op="read", since=since)
        if out["count"] >= want:
            return out
    return out


def collect_rejected(ipc, cursor):
    out = ipc.call("game.trace", op="read", since=cursor)
    rejected = []
    for rec in out["records"]:
        assert "rejected" in rec, rec
        rejected.extend(rec["rejected"])
    return out["cursor"], rejected


def check_rejection_trace(ipc):
    rules = [
        {"id": "r_cond", "when": {"type": "all", "conditions": [
            {"type": "event", "event": "interaction.use"},
            {"type": "var", "scope": "scene", "name": "dbg_keys", "op": ">=", "value": 1}]},
         "actions": [{"type": "var.add", "scope": "scene", "name": "dbg_n", "delta": 1}]},
        {"id": "r_cool", "cooldown_s": 600.0,
         "when": {"type": "event", "event": "interaction.use"},
         "actions": [{"type": "var.add", "scope": "scene", "name": "dbg_c", "delta": 1}]},
        {"id": "r_once", "max_triggers": 1,
         "when": {"type": "event", "event": "interaction.use"},
         "actions": [{"type": "var.add", "scope": "scene", "name": "dbg_o", "delta": 1}]},
        {"id": "r_off", "enabled": False,
         "when": {"type": "event", "event": "interaction.use"},
         "actions": [{"type": "var.add", "scope": "scene", "name": "dbg_x", "delta": 1}]},
        {"id": "r_fail",
         "when": {"type": "event", "event": "interaction.use"},
         "actions": [{"type": "hazard.enable", "id": "no_such_zone_dbg"}]},
    ]
    ipc.call("game.rules_v2", operation="configure", config={"rules": rules})
    started = ipc.call("game.playtest", operation="status").get("active", False) is False
    if started:
        ipc.call("game.playtest", operation="start")
    try:
        ipc.call("game.trace", op="start", max_frames=2000)
        cursor = 0
        for _ in range(2):
            ipc.call("game.post_event", event={"type": "interaction.use", "target": "dbg_target"})
            time.sleep(0.5)
        time.sleep(0.5)
        cursor, rejected = collect_rejected(ipc, 0)
        reasons = {}
        for item in rejected:
            reasons.setdefault(item["rule"], []).append(item["reason"])
        print("rejected:", reasons)
        assert any(r.startswith("condition_failed:") and "dbg_keys" in r
                   for r in reasons.get("r_cond", [])), reasons
        assert "cooldown" in reasons.get("r_cool", []), reasons
        assert "once_used" in reasons.get("r_once", []), reasons
        assert "disabled" in reasons.get("r_off", []), reasons
        failed = [i["reason"] for i in rejected if i["rule"] == ""]
        assert any(r.startswith("action_failed:hazard.enable:") for r in failed), rejected
        print("PASS trace rejected reasons: condition_failed, cooldown, once_used, disabled, action_failed")

        snap = ipc.call("game.rules_v2", operation="status", config={})
        by_id = {r["id"]: r for r in snap["rules"]}
        assert by_id["r_cool"]["rejected_count"] >= 1, by_id["r_cool"]
        assert by_id["r_cool"]["last_rejected_reason"] == "cooldown", by_id["r_cool"]
        assert by_id["r_cond"]["last_rejected_reason"].startswith("condition_failed"), by_id["r_cond"]
        print("PASS rules_v2 status carries rejected_count / last_rejected_reason")

        # Satisfy the condition: the rule must now fire and be listed under rules[], not rejected.
        ipc.call("game.blackboard", operation="set",
                 config={"scope": "scene", "name": "dbg_keys", "value": 1})
        ipc.call("game.post_event", event={"type": "interaction.use", "target": "dbg_target"})
        time.sleep(0.6)
        out = ipc.call("game.trace", op="read", since=cursor)
        fired = [rule for rec in out["records"] for rule in rec["rules"]]
        assert "r_cond" in fired, out
        print("PASS satisfied condition fires the rule")
    finally:
        ipc.try_call("game.trace", op="stop")
        if started:
            ipc.try_call("game.playtest", operation="stop")
        ipc.try_call("game.blackboard", operation="remove",
                     config={"scope": "scene", "name": "dbg_keys"})
        ipc.call("game.rules_v2", operation="clear", config={})


def check_overlay_state(ipc):
    base = ipc.call("game.debug_overlay", config={})
    for key in ("enabled", "layers", "watch", "colliders"):
        assert key in base, base
    assert base["enabled"] is False, base
    after = ipc.call("game.debug_overlay", config={"enabled": True, "layers": ["hazards", "npcs"],
                                                   "watch": ["scene:dbg_keys"]})
    assert after["enabled"] is True and after["watch"] == ["scene:dbg_keys"], after
    assert after["layers"]["hazards"] and after["layers"]["npcs"], after
    assert not after["layers"]["interactions"], after
    partial = ipc.call("game.debug_overlay", config={"layers": {"nav": True}})
    assert partial["layers"]["nav"] and partial["layers"]["hazards"], partial
    for bad in ({"enabled": "yes"}, {"layers": ["no_such_layer"]}, {"watch": ["badentry"]}):
        ok, msg = ipc.try_call("game.debug_overlay", config=bad)
        assert not ok, bad
    still = ipc.call("game.debug_overlay", config={})
    assert still["enabled"] is True and still["watch"] == ["scene:dbg_keys"], still
    ipc.call("game.debug_overlay", config={"enabled": False, "watch": []})
    print("PASS game.debug_overlay gameplay layers: set, partial, reject, status")


def check_hazard_authoring(ipc):
    ipc.call("game.hazards", operation="configure", config={"zones": []})
    zones = [{"id": "dbg_box", "shape": "box", "center": [0, 1, 0], "half_extents": [1, 1, 1],
              "damage_per_second": 5, "tick_interval_s": 0.5, "enabled": True, "affects": "player"},
             {"id": "dbg_sphere", "shape": "sphere", "center": [4, 1, 0], "radius": 2.0,
              "damage_per_second": 2, "tick_interval_s": 1.0, "enabled": False, "affects": "all",
              "tag_filter": "enemy"}]
    ipc.call("game.hazards", operation="configure", config={"zones": zones})
    got = ipc.call("game.hazards", operation="get_authored")["zones"]
    assert [z["id"] for z in got] == ["dbg_box", "dbg_sphere"], got
    assert got[1]["tag_filter"] == "enemy" and got[1]["enabled"] is False, got
    ok, msg = ipc.try_call("game.hazards", operation="configure",
                           config={"zones": zones + [dict(zones[0])]})
    assert not ok and "duplicate" in msg, msg
    assert len(ipc.call("game.hazards", operation="get_authored")["zones"]) == 2
    ipc.call("undo")
    assert ipc.call("game.hazards", operation="get_authored")["zones"] == [], "undo did not restore"
    ipc.call("redo")
    assert len(ipc.call("game.hazards", operation="get_authored")["zones"]) == 2
    print("PASS hazard zones authored via configure: round-trip, validation, undo/redo")
    ipc.call("game.hazards", operation="configure", config={"zones": []})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipe", default=None)
    args = parser.parse_args()
    ipc = RtIpc(args.pipe or PIPE_NAME)
    try:
        check_rejection_trace(ipc)
        check_overlay_state(ipc)
        check_hazard_authoring(ipc)
    finally:
        ipc.close()
    print("ALL PASS")


if __name__ == "__main__":
    main()
