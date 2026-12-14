"""Run externally on an idle RoadValley test copy in Studio, with playback stopped.

Re-arms thunder and clears the test queue. Does not save the project.
"""
from uuid import uuid4

from rt_ipc import RtIpc


def main():
    client = RtIpc()
    initial = client.call("audio.list")["thunder"]
    status = client.call("audio.status")
    assert not status["thunder_voices"] and not status["thunder_runtime"]["pending"]
    assert not status["thunder_runtime"]["suspended"]
    assert len(initial["near_assets"]) == len(initial["far_assets"]) == 9
    x, y, z = client.call("camera.get")["position"]
    prefix = uuid4().hex
    try:
        # Keep every arrival well beyond the test window. Repeatedly insert
        # earlier events so publication and audible order differ.
        client.call("audio.thunder_update", config={
            "enabled": True, "gain": 0, "crossover_m": 30000, "max_distance_m": 90000})
        try:
            client.call("audio.thunder_event", key=prefix + "/bad", position=[x, y, z],
                        in_cloud="false")
        except RuntimeError:
            pass
        else:
            raise AssertionError("Non-boolean in_cloud was accepted")
        for i in range(18):
            for role, distance in (("near", 25000), ("far", 70000)):
                key = f"{prefix}/{role}/{i}"
                # Cloud and ground events share the rotation for their distance.
                cloud = i % 2 == 0
                position = [x + distance - 450 * i, y, z]
                result = client.call("audio.thunder_event", key=key, position=position,
                                     **({"in_cloud": True} if cloud else {}))
                assert result["queued"], result
                event = result["event"]
                assert event["asset_id"] in initial[role + "_assets"]
                seed = 2166136261
                for byte in key.encode():
                    seed = ((seed ^ byte) * 16777619) & 0xffffffff
                pitch = .94 + ((seed >> 16) % 101) * .0012
                if cloud and role == "near":
                    pitch *= .92
                assert abs(event["pitch"] - pitch) < 1e-6
                assert abs(event["delay_seconds"] * initial["sound_speed_mps"] -
                           event["distance_m"]) < 0.01
                if i == 0:
                    duplicate = client.call("audio.thunder_event", key=key, position=position)
                    assert duplicate.get("reason") == "duplicate", duplicate
        pending = client.call("audio.status")["thunder_runtime"]["pending"]
        assert len(pending) == 36 and all(p["key"].startswith(prefix) for p in pending)
        for role in ("near", "far"):
            assert all(p["asset_id"] in initial[role + "_assets"] for p in pending
                       if f"/{role}/" in p["key"])
            ordered = [p["asset_id"] for p in sorted(pending, key=lambda e: e["remaining_seconds"])
                       if f"/{role}/" in p["key"]]
            assert set(ordered[:9]) == set(ordered[9:]) == set(initial[role + "_assets"])
            assert ordered[8] != ordered[9]
    finally:
        client.call("audio.thunder_update", config=initial)
        client.close()
    print("PASS two independent nine-clip cycles in arrival order")


if __name__ == "__main__":
    main()
