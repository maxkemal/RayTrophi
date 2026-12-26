"""Read-only G5 contract probe. Run outside Studio with --player for Player."""
import argparse
import time


def validate(reply):
    rows = reply["models"]
    assert isinstance(rows, list) and rows, "No species metadata"
    seen = set()
    for row in rows:
        key = row["kind"], row["id"]
        assert key[0] in {"animals", "birds", "fish", "insects"} and key[1] and key not in seen, key
        seen.add(key)
        state = row["model"]
        assert state in {"none", "baking", "ready", "error"}, row
        assert isinstance(row["error"], str) and bool(row["error"]) == (state == "error"), row
        assert 0 <= row["pose_bytes"] <= row["memory_bytes"] - row["texture_bytes"]
        assert 0 <= row["texture_bytes"] <= row["memory_bytes"]
        assert row["cache"] in {"none", "bypass", "hit", "written"}, row
        assert row["gpu_resident"] == (row["gpu_bytes"] > 0), row
        assert row["gpu_idle_seconds"] >= 0, row
        assert not row["rt_referenced"] or row["gpu_resident"], row
        assert not row["gpu_retiring"] or row["gpu_resident"], row
        if "female" in row:
            validate({"models": [row["female"]]})
        lod = row["lod_triangles"]
        assert len(lod) == 3 and row["triangles"] == lod[0], row
        if state == "ready":
            assert lod[0] >= lod[1] >= lod[2] > 0 and row["memory_bytes"] > 0, row
        else:
            assert not any(lod) and row["memory_bytes"] == 0, row
    return rows


def main():
    from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true")
    args = parser.parse_args()
    ipc = RtIpc(PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    deadline = time.monotonic() + 30
    try:
        while True:
            rows = validate(ipc.call("fauna.status"))
            if not any(r["model"] == "baking" or r.get("female", {}).get("model") == "baking"
                       for r in rows):
                break
            if time.monotonic() >= deadline:
                raise SystemExit("model bake timed out")
            time.sleep(0.1)
        for row in rows:
            print(row)
        print("PASS status", len(rows), "species")
        if not any(row["model"] == "ready" for row in rows):
            print("SKIP live model drawing: no ready model")
    finally:
        ipc.close()


if __name__ == "__main__":
    main()
