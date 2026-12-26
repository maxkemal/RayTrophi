"""Player IPC. Use a stationary camera with the named source already in the scene."""
import argparse
import time
from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def settled(ipc):
    deadline = time.monotonic() + 8
    samples = []
    while time.monotonic() < deadline:
        time.sleep(0.12)
        state = ipc.call("agent.get_state_summary", include_probe=False)["runtime"]
        if state.get("render_pending") or not state.get("frame_available"):
            continue
        samples.append(state["draw_calls"])
        if len(samples) >= 4 and len(set(samples[-4:])) == 1:
            return samples[-1]
    raise RuntimeError(f"Draw count did not settle: {samples[-6:]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="Exact name of a scene mesh")
    args = parser.parse_args()
    ipc = RtIpc(PLAYER_PIPE_NAME)
    try:
        baseline = settled(ipc)
        for cycle in range(10):
            items = [{"source": args.source, "at": [i * 2, 1, 0]} for i in range(20)]
            result = ipc.call("world.spawn", items=items)
            handles = [row["handle"] for row in result["items"]]
            try:
                assert len(handles) == 20
                during = settled(ipc)
            finally:
                removed = ipc.call("world.despawn", handles=handles)
            assert removed["removed"] == 20, removed
            after = settled(ipc)
            print(cycle + 1, args.source, baseline, during, after)
            assert after == baseline, (cycle, baseline, after)
    finally:
        ipc.close()


if __name__ == "__main__":
    main()
