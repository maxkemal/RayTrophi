"""Read only. Count GPU cards after holding a fixed Player camera for two frames."""
from rt_ipc import PLAYER_PIPE_NAME, RtIpc
import json
import time

if __name__ == "__main__":
    q = RtIpc(PLAYER_PIPE_NAME).call
    for _ in range(3):
        frame = q("viewport.frame_telemetry")
        time.sleep(.15)
    if not frame.get("gpu_culling"):
        raise SystemExit("GPU culling is off. Card counts are unavailable.")
    count = frame["proxy_instances"]
    triangles = frame["proxy_triangles"]
    print(json.dumps({"cards": count, "triangles": triangles,
                      "saved_vs_38k_49k": [38000*count-triangles, 49000*count-triangles]}))
    if triangles != 2*count:
        raise SystemExit("Unexpected proxy cost. Check for legacy geometry.")
