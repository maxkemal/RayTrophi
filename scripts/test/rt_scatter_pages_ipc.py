"""Exercise demand paging in an isolated RoadValley Player. Never saves the scene."""
from pathlib import Path
import time
from rt_ipc import RtIpc, PLAYER_PIPE_NAME


def main():
    client = RtIpc(PLAYER_PIPE_NAME)
    q = client.call
    if Path(q("project.path")).name.lower() != "roadvalley.rtp":
        raise RuntimeError("Expected RoadValley.rtp")
    if not q("streaming.geometry.status")["active"]:
        raise RuntimeError("Start Player with DAG_PROBE=2, CUT_DRAW=1 and PAGES=1")
    keys = ("mode", "lod1_px", "lod2_px", "proxy_px", "cull_px")
    groups = ("ss_hl_boulder", "ss_hl_stone", "ss_hl_moss")
    saved = {}
    try:
        for group in groups:
            old = q("scatter.get_lod", group=group)
            saved[group] = {k: old[k] for k in keys}
            q("scatter.set_lod", group=group, mode="custom", lod1_px=1.,
              lod2_px=0., proxy_px=0., cull_px=0.)
        for _ in range(4):
            time.sleep(2)
            s = q("streaming.geometry.status")
            print({k:s[k] for k in ("requests","hits","missing","failures","resident",
                                    "fallbacks","triangles","original","overflows","read_bytes")})
        assert s["requests"] and s["hits"] and not s["failures"]
        assert 0 < s["triangles"] <= s["original"]
    finally:
        for group, settings in saved.items():
            q("scatter.set_lod", group=group, **settings)
        for group, settings in saved.items():
            restored = q("scatter.get_lod", group=group)
            assert all(restored[k] == v for k,v in settings.items())


if __name__ == "__main__":
    main()
