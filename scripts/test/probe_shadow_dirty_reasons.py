"""Why are raster shadow atlas tiles redrawn while the camera is still?

Reads viewport.frame_timings.shadow_dirty_reasons (cumulative counters,
Viewport/ShadowDirtyReasons.h) twice and prints the per-frame rate of each
redraw reason, for all tiles and for directional cascades, plus the casters
whose content changed most often. Read-only: changes no scene state.

    python scripts/test/probe_shadow_dirty_reasons.py            # Studio
    python scripts/test/probe_shadow_dirty_reasons.py --player   # Player
"""
import argparse
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc

REASONS = ("fresh", "view_matrix", "base", "caster_set", "caster_content",
           "camera_dependent", "scatter_cull", "spheres", "none")


def read(c):
    r = c.call("viewport.frame_timings").get("shadow_dirty_reasons")
    if r is None:
        raise SystemExit("exe without shadow_dirty_reasons (rebuild needed)")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--player", action="store_true")
    ap.add_argument("--seconds", type=float, default=4.0)
    a = ap.parse_args()
    c = RtIpc(PLAYER_PIPE_NAME if a.player else PIPE_NAME)
    try:
        before = read(c)
        cam0 = c.call("camera.get")
        time.sleep(a.seconds)
        after = read(c)
        cam1 = c.call("camera.get")
    finally:
        c.close()
    frames = max(1, after["frames"] - before["frames"])
    print("frames %d  camera still: %s" % (frames, cam0.get("position") == cam1.get("position")))
    for group in ("all", "directional"):
        d = {k: after[group][k] - before[group][k] for k in ("dirty_views",) + REASONS}
        print("%-12s dirty views/frame %.2f" % (group, d["dirty_views"] / frames))
        for k in REASONS:
            if d[k]:
                print("    %-18s %.2f /frame" % (k, d[k] / frames))
    for k in ("materials_hash_changes", "geometry_generation_changes", "desc_set_changes"):
        n = after[k] - before[k]
        if n:
            print("base part %-28s changed in %d of %d frames" % (k, n, frames))
    prev = {e["mesh_key"]: e["frames"] for e in before.get("changed_casters", [])}
    rows = [(e["frames"] - prev.get(e["mesh_key"], 0), e["mesh_key"]) for e in after.get("changed_casters", [])]
    rows = [r for r in sorted(rows, reverse=True) if r[0] > 0][:12]
    if rows:
        print("casters whose content changed (frames in window):")
        for n, key in rows:
            print("    %5d  %s" % (n, key))


if __name__ == "__main__":
    main()
