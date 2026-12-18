"""Live check of the hierarchical bush/tree wind (pivot bake + plant springs).

Drives a RUNNING Studio (or Player with --player) over IPC. Never saves the
project; every wind setting it touches is restored at the end.

  1. scatter.wind_hierarchy  -- bake report: sources, modes, branches, plants
  2. scatter.wind_probe      -- trunk tilt (theta_deg) at two strengths:
                                must grow with strength (spring equilibrium
                                ~ load x compliance), and trunk_bend 0 must
                                bring it back to ~0
  3. spring continuity       -- a wind edit must NOT reset the springs
                                (no binding rebuild): last_time keeps running

  python -B scripts/test/rt_foliage_hier_wind_live.py [--open <rtp>] [--player]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc, RtIpcError  # noqa: E402


def wait_hierarchy(ipc, timeout):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        last = ipc.call("scatter.wind_hierarchy")
        if last.get("plants", 0) > 0 and last.get("active"):
            return last
        time.sleep(1.0)
    return last


def find_plant(ipc, groups, max_instance=400):
    for g in groups:
        for i in range(max_instance):
            try:
                ipc.call("scatter.wind_probe", group=g, instance=i, count=1)
                return g, i
            except RtIpcError:
                continue
    return None, None


def wait_wind(ipc, group, instance, wind_seconds, wall_cap=90.0):
    """Wait until the plant's spring clock advanced `wind_seconds`. Studio
    runs wind on the timeline, which can be far slower than wall time; a
    wall-clock wait would judge a still-swinging spring."""
    def clock():
        r = ipc.call("scatter.wind_probe", group=group, instance=instance, count=1)
        return max((s["last_time"] for s in r.get("samples", [])), default=None)
    t0 = None
    start = time.time()
    while time.time() - start < wall_cap:
        c = clock()
        if c is not None:
            if t0 is None:
                t0 = c
            elif c - t0 >= wind_seconds:
                return True
        time.sleep(0.25)
    return False


def sample_theta(ipc, group, instance, seconds, count=8):
    """Mean/max trunk tilt over `seconds` (probe = one or two frames old)."""
    ipc.call("scatter.wind_probe", group=group, instance=instance, count=count)
    time.sleep(0.3)
    vals, loads, times, inits = [], [], [], []
    t0 = time.time()
    while time.time() - t0 < seconds:
        r = ipc.call("scatter.wind_probe", group=group, instance=instance, count=count)
        for s in r.get("samples", []):
            vals.append(s["theta_deg"])
            loads.append(s["load"])
            times.append(s["last_time"])
            inits.append(s["initialized"])
        time.sleep(0.15)
    if not vals:
        return None
    return {"theta_mean": statistics.fmean(vals), "theta_max": max(vals),
            "load_mean": statistics.fmean(loads), "n": len(vals),
            "t_first": min(times), "t_last": max(times),
            "all_initialized": all(inits)}


def cost_ab(ipc, seconds=8.0, rounds=2):
    """GPU wind on/off: gpu_cull, depth_prepass, main_pass, shadow_atlas."""
    def stages():
        ft = ipc.call("viewport.frame_timings")
        st = {x["name"]: x.get("gpu_mean_ms", 0.0) for x in ft.get("stages", [])}
        return {k: st.get(k, 0.0) for k in ("gpu_cull", "depth_prepass", "main_pass", "shadow_atlas")} | \
            {"frame": ft.get("frame_gpu_mean_ms", 0.0)}
    acc = {True: [], False: []}
    try:
        for _ in range(rounds):
            for state in (False, True):
                ipc.call("viewport.set_gpu_wind", enabled=state)
                time.sleep(seconds)
                acc[state].append(stages())
    finally:
        ipc.call("viewport.set_gpu_wind", enabled=True)
    for state in (False, True):
        keys = acc[state][0].keys()
        mean = {k: statistics.fmean(r[k] for r in acc[state]) for k in keys}
        print(f"  gpu_wind {'on ' if state else 'off'}: " +
              "  ".join(f"{k} {v:.3f}" for k, v in mean.items()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", help="project to open first (.rtp)")
    ap.add_argument("--player", action="store_true")
    ap.add_argument("--timeout", type=float, default=240.0)
    args = ap.parse_args()

    ipc = RtIpc(PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    fails = []

    def check(cond, msg):
        print(("PASS " if cond else "FAIL ") + msg, flush=True)
        if not cond:
            fails.append(msg)

    if args.open:
        ipc.call("project.open", path=args.open)
    gw = ipc.call("viewport.gpu_wind")
    print("gpu_wind", gw, flush=True)
    if not gw.get("enabled"):
        ipc.call("viewport.set_gpu_wind", enabled=True)

    # Studio advances foliage wind only while the timeline plays (Main.cpp
    # timeline_drives_wind); the Player runs its own clock.
    # The default range (e.g. 1..250 = 10 s at 24 fps) ends mid-test and the
    # wind clock stops: widen it for the run, restore it at the end.
    played = False
    range0 = None
    if not args.player:
        cache = ipc.call("timeline.transport").get("cache", {})
        range0 = (cache.get("first_frame", 1), cache.get("last_frame", 250))
        ipc.call("timeline.set_range", start_frame=range0[0], end_frame=range0[0] + 24 * 600)
        ipc.call("timeline.set_frame", frame=range0[0])
        ipc.call("timeline.play")
        played = True

    h = wait_hierarchy(ipc, args.timeout)
    print(f"hierarchy: plants {h.get('plants')} grass {h.get('grass_instances')} "
          f"groups {h.get('groups')} records {h.get('records')} "
          f"(header-only {h.get('header_only_records')}) static {h.get('static_bytes')} B "
          f"active {h.get('active')}", flush=True)
    for s in h.get("sources", []):
        print(f"  {s['group']}[{s['source']}] {s['mode']:<10} H {s['height']:.2f} "
              f"br {s['branches']}+{s['synthetic_branches']}s leafIsl {s['leaf_islands']} "
              f"woodIsl {s['wood_islands']} v t/b/l {s['trunk_vertices']}/"
              f"{s['branch_vertices']}/{s['leaf_vertices']} lod {s['lod_records']} "
              f"canopy {s['canopy_factor']:.2f} {s['build_ms']:.1f} ms"
              f"{' cached' if s['cached'] else ''}", flush=True)
    check(h.get("plants", 0) > 0, "hierarchical plants exist")
    check(bool(h.get("active")), "wind tables uploaded")
    srcs = h.get("sources", [])
    check(any(s["mode"] in ("topology", "mixed", "synthetic") for s in srcs),
          "at least one source has branch/leaf structure")
    check(not any(s["mode"] == "invalid" for s in srcs), "no invalid bake")

    groups = []
    for s in sorted(srcs, key=lambda x: -x["height"]):
        if s["group"] not in groups and s["mode"] != "invalid":
            groups.append(s["group"])
    group, inst = find_plant(ipc, groups)
    check(group is not None, f"found a probe plant ({group}#{inst})")
    if group is None:
        print("FAILED:", fails)
        return 1

    try:
        w0 = ipc.call("scatter.get_wind", group=group)
    except RtIpcError as e:
        if "unsupported_in_player" not in str(e):
            raise
        w0 = None
    if w0 is None:
        # Player without scatter.get/set_wind: passive check at the scene's own
        # wind -- the spring must move and its clock must run.
        a = sample_theta(ipc, group, inst, 3.0)
        wait_wind(ipc, group, inst, 3.0, wall_cap=20.0)
        b = sample_theta(ipc, group, inst, 3.0)
        print("authored wind A:", a, flush=True)
        print("authored wind B:", b, flush=True)
        check(a is not None and b is not None, "probe readbacks arrived")
        if a and b:
            check(b["t_last"] > a["t_first"] + 1.0, "spring clock advances (Player clock)")
            check(a["load_mean"] > 0.0, f"scene wind loads the plant (load {a['load_mean']:.3f})")
            check(abs(a["theta_mean"] - b["theta_mean"]) > 1e-4 or a["theta_max"] > a["theta_mean"] + 1e-4,
                  "trunk tilt varies over time (not frozen)")
            check(max(a["theta_max"], b["theta_max"]) < 35.0, "tilt stays physical")
            check(a["all_initialized"] and b["all_initialized"], "springs initialized")
        cost_ab(ipc)
        print("RESULT:", "PASS" if not fails else f"FAIL {fails}", flush=True)
        return 0 if not fails else 1
    keep = {k: w0[k] for k in ("strength", "inherit_atmosphere", "trunk_bend",
                               "branch_bend", "leaf_flutter", "sway_frequency")}
    try:
        ipc.call("scatter.set_wind", group=group, inherit_atmosphere=False, strength=5.0,
                 trunk_bend=1.0)
        wait_wind(ipc, group, inst, 8.0)
        lo = sample_theta(ipc, group, inst, 3.0)
        ipc.call("scatter.set_wind", group=group, strength=25.0)
        wait_wind(ipc, group, inst, 8.0)
        hi = sample_theta(ipc, group, inst, 3.0)
        ipc.call("scatter.set_wind", group=group, trunk_bend=0.0)
        wait_wind(ipc, group, inst, 12.0)
        off = sample_theta(ipc, group, inst, 2.0)
        print("strength 5 deg:", lo, flush=True)
        print("strength 25 deg:", hi, flush=True)
        print("trunk_bend 0:", off, flush=True)
        check(lo is not None and hi is not None and off is not None, "probe readbacks arrived")
        if lo and hi and off:
            check(hi["load_mean"] > 3.0 * lo["load_mean"],
                  f"load follows strength ({lo['load_mean']:.3f} -> {hi['load_mean']:.3f})")
            check(hi["theta_mean"] > 2.5 * lo["theta_mean"] and hi["theta_mean"] > 0.5,
                  f"trunk tilt grows with strength ({lo['theta_mean']:.2f} -> "
                  f"{hi['theta_mean']:.2f} deg)")
            check(hi["theta_max"] < 35.0, f"tilt stays physical (max {hi['theta_max']:.1f} deg)")
            check(off["theta_mean"] < 0.15 * hi["theta_mean"],
                  f"trunk_bend 0 removes trunk tilt ({off['theta_mean']:.2f} deg)")
            check(lo["all_initialized"] and hi["all_initialized"] and off["all_initialized"],
                  "springs never reset by wind edits (no rebind)")
            check(off["t_last"] > lo["t_first"], "spring clock advances")
    finally:
        ipc.call("scatter.set_wind", group=group, **keep)

    try:
        ft = ipc.call("viewport.frame_timings")
        for st in ft.get("stages", []):
            if st.get("name") in ("gpu_cull", "depth_prepass", "main_pass", "shadow_atlas"):
                print(f"  stage {st['name']}: gpu {st.get('gpu_mean_ms', 0):.3f} ms", flush=True)
        print(f"  frame gpu {ft.get('frame_gpu_mean_ms', 0):.2f} ms", flush=True)
    except RtIpcError as e:
        print("frame_timings unavailable:", e)

    if played:
        ipc.call("timeline.pause")
        ipc.call("timeline.set_range", start_frame=range0[0], end_frame=range0[1])
        ipc.call("timeline.set_frame", frame=range0[0])
    print("RESULT:", "PASS" if not fails else f"FAIL {fails}", flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
