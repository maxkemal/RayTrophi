"""Acceptance test for realtime light influence (range + confinement box).

Needs a running Studio (new build) with a scene ALREADY open. Opens/saves no
project. Everything it changes (shading mode, camera, one light's influence)
is restored in a finally block.

    python scripts\\test\\test_light_influence.py --live [--frames 30] [--player]
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc  # noqa: E402

results = []


def report(ok, name, detail=""):
    results.append((ok, name))
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail))


def warn(name, detail=""):
    print("WARN  %s  %s" % (name, detail))


class Driver:
    """Nudges the camera so the raster viewport renders a frame each time."""

    def __init__(self, c):
        self.c = c
        cam = c.call("camera.get")
        self.pos0 = list(cam["position"])
        self.tgt0 = list(cam["target"])
        self.k = 0

    def nudge(self, amp):
        self.k += 1
        s = amp if self.k % 2 else -amp
        p = [self.pos0[0] + s, self.pos0[1], self.pos0[2]]
        self.c.call("camera.set_position", position=p)
        time.sleep(0.03)

    def restore(self):
        self.c.call("camera.set_position", position=self.pos0)
        self.c.call("camera.set_target", target=self.tgt0)


def check_get(c, lights):
    bad = []
    for l in lights:
        eff = l["influence_range_effective"]
        rng = l["influence_range"]
        auto = l["influence_range_auto"]
        if l["type"].lower().startswith("dir"):
            ok = eff == 0
        elif rng > 0:
            ok = abs(eff - rng) < 1e-4
        else:
            ok = abs(eff - auto) < 1e-4 or (auto == 0 and eff == 0)
        if l["influence_box_enabled"]:
            ok = ok and all(l["influence_box_max"][i] > l["influence_box_min"][i] for i in range(3))
        if not ok:
            bad.append("%s(type=%s range=%s auto=%s eff=%s)" % (l["name"], l["type"], rng, auto, eff))
    report(not bad, "a. lights.get influence fields consistent",
           "%d lights%s" % (len(lights), "" if not bad else "; bad: " + ", ".join(bad)))


def relevance_map(rel):
    return {e["scene_index"]: e for e in rel.get("lights", [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", required=True)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--player", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    c = RtIpc(PLAYER_PIPE_NAME if a.player else PIPE_NAME)
    drv = None
    old_mode = None
    saved = None  # (index, influence state) for step e
    try:
        rows = c.call("lights.list")
        lights = [c.call("lights.get", index=r["index"]) for r in rows]
        if not lights:
            print("FAIL  no lights in the open scene")
            return 1
        check_get(c, lights)

        old_mode = c.call("viewport.shading").get("mode")
        if old_mode not in ("material", "preview"):
            c.call("viewport.set_shading", mode="material")
        drv = Driver(c)

        # b. relevance becomes known
        rel = None
        for _ in range(a.frames):
            drv.nudge(0.002)
            time.sleep(0.04)
        for _ in range(a.frames):
            drv.nudge(0.002)
            rel = c.call("viewport.light_relevance")
            if rel.get("known") and rel.get("readbacks", 0) > 0:
                break
        report(bool(rel and rel.get("known") and rel.get("readbacks", 0) > 0),
               "b. light_relevance known",
               "known=%s readbacks=%s light_count=%s hold=%s" % (
                   rel and rel.get("known"), rel and rel.get("readbacks"),
                   rel and rel.get("light_count"), rel and rel.get("hold_readbacks")))

        # c. relevance sanity
        rmap = relevance_map(rel or {})
        relevant = [e["name"] for e in rmap.values() if e.get("relevant")]
        irrelevant = [e["name"] for e in rmap.values() if not e.get("relevant")]
        print("      relevant (%d): %s" % (len(relevant), ", ".join(relevant) or "-"))
        print("      not relevant (%d): %s" % (len(irrelevant), ", ".join(irrelevant) or "-"))
        report(len(rmap) > 0, "c. relevance lists lights", "%d entries, %d relevant" % (len(rmap), len(relevant)))

        # c2. clustered light mask: uploaded, and bounded lights do not fill the grid
        cl = (rel or {}).get("clusters")
        if cl is None:
            report(False, "c2. clustered light mask present", "exe without clusters field")
        else:
            gx, gy, gz = cl.get("grid", [0, 0, 0])
            total = gx * gy * gz
            occ = cl.get("occupied_clusters", 0)
            print("      clusters: bounded=%s occupied=%s/%s max/cluster=%s mean=%.2f global_mask=%#x uploads=%s" % (
                cl.get("bounded_lights"), occ, total, cl.get("max_lights_per_cluster"),
                cl.get("mean_lights_per_occupied", 0.0), cl.get("global_mask", 0), cl.get("uploads")))
            ok = bool(cl.get("uploaded")) and total > 0 and occ < total
            report(ok, "c2. clustered light mask uploaded and sparse",
                   "occupied %s of %s clusters" % (occ, total))

        # d. shadow faces over still-ish frames
        c.call("viewport.reset_frame_timings")
        acc = {}
        frames = a.frames
        for _ in range(frames):
            drv.nudge(0.002)
            time.sleep(0.04)
            ft = c.call("viewport.frame_timings")  # last-frame snapshot per light
            for s in ft.get("shadow_lights", []):
                e = acc.setdefault(s["light_index"], {"dirty": 0, "cached": 0, "draws": 0,
                                                       "tris": 0, "n": 0, "last": s, "irr": 0, "faces": s["faces"]})
                e["dirty"] += s["dirty_faces"]
                e["cached"] += s["cached_faces"]
                e["draws"] += s["draw_calls"]
                e["tris"] += s["triangles"]
                e["irr"] += 1 if s["skipped_irrelevant"] else 0
                e["n"] += 1
                e["last"] = s
        ft = c.call("viewport.frame_timings")
        print("      frames rendered in window: %s, shadow_irrelevant_lights (last frame): %s" % (
            ft.get("frames"), ft.get("shadow_irrelevant_lights")))
        print("      %-4s %-18s %-5s %7s %7s %7s %9s %8s %7s %-3s %-5s %4s" % (
            "gpu", "name", "type", "dirty", "cached", "draws", "tris", "far_z", "range", "box", "relev", "skip"))
        fail_d = []
        for gi in sorted(acc):
            e = acc[gi]
            s = e["last"]
            if s["type"] == "directional":
                continue
            name = next((v["name"] for v in rmap.values() if v["gpu_index"] == gi), "gpu%d" % gi)
            print("      %-4d %-18s %-5s %7d %7d %7d %9d %8.2f %7.2f %-3s %-5s %4d" % (
                gi, name[:18], s["type"][:5], e["dirty"], e["cached"], e["draws"], e["tris"],
                s["far_z"], s["influence_range"], "Y" if s["influence_box"] else "n",
                "Y" if s["relevant"] else "n", e["irr"]))
            n = max(e["n"], 1)
            hot = e["dirty"] >= n * max(e["faces"], 1) * 0.5
            if hot and not s["relevant"]:
                fail_d.append(name)
            elif hot:
                warn("d. relevant light dirty every frame", "%s dirty=%d over %d frames" % (name, e["dirty"], n))
        report(not fail_d, "d. irrelevant lights do not redraw shadows every frame",
               "%d local shadowed lights sampled%s" % (
                   sum(1 for e in acc.values() if e["last"]["type"] != "directional"),
                   "" if not fail_d else "; offenders: " + ", ".join(fail_d)))

        # e. range edit + exact restore
        cand = next((l for l in lights if l["type"].lower().startswith("point") and l["visible"]), None)
        if cand is None:
            cand = next((l for l in lights if not l["type"].lower().startswith("dir")), None)
        if cand is None:
            report(False, "e. range sanity", "no local light to edit")
        else:
            saved = cand
            r = c.call("lights.set_influence", index=cand["index"], range=1.0)
            ok = abs(r["influence_range_effective"] - 1.0) < 1e-4 and abs(r["influence_range"] - 1.0) < 1e-4
            report(ok, "e. set_influence range=1 -> effective", "%s eff=%s (was range=%s auto=%s)" % (
                cand["name"], r["influence_range_effective"], cand["influence_range"], cand["influence_range_auto"]))
            back = c.call("lights.set_influence", index=cand["index"], range=cand["influence_range"])
            ok = abs(back["influence_range_effective"] - cand["influence_range_effective"]) < 1e-4
            report(ok, "e. range restored", "eff=%s expected %s" % (
                back["influence_range_effective"], cand["influence_range_effective"]))
            saved = None
    finally:
        try:
            if saved is not None:
                c.call("lights.set_influence", index=saved["index"], range=saved["influence_range"])
            if drv is not None:
                drv.restore()
            if old_mode is not None and old_mode not in ("material", "preview"):
                c.call("viewport.set_shading", mode=old_mode)
        except Exception as ex:  # restoration must not mask the test result
            print("WARN  restore failed: %s" % ex)
        c.close()

    failed = [n for ok, n in results if not ok]
    print("SUMMARY  %d/%d passed in %.1fs%s" % (len(results) - len(failed), len(results),
          time.time() - t0, "" if not failed else "  FAILED: " + "; ".join(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
