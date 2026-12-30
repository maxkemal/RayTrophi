#!/usr/bin/env python3
"""SAÇ-GPU-3 on freshly rebuilt, private named Studio; never save or change input RTP.
Measures actual full-density frame submissions in normal and capture modes.
Hidden/removed case is diagnostic only; it cannot satisfy the 30 FPS gate.
Close the named process normally after this test; verify exit 0 and no new crash log.
"""
import argparse
import json
import os
import time
import ctypes
from ctypes import wintypes
from pathlib import Path
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import ACTOR, NAMES, pose, perf, count
from rt_cinematic_character_ipc import DEFAULT, read_asset, hair_root_snapshot


def avg(perf_rows, key, divisor):
    return perf_rows.get(key, {}).get("total_ms", 0) / max(divisor, 1)


def process_cpu():
    pid=int(os.environ["RAYTROPHI_TEST_PID"])
    k=ctypes.WinDLL("kernel32",use_last_error=True)
    k.OpenProcess.restype=wintypes.HANDLE
    k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    k.GetProcessTimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)]
    k.CloseHandle.argtypes=[wintypes.HANDLE]
    h=k.OpenProcess(0x1000,False,pid);assert h
    a,b,c,d=[wintypes.FILETIME() for _ in range(4)]
    try:assert k.GetProcessTimes(h,ctypes.byref(a),ctypes.byref(b),ctypes.byref(c),ctypes.byref(d))
    finally:k.CloseHandle(h)
    return (((c.dwHighDateTime<<32)|c.dwLowDateTime)+((d.dwHighDateTime<<32)|d.dwLowDateTime))*1e-7

def measure(c, capture, seconds):
    c("timeline.pause")
    c("viewport.capture", enabled=capture)
    c("timeline.set_frame", frame=0)
    c("timeline.play")
    time.sleep(1.2)
    c("viewport.reset_frame_timings")
    c("perf.reset")
    a = c("timeline.transport")
    t0 = c("viewport.frame_telemetry")
    cpu0=process_cpu();start = time.monotonic()
    time.sleep(seconds)
    t1 = c("viewport.frame_telemetry")
    elapsed = time.monotonic() - start;cpu_elapsed=process_cpu()-cpu0
    p = perf(c)
    b = c("timeline.transport")
    state = c("rig.anatomy.get", character=ACTOR)
    n = count(p, "loop.frame")
    result = {
        "capture": capture, "elapsed": elapsed, "fps": (t1["frames_submitted"]-t0["frames_submitted"])/elapsed,
        "submitted": t1["frames_submitted"]-t0["frames_submitted"],
        "process_cpu_percent":100*cpu_elapsed/elapsed/max(1,os.cpu_count()),"cpu_core_seconds":cpu_elapsed,"cpu_ms_per_submitted_frame":1000*cpu_elapsed/max(1,t1["frames_submitted"]-t0["frames_submitted"]),
        "transport_start": a, "transport_end": b, "pose_source": state["pose_source"],
        "perf_frames": n, "frame_telemetry": t1, "raster_stages": c("viewport.frame_timings"),
        "perf": p, "vram": c("perf.get_gpu_memory"),
        "ms_per_frame": {k: v["total_ms"]/max(n,1) for k,v in p.items()
                           if k.startswith(("loop.", "viewport.draw.", "sim.hair.", "hair.surface.", "render.hair."))},
    }
    c("timeline.pause")
    return result


def validate_grooms(c):
    g = {x["name"]:x for x in c("hair.list")}
    assert set(g) == set(NAMES), g.keys()
    assert all(g[n]["visible"] for n in NAMES)
    assert [g["Sin1Coat"]["guide_count"], g["Sin1Coat"]["child_count"]] == [25000,975000]
    assert sum(g[n]["guide_count"]+g[n]["child_count"] for n in NAMES[1:]) == 111872
    return {n:[g[n]["guide_count"],g[n]["child_count"]] for n in NAMES}


def run(r,args,out):
    c=r.call
    c("project.open",path=str(args.scene.resolve()))
    pose(c,15)
    c("viewport.set_shading",mode="material")
    c("viewport.set_presentation_tier",tier="fast_raster")
    out["counts"] = validate_grooms(c)
    out["full"]=[]
    for mode in (False,False,True,True):
        out["full"].append(measure(c,mode,args.seconds))
        assert validate_grooms(c) == out["counts"]
    for n in NAMES:
        c("hair.update", name=n, visible=False)
    out["hidden"] = measure(c,False,args.seconds)
    for n in NAMES:
        c("hair.update", name=n, visible=True)
    assert validate_grooms(c) == out["counts"]
    out["reappeared"] = measure(c,False,args.seconds)
    asset = read_asset(DEFAULT.read_bytes())
    out["roots"] = [hair_root_snapshot(r,ACTOR,asset,n,"after_reappear") for n in NAMES[1:]]
    all_full = out["full"]
    def advancing(x):
        return x["pose_source"]=="authored_clip" and x["transport_start"]["playing"] and x["transport_end"]["playing"] and x["transport_start"]["frame"]!=x["transport_end"]["frame"]
    out["gates"] = {
        "full_actual_fps30": all(x["fps"]>=30 and advancing(x) for x in all_full),
        "process_cpu_below_20_percent": all(x["process_cpu_percent"]<=20 for x in all_full),
        "pack_max_5ms": all(count(x["perf"],"render.hair.raster_gpu_pack")>0 and avg(x["perf"],"render.hair.raster_gpu_pack",x["perf_frames"])<=5 for x in all_full),
        "resident_gpu_physics": all(count(x["perf"],"sim.hair.gpu_physics_frame")>0 and count(x["perf"],"render.hair.raster_gpu_physics_copy")>0 for x in all_full),
        "no_cpu_solver_or_readback_during_playback": all(count(x["perf"],"sim.hair.fixed_step")==0 and count(x["perf"],"sim.hair.gpu_physics_materialize")==0 for x in all_full),
        "hidden_steps_zero": count(out["hidden"]["perf"],"sim.hair.fixed_step")==0,
        "material_rt_zero": all(count(x["perf"],"render.hair.rt_upload")==0 and count(x["perf"],"render.hair.rt_deferred")>0 for x in all_full),
        "gpu_dispatch_no_cpu_fallback": all(count(x["perf"],"render.hair.raster_gpu_dispatch")>0 and count(x["perf"],"render.hair.raster_transfer")==0 for x in all_full),
        "saved_shape_no_fallback": all(count(x["perf"],"accel.vulkan_shape.fallback")==count(x["perf"],"accel.vulkan_shape.static_upload")==0 for x in all_full),
        "reappeared_roots": all(x["pass"] for x in out["roots"]),
        "memory_6GB": max(x["vram"]["vram_usage_bytes"] for x in all_full+[out["reappeared"]])<=6_000_000_000,
    }


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene",type=Path)
    ap.add_argument("--report",type=Path,required=True)
    ap.add_argument("--seconds",type=float,default=4.0)
    ap.add_argument("--fresh-disposable-instance",action="store_true")
    args=ap.parse_args()
    assert args.scene.is_file() and args.fresh_disposable_instance and os.getenv("RAYTROPHI_IPC_INSTANCE")
    assert not args.report.exists()
    args.report.parent.mkdir(parents=True,exist_ok=True)
    out={}
    r=RtIpc()
    try:
        run(r,args,out)
    except Exception as e:
        out["error"]=repr(e)
        raise
    finally:
        args.report.write_text(json.dumps(out,indent=2),encoding="utf-8")
        try:
            r.call("timeline.pause")
            r.call("viewport.capture",enabled=False)
            r.call("project.new")
        finally:
            r.close()
    print(json.dumps(out["gates"],indent=2))
    assert all(out["gates"].values()), args.report
