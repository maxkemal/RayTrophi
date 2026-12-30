"""SİN-1C first-frame and project-retirement regression on an isolated Studio.

Default --self-test does not start Studio. For the single user-owned build:
python -B scripts/test/rt_sin1c_project_lifecycle.py --live --confirm-empty-scene

Refuses another running Studio/Player. Starts only its own fresh hidden native
Studio and closes that PID normally. Does not modify the tested RTP files.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CAP = ROOT / "docs/dev/.captures"
ACTOR = "Sin1Horse"
# Fixed gates, never derived from the candidate. Quantities are display RGB in
# [0,1] averaged in small square tiles, not a pixelwise Monte Carlo/noise hash.
BUDGET = 500_000_000


def tiles(rgb):
    h, w = rgb.shape[:2]
    patch = np.asarray(rgb[h//16:15*h//16, w//12:11*w//12], dtype=np.float32)/255.
    h, w = patch.shape[:2]
    return patch[:h//8*8, :w//8*8].reshape(h//8, 8, w//8, 8, 3).mean((1,3))


def image_match(ref, candidate):
    if ref.shape != candidate.shape:
        return {"pass": False, "reason": "image extent changed"}
    errors = np.abs(tiles(ref) - tiles(candidate))
    tail = errors.max(2)
    row = {"rgb_mean_abs":float(errors.mean()), "tile_peak_channel_p95":float(np.quantile(tail,.95)),
           "tiles_over_0p10_fraction":float(np.mean(tail>.1))}
    row["pass"] = (row["rgb_mean_abs"] <= .014 and row["tile_peak_channel_p95"] <= .055
                   and row["tiles_over_0p10_fraction"] <= .012)
    return row


def budget(baseline, observations):
    assert len(baseline)==3 and len(observations)==3
    base=int(statistics.median(baseline))
    return {"baseline_median_bytes":base,"observed_bytes":observations,
            "worst_delta_bytes":max(observations)-base,"gate_bytes":BUDGET,
            "pass":max(observations)-base<=BUDGET}


def self_test():
    rng=np.random.default_rng(31)
    im=np.full((256,400,3),210,np.int16)
    im[70:195,35:305]=[90,44,28]
    near=np.clip(im+rng.integers(-4,5,size=im.shape),0,255)
    assert image_match(im,im)["pass"] and image_match(im,near)["pass"]
    assert not image_match(im,np.roll(im,35,axis=0))["pass"]
    assert not image_match(im,im[1:])["pass"]
    assert budget([600,610,620],[BUDGET+610]*3)["pass"]
    assert not budget([600,610,620],[BUDGET+610,BUDGET+611,BUDGET+610])["pass"]
    print("PASS 6/6: same, stochastic control, displaced pose, extent, budget equality, over-budget.")


def live(spp):
    if os.name!="nt": raise RuntimeError("Windows Studio required")
    exe=ROOT/"x64/Release/RayTrophiStudio.exe"
    inp=CAP/"sin1b"; scenes={k:inp/f"horse_sin1b_{k}.rtp" for k in ("head","gallop")}
    for path in (exe,*scenes.values()):
        if not path.is_file(): raise FileNotFoundError(path)
    check=subprocess.run(["powershell","-NoProfile","-Command",
        "if(Get-Process RayTrophiStudio,RayTrophiPlayer -ErrorAction SilentlyContinue){exit 1};exit 0"],
        capture_output=True)
    if check.returncode: raise RuntimeError("Close Studio/Player first; no existing session was touched.")
    os.environ["RAYTROPHI_IPC_INSTANCE"]="sin1clife"+str(os.getpid())
    from rt_ipc import RtIpc
    from rt_cinematic_character_ipc import read_asset,DEFAULT,sample_frame
    asset=read_asset(DEFAULT.read_bytes())
    dst=CAP/"sin1c"/("live_project_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    dst.mkdir(exist_ok=False,parents=True)
    startup=subprocess.STARTUPINFO(); startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow=subprocess.SW_HIDE
    proc=subprocess.Popen([str(exe)],cwd=exe.parent,env=os.environ.copy(),startupinfo=startup)
    report={"exe":str(exe),"pid":proc.pid,"spp":spp,"scenes":{k:str(v)for k,v in scenes.items()},
            "render_before_cpu_samples":True,"positions":"CPU anatomy diagnostic, not GPU readback",
            "budget_policy":"pass only if every one of 3 settled readings is within 500 decimal MB of an empty render then project.new",
            "pass":False}
    ipc=None
    try:
        start=time.monotonic()
        while proc.poll() is None and time.monotonic()-start<120:
            try: ipc=RtIpc(); break
            except Exception: time.sleep(.5)
        if ipc is None: raise RuntimeError("No private IPC connection")
        call=ipc.call
        def mem(label):
            rows=[]
            for _ in range(3):
                time.sleep(1)
                m=call("perf.get_gpu_memory")
                if m.get("vram_measured") is not True or m["vram_usage_bytes"]<=0:
                    raise RuntimeError("process memory unavailable")
                rows.append(m)
            report[label]=rows
            return [r["vram_usage_bytes"]for r in rows]
        # This process belongs to the test. No external editor session is connected.
        call("project.new");time.sleep(2)
        if call("rig.list_characters"): raise RuntimeError("new project not empty")
        # Baseline is an engine that has already rendered once with NO character:
        # pipelines and CUDA stay resident by design (1.23 GB on 2026-12-30), so an
        # untouched process would charge them to the horse.
        report["untouched_process"]=mem("untouched")
        call("render.start",output_path=str(dst/"empty.png"),spp=16)
        t=time.monotonic()
        while call("render.status")["state"]!="completed":
            if time.monotonic()-t>120: raise RuntimeError("empty render timed out")
            time.sleep(.5)
        call("project.new");time.sleep(2)
        base=mem("empty_render_then_new")
        images={}; geom={}
        def frame(kind,label,open_project=True):
            if open_project:
                call("project.open",path=str(scenes[kind]));call("timeline.pause")
                if kind=="gallop":
                    call("rig.set_mode",mode="scene");call("rig.set_mode",mode="pose",character=ACTOR)
                    call("rig.select_pose_clip",character=ACTOR,clip="Sin1Gallop")
                    call("rig.set_mode",mode="scene");call("rig.set_pose_view",character=ACTOR,mode="animated")
                    call("timeline.set_frame",frame=15)
            # No CPU readback / pose refresh / visibility toggle before first render.
            path=dst/(label+".png")
            t=time.monotonic();call("render.start",output_path=str(path),spp=spp)
            while True:
                z=call("render.status")
                if z["state"]=="completed":break
                if z["state"] in ("failed","error","cancelled") or time.monotonic()-t>480: raise RuntimeError(z)
                time.sleep(.5)
            if z["current_samples"]!=spp:raise RuntimeError("unexpected spp: "+str(z))
            with Image.open(path) as im: images[label]=np.array(im.convert("RGB"))
            met=sample_frame(ipc,ACTOR,asset,label)
            d=call("rig.anatomy.get",character=ACTOR,samples=True)
            skin=next(x for x in d["meshes"] if x["part"]=="skin")
            geom[label]=np.asarray(skin["sample_world_positions"],float)
            row={"seconds":round(time.monotonic()-t,3),"source":d["pose_source"],"geometry":met,
                 "size":list(images[label].shape[1::-1]),"png":str(path),"memory":call("perf.get_gpu_memory")}
            row["pass"]=bool(met["pass"] and d["cpu_samples_fresh"] and
                             (d["pose_source"] in ("rest_view","bind") if kind=="head" else
                              d["pose_source"]=="authored_clip" and int(d["timeline_frame"])==15))
            report[label]=row
        frame("head","fresh_head")
        frame("head","repeat_head",False)
        frame("gallop","gallop_15")
        frame("head","head_after_gallop")
        call("project.new")
        report["new_gate_1"]=budget(base,mem("after_head_new"))
        frame("head","head_after_new")
        call("project.new")
        report["new_gate_2"]=budget(base,mem("after_second_new"))
        labels=["repeat_head","head_after_gallop","head_after_new"]
        report["images"]={k:image_match(images["fresh_head"],images[k])for k in labels}
        report["skin_sample_drift_mm"]={k:float(np.max(np.linalg.norm(geom[k]-geom["fresh_head"],axis=1))*1000.)for k in labels}
        report["pass"]=(all(report[k]["pass"]for k in ["fresh_head","gallop_15",*labels,"new_gate_1","new_gate_2"])
                        and all(v["pass"]for v in report["images"].values())
                        and max(report["skin_sample_drift_mm"].values())<=.5)
    except Exception as error:
        report["error"]=repr(error)
    finally:
        if ipc is not None: ipc.close()
        if proc.poll() is None:
            # Ask only the owned process to close; never kill user sessions.
            subprocess.run(["powershell","-NoProfile","-Command",
                            f"(Get-Process -Id {proc.pid} -ErrorAction Stop).CloseMainWindow() | Out-Null"],
                           capture_output=True)
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:report["normal_close_pending_pid"]=proc.pid
        (dst/"result.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("PASS" if report["pass"] else "FAIL",dst/"result.json")
    return bool(report["pass"])


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--live",action="store_true");arg.add_argument("--confirm-empty-scene",action="store_true")
    arg.add_argument("--self-test",action="store_true");arg.add_argument("--spp",type=int,default=32)
    a=arg.parse_args()
    if a.live:
        if not a.confirm_empty_scene or a.spp<16:arg.error("live requires --confirm-empty-scene and at least 16 spp")
        sys.exit(0 if live(a.spp) else 1)
    self_test()

