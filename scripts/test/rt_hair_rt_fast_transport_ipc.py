#!/usr/bin/env python3
"""Same-device fast inverse CDF/zero-light A/B/A with no retained images."""
import argparse,json,os,statistics,shutil,hashlib,time
import numpy as np
from PIL import Image
from pathlib import Path
from rt_ipc import RtIpc,RtIpcError
from rt_hiz2_hair_deferred_ipc import pose,render,digest,NAMES
p=argparse.ArgumentParser();p.add_argument("scene",type=Path);p.add_argument("--output",type=Path,required=True);p.add_argument("--spp",type=int,default=24);p.add_argument("--baseline-spv",type=Path,required=True);p.add_argument("--candidate-spv",type=Path,required=True);p.add_argument("--isolated-shader-dir",type=Path,required=True);p.add_argument("--fresh-disposable-instance",action="store_true");a=p.parse_args()
assert a.fresh_disposable_instance and os.environ.get("RAYTROPHI_IPC_INSTANCE") and a.scene.is_file()
shader_dir=a.isolated_shader_dir.resolve();assert shader_dir.name=="shaders" and shader_dir.parent.name=="shader_runtime"
active=shader_dir/"hair_closesthit_micro.spv";assert active.is_file() and a.baseline_spv.is_file() and a.candidate_spv.is_file()
assert active.resolve()!=a.baseline_spv.resolve() and active.resolve()!=a.candidate_spv.resolve()
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);report=D/"report.json";assert not report.exists()
r=RtIpc();out={"runs":{},"variants":{}};pictures={}
def c(method,**kw):
    for attempt in range(3):
        try:return r.call(method,**kw)
        except RtIpcError as e:
            if "request cancelled before execution" not in str(e) or attempt==2:raise
            time.sleep(1)
def save():report.write_text(json.dumps(out,indent=2),encoding="utf8")
def show(names):
    for g in c("hair.list"):
        if g["name"] in NAMES and g["visible"]!=(g["name"] in names):c("hair.update",name=g["name"],visible=g["name"] in names)
def arm():
    for i in range(20):
        c("render.gpu_timing_stats");ok,err=r.try_call("render.set_gpu_timing",enabled=True)
        if ok:return
        if "pending" not in str(err):raise RtIpcError(str(err))
        time.sleep(.25)
    raise RuntimeError("timing pending")
def still(label,spp):
    before=digest(c);arm()
    try:row=render(c,D/(label+".png"),spp);timing=c("render.gpu_timing_stats")
    finally:c("render.set_gpu_timing",enabled=False)
    samples=timing.get("samples",[]);runs=[samples[i:i+spp] for i in range(len(samples)-spp+1) if [x["sample_index"] for x in samples[i:i+spp]]==list(range(spp))]
    trace=[x["gpu_ms"] for x in runs[-1]] if runs else []
    assert len(trace)==spp and min(trace)>0 and row["frame"]==15
    row["mean_gpu_ms"]=statistics.mean(trace);row["median_gpu_ms"]=statistics.median(trace);row["sample_gpu_ms"]=trace
    row["guide_before"]=before;row["guide_after"]=digest(c);assert row["guide_before"]==row["guide_after"]
    row["spp"]=spp;out["runs"][label]=row
    image=D/(label+".png")
    with Image.open(image) as im:pictures[label]=np.array(im.convert("RGB"),dtype=np.uint8)
    image.unlink();save();print(label,row["mean_gpu_ms"],flush=True)
def variant(label,spv):
    c("project.new");shutil.copyfile(spv,active)
    Path(os.environ["RAYTROPHI_HAIR_RT_MICRO_SWITCH"]).write_text("1",encoding="ascii")
    c("project.open",path=str(a.scene.resolve()));c("viewport.set_shading",mode="material");pose(c,15)
    for n in NAMES[1:]:c("hair.update",name=n,use_dynamics=False)
    pose(c,15);c("viewport.capture",enabled=False);c("viewport.set_shading",mode="rendered");c("render.set_denoiser",render_enabled=False)
    settings={n:{"guide_count":g["guide_count"],"child_count":g["child_count"],"bounces":g["cinematic_bounces"],"shadow":g["material_params"]["selfShadow"]} for n in NAMES for g in [c("hair.get",name=n)]}
    assert all(v["bounces"]==3 and v["shadow"]==1 for v in settings.values())
    lights=c("lights.list");assert all(x["cast_shadows"] for x in lights)
    out["variants"][label]={"settings":settings,"lights":lights,"spv_sha":hashlib.sha256(active.read_bytes()).hexdigest(),"initial_guides":digest(c)}
    show(NAMES[1:2]);still(label+"_mane",a.spp);out["variants"][label]["pipeline"]=c("render.rt_pipeline_status");save()
    for L in lights:
        if L["cast_shadows"]:c("lights.set_cast_shadows",index=L["index"],cast_shadows=False)
    still(label+"_mane_no_shadows",a.spp)
    for L in lights:
        if L["cast_shadows"]:c("lights.set_cast_shadows",index=L["index"],cast_shadows=True)
    show(NAMES);still(label+"_full",a.spp)
    assert c("lights.list")==lights
try:
    variant("reference",a.baseline_spv);variant("candidate",a.candidate_spv);variant("reference_repeat",a.baseline_spv)
    ref=out["variants"]["reference"];out["matched_guides"]=all(v["initial_guides"]==ref["initial_guides"] for v in out["variants"].values())
    out["matched_settings"]=all(v["settings"]==ref["settings"] and v["lights"]==ref["lights"] for v in out["variants"].values())
    assert out["matched_guides"] and out["matched_settings"]
    out["image_diffs"]={}
    for group in ("mane","mane_no_shadows","full"):
        for x,y in (("reference","reference_repeat"),("reference","candidate"),("reference_repeat","candidate")):
            d=pictures[x+"_"+group].astype(np.int16)-pictures[y+"_"+group].astype(np.int16)
            out["image_diffs"][group+"_"+x+"_"+y]={"mae":float(np.abs(d).mean()),"p95p99":[float(v) for v in np.percentile(np.abs(d),[95,99])],"rgb_bias":d.mean(axis=(0,1)).tolist()}
    save()
except Exception as e:out["error"]=repr(e);save();raise
finally:
    try:c("render.set_gpu_timing",enabled=False);c("timeline.pause");c("project.new")
    finally:shutil.copyfile(a.baseline_spv,active);r.close()
