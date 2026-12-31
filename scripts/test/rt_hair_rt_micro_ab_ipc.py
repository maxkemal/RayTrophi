#!/usr/bin/env python3
"""RT6 same-device micro bounds A/B/A, one segment stream, unchanged optics."""
import argparse,json,os,statistics,time,re
from pathlib import Path
from rt_ipc import RtIpc,RtIpcError
from rt_hiz2_hair_deferred_ipc import pose,render,digest,NAMES
p=argparse.ArgumentParser();p.add_argument("scene",type=Path);p.add_argument("--output",type=Path,required=True);p.add_argument("--spp",type=int,default=24);p.add_argument("--switch",type=Path,required=True);p.add_argument("--log",type=Path,required=True);p.add_argument("--quality-only",action="store_true");p.add_argument("--fresh-disposable-instance",action="store_true");a=p.parse_args()
assert a.fresh_disposable_instance and os.environ.get("RAYTROPHI_IPC_INSTANCE") and a.scene.is_file()
assert a.switch.resolve()==Path(os.environ["RAYTROPHI_HAIR_RT_MICRO_SWITCH"]).resolve()
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);report=D/"report.json";assert not report.exists()
r=RtIpc();out={"runs":{},"play":{}}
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
def active_bytes():
    t=a.log.read_text(encoding="utf8",errors="replace")
    v=re.findall(r"micro AABB bytes=(\d+)",t);return int(v[-1]) if v else None
def switch(value,names):
    a.switch.write_text(str(value),encoding="ascii");show(names)
    if names:
        n=names[-1];c("hair.update",name=n,visible=False);c("hair.update",name=n,visible=True)
def still(label,spp,enabled,names,check=True):
    switch(enabled,names)
    before=digest(c);arm()
    try:row=render(c,D/(label+".png"),spp);timing=c("render.gpu_timing_stats")
    finally:c("render.set_gpu_timing",enabled=False)
    samples=timing.get("samples",[]);runs=[samples[i:i+spp] for i in range(len(samples)-spp+1) if [x["sample_index"] for x in samples[i:i+spp]]==list(range(spp))]
    trace=[x["gpu_ms"] for x in runs[-1]] if runs else []
    if a.quality_only and not trace:
        # A 64-record ring retains the first 63 dispatches on this driver.
        # The image itself is verified at the requested spp by render().
        streaks=[]
        for sample in samples:
            if not streaks or sample["sample_index"]!=streaks[-1][-1]["sample_index"]+1:streaks.append([])
            streaks[-1].append(sample)
        trace=[x["gpu_ms"] for x in max(streaks,key=len,default=[])]
        assert len(trace)>=8,(label,len(samples))
    assert (a.quality_only or len(trace)==spp) and trace and min(trace)>0 and row["frame"]==15
    row["mean_gpu_ms"]=statistics.mean(trace);row["median_gpu_ms"]=statistics.median(trace);row["sample_gpu_ms"]=trace
    row["guide_before"]=before;row["guide_after"]=digest(c);assert row["guide_before"]==row["guide_after"]
    row["spp"]=spp;row["micro_bytes"]=active_bytes() if names else 0
    if check and names:assert row["micro_bytes"]==(89303040 if enabled and any(n in NAMES[1:] for n in names) else 0),(label,row["micro_bytes"])
    out["runs"][label]=row;save();print(label,row["mean_gpu_ms"],"micro bytes",row["micro_bytes"],flush=True)
def play(label,enabled):
    switch(enabled,NAMES);c("timeline.pause");c("timeline.set_frame",frame=0);c("timeline.play");time.sleep(.8);c("perf.reset");arm()
    try:
        start=c("timeline.transport");t=time.monotonic();time.sleep(5);end=c("timeline.transport");elapsed=time.monotonic()-t;profile=c("perf.list");timing=c("render.gpu_timing_stats")
    finally:c("timeline.pause");c("render.set_gpu_timing",enabled=False)
    out["play"][label]={"start":start,"end":end,"seconds":elapsed,"pose_per_s":(end["frame"]-start["frame"])/elapsed,"perf":profile,"trace":timing,"vram":c("perf.get_gpu_memory"),"micro_bytes":active_bytes()};save();print(label,out["play"][label]["pose_per_s"],flush=True)
try:
    a.switch.write_text("0",encoding="ascii")
    c("project.open",path=str(a.scene.resolve()));c("viewport.set_shading",mode="material");pose(c,15);c("viewport.capture",enabled=False);c("viewport.set_shading",mode="rendered");c("render.set_denoiser",render_enabled=False)
    original={n:c("hair.get",name=n) for n in NAMES};out["counts"]={n:[g["guide_count"],g["child_count"]] for n,g in original.items()}
    assert all(g["cinematic_bounces"]==3 and g["material_params"]["selfShadow"]==1 for g in original.values())
    out["lights"]=c("lights.list");still("warm",2,0,NAMES,False);out["pipeline"]=c("render.rt_pipeline_status");save()
    groups=[("long",NAMES[1:],a.spp),("full",NAMES,a.spp)]
    if not a.quality_only:groups += [("coat",NAMES[:1],8),("bare",(),8)]
    sequence=[("A",0),("B",1),("B2",1),("A2",0)] if a.quality_only else [("A",0),("B",1),("A2",0)]
    for group,names,num in groups:
        for label,enabled in sequence:still(group+"_"+label,num,enabled,names)
    guides=out["runs"]["full_A"]["guide_before"]
    out["matched_guides"]=all(v["guide_before"]==guides for k,v in out["runs"].items() if k!="warm")
    assert out["matched_guides"],"guide mismatch"
    if not a.quality_only:
        for label,value in [("full_A",0),("full_B",1),("full_A2",0)]:play(label,value)
    out["restored"]=all(c("hair.get",name=n)["material_params"]==g["material_params"] and c("hair.get",name=n)["cinematic_bounces"]==g["cinematic_bounces"] for n,g in original.items()) and c("lights.list")==out["lights"]
    assert out["restored"];save()
except Exception as e:out["error"]=repr(e);save();raise
finally:
    try:c("render.set_gpu_timing",enabled=False);c("timeline.pause");c("project.new")
    finally:a.switch.write_text("0",encoding="ascii");r.close()
