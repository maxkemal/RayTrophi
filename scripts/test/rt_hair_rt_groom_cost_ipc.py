#!/usr/bin/env python3
"""RT7 individual grooming cost diagnostics, no retained output images."""
import argparse,json,os,statistics,time,re
from pathlib import Path
from rt_ipc import RtIpc,RtIpcError
from rt_hiz2_hair_deferred_ipc import pose,render,digest,NAMES
p=argparse.ArgumentParser();p.add_argument("scene",type=Path);p.add_argument("--output",type=Path,required=True);p.add_argument("--spp",type=int,default=24);p.add_argument("--switch",type=Path,required=True);p.add_argument("--log",type=Path,required=True);p.add_argument("--quality-only",action="store_true");p.add_argument("--fresh-disposable-instance",action="store_true");a=p.parse_args()
assert a.fresh_disposable_instance and os.environ.get("RAYTROPHI_IPC_INSTANCE") and a.scene.is_file()
assert a.switch.resolve()==Path(os.environ["RAYTROPHI_HAIR_RT_MICRO_SWITCH"]).resolve()
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);report=D/"report.json";assert not report.exists()
r=RtIpc();out={"runs":{}}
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
    expected=sum({"Sin1Mane":48176640,"Sin1Forelock":8225280,"Sin1Tail":32901120}.get(n,0) for n in names) if enabled else 0
    if check and names:assert row["micro_bytes"]==expected,(label,row["micro_bytes"],expected)
    row["visible"]=list(names)
    row["settings"]={n:{"bounces":g["cinematic_bounces"],"shadow":g["material_params"]["selfShadow"]} for n in NAMES for g in [c("hair.get",name=n)]}
    out["runs"][label]=row;save();print(label,row["mean_gpu_ms"],"micro bytes",row["micro_bytes"],flush=True)
    # The PNG is a temporary generated test artifact, verified by render().
    (D/(label+".png")).unlink()
try:
    a.switch.write_text("0",encoding="ascii")
    c("project.open",path=str(a.scene.resolve()));c("viewport.set_shading",mode="material");pose(c,15);c("viewport.capture",enabled=False);c("viewport.set_shading",mode="rendered");c("render.set_denoiser",render_enabled=False)
    original={n:c("hair.get",name=n) for n in NAMES};out["counts"]={n:[g["guide_count"],g["child_count"]] for n,g in original.items()}
    assert all(g["cinematic_bounces"]==3 and g["material_params"]["selfShadow"]==1 for g in original.values())
    out["lights"]=c("lights.list");still("warm",2,0,NAMES,False);out["pipeline"]=c("render.rt_pipeline_status");save()
    still("bare_A",8,0,())
    for group,names in [("mane",NAMES[1:2]),("forelock",NAMES[2:3]),("tail",NAMES[3:4]),("coat",NAMES[:1]),("full",NAMES)]:
        still(group+"_A",a.spp,0,names);still(group+"_micro",a.spp,1,names)
    still("mane_micro_repeat",a.spp,1,NAMES[1:2])
    # Optical switches are diagnoses only; restore immediately after each.
    n=NAMES[1]
    c("hair.update",name=n,material_params={"selfShadow":0.0});still("mane_micro_binary",a.spp,1,(n,));c("hair.update",name=n,material_params={"selfShadow":1.0})
    for L in out["lights"]:
        if L["cast_shadows"]:c("lights.set_cast_shadows",index=L["index"],cast_shadows=False)
    still("mane_micro_no_shadows",a.spp,1,(n,))
    for L in out["lights"]:
        if L["cast_shadows"]:c("lights.set_cast_shadows",index=L["index"],cast_shadows=True)
    c("hair.update",name=n,cinematic_bounces=1);still("mane_micro_one_bounce",a.spp,1,(n,));c("hair.update",name=n,cinematic_bounces=3)
    still("mane_micro_restored",a.spp,1,(n,));still("bare_B",8,1,())
    # Hidden simulation states need not match across different visibility cases.
    pairs=["mane","forelock","tail","coat","full"]
    out["matched_pairs"]={n:out["runs"][n+"_A"]["guide_before"]==out["runs"][n+"_micro"]["guide_before"] for n in pairs}
    out["matched_mane_diagnostics"]=all(v["guide_before"]["Sin1Mane"]==out["runs"]["mane_micro"]["guide_before"]["Sin1Mane"] for k,v in out["runs"].items() if k.startswith("mane_micro"))
    assert all(out["matched_pairs"].values()) and out["matched_mane_diagnostics"]
    out["restored"]=all(c("hair.get",name=n)["material_params"]==g["material_params"] and c("hair.get",name=n)["cinematic_bounces"]==g["cinematic_bounces"] for n,g in original.items()) and c("lights.list")==out["lights"]
    assert out["restored"];save()
except Exception as e:out["error"]=repr(e);save();raise
finally:
    try:c("render.set_gpu_timing",enabled=False);c("timeline.pause");c("project.new")
    finally:a.switch.write_text("0",encoding="ascii");r.close()
