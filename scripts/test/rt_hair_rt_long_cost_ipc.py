#!/usr/bin/env python3
"""RT5 long fiber optical cost isolation, identical guide geometry, no scene save."""
import argparse,json,os,time,statistics
from pathlib import Path
from rt_ipc import RtIpc,RtIpcError
from rt_hiz2_hair_deferred_ipc import pose,render,digest,NAMES
p=argparse.ArgumentParser();p.add_argument("scene",type=Path);p.add_argument("--output",type=Path,required=True)
p.add_argument("--spp",type=int,default=8);p.add_argument("--fresh-disposable-instance",action="store_true");a=p.parse_args()
assert a.fresh_disposable_instance and os.environ.get("RAYTROPHI_IPC_INSTANCE") and a.scene.is_file()
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);path=D/"report.json";assert not path.exists();out={"runs":{}};r=RtIpc();coat=NAMES[0];long=NAMES[1:]
def c(method,**params):
    for attempt in range(3):
        try:return r.call(method,**params)
        except RtIpcError as e:
            if "request cancelled before execution" not in str(e) or attempt==2:raise
            time.sleep(1)
def save():path.write_text(json.dumps(out,indent=2),encoding="utf8")
def show(names):
    for g in c("hair.list"):
        if g["name"] in NAMES and g["visible"]!=(g["name"] in names):c("hair.update",name=g["name"],visible=g["name"] in names)
def set_hair(bounces=None,shadow=None):
    for n in long:
        if bounces is not None:c("hair.update",name=n,cinematic_bounces=bounces)
        if shadow is not None:c("hair.update",name=n,material_params={"selfShadow":shadow})
def arm():
    for i in range(20):
        c("render.gpu_timing_stats")
        ok,err=r.try_call("render.set_gpu_timing",enabled=True)
        if ok:return
        if "pending" not in str(err):raise RtIpcError(str(err))
        time.sleep(.25)
    raise RuntimeError("timing not ready")
def still(label,frame):
    before=digest(c);arm()
    try:row=render(c,D/(label+".png"),a.spp);timing=c("render.gpu_timing_stats")
    finally:c("render.set_gpu_timing",enabled=False)
    samples=timing.get("samples",[]);runs=[samples[i:i+a.spp] for i in range(len(samples)-a.spp+1) if [x["sample_index"] for x in samples[i:i+a.spp]]==list(range(a.spp))]
    trace=[x["gpu_ms"] for x in runs[-1]] if runs else []
    assert len(trace)==a.spp and min(trace)>0,(label,timing)
    assert row["frame"]==frame
    row["mean_gpu_ms"]=statistics.mean(trace);row["median_gpu_ms"]=statistics.median(trace);row["sample_gpu_ms"]=trace
    row["guides"]=before;assert before==digest(c),(label,"guide drift during still")
    row["settings"]={n:{"bounces":g["cinematic_bounces"],"shadow":g["material_params"]["selfShadow"],"visible":g["visible"]} for n in NAMES for g in [c("hair.get",name=n)]}
    out["runs"][label]=row;save();print(label,row["mean_gpu_ms"],flush=True)
try:
    c("project.open",path=str(a.scene.resolve()));pose(c,15);c("viewport.capture",enabled=False);c("viewport.set_shading",mode="rendered");c("render.set_denoiser",render_enabled=False)
    original={n:c("hair.get",name=n) for n in NAMES};out["counts"]={n:[g["guide_count"],g["child_count"]] for n,g in original.items()}
    assert all(g["cinematic_bounces"]==3 and g["material_params"]["selfShadow"]==1 for g in original.values())
    lights=c("lights.list");out["lights"]=lights
    show(long);still("long_3_deep_A",15);out["pipeline"]=c("render.rt_pipeline_status");save()
    set_hair(bounces=1);still("long_1_deep",15)
    set_hair(bounces=2);still("long_2_deep",15)
    set_hair(bounces=3,shadow=0.0);still("long_3_binary_shadow",15)
    set_hair(bounces=1);still("long_1_binary_shadow",15)
    set_hair(bounces=3,shadow=1.0)
    for L in lights:
        if L["cast_shadows"]:c("lights.set_cast_shadows",index=L["index"],cast_shadows=False)
    still("long_3_no_light_shadows",15)
    for L in lights:
        if L["cast_shadows"]:c("lights.set_cast_shadows",index=L["index"],cast_shadows=True)
    set_hair(bounces=0);still("long_legacy_diagnostic",15)
    set_hair(bounces=3);still("long_3_deep_B",15)
    ref=out["runs"]["long_3_deep_A"]["guides"]
    out["matched_all_long"]=all(row["guides"]==ref for label,row in out["runs"].items() if label.startswith("long_"))
    show([]);still("bare",15)
    show([coat]);still("coat_3_deep",15)
    show(NAMES);still("full_3_deep",15)
    out["restored"]=all(c("hair.get",name=n)["material_params"]==g["material_params"] and c("hair.get",name=n)["cinematic_bounces"]==g["cinematic_bounces"] for n,g in original.items()) and c("lights.list")==lights
    assert out["restored"];save()
except Exception as e:out["error"]=repr(e);save();raise
finally:
    try:c("render.set_gpu_timing",enabled=False);c("timeline.pause");c("project.new")
    finally:r.close()
