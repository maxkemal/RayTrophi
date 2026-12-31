#!/usr/bin/env python3
"""Same-device combined/split/combined A/B, disposable scene only."""
import argparse,json,os,time,statistics
from pathlib import Path
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import pose,render,digest,perf,NAMES
p=argparse.ArgumentParser();p.add_argument("scene",type=Path);p.add_argument("--output",type=Path,required=True)
p.add_argument("--switch",type=Path,required=True);p.add_argument("--spp",type=int,default=8)
p.add_argument("--fresh-disposable-instance",action="store_true");a=p.parse_args()
assert a.fresh_disposable_instance and os.environ.get("RAYTROPHI_IPC_INSTANCE") and a.scene.is_file()
assert Path(os.environ["RAYTROPHI_HAIR_RT_SPLIT_BLAS_SWITCH"]).resolve()==a.switch.resolve()
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);report=D/"report.json";assert not report.exists()
out={"stills":{},"play":{}};r=RtIpc();c=r.call;coat=NAMES[0]
def save():report.write_text(json.dumps(out,indent=2),encoding="utf8")
def show(names):
    now={g["name"]:g["visible"] for g in c("hair.list")}
    for n in NAMES:
        if now[n]!=(n in names):c("hair.update",name=n,visible=n in names)
def switch(value):
    a.switch.write_text(str(value),encoding="ascii")
    # Geometry visibility publication changes the partition, not any guide or BSDF.
    c("hair.update",name=coat,visible=False);c("hair.update",name=coat,visible=True)
def still(label):
    before=digest(c);c("render.set_gpu_timing",enabled=True)
    try:row=render(c,D/(label+".png"),a.spp);timing=c("render.gpu_timing_stats")
    finally:c("render.set_gpu_timing",enabled=False)
    samples=timing.get("samples",[]);runs=[samples[i:i+a.spp] for i in range(len(samples)-a.spp+1) if [x["sample_index"] for x in samples[i:i+a.spp]]==list(range(a.spp))]
    trace=[x["gpu_ms"] for x in runs[-1]] if runs else []
    row["mean_gpu_ms"]=statistics.mean(trace) if trace else None;row["sample_gpu_ms"]=trace
    row["digest_before"]=before;row["digest_after"]=digest(c);assert row["frame"]==15
    row["stable"]=before==row["digest_after"];out["stills"][label]=row;save()
    print(label,row["mean_gpu_ms"],"stable",row["stable"],flush=True)
def play(label,enabled,names):
    show(names);a.switch.write_text(str(enabled),encoding="ascii")
    c("timeline.pause");c("timeline.set_frame",frame=0);c("timeline.play");time.sleep(.8)
    c("perf.reset");c("render.set_gpu_timing",enabled=True)
    try:
        start=c("timeline.transport");t=time.monotonic();time.sleep(5);end=c("timeline.transport");elapsed=time.monotonic()-t;profile=perf(c);timing=c("render.gpu_timing_stats")
    finally:c("timeline.pause");c("render.set_gpu_timing",enabled=False)
    out["play"][label]={"start":start,"end":end,"seconds":elapsed,"pose_per_s":(end["frame"]-start["frame"])/elapsed,"perf":profile,"trace":timing,"vram":c("perf.get_gpu_memory")}
    save();print(label,out["play"][label]["pose_per_s"],flush=True)
try:
    a.switch.write_text("0",encoding="ascii")
    c("project.open",path=str(a.scene.resolve()));pose(c,15);c("viewport.capture",enabled=False)
    c("viewport.set_shading",mode="rendered");c("render.set_denoiser",render_enabled=False)
    show(NAMES)
    original={n:c("hair.get",name=n) for n in NAMES}
    out["counts"]={n:[g["guide_count"],g["child_count"]] for n,g in original.items()}
    assert out["counts"][coat]==[25000,975000]
    for n,g in original.items():assert g["cinematic_bounces"]==3 and g["material_params"]["selfShadow"]==1
    still("combined_A")
    switch(1);still("split_B")
    switch(0);still("combined_A2")
    ref=out["stills"]["combined_A"]["digest_before"]
    out["matched_guide_geometry"]=all(x["digest_before"]==ref and x["stable"] for x in out["stills"].values());save()
    # Real dynamic playback, no dynamics toggles or density changes.
    play("full_combined",0,NAMES);play("full_split",1,NAMES)
    play("coat_only",1,NAMES[:1]);play("long_only",1,NAMES[1:])
    play("full_split_repeat",1,NAMES);play("full_combined_repeat",0,NAMES)
    out["restored_materials"]=all(c("hair.get",name=n)["material_params"]==g["material_params"] and c("hair.get",name=n)["cinematic_bounces"]==g["cinematic_bounces"] for n,g in original.items())
    assert out["restored_materials"];out["pipeline"]=c("render.rt_pipeline_status");save()
except Exception as e:out["error"]=repr(e);save();raise
finally:
    try:c("render.set_gpu_timing",enabled=False);c("timeline.pause");c("project.new")
    finally:r.close()
