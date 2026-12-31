#!/usr/bin/env python3
"""Bounded same-scene RayFusion hair visual/performance comparison.
Only a named disposable Studio; never saves the source scenes. Images are temporary.
"""
import argparse,base64,json,os,time
from pathlib import Path
from PIL import Image
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import NAMES,ACTOR,pose,digest,render
from rt_hiz3_full_fur_ipc import measure
from rt_hair_parity_audit_ipc import set_mode, sample

p=argparse.ArgumentParser()
p.add_argument("gallop",type=Path);p.add_argument("head",type=Path)
p.add_argument("--output",type=Path,required=True);p.add_argument("--baseline",action="store_true")
p.add_argument("--final-smoke",action="store_true");p.add_argument("--perf-only",action="store_true");p.add_argument("--spp",type=int,default=16);p.add_argument("--seconds",type=float,default=3)
p.add_argument("--fresh-disposable-instance",action="store_true",required=True)
a=p.parse_args();assert os.getenv("RAYTROPHI_IPC_INSTANCE") and a.head.is_file() and a.gallop.is_file()
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);report=D/"report.json";assert not report.exists()
r=RtIpc();c=r.call;out={"images":{},"perf":{}}
def save():report.write_text(json.dumps(out,indent=2),encoding="utf8")
def show(names):
    for g in c("hair.list"):
        if g["name"] in NAMES and g["visible"]!=(g["name"] in names):
            c("hair.update",name=g["name"],visible=g["name"] in names)
def counts():
    return {g["name"]:[g["guide_count"],g["child_count"]] for g in c("hair.list")}
def shot(label,exposure=1):
    c("viewport.capture",enabled=False)
    out["images"][label]=sample(c,D,label,exposure)
    out["images"][label]["counts"]=counts()
    save();print(label,flush=True)
def optics():
    c("post.configure_exposure",settings={"mode":"manual","ev":0.0,"locked":False})
    c("render.set_denoiser",render_enabled=False)
try:
    if a.perf_only:
        c("project.open",path=str(a.gallop.resolve()));pose(c,15);optics();set_mode(c,"fast_raster")
        out["side_counts"]=counts()
        c("viewport.capture",enabled=False)
        for label,visibility in [("full_a",NAMES),("long",NAMES[1:]),("bare",()),("full_b",NAMES)]:
            show(visibility);row=measure(c,False,a.seconds);row["counts"]=counts();out["perf"][label]=row
            assert row["counts"]==out["side_counts"];save();print(label,round(row["fps"],2),"fps",flush=True)
        out["complete"]=True;save();raise SystemExit(0)
    c("project.open",path=str(a.head.resolve()));c("timeline.pause");optics()
    set_mode(c,"fast_raster");out["head_counts"]=counts()
    out["head_grooms"]={n:c("hair.get",name=n)["material_params"] for n in NAMES}
    out["head_digest"]=digest(c);out["head_lights"]=c("lights.list");out["head_world"]=c("world.get");save()
    show(NAMES);shot("head_full")
    show(NAMES[1:]);shot("head_long");shot("head_long_low",.25)
    show(());shot("head_bare")
    show(NAMES[:1]);shot("head_coat")
    if a.baseline:
        c("viewport.capture",enabled=False);set_mode(c,"full_vulkan_rt","rendered")
        show(NAMES[1:]);c("post.set_exposure",exposure=1)
        out["images"]["rt_long"]=render(c,D/"rt_long.png",a.spp)
        show(());out["images"]["rt_bare"]=render(c,D/"rt_bare.png",a.spp)
        show(NAMES);out["images"]["rt_full"]=render(c,D/"rt_full.png",a.spp);save()
    else:
        # Edits are on disposable in-memory grooms, no changes to the fixture.
        set_mode(c,"fast_raster");show(NAMES[1:3]);before=digest(c)
        n=NAMES[1];original=out["head_grooms"][n];out["edit_work"]={}
        for label,patch in [
          ("melanin_light",{"colorMode":1,"melanin":0.0,"melaninRedness":0.0,"randomHue":0.0,"randomValue":0.0}),
          ("melanin_dark",{"colorMode":1,"melanin":0.9,"melaninRedness":0.1,"randomHue":0.0,"randomValue":0.0}),
          ("coat_colored",{"coat":1.0,"coatTint":[0.2,0.7,1.0],"roughness":0.35}),
          ("emissive",{"emission":[0.1,0.01,0.01],"emissionStrength":3.0}),
        ]:
            c("perf.reset");c("hair.update",name=n,material_params=patch);shot(label)
            counters={x["name"]:x.get("count",0) for x in c("perf.list")}
            out["edit_work"][label]={k:v for k,v in counters.items() if k.startswith("render.hair.")}
            assert counters.get("render.hair.raster_gpu_pack",0)==0 and counters.get("render.hair.raster_lines",0)==0, out["edit_work"][label]
            c("hair.update",name=n,material_params=original)
        assert digest(c)==before,"material patch changed guide positions"
        assert c("hair.get",name=n)["material_params"]==original
        show(NAMES);shot("head_restore")
        for light in out["head_lights"]:c("lights.set_visible",index=light["index"],visible=False)
        shot("head_no_lights")
        for light in out["head_lights"]:c("lights.set_visible",index=light["index"],visible=True)
        shot("head_lights_restored")
        set_mode(c,"hybrid_rayfusion_rt");shot("head_hybrid")
        out["material_edits_restored"]=True;save()
        if a.final_smoke:
            c("viewport.capture",enabled=False);set_mode(c,"full_vulkan_rt","rendered");show(NAMES[1:])
            out["images"]["rt_switch_long"]=render(c,D/"rt_switch_long.png",8);save()
            show(NAMES);set_mode(c,"fast_raster");shot("head_after_rt")
            c("viewport.capture",enabled=False);c("project.new")
            c("project.open",path=str(a.head.resolve()));c("timeline.pause");optics();set_mode(c,"fast_raster");show(NAMES);shot("head_reopen")
            assert counts()==out["head_counts"];c("project.new");out["complete"]=True;save();raise SystemExit(0)
    c("viewport.capture",enabled=False)
    c("project.open",path=str(a.gallop.resolve()));pose(c,15);optics();set_mode(c,"fast_raster")
    out["side_counts"]=counts();show(NAMES);shot("side_full")
    show(NAMES[1:]);shot("side_long");show(());shot("side_bare")
    c("viewport.capture",enabled=False)
    for label,visibility in [("full_a",NAMES),("long",NAMES[1:]),("bare",()),("full_b",NAMES)]:
        show(visibility);row=measure(c,False,a.seconds);row["counts"]=counts();out["perf"][label]=row
        assert row["counts"]==out["side_counts"];save()
        print(label,round(row["fps"],2),"fps",flush=True)
    c("timeline.pause");c("project.new")
    if not a.baseline:
        c("project.open",path=str(a.head.resolve()));c("timeline.pause");optics();set_mode(c,"fast_raster")
        show(NAMES);shot("head_reopen");assert counts()==out["head_counts"]
        c("project.new")
    out["complete"]=True;save()
except Exception as e:
    out["error"]=repr(e);save();raise
finally:
    try:c("timeline.pause");c("viewport.capture",enabled=False);c("project.new")
    finally:r.close()
