#!/usr/bin/env python3
"""Actual fixed-fixture image/geometry/low-cost RayFusion gates, not full RT parity."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument("folder",type=Path);p.add_argument("--final",default="candidate_v2");a=p.parse_args()
D=a.folder
def img(folder,stem):return np.asarray(Image.open(D/folder/stem).convert("RGB"),dtype=np.float32)/255
def report(folder):return json.loads((D/folder/"report.json").read_text(encoding="utf-8-sig"))
def proc(folder):return json.loads((D/folder/"process.json").read_text(encoding="utf-8-sig"))
def luma(x):return x@[.2126,.7152,.0722]
def metrics(im,ref,mask):
    x=im[mask];return {"pixel_count":int(mask.sum()),"mean_luma":float(luma(x).mean()),"white_fraction":float(np.mean(x.min(1)>.8)),"mae_rt":float(np.mean(np.abs(x-ref[mask])))}
B=img("baseline","head_long.jpg");BB=img("baseline","head_bare.jpg");RT=img("baseline","rt_long.png");RB=img("baseline","rt_bare.png")
F=img(a.final,"head_long.jpg");FB=img(a.final,"head_bare.jpg")
roi=(np.max(abs(B-BB),axis=2)>.26)&(B.min(2)>.78)&(np.max(abs(RT-RB),axis=2)>.10)
assert roi.sum()>10000
out={"long_roi":{k:metrics(v,RT,roi) for k,v in [("old",B),("new",F),("rt",RT),("low_exposure",img(a.final,"head_long_low.jpg")),("light_melanin",img(a.final,"melanin_light.jpg")),("dark_melanin",img(a.final,"melanin_dark.jpg")),("no_lights",img(a.final,"head_no_lights.jpg")),("restored_lights",img(a.final,"head_lights_restored.jpg")),("reopen",img(a.final,"head_reopen.jpg"))]}}
L=out["long_roi"];assert L["new"]["white_fraction"]<.02 and L["new"]["mae_rt"]<L["old"]["mae_rt"]*.25
assert L["light_melanin"]["mean_luma"]>L["dark_melanin"]["mean_luma"]*2
assert L["low_exposure"]["mean_luma"]<L["new"]["mean_luma"]*.75
assert L["no_lights"]["mean_luma"]<L["restored_lights"]["mean_luma"]*.5
out["bare_mae"]=float(np.mean(abs(BB-FB)));assert out["bare_mae"]<.02
full_old=img("baseline","head_full.jpg");full_new=img(a.final,"head_full.jpg");full_rt=img("baseline","rt_full.png");coat_old=img("baseline","head_coat.jpg")
y,x=np.indices(B.shape[:2]);coat=(x>600)&(x<900)&(y>400)&(y<570)&(np.max(abs(coat_old-BB),axis=2)>.04)
out["coat_roi"]={"old":metrics(full_old,full_rt,coat),"new":metrics(full_new,full_rt,coat)}
assert out["coat_roi"]["new"]["mae_rt"]<out["coat_roi"]["old"]["mae_rt"]
side=img("baseline","side_long.jpg");side_bare=img("baseline","side_bare.jpg");side_new=img("candidate_v2","side_long.jpg")
y,x=np.indices(side.shape[:2]);tail=(x>1070)&(x<1290)&(y>395)&(y<680)&(np.max(abs(side-side_bare),axis=2)>.25)&(side.min(2)>.78)
out["tail"]={"pixels":int(tail.sum()),"old_luma":float(luma(side[tail]).mean()),"new_luma":float(luma(side_new[tail]).mean())};assert out["tail"]["new_luma"]<out["tail"]["old_luma"]*.4
bo,cn=report("baseline"),report(a.final)
assert bo["head_counts"]==cn["head_counts"] and bo["head_digest"]==cn["head_digest"] and cn["material_edits_restored"]
for edit,work in cn["edit_work"].items():assert work.get("render.hair.raster_lines",0)==0 and work.get("render.hair.raster_gpu_pack",0)==0,edit
out["edit_work"]=cn["edit_work"];out["guide_hashes_equal"]=True
out["perf"]={}
for n in ["baseline_matched","candidate_matched"]:
    j=report(n);assert j["complete"] and j["side_counts"]==bo["side_counts"]
    out["perf"][n]={k:{"fps":v["fps"],"gpu_ms":v["raster_stages"]["frame_gpu_mean_ms"],"overlay_ms":next(s["gpu_mean_ms"] for s in v["raster_stages"]["stages"] if s["name"]=="overlay")} for k,v in j["perf"].items()}
o,n=out["perf"]["baseline_matched"],out["perf"]["candidate_matched"]
avg=lambda j,k:sum(j[a][k] for a in ["full_a","full_b"])/2
assert avg(n,"fps")>=.9*avg(o,"fps")
assert avg(n,"overlay_ms")-avg(o,"overlay_ms")<2.
for folder in ["baseline","candidate_v2","baseline_matched","candidate_matched",a.final]:
    z=proc(folder);assert z["app_exit"]==z["test_exit"]==0 and not z["forced"] and not any(z.get("crash_changed",{}).values()),folder
out["pass"]=True
(D/"metrics.json").write_text(json.dumps(out,indent=2),encoding="utf8")
print(json.dumps(out,indent=2))
