#!/usr/bin/env python3
"""RT root-cache lifecycle: disposable named instance, no saving."""
import argparse,json,os,time
from pathlib import Path
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import pose,render,digest,NAMES
p=argparse.ArgumentParser()
p.add_argument("scene",type=Path);p.add_argument("--output",type=Path,required=True)
p.add_argument("--fresh-disposable-instance",action="store_true");a=p.parse_args()
assert a.fresh_disposable_instance and os.environ.get("RAYTROPHI_IPC_INSTANCE") and a.scene.is_file()
out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
r=RtIpc();c=r.call;coat=NAMES[0];rows=[]
def show_coat():
    for g in c("hair.list"):
        if g["name"] in NAMES and g["visible"]!=(g["name"]==coat):
            c("hair.update",name=g["name"],visible=g["name"]==coat)
def still(label):
    before=digest(c)[coat];image=render(c,out/(label+".png"),2);after=digest(c)[coat]
    assert before==after and image["frame"]==15
    row={"label":label,"guide":before,"render":image}
    rows.append(row);print(label,before["sha256"],flush=True)
def load():
    c("project.open",path=str(a.scene.resolve()))
    pose(c,15);c("viewport.capture",enabled=False);c("viewport.set_shading",mode="rendered")
    c("render.set_denoiser",render_enabled=False);show_coat()
try:
    for cycle in range(2):
        load();original=c("hair.get",name=coat)
        assert original["cinematic_bounces"]==3 and original["material_params"]["selfShadow"]==1
        still(f"open_{cycle}")
        c("timeline.set_frame",frame=30);c("timeline.set_frame",frame=15);still(f"seek_{cycle}")
        c("project.new");assert not c("hair.list")
    assert rows[0]["guide"]==rows[2]["guide"],"reopen bind guide identity"
    assert rows[0]["guide"]==rows[1]["guide"]==rows[3]["guide"],"seek coat identity"
    (out/"report.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
finally:
    try:c("timeline.pause");c("project.new")
    finally:r.close()
