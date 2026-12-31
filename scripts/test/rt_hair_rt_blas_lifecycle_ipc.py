#!/usr/bin/env python3
"""Live split BLAS teardown/reopen and seek with original hair dynamics."""
import argparse,json,os
from pathlib import Path
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import pose,render,digest,NAMES
p=argparse.ArgumentParser();p.add_argument("scene",type=Path);p.add_argument("--output",type=Path,required=True);p.add_argument("--switch",type=Path,required=True);p.add_argument("--fresh-disposable-instance",action="store_true");a=p.parse_args()
assert a.fresh_disposable_instance and os.environ.get("RAYTROPHI_IPC_INSTANCE") and a.scene.is_file()
assert Path(os.environ["RAYTROPHI_HAIR_RT_SPLIT_BLAS_SWITCH"]).resolve()==a.switch.resolve()
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);rows=[];r=RtIpc();c=r.call
def still(label,frame):
    before=digest(c);row=render(c,D/(label+".png"),2);after=digest(c)
    assert before==after and row["frame"]==frame
    rows.append({"label":label,"guides":before,"render":row});print(label,before[NAMES[0]]["sha256"],flush=True)
try:
    a.switch.write_text("1",encoding="ascii")
    for cycle in range(2):
        c("project.open",path=str(a.scene.resolve()));pose(c,15)
        c("viewport.capture",enabled=False);c("viewport.set_shading",mode="rendered");c("render.set_denoiser",render_enabled=False)
        for g in c("hair.list"):
            if g["name"] in NAMES and not g["visible"]:c("hair.update",name=g["name"],visible=True)
        # First render installs the shader pipeline; next visibility publication
        # builds the tagged split even when a scene initially loaded before RT.
        render(c,D/(f"warm_{cycle}.png"),1)
        c("hair.update",name=NAMES[0],visible=False);c("hair.update",name=NAMES[0],visible=True)
        still(f"open_{cycle}",15)
        pose(c,30);still(f"seek30_{cycle}",30)
        pose(c,15);still(f"seek15_{cycle}",15)
        c("project.new");assert not c("hair.list")
    coat=NAMES[0];same=[x["guides"][coat] for x in rows if not x["label"].startswith("seek30")]
    assert all(x==same[0] for x in same),"coat bind across seek/reopen"
    (D/"report.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
finally:
    try:c("timeline.pause");c("project.new")
    finally:r.close()
