#!/usr/bin/env python3
"""SAÇ-1 live gate. Run only against a paused disposable scene in the NEW Studio.
Does not launch Studio or save the project. Checks public undo and redo; leaves
the material restored (the history stack of this disposable scene is changed).
"""
import argparse
import hashlib
import json
import math
from rt_ipc import RtIpc

def run(name):
    ipc=RtIpc()
    def sample():
        state=ipc.call("hair.get",name=name,include_strands=True)
        geom={k:state[k] for k in ("guide_count","child_count","point_count","settings","visible","cinematic_bounces")}
        geom["strands"]=state.get("strands",[])
        return state,hashlib.sha256(json.dumps(geom,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    before,geometry=sample()
    old=before["material_params"]
    assert len(old)==23 and before["guide_count"]>0
    patch={"roughness":0.163,
           "radialRoughness":0.22,"specularTint":0.10,"tint":0,"randomValue":0.06,
           "colorMode":2,"absorptionCoefficient":[1.2,1.8,2.4]}
    # Pick a definitely different float even when re-running against a preset.
    if math.isclose(old["roughness"],patch["roughness"],abs_tol=1e-5):patch["roughness"]=0.217
    for bad in [{"material_params":{"roughness":True}},{"material_params":{"roughness":2}},
                {"material_params":{"radialRoughness":0.2,"typo":4}},
                {"material_params":{"color":[1,0]}},{"material_params":patch,"guide_count":7},
                {"material_params":patch,"cinematic_bounces":2}]:
        ok,_=ipc.try_call("hair.update",name=name,**bad)
        assert not ok,bad
    first,g=sample();assert first["material_params"]==old and g==geometry
    needs_undo=False
    try:
        ipc.call("hair.update",name=name,material_params=patch);needs_undo=True
        edited,g=sample()
        assert g==geometry and edited["material"]==""
        for key,value in old.items():
            new=edited["material_params"][key]
            if key not in patch:assert new==value,key
            elif isinstance(new,list):assert all(math.isclose(x,y,abs_tol=1e-6) for x,y in zip(new,patch[key])),key
            else:assert math.isclose(new,patch[key],abs_tol=1e-6),key
        ipc.call("undo");needs_undo=False
        restored,g=sample();assert restored["material_params"]==old and restored["material"]==before["material"] and g==geometry
        ipc.call("redo");needs_undo=True
        again,g=sample();assert again["material_params"]==edited["material_params"] and g==geometry
    finally:
        if needs_undo:ipc.call("undo")
    final,g=sample();assert final["material_params"]==old and final["material"]==before["material"] and g==geometry
    print("PASS 23 physical keys, partial patch, malformed/mixed rejection, sampled guides/geometry stable, undo/redo/restore.")

def creation_history(mesh):
    # Verify real SceneHistory capture before removal of the transient new groups.
    ipc=RtIpc()
    names=lambda:{i["name"] for i in ipc.call("hair.list")}
    before=names()
    assert not any(n.startswith("SAC1_history_test") for n in before)
    active=False
    try:
        base=ipc.call("hair.create",mesh=mesh,name="SAC1_history_test",guide_count=4,
                      children_per_guide=0,points_per_strand=5,use_mesh_map=True)["name"]
        active=True
        suffixes=("_mane","_forelock","_tail")
        expected={base}|{base+s for s in suffixes}
        def check_created():
            assert names()-before==expected
            for s in suffixes:assert ipc.call("hair.get",name=base+s)["cinematic_bounces"]==3
        check_created();ipc.call("undo");active=False;assert names()==before
        ipc.call("redo");active=True;check_created()
    finally:
        if active:ipc.call("undo")
    assert names()==before
    print("PASS three horse long grooms: 3 bounces on creation and redo; one undo removes all four parts.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--groom",required=True)
    p.add_argument("--horse-mesh",help="Optional: also exercise atomic creation on a horse _Body or __Anatomy_skin mesh")
    p.add_argument("--disposable-scene",required=True,action="store_true");a=p.parse_args();run(a.groom)
    if a.horse_mesh:creation_history(a.horse_mesh)
