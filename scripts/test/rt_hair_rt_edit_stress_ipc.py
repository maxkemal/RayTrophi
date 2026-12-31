#!/usr/bin/env python3
"""RT-4 live scene edit stress, named disposable Studio. Never saves the input RTP."""
import argparse,hashlib,json,os,math,time
from pathlib import Path
import numpy as np
from PIL import Image
from rt_ipc import RtIpc,RtIpcError
from rt_hiz2_hair_deferred_ipc import pose,render,digest,NAMES,ACTOR
p=argparse.ArgumentParser();p.add_argument("scene",type=Path);p.add_argument("--output",type=Path,required=True)
p.add_argument("--switch",type=Path,required=True);p.add_argument("--fresh-disposable-instance",action="store_true");p.add_argument("--tail-only",action="store_true");a=p.parse_args()
assert a.fresh_disposable_instance and os.environ.get("RAYTROPHI_IPC_INSTANCE") and a.scene.is_file()
assert Path(os.environ["RAYTROPHI_HAIR_RT_SPLIT_BLAS_SWITCH"]).resolve()==a.switch.resolve()
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);report=D/"report.json";assert not report.exists()
r=RtIpc();c=r.call;out={"steps":[],"errors":[]};current="startup";original={}
def save():report.write_text(json.dumps(out,indent=2),encoding="utf8")
def names():return {g["name"] for g in c("hair.list")}
def counts():return {g["name"]:[g["guide_count"],g["child_count"],g["visible"]] for g in c("hair.list")}
def setstep(label):
    global current
    current=label;print("BEGIN",label,flush=True);out["current"]=label;save()
def still(label,expected_names=None,expected_obj=None):
    setstep(label)
    g=counts()
    if expected_names is not None:assert set(g)==set(expected_names),(label,set(g),expected_names)
    if expected_obj:
        for name,visible in expected_obj.items():
            assert c("scene.object_exists",name=name)==visible,(label,name,visible)
    # A mutation may leave an asynchronously submitted viewport timestamp.
    # Drain old query results before rearming; retry only the explicit pending state.
    for attempt in range(20):
        c("render.gpu_timing_stats")
        ok,err=r.try_call("render.set_gpu_timing",enabled=True)
        if ok:break
        if "pending" not in str(err):raise RtIpcError(str(err))
        time.sleep(.25)
    else:raise RuntimeError("GPU timing query not ready after refresh")
    try:
        row=render(c,D/(label+".png"),1);timing=c("render.gpu_timing_stats")
    finally:c("render.set_gpu_timing",enabled=False)
    pipe=c("render.rt_pipeline_status");assert pipe.get("available") and pipe.get("rt_pipeline_state")=="ready",pipe
    samples=timing.get("samples",[])
    assert samples and any(x["gpu_ms"]>0 for x in samples),(label,timing)
    record={"label":label,"counts":g,"render":row,"pipeline":pipe.get("variant"),
            "gpu_samples":samples[-4:],"objects":{}}
    if expected_obj:
        for name,visible in expected_obj.items():
            if visible:
                vis=c("scene.get_visible",name=name);record["objects"][name]=vis
                assert vis["visible"] and vis["render_rt_instances"]>0 and vis["render_rt_visible"]>0,(name,vis)
    out["steps"].append(record);save();print("PASS",label,"frame",row["frame"],flush=True)
def act(label,method,**params):
    setstep(label);return c(method,**params)
def original_counts():
    g=counts();assert all(g.get(n)==v for n,v in original.items()),(g,original)
def meshless_bones(character):return c("rig.list_bones",character=character)
def load():
    a.switch.write_text("1",encoding="ascii");c("project.open",path=str(a.scene.resolve()));pose(c,15)
    c("viewport.capture",enabled=False);c("viewport.set_shading",mode="rendered");c("render.set_denoiser",render_enabled=False)
    render(c,D/("warm_%s.png"%len(out["steps"])),1)
    c("hair.update",name=NAMES[0],visible=False);c("hair.update",name=NAMES[0],visible=True)
try:
    load();original=counts();assert set(original)==set(NAMES) and original[NAMES[0]][:2]==[25000,975000]
    out["initial_guide_hash"]=digest(c);still("00_baseline",NAMES)
    if not a.tail_only:
        # Geometry topology, instance-transform and object registry changes while RT is active.
        cube=act("obj_add","scene.add_primitive",type="cube",name="RT4QA_Box",size=.35)
        c("scene.set_transform",name=cube,translation=[0.3,.5,.85]);still("01_obj_add",NAMES,{cube:True})
        act("obj_transform","scene.set_transform",name=cube,translation=[-.4,.75,.9],rotation=[12,20,5],scale=[1.3,.8,1.1])
        still("02_obj_transform",NAMES,{cube:True})
        renamed=act("obj_rename","scene.rename",name=cube,new_name="RT4QA_BoxRenamed")
        still("03_obj_rename",NAMES,{cube:False,renamed:True});cube=renamed
        clone=act("obj_duplicate","scene.duplicate",name=cube)
        c("scene.set_transform",name=clone,translation=[.7,.8,-.8]);still("04_obj_duplicate",NAMES,{cube:True,clone:True})
        act("obj_delete_duplicate","scene.delete",name=clone);still("05_obj_delete_duplicate",NAMES,{cube:True,clone:False})
        act("obj_undo_delete","undo");still("06_obj_undo_delete",NAMES,{cube:True,clone:True})
        act("obj_redo_delete","redo");still("07_obj_redo_delete",NAMES,{cube:True,clone:False})
        original_counts();out["object_stage_guide_hash"]=digest(c);save()
        # Generic hair target forces exact legacy combined fallback; then return to anatomy split.
        generic=act("generic_create","hair.create",mesh=cube,name="RT4QA_Generic",guide_count=64,children_per_guide=3,points_per_strand=5,use_mesh_map=False)["name"]
        still("08_generic_groom_add",set(NAMES)|{generic},{cube:True})
        act("generic_resize","hair.update",name=generic,children_per_guide=5,child_radius=.03)
        assert c("hair.get",name=generic)["settings"]["children_per_guide"]==5
        still("09_generic_groom_change",set(NAMES)|{generic},{cube:True})
        act("generic_undo","undo");assert c("hair.get",name=generic)["settings"]["children_per_guide"]==3
        still("10_generic_groom_undo",set(NAMES)|{generic},{cube:True})
        # Deleting a bound object exercises dangling binding/lifecycle independently
        # of whether the existing editor's deletion contract retains a groom.
        act("delete_bound_object","scene.delete",name=cube)
        remaining=names();out["bound_delete_groom_retained"]=generic in remaining
        if generic in remaining:
            q=c("hair.get",name=generic);out["bound_delete_groom"]={k:q.get(k) for k in ("bound_mesh","visible","guide_count","child_count")}
        still("11_delete_bound_obj",remaining,{cube:False})
        # The probe is left of the horse in the actual fixture camera. Count
        # chromatic fibers on otherwise gray ground, not stochastic full-image noise.
        def probe_color_pixels(label):
            im=np.asarray(Image.open(D/(label+".png")).convert("RGB"),dtype=np.int16)
            h,w=im.shape[:2];roi=im[int(.35*h):int(.58*h),int(.05*w):int(.22*w)]
            return int(((roi.max(2)-roi.min(2))>14).sum()),roi.shape[0]*roi.shape[1]
        baseline,area=probe_color_pixels("00_baseline");before,_=probe_color_pixels("10_generic_groom_undo")
        deleted,_=probe_color_pixels("11_delete_bound_obj")
        out["orphan_visual"]={"baseline":baseline,"before":before,"after_delete":deleted,"roi_pixels":area}
        save();assert before>baseline+100,"test probe not visible in camera"
        assert deleted<=baseline+max(20,int(.0005*area)),("orphan remains rendered",out["orphan_visual"])
        act("undo_bound_delete","undo")
        still("12_undo_bound_obj",names(),{cube:True})
        undo,_=probe_color_pixels("12_undo_bound_obj");out["orphan_visual"]["undo"]=undo;save()
        assert undo>baseline+100,"undo did not restore visible groom"
        if generic in names():
            act("generic_remove","hair.remove",name=generic);still("13_generic_groom_remove",NAMES,{cube:True})
            act("generic_remove_undo","undo");still("14_generic_groom_remove_undo",set(NAMES)|{generic},{cube:True})
            act("generic_remove_redo","redo");still("15_generic_groom_remove_redo",NAMES,{cube:True})
        act("delete_obj_clean","scene.delete",name=cube);still("16_delete_obj_clean",NAMES,{cube:False})
        original_counts()
        # Canonical anatomy groom append on live mixed static/dynamic horse.
        mesh=c("hair.get",name=NAMES[0])["bound_mesh"]
        before=names();new=act("anatomy_groom_create","hair.create",mesh=mesh,name="RT4QA_Anatomy",guide_count=8,children_per_guide=2,points_per_strand=5,use_mesh_map=True)["name"]
        added=names()-before;assert new in added and len(added)>=1
        out["anatomy_added_grooms"]=sorted(added);still("17_anatomy_groom_add",before|added)
        act("anatomy_groom_undo","undo");still("18_anatomy_groom_undo",before)
        act("anatomy_groom_redo","redo");assert names()==before|added
        still("19_anatomy_groom_redo",before|added)
        for n in sorted(added):
            act("anatomy_remove_"+n,"hair.remove",name=n)
        still("20_anatomy_groom_remove",before)
        # Same-groom topology change, undo and render again.
        mane=NAMES[1];old=c("hair.get",name=mane)["settings"]["children_per_guide"]
        act("mane_topology_change","hair.update",name=mane,children_per_guide=max(1,old-1))
        assert c("hair.get",name=mane)["settings"]["children_per_guide"]==max(1,old-1)
        still("21_mane_topology_change",NAMES)
        act("mane_topology_undo","undo");assert c("hair.get",name=mane)["settings"]["children_per_guide"]==old
        still("22_mane_topology_undo",NAMES)
        original_counts()
    # Weighted horse skeleton topology is intentionally protected by API.
    c("rig.set_mode",mode="scene");before_bones=meshless_bones(ACTOR)
    setstep("weighted_edit_guard")
    ok,error=r.try_call("rig.set_mode",mode="edit",character=ACTOR)
    out["weighted_rig_edit_guard"]={"ok":ok,"error":str(error)}
    assert not ok and "unskinned" in str(error).lower(),error
    assert [b["name"] for b in meshless_bones(ACTOR)]==[b["name"] for b in before_bones]
    c("rig.set_mode",mode="scene");still("23_weighted_edit_refusal",NAMES)
    # Valid pose edit on the bound horse (no destructive weight/topology edits).
    c("rig.set_mode",mode="pose",character=ACTOR)
    c("rig.select_pose_clip",character=ACTOR,clip="Sin1Gallop")
    state=c("rig.get_pose_state",character=ACTOR);head=next(b["name"] for b in before_bones if b["name"].endswith("_head"))
    local=np.array(state["local_transforms"][head],float).reshape(4,4)
    t=math.radians(5);rot=np.array([[math.cos(t),0,math.sin(t)],[0,1,0],[-math.sin(t),0,math.cos(t)]])
    local[:3,:3]=local[:3,:3]@rot
    act("head_pose_preview","rig.preview_pose_locals",character=ACTOR,rig_revision=state["rig_revision"],local_transforms={head:local.flatten().tolist()})
    assert c("rig.get_pose_state",character=ACTOR)["preview"]
    still("24_weighted_joint_pose_preview",NAMES)
    act("head_pose_cancel","rig.cancel_pose_preview",character=ACTOR);c("rig.set_mode",mode="scene");pose(c,15)
    still("25_weighted_joint_pose_cancel",NAMES)
    # Legal skeletal topology edits on a new meshless rig alongside RT hair.
    rig="RT4QA_JointRig";act("rig_create","rig.create",character=rig,template_id="root")
    c("rig.set_mode",mode="edit",character=rig);root=meshless_bones(rig)[0]["name"]
    rest=[1,0,0,0,0,1,0,.15,0,0,1,0,0,0,0,1]
    act("bone_add","rig.add_bone",character=rig,parent=root,name="Probe",rest_transform=rest)
    bone=next(x["name"] for x in meshless_bones(rig) if x["name"].endswith("_Probe"))
    c("rig.set_mode",mode="scene");still("26_joint_add",NAMES)
    c("rig.set_mode",mode="edit",character=rig);rest[7]=.25
    act("bone_change","rig.set_rest_transform",character=rig,bone=bone,rest_transform=rest)
    assert abs(next(x for x in meshless_bones(rig) if x["name"]==bone)["local_rest_transform"][7]-.25)<1e-5
    c("rig.set_mode",mode="scene");still("27_joint_change",NAMES)
    c("rig.set_mode",mode="edit",character=rig)
    act("bone_rename","rig.rename_bone",character=rig,bone=bone,name="ProbeRenamed")
    bone=next(x["name"] for x in meshless_bones(rig) if x["name"].endswith("_ProbeRenamed"))
    c("rig.set_mode",mode="scene");still("28_joint_rename",NAMES)
    c("rig.set_mode",mode="edit",character=rig);act("bone_delete","rig.delete_bone",character=rig,bone=bone)
    assert len(meshless_bones(rig))==1
    c("rig.set_mode",mode="scene");still("29_joint_delete",NAMES)
    # rig.delete is not a public IPC method. Undo the legal meshless
    # commands and finally the create command to test removal of the rig.
    act("undo_joint_delete","undo")
    assert len(meshless_bones(rig))==2
    c("rig.set_mode",mode="scene");still("30_joint_delete_undo",NAMES)
    act("undo_joint_rename","undo")
    assert any(x["name"].endswith("_Probe") for x in meshless_bones(rig))
    c("rig.set_mode",mode="scene");still("31_joint_rename_undo",NAMES)
    act("undo_joint_change","undo")
    assert abs(next(x for x in meshless_bones(rig) if x["name"].endswith("_Probe"))["local_rest_transform"][7]-.15)<1e-5
    c("rig.set_mode",mode="scene");still("32_joint_change_undo",NAMES)
    act("undo_joint_add","undo");assert len(meshless_bones(rig))==1
    c("rig.set_mode",mode="scene");still("33_joint_add_undo",NAMES)
    act("undo_rig_create","undo");assert rig not in c("rig.list_characters")
    c("rig.set_mode",mode="scene");still("34_rig_create_undo",NAMES)
    original_counts()
    # Edits also cross an actively advancing rendered timeline (not only held poses).
    pose(c,0);c("timeline.play");time.sleep(.5);start=c("timeline.transport")
    playbox=act("play_object_add","scene.add_primitive",type="cube",name="RT4QA_PlayBox",size=.2)
    c("scene.set_transform",name=playbox,translation=[0,.7,.8])
    playback_groom=act("play_groom_add","hair.create",mesh=playbox,name="RT4QA_PlayGroom",guide_count=16,children_per_guide=2,points_per_strand=5,use_mesh_map=False)["name"]
    c("hair.update",name=playback_groom,children_per_guide=3)
    c("hair.remove",name=playback_groom);c("scene.delete",name=playbox);time.sleep(.6)
    end=c("timeline.transport");out["live_playback_mutations"]={"start":start,"end":end};save()
    assert end["frame"]>start["frame"],("no timeline advance",start,end)
    c("timeline.pause");still("35_playback_mutations",NAMES,{playbox:False})
    pose(c,15);original_counts();out["final_guide_hash"]=digest(c)
    c("project.new");assert not c("hair.list");load()
    original_counts();still("36_reload",NAMES);out["reloaded_guide_hash"]=digest(c)
    out["coat_hash_stable"]=out["initial_guide_hash"][NAMES[0]]==out["reloaded_guide_hash"][NAMES[0]]
    assert out["coat_hash_stable"]
    out["result"]="PASS";save()
except Exception as e:
    out["errors"].append({"step":current,"error":repr(e)});out["result"]="FAIL";save();raise
finally:
    try:c("render.set_gpu_timing",enabled=False);c("timeline.pause");c("project.new")
    except Exception as e:out["cleanup_error"]=repr(e);save()
    finally:r.close()
