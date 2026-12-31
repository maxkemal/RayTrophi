#!/usr/bin/env python3
# Common RT any-hit A/B: real opaque, uniform-opacity, cutout, glass and
# textured transmission surfaces, including shadow-only visibility.
import argparse,hashlib,json,os,shutil,statistics,time
from pathlib import Path
from PIL import Image
from rt_ipc import RtIpc,RtIpcError
p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--base",type=Path,required=True);p.add_argument("--runtime",type=Path,required=True);p.add_argument("--baseline",type=Path,required=True);p.add_argument("--candidate",type=Path,required=True);p.add_argument("--spp",type=int,default=24);p.add_argument("--fixture",type=Path);p.add_argument("--fresh-disposable-instance",action="store_true");a=p.parse_args()
assert a.fresh_disposable_instance and os.environ.get("RAYTROPHI_IPC_INSTANCE")
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);report=D/"report.json";assert not report.exists()
active=a.runtime.resolve()/"shaders/shadow_anyhit.spv";assert active.parent.parent.name=="shader_runtime"
backup=active.read_bytes();fixture=a.fixture.resolve() if a.fixture else D/"shadow_fixture.rtp";assert fixture.is_file() if a.fixture else not fixture.exists()
r=RtIpc();out={"runs":{},"variants":{},"objects":[]}
def c(method,**kw):
    for attempt in range(3):
        try:return r.call(method,**kw)
        except RtIpcError as e:
            if "request cancelled before execution" not in str(e) or attempt==2:raise
            time.sleep(1)
def save():report.write_text(json.dumps(out,indent=2),encoding="utf8")
def create_fixture():
    c("project.open",path=str(a.base.resolve()));c("viewport.set_shading",mode="material")
    # Procedural test textures, no external assets.
    tex=D/"coverage.png";im=Image.new("RGBA",(128,128));pix=im.load()
    for y in range(128):
        for x in range(128):
            v=255 if (x//16+y//16)%2 else 0;pix[x,y]=(v,v,v,255-v)
    im.save(tex)
    groups=[
        ("Uniform",{"base_color":[.75,.45,.2],"opacity":.35,"transmission":0.0},[]),
        ("Cutout",{"base_color":[.3,.7,.25],"opacity":1.0,"alpha_cutout":1},["opacity"]),
        ("Glass",{"base_color":[.7,.85,.95],"transmission":.85,"roughness":.08,"ior":1.45},[]),
        ("Mixed",{"base_color":[.9,.6,.4],"opacity":1.0,"alpha_cutout":1,"transmission":.65,"roughness":.15},["opacity","albedo","transmission"]),
    ]
    for gi,(name,params,slots) in enumerate(groups):
        mat=c("material.create",type="principled",name="RT6_"+name)
        mat=mat if isinstance(mat,str) else mat["name"]
        for param,val in params.items():c("material.set_param",material_name=mat,param=param,value=val)
        for slot in slots:c("material.set_texture",material_name=mat,path=str(tex),slot=slot)
        for j in range(8):
            obj=c("scene.add_primitive",type="cube",name=f"RT6_{name}_{j}",size=1.)
            c("scene.set_transform",name=obj,translation=[-2.4+gi*1.6,0.58+j*.24,1.4],scale=[1.4,.035,2.5])
            c("material.assign",material_name=mat,object_name=obj);out["objects"].append(obj)
    c("camera.set_position",position=[0,5.5,9]);c("camera.set_target",target=[0,.4,0])
    c("viewport.capture",enabled=False);c("project.save",path=str(fixture));save()
def arm():
    for i in range(20):
        c("render.gpu_timing_stats");ok,err=r.try_call("render.set_gpu_timing",enabled=True)
        if ok:return
        if "pending" not in str(err):raise RtIpcError(str(err))
        time.sleep(.25)
    raise RuntimeError("timing pending")
def render(label,visible):
    for n in out["objects"]:c("scene.set_ray_visibility",name=n,camera=visible,shadow=True)
    arm();t=time.monotonic();path=D/(label+".png")
    try:
        c("render.start",output_path=str(path),spp=a.spp)
        while True:
            z=c("render.status")
            if z["state"]=="completed":break
            if z["state"] in ("failed","error","cancelled") or time.monotonic()-t>900:raise RuntimeError(z)
            time.sleep(.25)
        assert z["current_samples"]>=a.spp,z
        timing=c("render.gpu_timing_stats")
    finally:c("render.set_gpu_timing",enabled=False)
    samples=timing.get("samples",[]);runs=[samples[i:i+a.spp] for i in range(len(samples)-a.spp+1) if [x["sample_index"] for x in samples[i:i+a.spp]]==list(range(a.spp))]
    trace=[x["gpu_ms"] for x in runs[-1]] if runs else []
    assert len(trace)==a.spp and min(trace)>0,(label,len(samples))
    with Image.open(path) as im:im.verify()
    row={"mean_gpu_ms":statistics.mean(trace),"sample_gpu_ms":trace,"seconds":time.monotonic()-t,"camera_visible":visible,"sha":hashlib.sha256(path.read_bytes()).hexdigest()}
    out["runs"][label]=row;save();print(label,row["mean_gpu_ms"],flush=True)
def variant(label,spv):
    c("project.new");active.write_bytes(spv)
    c("project.open",path=str(fixture));c("viewport.capture",enabled=False);c("viewport.set_shading",mode="rendered");c("render.set_denoiser",render_enabled=False)
    out["variants"][label]={"shader_sha":hashlib.sha256(spv).hexdigest(),"objects":sorted(c("scene.list_objects")),"camera":c("camera.get"),"lights":c("lights.list")}
    render(label+"_shadow_only",False);render(label+"_camera",True);save()
try:
    if a.fixture:
        c("project.open",path=str(fixture));out["objects"]=[n for n in c("scene.list_objects") if n.startswith("RT6_")];assert len(out["objects"])==32
        for label,spv in [("reference",a.baseline),("candidate",a.candidate),("reference_repeat",a.baseline),("candidate_repeat",a.candidate),("reference_3",a.baseline),("candidate_3",a.candidate)]:variant(label,spv.read_bytes())
    else:
        create_fixture()
        variant("production_old",backup)
        variant("reference",a.baseline.read_bytes());variant("candidate",a.candidate.read_bytes());variant("reference_repeat",a.baseline.read_bytes())
    ref=out["variants"]["reference"];assert all(ref["objects"]==v["objects"] and ref["lights"]==v["lights"] and ref["camera"]==v["camera"] for v in out["variants"].values())
    out["matched_scene"]=True;save()
except Exception as e:out["error"]=repr(e);save();raise
finally:
    try:c("render.set_gpu_timing",enabled=False);c("project.new")
    finally:active.write_bytes(backup);r.close()
