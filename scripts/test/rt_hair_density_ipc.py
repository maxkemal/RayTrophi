"""K-1A item 5: measured short-hair fixture and real post-build density probe.

Offline: actual 80-byte segment + 24-byte AABB host arrays are populated
and re-filled at 0.5/1/2/4M strands. This is a CPU reference/proxy of the
engine's expansion, NOT a GPU BLAS or refit measurement. The true current
horse scalp is used, but density fixture hair length and radius are stated
test inputs, not a changed coat asset.

Live only after the user has built and opened a disposable EMPTY Studio in
Vulkan RT. No auto launch, no forced GPU OOM; actual budget is checked.
"""
from __future__ import annotations
import argparse
import ctypes
import gc
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CAP=ROOT/"docs/dev/.captures"
SOURCE=CAP/"onb1b_review"
sys.path.insert(0,str(ROOT/"scripts/character"))
COUNTS=(500_000,1_000_000,2_000_000,4_000_000)
GUIDES=10_000
P=4
SPANS=P+1   # two duplicate end points either side, N=P+4, N-3 spans
KMAX=1      # subdivisions=0
SEGMENT=np.dtype([("cp","<f4",(4,4)),("ids","<u4",(4,))],align=False)
AABB=np.dtype(("<f4",(6,)))
assert SEGMENT.itemsize==80 and AABB.itemsize==24
ROOT_RADIUS=45e-6     # fixture, not an equine histology measurement
TIP_RADIUS=18e-6
SEED=13012026
BLOCK=32768

# Root-table ABI confirmed by K-1A-6: 2 vec4 headers, 1 per triangle,
# 5 per vertex, 2 KD + 1 per guide. Existing guide point/colour storage.
# The source paths below are inspected separately in the report; allocator
# rounding, GPU scratch and BLAS allocation are not guessed.
ROOT_HEADER_BYTES=32
ROOT_FACE_BYTES=16
ROOT_VERTEX_BYTES=80
ROOT_GUIDE_BYTES=48


def available_ram():
    if os.name!="nt":
        return int(os.sysconf("SC_AVPHYS_PAGES")*os.sysconf("SC_PAGE_SIZE"))
    class Status(ctypes.Structure):
        _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[
            (k,ctypes.c_uint64) for k in ("total","available","page_total",
                                         "page_available","virt_total","virt_available","ext")]
    s=Status();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise RuntimeError("cannot measure available RAM")
    return int(s.available)


def working_set():
    if os.name!="nt":
        return None
    # Actual current process working set; peak retained by the OS across
    # cases is not attributed to a later case. Allocated array nbytes
    # below is exact regardless of virtual/physical paging.
    class Counters(ctypes.Structure):
        _fields_=[("cb",ctypes.c_ulong),("faults",ctypes.c_ulong)]+[
            (k,ctypes.c_size_t) for k in ("peak_ws","ws","peak_pp","pp",
                "peak_npp","npp","page","peak_page")]
    c=Counters();c.cb=ctypes.sizeof(c)
    kernel=ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype=ctypes.c_void_p
    ret=ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(kernel.GetCurrentProcess()),ctypes.byref(c),c.cb)
    return int(c.ws) if ret else None


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)


def vertex_normals(p,t):
    q=p[t];f=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    n=np.zeros_like(p)
    for k in range(3):
        np.add.at(n,t[:,k],f)
    return unit(n),.5*np.linalg.norm(f,axis=1)


def face_frame(q):
    tangent=unit(q[:,1]-q[:,0])
    n=unit(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]))
    return np.stack((tangent,np.cross(n,tangent),n),axis=-1)


def scalp():
    import body_viewer as bv
    import body_cage as bc
    import rig_motion as rm
    rig=bv.Recorder(json.loads((rm.ASSETS/"rigs/horse.json").read_text("utf8")))
    body=json.loads((rm.ASSETS/"bodies/horse.json").read_text("utf8"))
    with np.load(SOURCE/"kas2_viewer.npz",allow_pickle=False) as z:
        p=z["rest_base_points"].astype(np.float32)
        t=z["rest_triangles"].astype(np.int32)
        w=z["rest_weights"]
    with np.load(SOURCE/"kas2_compare.npz",allow_pickle=False) as z:
        posed=z["gallop_base_points"].astype(np.float32)
        assert np.array_equal(z["gallop_triangles"],t)
    n,area=vertex_normals(p.astype(np.float64),t)
    lengths,d,col=bc.fur(rig,body,{"points":p.astype(float),"weights":w},n)
    rest_frame=face_frame(p[t]);pose_frame=face_frame(posed[t])
    transport=pose_frame@rest_frame.transpose(0,2,1)
    return dict(p=p,posed=posed,t=t,n=n.astype(np.float32),
                d=d.astype(np.float32),color=col.astype(np.float32),
                cdf=np.cumsum(area)/area.sum(),area=float(area.sum()),
                map_lengths=lengths,transport=transport.astype(np.float32))


def roots(s,count,rng,posed=False,fixed_length=None):
    """Uniform triangle area and uniform barycentric samples on real scalp.
    For refill the RNG and rest triangle selection remain identical; posed
    root is evaluated from the same actual triangle/barycentric location.
    This is a standalone source proxy, not the nearest-three guide solver.
    """
    tri=np.searchsorted(s["cdf"],rng.random(count),side="right")
    tri=np.minimum(tri,len(s["t"])-1)
    uv=rng.random((count,2))
    uv=np.where((uv.sum(1)>1)[:,None],1-uv,uv)
    bary=np.column_stack((1-uv.sum(1),uv)).astype(np.float32)
    verts=s["t"][tri]
    root=np.einsum("vi,vij->vj",bary,(s["posed"] if posed else s["p"])[verts])
    n=unit(np.einsum("vi,vij->vj",bary,s["n"][verts]))
    d=unit(np.einsum("vi,vij->vj",bary,s["d"][verts]))
    if posed:
        # Same triangle's oriented rest->pose surface frame.
        mat=s["transport"][tri]
        n=unit(np.einsum("vij,vj->vi",mat,n))
        d=unit(np.einsum("vij,vj->vi",mat,d))
    d=unit(.75*d+.25*n)  # existing map lift convention
    color=np.einsum("vi,vij->vj",bary,s["color"][verts])
    length=(rng.uniform(.002,.008,count) if fixed_length is None
            else np.full(count,fixed_length)).astype(np.float32)
    random=rng.random(count).astype(np.float32)
    jitter=rng.random((count,3)).astype(np.float32)*2-1
    return root,d,n,color,length,random,jitter


def control_points(data,point_count,style):
    root,d,n,col,length,random,jitter=data
    t=np.linspace(0,1,point_count,dtype=np.float32)
    u=t[None,:,None];length=length[:,None,None]
    pos=root[:,None,:]+d[:,None,:]*length*u
    # The same short static style terms and length constraint as HairSystem:
    # no dynamic physics/force; stress is an explicitly non-default fixture.
    gravity,roughness,wave,frizz=style
    if gravity:
        pos[:,:,1]-=t[None,:]**2*gravity*length[:,0,0][:,None]
    if roughness:
        phase=random[:,None]
        noise=np.stack((np.sin(t[None,:]*3+phase*10),
                        np.sin(t[None,:]*4.2+1.5+phase*11),
                        np.sin(t[None,:]*2.7+.8+phase*9)),axis=-1)
        pos+=noise*(roughness*u*length*.2)
    if wave:
        alt=np.where((abs(d[:,1])<.9)[:,None],np.array([0,1,0]),np.array([1,0,0]))
        bitangent=unit(np.cross(d,alt))
        phase=t[None,:]*.5*2*np.pi+random[:,None]*2*np.pi
        pos+=bitangent[:,None,:]*(np.sin(phase)*wave*t[None,:])[:,:,None]
    if frizz:
        # Guide frizz formula is length-relative. Stress child-style frizz
        # amplitude is intentionally tested independently as displacement.
        pos+=jitter[:,None,:]*(frizz*u*length*.05)
    for j in range(1,point_count):
        pos[:,j]=pos[:,j-1]+unit(pos[:,j]-pos[:,j-1])*(length[:,0,0,None]/(point_count-1))
    rad=np.broadcast_to(ROOT_RADIUS*(1-t)+TIP_RADIUS*t,(len(root),point_count))
    return np.concatenate((pos,rad[...,None]),axis=2).astype(np.float32)


def bezier_basis(t):
    t=np.asarray(t,dtype=np.float64);u=1-t
    return np.stack((u**3,3*t**3-6*t*t+4,-3*t**3+3*t*t+3*t+1,t**3),axis=-1)/6


def spans(cp):
    n=cp.shape[1]
    extended=cp[:,np.r_[0,0,np.arange(n),n-1,n-1],:]
    return np.stack([extended[:,i:i+4,:] for i in range(n+1)],axis=1)


def curve_eval(sp,t):
    return np.einsum("...ij,ti->...tj",sp.astype(np.float64),bezier_basis(t))


def rates(sp,kmax):
    # Exact source's adaptive rate criterion (quarter/mid/three-quarter).
    q=curve_eval(sp,[0,.25,.5,.75,1])
    lo,hi=q[:,:,0],q[:,:,-1]
    axis=hi[...,:3]-lo[...,:3]
    d=q[:,:,1:4,:3]-lo[:,:,None,:3]
    den=np.maximum((axis*axis).sum(-1),1e-20)
    proj=np.einsum("vsi, vsti->vst",axis,d)/den[:,:,None]
    perp=d-proj[:,:,:,None]*axis[:,:,None,:]
    dev=np.sqrt(np.max(np.sum(perp*perp,axis=-1),axis=-1))
    tol=np.maximum((lo[...,3]+hi[...,3])*.5,1e-6)
    need=np.sqrt(dev/tol)
    k=np.ones(dev.shape,dtype=np.int32)
    while np.any((k<kmax)&(k<need)):
        k=np.where((k<kmax)&(k<need),k*2,k)
    return k


def fidelity_for(cp,kmax):
    sp=spans(cp)
    chosen=rates(sp,kmax)
    per_span=np.zeros(chosen.shape)
    per_ratio=np.zeros(chosen.shape)
    # Compare rounded-cone endpoint axes to dense samples of the very same
    # cubic, including radius interpolation error. This is a conservative
    # centerline + radii discrepancy, not rendered image/ray hit equality.
    for k in np.unique(chosen):
        selected=np.where(chosen==k)
        x=sp[selected]
        for j in range(int(k)):
            a=j/k;b=(j+1)/k
            q=curve_eval(x,np.linspace(a,b,65))
            lo=q[:,0];hi=q[:,-1]
            axis=hi[:,:3]-lo[:,:3]
            dx=q[:,:,:3]-lo[:,None,:3]
            t=np.einsum("vti,vi->vt",dx,axis)/np.maximum(1e-20,(axis*axis).sum(-1))[:,None]
            t=np.clip(t,0,1)
            pd=np.linalg.norm(dx-t[:,:,None]*axis[:,None,:],axis=-1)
            rr=lo[:,3,None]+(hi[:,3,None]-lo[:,3,None])*t
            surface=pd+np.abs(rr-q[:,:,3])
            per_span[selected]=np.maximum(per_span[selected],surface.max(1))
            per_ratio[selected]=np.maximum(per_ratio[selected],
                    (surface/np.maximum(1e-5,q[:,:,3])).max(1))
    strand_error=per_span.max(1)
    strand_ratio=per_ratio.max(1)
    return dict(kmax=int(kmax),reserved_segments=len(cp)*sp.shape[1]*kmax,
                useful_segments=int(chosen.sum()),segments_per_strand=float(chosen.sum()/len(cp)),
                p95_surface_proxy_um=float(np.quantile(strand_error,.95)*1e6),
                max_surface_proxy_um=float(strand_error.max()*1e6),
                p95_radius_ratio=float(np.quantile(strand_ratio,.95)),
                max_radius_ratio=float(strand_ratio.max()),
                strands_over_one_radius_pct=float(np.mean(strand_ratio>1)*100))


def arclength_curve(cp,samples=65):
    q=curve_eval(spans(cp),np.linspace(0,1,25))[...,:3]
    # Logical geometric chain, discard duplicate segment starts.
    q=np.concatenate((q[:,0,:1],q[:,:,1:].reshape(len(q),-1,3)),axis=1)
    distance=np.column_stack((np.zeros(len(q)),np.cumsum(
        np.linalg.norm(np.diff(q,axis=1),axis=-1),axis=1)))
    norm=distance/np.maximum(distance[:,-1,None],1e-15)
    u=np.linspace(0,1,samples)
    out=np.empty((len(q),samples,3),dtype=float)
    for i in range(len(q)):
        for k in range(3):
            out[i,:,k]=np.interp(u,norm[i],q[i,:,k])
    return out


def fidelity(s):
    # Real source roots/directions; all lengths tested explicitly.
    # No styling defaults are silently changed in the product.
    styles={"straight":(0.,0.,0.,0.),
            "short_moderate":(.15,.03,0.,0.),
            "short_stress_wave":(.30,.08,.00015,.08)}
    rows=[]
    for label,style in styles.items():
        for length in (.002,.004,.006,.008):
            data=roots(s,1024,np.random.default_rng(SEED),fixed_length=length)
            cp=control_points(data,4,style)
            ref=control_points(data,16,style)
            a,b=arclength_curve(cp),arclength_curve(ref)
            delta=np.linalg.norm(a-b,axis=-1).max(axis=1)
            rows.append(dict(style=label,length_mm=1000*length,sample_strands=len(cp),
                             source_style=dict(zip(("gravity","roughness","wave_m","frizz"),style)),
                             four_vs_sixteen_arc_registered_p95_um=float(np.quantile(delta,.95)*1e6),
                             four_vs_sixteen_arc_registered_max_um=float(delta.max()*1e6),
                             tessellation=[fidelity_for(cp,k) for k in (1,2,4,16)]))
    return rows


def buffer_sizes(n,vertices,faces,kmax=1,guides=GUIDES):
    total=n*SPANS*kmax
    seg=total*SEGMENT.itemsize
    ab=total*AABB.itemsize
    # One guide region (existing vec4 controls plus append root table)
    guide=16*P*guides+ROOT_HEADER_BYTES+ROOT_FACE_BYTES*faces+ROOT_VERTEX_BYTES*vertices+ROOT_GUIDE_BYTES*guides
    coat=4*guides
    return dict(strands=n,segments=total,segment_bytes=seg,aabb_bytes=ab,
                guide_region_bytes=guide,guide_coat_region_bytes=coat,
                gpu_guide_pingpong_bytes=2*(guide+coat),
                host_staging_bytes=guide+coat,
                known_device_bytes=seg+ab+2*(guide+coat),
                driver_blas_bytes=None,driver_scratch_bytes=None,
                note="logical bytes before allocator rounding/BVH/persistent driver scratch")


def fill(s,segments,aabbs,n,posed):
    rng=np.random.default_rng(SEED)
    style=(.15,.03,0.,0.)
    for start in range(0,n,BLOCK):
        stop=min(n,start+BLOCK)
        dat=roots(s,stop-start,rng,posed)
        cp=control_points(dat,P,style)
        ext=cp[:,[0,0,0,1,2,3,3,3]]
        col=np.clip(dat[3],0,1)
        rgb=np.floor(col*255+.5).astype(np.uint32)
        packed=rgb[:,0] | (rgb[:,1]<<8) | (rgb[:,2]<<16) | np.uint32(0xff000000)
        ids=np.arange(start,stop,dtype=np.uint32)
        # Same exact 5 cubic segment records and 6f AABB endpoint formula.
        for j in range(SPANS):
            q=ext[:,j:j+4,:]
            z=segments[start:stop,j]
            z["cp"]=q
            z["ids"][:,0]=ids;z["ids"][:,1:3]=0;z["ids"][:,3]=packed
            lo=(q[:,0]+4*q[:,1]+q[:,2])/6
            hi=(q[:,1]+4*q[:,2]+q[:,3])/6
            aabbs[start:stop,j,:3]=np.minimum(lo[:,:3]-lo[:,3,None],hi[:,:3]-hi[:,3,None])
            aabbs[start:stop,j,3:]=np.maximum(lo[:,:3]+lo[:,3,None],hi[:,:3]+hi[:,3,None])


def verify_sample(segments,aabbs,n):
    ix=np.linspace(0,n-1,257,dtype=int)
    cp=segments[ix]["cp"];b=aabbs[ix]
    lo=(cp[:,:,0]+4*cp[:,:,1]+cp[:,:,2])/6
    hi=(cp[:,:,1]+4*cp[:,:,2]+cp[:,:,3])/6
    a=np.concatenate((np.minimum(lo[...,:3]-lo[...,3,None],hi[...,:3]-hi[...,3,None]),
                      np.maximum(lo[...,:3]+lo[...,3,None],hi[...,:3]+hi[...,3,None])),axis=-1)
    assert np.allclose(a,b,atol=1e-7) and np.isfinite(cp).all()
    assert np.array_equal(segments[ix,0]["ids"][:,0],ix)
    return float(np.max(abs(a-b)))


def offline(counts):
    start=time.perf_counter()
    s=scalp()
    f=fidelity(s)
    print("K1A fidelity fixture rows",len(f),flush=True)
    report=dict(status="OFFLINE_CPU_PROXY_ONLY",fixture={
        "source":"ONB1B actual dense rest/gallop base triangles; area-uniform barycentric",
        "vertices":len(s["p"]),"triangles":len(s["t"]),"area_m2":s["area"],
        "actual_map_length_mm_quantile":np.quantile(s["map_lengths"]*1000,
             [0,.05,.5,.95,1]).tolist(),
        "fixture_lengths_mm":[2,4,6,8],
        "radius_um":[ROOT_RADIUS*1e6,TIP_RADIUS*1e6],
        "radius_source":"explicit benchmark assumptions; not biological measured values",
        "styles":"static source-inspired formula and length constraint; stress explicitly synthetic",
        "child_root_solver":"not measured here; separate K-1A-6",
        "fidelity_metric":"max centerline distance + radius interpolation difference vs sampled cubic"},
        fidelity=f,counts=[],guide_abi="verified HairChildSurface.append + Renderer::uploadHairToGPU: root append 32+16F+80V+48G",
        gpu_setup_ms=None,gpu_refit_ms=None,live="NOT_RUN")
    for n in counts:
        info=buffer_sizes(n,len(s["p"]),len(s["t"]))
        info["reserved_K4_device_bytes"]=buffer_sizes(n,len(s["p"]),len(s["t"]),4)["known_device_bytes"]
        info["density_per_cm2"]=n/(s["area"]*1e4)
        needed=info["segment_bytes"]+info["aabb_bytes"]
        free=available_ram()
        info["available_ram_before_bytes"]=free
        if free<max(needed*2,needed+2*1024**3):
            info["status"]="SKIP_RAM_GUARD"
            report["counts"].append(info)
            print(json.dumps(info),flush=True)
            continue
        gc.collect()
        ws0=working_set()
        t=time.perf_counter()
        segments=np.empty((n,SPANS),dtype=SEGMENT)
        aabbs=np.empty((n,SPANS,6),dtype=np.float32)
        allocated=time.perf_counter()
        fill(s,segments,aabbs,n,False)
        first=time.perf_counter()
        a=verify_sample(segments,aabbs,n)
        before=segments[::max(1,n//257),0]["cp"].copy()
        ws1=working_set()
        refill_start=time.perf_counter()
        fill(s,segments,aabbs,n,True)
        second=time.perf_counter()
        b=verify_sample(segments,aabbs,n)
        after=segments[::max(1,n//257),0]["cp"]
        delta=float(np.linalg.norm(after[...,:3]-before[...,:3],axis=-1).max())
        assert delta>0
        assert segments.nbytes+aabbs.nbytes==needed
        info.update(status="MEASURED_CPU_REFERENCE_FILL_AND_REFILL",
            exact_host_output_bytes=int(segments.nbytes+aabbs.nbytes),
            allocation_only_ms=(allocated-t)*1000,setup_fill_ms=(first-t)*1000,
            refill_in_place_ms=(second-refill_start)*1000,
            sampled_aabb_error_m=max(a,b),sampled_pose_change_m=delta,
            process_working_set_before_bytes=ws0,process_working_set_loaded_bytes=ws1,
            gpu_refit_ms=None,gpu_build_ms=None)
        del segments,aabbs,before,after
        gc.collect()
        report["counts"].append(info)
        print(json.dumps(info),flush=True)
    report["seconds"]=time.perf_counter()-start
    return report


def require(ok,why):
    if not ok:
        raise AssertionError(why)


def frame_number(ipc):
    x=ipc.call("timeline.get_frame")
    return int(x["frame"] if isinstance(x,dict) else x)


def actual_memory(ipc):
    m=ipc.call("perf.get_gpu_memory")
    require(m.get("vram_measured",False),"actual driver VRAM budget unavailable")
    return m


def frame_probe(ipc,count):
    start=time.perf_counter()
    result=ipc.call("viewport.render_frames",count=count)
    return {"frames_requested":count,"host_wall_ms":(time.perf_counter()-start)*1000,
            "reported":result}


def live(counts,confirm,report):
    if not confirm:
        raise ValueError("--live requires --confirm-empty-scene on a disposable empty Studio")
    from rt_ipc import RtIpc
    ipc=RtIpc();call=ipc.call
    name="K1ADensityHorse"
    groom="K1ADensityShort"
    created=False
    original=None
    report.update(status="RUNNING_LIVE",counts=[],backend_note=(
        "setup IPC wall and natural animation host wall are not GPU-only timings; "
        "driver allocation measured; no camera timestamp mislabelled as refit"))
    try:
        require(not call("scene.list_objects") and not call("rig.list_characters")
                and not call("hair.list"),"refusing nonempty scene")
        original={"camera":call("camera.get"),"shade":call("viewport.status")["shading"],
                  "tier":call("viewport.get_presentation_status")["requested_tier"]}
        call("timeline.pause")
        call("rig.create_body",character=name,body="horse",height=0.)
        created=True
        cine=call("rig.anatomy.set",character=name,quality="cinematic",view="skin")
        require(cine["loaded"],"no actual dense horse skin")
        skin=next(x for x in cine["meshes"] if x["part"]=="skin")
        mesh=skin["name"];vertices=int(skin["vertices"]);faces=int(skin["triangles"])
        require(vertices==95074 and faces==190144,"unexpected current dense scalp")
        call("rig.set_mode",mode="scene")
        call("rig.set_pose_view",character=name,mode="rest")
        call("camera.set_position",position=[3.6,1.75,2.65])
        call("camera.set_target",target=[0.,1.,.05])
        call("viewport.set_shading",mode="rendered")
        frame_probe(ipc,3)
        report["viewport"]=call("viewport.status")
        # Vulkan camera timing is optional supplemental metadata; require the
        # actual renderer name if present, not OptiX/CPU fallback.
        backend=str(report["viewport"].get("backend","")).lower()
        require("vulkan" in backend or "vulkan" in str(report["viewport"]).lower(),
                ("Vulkan RT renderer not verified",report["viewport"]))
        baseline=actual_memory(ipc)
        report["baseline"]=baseline
        # A real selected 12-cycle walk to exercise skin-attached root updates.
        call("rig.set_mode",mode="pose",character=name)
        walk=call("rig.preview_motion",character=name,motion="walk",cycles=12)
        clip="K1ADensityWalk"
        call("rig.create_motion_clip",character=name,name=clip,motion="walk",cycles=12,
             rig_revision=walk["rig_revision"])
        call("rig.select_pose_clip",character=name,clip=clip)
        call("rig.set_mode",mode="scene")
        call("rig.set_pose_view",character=name,mode="rest")
        for n in counts:
            logical=buffer_sizes(n,vertices,faces)
            mem_before=actual_memory(ipc)
            free=int(mem_before["vram_budget_bytes"])-int(mem_before["vram_usage_bytes"])
            # Conservative admission, not claimed BVH size. Real drivers
            # determine BLAS/scratch. Do not risk a user GPU device reset.
            admission=3*logical["known_device_bytes"]+768*1024**2
            row={"logical":logical,"free_vram_before_bytes":free,
                 "admission_bytes":admission,"memory_before":mem_before,
                 "gpu_refit_timestamp_ms":None,"gpu_build_timestamp_ms":None}
            if free<admission:
                row["status"]="SKIP_VRAM_GUARD"
                report["counts"].append(row)
                print("K1A",n,row["status"],free,admission,flush=True)
                continue
            require(n%GUIDES==0,"density must divide guide count")
            # Current dense skin has no final SİN-1 2–8mm map. Explicit 5mm
            # +/-60% fixture; map_length multiplier not accidentally used.
            settings=dict(name=groom,mesh=mesh,guide_count=GUIDES,
                children_per_guide=n//GUIDES,points_per_strand=P,
                length=.005,length_variation=.6,root_radius=ROOT_RADIUS,
                tip_radius=TIP_RADIUS,use_bspline=True,subdivisions=0,
                use_mesh_map=False,use_dynamics=False,gravity=.15,
                roughness=.03,frizz=0.,child_radius=.002,clumpiness=0.,
                force_influence=0.)
            t=time.perf_counter()
            made=call("hair.create",**settings)
            row["setup_api_wall_ms"]=(time.perf_counter()-t)*1000
            row["created"]=made
            row["setup_render_frames"]=frame_probe(ipc,3)
            observed=call("hair.get",name=groom,include_strands=False)
            require(int(observed["guide_count"])==GUIDES and
                    int(observed["child_count"])==n,("unexpected emitted count",observed))
            row["groom"]=observed
            # hair.get reports logical children even on a materialized
            # fallback. Do not use that alone as GPU-path proof.
            row["gpu_path_confirmation"]="UNAVAILABLE_IN_EXISTING_IPC; verify [Hair GPU/compute] worst-case segment log after build"
            after=actual_memory(ipc)
            row["memory_after"]=after
            row["driver_delta_vs_initial_bytes"]=after["vram_usage_bytes"]-baseline["vram_usage_bytes"]
            row["tracked_device_delta_vs_initial_bytes"]=(
                after["tracked_device_local_bytes"]-baseline["tracked_device_local_bytes"])
            row["driver_delta_vs_previous_case_bytes"]=(
                after["vram_usage_bytes"]-mem_before["vram_usage_bytes"])
            # Same topology restyle triggers existing upload/expansion path;
            # wall duration is end-to-end host/API + possible GPU waits only.
            t=time.perf_counter();call("hair.restyle",name=groom)
            row["same_topology_restyle_api_wall_ms"]=(time.perf_counter()-t)*1000
            row["same_topology_restyle_render_frames"]=frame_probe(ipc,3)
            call("rig.set_pose_view",character=name,mode="animated")
            call("timeline.set_frame",frame=0)
            frame_probe(ipc,1)
            anim_start=frame_number(ipc)
            try:
                call("timeline.play")
                row["animated_render_frames"]=frame_probe(ipc,8)
                time.sleep(.15)
                anim_end=frame_number(ipc)
            finally:
                call("timeline.pause")
            row["animated_frame_advance"]=anim_end-anim_start
            row["pose_source"]=call("rig.anatomy.get",character=name).get("pose_source")
            row["frame_telemetry"]=call("viewport.frame_telemetry")
            require(row["animated_frame_advance"]>0,"animation did not advance")
            row["status"]="MEASURED_ENGINE_MEMORY_AND_END_TO_END_HOST_TIMINGS"
            row["gpu_refit_timestamp_status"]="UNAVAILABLE_IN_EXISTING_IPC"
            report["counts"].append(row)
            call("hair.remove",name=groom)
            call("rig.set_pose_view",character=name,mode="rest")
            frame_probe(ipc,1)
            print("K1A",n,row["status"],row["setup_api_wall_ms"],
                  row["driver_delta_vs_initial_bytes"],flush=True)
        report["status"]="LIVE_PARTIAL_GPU_REFIT_TIMESTAMP_UNAVAILABLE"
    finally:
        if created:
            try:
                call("timeline.pause")
                call("project.new")
            except Exception as exc:
                report["cleanup_error"]=str(exc)
        if original:
            try:
                call("viewport.set_presentation_tier",tier=original["tier"])
                call("viewport.set_shading",mode=original["shade"])
                call("camera.set_position",position=original["camera"]["position"])
                call("camera.set_target",target=original["camera"]["target"])
            except Exception as exc:
                report["restore_preview_error"]=str(exc)
        ipc.close()
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline",action="store_true")
    mode.add_argument("--live",action="store_true")
    ap.add_argument("--confirm-empty-scene",action="store_true")
    ap.add_argument("--max-strands",type=int,choices=COUNTS,default=COUNTS[-1])
    ap.add_argument("--report",type=Path)
    args=ap.parse_args()
    counts=[n for n in COUNTS if n<=args.max_strands]
    report={};rc=1
    try:
        if args.offline:
            report=offline(counts)
            rc=0 if all(x["status"].startswith("MEASURED") for x in report["counts"]) else 1
        else:
            live(counts,args.confirm_empty_scene,report)
            # A missing GPU prepass timestamp is a real PARTIAL deliverable.
            rc=1
    except Exception as exc:
        report["status"]="FAIL_OR_BLOCKED"
        report["error"]=str(exc) or type(exc).__name__
        print(type(exc).__name__,str(exc),file=sys.stderr,flush=True)
    finally:
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
        if args.report:
            args.report.parent.mkdir(parents=True,exist_ok=True)
            args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    return rc


if __name__=="__main__":
    raise SystemExit(main())
