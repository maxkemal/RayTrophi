"""M-1: reproducible offline RTANAT01 export of the real cinematic review data.

No Studio or engine muscle solver is called. All scalar fields and weights are
full float32, independent flat lanes. All indices are uint32. Bone shapes and
visible muscle surface are exactly the current live viewer source geometry.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import numpy as np
import anatomy_mesh as am
import body_cage as bc
import body_viewer as bv
import rig_motion as rm
import soft_swing as ss
from horse_live_viewer import normals,region

ROOT=Path(__file__).resolve().parents[2];CAP=ROOT/"docs/dev/.captures"
MAGIC=b"RTANAT01";VERSION=1
PARTS=("skin","fascia","muscle","bone","eye")
LAYOUT=(("joints",4,"<u4"),("weights",4,"<f4"),("p0",3,"<f4"),("p1",3,"<f4"),("n0",3,"<f4"),("n1",3,"<f4"),("uv",2,"<f4"),("effort",4,"<f4"),("flesh",4,"<f4"),("abdominal",12,"<f4"),("color",3,"<f4"))


def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def top4(w):
    w=np.asarray(w,dtype=float)
    if w.ndim!=2 or w.shape[1]<4 or not np.isfinite(w).all() or w.min()<-1e-7:raise ValueError("invalid source weights")
    w=np.maximum(w,0.);k=np.argsort(-w,axis=1,kind="stable")[:,:4];v=np.take_along_axis(w,k,1);s=v.sum(1,keepdims=True)
    if np.any(s<=0):raise ValueError("zero source weight sum")
    # A source may have >4 nonzero unquantized influences; the contract is
    # the same normalized top4 as the live viewer, without its u8 quantization.
    return k.astype(np.uint32),(v/s).astype(np.float32)


def one(j):
    j=np.asarray(j,np.uint32);k=np.zeros((len(j),4),np.uint32);w=np.zeros((len(j),4),np.float32);k[:,0]=j;w[:,0]=1.;return k,w


def uv_chart(p):
    # Dense review geometry has no authored UV. Deterministic z/y planar
    # fallback for mesh ABI, not a semantic skin/fur texture unwrap.
    uv=np.asarray(p[:,[2,1]],dtype=float);lo=uv.min(0);hi=uv.max(0)
    return np.clip((uv-lo)/np.maximum(hi-lo,1e-12),0,1)


def rig_table(rig):
    out=[]
    for j,n in enumerate(rig.names):
        parent=rig.parent[n];idx=-1 if parent is None else rig.names.index(parent)
        if idx>=j or ((j==0)!=(idx==-1)):raise ValueError("rig parent ordering")
        out.append((n,idx,np.asarray(rig.rest[n],dtype=np.float32)))
    return out


def bones_for_horse(rig):
    L=lambda name:json.loads((rm.ASSETS/f"anatomy/{name}.json").read_text("utf8"));hind,front=L("horse"),L("horse_body")
    # Same current viewer build and indexing. Center definitions may be
    # emitted as left+right by existing anatomy_mesh.build; mirrored
    # triangulations are not identical (even for coincident point sets).
    # Preserve all existing source surfaces: no silent structural decimation.
    have={x["id"] for x in front["bones"]};bones=am.build(rig,front)+am.build(rig,{**hind,"bones":[x for x in hind["bones"] if x["id"] not in have]})
    extra=[x for x in hind["muscle_structure"]["axial_bones"] if x["id"] not in have]
    bones+=am.build_structure_bones(rig,{**hind,"muscle_structure":{"bone_ids":[],"axial_bones":extra}})
    pos=[];tri=[];joint=[];at=0
    for bone in bones:
        q=bone["points"];pos.append(q);tri.append(bone["triangles"]+at);joint.append(np.full(len(q),bone["joint"],np.uint32));at+=len(q)
    return np.vstack(pos),np.vstack(tri),np.concatenate(joint)


def eyes_for_horse(rig,body):
    c,r=np.asarray(body["eye"]["center"]),body["eye"]["radius"];e=bc.ball(c,r);ep=np.asarray(e[0]);et=np.array([(f[0],f[i],f[i+1]) for f in e[1] for i in range(1,len(f)-1)])
    if np.einsum("ij,ij->i",normals(ep,et),ep-c).mean()<0:et=et[:,::-1]
    return np.vstack([ep,ep*[-1,1,1]]),np.vstack([et,et[:,::-1]+len(ep)]),np.repeat([rig.names.index("left_eye"),rig.names.index("right_eye")],len(ep))


def make_part(name,p0,p1,t,indices,weights,color,*,reference=None,fullw=None,bone=None,rig=None,body=None,flux=True):
    p0=np.asarray(p0,dtype=float);p1=np.asarray(p1,dtype=float);t=np.asarray(t)
    n=len(p0);dynamic=name in ("skin","fascia","muscle")
    if p0.shape!=(n,3) or p1.shape!=(n,3) or t.ndim!=2 or t.shape[1]!=3 or len(t)==0 or t.min()<0 or t.max()>=n:raise ValueError(f"invalid {name} mesh")
    if dynamic:
        if reference is None or fullw is None or bone is None:raise ValueError("dynamic reference missing")
        effort=np.clip(region(p0)/255.,0.,1.)
        flesh=ss.flesh(np.asarray(reference,float),t,bone,fullw,rig.names)
        # The floating weight sum can produce negative roundoff (~1e-17).
        # Flesh amount is intrinsically [0,1], so only clamp that scalar lane.
        flesh[:,3]=np.clip(flesh[:,3],0.,1.)
        abdominal=ss.abdominal_basis(reference,fullw,rig.names,body,triangles=t if flux else None).reshape(n,12)
    else:
        effort=np.zeros((n,4),np.float32);flesh=np.zeros((n,4),np.float32);abdominal=np.zeros((n,12),np.float32)
    n0=normals(p0,t);n1=normals(p1,t) if dynamic else n0
    out=dict(name=name,dynamic=dynamic,triangles=np.asarray(t,dtype=np.uint32),joints=indices,weights=weights,p0=p0,p1=p1,n0=n0,n1=n1,uv=uv_chart(p0),effort=effort,flesh=flesh,abdominal=abdominal,color=color)
    if out["joints"].max()>=len(rig.names):raise ValueError("invalid joint index in "+name)
    # Validate before the atomic rename. Lane count and finite data are exact.
    for key,lanes,dt in LAYOUT:
        a=np.asarray(out[key]);out[key]=np.asarray(a,dtype=dt)
        if a.shape!=(n,lanes) or not np.isfinite(a).all():raise ValueError(f"invalid {name}:{key} shape or finite values")
    if not np.allclose(out["weights"].sum(1),1.,atol=2e-6):raise ValueError(name+" weight normalization")
    return out


def authored_skin(p):
    # SİN-1B: single runtime asset. The bake must never overwrite the atlas
    # with the historical planar skin if an authoring input is missing/stale.
    atlas_path=CAP/"sin1/horse_skin_uv_split.npz"
    coat_path=CAP/"sin1/textures/horse_bay_vertex_fur.npz"
    if not atlas_path.is_file() or not coat_path.is_file():
        raise ValueError("missing native horse atlas/coat authoring inputs; canonical file not replaced")
    with np.load(atlas_path,allow_pickle=False) as atlas,np.load(coat_path,allow_pickle=False) as coat:
        src=atlas["source_vertices"];tri=atlas["faces"];uv=atlas["uv"];color=coat["coat_color"]
        if (src.ndim!=1 or src.dtype!=np.uint32 or tri.dtype!=np.uint32 or
            tri.shape!=p["triangles"].shape or not len(src) or
            tri.max()>=len(src) or np.unique(tri).size!=len(src) or
            src.max()>=len(p["p0"]) or np.unique(src).size!=len(p["p0"]) or
            not np.array_equal(src[tri],p["triangles"]) or
            not np.array_equal(atlas["points"],p["p0"][src]) or
            not np.array_equal(coat["faces"],p["triangles"]) or
            not np.array_equal(coat["points"],p["p0"])):
            raise ValueError("stale horse atlas/coat topology or positions; re-author before baking")
        if (uv.shape!=(len(src),2) or uv.dtype!=np.float32 or
            color.shape!=p["color"].shape or color.dtype!=np.float32 or
            not np.isfinite(uv).all() or uv.min()<0 or uv.max()>1 or
            not np.isfinite(color).all() or color.min()<0 or color.max()>1):
            raise ValueError("invalid horse atlas UV or linear coat color")
        q={**p,**{key:p[key][src] for key,_,_ in LAYOUT if key not in ("uv","color")}}
        q.update(triangles=tri,uv=uv,color=color[src])
        return q


def parts_for_horse(rig,body,skin_path):
    s=load(skin_path);p=s["rest_base_points"].astype(float);t=s["rest_triangles"].astype(np.int64);w=s["rest_weights"].astype(float)
    if w.shape!=(len(p),len(rig.names)):raise ValueError("skin source rig count mismatch")
    w=ss.tight_joints(rig,p,w,body);k,v=top4(w);bone,bt,bj=bones_for_horse(rig)
    dark=np.clip(np.maximum((.115-p[:,1])/.02,0),0,1);color=np.array([.80,.765,.72])*(1-dark[:,None])+np.array([.17,.14,.12])*dark[:,None]
    dynamic=dict(reference=p,fullw=w,bone=bone,rig=rig,body=body)
    yield authored_skin(make_part("skin",s["rest_effort0_points"],s["rest_effort1_points"],t,k,v,color,**dynamic))
    yield make_part("fascia",s["rest_support0_points"],s["rest_support1_points"],t,k,v,np.tile([.70,.70,.74],(len(p),1)),**dynamic)
    g=load(CAP/"kat2_layer_review/layer_geometry.npz");base=load(CAP/"kat2_layer_review/base_fixed.npz");mw=(base["weights"][g["refs"]]*g["bary"][...,None]).sum(1);count=len(g["rest0"]);mw=ss.tight_joints(rig,g["rest0"].astype(float),np.vstack([mw,mw])[:count],body)
    # Current viewer draws true outer KAT2 shell faces, not hidden interior
    # faces. Compact only unused inner vertices; triangle indices stay same.
    n=int(g["outer_count"]);on=(g["triangles"]<n).all(1);mt=g["triangles"][on];group=np.zeros(n,int);group[mt.ravel()]=np.repeat(g["triangle_group"][on],3)
    p0=g["rest0"][:n].astype(float);p1=g["rest1"][:n].astype(float);mw=mw[:n];k,v=top4(mw);mix=np.mod((group%20)*12./255.*20.*.37,1.)
    color=np.array([.50,.10,.085])*(1-mix[:,None])+np.array([.68,.19,.14])*mix[:,None]
    yield make_part("muscle",p0,p1,mt,k,v,color,reference=p0,fullw=mw,bone=bone,rig=rig,body=body,flux=False)
    k,v=one(bj);yield make_part("bone",bone,bone,bt,k,v,np.tile([.90,.85,.72],(len(bone),1)),rig=rig,body=body)
    ep,et,ej=eyes_for_horse(rig,body);k,v=one(ej);yield make_part("eye",ep,ep,et,k,v,np.tile([.03,.02,.018],(len(ep),1)),rig=rig,body=body)


def string(f,s):
    b=s.encode("ascii");assert 0<len(b)<=128;f.write(struct.pack("<I",len(b)));f.write(b)


def write_part(f,p):
    start=f.tell();n=len(p["p0"]);t=p["triangles"];string(f,p["name"]);f.write(struct.pack("<III",n,t.size,int(p["dynamic"])))
    np.asarray(t,dtype="<u4",order="C").tofile(f)
    for key,lanes,dt in LAYOUT:
        if not p["dynamic"] and key in ("p1","n1","effort","flesh","abdominal"):continue
        # Independent flat planes: each vector lane is contiguous.
        np.ascontiguousarray(p[key].T,dtype=dt).tofile(f)
    return {"vertices":n,"triangles":len(t),"bytes":f.tell()-start,"dynamic":p["dynamic"],"max_weight_sum_error":float(abs(p["weights"].sum(1)-1).max())}


def bake(species,out,skin_path):
    if species!="horse":raise ValueError("cinematic_anatomy_source_not_baked_for_species: "+species)
    start=time.perf_counter();rig=bv.Recorder(json.loads((rm.ASSETS/f"rigs/{species}.json").read_text("utf8")));body=json.loads((rm.ASSETS/f"bodies/{species}.json").read_text("utf8"));
    if body["rig"]!=species:raise ValueError("cinematic anatomy rig identity")
    expected=rig_table(rig);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix(out.suffix+".tmp");summary={}
    try:
        with tmp.open("wb") as f:
            f.write(MAGIC);f.write(struct.pack("<I",VERSION));string(f,species);f.write(struct.pack("<II",len(expected),len(PARTS)))
            for name,parent,rest in expected:
                string(f,name);f.write(struct.pack("<i3f",parent,*rest))
            for p in parts_for_horse(rig,body,skin_path):
                summary[p["name"]]=write_part(f,p);print(p["name"],json.dumps(summary[p["name"]]),flush=True)
        if tuple(summary)!=PARTS:raise ValueError("incomplete cinematic anatomy parts")
        os.replace(tmp,out)
    except Exception:
        # Do not destroy an already working binary on a failed bake.
        if tmp.is_file():tmp.unlink()
        raise
    with out.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    result=dict(path=str(out),version=VERSION,species=species,joints=len(expected),parts=summary,file_bytes=out.stat().st_size,sha256=h.hexdigest(),elapsed_s=time.perf_counter()-start)
    print("BAKE",json.dumps(result),flush=True);return result


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--species",default="horse");ap.add_argument("--out",type=Path);ap.add_argument("--skin",type=Path,default=CAP/"onb1b_review/kas2_viewer.npz");a=ap.parse_args()
    bake(a.species,a.out or rm.ASSETS/"cinematic"/(a.species+".rtanat"),a.skin)
