"""KAVAL-1.4: rebase frozen KAT-2B fields/old KAS-2 viewer endpoints.

GÖZ-1 corrected current AĞ-1 source is authoritative. Equal coordinates
use the unique mutual source vertex (indices may differ); changed vertices
use a same-side old surface triangle with actual barycentric interpolation.
The repaired eye is never re-deformed by an old solution. This is VIEWER
TRANSFER ONLY, not a new physical KAS-2 solve.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts/character"))
import body_cage as bc
import body_topology as bt
import body_viewer as bv
import rig_motion as rm
import muscle_skin_layer as skin_layer


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def tri(q):
    q=np.asarray(q);return np.vstack((q[:,[0,1,2]],q[:,[0,2,3]])).astype(np.int32)


def final_weights(rig,p,w,body):
    w=bc.tight_joints(rig,p,w,body)
    # Exact body_cage normalization, after final AĞ-1 refit/subdivision.
    cutoff=np.sort(w,axis=1)[:,-5]
    w=np.maximum(w-cutoff[:,None],0)
    return w/w.sum(axis=1,keepdims=True)


def closest_triangle(q,xyz):
    """True closest point/barycentrics for each supplied triangle candidate.
    Orthogonal face projection if interior; otherwise exact segment closest.
    """
    a,b,c=xyz.transpose(2,0,1,3)
    ab=b-a;ac=c-a;ap=q[:,None,:]-a
    aa=np.sum(ab*ab,axis=-1);bb=np.sum(ab*ac,axis=-1);cc=np.sum(ac*ac,axis=-1)
    x=np.sum(ap*ab,axis=-1);y=np.sum(ap*ac,axis=-1)
    det=aa*cc-bb*bb;safe=np.maximum(det,1e-24)
    u=(cc*x-bb*y)/safe;v=(aa*y-bb*x)/safe
    bary=np.stack([1-u-v,u,v],axis=-1)
    pp=np.sum(bary[:,:,:,None]*xyz,axis=2)
    d=np.sum((pp-q[:,None,:])**2,axis=-1)
    valid=(det>1e-22)&(bary.min(axis=-1)>=0.)
    d=np.where(valid,d,np.inf)
    # Boundary segments in canonical barycentric orientation.
    for i,j in ((0,1),(1,2),(2,0)):
        v=xyz[:,:,j]-xyz[:,:,i]
        t=np.clip(np.sum((q[:,None,:]-xyz[:,:,i])*v,axis=-1)/np.maximum(np.sum(v*v,axis=-1),1e-22),0,1)
        point=xyz[:,:,i]+t[:,:,None]*v
        dd=np.sum((point-q[:,None,:])**2,axis=-1);take=dd<d
        bb=np.zeros_like(bary);bb[:,:,i]=1-t;bb[:,:,j]=t
        bary=np.where(take[:,:,None],bb,bary);d=np.minimum(d,dd)
    return bary,np.sqrt(d)


def rotate_normal(v,src,dst):
    """Minimal proper rotation transporting source normal to destination
    normal. Stable for parallel/near opposite normals. The physical
    new-eye protection takes precedence over any old displacement.
    """
    src=unit(src);dst=unit(dst);axis=np.cross(src,dst)
    c=np.clip(np.sum(src*dst,axis=-1),-1,1)
    # Rodrigues in cross-product form, no normalization near zero angle.
    out=v+np.cross(axis,v)+np.cross(axis,np.cross(axis,v))/np.maximum((1+c)[:,None],1e-7)
    bad=c<-.98
    out[bad]=(np.sum(v[bad]*src[bad],axis=1)[:,None])*dst[bad]
    return out


def source_map(old,ot,new,nt):
    index=cKDTree(old);dist,nearest=index.query(new)
    _,reverse=cKDTree(new).query(old)
    exact=(dist<=1e-6)&(reverse[nearest]==np.arange(len(new)))
    src=np.repeat(nearest[:,None],3,axis=1)
    bary=np.zeros((len(new),3));bary[:,0]=1
    project=dist.copy();changed=np.flatnonzero(~exact)
    normals_old=unit(bc.normals(old,np.c_[ot[:len(ot)//2],ot[len(ot)//2:,2]]))
    normals_new=unit(bc.normals(new,np.c_[nt[:len(nt)//2],nt[len(nt)//2:,2]]))
    tp=old[ot];center=tp.mean(1);face_n=unit(np.cross(tp[:,1]-tp[:,0],tp[:,2]-tp[:,0]));tree=cKDTree(center)
    for start in range(0,len(changed),768):
        ids=changed[start:start+768];q=new[ids]
        _,cand=tree.query(q,k=min(48,len(ot)));xyz=tp[cand]
        b,d=closest_triangle(q,xyz)
        closest=np.sum(b[:,:,:,None]*xyz,axis=2)
        dot=np.sum(face_n[cand]*normals_new[ids,None,:],axis=2)
        # No jump across the sagittal seam, into an opposing folded surface,
        # or through a thin neighboring limb. Actual closest triangle
        # distance is primary; a small orientation preference resolves ties.
        side=(q[:,0,None]*closest[:,:,0]>=-2e-6)
        score=d+.0025*(1-dot)+np.where(side,0.,.10)
        take=np.argmin(score,axis=1);kk=np.arange(len(ids))
        src[ids]=ot[cand[kk,take]];bary[ids]=b[kk,take]
        project[ids]=d[kk,take]
    if np.any(abs(bary.sum(1)-1)>1e-9) or bary.min()<-1e-9:raise ValueError("invalid actual barycentric map")
    return src,bary,exact,project,normals_old,normals_new


def eye_mask(p,t,eye):
    """Protect all vertices of both faces of any edge measured inside the
    accepted 7cm eye audit; a slight one-ring collar ensures the exact
    new triangle normals, not only exact vertex centers, are preserved."""
    q=p.copy();q[:,0]=abs(q[:,0]);dist=np.linalg.norm(q-eye,axis=1)
    e=np.sort(np.stack([t,np.roll(t,-1,axis=1)],axis=-1).reshape(-1,2),axis=1)
    fid=np.repeat(np.arange(len(t)),3)
    center=p[e].mean(1);center[:,0]=abs(center[:,0])
    near=np.linalg.norm(center-eye,axis=1)<.07
    locked=dist<=.07;locked[t[fid[near]].ravel()]=True
    inner=max(.07,float(dist[locked].max()))
    outer=max(.11,inner+.025)
    x=np.clip((dist-inner)/(outer-inner),0,1)
    gain=x*x*(3-2*x);gain[locked]=0.
    return locked,gain,dist,inner,outer


def edge_audit(p,t,eye):
    x=p[t];fn=unit(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]))
    e=np.sort(np.stack([t,np.roll(t,-1,axis=1)],axis=-1).reshape(-1,2),axis=1)
    fid=np.repeat(np.arange(len(t)),3);o=np.lexsort((e[:,1],e[:,0]));e=e[o];fid=fid[o]
    _,start,c=np.unique(e,axis=0,return_index=True,return_counts=True);k=start[c==2]
    pos=p[e[k]].mean(1);pos[:,0]=abs(pos[:,0]);sel=np.linalg.norm(pos-eye,axis=1)<.07
    angle=np.degrees(np.arccos(np.clip(np.sum(fn[fid[k]]*fn[fid[k+1]],axis=1),-1,1)))
    a=angle[sel]
    return dict(edges=int(sel.sum()),max_deg=float(a.max()),above90=int((a>90).sum()),
                above45=int((a>45).sum()),above25=int((a>25).sum()))


def run(out):
    start=time.perf_counter();CAP=ROOT/"docs/dev/.captures";out=Path(out)
    oldbase_path=CAP/"kat2_layer_review/base_fixed.npz";frozen_path=CAP/"kat2b_review/layer_compare.npz";viewer_path=CAP/"kas2_review/kas2_viewer.npz"
    physical_path=CAP/"kat2_layer_review/layer_geometry.npz"
    paths=(oldbase_path,frozen_path,viewer_path,physical_path)
    digest={p.name+str(i):hashlib.sha256(p.read_bytes()).hexdigest() for i,p in enumerate(paths)}
    rig=bv.Recorder(json.loads((rm.ASSETS/"rigs/horse.json").read_text("utf8")))
    body=json.loads((rm.ASSETS/"bodies/horse.json").read_text("utf8"))
    if not hasattr(bc,"tight_joints"):raise RuntimeError("KAVAL source not ready")
    coarse=bt.make(rig,body)
    cp=np.asarray(coarse["points"],float);cq=np.asarray(coarse["faces"],int)
    cw=final_weights(rig,cp,coarse["weights"],body)
    new,nw,nq,_=bc.subdivide(cp,cw,cq.tolist());new=np.asarray(new,float)
    nw=final_weights(rig,new,nw,body);nq=np.asarray(nq,int);nt=tri(nq)
    with np.load(oldbase_path,allow_pickle=False) as z:
        old,_,oq,_=bc.subdivide(z["points"].astype(float),z["weights"].astype(float),z["faces"].tolist())
    ot=tri(oq);old=np.asarray(old,float)
    with np.load(frozen_path,allow_pickle=False) as z:fr={k:z[k] for k in ("rest_base_points","rest_triangles","rest_effort025_points","rest_effort1_points")}
    with np.load(viewer_path,allow_pickle=False) as z:vi={k:z[k] for k in z.files}
    if not np.array_equal(ot,fr["rest_triangles"]) or not np.array_equal(ot,vi["rest_triangles"]):
        raise ValueError("archive topology mismatch")
    if max(np.max(abs(old-fr["rest_base_points"])),np.max(abs(old-vi["rest_base_points"])))>2e-6:
        raise ValueError("archive geometry mismatch")
    source,bary,exact,project,on,nn=source_map(old,ot,new,nt)
    eye=np.asarray(body["eye"]["center"]);locked,gain,dist,inner,outer=eye_mask(new,nt,eye)
    old_n=unit(np.sum(on[source]*bary[:,:,None],axis=1))
    changed=~exact
    base32=new.astype(np.float32)
    direct=exact&(gain==1)
    def carry(value,source_base,under=False):
        d=np.asarray(value,float)-np.asarray(source_base,float)
        v=np.sum(d[source]*bary[:,:,None],axis=1)
        v[changed]=rotate_normal(v[changed],old_n[changed],nn[changed])
        result=new+v*gain[:,None]
        if under:
            # Viewer-only thin skin-facing support under repaired eye. The
            # old folded physical support is not imported into this area.
            tissues=skin_layer.tissue_maps(rig,new,model_spec)
            inset=np.minimum(tissues["skin"]+tissues["fat"],.0025)
            result+=-nn*((1-gain)*inset)[:,None]
        else:
            result[locked]=new[locked]
        return result.astype(np.float32)
    model_spec=json.loads((rm.ASSETS/"anatomy/horse_muscle_map.json").read_text("utf8"))["skin_layer"]
    transfer_frozen=dict(rest_base_points=base32,rest_weights=nw,rest_triangles=nt,
        rest_effort025_points=carry(fr["rest_effort025_points"],fr["rest_base_points"]),
        rest_effort1_points=carry(fr["rest_effort1_points"],fr["rest_base_points"]),
        eye_protected=locked,eye_gain=gain.astype(np.float32))
    transfer_view=dict(rest_base_points=base32,rest_weights=nw,rest_triangles=nt,
        rest_effort0_points=carry(vi["rest_effort0_points"],vi["rest_base_points"]),
        rest_effort1_points=carry(vi["rest_effort1_points"],vi["rest_base_points"]),
        rest_support0_points=carry(vi["rest_support0_points"],vi["rest_base_points"],True),
        rest_support1_points=carry(vi["rest_support1_points"],vi["rest_base_points"],True))
    eye_metrics={key:edge_audit(transfer_view[key].astype(float),nt,eye) for key in ("rest_base_points","rest_effort0_points","rest_effort1_points")}
    eye_metrics["old_rest_base"]=edge_audit(vi["rest_base_points"].astype(float),ot,eye)
    eye_metrics["old_rest_effort0"]=edge_audit(vi["rest_effort0_points"].astype(float),ot,eye)
    eye_metrics["old_rest_effort1"]=edge_audit(vi["rest_effort1_points"].astype(float),ot,eye)
    delta_eye=max(float(np.linalg.norm(transfer_view[k][locked]-base32[locked],axis=1).max()*1000)
                  for k in ("rest_effort0_points","rest_effort1_points"))
    direct_error={}
    for data,orig,ks in ((transfer_frozen,fr,("rest_effort025_points","rest_effort1_points")),
                         (transfer_view,vi,("rest_effort0_points","rest_effort1_points"))):
        for k in ks:
            x=data[k][direct].astype(float)-base32[direct].astype(float)
            v=orig[k][source[direct,0]].astype(float)-orig["rest_base_points"][source[direct,0]].astype(float)
            direct_error[("frozen/" if data is transfer_frozen else "viewer/")+k]=float(np.linalg.norm(x-v,axis=1).max(initial=0)*1000)
    unchanged=all(hashlib.sha256(p.read_bytes()).hexdigest()==digest[p.name+str(i)] for i,p in enumerate(paths))
    metrics=dict(type="viewer-only transferred solved endpoints; not re-solved",
        source_archives_unchanged=unchanged,coarse_vertices=len(cp),coarse_quads=len(cq),dense_vertices=len(new),
        dense_triangles=len(nt),exact_mutual_vertices=int(exact.sum()),barycentric_vertices=int(changed.sum()),
        direct_unattenuated_vertices=int(direct.sum()),max_real_surface_projection_mm=float(project.max()*1000),
        projection_p95_mm=float(np.percentile(project,95)*1000),
        exact_coordinate_threshold_mm=.001,source_direct_displacement_errors_mm=direct_error,
        same_old_dense_topology=bool(np.array_equal(nt,ot)),protected_eye_vertices=int(locked.sum()),
        protection_inner_mm=1000*inner,protection_outer_mm=1000*outer,
        protected_eye_displacement_mm=delta_eye,eye_metrics=eye_metrics,
        exact_core_weights=True,coarse_weight_sum_error=float(abs(cw.sum(1)-1).max()),
        dense_weight_sum_error=float(abs(nw.sum(1)-1).max()),coarse_max_influences=int((cw>1e-12).sum(1).max()),
        dense_max_influences=int((nw>1e-12).sum(1).max()),
        elapsed_s=time.perf_counter()-start)
    if delta_eye!=0 or not unchanged or metrics["dense_max_influences"]>4:
        raise ValueError("KAVAL rebase hard data gate failed")
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"base.npz",points=cp,faces=cq,triangles=tri(cq),weights=cw)
    np.savez_compressed(out/"frozen.npz",**transfer_frozen)
    np.savez_compressed(out/"kas2_viewer.npz",**transfer_view)
    np.savez_compressed(out/"source_map.npz",source_refs=source,source_bary=bary,source_exact=exact,
        projection_distance_m=project,eye_protected=locked,eye_gain=gain)
    (out/"eye_rebase_measured.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")
    print(json.dumps(metrics,ensure_ascii=False),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=ROOT/"docs/dev/.captures/kaval1_review")
    args=ap.parse_args();run(args.out)
