"""HISTORICAL ARCHIVE ONLY — KAS-2 uses muscle_layer.FrozenBulge and check_skin_layer.py. Do not call this alternative as the active skin solver.
KAT-2B surface-only candidate. New volume fitting and map edits prohibited.
The only input is the frozen KAT-2 skin and its existing anatomical fields.
"""
import numpy as np
from scipy.spatial import cKDTree
import body_cage as bc
import muscle_map as mm
import muscle_landmark_relief as old
from muscle_lower_relief import lower_fields
from muscle_bulge_profile import bulge_profile


def rib_mask(model,p,mirror):
    """Mask diagonal ribs caudal to the actual latissimus outline in side view."""
    spec=next(g for g in model.map.spec["groups"] if g["id"]=="latissimus_group")
    poly,_=mm.periodic_curve(model.rig,spec)
    # projection side is (z,y); inspect explicit projection instead of relying
    # on a guessed screen orientation.
    q=p.copy(); q[:,0]=abs(q[:,0]); yz=mm.projection("side",q)
    # identify coordinate containing z from the projection contract
    zcol=int(np.argmax(np.abs(mm.projection("side",np.array([[0.,0.,1.]]))[0])))
    ycol=1-zcol; yy=yz[:,ycol]; zz=yz[:,zcol]
    end=np.roll(poly,-1,axis=0); bound=np.full(len(p),np.inf)
    for a,b in zip(poly,end):
        if abs(a[ycol]-b[ycol])<1e-12:continue
        t=(yy-a[ycol])/(b[ycol]-a[ycol]); good=(t>=0)&(t<=1)
        bound[good]=np.minimum(bound[good],a[zcol]+t[good]*(b[zcol]-a[zcol]))
    found=np.isfinite(bound); d=np.zeros(len(p));d[found]=bound[found]-zz[found]
    mask=old.smooth(d/.045)*old.smooth((yy-poly[:,ycol].min())/.045)*old.smooth((poly[:,ycol].max()-yy)/.045)
    return .5*(mask+mask[mirror])


def face_normals(p,t):
    x=p[t];return old.unit(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]))


def edge_pairs(t):
    e=np.sort(np.stack([t,np.roll(t,-1,axis=1)],axis=2).reshape(-1,2),axis=1)
    f=np.repeat(np.arange(len(t)),3); order=np.lexsort((e[:,1],e[:,0])); e=e[order];f=f[order]
    _,start,count=np.unique(e,axis=0,return_index=True,return_counts=True); k=start[count==2]
    return e[k],f[k],f[k+1]


def cap(d,limit=.02):
    return d*np.minimum(1,limit/np.maximum(np.linalg.norm(d,axis=1),1e-12))[:,None]


def sym_vec(v,mirror):
    return .5*(v+v[mirror]*np.array([-1.,1.,1.]))


def regularize(base,d,tri,graph,mirror=None,sharp_gate=True):
    """A single constrained scalar candidate: suppress only newly sharp or
    inverted neighbourhoods, then diffuse displacement at those vertices.
    Base sharp edges (e.g. hoof and eye) are not part of the new-edge constraint.
    """
    e,f0,f1=edge_pairs(tri); n0=face_normals(base,tri)
    dot=np.sum(n0[f0]*n0[f1],axis=1); cos25=np.cos(np.deg2rad(25.))
    good=dot>=cos25; a,b,w,total=graph; d=d.copy(); initial=None; hist=[]
    for _ in range(14):
        fn=face_normals(base+d,tri); flipped=np.sum(fn*n0,axis=1)<=0
        sharp=good&(np.sum(fn[f0]*fn[f1],axis=1)<cos25) if sharp_gate else np.zeros(len(f0),bool)
        hist.append([int(flipped.sum()),int(sharp.sum())]);
        if not (flipped.any() or sharp.any()):break
        marked=np.zeros(len(base)); marked[e[sharp].ravel()]=1;marked[tri[flipped].ravel()]=1
        # Affected face one-ring (not globally reducing major domes).
        marked=np.maximum(marked,np.bincount(np.r_[a,b],weights=np.r_[w*marked[b],w*marked[a]],minlength=len(base))/np.maximum(total,1e-12))
        avg=np.column_stack([np.bincount(np.r_[a,b],weights=np.r_[w*d[b,i],w*d[a,i]],minlength=len(base))/np.maximum(total,1e-12) for i in range(3)])
        blend=np.minimum(1,marked*1.15)[:,None]
        # Local attenuation is stronger at the violating edge, avoids thin
        # degenerate-face flips rather than redefining the threshold.
        d=(1-.64*blend)*d+.50*blend*avg
        if mirror is not None:d=sym_vec(d,mirror)
    return cap(d),hist


def bone_clearance(model,base,d,tri,mat,mirror=None):
    """Correct real outside-skin penetration only. SDF gradient points out of
    bone. Uses all skin vertices + triangle centroids, no inner-volume refit.
    Correction is capped relative to the original skin and stays reportable.
    """
    e,_,_=edge_pairs(tri); refs=np.vstack([tri,e[:,[0,1,1]]]); bary=np.vstack([np.full((len(tri),3),1/3),np.tile([.5,.25,.25],(len(e),1))]);
    # Centroid and all unique edge midpoints, vertices are evaluated separately.
    for _ in range(3):
        p=base+d; centers=np.einsum("ni,nij->nj",bary,p[refs]); pts=np.vstack([p,centers]); sd=model.bones.evaluate(pts,mat)
        bad=np.flatnonzero(sd<-.00065)
        if not len(bad):break
        x=pts[bad]; eps=.0004; axes=np.eye(3)*eps
        grad=np.column_stack([(model.bones.evaluate(x+a,mat)-model.bones.evaluate(x-a,mat))/(2*eps) for a in axes]); grad=old.unit(grad)
        shift=grad*np.minimum(.007,-sd[bad]+.00025)[:,None]
        accum=np.zeros_like(p); cnt=np.zeros(len(p)); direct=bad<len(p)
        accum[bad[direct]]=shift[direct];cnt[bad[direct]]=1
        ids=refs[bad[~direct]-len(p)]; sh=shift[~direct]
        for k in range(3):
            np.add.at(accum,ids[:,k],sh);np.add.at(cnt,ids[:,k],1)
        d=cap(d+accum/np.maximum(cnt[:,None],1.))
        if mirror is not None:d=sym_vec(d,mirror)
    return cap(d)


def apply(model,arrays,matrices):
    rest=arrays["rest_base_points"].astype(float); tri=arrays["rest_triangles"].astype(int); half=len(tri)//2
    faces=np.c_[tri[:half],tri[half:,2]]; field=old.fields(model,rest,faces); mirror=field["mirror"]; ff=field["features"]; graph=field["graph"]
    height,group_report=bulge_profile(model,rest,faces,field)
    assert height.shape==(len(rest),) and np.isfinite(height).all() and (height>=-1e-8).all()
    rib_end=rib_mask(model,rest,mirror); new_j,new_s,new_c=lower_fields(model,rest,bc.normals(rest,faces),mirror,old.bone_rows)
    lower=np.maximum(new_j,new_s)-new_c; old_lower=ff["lower_joint_bones"]+ff["lower_shaft"]-ff["lower_channel"]
    union=field["fascia"]["union"]; retain=field["fascia"]["retain"]
    # Rib attenuation is restricted to ribs *behind* latissimus. Keep fascia's
    # smoothing/retention and permit no isolated explicit muscle-border trench.
    thin=field["thin"]*rib_end
    under=height-thin*np.maximum(height-.003,0)
    under=under*(1-union)+union*retain*old.graph_smooth_scalar(under,graph,8)
    muscle=under*field["distal"]; rib=ff["ribs"]*rib_end
    # Only non-muscle anatomical creases; explicit old seam trenches are
    # intentionally absent. Adjacent domes define natural intervening valleys.
    bone=rib+ff["scapula"]*.75+ff["hip"]*.80+np.maximum(new_j,new_s)
    crease=np.maximum.reduce([.7*ff["patella"],.7*ff["median"],new_c]); crease*=1-np.square(union)
    total=muscle+bone-crease
    total=.5*(total+total[mirror]);report={"peak_data_mm":model.map.spec["appearance_relief"]["kat2b_peak_mm"],"profiles":group_report,
        "lower_peaks_mm":dict(joint=float(new_j.max()*1000),shaft_tendon=float(new_s.max()*1000),channel=float(new_c.max()*1000)),
        "rib_peak_mm":float(rib.max()*1000),"rib_mask_nonzero":int((rib_end>0).sum()),"distal_muscle_mm":float(muscle[field["distal"]<1e-4].max()*1000),"poses":{}}
    for pose,mat in zip(("rest","gallop"),matrices):
        base=arrays[pose+"_base_points"].astype(float); n=old.unit(bc.normals(base,faces)); mir=mirror if pose=="rest" else None
        # At quarter effort preserve prior appearance. Replace only lower
        # bone cue, rib spill and any unsafe outer vertices.
        for effort in ("025","1"):
            key=pose+"_effort"+effort+"_points"; previous=arrays[key].astype(float)
            if effort=="025":
                d=previous-base+n*(lower-old_lower+(rib-ff["ribs"])*.32)[:,None]
            else:d=n*total[:,None]
            if mir is not None:d=sym_vec(d,mir)
            d=cap(d);d=bone_clearance(model,base,d,tri,mat,mir)
            hist=[]
            d,hist=regularize(base,d,tri,graph,mir,sharp_gate=(effort=="1"))
            d=cap(d); arrays[key]=(base+d).astype(np.float32)
            report["poses"][pose+"/"+effort]={"maximum_mm":float(np.linalg.norm(d,axis=1).max()*1000),"changed_from_kat2_mm":float(np.linalg.norm(base+d-previous,axis=1).max()*1000),"constraint_history":hist}
    return report
