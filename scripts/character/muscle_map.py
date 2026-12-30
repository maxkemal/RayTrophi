"""KAT-2 stage 1: explicitly authored closed curves projected to original skin.

No nearest muscle classification, no automatic geodesic segmentation, no
mesh mutation, volume, extrusions or layer stage. Each curve supplies its
signed continuous projection distance; a data-authored overlap ordering
clips only intersecting projected supports (e.g. posterior/side views).
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import body_topology as bt
import body_cage as bc
import body_viewer as bv
import rig_motion as rm
from muscle_layer import RayTree

GREY=np.array([.60,.62,.64])


def unit(x):
    return x/np.maximum(1e-15,np.linalg.norm(x,axis=-1,keepdims=True))


def smoothstep(x):
    v=np.clip(x,0.,1.)
    return v*v*(3-2*v)


def projection(view,points):
    return points[:,[2,0]] if view=="top" else points[:,[0,1]] if view in ("rear","front") else points[:,[2,1]]


def periodic_curve(rig,spec,n=192):
    knots=np.array([rig.rest[k["joint"].format(side="left")]+np.asarray(k["local_mm"])*.001
                    for k in spec["curve"]])
    xyz=projection(spec["view"],knots);xyz=np.vstack([xyz,xyz[0]])
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    if np.min(np.diff(t))<1e-7:raise ValueError("Duplicate projected curve point "+spec["id"])
    t/=t[-1];spline=CubicSpline(t,xyz,axis=0,bc_type="periodic")
    sample=spline(np.arange(n)/n)
    tangent=spline(np.arange(n)/n,1)
    closure=float(np.linalg.norm(spline(0,1)-spline(1,1)))
    e=unit(np.roll(sample,-1,axis=0)-sample)
    max_turn=float(np.max(np.degrees(np.arccos(np.clip(np.sum(e*np.roll(e,-1,axis=0),axis=1),-1,1)))))
    # Strict segment crossing test; adjacent edges are not crossings.
    a=sample;b=np.roll(sample,-1,axis=0);d=b-a
    cross=lambda x,y:x[...,0]*y[...,1]-x[...,1]*y[...,0]
    v=a[None]-a[:,None]
    den=cross(d[:,None],d[None])
    with np.errstate(divide="ignore",invalid="ignore"):
        u=cross(v,d[None])/den;w=cross(v,d[:,None])/den
    ij=(np.arange(n)[:,None]-np.arange(n)[None])%n
    intersections=int(np.sum((u>1e-8)&(u<1-1e-8)&(w>1e-8)&(w<1-1e-8)&(abs(den)>1e-14)&(ij>1)&(ij<n-1))//2)
    return sample,dict(closure_tangent_error=closure,self_intersections=intersections,
                       max_sample_turn_deg=max_turn,min_spline_speed=float(np.linalg.norm(tangent,axis=1).min()))


def signed_distance(points,polygon,reach):
    """True distance to densely sampled periodic spline segments; sign is
    inside by crossing parity. No per-face labels or edge-following distance.
    Only physically close 2-D points need evaluating."""
    out=np.full(len(points),-1.,float)
    lo=polygon.min(0)-reach;hi=polygon.max(0)+reach
    active=np.flatnonzero(np.all((points>=lo)&(points<=hi),axis=1))
    a=polygon;b=np.roll(polygon,-1,axis=0);d=b-a;d2=np.sum(d*d,axis=1)
    for ids in np.array_split(active,max(1,int(np.ceil(len(active)/512)))):
        if not len(ids):continue
        p=points[ids];delta=p[:,None]-a[None]
        u=np.clip(np.einsum("nsi,si->ns",delta,d)/np.maximum(d2,1e-18),0,1)
        distance=np.linalg.norm(delta-u[:,:,None]*d[None],axis=2).min(axis=1)
        y=p[:,1:2];x=p[:,0:1]
        with np.errstate(divide="ignore",invalid="ignore"):
            intercept=a[None,:,0]+(y-a[None,:,1])*(b[None,:,0]-a[None,:,0])/(b[None,:,1]-a[None,:,1])
        crossing=((a[None,:,1]>y)!=(b[None,:,1]>y))&(x<intercept)
        inside=np.count_nonzero(crossing,axis=1)%2!=0
        out[ids]=np.where(inside,distance,-distance)
    return out


def smooth_normals(p,q,edges):
    n=unit(bc.normals(p,q));old=n.copy();a,b=edges.T;deg=np.bincount(edges.ravel(),minlength=len(p))
    for _ in range(3):
        v=np.zeros_like(n)
        np.add.at(v,a,n[b]);np.add.at(v,b,n[a])
        n=unit(.5*old+.22*n+.28*v/np.maximum(1,deg[:,None]))
    return n


def quad_tri(q):
    return np.vstack((q[:,[0,1,2]],q[:,[0,2,3]])).astype(np.int32)


class MuscleMap:
    def __init__(self,rig,body,spec=None,mesh=None):
        self.rig=rig
        species=body.get("id","horse")
        self.spec=spec or json.loads((rm.ASSETS/f"anatomy/{species}_muscle_map.json").read_text("utf8"))
        self.limits=self.spec.get("projection_limits",{})
        if self.spec["schema"]!="raytrophi.muscle_map.v1":raise ValueError("unsupported map")
        self.mesh=mesh if mesh is not None else (bt.make(rig,body) if species=="horse" else bc.make(rig,body))
        self.p=np.asarray(self.mesh["points"]);self.q=np.asarray(self.mesh["faces"],int)
        self.t=quad_tri(self.q);self.edges=np.unique(np.sort(np.stack([self.q,np.roll(self.q,-1,axis=1)],axis=2).reshape(-1,2),axis=1),axis=0)
        self.normals=smooth_normals(self.p,self.q,self.edges)
        dist,self.mirror=cKDTree(self.p).query(self.p*[-1,1,1])
        if dist.max()>1e-7:raise ValueError("original cage not symmetric")
        self.left=np.flatnonzero(self.p[:,0]>=-1e-9)
        self.lp=self.p[self.left];self.ln=self.normals[self.left]
        self.visibility=self._visibility()

    def _visibility(self):
        p=self.lp;tree=RayTree(self.p,self.t)
        o=p.copy();o[:,0]=1.0;d=np.zeros_like(o);d[:,0]=-1
        side_hit=1-tree.first(o,d,2.)
        side=np.maximum(0,side_hit-p[:,0])
        o=p.copy();o[:,2]=-1.6;d=np.zeros_like(o);d[:,2]=1
        rear_hit=-1.6+tree.first(o,d,4.)
        rear=np.maximum(0,p[:,2]-rear_hit)
        o=p.copy();o[:,2]=2.;d=np.zeros_like(o);d[:,2]=-1
        front_hit=2.-tree.first(o,d,4.)
        front=np.maximum(0,front_hit-p[:,2])
        # Inner left thigh: rays start near sagittal plane, toward left limb,
        # not through the contralateral body. Midline vertices not eligible.
        o=p.copy();o[:,0]=.001;d=np.zeros_like(o);d[:,0]=1
        inner_hit=.001+tree.first(o,d,1.)
        inner=np.maximum(0,p[:,0]-inner_hit)
        return {"side":side,"rear":rear,"inner":inner,"front":front}

    def _margin(self,item):
        view=item["view"];poly,stats=periodic_curve(self.rig,item)
        p=self.lp;n=self.ln
        margin=signed_distance(projection(view,p),poly,.03)
        vis=item.get("visibility_mm",20)*.001
        margin=np.minimum(margin,vis-self.visibility[view])
        # Optional authored depth interval clips occluders in the same projection (e.g. tail).
        if "depth_bounds_mm" in item:
            axis=2 if view in ("front","rear") else 1 if view=="top" else 0
            low,high=np.asarray(item["depth_bounds_mm"])*.001
            margin=np.minimum.reduce([margin,p[:,axis]-low,high-p[:,axis]])
        if view=="inner":
            # View direction, not an arbitrary group label: external-facing
            # side vertices cannot receive an inner thigh patch. A real gap
            # to the lateral ray's nearest surface is required as well.
            margin=np.minimum.reduce([margin,(-n[:,0]-.12)*.04,
                                      self.visibility["side"]-self.limits.get("medial_lateral_gap_m",.014),self.limits.get("inner_x_max_m",.145)-p[:,0],p[:,0]-self.limits.get("inner_x_min_m",.018)])
        if view=="rear":
            margin=np.minimum.reduce([margin,(-n[:,2]+.22)*.04,p[:,0]-self.limits.get("rear_x_min_m",.020)])
        if view=="front":
            margin=np.minimum(margin,(n[:,2]+.18)*.06)
        return margin,stats

    def layer_fields(self):
        """Authored signed fields for geometry, not the phase-1 owner IDs.
        Positive side of contours is eligible; bare masks are independently hard.
        The explicit 5mm join allowance is applied before visibility clipping."""
        q=self.q;fn=unit(self.normals[q].mean(axis=1));fc=self.p[q].mean(axis=1)
        belly=self.spec["bare_belly"];z=np.asarray(belly["bounds_mm"]["z"])*.001;y=np.asarray(belly["bounds_mm"]["y"])*.001
        belly_faces=(fc[:,2]>=z[0])&(fc[:,2]<=z[1])&(fc[:,1]>=y[0])&(fc[:,1]<=y[1])&(fn[:,1]<=belly["normal_y_max"])
        belly_v=np.zeros(len(self.p),bool);belly_v[q[belly_faces].ravel()]=True
        belly_v|=belly_v[self.mirror]
        bare=np.full(len(self.left),-1.,float)
        for item in self.spec["bare_curves"]:bare=np.maximum(bare,self._margin(item)[0])
        all_groups=sorted(self.spec["groups"],key=lambda g:g["priority"])
        left=[]
        for item in all_groups:
            poly,_=periodic_curve(self.rig,item)
            raw=signed_distance(projection(item["view"],self.lp),poly,.06)+item.get("join_mm",0)*.001
            m,_=self._margin(item);m=m+item.get("join_mm",0)*.001
            # At visible chart plateaus many muscles share exactly the same
            # visibility-distance value. Preserve sign, but retain authored
            # contour depth in the positive score so a finite-area tie is
            # impossible (no overlapping sheets at plateau equality).
            m=np.where(m>0,np.minimum(raw,m+np.maximum(raw,0)*.35),m)
            # Keep allowance away from the exact eye projection and exposed
            # bare bones. Eye exclusion is geometry, not renderer masking.
            if item["id"]=="masseter_group":
                e=np.asarray(self.limits.get("eye_yz_m",[1.7498,1.1301]));d=np.linalg.norm(self.lp[:,[1,2]]-e,axis=1)-self.limits.get("eye_clearance_m",.033)
                m=np.minimum(m,d)
            m=np.minimum(m,-bare)
            m[belly_v[self.left]]=-.02
            m=np.where(m>0,m*(1+.06*raw/(abs(raw)+.015)+item["priority"]*1e-6),m)
            left.append(np.maximum(m,-.060))
        full=np.full((len(self.p),len(all_groups)),-.060)
        full[self.left]=np.column_stack(left);full[self.mirror[self.left]]=full[self.left]
        return all_groups,full,belly_faces

    def bake(self):
        nq=self.q;fn=unit(self.normals[nq].mean(axis=1));fc=self.p[nq].mean(axis=1)
        belly=self.spec["bare_belly"];z=np.asarray(belly["bounds_mm"]["z"])*.001;y=np.asarray(belly["bounds_mm"]["y"])*.001
        belly_faces=(fc[:,2]>=z[0])&(fc[:,2]<=z[1])&(fc[:,1]>=y[0])&(fc[:,1]<=y[1])&(fn[:,1]<=belly["normal_y_max"])
        belly_v=np.zeros(len(self.p),bool);belly_v[nq[belly_faces].ravel()]=True
        belly_v|=belly_v[self.mirror]
        bare=np.full(len(self.left),-1.,float);curve_stats={}
        for item in self.spec["bare_curves"]:
            m,s=self._margin(item);bare=np.maximum(bare,m);curve_stats["bare:"+item["id"]]=s
        all_groups=sorted(self.spec["groups"],key=lambda g:g["priority"])
        raw=[];mar=[]
        for item in all_groups:
            v,stats=self._margin(item);curve_stats[item["id"]]=stats
            v=np.minimum(v,-bare);v[belly_v[self.left]]=-1.
            raw.append(v)
        raw=np.column_stack(raw)
        # Explicit, authored order is used only to trim mutually projected
        # closed curves at lateral/posterior/inner joins. Outside earlier
        # curves remains a negative signed distance; inside is EXCLUDED.
        # This creates a grey taper on either side of the very same curve.
        prior=np.full(len(self.left),-1.,float)
        for j,item in enumerate(all_groups):
            geom=np.minimum(raw[:,j],-prior)
            # Smooth positive weights never overlap. No nearest-group
            # winner assignment or graph/geodesic flood is used.
            mar.append(smoothstep(geom/(item["fade_mm"]*.001)))
            prior=np.maximum(prior,raw[:,j])
        weights=np.zeros((len(self.p),len(all_groups)),float)
        weights[self.left]=np.column_stack(mar);weights[self.mirror[self.left]]=weights[self.left]
        palette=np.array([item["color"] for item in all_groups])
        rgb=GREY[None]*(1-weights.sum(axis=1,keepdims=True))+weights@palette
        names=np.array([item["id"] for item in all_groups])
        val=dict(points=self.p.astype(np.float32),triangles=self.t.astype(np.int32),
                 colors=rgb.astype(np.float32),groups=names,weights=weights.astype(np.float32),
                 owner=np.where(weights.max(axis=1)>0,weights.argmax(axis=1),-1).astype(np.int32))
        # Independent connectivity on the original game edge graph, one side.
        # NEVER modify or heal disconnected islands in the checker.
        left_nodes=np.full(len(self.p),-1,int);left_nodes[self.left]=np.arange(len(self.left))
        e=left_nodes[self.edges];e=e[(e>=0).all(axis=1)];a,b=e.T
        graph=coo_matrix((np.ones(2*len(e)),(np.r_[a,b],np.r_[b,a])),shape=(len(self.left),len(self.left))).tocsr()
        per={}
        for j,name in enumerate(names):
            ids=np.flatnonzero(weights[self.left,j]>0)
            if len(ids):
                n,labels=connected_components(graph[ids][:,ids],directed=False)
                sizes=sorted(np.bincount(labels).tolist(),reverse=True)
            else:n=0;sizes=[]
            per[name]=dict(left_vertices=len(ids),components=int(n),component_sizes=sizes,peak=float(weights[self.left,j].max()))
        color_belly=int(np.count_nonzero(np.any(weights[nq[belly_faces]].sum(axis=2)>0,axis=1)))
        sem_idx=int(np.where(names=="semimembranosus")[0][0])
        sm_side=int(np.count_nonzero((weights[self.left,sem_idx]>0)&(self.visibility["side"]<self.limits.get("medial_lateral_gap_m",.014))))
        metrics=dict(groups=len(names),vertices=len(self.p),triangles=len(self.t),
                     overlap_vertices=int(np.count_nonzero((weights>0).sum(axis=1)>1)),
                     raw_projection_overlap_left_vertices=int(np.count_nonzero((raw>0).sum(axis=1)>1)),
                     belly_faces=int(belly_faces.sum()),painted_belly_faces=color_belly,
                     mirror_error=float(np.max(abs(weights-weights[self.mirror]))),
                     disconnected_groups=[k for k,v in per.items() if v["components"]!=1],
                     empty_groups=[k for k,v in per.items() if v["left_vertices"]==0],
                     self_intersections=sum(x["self_intersections"] for x in curve_stats.values()),
                     max_closure_tangent_error=max(x["closure_tangent_error"] for x in curve_stats.values()),
                     max_sample_turn_deg=max(x["max_sample_turn_deg"] for x in curve_stats.values()),
                     semimembranosus_lateral_visible_vertices=sm_side,
                     painted_vertices=int(np.count_nonzero(weights.max(axis=1)>0)))
        return val,metrics,per,curve_stats


def reference_mesh(path):
    """Load the pinned original AĞ-1 skin, even after body_topology evolves."""
    with np.load(path,allow_pickle=False) as z:
        p=z["points"].astype(float);t=z["triangles"].astype(int)
    n=len(t)//2
    if len(t)%2 or not np.array_equal(t[:n,0],t[n:,0]) or not np.array_equal(t[:n,2],t[n:,1]):
        raise ValueError("reference is not the original paired quad-triangle ordering")
    return dict(points=p,faces=np.c_[t[:n],t[n:,2]])


def run(output=None,reference=None,species="horse"):
    start=time.perf_counter()
    rig=bv.Recorder(json.loads((rm.ASSETS/f"rigs/{species}.json").read_text("utf8")))
    body=json.loads((rm.ASSETS/f"bodies/{species}.json").read_text("utf8"))
    model=MuscleMap(rig,body,mesh=reference_mesh(reference) if reference else None);data,metrics,per,curves=model.bake()
    if output:
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(output,**data)
    metrics["elapsed_s"]=time.perf_counter()-start
    print("per group",json.dumps(per),flush=True);print("curve stats",json.dumps(curves),flush=True)
    print("metrics",json.dumps(metrics),flush=True)
    return metrics


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path);ap.add_argument("--reference",type=Path);ap.add_argument("--species",default="horse");args=ap.parse_args()
    run(args.out,args.reference,args.species)
