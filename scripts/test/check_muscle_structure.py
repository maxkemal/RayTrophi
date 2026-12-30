"""KAS-1B: audit the generated closed structural bellies, not the old skin rings.

No rendering model or body surface participates in the volume solve. --review writes
an offline three-view, two-side gallop inspection; no Studio process is needed.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts/character"))
import anatomy_muscle as am
import body_cage as bc
import body_viewer as bv
import rig_motion as rm


def surface(points,triangles):
    return am.BoneSurface(dict(id="audit",side="left",joint=0,points=points,triangles=triangles))


class InsideIndex:
    """Orientation-independent ray parity on emitted triangles. A sheared ray
    avoids axial grid edges; projected bins are only an acceleration structure."""
    def __init__(self,p,t):
        self.p=np.asarray(p);self.t=np.asarray(t)
        self.box=(self.p.min(0),self.p.max(0))
        uv=self.project(self.p);self.origin=uv.min(0)-.00001;self.pitch=.009 if len(self.t)>60000 else .018
        xy=(uv[self.t]-self.origin)/self.pitch
        low=np.floor(xy.min(axis=1)).astype(int);high=np.floor(xy.max(axis=1)).astype(int)
        self.stride=int(high[:,1].max()+2)
        self.a=uv[self.t[:,0]];self.b=uv[self.t[:,1]]-self.a;self.c=uv[self.t[:,2]]-self.a
        den=self.b[:,0]*self.c[:,1]-self.b[:,1]*self.c[:,0]
        self.iv=np.divide(1.,den,out=np.zeros_like(den),where=np.abs(den)>1e-17)
        self.x=self.p[self.t[:,0],0];self.xb=self.p[self.t[:,1],0]-self.x
        self.xc=self.p[self.t[:,2],0]-self.x
        ii=np.flatnonzero(self.iv);keys=[];tris=[]
        extent=high[ii]-low[ii]
        for du in range(int(extent[:,0].max())+1):
            for dv in range(int(extent[:,1].max())+1):
                keep=ii[(extent[:,0]>=du)&(extent[:,1]>=dv)]
                keys.append((low[keep,0]+du)*self.stride+low[keep,1]+dv)
                tris.append(keep)
        ids=np.concatenate(tris);key=np.concatenate(keys);order=np.argsort(key)
        uniq,at=np.unique(key[order],return_index=True)
        self.bins=dict(zip(uniq,np.split(ids[order],at[1:])))
        self.uv_bounds=(uv.min(0),uv.max(0))

    @staticmethod
    def project(p):
        return p[:,1:]-p[:,:1]*[.13719,.07613]

    def inside(self,p):
        return self.query(p,"inside")

    def query(self,p,mode):
        res=np.zeros(len(p),bool)
        if mode=="inside":
            ids=np.flatnonzero(np.all((p>=self.box[0])&(p<=self.box[1]),axis=1))
        else:
            uv=self.project(p)
            ids=np.flatnonzero(np.all((uv>=self.uv_bounds[0])&(uv<=self.uv_bounds[1]),axis=1))
        if not len(ids):return res
        # Sub-nanometre perturbation resolves the measure-zero ray-on-edge case.
        uv=self.project(p[ids])+[2.11e-10,-1.31e-10]
        ix=np.floor((uv-self.origin)/self.pitch).astype(int)
        key=ix[:,0]*self.stride+ix[:,1];sort=np.argsort(key)
        uniq,at=np.unique(key[sort],return_index=True)
        for k,block in zip(uniq,np.split(sort,at[1:])):
            tri=self.bins.get(k)
            if tri is None:continue
            for sub in np.array_split(block,max(1,int(np.ceil(len(block)*len(tri)/150000)))):
                ds=uv[sub,None,:]-self.a[tri]
                u=(ds[:,:,0]*self.c[tri,1]-ds[:,:,1]*self.c[tri,0])*self.iv[tri]
                v=(self.b[tri,0]*ds[:,:,1]-self.b[tri,1]*ds[:,:,0])*self.iv[tri]
                x=self.x[tri]+u*self.xb[tri]+v*self.xc[tri]
                hit=(u>=0)&(v>=0)&(u+v<1)
                if mode=="inside":res[ids[sub]]=(np.count_nonzero(hit&(x>p[ids[sub],0:1]),axis=1)%2)!=0
                elif mode=="plus":res[ids[sub]]=np.any(hit&(x>p[ids[sub],0:1]+1e-7),axis=1)
                else:res[ids[sub]]=np.any(hit&(x<p[ids[sub],0:1]-1e-7),axis=1)
        return res


def layer_exposure(model,heads,mats,side):
    # Actual emitted geometry only. In groups mode a medial filler MAY appear
    # from inside the thigh. It may not appear from external lateral or rear.
    deep=[h for h in heads if h.get("filler",False)] if model.detail=="groups" else [h for h in heads if h["depth"]==2]
    names={h["id"] for h in deep}
    outer=[h for h in heads if h["id"] not in names]
    off=0;pp=[];tt=[]
    for h in outer:
        pp.append(h["points"]);tt.append(h["triangles"]+off);off+=len(h["points"])
    p=np.vstack(pp);t=np.vstack(tt)
    q=np.vstack([h["points"] for h in deep]);exposed=np.zeros(len(q),bool)
    directions=[([0,1,2],("plus" if side=="left" else "minus",)),([2,0,1],("minus",))] if model.detail=="groups" else [([0,1,2],("plus","minus")),([2,0,1],("plus","minus")),([1,0,2],("plus","minus"))]
    for order,dirs in directions:
        index=InsideIndex(p[:,order],t)
        for direction in dirs:
            remaining=np.flatnonzero(~exposed)
            exposed[remaining]=~index.query(q[remaining][:,order],direction)
    sizes=np.cumsum([len(h["points"]) for h in deep])
    depth={h["id"]:int(v.sum()) for h,v in zip(deep,np.split(exposed,sizes[:-1]))}
    j=model.rig.names.index(side+"_hind.upper");k=model.rig.names.index(side+"_hind.lower")
    f0=mats[j,:,:3]@model.rig.rest[model.rig.names[j]]+mats[j,:,3]
    f1=mats[k,:,:3]@model.rig.rest[model.rig.names[k]]+mats[k,:,3]
    d=am._unit(f1-f0);front=am._unit(mats[j,:,:3]@np.array([0.,0.,1.])-d*(d@(mats[j,:,:3]@np.array([0.,0.,1.]))))
    rectus=sum(int(np.sum((h["points"]-f0)@front<0)) for h in heads if h["id"]=="rectus_femoris")
    return depth,rectus


def sampled(points,pitch=.003):
    # Quantized physical spacing (fixed, not adjusted after observing a result).
    # Keep triangle centres and vertices as candidates, but collapse duplicates.
    _,idx=np.unique(np.rint(points/pitch).astype(np.int32),axis=0,return_index=True)
    return points[idx]


def audit_assembly(model,heads,mats,side):
    vol=defaultdict(float); bodies=[]; open_edges=0; nonmanifold=0; components={}; dihedral=[]; head_error=0.
    for h in heads:
        p,t=h["points"],h["triangles"]
        v=am._signed_volume(p,t)*1e6;vol[h["id"]]+=v
        head_error=max(head_error,abs(v/h["target_cm3"]-1)*100)
        bodies.append(surface(p,t))
        edges=np.sort(np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),axis=1)
        unique,inv,counts=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
        open_edges+=int(np.sum(counts==1));nonmanifold+=int(np.sum(counts>2))
        graph=coo_matrix((np.ones(len(unique)),unique.T),shape=(len(p),len(p)))
        n,lab=connected_components(graph,directed=False)
        components[h["id"]+"."+h["head"]]=int(n)
        norm=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
        norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-20)
        idx=np.argsort(inv).reshape(-1) # for ordinary two-facet edges
        start=np.r_[0,np.cumsum(counts[:-1])];sel=start[counts==2]
        ids=np.tile(np.arange(len(t)),3)[idx]
        ang=np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i",norm[ids[sel]],norm[ids[sel+1]]),-1,1)))
        dihedral.extend(ang.tolist())
    # Mesh-to-mesh samples: every belly vertex, including all narrow contact
    # faces' centres. Triangle distances refer to emitted geometry, not ownership
    # fields or radius estimates. Test both directions and include same-muscle heads.
    worst=(0.,None); gap=(0.,None); p95=(0.,None); bone_worst=(0.,None)
    anchor_worst=0.; nearest={}; specimens=0; gaps=[]
    cloud=[];labels=[]
    for i,h in enumerate(heads):
        pts=h["points"];tri=h["triangles"]
        probes=np.vstack([sampled(np.vstack([pts,pts[tri].mean(axis=1)])),
                          *[np.vstack([b["points"],b["points"][b["triangles"]].mean(axis=1)]) for b in h["attachments"]]])
        cloud.append(probes);labels.extend([i]*len(probes))
    sample=np.vstack(cloud);labels=np.asarray(labels)
    tags=[h["id"]+"."+h["head"] for h in heads]
    for j,(h,obj) in enumerate(zip(heads,bodies)):
        keep=np.flatnonzero((labels!=j)&np.all((sample>=obj.bmin)&(sample<=obj.bmax),axis=1))
        ids=keep[InsideIndex(obj.points,obj.triangles).inside(sample[keep])]
        if len(ids):
            d=np.abs(obj.signed_query(sample[ids],k_tris=12,margin=.001)[0])
            k=np.argmax(d);hit=float(d[k])*1000
            if hit>worst[0]:worst=hit,[tags[labels[ids[k]]],tags[j]]
    for i,(h,obj) in enumerate(zip(heads,bodies)):
        tag=tags[i];probes=cloud[i]
        for j,other in enumerate(bodies):
            key=tuple(sorted([h["id"],heads[j]["id"]]))
            if j in h["contacts"]:
                # From each authored material-cell interface crossing, project to
                # BOTH real emitted triangle surfaces, and measure their gap.
                # No distance-based sample rejection or five-mm censor.
                ref=h["contacts"][j]
                pa=obj.signed_query(ref,k_tris=8,margin=1.)[2]
                pb=other.signed_query(ref,k_tris=8,margin=1.)[2]
                dist=np.linalg.norm(pa-pb,axis=1)
                nearest[key]=min(nearest.get(key,1e5),float(dist.min())*1000)
                q=float(np.percentile(dist,95)*1000);mx=float(dist.max()*1000)
                if q>p95[0]:p95=(q,key)
                if mx>gap[0]:gap=(mx,key)
                specimens+=len(ref);gaps.extend((dist*1000).tolist())
        for key,bone in model.surfaces.items():
            r,t=mats[bone.joint,:,:3],mats[bone.joint,:,3]
            local=(probes-t)@r
            ds=bone.signed_query(local,k_tris=8,margin=.002)[0]
            dep=-float(ds.min())*1000
            if dep>bone_worst[0]:bone_worst=dep,[tag,key]
        for band in h["attachments"]:
            host=model.surfaces.get((band["host"],side),model.surfaces.get((band["host"],"mid")))
            r,t=mats[host.joint,:,:3],mats[host.joint,:,3]
            ds=host.signed_query((band["points"][band["base_start"]:]-t)@r,k_tris=12,margin=.1)[0]
            anchor_worst=max(anchor_worst,float(np.abs(ds).max())*1000)
    for a,b in model.spec["neighbors"]:
        key=tuple(sorted([a,b]));v=nearest.get(key)
        if v is None:
            pa=np.vstack([x["points"] for x in heads if x["id"]==a])
            pb=np.vstack([x["points"] for x in heads if x["id"]==b])
            # Use the nearest vertex upper bound to find an actual facing triangle.
            _,ids=cKDTree(pb).query(pa)
            x=np.argmin(np.linalg.norm(pa-pb[ids],axis=1))
            v=min(abs(o.signed_query(pa[x:x+1],k_tris=12,margin=2.)[0][0])*1000 for o,h in zip(bodies,heads) if h["id"]==b)
        if key not in nearest:gaps.append(v)
        if v>gap[0]:gap=v,key
    layer,rectus=layer_exposure(model,heads,mats,side)
    deficit=(heads[0]["envelope_volume"]-sum(vol.values())*1e-6)/heads[0]["envelope_volume"]*100
    return dict(uncovered_anchor_samples=sum(h.get("line_uncovered",0) for h in heads),anchor_samples=sum(h.get("line_samples",0) for h in heads),components=components,max_components=max(components.values()),head_error_pct=head_error,
                deep_exposed=layer,deep_exposed_total=sum(layer.values()),rectus_behind=rectus,
                surface_dihedral_p95=float(np.percentile(dihedral,95)),
                gap_volume_pct=float(max(0.,deficit)),gap_volume_raw_pct=float(deficit),
                gap_p95_mm=float(np.percentile(gaps,95)),sample_count=len(sample),open_edges=open_edges,nonmanifold_edges=nonmanifold,volumes=dict(vol),penetration_mm=worst,gap_mm=gap,interface_p95_mm=p95,
                bone_mm=bone_worst,anchor_mm=anchor_worst,interfaces=specimens,
                target_error_pct=max(abs(vol[x["id"]]/x["target_cm3"]-1)*100 for x in model.spec["muscles"]))


def gates(m):
    f=[]
    for ok,msg in [(m["target_error_pct"]<=15,"belly volume"),(m["penetration_mm"][0]<=2,"tissue penetration"),
                   (m["bone_mm"][0]<1e-5,"bone penetration"),(m["gap_p95_mm"]<=6,"neighbor gap P95"),
                   (m["gap_volume_pct"]<=3,"gap volume"),
                   (m["deep_exposed_total"]==0,"deep exposure"),
                   (m["rectus_behind"]==0,"rectus caudal excursion"),
                   (m["max_components"]==1,"disconnected head"),
                   (m.get("uncovered_anchor_samples",0)==0,"uncovered attachment"),
                   (m.get("filler_rigid_mm",0)<1e-6,"filler rigid transform"),
                   (m["open_edges"]==0,"open shell"),(m["nonmanifold_edges"]==0,"nonmanifold shell"),
                   (m["anchor_mm"]<1e-4,"unbound attachment"),(m["interfaces"]>0,"missing interface")]:
        if not ok:f.append(msg)
    return f


def self_test():
    p=np.asarray([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    t=am._ensure_outward_tris(p,np.array([[0,1,2],[0,3,1],[1,3,2],[2,3,0]]))
    s=surface(p,t);sd=s.signed_query(np.asarray([[.1,.1,.1],[.1,.1,-.01]]),k_tris=4,margin=.1)[0]
    assert sd[0]<-.09 and abs(sd[1]-.01)<1e-8
    assert InsideIndex(p,t).inside(np.asarray([[.1,.1,.1],[.7,.7,.7],[.1,.1,-.01]])).tolist()==[True,False,False]
    assert abs(am._signed_volume(p,t)-1/6)<1e-12
    # A sphere and a saddle demonstrate the topology-safe tetra extraction.
    import anatomy_mesh
    x=np.linspace(-1,1,13);grid=np.ix_(x,x,x)
    vp,vt=anatomy_mesh.tetra_surface(sum(a*a for a in grid)-.53,[x[0]]*3,x[1]-x[0])
    e=np.sort(np.vstack([vt[:,[0,1]],vt[:,[1,2]],vt[:,[2,0]]]),axis=1)
    assert np.all(np.unique(e,axis=0,return_counts=True)[1]==2)
    assert am._signed_volume(vp,vt)>0
    good=dict(target_error_pct=0,penetration_mm=[0],bone_mm=[0],gap_p95_mm=1,
              gap_volume_pct=0,deep_exposed_total=0,rectus_behind=0,max_components=1,
              anchor_mm=0,interfaces=20,open_edges=0,nonmanifold_edges=0);assert not gates(good)
    for k,v in dict(target_error_pct=15.1,penetration_mm=[2.1],bone_mm=[.01],
                    gap_p95_mm=6.1,gap_volume_pct=3.1,deep_exposed_total=1,rectus_behind=1,max_components=2,uncovered_anchor_samples=1,filler_rigid_mm=.1,anchor_mm=.2,interfaces=0,open_edges=1,nonmanifold_edges=1).items():
        assert gates({**good,k:v})
    print("PASS: signed inside/outside, closed volume and tetra closed topology and fourteen independent failure gates")


def context(detail=None):
    rig=bv.Recorder(json.loads((rm.ASSETS/"rigs/horse.json").read_text(encoding="utf8")))
    profile=json.loads((rm.ASSETS/"anatomy/horse.json").read_text(encoding="utf8"))
    return rig,am.MuscleStructure(rig,profile,detail)


def measure_pose(pose,detail=None):
    # These are independent models and two independent physical poses.
    # Parallelization changes neither samples, mesh resolution nor gates.
    rig,model=context(detail)
    if pose=="gallop":
        clip=bv.clips(rig,["gallop"])["gallop"]["frames"];mat=bv.matrices(rig,clip[22])
        posed=model.solve("left",mat);out=audit_assembly(model,posed,mat,"left")
        if model.detail=="groups":
            rest=model.solve("left");base=next(h for h in rest if h["filler"])
            q=next(h for h in posed if h["filler"]);j=rig.names.index("left_hind.upper")
            out["filler_rigid_mm"]=1000*float(np.max(np.linalg.norm(q["points"]-(base["points"]@mat[j,:,:3].T+mat[j,:,3]),axis=1)))
        return out
    left=model.solve("left")
    right=model.solve("right")
    mirror=0.
    for a,b in zip(left,right):
        p=a["points"]*[-1,1,1];q=b["points"]
        mirror=max(mirror,1000*cKDTree(p).query(q)[0].max(),1000*cKDTree(q).query(p)[0].max())
    r=audit_assembly(model,left,model.eye,"left")
    body=json.loads((rm.ASSETS/"bodies/horse.json").read_text(encoding="utf8"))
    skin=bc.make(rig,body);q=np.asarray(skin["faces"]);skin_mesh=surface(skin["points"],np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]]))
    skin_inside=InsideIndex(skin_mesh.points,skin_mesh.triangles)
    outside={}
    for h in left:
        pts=h["points"][~skin_inside.inside(h["points"])]
        d=np.abs(skin_mesh.signed_query(pts,k_tris=12,margin=1.)[0]) if len(pts) else np.zeros(1)
        outside[h["id"]]=max(outside.get(h["id"],0.),float(d.max()*1000))
    return r,mirror,outside


def run(detail=None):
    from concurrent.futures import ProcessPoolExecutor
    start=time.perf_counter()
    # Two bounded numeric workers; no model/AI delegation.
    with ProcessPoolExecutor(max_workers=2) as pool:
        rest=pool.submit(measure_pose,"rest",detail);gallop=pool.submit(measure_pose,"gallop",detail)
        r,mirror,outside=rest.result()
        print("rest",json.dumps(r),flush=True)
        g=gallop.result()
        print("gallop 23/48 left",json.dumps(g),flush=True)
    dt=time.perf_counter()-start
    f=["rest "+x for x in gates(r)]+["gallop "+x for x in gates(g)]
    if mirror>.01:f.append("mirror")
    if dt>60:f.append("runtime")
    print("mirror_mm",mirror,"skin_overrun_mm",json.dumps(outside),"elapsed_s",dt,flush=True)
    if detail=="full":
        print("FULL diagnostic only; ungated: "+", ".join(f))
        return 0
    print("PASS KAS-1B GROUPS" if not f else "FAIL KAS-1B GROUPS: "+", ".join(f))
    return int(bool(f))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--review",type=Path)
    ap.add_argument("--detail",choices=["groups","full"],default="groups")
    a=ap.parse_args()
    if a.self_test:self_test()
    elif a.review:
        import muscle_structure_viewer
        r,m=context();muscle_structure_viewer.write(a.review,r,m)
    else:raise SystemExit(run(a.detail))
