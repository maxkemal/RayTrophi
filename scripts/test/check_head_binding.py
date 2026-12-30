
"""ÖNB-1B skull ownership audit: real body_cage.make, real actions.

For species lacking a cranium mesh, the optional probe reports the rig's
head contact sphere surfaces as a proxy, not an anatomical skull.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"character"))
import rig_motion as rm
import rig_actions as ra
import body_cage as bc
import anatomy_mesh as am


def skin(rig,p,w,pose):
    pos,world=pose["pos"],pose["world"]
    a=np.array([np.c_[world[j],pos[j]-world[j]@rig.rest[j]] for j in rig.names])
    M=(w@a.reshape(-1,12)).reshape(-1,3,4)
    return np.einsum("nij,nj->ni",M[:,:,:3],p)+M[:,:,3],M


def flips(p,tri,p1,M):
    a,b,c=p[tri].transpose(1,0,2)
    x,y,z=p1[tri].transpose(1,0,2)
    n0=np.cross(b-a,c-a)
    n1=np.cross(y-x,z-x)
    ref=np.einsum("nij,nj->ni",M[tri,:,:3].mean(1),n0)
    return int((np.einsum("ij,ij->i",n1,ref)<=0).sum())


def inside(points,tri,axis):
 u,v=(axis+1)%3,(axis+2)%3; a,b,c=tri.transpose(1,0,2)
 x1,y1=b[:,u]-a[:,u],b[:,v]-a[:,v];x2,y2=c[:,u]-a[:,u],c[:,v]-a[:,v]; det=x1*y2-y1*x2
 lo=tri[:,:,[u,v]].min(1);hi=tri[:,:,[u,v]].max(1)
 coords=points[:,[u,v]];lower=coords.min(0);width=np.maximum((coords.max(0)-lower)/20,1e-5)
 grid=np.floor((coords-lower)/width).astype(int);groups,inv=np.unique(grid,return_inverse=True,axis=0)
 out=np.zeros(len(points),bool)
 for i,g in enumerate(groups):
  ids=np.flatnonzero(inv==i); pt=points[ids];low=lower+g*width;high=low+width
  take=(abs(det)>1e-12)&(lo<=high+1e-10).all(1)&(hi>=low-1e-10).all(1)
  if not take.any():continue
  dx=pt[:,u,None]-a[None,take,u];dy=pt[:,v,None]-a[None,take,v]
  bu=(dx*y2[take]-dy*x2[take])/det[take];bv=(x1[take]*dy-y1[take]*dx)/det[take]
  hit=(bu>=0)&(bv>=0)&(bu+bv<=1)
  at=a[None,take,axis]*(1-bu-bv)+b[None,take,axis]*bu+c[None,take,axis]*bv
  out[ids]=((hit&(at>pt[:,axis,None])).sum(1)%2)==1
 return out
def distance(point,tri):
 a,b,c=tri.transpose(1,0,2);ab=b-a;ac=c-a;ap=point-a;n=np.cross(ab,ac);nn=(n*n).sum(1)
 proj=ap-(ap*n).sum(1)[:,None]*n/np.maximum(nn,1e-30)[:,None]
 v0=(ab*ab).sum(1);v1=(ab*ac).sum(1);v2=(ac*ac).sum(1);d0=(proj*ab).sum(1);d1=(proj*ac).sum(1);den=v0*v2-v1*v1
 u=(d0*v2-d1*v1)/np.maximum(den,1e-30);v=(v0*d1-v1*d0)/np.maximum(den,1e-30)
 d=np.full(len(a),np.inf);ok=(u>=0)&(v>=0)&(u+v<=1)&(den>1e-30);d[ok]=abs((ap[ok]*n[ok]).sum(1))/np.sqrt(nn[ok])
 for x,y in ((a,b),(b,c),(c,a)):
  e=y-x;s=np.clip(((point-x)*e).sum(1)/np.maximum((e*e).sum(1),1e-30),0,1);d=np.minimum(d,np.linalg.norm(point-x-e*s[:,None],axis=1))
 return d.min()
def protrude(points,posed,tri):
 triangles=posed[tri]
 mask=~inside(points,triangles,0);outside=points[mask]
 if len(outside):outside=outside[~inside(outside,triangles,1)]
 if not len(outside):return 0.,0
 tree=cKDTree(posed);d=tree.query(outside)[0]
 # True surface nearest distances, highest upper bound first; remaining
 # candidates whose vertex distance is below the current best cannot exceed it.
 order=np.argsort(-d);cent=triangles.mean(1);rad=np.linalg.norm(triangles-cent[:,None],axis=2).max();tt=cKDTree(cent);best=0
 for k in order:
  if d[k]<=best+1e-10:break
  ids=tt.query_ball_point(outside[k],d[k]+rad+1e-10)
  if ids:best=max(best,distance(outside[k],triangles[ids]))
 return best*1000,len(outside)

def probes(rig,name):
    anatomical=rm.ASSETS/f"anatomy/{name}_body.json"
    if anatomical.exists():
        profile=json.loads(anatomical.read_text(encoding="utf8"))
        result={}
        for bone,joint in (("cranium","head"),("mandible","jaw")):
            spec=next((b for b in profile["bones"] if b["id"]==bone),None)
            if spec is not None:
                p=am.mesh(spec)[0]*.001+rig.rest[joint]
                result[bone]=(joint,p[::8],len(p))
        if result:
            return result
    # Contact envelopes are deliberately allowed to be bigger than bone.
    # Compare their exposure, never call it a skull measurement.
    n=48
    i=np.arange(n)+.5
    y=1-2*i/n
    a=i*np.pi*(3-np.sqrt(5))
    d=np.c_[np.sqrt(1-y*y)*np.cos(a),y,np.sqrt(1-y*y)*np.sin(a)]
    result={}
    for j,o,r in rig.body+rig.limb:
        if j in ("head","jaw","head.tip"):
            points=rig.rest[j]+np.array(o)+r*d
            result.setdefault(j,[]).append(points)
    return {f"contact_proxy.{j}":(j,np.vstack(parts),n*len(parts)) for j,parts in result.items()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--species",default="")
    parser.add_argument("--full-horse",action="store_true")
    parser.add_argument("--probe",action="store_true",help="Measure true skull/mandible where provided, otherwise contact proxies")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result={}
    start=time.monotonic()
    for path in sorted((rm.ASSETS/"bodies").glob("*.json")):
        body=json.loads(path.read_text(encoding="utf8"))
        if body.get("format")!="raytrophi.body" or body.get("plan")!="quadruped":
            continue
        name=body["id"]
        if args.species and name not in args.species.split(","):
            continue
        begin=time.monotonic()
        rig=rm.Rig(json.loads((rm.ASSETS/f"rigs/{body['rig']}.json").read_text(encoding="utf8")))
        old=bc.make(rig,{k:v for k,v in body.items() if k!="head_band"})
        active=body["head_band"]["enabled"]
        new=bc.make(rig,{**body,"head_band":{**body["head_band"],"enabled":True}})
        p=old["points"];w0=old["weights"];w1=new["weights"];f=np.asarray(old["faces"])
        assert np.array_equal(p,new["points"]) and np.array_equal(f,new["faces"])
        assert np.isfinite(w1).all() and (w1>=0).all()
        assert (w1>0).sum(1).max()<=4 and abs(w1.sum(1)-1).max()<1e-12
        if not active:
            base=bc.make(rig,body)
            assert all(np.array_equal(base[k],old[k]) for k in ("points","faces","weights"))
        ids=[rig.names.index(n) for n in ("head","jaw")]
        special=[i for i,n in enumerate(rig.names) if "ear" in n or "lid" in n or "eye" in n]
        length=np.linalg.norm(rig.rest["head.tip"]-rig.rest["head"])
        de=(p-rig.rest["head"])/length
        roi=(de[:,2]>.05/.578)&(de[:,2]<.15/.578)&(abs(de[:,0])>.03)&(de[:,1]>-.60)&(w0[:,special].sum(1)<.01)&(w1[:,special].sum(1)<.01)
        before=w0[roi][:,ids].sum(1)
        after=w1[roi][:,ids].sum(1)
        core=w0[:,special].sum(1)>.99
        out=dict(active=active,default_disabled_bit_equal=(not active),rest_geometry_equal=True,vertices=len(p),cheek_samples=int(roi.sum()),
                 head_jaw_before=np.quantile(before,[.05,.5]).tolist(),
                 head_jaw_after=np.quantile(after,[.05,.5]).tolist(),
                 exact_head_jaw_before=int((before>1-1e-12).sum()),exact_head_jaw_after=int((after>1-1e-12).sum()),
                 special_delta=float(np.max(abs(w1[:,special]-w0[:,special]))),
                 special_core_count=int(core.sum()),special_core_delta=float(np.max(abs(w0[core][:,special]-w1[core][:,special]),initial=0)),
                 actions={})
        head=[rig.names.index(k) for k in ("neck.2","neck.3","head","jaw","head.tip")]+special
        all_tri=np.vstack((f[:,[0,1,2]],f[:,[0,2,3]]))
        keep=(w0[:,head].sum(1)[all_tri].min(1)>.8)|(w1[:,head].sum(1)[all_tri].min(1)>.8)
        use,idx=np.unique(all_tri[keep],return_inverse=True)
        tri=idx.reshape(-1,3); pp=p[use]
        names=("graze","drink","neigh","head_shake") if name in ("horse","red_deer") else ("snap","hold_shake","lunge_bite","roll")
        act=ra.actions(rig)
        targets=probes(rig,name) if args.probe else {}
        print(name,"cheek p05/med",np.round(out["head_jaw_before"],3),"->",np.round(out["head_jaw_after"],3),"active",active,flush=True)
        for nm in names:
            poses=ra.solve(rig,act[nm])
            frames=np.arange(len(poses)) if name=="horse" and args.full_horse else np.unique(np.linspace(0,len(poses)-1,15).round().astype(int))
            probe_count = 5 if targets and all(k.startswith("contact_proxy.") for k in targets) else 11
            probe_frames=set(np.unique(np.linspace(0,len(poses)-1,probe_count).round().astype(int)))
            table=[];bone_rows={k:[] for k in targets}
            sample = np.union1d(frames, np.asarray(sorted(probe_frames),dtype=int)) if targets else frames
            for i in sample:
                pose=poses[i]
                if i in frames:
                    q0,M0=skin(rig,pp,w0[use],pose)
                    q1,M1=skin(rig,pp,w1[use],pose)
                    table.append([int(i),flips(pp,tri,q0,M0),flips(pp,tri,q1,M1)])
                if targets and i in probe_frames:
                    q0,_=skin(rig,p,w0,pose)
                    q1,_=skin(rig,p,w1,pose)
                    for bone,(joint,sam,total) in targets.items():
                        R=pose["world"][joint];O=pose["pos"][joint]
                        a=protrude(sam,(q0-O)@R+rig.rest[joint],all_tri)
                        b=protrude(sam,(q1-O)@R+rig.rest[joint],all_tri)
                        bone_rows[bone].append([int(i),a[0],b[0],a[1],b[1]])
            A=np.array(table)
            action=dict(frames=len(poses),sampled_frames=len(table),max_flips_before=int(A[:,1].max()),max_flips_after=int(A[:,2].max()),
                        max_frame_increase=int((A[:,2]-A[:,1]).max()),sum_before=int(A[:,1].sum()),sum_after=int(A[:,2].sum()),frame_rows=table)
            if targets:
                action["probes"]={k:dict(samples=len(targets[k][1]),total_points=targets[k][2],rows=rows) for k,rows in bone_rows.items()}
            out["actions"][nm]=action
            print(nm,"flips",action["max_flips_before"],"->",action["max_flips_after"],"increase",action["max_frame_increase"],
                  "probe peak", {k:np.array(v)[:,1:3].max(0).round(2).tolist() for k,v in bone_rows.items()},flush=True)
        out["seconds"]=time.monotonic()-begin
        result[name]=out
    elapsed=time.monotonic()-start
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(dict(species=result,seconds=elapsed),indent=2),encoding="utf8")
    active_fail=[name+"/"+k for name,v in result.items() if v["active"] for k,a in v["actions"].items() if a["max_frame_increase"]>0]
    print("elapsed",round(elapsed,2),"active flip gate FAIL",active_fail,flush=True)
    raise SystemExit(1 if active_fail else 0)


if __name__=="__main__":
    main()
