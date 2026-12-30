"""ÖNB-1B independent forelimb geometry review: actual shared-edge normals and
horizontal plane intersections against the frozen closed muscle/bone surfaces.
No post-subdivision vertex editing and no topology healing.
"""
import json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import body_cage as bc,body_topology as bt,rig_motion as rm,body_viewer as bv
ROOT=Path(__file__).resolve().parents[2];CAP=ROOT/"docs/dev/.captures";OUT=CAP/"onb1b_fore_review"
sys.path.insert(0,str(ROOT/"scripts/test"));import check_body_skeleton as sk
sys.path.insert(0,str(CAP/"kat2_review"));import render_map as renderer


def edge_metrics(p,t,w,rig):
    """Stable ROI per side at rest: all shared triangle edge midpoints in the
    actual inner/posterior forelimb window, not vertex deletion or sharpening.
    """
    p=np.asarray(p,dtype=float);t=np.asarray(t,int);q=p[t];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    edge=np.sort(np.vstack((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]])),axis=1);ids=np.tile(np.arange(len(t)),3);order=np.lexsort((edge[:,1],edge[:,0]));ee=edge[order];ii=ids[order];k=np.flatnonzero(np.all(ee[1:]==ee[:-1],1));e=ee[k];ang=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n[ii[k]],n[ii[k+1]]),-1,1)));c=p[e].mean(1);y=c[:,1];z=c[:,2];axis=.36+(.93-y)/.46*.08;out={}
    for side,sign in (("left",1),("right",-1)):
        x=c[:,0]*sign;fw=w[:,[i for i,n in enumerate(rig.names) if n.startswith(side+'_front.')]].sum(1)[e].mean(1);use=(y>=.60)&(y<=.95)&(x>=.08)&(x<=.29)&(z>=.24)&(z<=.65)&(fw>.5)&((x<.172)|(z<axis));a=ang[use]
        out[side]={"edge_count":len(a),"sharp_over30":int((a>30).sum()),"p95_deg":float(np.quantile(a,.95)),"max_deg":float(a.max()),"pass":bool((a>30).sum()<=35 and np.quantile(a,.95)<=7.)}
    return out


def slice_triangles(q,y):
    sel=(q[:,:,1].min(1)<y)&(q[:,:,1].max(1)>=y);q=q[sel];a=q.reshape(-1,3);b=q[:,[1,2,0]].reshape(-1,3);use=(a[:,1]>=y)!=(b[:,1]>=y);a=a[use];b=b[use];u=(y-a[:,1])/(b[:,1]-a[:,1]);return (a+(b-a)*u[:,None]).reshape(-1,2,3)[:,:,[0,2]],sel


def anatomy(rig):
    profile=json.loads((rm.ASSETS/"anatomy/horse_body.json").read_text("utf8"));bone=sk._build_body_bones(rig,profile);g=np.load(CAP/"kat2_layer_review/layer_geometry.npz");m=g['rest0'];out={}
    for side,offset,sign in (("left",0,1),("right",20,-1)):
        bb=[x for x in bone if x['side']==side and x['id'] in ('humerus','ulna','radius')];bp=np.vstack([x['points'] for x in bb]);btri=[x['points'][x['triangles']] for x in bb];mt=g['triangles'][np.isin(g['triangle_group'],[offset+i for i in (6,8,17,19)])];support=np.concatenate(btri+[m[mt]]);out[side]=(bp,support,sign)
    return out


def section_metrics(p,t,w,rig):
    """At each horizontal cut, intersect actual skin, bone and closed muscle
    triangles. Point-to-segment distances in x/z; each skin segment is sampled
    at its two endpoints and midpoint, reported as actual slice samples. The
    side/back sector includes any posterior sample; medial is the inner half.
    """
    p=np.asarray(p,float);q=p[t];out={}
    for side,(bp,support,sign) in anatomy(rig).items():
        samples=[];wi=[i for i,n in enumerate(rig.names) if n.startswith(side+'_front.')]
        for y in np.arange(.60,.851,.05):
            cloud,_=slice_triangles(support,y);ss,sel=slice_triangles(q,y);fw=w[t[sel]][:,:,wi].sum(2).mean(1);ss=ss[(fw>.5)&(ss[:,:,0].mean(1)*sign>0)];pts=np.vstack([ss[:,0],ss[:,1],ss.mean(1)]);a,b=cloud.transpose(1,0,2);d=b-a;mins=[]
            for block in np.array_split(pts,max(1,int(np.ceil(len(pts)/256)))):
                v=block[:,None]-a[None];h=np.clip(np.einsum('nki,ki->nk',v,d)/np.maximum(1e-15,np.sum(d*d,1)),0,1);mins.extend(np.linalg.norm(v-h[:,:,None]*d[None],axis=2).min(1)*1000)
            dist=np.asarray(mins);near=bp[abs(bp[:,1]-y)<.015][:,[0,2]];c=(near.max(0)+near.min(0))/2;x=(pts[:,0]-c[0])*sign;z=pts[:,1]-c[1];outer=x>=0;back=z<0;smax=float(max(dist[outer|back]));imax=float(max(dist[~outer]));card={k:float(max(dist[v])) if v.any() else None for k,v in zip(("lateral","posterior","medial","anterior"),(x>=abs(z),-z>=abs(x),-x>=abs(z),z>=abs(x)))};samples.append(dict(y_m=round(float(y),2),points=len(pts),outer_back_max_mm=smax,medial_max_mm=imax,pass_outer=smax<=20,pass_medial=imax<=35,cardinal_sector_max_mm=card))
        out[side]=samples
    return out


def dense(m):
    p,w,q,_=bc.subdivide(m['points'],m['weights'],np.asarray(m['faces']).tolist());q=np.asarray(q);return p,w,np.vstack((q[:,[0,1,2]],q[:,[0,2,3]]))


def run():
    start=time.perf_counter();r=bv.Recorder(json.loads((rm.ASSETS/'rigs/horse.json').read_text('utf8')));b=json.loads((rm.ASSETS/'bodies/horse.json').read_text('utf8'));old=np.load(CAP/'kaval1_review/base.npz');op,ow,ot=dense(old);m=bt.make(r,b);p,w,t=dense(m);outside=lambda a:(a[:,1]>1.19)|(a[:,1]<.45)|(a[:,2]<.12)|(a[:,2]>.76);same=len(p)==len(op) and np.array_equal(t,ot)
    stats=dict(topology_equal=bool(same),vertices=len(p),triangles=len(t),old_edge=edge_metrics(op,ot,ow,r),new_edge=edge_metrics(p,t,w,r),old_sections=section_metrics(op,ot,ow,r),new_sections=section_metrics(p,t,w,r),outside_max_mm=float(max(cKDTree(p).query(op[outside(op)])[0].max(),cKDTree(op).query(p[outside(p)])[0].max())*1000))
    OUT.mkdir(parents=True,exist_ok=True);np.savez_compressed(OUT/'base.npz',points=m['points'],faces=m['faces'],triangles=np.vstack((m['faces'][:,[0,1,2]],m['faces'][:,[0,2,3]])),weights=m['weights']);np.savez_compressed(OUT/'dense_reference.npz',points=p,triangles=t,weights=w)
    colors=np.tile([.79,.73,.67],(len(p),1));models=[renderer.mesh(dict(points=z,triangles=x,colors=np.tile([.79,.73,.67],(len(z),1)))) for z,x in ((op,ot),(p,t))]
    for name,d in (('side',(1,0,0)),('front_under',(.6,-.5,1.0))):
        rot=renderer.camera(d);fr=renderer.fit(models,[rot],800);im=[renderer.render(x,rot,fr) for x in models];canvas=Image.new('RGB',(2*im[0].width+1,im[0].height),(105,110,118));canvas.paste(im[0],(0,0));canvas.paste(im[1],(im[0].width+1,0));canvas.save(OUT/f'rest_{name}_old_new.png')
    stats['elapsed_s']=time.perf_counter()-start;(OUT/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n','utf8');print(json.dumps(stats,indent=2),flush=True)

if __name__=='__main__':run()
