"""ÖNB-1 frozen-order transfer and offline geometry audit (no engine build).

The anatomical shells are never repartitioned. The base quad connectivity and
all frozen vertex references survive; endpoints are transferred by local shape
chart relative to the exact subdivided new base, not a new physical KAS solve.
"""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
import rig_motion as rm, body_viewer as bv, body_cage as bc, soft_swing as ss
ROOT=Path(__file__).resolve().parents[2]; CAP=ROOT/"docs/dev/.captures"
OUT=CAP/"onb1_review"; OLD=CAP/"kaval1_review"
sys.path.insert(0,str(ROOT/"scripts/test"));import check_body_skeleton as sk
import anatomy_mesh as am
sys.path.insert(0,str(CAP/"kat2_review"));import render_map as renderer


def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def norm(p,t):
    q=p[t];return np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])


def flip_count(p,b,t):
    a=norm(p,t);c=norm(b,t);valid=np.linalg.norm(a,axis=1)*np.linalg.norm(c,axis=1)>1e-20
    return int(np.sum((np.einsum("ij,ij->i",a,c)<0)&valid))


def volume_patch(p,t,origin):
    x=p[t]-origin
    return abs(float(np.einsum("ij,ij->i",x[:,0],np.cross(x[:,1],x[:,2])).sum()/6))


def skin4(p,w,mat):
    """Actual four-influence LBS; same bones/weights, double precision audit."""
    ind=np.argsort(w,axis=1)[:,-4:];v=np.take_along_axis(w,ind,axis=1);v/=np.maximum(v.sum(1,keepdims=True),1e-12)
    out=np.zeros_like(p)
    for k in range(4):out+=v[:,k,None]*(np.einsum("nij,nj->ni",mat[ind[:,k],:,:3],p)+mat[ind[:,k],:,3])
    return out


def transfer(rig,body):
    base,frozen,viewer=(load(OLD/n) for n in ("base.npz","frozen.npz","kas2_viewer.npz")); oldp=base["points"];w0=base["weights"]
    q=base["faces"];bp=bc.front_attachment_shape(rig,oldp,w0,body,q)
    dense,dw,faces,_=bc.subdivide(bp,w0,q.tolist());old_dense=viewer["rest_base_points"].astype(float);w=viewer["rest_weights"]
    t=bc.quad_tri(np.asarray(faces)) if hasattr(bc,"quad_tri") else np.vstack((np.asarray(faces)[:,[0,1,2]],np.asarray(faces)[:,[0,2,3]]))
    if not np.array_equal(t,viewer["rest_triangles"]):raise ValueError("ONB topology changed")
    if len(dense)!=len(old_dense):raise ValueError("ONB vertex count changed")
    warped=bc.front_attachment_shape(rig,old_dense,w,body);base_delta=dense-old_dense;eye=frozen["eye_protected"]
    for d in (frozen,viewer):
        for key in list(d):
            if key.endswith("_points") and key!="rest_base_points":
                v=d[key].astype(float);a=bc.front_attachment_shape(rig,v,w,body)-warped+dense
                a[eye]=v[eye];a=bc.attachment_normal_guard(v,a,t,body["front_attachment_shape"]);d[key]=a.astype(np.float32)
        d["rest_base_points"]=dense.astype(np.float32)
        d["rest_weights"]=w.copy()
    old=load(OLD/"kas2_viewer.npz")
    assert np.array_equal(frozen["rest_base_points"],viewer["rest_base_points"])
    assert np.array_equal(old["rest_triangles"],viewer["rest_triangles"])
    assert np.array_equal(old["rest_weights"],viewer["rest_weights"])
    assert all(np.array_equal(old[k][eye],viewer[k][eye]) for k in old if k.endswith("_points"))
    OUT.mkdir(parents=True,exist_ok=True);base["points"]=bp
    for name,d in (("base",base),("frozen",frozen),("kas2_viewer",viewer),("source_map",load(OLD/"source_map.npz"))):np.savez_compressed(OUT/(name+".npz"),**d)
    return old,viewer,base_delta,eye


def anatomy(rig):
    profile=json.loads((rm.ASSETS/"anatomy/horse_body.json").read_text("utf8"));bones=sk._build_body_bones(rig,profile)
    g=load(CAP/"kat2_layer_review/layer_geometry.npz");p=g["rest0"].astype(float);all_bones=np.vstack([b["points"] for b in bones]);trees={}
    for side,k in (("left",0),("right",20)):
        sel=g["triangles"][np.isin(g["triangle_group"],[k+i for i in (6,8,17,19)])];v=p[np.unique(sel[sel<int(g["outer_count"])])];bone=np.vstack([b["points"] for b in bones if b["side"]==side and b["id"] in ("humerus","ulna","radius")]);trees[side]=cKDTree(np.vstack([bone,v]))
    hind=json.loads((rm.ASSETS/"anatomy/horse.json").read_text("utf8"));hb=am.build(rig,{**hind,"bones":[x for x in hind["bones"] if x["id"] in ("femur","tibia","fibula","patella")]})
    return all_bones,trees,bones+hb


def metrics(rig,body,old,new,base_delta,eye):
    t=new["rest_triangles"];w=new["rest_weights"];a=old["rest_effort0_points"].astype(float);b=new["rest_effort0_points"].astype(float);orig=new["rest_base_points"].astype(float);all_bone,trees,bones=anatomy(rig);d={}
    before=[];after=[];band_before=[];band_after=[];near_mask=np.zeros(len(a),bool)
    for side in ("left","right"):
        ids=[rig.names.index(n) for n in rig.names if n.startswith(side+"_front.")];sw=w[:,ids].sum(1);m=(sw>.5)&(a[:,1]>=.60)&(a[:,1]<=.95);part=m&(a[:,1]<=.88);near_mask|=m
        before.extend(trees[side].query(a[m])[0]*1000);after.extend(trees[side].query(b[m])[0]*1000);band_before.extend(trees[side].query(a[part])[0]*1000);band_after.extend(trees[side].query(b[part])[0]*1000)
    summary=lambda x:{"n":len(x),"p50_mm":float(np.median(x)),"p95_mm":float(np.quantile(x,.95)),"max_mm":float(np.max(x)),"empty_gt25_pct":100*float(np.mean(np.asarray(x)>25)),"within12_pct":100*float(np.mean(np.asarray(x)<=12))}
    d.update(rest_vertices=len(a),triangles=len(t),eye_exact=bool(np.array_equal(old["rest_effort0_points"][eye],new["rest_effort0_points"][eye])),eye_vertices=int(eye.sum()),topology_equal=bool(np.array_equal(old["rest_triangles"],t)),weights_equal=bool(np.array_equal(old["rest_weights"],w)),old_empty=summary(before),new_empty=summary(after),old_forearm=summary(band_before),new_forearm=summary(band_after),rest_normal_opposition=flip_count(a,b,t))
    # Outside the chart and its immediate transition, displacement is exactly zero up to float storage.
    fw=w[:,[i for i,n in enumerate(rig.names) if n.startswith(("left_front.","right_front."))]].sum(1)
    outside=(fw<.10)|(a[:,1]<.46)|(a[:,1]>1.10);d["rest_outside_max_mm"]=float(np.linalg.norm(b[outside]-a[outside],axis=1).max()*1000)
    # Use compact-basis support patch plus cap fan to one fixed inner point, not whole-body denominator.
    basis=ss.abdominal_basis(orig,w,rig.names,body,t);active=np.max(np.linalg.norm(basis[:,:3],axis=2),axis=1)>1e-9;region=t[active[t].any(1)];d["belly_patch_faces"]=len(region)
    clips=bv.clips(rig,["walk","gallop","rear","idle"])
    # Actual closed muscle sheets, not projected nearest-vertex labels or capsule-only estimates.
    geom=load(CAP/"kat2_layer_review/layer_geometry.npz");original=load(CAP/"kat2_layer_review/base_fixed.npz");mw=(original["weights"][geom["refs"]]*geom["bary"][...,None]).sum(1);mw=np.vstack([mw,mw])[:len(geom["rest0"])]
    muscle_tris=[]
    for k in (6,8,17,19,0,1,10,11,13,15,16,18):
        for j in (k,k+20):
            tr=geom["triangles"][geom["triangle_group"]==j];edges=np.sort(np.vstack((tr[:,[0,1]],tr[:,[1,2]],tr[:,[2,0]])),axis=1);_,counts=np.unique(edges,axis=0,return_counts=True)
            if len(tr) and np.all(counts==2):muscle_tris.append(tr)
    d["closed_appendicular_muscle_groups"]=len(muscle_tris)
    def collision(q,mat):
        hit=np.zeros(len(q),bool);muscle_hit=np.zeros(len(q),bool)
        def parity(tr,pts,result):
            candidate=np.flatnonzero(np.all((q>=pts.min(0))&(q<=pts.max(0)),1))
            if len(candidate):
                cand=q[candidate];ok=sk._is_inside_closed_mesh(cand,tr,0)&sk._is_inside_closed_mesh(cand,tr,1);result[candidate[ok]]=True
        for bone in bones:
            if bone["side"]=="center" or bone["id"] not in ("radius","ulna","humerus","femur","tibia","fibula","patella"):continue
            mtx=mat[bone["joint"]];pp=bone["points"]@mtx[:,:3].T+mtx[:,3];parity(pp[bone["triangles"]],pp,hit)
        pp=skin4(geom["rest0"].astype(float),mw,mat)
        for tr in muscle_tris:
            z=pp[tr];parity(z,z.reshape(-1,3),muscle_hit)
        return hit,muscle_hit
    for name,clip in clips.items():
        tipnames=[k+".tip" for k in ss.LIMBS];tips=np.asarray([[f[0][k] for k in tipnames] for f in clip["frames"]]);ch=ss.abdominal_channels(clip,body,rig,name);old_s=ss.swing(clip);new_s=ss.swing(clip,body);vol=[];inter=[];inter0=[];inter_new=[];mus=[];mus0=[];mus_new=[];normal_opp=[]
        ids=np.unique(np.linspace(0,len(ch)-1,min(12,len(ch)),dtype=int));points=b.copy()
        for i in ids:
            mat=bv.matrices(rig,clip["frames"][i]); base=skin4(points,w,mat); belly=skin4(points+np.einsum("vkc,k->vc",basis[:,:3],ch[i,:3]),w,mat);p=skin4(points+np.einsum("vkc,k->vc",basis,ch[i]),w,mat);origin=clip["frames"][i][0]["spine.2"]+np.array([0,-.22,0]);v=volume_patch(base,region,origin);vol.append((volume_patch(belly,region,origin)-v)/max(1e-12,v)*100);normal_opp.append(flip_count(base,p,t))
            # Absolute collisions and newly introduced collisions compared to the new rest geometry held static.
            before0,mb0=collision(base[active],mat);after0,ma0=collision(p[active],mat)
            inter.append(int(after0.sum()));inter0.append(int(before0.sum()));inter_new.append(int((after0&~before0).sum()))
            mus.append(int(ma0.sum()));mus0.append(int(mb0.sum()));mus_new.append(int((ma0&~mb0).sum()))
        d[name]=dict(frames=len(ch),sampled=len(ids),contact_tip_sha=digest(tips),old_limb_swing_equal=bool(np.array_equal(old_s[:,:4],new_s[:,:4])),former_belly_zero=bool(np.all(new_s[:,4]==0)),belly_y_mm_peak=float(abs(ch[:,0]).max()*1000),belly_z_mm_peak=float(abs(ch[:,1]).max()*1000),breath_mm_peak=float(abs(ch[:,2]).max()*1000),chest_mm_peak=float(abs(ch[:,3]).max()*1000),belly_patch_volume_change_max_pct=float(np.max(abs(np.asarray(vol)))),new_belly_normal_opposition_max=int(max(normal_opp)),actual_limb_bone_interference_max=int(max(inter)),baseline_bone_interference_max=int(max(inter0)),new_bone_interference_max=int(max(inter_new)),actual_limb_muscle_interference_max=int(max(mus)),baseline_muscle_interference_max=int(max(mus0)),new_muscle_interference_max=int(max(mus_new)))
    return d,clips,basis,all_bone


def comparisons(rig,body,old,new,clips,basis,all_bone):
    w=new["rest_weights"];t=new["rest_triangles"];a=old["rest_effort0_points"].astype(float);b=new["rest_effort0_points"].astype(float)
    colors=np.tile([.79,.73,.67],(len(b),1));rest=old["rest_base_points"].astype(float)
    # Same part-region formula as historical viewer; old belly translation shown as it actually was.
    x,y,z=rest.T;hind=ss.ease((-z+.05)/.35);front=ss.ease((z-.05)/.35)*ss.ease((1.15-z)/.3);left=ss.ease(x/.16+.5);reg=np.c_[front*left,front*(1-left),hind*left,hind*(1-left)];reg=np.c_[reg,np.maximum(0,1-reg.sum(1))];flesh=ss.flesh(rest,t,all_bone,w,rig.names)[:,3]
    for name in ("rest","walk","gallop"):
        if name=="rest":p0,p1=a,b
        else:
            clip=clips[name];idx=min(len(clip["frames"])-1,round((.30 if name=="walk" else .20)/clip["seconds"]*len(clip["frames"])));mat=bv.matrices(rig,clip["frames"][idx]);p0=skin4(a,w,mat)+(reg@ss.swing(clip)[idx])*flesh[:,None];oldlim=ss.swing(clip,body)[idx];p1=skin4(b+np.einsum("vkc,k->vc",basis,ss.abdominal_channels(clip,body,rig,name)[idx]),w,mat)+(reg@oldlim)*flesh[:,None]
        models=[renderer.mesh(dict(points=p,triangles=t,colors=colors)) for p in (p0,p1)]
        for view,direction in (("side",(1,0,0)),("front_under",(.75,-.48,1.))):
            rot=renderer.camera(direction);fr=renderer.fit(models,[rot],640);frames=[renderer.render(m,rot,fr) for m in models];im=Image.new("RGB",(2*frames[0].width+1,frames[0].height),(95,99,104));im.paste(frames[0],(0,0));im.paste(frames[1],(frames[0].width+1,0));im.save(OUT/f"{name}_{view}_old_new.png")


def run():
    start=time.perf_counter();rig=bv.Recorder(json.loads((rm.ASSETS/"rigs/horse.json").read_text("utf8")));body=json.loads((rm.ASSETS/"bodies/horse.json").read_text("utf8"));old,new,delta,eye=transfer(rig,body);m,clips,basis,bones=metrics(rig,body,old,new,delta,eye);print(json.dumps(m,indent=2),flush=True);(OUT/"metrics.json").write_text(json.dumps(m,indent=2)+"\n","utf8");comparisons(rig,body,old,new,clips,basis,bones);print("ONB review elapsed_s",round(time.perf_counter()-start,3),flush=True)

if __name__=="__main__":run()
