"""KAT-2 appearance supplement, actual skin vertices, no shader or copied art.

Rib, scapular spine and coxa relief derives from existing anatomy bone forms.
Grooves follow actual continuously clipped muscle seam edges; patellar crease
follows patella and authored flank landmark. Original closed volume meshes
are not modified by this separate skin-carrier module.
"""
import json
import numpy as np
from scipy.spatial import cKDTree
import body_cage as bc


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def smooth(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)


def segment_field(points,rows,width,flat=False):
    """Continuous Gaussian ridge about authored (not procedural repeated)
    line/point geometry. Return nearest distance and corresponding depth."""
    dist=np.full(len(points),100.);dep=np.full(len(points),0.)
    axes=[1,2] if flat else [0,1,2]
    for a,b,r0,r1 in rows:
        pp=points[:,axes];aa=a[axes];bb=b[axes];v=bb-aa
        t=np.clip(np.sum((pp-aa)*v,axis=1)/max(np.dot(v,v),1e-12),0,1)
        near=a+t[:,None]*(b-a)
        dd=np.linalg.norm(points[:,axes]-near[:,axes],axis=1)
        take=dd<dist;dist[take]=dd[take]
        radius=(r0+t*(r1-r0))
        dep[take]=np.maximum(0,abs(points[take,0])-abs(near[take,0])-radius[take])
    return dist,dep


def bone_rows(model,name,source,forms=None,side="left"):
    b=next(x for x in source["bones"] if x["id"]==name)
    j=source["roles"][b["role"]].format(side=side)
    origin=model.rig.rest[j];sign=np.array([-1.,1.,1.]) if side=="right" else np.ones(3)
    rows=[]
    for i in (forms if forms is not None else range(len(b["forms"]))):
        row=b["forms"][i]
        a=np.asarray(row[:3])*.001*sign+origin
        if len(row)==8:
            end=np.asarray(row[4:7])*.001*sign+origin
            r0=row[3]*.001;r1=row[7]*.001
        else:end=a.copy();r0=r1=min(row[3:6])*.001
        rows.append((a,end,r0,r1))
    return rows


def seam_samples(part,groups):
    rows=[]
    for edge,entries in part.walls.items():
        if len(entries)!=2:continue
        names={part.patches[i]["id"] for i,_ in entries}
        if names!=set(groups):continue
        a,b=part.outer[list(edge)]
        n=max(2,int(np.ceil(np.linalg.norm(b-a)/.003)))
        rows.extend(np.linspace(a,b,n).tolist())
    return np.asarray(rows,float).reshape(-1,3)


def fascia_fields(model,points,normals,mirror):
    """Independent second kind of closed area; one smooth scalar mask per
    authored fascia. Fascia generates no force or separate shell relief."""
    import muscle_map as mm
    q=points.copy();q[:,0]=abs(q[:,0]);values=[];specs=model.map.spec.get("fascia",[])
    curve_stats={}
    for item in specs:
        if item["kind"]!="fascia" or item["contractile"] or not item["closed"]:
            raise ValueError("fascia must be closed and noncontractile")
        poly,stats=mm.periodic_curve(model.rig,item)
        md=mm.signed_distance(mm.projection(item["view"],q),poly,.08)
        w=smooth(md/(item["fade_mm"]*.001))
        if item["view"]=="top":
            w*=smooth((normals[:,1]-.10)/.45)*smooth((points[:,1]-1.29)/.13)
        elif item["id"]=="ventral_inguinal_fascia":
            w*=smooth((.32-normals[:,1])/.48)
        else:
            w*=smooth((abs(normals[:,0])-.1)/.48)*smooth((abs(points[:,0])-.05)/.08)
        values.append(.5*(w+w[mirror]))
        curve_stats[item["id"]]=stats
    w=np.column_stack(values)
    total=1-np.prod(1-w,axis=1)
    retain=np.prod(1-w*(1-np.array([x["muscle_retain"] for x in specs])),axis=1)
    # Retention is the blended coefficient on the smoothed underlay, not an
    # extra outward fascia displacement. Use smooth union for the blend.
    retained=np.divide(retain-(1-total),total,out=np.ones_like(total),where=total>1e-9)
    return dict(weights=w,union=total,retain=np.clip(retained,0,1),curve_stats=curve_stats,
                names=np.array([x["id"] for x in specs]))


def graph_smooth_setup(faces,points):
    q=np.asarray(faces,int)
    edges=np.unique(np.sort(np.stack([q,np.roll(q,-1,axis=1)],axis=-1).reshape(-1,2),axis=1),axis=0)
    a,b=edges.T
    weights=1/np.maximum(.004,np.linalg.norm(points[a]-points[b],axis=1))
    total=np.bincount(np.r_[a,b],weights=np.r_[weights,weights],minlength=len(points))
    return a,b,weights,total


def graph_smooth_scalar(v,graph,steps):
    a,b,w,total=graph;x=np.asarray(v,float).copy()
    for _ in range(steps):
        avg=np.bincount(np.r_[a,b],weights=np.r_[w*x[b],w*x[a]],minlength=len(x))
        x=.28*x+.72*avg/np.maximum(total,1e-12)
    return x


def surface_bone_cue(points,rows,width):
    """Continuous 3D proximity to authored tapered bone forms, using actual
    segment radii, not a screen-space painted mark."""
    dist=np.full(len(points),.2)
    for a,b,r0,r1 in rows:
        v=b-a;t=np.clip(np.sum((points-a)*v,axis=1)/max(v@v,1e-12),0,1)
        near=a+t[:,None]*v;radius=r0+t*(r1-r0)
        ds=np.maximum(0,np.linalg.norm(points-near,axis=1)-radius)
        dist=np.minimum(dist,ds)
    return np.exp(-.5*(dist/width)**2)


def lower_bone_fields(model,p,n,mirror):
    cfg=model.map.spec["appearance_relief"];result=np.zeros(len(p));shaft=np.zeros(len(p));channel=np.zeros(len(p))
    for side,direction in (("left",1),("right",-1)):
        for item in cfg["lower_bone_features"]+cfg["shaft_features"]:
            hind=item["profile"]=="hind";source=model.hind if hind else model.torso
            joint=model.rig.rest["left_hind.wrist" if hind else "left_front.wrist"]
            select=(p[:,0]*direction>-.002)&(p[:,2]<(0 if hind else 2.))&(p[:,2]>(-2. if hind else 0))&(p[:,1]<joint[1]+.10)&(p[:,1]>.045)
            ids=np.flatnonzero(select)
            if not len(ids):continue
            q=p[ids];width=item["width_mm"]*.001
            cue=[surface_bone_cue(q,bone_rows(model,b,source,side=side),width) for b in item["bones"]]
            isshaft=item in cfg["shaft_features"]
            amp=item["raise_mm"]*.001
            peak=amp*np.max(cue,axis=0)
            if isshaft:
                # Long crest on actual metacarpus/metatarsus. Between the
                # authored splint and central shaft, both cues define a
                # narrow interosseous channel (not a fabricated tendon).
                shaft[ids]=np.maximum(shaft[ids],peak)
                if len(cue)>1:
                    sort=np.sort(cue,axis=0);pair=np.minimum(sort[-1],sort[-2])
                    g=.0017*pair*np.exp(-.5*((sort[-1]-sort[-2])/.18)**2)
                    channel[ids]=np.maximum(channel[ids],g)
            else:result[ids]=np.maximum(result[ids],peak)
    def sym(v):return .5*(v+v[mirror])
    return sym(result),sym(shaft),sym(channel)


def fields(model,points,faces):
    cfg=model.map.spec["appearance_relief"];part=model.part
    p=np.asarray(points,float);n=bc.normals(p,faces)
    side_mask=smooth((abs(n[:,0])-.22)/.55)*smooth((abs(p[:,0])-.045)/.07)
    # Rest-frame anatomical rows mirrored in original rig coordinates. The
    # actual posed dense skin follows its rig; feature scalar stays attached
    # to the corresponding source subdivision vertex.
    ridges=np.zeros(len(p));thin=np.zeros(len(p));scap=np.zeros(len(p));hip=np.zeros(len(p));crease=np.zeros(len(p))
    for side,sign in (("left",1),("right",-1)):
        sel=np.flatnonzero(p[:,0]*sign>=-1e-9);q=p[sel]
        ribs=[]
        for bone in cfg["rib_bones"]:ribs+=bone_rows(model,bone,model.torso,side=side)
        dis,gap=segment_field(q,ribs,cfg["rib_width_mm"]*.001,flat=True)
        surface=side_mask[sel]*np.exp(-gap/.16)
        ridges[sel]=np.maximum(ridges[sel],cfg["rib_raise_mm"]*.001*np.exp(-.5*(dis/(cfg["rib_width_mm"]*.001))**2)*surface)
        # Wrapped rib zone is also limited by actual authoring distance and
        # outward-facing skin. A thin fascial component replaces the thick
        # skin bulge here; solver volume remains separately audited.
        thin[sel]=np.maximum(thin[sel],(1-smooth((dis-.008)/(cfg["rib_thin_region_mm"]*.001-.008)))*side_mask[sel])
        entry=cfg["scapula_spine"]
        dis,gap=segment_field(q,bone_rows(model,entry["bone"],model.torso,entry["forms"],side),entry["width_mm"]*.001,flat=True)
        scap[sel]=np.maximum(scap[sel],entry["raise_mm"]*.001*np.exp(-.5*(dis/(entry["width_mm"]*.001))**2)*side_mask[sel]*np.exp(-gap/.13))
        for entry in cfg["hip_landmarks"]:
            dis,gap=segment_field(q,bone_rows(model,entry["bone"],model.hind,[entry["form"]],side),entry["width_mm"]*.001,flat=True)
            hip[sel]=np.maximum(hip[sel],entry["raise_mm"]*.001*np.exp(-.5*(dis/(entry["width_mm"]*.001))**2)*side_mask[sel]*np.exp(-gap/.14))
        # Patella centre from bone data, distal flank curve point closest to
        # upper/anterior quadrant; no arbitrary screen-space polyline.
        pat=bone_rows(model,"patella",model.hind,[0],side)[0][0]
        group=next(x for x in model.map.spec["groups"] if x["id"]=="abdomen_side_group")
        pts=np.array([model.rig.rest[x["joint"].format(side="left")]+np.array(x["local_mm"])*.001 for x in group["curve"]])
        pts[:,0]*=sign
        eligible=pts[(pts[:,1]>pat[1]+.02)&(pts[:,2]>pat[2])]
        if len(eligible):
            target=eligible[np.argmin(np.linalg.norm(eligible[:,1:]-pat[1:],axis=1))]
            entry=cfg["patella_abdomen"];dr,_=segment_field(q,[(pat,target,0,0)],entry["width_mm"]*.001,flat=True)
            crease[sel]=np.maximum(crease[sel],entry["sink_mm"]*.001*np.exp(-.5*(dr/(entry["width_mm"]*.001))**2)*side_mask[sel])
    grooves={}
    for item in cfg["grooves"]:
        sample=seam_samples(part,item["groups"])
        if len(sample):
            d=cKDTree(sample).query(p)[0]
            grooves[" / ".join(item["groups"])]=item["sink_mm"]*.001*np.exp(-.5*(d/(item["width_mm"]*.001))**2)
        else:grooves[" / ".join(item["groups"])]=np.zeros(len(p))
    # Spine groove lies only over the dorsal caudal midline between pelvis
    # and tail root; reference range from actual rig landmarks.
    lo=model.rig.rest["tail.1"][2]-.03;hi=model.rig.rest["pelvis"][2]+.12
    g=cfg["rump_median"]
    mid=g["sink_mm"]*.001*np.exp(-.5*(p[:,0]/(g["width_mm"]*.001))**2)*smooth((n[:,1]-.2)/.6)*smooth((p[:,2]-lo)/.07)*smooth((hi-p[:,2])/.10)
    # No muscle bulge distal to the real carpus/tarsus.
    hind=model.rig.rest["left_hind.wrist"][1];fore=model.rig.rest["left_front.wrist"][1]
    ylimit=np.where(p[:,2]<0,hind,fore)
    distal=smooth((p[:,1]-ylimit)/.07)
    groove=np.maximum.reduce([crease,mid,*grooves.values()])
    # Preserve exact bilateral fields despite independent CC vertex order.
    _,mirror=cKDTree(p).query(p*[-1,1,1])
    def sym(x):return .5*(x+x[mirror])
    fascia=fascia_fields(model,p,n,mirror)
    lower,shaft,channel=lower_bone_fields(model,p,n,mirror)
    features={k:sym(v) for k,v in dict(ribs=ridges,scapula=scap,hip=hip,patella=crease,median=mid,**grooves).items()}
    features.update(lower_joint_bones=lower,lower_shaft=shaft,lower_channel=channel)
    return dict(bone=sym(ridges+scap+hip)+lower+shaft,groove=sym(groove),thin=sym(thin),distal=sym(distal),
                fascia=fascia,features=features,mirror=mirror,graph=graph_smooth_setup(faces,p))


def apply(model,arrays,faces):
    """Actual skin positions. One CC already applied to both skin states.
    Fascia is noncontractile smoothing/attenuation on the displacement
    field, never a new bulge. Lower bones remain independent of muscle."""
    cfg=model.map.spec["appearance_relief"];rest=arrays["rest_base_points"].astype(float)
    field=fields(model,rest,faces);fascia=field["fascia"];union=fascia["union"]
    names=fascia["names"];w=fascia["weights"]
    limit=cfg["combined_limit_mm"]*.001;report={"peaks_mm":{k:float(v.max()*1000) for k,v in field["features"].items()}}
    report["thin_rib_vertices"]=int((field["thin"]>.7).sum());report["distal_vertices"]=int((field["distal"]<1e-4).sum())
    report["fascia"]=dict(count=len(names),kind="fascia",contractile=False,zero_input_displacement_mm=0.,
        mirror_error=float(np.max(abs(w-w[field["mirror"]]))),union_vertices=int((union>0).sum()),
        weight_range=[float(w.min()),float(w.max())],
        regions={str(k):dict(positive_vertices=int((w[:,i]>0).sum()),peak=float(w[:,i].max()),
          self_intersections=fascia["curve_stats"][str(k)]["self_intersections"],
          closure_tangent_error=fascia["curve_stats"][str(k)]["closure_tangent_error"]) for i,k in enumerate(names)})
    zero=np.zeros(len(rest));z=(1-union)*zero+union*fascia["retain"]*graph_smooth_scalar(zero,field["graph"],cfg["fascia_smooth_steps"])
    report["fascia"]["zero_input_displacement_mm"]=float(abs(z).max()*1000)
    arrays["fascia_weights"]=w.astype(np.float32);arrays["fascia_names"]=names;arrays["fascia_union"]=union.astype(np.float32)
    report["poses"]={}
    ff=field["features"]
    for prefix in ("rest","gallop"):
        base=arrays[prefix+"_base_points"].astype(float);n=unit(bc.normals(base,faces))
        for effort in ("025","1"):
            key=prefix+"_effort"+effort+"_points";old=arrays[key].astype(float)
            dv=old-base;along=np.sum(n*dv,axis=1)
            positive=np.maximum(along,0)
            shave=field["thin"]*np.maximum(positive-cfg["rib_muscle_surface_mm"]*.001,0)
            under=positive-shave
            sm=graph_smooth_scalar(under,field["graph"],cfg["fascia_smooth_steps"])
            softened=(1-union)*under+union*fascia["retain"]*sm
            tangent=dv-n*along[:,None]
            # Fascia smoothing broadens low frequencies and attenuates the
            # existing muscle displacement; no independently raised border.
            muscle=(tangent*(1-.70*union[:,None])+n*softened[:,None])*field["distal"][:,None]
            is_rest=effort=="025"
            # Bone is unchanged; visibility through overlying tissue varies
            # with appearance setting. At rest ribs are subtle, lower joints
            # remain the crispest marks; group grooves under fascia vanish.
            rib=ff["ribs"]*(cfg["rib_rest_visibility"] if is_rest else 1.)
            bone=rib+ff["scapula"]*(.63 if is_rest else 1.)+ff["hip"]*(.55 if is_rest else 1.)+ff["lower_joint_bones"]+ff["lower_shaft"]
            groove=np.maximum.reduce([ff["patella"]*(.78 if is_rest else 1.),
                ff["median"]*(.22 if is_rest else 1.),
                ff["triceps_group / latissimus_group"]*(.78 if is_rest else 1.),
                ff["biceps_femoris / semitendinosus"]*(.20 if is_rest else 1.),
                ff["neck_side_group / brachiocephalicus_group"]*(.36 if is_rest else 1.)])
            groove*=np.square(1-union)
            groove=np.maximum(groove,ff["lower_channel"])
            dv=muscle+n*(bone-groove)[:,None]
            length=np.linalg.norm(dv,axis=1);dv*=np.minimum(1,limit/np.maximum(length,1e-12))[:,None]
            final=base+dv;arrays[key]=final.astype(np.float32)
            full=union>.99;distal=field["distal"]<1e-4
            report["poses"][prefix+"/"+effort]=dict(combined_max_mm=float(np.linalg.norm(dv,axis=1).max()*1000),
                muscle_core_max_mm=float(np.linalg.norm(old-base,axis=1).max()*1000),
                muscle_after_fascia_max_mm=float(np.linalg.norm(muscle,axis=1).max()*1000),
                fascia_attenuation_peak_mm=float(np.max(abs(softened-under))*1000),
                fascia_covered_groove_max_mm=float(groove[full].max()*1000) if full.any() else None,
                rib_visibility_peak_mm=float(rib.max()*1000),rib_muscle_target_mm=cfg["rib_muscle_surface_mm"],
                measured_rib_muscle_mm=float(softened[field["thin"]>.9].max()*1000) if np.any(field["thin"]>.9) else None,
                added_relief_peak_mm=float(np.linalg.norm(final-old,axis=1).max()*1000),
                distal_muscle_max_mm=float(np.linalg.norm(muscle[distal],axis=1).max()*1000),
                distal_bone_relief_max_mm=float(np.linalg.norm(dv[distal],axis=1).max()*1000))
    return report
