"""D-1L: one subdivided, muscle-driven surface; bake its tangent normals for game LOD.

No projected height pictures. Region configuration supplies muscle IDs, tendon,
and driver joints. The UV-independent dense geometry is the source of both LODs.
"""
from dataclasses import dataclass
import json
import math
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

import anatomy_mesh
import anatomy_muscle as am
import body_cage as bc
import rig_motion as rm
import skin_effects as se

REST_MM = 1.5
STRESS_MM = 4.0
GROOVE_FWHM_M = .020
SUBDIV = 4
TILE_INNER = 9
TILE = TILE_INNER + 2


@dataclass(frozen=True)
class Region:
    muscles: tuple
    tendons: tuple
    root: str
    chain: tuple
    hip_samples: tuple
    stifle_limit: str
    hock_limit: str


# Data, not a branch in the geometry/baker; a later body region supplies its own.
HORSE_REAR = Region(
    tuple(x for x in se.SURFACE_MUSCLES if x not in se.TENDON_ONLY_MUSCLES),
    ("gastrocnemius",), "pelvis", ("hind.upper","hind.lower","hind.wrist","hind.toe"),
    tuple(se.HIP_GRID_DEG), "hind.stifle", "hind.hock")


def unit(v):
    a=np.asarray(v,float)
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)


def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)


def driver_angles(rig, matrices, side, region=HORSE_REAR):
    """Local rotation and 3D joint angle deltas; no clip, time or species logic."""
    ids=[rig.names.index(f"{side}_{name}") for name in region.chain]
    root=rig.names.index(region.root)
    rot=matrices[root,:,:3].T @ matrices[ids[0],:,:3]
    h=float(np.degrees(np.arctan2(rot[2,1],rot[1,1])))
    ref=np.array([rig.rest[rig.names[j]] for j in ids])
    pos=np.array([matrices[j,:,:3]@rig.rest[rig.names[j]]+matrices[j,:,3] for j in ids])
    def interior(x):
        return np.degrees(np.arccos(np.clip(unit(x[0]-x[1])@unit(x[2]-x[1]),-1,1)))
    return np.array([h,interior(pos[:3])-interior(ref[:3]),interior(pos[1:])-interior(ref[1:])])


def strength_from_angles(angles):
    a=np.asarray(angles,float)
    return smooth(0,math.sqrt(3.),np.linalg.norm(a/np.array([80.,75.,105.]),axis=-1))


def weights(rig, matrices, region=HORSE_REAR):
    return np.array([strength_from_angles(driver_angles(rig,matrices,s,region))
                     for s in ("left","right")])


def triangle_normals(points, triangles):
    tri=np.asarray(triangles,np.int32);p=np.asarray(points,float)
    d=np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]])
    out=np.zeros_like(p)
    for i in range(3): np.add.at(out,tri[:,i],d)
    return unit(out)


def _context(rig,body,effects,region):
    if effects is not None:
        return effects._surface_bound,effects._rest,effects._rest_posed
    profile=json.loads((rm.ASSETS/"anatomy"/(body["rig"]+".json")).read_text(encoding="utf8"))
    bones=anatomy_mesh.build(rig,profile)
    surface=am.build_skin_surface(rig,profile)
    ids=set(region.muscles)|set(region.tendons)
    bound=[m for m in am.bind_muscles(rig,profile,bones,skin_surface=surface,inflate=True)
           if m["id"] in ids]
    identity=np.array([np.c_[np.eye(3),np.zeros(3)] for _ in rig.names])
    rests={};posed={}
    for m in bound:
        k=(m["id"],"left")
        rests[k]=am.rest_state(m,"left")
        posed[k]=am.pose_state(m,"left",rests[k],identity)["points"]
    return bound,rests,posed


def _stress_pose(rig,region):
    # This region's numerical limits from the same D-1K grid; no animation samples.
    from body_viewer import matrices
    # The authoring plan's signed stifle/hock limit names select the matching
    # limb. Compute the signed rest offsets directly from the driver chain.
    names=[f"left_{j}" for j in region.chain]
    p=np.asarray([rig.rest[j] for j in names])
    def planar(a,b,c):
        u,v=a-b,c-b
        return np.degrees(np.arctan2(u[2],u[1])-np.arctan2(v[2],v[1]))%360
    rest_s=planar(*p[:3])
    rest_k=360-planar(*p[1:])
    slo,shi=rig.limits[region.stifle_limit];klo,khi=rig.limits[region.hock_limit]
    smin,smax=rest_s-shi,rest_s-slo
    kmin,kmax=klo-rest_k,khi-rest_k
    best=None
    for h,s,k in product(region.hip_samples,(smin,0.,smax*.5,smax),(kmin,kmin*.5,0.,kmax)):
        p,w=rig.fk({j:rm.pitch(a) for j,a in zip(names,(h,s,k))},np.zeros(3))
        m=matrices(rig,(p,w));angles=driver_angles(rig,m,"left",region)
        raw=float(np.linalg.norm(angles/[80.,75.,105.]))
        if best is None or raw>best[0]:best=(raw,angles,m)
    return best[1],best[2]


def _belly(m,points):
    n,s=am.N_RINGS,am.N_SIDES
    a,b=m["tendon"]
    i=max(1,min(n-3,int(round(a*(n-1)))))
    j=min(n-2,max(i+1,int(round((1-b)*(n-1)))))
    return points[i*s:(j+1)*s]


def _tendon(m,rest):
    end=max(1,min(am.N_RINGS-2,int(round((1-m["tendon"][1])*(am.N_RINGS-1)))))
    return np.asarray(rest["centres"])[end:]


def mirror(p):
    q=np.asarray(p,float).copy()
    q[...,0]=np.abs(q[...,0])
    return q


def subdivide(points, faces, selected):
    """Conforming two linear splits in selected quads; neighbor edge-fans stitch
    the four segments to coarse faces with shared edge vertex indices."""
    n=len(points)
    parent=[(i,i,i,i) for i in range(n)]
    bary=[(1.,0.,0.,0.) for _ in range(n)]
    edges={}
    selected_ids=np.flatnonzero(selected)
    split={}
    for f in selected_ids:
        q=faces[f]
        for a,b in zip(q,np.roll(q,-1)):
            key=tuple(sorted((int(a),int(b))))
            split[key]=split.get(key,0)+1
    def add(ids,weights):
        i=len(parent);parent.append(tuple(ids));bary.append(tuple(weights));return i
    def edge(a,b,k):
        a,b=int(a),int(b)
        if k==0:return a
        if k==SUBDIV:return b
        key=(min(a,b),max(a,b),k if a<b else SUBDIV-k)
        if key not in edges:
            edges[key]=add((a,b,a,a),(1-k/SUBDIV,k/SUBDIV,0,0))
        return edges[key]
    tris=[];grids=[];transition=[]
    for fi,q0 in enumerate(faces):
        a,b,c,d=map(int,q0);q=(a,b,c,d)
        if selected[fi]:
            grid=np.empty((SUBDIV+1,SUBDIV+1),np.int32)
            for j in range(SUBDIV+1):
                for i in range(SUBDIV+1):
                    if j==0: idx=edge(a,b,i)
                    elif j==SUBDIV:idx=edge(d,c,i)
                    elif i==0:idx=edge(a,d,j)
                    elif i==SUBDIV:idx=edge(b,c,j)
                    else:
                        u,v=i/SUBDIV,j/SUBDIV
                        idx=add(q,((1-u)*(1-v),u*(1-v),u*v,(1-u)*v))
                    grid[j,i]=idx
            grids.append(grid)
            for j in range(SUBDIV):
                for i in range(SUBDIV):
                    aa,bb,cc,dd=grid[j,i],grid[j,i+1],grid[j+1,i+1],grid[j+1,i]
                    tris.extend(((aa,bb,cc),(aa,cc,dd)))
        else:
            has_split=any(tuple(sorted((x,y))) in split for x,y in zip(q,q[1:]+q[:1]))
            if not has_split:
                tris.extend(((a,b,c),(a,c,d)))
            else:
                outline=[]
                for x,y in zip(q,q[1:]+q[:1]):
                    key=tuple(sorted((x,y)))
                    if key in split:
                        ids=[edge(x,y,k) for k in range(SUBDIV+1)]
                        outline.extend(ids[:-1]);transition.extend(ids)
                    else:outline.append(x)
                center=add(q,(.25,)*4)
                tris.extend((x,y,center) for x,y in zip(outline,outline[1:]+outline[:1]))
    parent=np.asarray(parent,np.int32);bary=np.asarray(bary,float)
    dense=np.einsum("vi,vij->vj",bary,points[parent])
    return dense,parent,bary,np.asarray(tris,np.int32),np.asarray(grids,np.int32),np.unique(transition)


def _boundary_samples(points,triangles,labels,distances,active):
    """Sub-vertex ownership crossings; connect them across faces and resample
    segments continuously, rather than paint isolated nearest-ID dots."""
    tris=triangles[np.all(active[triangles],axis=1)&(points[triangles,0].mean(axis=1)>0)]
    samples=[];pairs=[]
    for tri in tris:
        cuts=[]
        for u,v in zip(tri,np.roll(tri,-1)):
            la,lb=labels[u],labels[v]
            if la<0 or lb<0 or la==lb:continue
            a=distances[u,la]-distances[u,lb]
            b=distances[v,la]-distances[v,lb]
            t=np.clip(a/(a-b),0,1) if abs(a-b)>1e-12 else .5
            cuts.append((points[u]*(1-t)+points[v]*t,tuple(sorted((la,lb)))))
        if len(cuts)>1:
            mid=np.mean([x[0] for x in cuts],axis=0)
            for point,pair in cuts:
                end=cuts[1][0] if len(cuts)==2 and pair==cuts[1][1] and point is cuts[0][0] else mid
                count=max(2,int(np.ceil(np.linalg.norm(end-point)/.001))+1)
                samples.extend(np.linspace(point,end,count))
                pairs.extend([pair]*count)
    if not samples:raise ValueError("No adjacent muscle boundaries")
    return np.asarray(samples),np.asarray(pairs,np.int32)


def _polyline_samples(points):
    p=np.asarray(points,float)
    parts=[]
    for a,b in zip(p,p[1:]):
        parts.append(np.linspace(a,b,max(2,int(np.ceil(np.linalg.norm(b-a)/.001))+1)))
    return np.vstack(parts) if parts else p


def _frame(base_xyz, base_norm, u, v):
    # Match the coarse triangle diagonal and barycentric interpolation used by
    # the renderer. This returns columns T,B,N in rest/model space.
    u=np.asarray(u);v=np.asarray(v);first=u>=v
    w=np.stack((np.where(first,1-u,1-v),np.where(first,u-v,0),
                np.where(first,v,u),np.where(first,0,v-u)),axis=-1)
    n=unit(w@base_norm)
    du=np.where(first[...,None],base_xyz[1]-base_xyz[0],base_xyz[2]-base_xyz[3])
    dv=np.where(first[...,None],base_xyz[2]-base_xyz[1],base_xyz[3]-base_xyz[0])
    t=unit(du-n*np.sum(n*du,axis=-1,keepdims=True))
    b=unit(np.cross(n,t))
    b*=np.where(np.sum(b*dv,axis=-1,keepdims=True)<0,-1.,1.)
    return np.stack((t,b,n),axis=-1)


def _grid_interp(value,u,v):
    x=np.asarray(u)*SUBDIV;y=np.asarray(v)*SUBDIV
    i=np.minimum(np.floor(x).astype(int),SUBDIV-1);j=np.minimum(np.floor(y).astype(int),SUBDIV-1)
    a=(x-i)[...,None];b=(y-j)[...,None]
    return value[j,i]*(1-a)*(1-b)+value[j,i+1]*a*(1-b)+value[j+1,i]* (1-a)*b+value[j+1,i+1]*a*b


def bake(points,faces,selected_ids,grids,base_norm,dense_norm):
    """UV-independent dense normals -> small per-quad tangent normal atlas."""
    side=int(math.ceil(math.sqrt(len(selected_ids)+1)))
    width=side*TILE
    atlas=np.tile(np.array([128,128,255],np.uint8),(width,width,1))
    uv=np.zeros((len(selected_ids),4,2),np.float32)
    ys,xs=np.meshgrid(np.linspace(0,1,TILE_INNER),np.linspace(0,1,TILE_INNER),indexing="ij")
    for index,(face_id,grid) in enumerate(zip(selected_ids,grids),1):
        q=faces[face_id]
        basis=_frame(points[q],base_norm[q],xs,ys)
        n=unit(_grid_interp(dense_norm[grid],xs,ys))
        enc=np.rint((np.einsum("...ji,...j->...i",basis,n)*.5+.5)*255).clip(0,255).astype(np.uint8)
        y=(index//side)*TILE;x=(index%side)*TILE
        atlas[y:y+TILE,x:x+TILE]=np.pad(enc,((1,1),(1,1),(0,0)),mode="edge")
        u0,v0=(x+1.5)/width,(y+1.5)/width
        u1,v1=(x+TILE-1.5)/width,(y+TILE-1.5)/width
        uv[index-1]=((u0,v0),(u1,v0),(u1,v1),(u0,v1))
    return atlas,uv


@dataclass
class Relief:
    dense: np.ndarray
    parent: np.ndarray
    bary: np.ndarray
    skin_weights: np.ndarray
    tris: np.ndarray
    selected: np.ndarray
    grids: np.ndarray
    transition: np.ndarray
    rest_h: np.ndarray
    stress_h: np.ndarray
    rest_normal: np.ndarray
    stress_normal: np.ndarray
    rest_map: np.ndarray
    stress_map: np.ndarray
    uv: np.ndarray
    pairs: dict
    strain: dict
    stress_angles: tuple
    ridge: np.ndarray
    boundary_distance: np.ndarray


def build(rig,body,mesh,effects=None,region=HORSE_REAR):
    bound,rests,posed=_context(rig,body,effects,region)
    mids={m["id"]:m for m in bound}
    if not set(region.muscles)<=mids.keys():raise ValueError("Missing region muscle")
    clouds=[_belly(mids[name],posed[(name,"left")]) for name in region.muscles]
    tendons=[_tendon(mids[name],rests[(name,"left")]) for name in region.tendons]
    tree=cKDTree(np.vstack(clouds+tendons))
    pts=np.asarray(mesh["points"],float);faces=np.asarray(mesh["faces"],np.int32)
    support=tree.query(mirror(pts))[0]<.095
    selected=np.any(support[faces],axis=1)
    selected_ids=np.flatnonzero(selected)
    dense,parent,bary,tris,grids,transition=subdivide(pts,faces,selected)
    dense_w=np.einsum("vi,vij->vj",bary,np.asarray(mesh["weights"])[parent])
    active=np.zeros(len(dense),bool);active[grids.ravel()]=True
    query=mirror(dense)
    distances=np.column_stack([cKDTree(cloud).query(query)[0] for cloud in clouds])
    labels=np.argmin(distances,axis=1)
    nearest=distances.min(axis=1)
    active &= nearest<.105
    labels[~active]=-1
    boundary,pair=_boundary_samples(dense,tris,labels,distances,active)
    dist,which=cKDTree(boundary).query(query)
    sigma=GROOVE_FWHM_M/(2*math.sqrt(2*math.log(2)))
    groove=np.exp(-.5*(dist/sigma)**2)
    mask=active.astype(float)*(1-smooth(.045,.105,nearest))
    if len(transition):
        fade_dist=cKDTree(mirror(dense[transition])).query(query)[0]
        mask*=smooth(0,.025,fade_dist);mask[transition]=0.
    pair_counts={}
    for i,j in set(map(tuple,pair.tolist())):
        pair_counts[(region.muscles[i],region.muscles[j])]=int(((pair[:,0]==i)&(pair[:,1]==j)).sum())
    angles,mat=_stress_pose(rig,region)
    strain={}
    for name in region.muscles:
        rest=rests[(name,"left")]
        state=am.pose_state(mids[name],"left",rest,mat)
        before=np.linalg.norm(np.diff(rest["centres"],axis=0),axis=1).sum()
        strain[name]=abs(state["length"]/max(before,1e-9)-1)
    sv=np.array([strain[n] for n in region.muscles])
    a,b=pair[which].T
    depth=REST_MM+(STRESS_MM-REST_MM)*smooth(0,max(sv.max(),1e-8),.5*(sv[a]+sv[b]))
    positive=np.flatnonzero(active & (dense[:,0]>0))
    ridge=np.zeros(len(dense))
    if len(positive):
        skin_tree=cKDTree(dense[positive])
        for tendon in tendons:
            path=dense[positive[skin_tree.query(tendon)[1]]]
            path=_polyline_samples(path)
            ridge=np.maximum(ridge,np.exp(-.5*(cKDTree(path).query(query)[0]/sigma)**2))
    rest_h=(-REST_MM*groove+1.25*ridge*(1-groove))*mask/1000
    stress_h=(-depth*groove+3.0*ridge*(1-groove))*mask/1000
    coarse_tri=np.vstack((faces[:,[0,1,2]],faces[:,[0,2,3]]))
    coarse_n=triangle_normals(pts,coarse_tri)
    base_n=unit(np.einsum("vi,vij->vj",bary,coarse_n[parent]))
    rest_n=triangle_normals(dense+rest_h[:,None]*base_n,tris)
    stress_n=triangle_normals(dense+stress_h[:,None]*base_n,tris)
    rest_map,uv=bake(pts,faces,selected_ids,grids,coarse_n,rest_n)
    stress_map,_=bake(pts,faces,selected_ids,grids,coarse_n,stress_n)
    return Relief(dense,parent,bary,dense_w,tris,selected_ids,grids,transition,
                  rest_h,stress_h,rest_n,stress_n,rest_map,stress_map,uv,
                  pair_counts,strain,tuple(angles),ridge,dist)


def sample_normal_error(mesh,relief):
    """Compare independently reconstructed game atlas normals against dense
    rendered normals at interstitial UVs, both states and a mixed pose."""
    pts=np.asarray(mesh["points"]);faces=np.asarray(mesh["faces"])
    cn=triangle_normals(pts,np.vstack((faces[:,[0,1,2]],faces[:,[0,2,3]])))
    uv_values=(np.arange(8)+.5)/8
    v,u=np.meshgrid(uv_values,uv_values,indexing="ij")
    errors=[]
    side=relief.rest_map.shape[0]
    base_n=unit(np.einsum("vi,vij->vj",relief.bary,cn[relief.parent]))
    mixed_h=.5*(relief.rest_h+relief.stress_h)
    mixed_n=triangle_normals(relief.dense+mixed_h[:,None]*base_n,relief.tris)
    for index,(fid,grid,uv) in enumerate(zip(relief.selected,relief.grids,relief.uv)):
        basis=_frame(pts[faces[fid]],cn[faces[fid]],u,v)
        x=(uv[0,0]+u*(uv[1,0]-uv[0,0]))*side-.5
        y=(uv[0,1]+v*(uv[3,1]-uv[0,1]))*side-.5
        i,j=np.floor(x).astype(int),np.floor(y).astype(int)
        a=(x-i)[...,None];b=(y-j)[...,None]
        def sample(image):
            return (image[j,i]*(1-a)*(1-b)+image[j,i+1]*a*(1-b)+
                    image[j+1,i]*(1-a)*b+image[j+1,i+1]*a*b)/255*2-1
        r=sample(relief.rest_map);t=sample(relief.stress_map)
        for enc,normal in ((r,relief.rest_normal),(.5*(r+t),mixed_n),(t,relief.stress_normal)):
            reconstructed=unit(np.einsum("...ij,...j->...i",basis,unit(enc)))
            actual=unit(_grid_interp(normal[grid],u,v))
            errors.extend(np.degrees(np.arccos(np.clip(np.sum(reconstructed*actual,axis=-1),-1,1))).ravel())
    return np.asarray(errors)

