"""D-1M: one Catmull–Clark, muscle-driven surface; bake its tangent normals for game LOD.

No projected height pictures. Region configuration supplies muscle IDs, tendon,
and driver joints. The UV-independent dense geometry is the source of both LODs.
"""
from dataclasses import dataclass
import json
import math
from itertools import product

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra

import anatomy_mesh
import anatomy_muscle as am
import body_cage as bc
import rig_motion as rm
import skin_effects as se

REST_MM = 1.5
STRESS_MM = 4.0
GROOVE_FWHM_M = .020
SUBDIV = 4
EDGE_FADE_M = .060
MIN_PATH_M = .060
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


def catmull_clark_region(points,faces,selected,grids,parent,bary,fade):
    """Reuse body_cage.subdivide twice on the whole closed cage, then retain
    only the requested patch with the existing shared-edge transition fans.
    Recover its exact linear position/shape stencils by coloring disjoint
    coarse supports and passing those probes through the SAME CC routine."""
    n=len(points); faces_list=faces.tolist()
    neighbors=[{i} for i in range(n)]
    for q in faces_list:
        for i in q:neighbors[i].update(q)
    supports=[sorted(set().union(*(neighbors[i] for i in q))) for q in faces[selected]]
    owners=[[] for _ in range(n)]
    for fi,support in enumerate(supports):
        for i in support:owners[i].append(fi)
    used=[set() for _ in supports];colors=np.full(n,-1,np.int32)
    for i in sorted((i for i in range(n) if owners[i]),key=lambda i:(-len(owners[i]),i)):
        forbidden=set().union(*(used[f] for f in owners[i]))
        c=next(c for c in range(len(forbidden)+1) if c not in forbidden)
        colors[i]=c
        for fi in owners[i]:used[fi].add(c)
    # Independent nontrivial shape field travels with the color probes.
    color_count=int(colors.max()+1)
    probe=np.zeros((n,color_count+3))
    ids=np.flatnonzero(colors>=0);probe[ids,colors[ids]]=1
    shape=.003*np.sin(points[:,[1,2,0]]*np.array([7.,11.,13.]))
    probe[:,color_count:]=shape
    p1,w1,f1,_=bc.subdivide(points,probe,faces_list)
    p2,w2,f2,_=bc.subdivide(p1,w1,f1)
    f2=np.asarray(f2,np.int32)
    # Child order is the body_cage routine's corner order at both levels.
    global_grid=np.empty_like(grids)
    corners=np.array([[[0,0],[0,2],[2,2],[2,0]],
                      [[0,4],[2,4],[2,2],[0,2]],
                      [[4,4],[4,2],[2,2],[2,4]],
                      [[4,0],[2,0],[2,2],[4,2]]])
    for k in range(4):
        child=(selected*4+k)*4
        q=corners[k]
        for l in range(4):
            j,i=q[l];global_grid[:,j,i]=f2[child+l,0]
            j,i=(q[l]+q[(l+1)%4])//2;global_grid[:,j,i]=f2[child+l,1]
        j,i=q.mean(axis=0).astype(int);global_grid[:,j,i]=f2[child,2]
    mapped=np.full(len(parent),-1,np.int32)
    mapped[grids.ravel()]=global_grid.ravel()
    assert np.array_equal(mapped[grids],global_grid),"CC shared-edge identity"
    owner=np.full(len(parent),-1,np.int32)
    owner[grids.ravel()]=np.repeat(np.arange(len(grids)),grids.shape[1]*grids.shape[2])
    rows=np.flatnonzero(mapped>=0)
    width=max(map(len,supports))
    cand=np.full((len(supports),width),-1,np.int32)
    for i,sp in enumerate(supports):cand[i,:len(sp)]=sp
    cols=cand[owner[rows]];valid=cols>=0
    value=np.where(valid,w2[mapped[rows,None],colors[cols]],0.)
    assert np.max(np.abs(value.sum(axis=1)-1))<1e-10,"CC stencil coverage"
    rr=np.broadcast_to(rows[:,None],cols.shape);keep=valid&(value>1e-14)
    cc=csr_matrix((value[keep],(rr[keep],cols[keep])),shape=(len(parent),n))
    assert np.max(np.abs((cc@points)[rows]-p2[mapped[rows]]))<1e-10,"CC stencil transport"
    shape_error=float(np.abs((cc@shape)[rows]-w2[mapped[rows],color_count:]).max())
    assert shape_error<1e-10,"CC shape transport"
    linear=csr_matrix((bary.ravel(),(np.repeat(np.arange(len(parent)),4),parent.ravel())),shape=cc.shape)
    linear.eliminate_zeros()
    base=linear@points;actual=cc@points
    weight=fade.copy()
    # Cap retained original cage points, not newly generated CC samples.
    shift=np.linalg.norm(actual[:n]-base[:n],axis=1)
    weight[:n]=np.minimum(weight[:n],.001/np.maximum(shift,1e-12))
    weight[mapped<0]=0.
    st=(linear.multiply((1-weight)[:,None])+cc.multiply(weight[:,None])).tocsr()
    st.eliminate_zeros()
    return st@points,st,p2[global_grid],shape_error


def coarse_normals(points,faces):
    # Quad area normals (not a preferred diagonal) preserve reflection symmetry.
    q=points[faces]; a=np.cross(q[:,2]-q[:,0],q[:,3]-q[:,1])
    out=np.zeros_like(points)
    for k in range(4):np.add.at(out,faces[:,k],a)
    return unit(out)


def derivative_matrix():
    x=np.linspace(0,1,SUBDIV+1)
    v=np.vander(x,increasing=True)
    dv=np.column_stack([np.zeros_like(x)]+[k*x**(k-1) for k in range(1,len(x))])
    return dv@np.linalg.inv(v)


def patch_normals(points,tris,grids,base_n,fade):
    """Actual dense-surface derivatives (one polynomial per 5x5 position grid),
    accumulated at shared vertices. No interpolated coarse face shading inside."""
    d=derivative_matrix(); q=points[grids]
    du=np.einsum("ik,fjkc->fjic",d,q)
    dv=np.einsum("jk,fkic->fjic",d,q)
    nn=np.cross(du,dv)
    out=np.zeros_like(points)
    np.add.at(out,grids.ravel(),nn.reshape(-1,3))
    ok=np.linalg.norm(out,axis=1)>1e-12
    out[~ok]=base_n[~ok]
    return unit(unit(out)*fade[:,None]+base_n*(1-fade[:,None]))


def _boundary_paths(points,triangles,labels,distances,active):
    """Trace each muscle-pair crossing graph (one node per shared edge).
    At triple junctions each pair ends at the common interior junction."""
    tris=triangles[np.all(active[triangles],axis=1)&(points[triangles,0].mean(axis=1)>0)]
    graphs={}
    for ti,tri in enumerate(tris):
        cuts=[]
        for u,v in zip(tri,np.roll(tri,-1)):
            la,lb=labels[u],labels[v]
            if la<0 or lb<0 or la==lb:continue
            a=distances[u,la]-distances[u,lb];b=distances[v,la]-distances[v,lb]
            t=np.clip(a/(a-b),0,1) if abs(a-b)>1e-12 else .5
            cuts.append((tuple(sorted((int(u),int(v)))),points[u]*(1-t)+points[v]*t,
                         tuple(sorted((int(la),int(lb))))))
        if len(cuts)<2:continue
        mid=np.mean([x[1] for x in cuts],axis=0)
        for key,point,pair in cuts:
            other=next((x for x in cuts if x[0]!=key and x[2]==pair),None)
            end,ep=(other[0],other[1]) if other else (("j",ti),mid)
            nodes,edges=graphs.setdefault(pair,({},set()))
            nodes[key]=point;nodes[end]=ep
            edges.add(frozenset((key,end)))
    paths={}
    for pair,(nodes,edges) in graphs.items():
        keys=list(nodes); ids={k:i for i,k in enumerate(keys)}
        q=np.array([nodes[k] for k in keys]); a=[];b=[];w=[]
        for edge in edges:
            if len(edge)!=2:continue
            i,j=sorted(ids[k] for k in edge)
            a.extend((i,j));b.extend((j,i));w.extend([max(1e-9,np.linalg.norm(q[i]-q[j]))]*2)
        g=coo_matrix((w,(a,b)),shape=(len(q),len(q))).tocsr()
        todo=set(range(len(q))); best=None
        while todo:
            i=min(todo);ds=dijkstra(g,indices=i);component=np.flatnonzero(np.isfinite(ds))
            todo.difference_update(component.tolist())
            start=component[np.argmax(ds[component])]
            ds,prev=dijkstra(g,indices=start,return_predecessors=True)
            end=component[np.argmax(ds[component])]
            if best is not None and ds[end]<=best[0]:continue
            order=[end]
            while order[-1]!=start:order.append(prev[order[-1]])
            best=(ds[end],q[order[::-1]])
        if best is not None and best[0]>=MIN_PATH_M:paths[pair]=best[1]
    if not paths:raise ValueError("No adjacent muscle paths")
    return paths


def _arc(points):
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    keep=np.r_[True,np.diff(s)>1e-8]
    return s[keep],points[keep]


def _resample(points,step=.001):
    s,p=_arc(points)
    u=np.linspace(0,s[-1],max(2,int(np.ceil(s[-1]/step))+1))
    return np.column_stack([np.interp(u,s,p[:,k]) for k in range(3)])


def _smooth_paths(paths,skin,skin_norm):
    """Arclength smoothing and cubic spline; project back onto a local smooth
    tangent surface, then fit once more to avoid snapping to triangle edges."""
    tree=cKDTree(skin)
    out={}
    for pair,p in paths.items():
        raw=_resample(p,.004)
        q=gaussian_filter1d(raw,5.,axis=0,mode="nearest")
        # Keep endpoints close to the anatomy; smooth at the junction itself.
        for _ in range(2):
            dist,ids=tree.query(q,k=8)
            w=np.exp(-.5*(dist/.012)**2);w/=np.maximum(w.sum(axis=1,keepdims=True),1e-20)
            n=unit(np.einsum("vi,vij->vj",w,skin_norm[ids]))
            origin=np.einsum("vi,vij->vj",w,skin[ids])
            q-=n*np.sum((q-origin)*n,axis=1,keepdims=True)
            q=gaussian_filter1d(q,1.2,axis=0,mode="nearest")
        s,q=_arc(q)
        if s[-1]<MIN_PATH_M:continue
        curve=CubicSpline(s,q,axis=0,bc_type="natural")
        out[pair]=_resample(curve(np.linspace(0,s[-1],max(2,int(np.ceil(s[-1]/.001))+1))))
    return out


def _path_samples(paths):
    samples=[];pairs=[];fade=[]
    for pair,p in sorted(paths.items()):
        q=_resample(p);s,_=_arc(q)
        samples.extend(q);pairs.extend([pair]*len(q))
        fade.extend(smooth(0,.030,np.minimum(s,s[-1]-s)))
    return np.asarray(samples),np.asarray(pairs,np.int32),np.asarray(fade)


def path_turns(paths):
    """Angle between successive 20 mm secants (40 mm span), in degrees."""
    angles=[]
    for path in paths.values():
        s,p=_arc(path)
        u=np.arange(.020,s[-1]-.020,.005)
        if not len(u):continue
        def at(t):return np.column_stack([np.interp(t,s,p[:,k]) for k in range(3)])
        a=unit(at(u)-at(u-.020));b=unit(at(u+.020)-at(u))
        angles.extend(np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1),-1,1))))
    return np.asarray(angles)


def curved_reference(q):
    """Cubic B-spline limit tangent of the two-level CC control grid, evaluated
    independently from the render normal at its regular interior lattice."""
    u=q[:,1:-1,2:]-q[:,1:-1,:-2]
    un=q[:,:-2,2:]-q[:,:-2,:-2];us=q[:,2:,2:]-q[:,2:,:-2]
    v=q[:,2:,1:-1]-q[:,:-2,1:-1]
    vw=q[:,2:,:-2]-q[:,:-2,:-2];ve=q[:,2:,2:]-q[:,:-2,2:]
    return unit(np.cross((un+4*u+us)/6,(vw+4*v+ve)/6)).reshape(len(q),-1,3)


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
    curve_fade: np.ndarray
    base_normal: np.ndarray
    paths: dict
    curve_normal_p95: float
    path_turn_p95: float
    edge_distance: np.ndarray
    legacy_curve_normal_p95: float
    legacy_path_turn_p95: float
    stencil: object
    shape_error: float
    curve_sample_count: int


def build(rig,body,mesh,effects=None,region=HORSE_REAR):
    bound,rests,posed=_context(rig,body,effects,region)
    mids={m["id"]:m for m in bound}
    if not set(region.muscles)<=mids.keys():raise ValueError("Missing region muscle")
    clouds=[_belly(mids[name],posed[(name,"left")]) for name in region.muscles]
    tendons=[_tendon(mids[name],rests[(name,"left")]) for name in region.tendons]
    tree=cKDTree(np.vstack(clouds+tendons))
    pts=np.asarray(mesh["points"],float);faces=np.asarray(mesh["faces"],np.int32)
    # Add a 60 mm transition collar outside the original support.
    coarse_distance=tree.query(mirror(pts))[0]
    legacy_selected=np.any((coarse_distance<.095)[faces],axis=1)
    support=coarse_distance<.155
    selected=np.any(support[faces],axis=1)
    selected_ids=np.flatnonzero(selected)
    linear,parent,bary,tris,grids,transition=subdivide(pts,faces,selected)

    active=np.zeros(len(linear),bool);active[grids.ravel()]=True
    edge_tree=cKDTree(mirror(linear[transition]))
    edge_distance=edge_tree.query(mirror(linear))[0]
    fade=smooth(0,EDGE_FADE_M,edge_distance)*active
    coarse_n=coarse_normals(pts,faces)
    base_n=unit(np.einsum("vi,vij->vj",bary,coarse_n[parent]))
    dense,stencil,cc_grid,shape_error=catmull_clark_region(pts,faces,selected_ids,grids,parent,bary,fade)
    dense_w=stencil@np.asarray(mesh["weights"])
    query=mirror(dense)
    distances=np.column_stack([cKDTree(cloud).query(query)[0] for cloud in clouds])
    labels=np.argmin(distances,axis=1)
    nearest=distances.min(axis=1)
    active &= nearest<.105
    labels[~active]=-1
    raw_paths=_boundary_paths(dense,tris,labels,distances,active)
    # D-1L control: original linear surface, nearest-ID paths, no curve smoothing.
    legacy_dist=np.column_stack([cKDTree(cloud).query(mirror(linear))[0] for cloud in clouds])
    legacy_active=np.zeros(len(linear),bool);legacy_active[grids[legacy_selected[selected_ids]].ravel()]=True
    legacy_active &= legacy_dist.min(axis=1)<.105
    legacy_labels=legacy_dist.argmin(axis=1);legacy_labels[~legacy_active]=-1
    legacy_paths=_boundary_paths(linear,tris,legacy_labels,legacy_dist,legacy_active)
    pos=np.flatnonzero(active & (dense[:,0]>0))
    paths=_smooth_paths(raw_paths,dense[pos],base_n[pos])
    boundary,pair,end_fade=_path_samples(paths)
    dist,which=cKDTree(boundary).query(query)
    sigma=GROOVE_FWHM_M/(2*math.sqrt(2*math.log(2)))
    groove=np.exp(-.5*(dist/sigma)**2)*end_fade[which]
    mask=active.astype(float)*(1-smooth(.045,.105,nearest))*fade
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
    # Use the same derivative normals for cinematic and baked game shading.
    rest_n=patch_normals(dense+rest_h[:,None]*base_n,tris,grids,base_n,fade)
    stress_n=patch_normals(dense+stress_h[:,None]*base_n,tris,grids,base_n,fade)
    rest_map,uv=bake(pts,faces,selected_ids,grids,coarse_n,rest_n)
    stress_map,_=bake(pts,faces,selected_ids,grids,coarse_n,stress_n)
    ref=curved_reference(cc_grid)
    interior=grids[:,1:-1,1:-1].reshape(len(grids),-1)
    # Restrict to surface interior far from groove, tendon and blend collar.
    valid=(dist[interior]>.035)&(ridge[interior]<.01)&(edge_distance[interior]>=EDGE_FADE_M)
    def error(n,mask=valid):
        return float(np.percentile(np.degrees(np.arccos(np.clip(
            np.sum(n[interior]*ref,axis=-1)[mask],-1,1))),95))
    legacy_normal=triangle_normals(linear,tris)
    legacy_valid=valid&legacy_selected[selected_ids,None]
    return Relief(dense,parent,bary,dense_w,tris,selected_ids,grids,transition,
                  rest_h,stress_h,rest_n,stress_n,rest_map,stress_map,uv,
                  pair_counts,strain,tuple(angles),ridge,dist,fade,base_n,paths,
                  max(error(rest_n),error(stress_n)),float(np.percentile(path_turns(paths),95)),
                  edge_distance,error(legacy_normal,legacy_valid),float(np.percentile(path_turns(legacy_paths),95)),
                  stencil,shape_error,int(valid.sum()))


def sample_normal_error(mesh,relief):
    """Compare independently reconstructed game atlas normals against dense
    rendered normals at interstitial UVs, both states and a mixed pose."""
    pts=np.asarray(mesh["points"]);faces=np.asarray(mesh["faces"])
    cn=coarse_normals(pts,faces)
    uv_values=(np.arange(8)+.5)/8
    v,u=np.meshgrid(uv_values,uv_values,indexing="ij")
    errors=[]
    side=relief.rest_map.shape[0]
    base_n=unit(np.einsum("vi,vij->vj",relief.bary,cn[relief.parent]))
    mixed_h=.5*(relief.rest_h+relief.stress_h)
    mixed_n=patch_normals(relief.dense+mixed_h[:,None]*base_n,relief.tris,relief.grids,base_n,relief.curve_fade)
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

