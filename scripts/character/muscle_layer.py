"""KAT-1. Closed, outside-in muscle plates on the approved AĞ-1 game cage.

Muscles never use a voxel grid. All source columns originate on shared skin
quad vertices; labels partition faces, then each plate closes its inner shell.
Only a single temporary Catmull–Clark level is used for the smoothness audit.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
import anatomy_mesh as amesh
import anatomy_muscle as am
import body_topology as bt
import body_cage as bc
import body_viewer as bv
import rig_motion as rm


def norm(v):
    return v/np.maximum(1e-15,np.linalg.norm(v,axis=-1,keepdims=True))


def smooth(a,b,x):
    u=np.clip((x-a)/max(1e-12,b-a),0,1)
    return u*u*(3-2*u)


def triangulate(q):
    q=np.asarray(q,int)
    return np.vstack((q[:,[0,1,2]],q[:,[0,2,3]])).astype(np.int32)


def volume(p,t):
    a,b,c=p[t].transpose(1,0,2)
    return float(np.einsum("ij,ij->i",a,np.cross(b,c)).sum()/6)


def adjacency(q):
    """Undirected edge, its two incident faces and orientation in each face."""
    n=len(q);a=q.ravel();b=np.roll(q,-1,axis=1).ravel()
    e=np.sort(np.c_[a,b],axis=1);ff=np.repeat(np.arange(n),4)
    edge,inv,count=np.unique(e,axis=0,return_inverse=True,return_counts=True)
    ordered=np.argsort(inv);start=np.r_[0,np.cumsum(count[:-1])]
    pair=np.full((len(edge),2),-1,int);pair[:,0]=ff[ordered[start]]
    has=count>1;pair[has,1]=ff[ordered[start[has]+1]]
    return edge,pair,count


class RayTree:
    """Actual triangle BVH, vectorized ray packets. No raster/voxel SDF."""
    def __init__(self,points,triangles):
        self.t=np.asarray(points)[triangles]
        self.nodes=[]
        centres=self.t.mean(axis=1)
        def make(ids):
            box=self.t[ids];lo=box.min(axis=(0,1));hi=box.max(axis=(0,1))
            idx=len(self.nodes);self.nodes.append(None)
            if len(ids)<=18:self.nodes[idx]=(lo,hi,ids,-1,-1)
            else:
                axis=int(np.argmax(hi-lo));i=len(ids)//2
                ids=ids[np.argpartition(centres[ids,axis],i)]
                l=make(ids[:i]);r=make(ids[i:]);self.nodes[idx]=(lo,hi,None,l,r)
            return idx
        make(np.arange(len(self.t)))

    def first(self,origin,direction,limit=.6):
        origin=np.asarray(origin,float);direction=np.asarray(direction,float)
        inv=1/np.where(abs(direction)>1e-12,direction,np.where(direction<0,-1e-12,1e-12))
        best=np.full(len(origin),limit,float)
        stack=[(0,np.arange(len(origin)))]
        while stack:
            node,ids=stack.pop()
            if not len(ids):continue
            lo,hi,tri,l,r=self.nodes[node]
            ta=(lo-origin[ids])*inv[ids];tb=(hi-origin[ids])*inv[ids]
            near=np.maximum(0,np.minimum(ta,tb).max(axis=1))
            far=np.maximum(ta,tb).min(axis=1)
            ids=ids[(near<=far)&(near<best[ids])]
            if not len(ids):continue
            if tri is None:stack.extend(((l,ids),(r,ids)));continue
            a,b,c=self.t[tri].transpose(1,0,2);ab=b-a;ac=c-a
            for rows in np.array_split(ids,max(1,int(np.ceil(len(ids)/1024)))):
                d=direction[rows,None,:];h=np.cross(d,ac[None,:,:])
                det=np.einsum("rti,ti->rt",h,ab);ok=abs(det)>1e-12
                v=origin[rows,None,:]-a[None,:,:]
                with np.errstate(invalid="ignore",divide="ignore"):
                    u=np.sum(v*h,axis=2)/det
                    cross=np.cross(v,ab[None,:,:])
                    w=np.sum(d*cross,axis=2)/det
                    t=np.einsum("rti,ti->rt",cross,ac)/det
                with np.errstate(invalid="ignore"):
                    hit=ok&(u>=-1e-9)&(w>=-1e-9)&(u+w<=1+1e-9)&(t>1e-5)
                best[rows]=np.minimum(best[rows],np.where(hit,t,limit).min(axis=1))
        return best


def line_samples(path,step=.013):
    parts=[]
    for a,b in zip(path,path[1:]):
        n=max(2,int(np.ceil(np.linalg.norm(a-b)/step)))
        parts.append(np.linspace(a,b,n,endpoint=False))
    return np.vstack([*parts,path[-1:]]) if len(path)>1 else np.asarray(path)


def graph_for(p,q):
    edge,pair,_=adjacency(q)
    length=np.linalg.norm(p[edge[:,1]]-p[edge[:,0]],axis=1)
    G=coo_matrix((np.r_[length,length],(np.r_[edge[:,0],edge[:,1]],np.r_[edge[:,1],edge[:,0]])),shape=(len(p),len(p))).tocsr()
    return G,edge,pair


def face_fans(global_q):
    """Duplicate only a point where disconnected fans otherwise create
    a non-manifold vertical seam. Preserve every original face/edge."""
    faces=np.asarray(global_q,int);verts,inv=np.unique(faces,return_inverse=True)
    q=inv.reshape(-1,4);refs=list(verts)
    ef,pairs,count=adjacency(q)
    incident=[[] for _ in verts];join=[[] for _ in verts]
    for fi,f in enumerate(q):
        for v in f:incident[v].append(fi)
    for (a,b),(i,j) in zip(ef,pairs):
        if j>=0:join[a].append((i,j));join[b].append((i,j))
    for v,items in enumerate(incident):
        if len(items)<=1:continue
        rem=set(items);network={i:[] for i in items}
        for a,b in join[v]:network[a].append(b);network[b].append(a)
        first=True
        while rem:
            seed=min(rem);component=[];todo=[seed];rem.remove(seed)
            while todo:
                x=todo.pop();component.append(x)
                for y in network[x]:
                    if y in rem:rem.remove(y);todo.append(y)
            if first:first=False;continue
            node=len(refs);refs.append(verts[v]);ix=np.asarray(component)
            q[ix]=np.where(q[ix]==v,node,q[ix])
    return np.asarray(refs),q


@dataclass
class Patch:
    id:str
    target:float
    refs:np.ndarray
    quads:np.ndarray
    shell:np.ndarray
    tri:np.ndarray
    shape:np.ndarray
    boundary:np.ndarray
    host_sites:tuple
    path_rest:np.ndarray
    joints:np.ndarray
    confidence:str


class MuscleLayer:
    """One data-driven outside-in solve. Full-detail legacy geometry is not
    used. Deep filler is an unmeshed volume metadata, not an external patch."""
    def __init__(self,rig,body,profile=None):
        self.rig=rig;self.body=body
        self.profile=profile or json.loads((rm.ASSETS/"anatomy/horse.json").read_text("utf8"))
        data=self.profile["muscle_structure"]
        self.settings=data["layer_settings"];self.offset=(self.settings["skin_mm"]+self.settings["fat_mm"])*.001
        self.mesh=bt.make(rig,body)
        self.p=np.asarray(self.mesh["points"],float);self.q=np.asarray(self.mesh["faces"],int)
        self.skin_tri=triangulate(self.q)
        self.bones=amesh.build_structure_bones(rig,self.profile)
        self.bmap={(b["id"],b["side"]):b for b in self.bones}
        self.identity=np.repeat(np.c_[np.eye(3),np.zeros(3)][None],len(rig.names),axis=0)
        self.groups=[]
        for g in data["groups"]:
            members=[m for m in data["muscles"] if m["group"]==g["id"]]
            self.groups.append({**g,"target_cm3":sum(m["target_cm3"] for m in members)})
        self.fillers=[g for g in self.groups if g["filler"]]
        self.groups=[g for g in self.groups if not g["filler"]]
        self._assign()

    def _point(self,link):
        name=link["bone"];bone=self.bmap.get((name,"left"),self.bmap.get((name,"mid")))
        return self.rig.rest[self.rig.names[bone["joint"]]]+np.asarray(link["point"])*.001,bone["joint"]

    def _anchors(self,g):
        h=g["heads"][0];path=[];joints=[];sites=[]
        for kind in ("origin","insertion"):
            areas=[h[kind]]+h.get(kind+"_areas",[]);points=[]
            for area in areas:
                for xyz in area["line"]:
                    p,j=self._point(dict(bone=area["bone"],point=xyz))
                    points.append(p);sites.append((p,area["bone"]))
            # Each course's endpoints are the actual attachment strip barycentres.
            area=areas[0];a,j=self._point(dict(bone=area["bone"],point=np.asarray(area["line"]).mean(0)))
            if kind=="origin":
                path.append(a);joints.append(j)
                for via in h.get("via",[]):
                    c,k=self._point(via);path.append(c);joints.append(k)
            else:path.append(a);joints.append(j)
        return np.asarray(path),np.asarray(joints),tuple(sites)

    def _pose(self,mat):
        if mat is None or np.array_equal(mat,self.identity):
            return self.p.copy(),self.bones
        w=self.mesh["weights"];M=(w@mat.reshape(len(mat),12)).reshape(-1,3,4)
        pts=np.einsum("nij,nj->ni",M[:,:,:3],self.p)+M[:,:,3]
        bones=[]
        for b in self.bones:
            r,t=mat[b["joint"],:,:3],mat[b["joint"],:,3]
            bones.append({**b,"points":b["points"]@r.T+t})
        return pts,bones

    def _clearance(self,p,bones,ids):
        """Distance along a single shared column to opposite skin and actual
        posed bone surfaces. Limits are kept conservative at convex folds."""
        normal=norm(bc.normals(p,self.q))
        edges,_,_=adjacency(self.q);e0,e1=edges.T
        degree=np.bincount(edges.ravel(),minlength=len(p));raw=normal.copy()
        for _ in range(4):
            total=np.zeros_like(normal)
            np.add.at(total,e0,normal[e1]);np.add.at(total,e1,normal[e0])
            normal=norm(.35*raw+.35*normal+.30*total/np.maximum(1,degree[:,None]))
        x=p[ids];n=normal[ids];origin=x-n*.0008
        skin_tree=RayTree(p,self.skin_tri)
        skin=skin_tree.first(origin,-n,.65)+.0008
        closest=np.full(len(ids),.65);host=np.full(len(ids),-1,int)
        hits=[];signed=np.full(len(ids),10.);base_signed=np.full(len(ids),10.)
        select=np.full(len(p),-1,int);select[ids]=np.arange(len(ids))
        face=self.q[np.all(select[self.q]>=0,axis=1)]
        fm=p[face].mean(axis=1);fn=norm(normal[face].mean(axis=1));fcap=np.full(len(face),.65)
        for j,b in enumerate(bones):
            tree=RayTree(b["points"],b["triangles"])
            d=tree.first(origin,-n,.65)+.0008
            take=d<closest;closest=np.minimum(closest,d);host[take]=j
            fcap=np.minimum(fcap,tree.first(fm-fn*.0008,-fn,.65)+.0008)
            obj=am.BoneSurface(b)
            signed=np.minimum(signed,obj.signed_query(x,k_tris=12,margin=.020)[0])
            base_signed=np.minimum(base_signed,obj.signed_query(x-n*self.offset,k_tris=12,margin=.020)[0])
        cap=np.minimum(skin*.37-self.offset,closest-self.offset-.004)
        # A shared face midpoint can meet a bone before its four corners.
        for k in range(4):np.minimum.at(cap,select[face[:,k]],fcap-self.offset-.004)
        cap=np.clip(cap,0.,.16)
        cap[(signed<self.offset+.002)|(base_signed<.001)]=0
        # Curvature sign decides whether inward or outward normal columns
        # converge. Bound both, rather than creating arbitrary local spikes.
        e=edges[np.all(select[edges]>=0,axis=1)];a,b=select[e].T
        edgevec=p[e[:,1]]-p[e[:,0]];dn=normal[e[:,1]]-normal[e[:,0]]
        curv=np.sum(dn*edgevec,axis=1)/np.maximum(np.sum(edgevec*edgevec,axis=1),1e-12)
        radius=.43/np.maximum(abs(curv),1e-6)
        inward=np.where(curv>0,radius,.30);outward=np.where(curv<0,radius,.30)
        np.minimum.at(cap,a,inward);np.minimum.at(cap,b,inward)
        outcap=np.full(len(ids),.30)
        np.minimum.at(outcap,a,outward);np.minimum.at(outcap,b,outward)
        # If an already posed baseline skin cuts a bone, move the COMMON
        # outer column to a safe position (rest uses kassız rejection).
        correction=np.maximum(0,.002-base_signed)
        return normal,cap,closest,host,outcap,correction

    def _assign(self):
        f=self.p[self.q].mean(1)
        # Hip and hind leg only. No tail strip; no hoof and bare tarsal/metatarsus.
        mask=(f[:,0]>1e-8)&(self.p[self.q,0].min(axis=1)>=-1e-8)&(f[:,1]>.565)&(f[:,2]<-.235)&(f[:,2]>-.88)
        mask&=~((f[:,0]<.040)&(f[:,2]<-.745)&(f[:,1]<1.30))
        preliminary=np.flatnonzero(mask);nodes=np.unique(self.q[preliminary])
        n,cap,bone,host,_,_=self._clearance(self.p,self.bones,nodes)
        caps=np.zeros(len(self.p));caps[nodes]=cap
        # Kassız areas when the skeletal prominence sits at/near the skin.
        mask[preliminary]&=(caps[self.q[preliminary]].min(axis=1)>.0013)
        fi=np.flatnonzero(mask);q0=self.q[fi];centre=f[fi];tree=cKDTree(centre)
        edges,pairs,_=adjacency(q0);jj=pairs[:,1]>=0;links=pairs[jj]
        weights=np.linalg.norm(centre[links[:,0]]-centre[links[:,1]],axis=1)
        graph=coo_matrix((np.r_[weights,weights],(np.r_[links[:,0],links[:,1]],np.r_[links[:,1],links[:,0]])),shape=(len(fi),len(fi))).tocsr()
        costs=[];paths=[];seeds_list=[]
        for g in self.groups:
            path,joints,sites=self._anchors(g)
            guides=np.array([self._point(x)[0] for x in g["layer_guide"]])
            line=line_samples(guides);_,ids=tree.query(line)
            # Use attachment projections only in the authored strip's
            # neighbourhood. A deep bone may face the opposite skin sheet.
            extra=[]
            for site,_ in sites:
                _,near=tree.query(site,k=min(48,len(fi)))
                near=np.atleast_1d(near)
                dis=cKDTree(line).query(centre[near])[0];k=np.argmin(dis)
                if dis[k]<g["layer_width_mm"]*.001:extra.append(near[k])
            seeds=np.unique(np.r_[ids,extra].astype(int))
            d=dijkstra(graph,indices=seeds,min_only=True)
            costs.append(d/(g["layer_width_mm"]*.001));paths.append((path,joints,sites,guides));seeds_list.append(seeds)
        cost=np.asarray(costs);owner=np.argmin(cost,axis=0)
        orphan=~np.isfinite(cost.min(axis=0))
        facep=self.p[q0]
        area=.5*(np.linalg.norm(np.cross(facep[:,1]-facep[:,0],facep[:,2]-facep[:,0]),axis=1)+
                 np.linalg.norm(np.cross(facep[:,2]-facep[:,0],facep[:,3]-facep[:,0]),axis=1))
        # Assigned physical AREA, not face count. Strong fibre/attachment
        # geodesic prior remains, but a tiny TFL cannot be inflated to a balloon
        # merely because its neighbors own too much of the shared outer skin.
        ideal=np.array([g["target_cm3"]**.84 for g in self.groups],float)
        ideal*=area[~orphan].sum()/ideal.sum()
        bias=np.zeros(len(self.groups))
        for _ in range(64):
            owner=np.argmin(cost-bias[:,None],axis=0)
            got=np.bincount(owner[~orphan],weights=area[~orphan],minlength=len(ideal))
            delta=np.log(ideal/np.maximum(got,ideal*.04))
            if np.max(abs(got/ideal-1))<.035:break
            bias+=.095*np.clip(delta,-1.2,1.2);bias-=bias.mean()
        cost=cost-bias[:,None]
        owner[orphan]=-1
        # Graph majority denoising preserves the source geometry. Cost is
        # physical geodesic distance; distant labels cannot jump over seams.
        for _ in range(4):
            scores=cost.T.copy()
            for i in range(len(self.groups)):
                count=np.zeros(len(fi));a,b=links.T
                np.add.at(count,a,(owner[b]==i));np.add.at(count,b,(owner[a]==i))
                scores[:,i]-=.13*count
            owner=np.argmin(scores,axis=1);owner[orphan]=-1
        # Keep one edge-connected plate per group. Assign small islands to the
        # adjacent label (not void), avoiding detached "muscle islands".
        for _ in range(5):
            changes=0
            for g in range(len(self.groups)):
                ids=np.flatnonzero(owner==g)
                if not len(ids):continue
                count,lab=connected_components(graph[ids][:,ids],directed=False)
                if count<=1:continue
                sizes=np.bincount(lab);main=np.argmax(sizes)
                for k in np.flatnonzero(np.arange(count)!=main):
                    block=ids[lab==k];neigh=np.unique(graph[block].indices)
                    candidates=np.unique(owner[neigh]);candidates=candidates[(candidates>=0)&(candidates!=g)]
                    if len(candidates):
                        choose=candidates[np.argmin(cost[candidates][:,block].mean(axis=1))]
                        owner[block]=choose;changes+=len(block)
            if not changes:break
        self.faces_left=fi[owner>=0];self.owner=owner[owner>=0]
        q0=self.q[self.faces_left]
        # Shared boundary smoothing. One movement for an interface vertex,
        # tangent to the original skin; not separate per-group contour edits.
        e,pa,ct=adjacency(q0);seam=(pa[:,1]<0);both=~seam
        seam[both]=self.owner[pa[both,0]]!=self.owner[pa[both,1]]
        ed=e[seam];deg=np.bincount(ed.ravel(),minlength=len(self.p));sumv=np.zeros_like(self.p)
        for a,b in ((ed[:,0],ed[:,1]),(ed[:,1],ed[:,0])):
            np.add.at(sumv,a,self.p[b])
        dv=.42*(sumv/np.maximum(1,deg[:,None])-self.p)
        dv-=n*np.sum(dv*n,axis=1,keepdims=True)
        dv*=np.minimum(1,.003/np.maximum(np.linalg.norm(dv,axis=1,keepdims=True),1e-12))
        dv[(deg!=2)|(abs(self.p[:,0])<1e-6)]=0
        self.seam_shift=dv
        self.patches=[]
        for i,g in enumerate(self.groups):
            faces=q0[self.owner==i]
            if not len(faces):raise ValueError("No surface for "+g["id"])
            refs,q=face_fans(faces);p=self.p[refs]
            edge,pair,ct=adjacency(q);border=edge[ct==1]
            # Face-edge winding from outer face; matched side-wall orientation.
            directed=np.stack([q,np.roll(q,-1,axis=1)],axis=-1).reshape(-1,2)
            keys=set(map(tuple,np.sort(border,axis=1)));side=np.asarray([x for x in directed if tuple(sorted(x)) in keys],int)
            m=len(refs);shell=np.vstack([q,q[:,::-1]+m,np.c_[side[:,1],side[:,0],side[:,0]+m,side[:,1]+m]])
            G,_,_=graph_for(p,q);bound=np.unique(border)
            dist=dijkstra(G,indices=bound,min_only=True)
            radius=max(self.settings["rim_mm"]*.001,float(dist.max())*.75,.015)
            shape=smooth(0,radius,dist)
            path,joints,sites,guide=paths[i]
            line=line_samples(guide,.008);near=cKDTree(line).query(p)[1]
            arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
            u=arc[near]/max(arc[-1],1e-9)
            section=np.asarray(g["heads"][0]["thickness"],float)
            profile=np.interp(u,section[:,0],section[:,1])
            shape*=np.sqrt(np.maximum(.20,profile))
            shape[bound]=0.
            degree=np.bincount(edge.ravel(),minlength=len(refs));aa,bb=edge.T
            for _ in range(5):
                v=np.zeros_like(shape);np.add.at(v,aa,shape[bb]);np.add.at(v,bb,shape[aa])
                shape=.48*shape+.52*v/np.maximum(1,degree);shape[bound]=0.
            if shape.max()>0:shape/=shape.max()
            self.patches.append(Patch(g["id"],g["target_cm3"]*1e-6,refs,q,shell,triangulate(shell),shape,bound,sites,path,joints,g["confidence"]))
        self.unique=np.unique(np.concatenate([p.refs for p in self.patches]))
        self.select=np.full(len(self.p),-1,int);self.select[self.unique]=np.arange(len(self.unique))
        self.base_bare=int(len(preliminary)-len(self.faces_left))

    def prepare(self,mat=None):
        p,bones=self._pose(mat);n,cap,hit,host,outcap,correction=self._clearance(p,bones,self.unique)
        if mat is None:shift=self.seam_shift
        else:
            W=self.mesh["weights"];R=(W@mat[:,:,:3].reshape(len(mat),9)).reshape(-1,3,3)
            shift=np.einsum("nij,nj->ni",R,self.seam_shift)
        base=p+shift-n*self.offset
        base[self.unique]+=n[self.unique]*np.minimum(.025,correction)[:,None]
        # Smooth conservative cap locally on original adjacency. No column
        # is increased beyond its measured collision distance.
        e,_,_=adjacency(self.q);ii=self.select[e];ii=ii[np.all(ii>=0,axis=1)];a,b=ii.T
        raw_cap=cap.copy()
        for _ in range(5):
            avg=np.zeros_like(cap);deg=np.zeros_like(cap)
            np.add.at(avg,a,cap[b]);np.add.at(avg,b,cap[a]);np.add.at(deg,a,1);np.add.at(deg,b,1)
            cap=np.minimum(cap,.55*cap+.45*avg/np.maximum(1,deg))
            avg=np.zeros_like(outcap);np.add.at(avg,a,outcap[b]);np.add.at(avg,b,outcap[a])
            outcap=np.minimum(outcap,.65*outcap+.35*avg/np.maximum(1,deg))
        transforms=self.identity if mat is None else mat
        filler_state=[]
        for group in self.fillers:
            role=group.get("rigid_role","girdle")
            name=self.profile["roles"].get(role,role).format(side="left")
            j=self.rig.names.index(name)
            filler_state.append(dict(id=group["id"],volume_cm3=group["target_cm3"],
                                     joint=name,rigid_transform=transforms[j].copy(),mesh=None))
        return dict(points=p,bones=bones,normal=n,base=base,cap=cap,raw_cap=raw_cap,outcap=outcap,
                    correction=correction,mat=transforms,hit=hit,host=host,fillers=filler_state)

    def solve_patch(self,patch,state,effort=0):
        refs=patch.refs;n=state["normal"][refs];base=state["base"][refs];cap=state["cap"][self.select[refs]]
        m=state["mat"];path=np.einsum("nij,nj->ni",m[patch.joints,:,:3],patch.path_rest)+m[patch.joints,:,3]
        restL=np.linalg.norm(np.diff(patch.path_rest,axis=0),axis=1).sum();nowL=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
        ratio=nowL/max(restL,1e-9)
        # Visible displacement at effort or shortness, strictly zero at the
        # shared boundary. A modest shift along the local fibre parameter
        # moves the thickest cross-section toward the shortened attachment.
        shape=patch.shape.copy()
        frac=np.clip(1-ratio,0,.25)
        guide=norm(path[-1]-path[0]);ax=(base-base.mean(0))@guide
        shift_weight=.5+.5*np.tanh(ax/.045)
        if frac>0:shape=np.clip(shape*(1+.65*frac*np.tanh(ax/.09)),0,1)
        # Effort sweeps along the fibre rather than a uniform expansion that
        # the volume solve would simply cancel. It is zero at the shared rim.
        effort_shape=shape*(.004+.017*shift_weight)*float(np.clip(effort,0,1))
        effort_shape+=shape*(.030*frac)*shift_weight
        idx=self.select[refs];raw=state["raw_cap"][idx]
        outcap=state["outcap"][idx]
        edge=np.minimum(cap,.0018)
        # Individual attachment sites can extend the same existing column to
        # a real bone intersection if the ray is already safely near that
        # named bone, WITHIN the point's anatomical attachment region.
        hit=state["hit"][idx];host=state["host"][idx]
        endpoint=state["points"][refs]-n*hit[:,None]
        depth=np.maximum(0,hit-self.offset+state["correction"][idx]-.0003)
        byhost=[state["bones"][k]["id"] if k>=0 else "" for k in host]
        floor=np.zeros_like(cap);anchors=[];errors=[];anchor_records=[]
        border=np.zeros(len(refs),bool);border[patch.boundary]=True
        for point,name in patch.host_sites:
            bone0=self.bmap.get((name,"left"),self.bmap.get((name,"mid")))
            j=bone0["joint"];target=m[j,:,:3]@point+m[j,:,3]
            options=np.flatnonzero((np.asarray(byhost)==name)&(~border)&(depth<=raw+.008)&(depth<.14))
            if not len(options):continue
            distance=np.linalg.norm(endpoint[options]-target,axis=1);k=options[np.argmin(distance)]
            gap=float(distance.min())
            if gap>.040:continue
            floor[k]=depth[k];anchors.append(k);errors.append(gap);anchor_records.append((int(k),name,float(gap)))
        # Bone contact from an explicit ray is continuous with the belly
        # rather than a separate ribbon; smooth its neighbouring column ramp.
        if anchors:
            localG,_,_=graph_for(base,patch.quads)
            for k in sorted(set(anchors)):
                d=dijkstra(localG,indices=k,limit=.035)
                influence=(1-smooth(0,.035,d))*floor[k]
                floor=np.maximum(floor,np.minimum(influence,raw))
        floor[patch.boundary]=0.
        # A basal thickness mode uses as much smoothly permitted inward space
        # as possible; residual volume raises one smooth exterior envelope.
        # It does not turn the sharp per-vertex cap deficit into skin spikes.
        weighted_cap=np.maximum(edge,cap*shape)
        pivot=max(.018,float(np.percentile(cap,60)))
        def build(scale):
            in_factor=min(1.,scale/pivot)
            inner=np.maximum(edge+(weighted_cap-edge)*in_factor,floor)
            beta=max(0.,scale-pivot)
            expand=np.minimum(shape*beta+effort_shape,outcap)
            expand[patch.boundary]=0.
            points=np.vstack([base+n*expand[:,None],base-n*inner[:,None]])
            return points,expand,inner,volume(points,patch.tri)
        lo=0.;hi=.45
        for _ in range(25):
            mid=(lo+hi)*.5;_,_,_,v=build(mid)
            if v<patch.target:lo=mid
            else:hi=mid
        points,expand,inner,v=build((lo+hi)*.5)
        return dict(id=patch.id,points=points,triangles=patch.tri,quads=patch.shell,
                    outer_count=len(refs),outer_shift=expand,inner_depth=inner,volume=v,target=patch.target,
                    ratio=ratio,refs=refs,boundary=patch.boundary,confidence=patch.confidence,
                    anchors_hit=len(anchors),anchors_total=len(patch.host_sites),anchor_site_max_mm=1000*max(errors,default=0.),anchor_records=anchor_records)

    def solve(self,effort=0,mat=None,state=None):
        state=self.prepare(mat) if state is None else state
        values=[self.solve_patch(p,state,effort.get(p.id,0) if isinstance(effort,dict) else effort)
                for p in self.patches]
        return values,state

    def compare_arrays(self,results,state):
        points=[];tri=[];group=[];off=0
        for i,h in enumerate(results):
            for side in (1,-1):
                p=h["points"]*[side,1,1];t=h["triangles"] if side==1 else h["triangles"][:,::-1]
                points.append(p);tri.append(t+off);group.extend([i]*len(t));off+=len(p)
        return dict(muscle_points=np.vstack(points).astype(np.float32),muscle_triangles=np.vstack(tri).astype(np.int32),
                    muscle_group=np.array(group,np.int32),skin_points=state["points"].astype(np.float32),
                    skin_triangles=self.skin_tri.astype(np.int32),group_names=np.array([p.id for p in self.patches]))

# KAT-2: continuously clipped, common-column whole-horse layer. The KAT-1
# MuscleLayer above remains only for historical comparisons.
def clip_bary(poly, field):
    """Clip a barycentric polygon by one affine signed function on its source
    triangle. No vertex ownership; new edges follow exact zero crossings."""
    if len(poly)==0:return poly
    v=poly@field;out=[]
    for a,b,va,vb in zip(poly,np.roll(poly,-1,axis=0),v,np.roll(v,-1)):
        if va>=-1e-12:out.append(a)
        if (va>1e-12 and vb<-1e-12) or (va<-1e-12 and vb>1e-12):
            out.append(a+(b-a)*(va/(va-vb)))
    return np.asarray(out).reshape(-1,3)


def tri_edges(t):
    t=np.asarray(t,int);d=np.stack([t,np.roll(t,-1,axis=1)],axis=2).reshape(-1,2)
    e,inv,c=np.unique(np.sort(d,axis=1),axis=0,return_inverse=True,return_counts=True)
    return e,c,d[c[inv]==1]


class CurvePartition:
    """The single welded outer tessellation. Barycentric references are the
    authority at every original vertex, edge crossing and triple junction.
    Two sides are mirrored from one authored half, not classified separately."""
    def __init__(self,model):
        self.model=model
        self.spec,self.fields,self.belly=model.layer_fields()
        self.n_groups=len(self.spec);lookup={};refs=[];bary=[];faces=[[] for _ in range(2*self.n_groups)]
        def insert(ids,w):
            w=np.where(abs(w)<1e-10,0,w);w=w/w.sum()
            ix=np.flatnonzero(w>0);ii=ix[np.argsort(ids[ix])]
            key=tuple((int(ids[k]),int(round(w[k]*1e10))) for k in ii)
            if key not in lookup:
                lookup[key]=len(refs);refs.append(ids.copy());bary.append(w.copy())
            return lookup[key]
        t=model.t;left=t[(model.p[t,0].min(axis=1)>=-1e-8)&(model.p[t,0].max(axis=1)>1e-8)]
        values=self.fields[left]
        candidates=values.max(axis=1)>1e-12
        for ids,vs,active in zip(left,values,candidates):
            js=np.flatnonzero(active)
            if not len(js):continue
            for j in js:
                poly=clip_bary(np.eye(3),vs[:,j])
                for k in js:
                    if k!=j:poly=clip_bary(poly,vs[:,j]-vs[:,k])
                    if len(poly)<3:break
                if len(poly)<3:continue
                a=[insert(ids,w) for w in poly];b=[insert(model.mirror[ids],w) for w in poly]
                for k in range(1,len(a)-1):
                    f=[a[0],a[k],a[k+1]]
                    if len(set(f))<3:continue
                    faces[j].append(f);faces[j+self.n_groups].append([b[0],b[k+1],b[k]])
        self.refs=np.asarray(refs,int);self.bary=np.asarray(bary,float)
        self.outer=self.interp(model.p);self.n=len(refs)
        scores=np.sum(self.fields[self.refs]*self.bary[:,:,None],axis=1)
        self.seam=np.zeros(self.n,bool)
        self.patches=[];walls={};all_outer=[]
        for i,tf in enumerate(faces):
            if not tf:raise ValueError("No continuous support "+self.spec[i%self.n_groups]["id"])
            t=np.asarray(tf,int)
            # Collinear floating point slivers with exact zero area are omitted;
            # actual non-manifold or disconnected regions are NOT repaired.
            e,c,bd=tri_edges(t);self.seam[bd.ravel()]=True
            refs_i=np.unique(t);j=i%self.n_groups
            # Smooth distance to both curved exterior and intersecting group
            # boundaries (the latter is the affine equality field).
            margin=scores[refs_i,j]
            other=np.delete(scores[refs_i],j,axis=1).max(axis=1)
            distance=np.maximum(0,np.minimum(margin,(margin-other)*.5))
            radius=max(.003,min(.035,float(np.percentile(distance[~np.isin(refs_i,np.unique(bd))],85)) if np.any(~np.isin(refs_i,np.unique(bd))) else .003))
            shape=smooth(0.,radius,distance)
            border=np.isin(refs_i,np.unique(bd))
            shape[border]=0.
            # Inner uses the same coarse source skin tessellation, with an
            # optional safe interior fan removal on valence-three vertices.
            inner=t.copy()
            inner=self.sparse_inner(inner,refs_i,border)
            wall=[]
            for a,b in bd:
                key=tuple(sorted((int(a),int(b))))
                u,v=key
                # Fixed canonical diagonal on both neighboring volumes.
                w=np.array([[v,u,u+self.n],[v,u+self.n,v+self.n]],int)
                if int(a)!=u:w=w[:,::-1]
                wall.extend(w.tolist());walls.setdefault(key,[]).append((i,w))
            shell=np.vstack([t,inner[:,::-1]+self.n,np.asarray(wall,int)])
            all_outer.append(t)
            self.patches.append(dict(id=self.spec[j]["id"],side="left" if i<self.n_groups else "right",
                refs=refs_i,shape=shape,outer=t,inner=inner,wall=np.asarray(wall,int),tri=shell,
                boundary=np.unique(bd),distance=distance,thickness_cap=self.spec[j]["thickness_cap_mm"]*.001,
                source_index=j))
        self.surface_tri=np.vstack(all_outer)
        self.walls=walls
        self.shared_wall_fail=0;self.shared_walls=0
        for entries in walls.values():
            if len(entries)>2:self.shared_wall_fail+=1
            if len(entries)==2:
                self.shared_walls+=1
                a,b=entries[0][1],entries[1][1]
                if not np.array_equal(a,b[:,::-1]):self.shared_wall_fail+=1
        # Global trim edges separate group sheets; all group-boundary vertices
        # share exactly the same displacement and thickness.
        self.tri=np.vstack([g["tri"] for g in self.patches])
        self.tri_group=np.repeat(np.arange(len(self.patches)),[len(g["tri"]) for g in self.patches])
        self.base_indices=np.full(len(model.p),-1,int)
        pure=np.flatnonzero((self.bary>1-1e-9).any(axis=1))
        self.base_indices[self.refs[pure,np.argmax(self.bary[pure],axis=1)]]=pure

    def interp(self,x):
        return np.einsum("vi,vi...->v...",self.bary,np.asarray(x)[self.refs])

    def sparse_inner(self,t,refs,border):
        """Remove only nearly planar convex interior fans. Its projected boundary
        is unchanged. This reduces redundant fine head/skin interior facets
        without touching any wall or opening inner shell edges."""
        local=np.full(self.n,-1,int);local[refs]=np.arange(len(refs))
        deg=np.bincount(t.ravel(),minlength=self.n);bset=set(refs[border])
        cand=[int(v) for v in refs if 3<=deg[v]<=6 and v not in bset]
        if not cand:return t
        incident={v:[] for v in cand}
        for i,f in enumerate(t):
            for v in f:
                if v in incident:incident[v].append(i)
        gone=np.zeros(len(t),bool);new=[]
        for v in cand:
            rows=incident[v]
            if len(rows)!=deg[v] or gone[rows].any():continue
            edges=[]
            for f in t[rows]:
                k=int(np.where(f==v)[0][0]);edges.append((int(f[(k+1)%3]),int(f[(k+2)%3])))
            link=dict(edges)
            if len(link)!=len(edges):continue
            ring=[edges[0][0]]
            for _ in range(len(rows)-1):
                if ring[-1] not in link:break
                ring.append(link[ring[-1]])
            if len(set(ring))!=len(rows) or link.get(ring[-1])!=ring[0]:continue
            # Convex, nearly planar fan only. No boundary contractions.
            old=self.outer[t[rows]];nn=norm(np.cross(old[:,1]-old[:,0],old[:,2]-old[:,0]))
            n=norm(nn.mean(0));rr=self.outer[ring]
            turn=np.einsum("ij,j->i",np.cross(np.roll(rr,-1,axis=0)-rr,np.roll(rr,-2,axis=0)-np.roll(rr,-1,axis=0)),n)
            if np.min(nn@n)<.96 or np.min(turn)<1e-10:continue
            f=np.array([[ring[0],ring[k],ring[k+1]] for k in range(1,len(ring)-1)],int)
            sample=self.outer[f];fn=norm(np.cross(sample[:,1]-sample[:,0],sample[:,2]-sample[:,0]))
            if np.min(fn@n)<.96:continue
            new.extend(f.tolist());gone[rows]=True
        return np.vstack([t[~gone],np.asarray(new,int).reshape(-1,3)])


class BoneFields:
    """Use the *authored bone implicit surfaces*, not a muscle voxel grid.
    The smooth union/cut functions match anatomy_mesh. Bone SDF clearance
    is conservative near its sampled surface; exact triangulated skin rays
    handle the opposite skin sheet independently."""
    def __init__(self,rig,hind,body):
        self.rig=rig;self.items=[];self.lookup={}
        def add(spec,joint,side):
            origin=rig.rest[joint];sign=np.array([-1,1,1]) if side=="right" else np.ones(3)
            bounds=np.asarray([amesh.primitive(row) for row in spec["forms"]])
            lo=bounds[:,0].min(0)-12;hi=bounds[:,1].max(0)+12
            self.items.append(dict(spec=spec,origin=origin,sign=sign,j=rig.names.index(joint),lo=lo,hi=hi,side=side))
            self.lookup[(spec["id"],side)]=(origin,sign,rig.names.index(joint))
        for spec in hind["bones"]:
            for side in ("left","right"):
                j=hind["roles"][spec["role"]].format(side=side)
                add(spec,j,side)
        for spec in hind["muscle_structure"]["axial_bones"]:add(spec,spec["joint"],"mid")
        for spec in body["bones"]:
            for side in (("left","right") if spec.get("bilateral",False) else ("mid",)):
                j=body["roles"][spec["role"]].format(side=side)
                add(spec,j,side)
    def evaluate(self,p,mat):
        p=np.asarray(p,float);out=np.full(len(p),.2)
        for item in self.items:
            j=item["j"];r=mat[j,:,:3];trans=mat[j,:,3]
            origin=item["origin"]@r.T+trans
            sign=item["sign"];spec=item["spec"]
            corners=np.array(np.meshgrid(*zip(item["lo"],item["hi"]))).reshape(3,-1).T
            w=(corners*sign*.001)@r.T+origin
            lo=w.min(0)-.016;hi=w.max(0)+.016
            ix=np.flatnonzero(np.all((p>=lo)&(p<=hi),axis=1))
            if not len(ix):continue
            x=((p[ix]-origin)@r)*sign*1000
            good=np.all((x>=item["lo"]-15)&(x<=item["hi"]+15),axis=1)
            ix=ix[good];x=x[good]
            if not len(ix):continue
            grid=x.T
            f=amesh.primitive(spec["forms"][0],grid)
            width=2.6*float(spec["step"])
            for row in spec["forms"][1:]:
                v=amesh.primitive(row,grid);blend=np.maximum(width-np.abs(f-v),0)
                f=np.minimum(f,v)-.25*blend**2/width
            for row in spec.get("cut",[]):f=np.maximum(f,-amesh.primitive(row,grid))
            out[ix]=np.minimum(out[ix],f*.001)
        return out
    def path(self,head,side):
        coords=[];ids=[]
        for kind in ("origin","via","insertion"):
            if kind=="via":links=head.get("via",[])
            else:
                a=head[kind];links=[dict(bone=a["bone"],point=np.asarray(a["line"]).mean(axis=0))]
            for link in links:
                key=(link["bone"],side);item=self.lookup.get(key,self.lookup.get((link["bone"],"mid")))
                if item is None:continue
                origin,sign,j=item
                coords.append(origin+np.asarray(link["point"])*sign*.001);ids.append(j)
        return np.asarray(coords),np.asarray(ids,int)


class CurveMuscleLayer:
    """Whole-horse visible volume solves; hidden target share is metadata.
    All volumes use one shared vertex pool, with common wall vertices and
    opposing winding. Outer relief is independent of target deficit."""
    def __init__(self,rig,body,mesh):
        import muscle_map as mm
        self.rig=rig;self.body=body;self.mesh=mesh
        self.map=mm.MuscleMap(rig,body,mesh=mesh)
        self.part=CurvePartition(self.map)
        self.hind=json.loads((rm.ASSETS/"anatomy/horse.json").read_text("utf8"))
        self.torso=json.loads((rm.ASSETS/"anatomy/horse_body.json").read_text("utf8"))
        self.settings=self.map.spec["layer_settings"]
        self.offset=(self.settings["skin_mm"]+self.settings["fat_mm"])*.001
        self.depth_seam=self.settings["seam_depth_mm"]*.001
        self.bones=BoneFields(rig,self.hind,self.torso)
        self.identity=np.repeat(np.c_[np.eye(3),np.zeros(3)][None],len(rig.names),axis=0)
        h=self.hind["muscle_structure"]
        all_groups={g["id"]:g for g in h["groups"]+self.torso["muscle_groups"]}
        members={}
        for m in h["muscles"]+self.torso["muscles"]:members.setdefault(m["group"],[]).append(m)
        for g in self.part.patches:
            data=all_groups[g["id"]];mmembers=members[g["id"]]
            target=data.get("target_cm3",sum(x["target_cm3"] for x in mmembers))*1e-6
            g["target"]=target;g["confidence"]=data.get("confidence","tahmin")
            guide=max(mmembers,key=lambda x:x["target_cm3"])
            if "heads" in data:head=data["heads"][0]
            else:head=guide["heads"][0]
            path,joints=self.bones.path(head,g["side"])
            g["path"]=path;g["joints"]=joints
            g["rest_length"]=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
            # Compact patch indices for volume solving, same global topology.
            refs=np.unique(g["tri"]%self.part.n)
            local=np.full(self.part.n,-1,int);local[refs]=np.arange(len(refs))
            g["tri_local"]=local[g["tri"]%self.part.n]+(g["tri"]>=self.part.n)*len(refs)
            assert np.array_equal(refs,g["refs"])
        self.filler_base={g["id"]:float(g.get("target_cm3",sum(x["target_cm3"] for x in members[g["id"]])))
                          for g in all_groups.values() if g["filler"]}

    def _skin_geometry(self,mat):
        p=self.map.p if mat is self.identity else bv.skin(self.map.p,self.mesh["weights"],mat)
        n=norm(bc.normals(p,self.map.q));a,b=self.map.edges.T
        deg=np.bincount(self.map.edges.ravel(),minlength=len(p));old=n.copy()
        for _ in range(3):
            v=np.zeros_like(n);np.add.at(v,a,n[b]);np.add.at(v,b,n[a])
            n=norm(.5*old+.22*n+.28*v/np.maximum(1,deg[:,None]))
        e=p[b]-p[a];dn=n[b]-n[a]
        curv=np.sum(e*dn,axis=1)/np.maximum(np.sum(e*e,axis=1),1e-12)
        rad=.34/np.maximum(abs(curv),1e-6)
        inc=np.full(len(p),.20);out=np.full(len(p),.020)
        np.minimum.at(inc,a,np.where(curv>0,rad,.20));np.minimum.at(inc,b,np.where(curv>0,rad,.20))
        np.minimum.at(out,a,np.where(curv<0,rad,.020));np.minimum.at(out,b,np.where(curv<0,rad,.020))
        return p,n,inc,out

    def prepare(self,mat=None):
        mat=self.identity if mat is None else mat
        p,n,inc,out=self._skin_geometry(mat);part=self.part
        base=part.interp(p);normal=norm(part.interp(n))
        # Ray to the opposite actual skin sheet, plus curvature-dependent
        # cap. Clearance bone samples are physical 5mm along common columns.
        skin=RayTree(p,self.map.t).first(base-normal*.0006,-normal,.22)+.0006
        inward=np.minimum(part.interp(inc),skin*.39)
        outward=np.minimum(part.interp(out),.020)
        depth=np.arange(-.0125,.1126,.005)
        sample=base[:,None,:]-normal[:,None,:]*depth[None,:,None]
        sdf=self.bones.evaluate(sample.reshape(-1,3),mat).reshape(len(base),len(depth))
        hit=sdf<.003
        first=np.argmax(hit,axis=1)
        clear=np.where(hit.any(axis=1),depth[first]-.003,.12)
        # Shared correction only where the source skin already meets bone,
        # never beyond the permitted 20mm. The measured intersections remain
        # reportable; no omission of unsafe geometry from the audit.
        correction=np.clip(self.offset-clear+.002,0,outward)
        return dict(mat=mat,base=base,normal=normal,inward=inward,outward=outward,
                    clear=clear,correction=correction,skin=p,skin_normals=n)

    def state_depths(self,st,effort):
        part=self.part;shift=st["correction"].copy()
        shapes=np.zeros(part.n);ratios=[]
        for g in part.patches:
            r=g["refs"];path=g["path"];j=g["joints"]
            q=np.einsum("nij,nj->ni",st["mat"][j,:,:3],path)+st["mat"][j,:,3]
            ratio=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()/max(g["rest_length"],1e-9))
            ratios.append(ratio)
            shape=g["shape"].copy();short=np.clip(1-ratio,0,.25)
            axis=norm(q[-1]-q[0]) if len(q)>1 else np.array([0,1,0])
            axial=(st["base"][r]-st["base"][r].mean(0))@axis
            shape*=1+short*.6*np.tanh(axial/.08);shape=np.clip(shape,0,1)
            shape[part.seam[r]]=0
            # Relief is not driven by target volume. Effort moves the belly
            # 6-20mm at large groups; fibre length modifies the location.
            amp=.003+.014*float(effort)+.010*short
            shift[r]=np.maximum(shift[r],np.minimum(st["outward"][r],st["correction"][r]+shape*amp))
            shapes[r]=np.maximum(shapes[r],shape)
        shift=np.minimum(shift,.020)
        outer=st["base"]+st["normal"]*(shift-self.offset)[:,None]
        available=np.maximum(.00015,np.minimum(st["inward"],st["clear"]+shift-self.offset))
        # One shared wall depth across all groups, throughout every pose.
        rim=np.minimum(available,self.depth_seam)
        return dict(shift=shift,outer=outer,available=available,rim=rim,shapes=shapes,ratios=ratios)

    def build_patch(self,g,st,d,scale):
        r=g["refs"];shape=d["shapes"][r];rim=d["rim"][r]
        cap=np.minimum(d["available"][r],g["thickness_cap"])
        depth=np.minimum(cap,rim+shape*np.maximum(0,cap-rim)*scale)
        # Common rim is independent of the group's target or effort scale.
        depth[self.part.seam[r]]=rim[self.part.seam[r]]
        p=np.vstack([d["outer"][r],d["outer"][r]-st["normal"][r]*depth[:,None]])
        v=volume(p,g["tri_local"])
        return p,depth,v

    def solve_states(self,states):
        """Choose a single visible rest share which all accepted poses and
        effort states can retain. Unrepresentable anatomical share is hidden."""
        values=[(st,e,self.state_depths(st,e)) for st,e in states]
        targets=[];caps_by_group=[]
        for g in self.part.patches:
            cap=[self.build_patch(g,st,d,1)[2] for st,e,d in values]
            caps_by_group.append(cap)
            targets.append(max(0.,min(g["target"],.91*min(cap))))
        # Identical rest target per bilateral group: weaker side/pose limits
        # the visible share. This prevents asymmetrical rest muscles.
        n=self.part.n_groups
        for i in range(n):targets[i]=targets[i+n]=min(targets[i],targets[i+n])
        results=[]
        for st,e,d in values:
            points=np.vstack([d["outer"],d["outer"].copy()])
            per=[]
            for i,g in enumerate(self.part.patches):
                tar=targets[i];lo,hi=0.,1.
                for _ in range(18):
                    mid=(lo+hi)*.5
                    if self.build_patch(g,st,d,mid)[2]<tar:lo=mid
                    else:hi=mid
                pp,depth,v=self.build_patch(g,st,d,(lo+hi)*.5)
                r=g["refs"];points[r+self.part.n]=pp[len(r):]
                per.append(dict(id=g["id"],side=g["side"],target_cm3=g["target"]*1e6,
                                visible_target_cm3=tar*1e6,visible_cm3=v*1e6,
                                hidden_cm3=max(0,g["target"]-tar)*1e6,
                                cap_cm3=caps_by_group[i][len(results)]*1e6,
                                max_shift_mm=float(d["shift"][r].max()*1000),
                                thickness_max_mm=float(depth.max()*1000),ratio=d["ratios"][i]))
            # The skin is displaced only at original source nodes represented
            # by the actual solved layer. Derived preview uses exactly one CC.
            relief=np.zeros(len(st["skin"]))
            valid=self.part.base_indices>=0
            relief[valid]=d["shift"][self.part.base_indices[valid]]
            skin=st["skin"]+st["skin_normals"]*relief[:,None]
            results.append(dict(points=points,skin=skin,per=per,d=d,st=st))
        return results


def layer_review_arrays(model,rest,posed):
    """True evaluated baseline and layer skins, each CC exactly once."""
    def subdiv(p):
        points,_,q,_=bc.subdivide(p,np.ones((len(p),1)),model.map.q.tolist())
        return points.astype(np.float32),triangulate(np.asarray(q,int))
    arrays={}
    for prefix,rows in (("rest",rest),("gallop",posed)):
        baseline,t=subdiv(rows[0]["st"]["skin"])
        a,ta=subdiv(rows[1]["skin"]);b,tb=subdiv(rows[2]["skin"])
        if not np.array_equal(t,ta) or not np.array_equal(t,tb):raise ValueError("review topology changed")
        arrays.update({prefix+"_base_points":baseline,prefix+"_effort03_points":a,prefix+"_effort1_points":b,prefix+"_triangles":t})
    return arrays

# KAT-2C frozen unified skin formula (KAS-2). The historic volume/appearance
# solvers above remain for their measured archives; this is the sole runtime
# authoring relief entry point for the new skin-layer solve.
class FrozenBulge:
    """R/K are the actual KAT-2B rest displacement vectors, not a new fit.
    Half-step triangle-neighbor means reproduce the accepted mix_try.py.
    Per-group effort is smoothly blended on the original signed map.
    """
    def __init__(self,rest,tri,R,K,group_fields=None,group_names=None):
        from scipy.sparse import csr_matrix,diags
        self.rest=np.asarray(rest,float);self.tri=np.asarray(tri,int)
        n=len(rest)
        e=np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]);e=np.vstack([e,e[:,::-1]])
        A=csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n));A.data[:]=1.
        self.W=diags(1/np.maximum(1,np.asarray(A.sum(1)).ravel()))@A
        self.R=self.smooth(np.asarray(R,float),10)
        self.K=self.smooth(np.asarray(K,float),6)
        self.leg=np.clip((self.rest[:,1]-.62)/.12,0,1)
        self.group_names=list(group_names or [])
        if group_fields is not None:
            raw=np.maximum(np.asarray(group_fields,float),0.)
            self.group_weight=raw/np.maximum(raw.sum(axis=1,keepdims=True),1e-15)
            self.coverage=np.clip(raw.max(axis=1)/.015,0,1)
            self.coverage=self.coverage*self.coverage*(3-2*self.coverage)
        else:self.group_weight=None

    def smooth(self,x,steps):
        for _ in range(steps):x=.5*x+.5*(self.W@x)
        return x

    def effort_field(self,effort):
        if not isinstance(effort,dict):
            v=np.asarray(effort,float)
            if v.ndim==0:return np.full(len(self.rest),np.clip(float(v),0,1))
            if v.shape!=(len(self.rest),):raise ValueError("effort shape")
            return np.clip(v,0,1)
        if self.group_weight is None:raise ValueError("group effort needs frozen signed map")
        default=float(effort.get("default",.25));values=[]
        for name in self.group_names:values.append(float(effort.get(name,default)))
        left=np.asarray([effort.get("left/"+n,values[i]) for i,n in enumerate(self.group_names)])
        right=np.asarray([effort.get("right/"+n,values[i]) for i,n in enumerate(self.group_names)])
        u=np.where(self.rest[:,0]>=0,self.group_weight@left,self.group_weight@right)
        u=self.coverage*u+(1-self.coverage)*default
        return np.clip(self.smooth(u,5),0,1)

    @staticmethod
    def soft_cap(d,limit=.020,knee=.014):
        """C1 radial saturation: exactly linear to knee, derivative then
        smoothly decreases toward zero. Never a hard plateau or >20mm."""
        r=np.linalg.norm(d,axis=1)
        target=np.where(r<=knee,r,knee+(limit-knee)*np.tanh((r-knee)/(limit-knee)))
        return d*(target/np.maximum(r,1e-15))[:,None]

    def displacement(self,effort):
        e=self.effort_field(effort)
        # Frozen formula: low leg receives R only, independent of effort.
        leg=self.leg
        v=self.R*(leg*(.75+.75*e)+(1-leg))[:,None]+self.K*(leg*e)[:,None]
        return self.soft_cap(v)
