"""AĞ-1: opt-in horse game topology. The legacy body and its generator stay intact.

Generate a closed quad game mesh, or apply the existing Catmull-Clark routine
to obtain a dense mesh. No alternative skinning algorithm or dynamic solve.
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.optimize import minimize
import body_cage as bc
import rig_motion as rm

def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)

def quad_edges(q):
    return np.unique(np.sort(np.stack((q,np.roll(q,-1,axis=1)),axis=-1),axis=2).reshape(-1,2),axis=0,return_inverse=True)

def split_bands(p,q,w,groups,config):
    """A closed chain of opposite quad edges is split with one shared new
    vertex per edge. Never terminate a ring against an unsplit neighbour."""
    e,ix=quad_edges(q);ix=ix.reshape(-1,4)
    _,grp=connected_components(coo_matrix((np.ones(len(q)*2),(ix[:,:2].ravel(),ix[:,2:].ravel())),shape=(len(e),len(e))),directed=False)
    mid=p[e].mean(1);records=[]
    for g in np.unique(grp):
        ids=np.flatnonzero(grp==g)
        if len(ids)!=config['limb_circumference']:continue
        o=mid[ids].mean(0);size=np.ptp(mid[ids],axis=0)
        if abs(o[0])<.08 or size[0]>.28:continue
        records.append((int(g),o,ids))
    newp=list(p);neww=list(w);cuts={};runs={}
    for band in config['bands']:
        for side in (-1,1):
            target=np.asarray(band['center_m'])*[side,1,1]
            g,o,ids=min((row for row in records if row[1][0]*side>0),key=lambda r:np.linalg.norm(r[1]-target))
            if g in runs:raise ValueError('duplicate strip '+band['name'])
            runs[g]=(band['name'],side)
            for edge in ids:
                a,b=e[edge];front=(mid[edge,2]-o[2])/max(np.ptp(mid[ids,2])*.5,.001)
                # Alternate spacing across flexion: two sides of the knee do
                # not inherit the same ring pitch. All new points lie on their
                # original edges and carry exactly those interpolated weights.
                ts=np.asarray(band['fractions'])+.065*np.clip(front,-1,1)*band['fold_sign']
                if p[a,1]>p[b,1]:ts=1-ts[::-1]
                add=[]
                for t in ts:
                    add.append(len(newp));newp.append(p[a]*(1-t)+p[b]*t);neww.append(w[a]*(1-t)+w[b]*t)
                cuts[edge]=(a,b,add)
    out=[];out_groups=[]
    def strip(a,b,i):
        lo,hi,nodes=cuts[i]
        return [a]+(nodes if a==lo else nodes[::-1])+[b]
    for face,edges,group in zip(q,ix,groups):
        hit=[i for i,j in enumerate(edges) if j in cuts]
        if not hit:out.append(face.tolist());out_groups.append(group);continue
        if len(hit)!=2 or (hit[0]+2)%4!=hit[1]:raise ValueError('overlapping or incomplete strip')
        j=hit[0];a,b,c,d=np.roll(face,-j);i0=edges[j];i2=edges[(j+2)%4]
        l=strip(a,b,i0);r=strip(d,c,i2)
        for k in range(len(l)-1):out.append([l[k],l[k+1],r[k+1],r[k]]);out_groups.append(group)
    return np.array(newp),np.asarray(out),np.asarray(neww),np.asarray(out_groups),len(runs)

def crease_flow(p,q,rig,cfg):
    """Place longitudinal edges along crease and muscle-direction guides.
    Work on the actual edge graph. The shortest path favours edges parallel
    to the guide and the small tangential update does not inflate the skin."""
    edges,_=quad_edges(q);difference=p[edges[:,1]]-p[edges[:,0]]
    length=np.linalg.norm(difference,axis=1);direction=unit(difference);mid=p[edges].mean(1)
    tree=cKDTree(p);sums=np.zeros_like(p);mass=np.zeros(len(p))
    surface=json.loads((rm.ASSETS/'anatomy/horse_surface.json').read_text(encoding='utf8'))
    patches={v['id']:v for v in surface['patches']}
    guides=[(x['name'],np.asarray(x['path_m'],float)) for x in cfg['crease_guides']]
    for key in cfg['muscle_directions']:
        patch=patches[key];ctrl=[]
        for ctl in [patch['origin'],*patch.get('via',[]),patch['insertion']]:
            name=ctl['joint'].replace('{side}','left')
            ctrl.append(rig.rest[name]+np.asarray(ctl['local_mm'])*.001)
        ctr=np.array(ctrl);pts=[]
        for a,b in zip(ctr,ctr[1:]):
            v=unit(b-a);side=unit(np.cross([1.,0.,0.],v))
            for t in np.linspace(0,1,8,endpoint=False):pts.append(a+(b-a)*t+side*patch['width_mm']*.0005)
        pts.append(ctr[-1]+side*patch['width_mm']*.0005);guides.append((key,np.asarray(pts)))
    stats={}
    for name,line in guides:
        for side in (-1,1):
            line0=line*np.array([side,1,1]);lt=cKDTree(line0);gap,near=lt.query(mid)
            targets=unit(np.gradient(line0,axis=0))[near];align=abs((targets*direction).sum(1))
            cost=length*(1+2.0*(1-align)+3*np.minimum(gap/.05,8))
            a,b=tree.query(line0[[0,-1]])[1]
            graph=coo_matrix((cost,(edges[:,0],edges[:,1])),shape=(len(p),len(p))).tocsr()
            _,prev=dijkstra(graph,directed=False,indices=a,return_predecessors=True)
            path=[b]
            while path[-1]!=a:
                i=prev[path[-1]]
                if i<0:raise ValueError('disconnected guide')
                path.append(i)
            ids=np.asarray(path[::-1]);stats.setdefault(name,[]).append(len(ids))
            if len(ids)<3:continue
            # Geodesic smoothing follows the actual guide, not arbitrary
            # nearest muscle IDs. The closest source point supplies direction.
            old=p[ids];n=bc.normals(p,q)[ids]
            src=line0[lt.query(old)[1]]
            smooth=.5*(old[:-2]+old[2:])-old[1:-1]
            d=.35*(src[1:-1]-old[1:-1])+.45*smooth
            d-=n[1:-1]*(d*n[1:-1]).sum(1,keepdims=True)
            cap=cfg['guide_slide_mm']*.001;d*=np.minimum(1,cap/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12))
            sums[ids[1:-1]]+=d;mass[ids[1:-1]]+=1
    disp=sums/np.maximum(mass[:,None],1)
    # Local diffusion distributes the turn to adjacent rows, avoiding a kink
    # in the next row. No bone weights are smoothed.
    nbr=np.zeros_like(p);deg=np.zeros(len(p))
    for a,b in ((edges[:,0],edges[:,1]),(edges[:,1],edges[:,0])):
        np.add.at(nbr,a,disp[b]);np.add.at(deg,a,1)
    return p+disp+.25*nbr/np.maximum(deg,1)[:,None],stats

def relax_angles(p,q,rig,cfg):
    """Bounded tangential gradient of bad rest corner angles; do not dissolve
    an eyelid, crease or joint to satisfy a score. Source normals are frozen."""
    orig=p.copy();normal=bc.normals(orig,q);e,_=quad_edges(q);val=np.bincount(e.ravel(),minlength=len(p))
    # Slide exceptional vertices + their nearby parameter lines away from
    # the actual inner-bend stripe, not entire broad anatomical regions.
    mirrored=orig.copy();mirrored[:,0]=abs(mirrored[:,0]);tree=cKDTree(p)
    for data in cfg['pole_exclusion']:
        for s in (-1,1):
            c=np.array(data['center_m'])*[s,1,1];rad=data['radius_m']
            for v in np.flatnonzero((val!=4)&(np.linalg.norm(orig-c,axis=1)<rad)):
                d=orig[v]-c;d-=normal[v]*(normal[v]@d)
                d=unit(d)*min(.012,rad-np.linalg.norm(orig[v]-c))
                near=tree.query_ball_point(orig[v],.08);ds=np.linalg.norm(orig[near]-orig[v],axis=1)
                dd=(1-np.minimum(1,ds/.08)**2)**2
                movement=dd[:,None]*d
                p[near]+=movement-normal[near]*(movement*normal[near]).sum(1,keepdims=True)
    # Analytic unsigned-angle gradient, with the signed corner orientation
    # to drive a concave rest corner out of its folded configuration.
    for _ in range(cfg['quality_iterations']):
        a=p[q];u=np.roll(a,1,axis=1)-a;v=np.roll(a,-1,axis=1)-a
        lu=np.maximum(np.linalg.norm(u,axis=2),1e-10);lv=np.maximum(np.linalg.norm(v,axis=2),1e-10)
        U=u/lu[:,:,None];V=v/lv[:,:,None];cos=(U*V).sum(2).clip(-1,1);ang=np.arccos(cos)
        bad=ang<np.radians(cfg['angle_target_deg'])
        if not bad.any():break
        f,k=np.nonzero(bad);vert=q[f,k];a1=q[f,(k-1)%4];a2=q[f,(k+1)%4]
        co=cos[f,k,None];sin=np.maximum(.04,np.sqrt(1-co*co))
        da=(co*U[f,k]-V[f,k])/(sin*lu[f,k,None]);db=(co*V[f,k]-U[f,k])/(sin*lv[f,k,None]);dc=-da-db
        gap=np.radians(cfg['angle_target_deg'])-ang[f,k];g=gap/np.maximum((da*da+db*db+dc*dc).sum(1),1e-9)
        total=np.zeros_like(p);num=np.zeros(len(p))
        for i,der in ((vert,dc),(a1,da),(a2,db)):
            np.add.at(total,i,der*g[:,None]);np.add.at(num,i,1)
        delta=.68*total/np.maximum(num,1)[:,None]
        delta-=.78*normal*(normal*delta).sum(1,keepdims=True)
        proposed=p+delta-orig
        proposed*=np.minimum(1,cfg['quality_slide_mm']*.001/np.maximum(np.linalg.norm(proposed,axis=1,keepdims=True),1e-12))
        p=orig+proposed
    return p

def reference_chart(p,base_mesh,q,base,rig,cfg):
    """Slide the socket parameter lines out of the fold; rebind to the same
    rest sheet geometrically. Eye/lip seams are protected from pole transport."""
    orig=base_mesh['points'];faces=np.asarray(base_mesh['faces'])
    tri=np.vstack((faces[:,[0,1,2]],faces[:,[0,2,3]]))
    tr=orig[tri];tree=cKDTree(tr.mean(1));old_n=bc.normals(base,q)
    e,_=quad_edges(q);val=np.bincount(e.ravel(),minlength=len(p))
    p=p.copy()
    # Nearest safe surface landmark, using a surface graph, not a jump across
    # two touching sides of a limb. Pull the surrounding rows with the pole.
    safe=np.ones(len(p),bool)
    for rec in cfg['socket_regions']:
        c=np.array(rig.rest[rec['joint']]);r=np.array(rec['radius_m'])
        m=base.copy();m[:,0]=abs(m[:,0])
        safe &= np.linalg.norm((m-c)/r,axis=1)>1.04
    el=np.linalg.norm(base[e[:,1]]-base[e[:,0]],axis=1)
    graph=coo_matrix((el,(e[:,0],e[:,1])),shape=(len(p),len(p))).tocsr()
    dd,prev,src=dijkstra(graph,directed=False,indices=np.flatnonzero(safe),min_only=True,return_predecessors=True)
    pole_ids=np.flatnonzero((val!=4)&~safe&(base[:,1]>.78)&(base[:,1]<1.4))
    total=np.zeros_like(p);mag=np.zeros(len(p))
    for i in pole_ids:
        if src[i]<0:continue
        d=base[src[i]]-base[i];d-=old_n[i]*(d@old_n[i])
        d*=min(1,cfg['pole_slide_mm']*.001/max(np.linalg.norm(d),1e-12))
        # Distance follows the skin, avoiding transfer between adjacent legs.
        r=.16;dist=dijkstra(graph,directed=False,indices=i,limit=r)
        support=dist<r;t=dist[support]/r;fac=(1-t*t)**2
        total[support]+=fac[:,None]*d;mag[support]+=fac
    total/=np.maximum(1,mag)[:,None];p+=total-old_n*(total*old_n).sum(1,keepdims=True)
    # Small trust region: no jumping across the eyelid, mouth or nostril.
    drift=p-base;limit=np.where(base[:,2]>1.,.008,.026)
    p=base+drift*np.minimum(1,limit/np.maximum(np.linalg.norm(drift,axis=1),1e-12))[:,None]
    active=np.flatnonzero(np.linalg.norm(p-base,axis=1)>1e-8)
    idx=np.zeros((len(p),3),int);bary=np.zeros((len(p),3))
    for ids in np.array_split(active,max(1,int(np.ceil(len(active)/1024)))):
        if not len(ids):continue
        x=p[ids];cand=tree.query(x,k=24)[1];t=tr[cand];a,b,c=t[:,:,0],t[:,:,1],t[:,:,2]
        n=unit(np.cross(b-a,c-a));rel=x[:,None,:]-a;sd=(rel*n).sum(2)
        surf=x[:,None,:]-n*sd[:,:,None]
        # Barycentric of plane projection; nearest edge used outside triangle.
        ab=b-a;ac=c-a;v=surf-a
        dot=lambda x,y:(x*y).sum(2)
        aa=dot(ab,ab);bb=dot(ab,ac);cc=dot(ac,ac);av=dot(ab,v);cv=dot(ac,v)
        div=aa*cc-bb*bb
        u=(cc*av-bb*cv)/np.maximum(div,1e-25);v=(aa*cv-bb*av)/np.maximum(div,1e-25)
        bw=np.stack((1-u-v,u,v),axis=2)
        dist=np.where((bw.min(2)>=0)&(div>1e-24),sd*sd,np.inf)
        for j,k in ((0,1),(1,2),(2,0)):
            edge=t[:,:,k]-t[:,:,j];rel=x[:,None]-t[:,:,j];h=np.clip(dot(rel,edge)/np.maximum(dot(edge,edge),1e-20),0,1)
            dif=rel-edge*h[:,:,None];d=dot(dif,dif);best=d<dist;dist=np.minimum(dist,d)
            edgew=np.zeros_like(bw);edgew[:,:,j]=1-h;edgew[:,:,k]=h
            bw=np.where(best[:,:,None],edgew,bw)
        # Prefer the same-facing surface near overlaps.
        score=dist+.000025*np.maximum(0,.35-(n*old_n[ids,None]).sum(2))**2
        j=np.argmin(score,axis=1);I=np.arange(len(ids));src_ids=tri[cand[I,j]];co=bw[I,j]
        surf=np.einsum('ni,nij->nj',co,orig[src_ids]);off=x-surf
        # Preserve at most 1 mm of shape correction off the original surface.
        p[ids]=surf+off*np.minimum(1,.001/np.maximum(np.linalg.norm(off,axis=1),1e-12))[:,None]
        idx[ids]=src_ids;bary[ids]=co
    return p,active,idx,bary


def fit_hinge_weights(p,q,w,rig,cfg):
    """Offline bounded 1-DOF refit per already blended limb vertex. Fit edge
    differentials to proper local rotations on independent synthetic hinges.
    Existing bones, four influences and runtime linear skinning are unchanged."""
    base=w.copy();e,_=quad_edges(q);a,b=e.T
    order=np.argsort(w,axis=1);aa=order[:,-1];bb=order[:,-2];I=np.arange(len(p))
    active=(w[I,bb]>.015)&(p[:,1]<1.48)&(p[:,2]<.82)&(p[:,2]>-.83)
    use=active[a]|active[b];a,b=a[use],b[use]
    edge=p[b]-p[a];length=np.linalg.norm(edge,axis=1).clip(.004,.25)
    # Area weights avoid over-representing narrow split strips.
    gain=1/length
    W=csr_matrix(w);diag=np.full(len(p),cfg['fit_prior']);off=np.zeros(len(a));rhs=np.zeros(len(p))
    samples=[('hind.upper',v) for v in (-45,48)]+[('front.upper',v) for v in (-48,40)]
    samples += [(j,v) for j in ('hind.lower','front.lower','hind.wrist','front.wrist') for v in (-75,85)]
    for joint,angle in samples:
        local={s+'_'+joint:rm.pitch(angle) for s in ('left','right')}
        pos,world=rig.fk(local,np.zeros(3))
        M=np.array([np.c_[world[j],pos[j]-world[j]@rig.rest[j]] for j in rig.names])
        B=(W@M.reshape(len(M),12)).reshape(-1,3,4)
        warped=np.einsum('nij,nj->ni',B[:,:,:3],p)+B[:,:,3]
        A=M[aa]-M[bb];J=(np.einsum('nij,nj->ni',A[:,:,:3],p)+A[:,:,3])*active[:,None]
        mid=.5*(B[a,:,:3]+B[b,:,:3]);u,_,vt=np.linalg.svd(mid)
        u[:,:,-1]*=np.linalg.det(u@vt)[:,None];rotation=u@vt
        desired=np.einsum('nij,nj->ni',rotation,edge);residual=warped[b]-warped[a]-desired
        ja,jb=J[a],J[b]
        np.add.at(diag,a,gain*(ja*ja).sum(1));np.add.at(diag,b,gain*(jb*jb).sum(1))
        off-=gain*(ja*jb).sum(1)
        np.add.at(rhs,a,gain*(ja*residual).sum(1));np.add.at(rhs,b,-gain*(jb*residual).sum(1))
    H=coo_matrix((np.r_[off,off],(np.r_[a,b],np.r_[b,a])),shape=(len(p),len(p))).tocsr()+diags(diag)
    ids=np.flatnonzero(active);H=H[ids][:,ids];rhs=rhs[ids]
    cap=cfg['weight_transfer_limit']
    bounds=list(zip(-np.minimum(cap,w[ids,aa[ids]]),np.minimum(cap,w[ids,bb[ids]])))
    def obj(x):
        hx=H@x
        return .5*x@hx-rhs@x,hx-rhs
    result=minimize(obj,np.zeros(len(ids)),jac=True,bounds=bounds,method='L-BFGS-B',options={'maxiter':90,'ftol':1e-10,'gtol':1e-7})
    base[ids,aa[ids]]+=result.x;base[ids,bb[ids]]-=result.x
    return base


def mirror_project(p,base):
    reflected=base*[-1,1,1];dist,index=cKDTree(base).query(reflected)
    if dist.max()>1e-7:raise ValueError('asymmetric reference topology')
    return .5*(p+p[index]*[-1,1,1])


def attachment_regions(p,q,cfg):
    """Freeze the two sewn attachment neighborhoods on AĞ-1. Distance
    follows shared skin edges, not a sphere reaching across touching folds."""
    e,inv=quad_edges(q);a,b=e.T
    ep=np.argsort(inv.ravel()).reshape(-1,2)//4
    length=np.maximum(np.linalg.norm(p[a]-p[b],axis=1),1.e-8)
    graph=coo_matrix((length,(a,b)),shape=(len(p),len(p))).tocsr()
    c=p[e].mean(1);xyz=c.copy();xyz[:,0]=np.abs(xyz[:,0])
    face=unit(np.cross(p[q[:,2]]-p[q[:,0]],p[q[:,3]]-p[q[:,1]]))
    angle=np.degrees(np.arccos(np.clip(np.sum(face[ep[:,0]]*face[ep[:,1]],axis=1),-1,1)))
    out={}
    for key,d in cfg['regions'].items():
        lower=np.asarray(d['seed_min_m']);upper=np.asarray(d['seed_max_m'])
        in_box=np.all((xyz>=lower)&(xyz<=upper),axis=1)
        seed_edges=np.flatnonzero(in_box&(angle>d['seed_angle_deg']))
        if not len(seed_edges):raise ValueError('no attachment seam: '+key)
        seeds=np.unique(e[seed_edges]);distance=dijkstra(graph,directed=False,indices=seeds,min_only=True,limit=cfg['radius_m'])
        movable=(distance<cfg['radius_m'])
        # Explicit guard: a hip fix does not reach the rear/tail attachment,
        # and a shoulder fix never reaches the neck or head.
        movable &= (p[:,2]>=d['z_min_m'])&(p[:,2]<=d['z_max_m'])
        # Measure frozen source indices (same quad graph for the new mesh).
        both=np.all(movable[e],axis=1)
        external=both&(xyz[:,0]>=d['external_x_m'])
        out[key]=dict(seed_edges=seed_edges,distance=distance,movable=movable,edges=both,external=external)
    return out,e,ep


def _attachment_volume(p,q):
    t=np.vstack((q[:,[0,1,2]],q[:,[0,2,3]]));a,b,c=(p[t[:,i]] for i in range(3))
    return np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6


def _attachment_weights(w,p,rig,mi):
    """The old socket fit left asymmetric influences on the welded midline.
    Preserve the regular vertices' original weights and enforce symmetry only
    on a mismatching pair, never separate a bilateral influence at the seam."""
    perm=np.array([rig.names.index(k.replace('left_','right_',1) if k.startswith('left_') else
                                  k.replace('right_','left_',1) if k.startswith('right_') else k) for k in rig.names])
    out=w.copy();left=np.flatnonzero(p[:,0]>1.e-9);right=mi[left]
    bad=np.max(np.abs(w[left]-w[right][:,perm]),axis=1)>1.e-12
    left,right=left[bad],right[bad]
    if len(left):
        row=.5*(w[left]+w[right][:,perm]);order=np.argsort(row,axis=1)
        np.put_along_axis(row,order[:,:-4],0,axis=1);row/=row.sum(1,keepdims=True)
        out[left]=row;out[right]=row[:,perm]
    for k in np.flatnonzero(mi==np.arange(len(p))):
        if np.max(np.abs(w[k]-w[k,perm]))<=1.e-12:continue
        row=.5*(w[k]+w[k,perm]);parts=[np.array([i]) if i==j else np.array([i,j]) for i,j in enumerate(perm) if i<=j]
        parts.sort(key=lambda ij:-row[ij].sum());take=[];budget=4
        for ij in parts:
            if len(ij)<=budget and row[ij].sum()>0:take.extend(ij);budget-=len(ij)
        out[k]=0;out[k,take]=row[take]/row[take].sum()
    return out


def smooth_attachments(p,q,w,rig,cfg):
    """Thin-plate interpolation only in the two intrinsic 6 cm socket
    neighborhoods. Fixed outside vertices participate in the boundary stencil."""
    from scipy.sparse import eye
    from scipy.sparse.linalg import spsolve
    old=p.copy();q=np.asarray(q)
    regions,e,ep=attachment_regions(old,q,cfg)
    a,b=e.T;mi=cKDTree(old).query(old*[-1,1,1])[1]
    if not np.array_equal(mi[mi],np.arange(len(p))):raise ValueError('mirror mapping')
    graph=coo_matrix((np.ones(2*len(e)),(np.r_[a,b],np.r_[b,a])),shape=(len(p),len(p))).tocsr()
    degree=np.asarray(graph.sum(1)).ravel()
    L=eye(len(p),format='csr')-diags(1/np.maximum(degree,1))@graph
    H=(L.T@L).tocsr()
    out=old.copy()
    support=np.zeros(len(p),bool)
    fade=np.zeros(len(p))
    for key,r in regions.items():
        mov=r['movable'];ids=np.flatnonzero(mov);support|=mov
        x=np.clip(r['distance'][ids]/cfg['radius_m'],0,1)
        # Strongly anchored collar at the boundary, freer seam core.
        weight=cfg['anchor']+cfg['collar_anchor']*x**4/np.maximum((1-x)**2,.01)
        target=H[ids]@old
        delta=spsolve(H[ids][:,ids]+diags(weight),-target)
        out[ids]=old[ids]+delta
        fade[ids]=np.maximum(fade[ids],(1-x*x)**2)
    d=out-old;cap=cfg['max_move_mm']*.001
    d*=np.minimum(1,cap/np.maximum(np.linalg.norm(d,axis=1),1.e-12))[:,None]
    d=.5*(d+d[mi]*[-1,1,1]);out=old+d
    # Conserves whole-body signed volume without touching unaffected regions.
    refvol=_attachment_volume(old,q)
    tri=np.vstack((q[:,[0,1,2]],q[:,[0,2,3]]))
    for _ in range(4):
        diff=refvol-_attachment_volume(out,q)
        z=out[tri];area=np.linalg.norm(np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]),axis=1)
        mass=np.zeros(len(p))
        for j in range(3):np.add.at(mass,tri[:,j],area/6)
        corr=np.clip(diff/max(mass@fade,1.e-10),-.0008,.0008)
        d=out-old+corr*fade[:,None]*bc.normals(out,q)
        d[~support]=0;d*=np.minimum(1,cap/np.maximum(np.linalg.norm(d,axis=1),1.e-12))[:,None]
        out=old+.5*(d+d[mi]*[-1,1,1])
    w=_attachment_weights(w,old,rig,mi)
    return out,w,{'regions':{k:int(r['movable'].sum()) for k,r in regions.items()},
                  'volume_before_l':refvol*1000,'volume_after_l':_attachment_volume(out,q)*1000}


def make(rig,body,reference=None,dense=False,legacy=False):
    if body.get('id')!='horse':raise ValueError('AĞ-1 is an opt-in horse prototype only')
    cfg=json.loads((rm.ASSETS/'bodies/horse_topology.json').read_text(encoding='utf8'))
    ref=reference if reference is not None else bc.make(rig,body)
    p,q,w,g,n=split_bands(ref['points'],np.asarray(ref['faces']),ref['weights'],ref['groups'],cfg)
    base=p.copy();p,paths=crease_flow(p,q,rig,cfg);p=relax_angles(p,q,rig,cfg)
    p,active,si,sb=reference_chart(p,ref,q,base,rig,cfg)
    if len(active):
        w[active]=np.einsum('vi,vib->vb',sb[active],ref['weights'][si[active]])
        order=np.argsort(w,axis=1);np.put_along_axis(w,order[:,:-4],0,axis=1);w/=w.sum(1,keepdims=True)
    p=mirror_project(p,base);w=fit_hinge_weights(p,q,w,rig,cfg)
    # Exact reflection also for four-bone weights after projection & refit.
    mi=cKDTree(base).query(base*[-1,1,1])[1]
    blend_ids=[rig.names.index(n.replace('left_','right_',1) if n.startswith('left_') else
                               n.replace('right_','left_',1) if n.startswith('right_') else n) for n in rig.names]
    left=np.flatnonzero(base[:,0]>1e-8);w[mi[left]]=w[left][:,blend_ids]
    surface_stats={}
    if not legacy:
        p,w,surface_stats=smooth_attachments(p,q,w,rig,cfg['attachment_smoothing'])
    if dense:
        p,w,faces,_=bc.subdivide(p,w,q.tolist());g=np.repeat(g,4);q=np.array(faces)
    return dict(points=p,faces=q,weights=w,groups=g,guide_paths=paths,split_bands=n,surface_stats=surface_stats)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path);ap.add_argument('--dense',action='store_true')
    ap.add_argument('--ag1',action='store_true',help='reproduce the pinned AĞ-1 map before local attachment rounding')
    args=ap.parse_args()
    rig=rm.Rig(json.loads((rm.ASSETS/'rigs/horse.json').read_text()))
    mesh=make(rig,json.loads((rm.ASSETS/'bodies/horse.json').read_text()),dense=args.dense,legacy=args.ag1)
    bc.write_obj(args.out,mesh['points'],mesh['faces'])
    print(len(mesh['points']),'vertices;',len(mesh['faces']),'quads;',mesh['split_bands'],'new strips')

