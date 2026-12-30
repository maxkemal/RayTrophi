"""KAS-2 second pass: actual triangulated shell contact.

Ray parity + signed crossing count on the same sheared ray. Exact nearest
triangle uses bounded centroid spheres: candidate k-nearest is only a
starting bound, then any triangle whose bounding sphere can improve it
is evaluated. No distance sampled on a voxel or substituted proxy mesh.
"""
import numpy as np
from scipy.spatial import cKDTree


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


class CrossingSurface:
    def __init__(self,p,t):
        self.p=np.asarray(p,float);self.t=np.asarray(t,int)
        self.lo=self.p.min(0);self.hi=self.p.max(0)
        uv=self.project(self.p);self.origin=uv.min(0)-.00001
        self.pitch=.009 if len(t)>60000 else .018
        xy=(uv[self.t]-self.origin)/self.pitch
        low=np.floor(xy.min(1)).astype(int);high=np.floor(xy.max(1)).astype(int)
        self.stride=int(high[:,1].max()+2)
        self.a=uv[self.t[:,0]];self.b=uv[self.t[:,1]]-self.a;self.c=uv[self.t[:,2]]-self.a
        den=self.b[:,0]*self.c[:,1]-self.b[:,1]*self.c[:,0]
        self.iv=np.divide(1.,den,out=np.zeros_like(den),where=abs(den)>1e-17)
        self.sign=np.sign(den).astype(np.int8)
        self.x=self.p[self.t[:,0],0];self.xb=self.p[self.t[:,1],0]-self.x;self.xc=self.p[self.t[:,2],0]-self.x
        valid=np.flatnonzero(self.iv);extent=high[valid]-low[valid];keys=[];tris=[]
        for u in range(int(extent[:,0].max())+1):
            for v in range(int(extent[:,1].max())+1):
                keep=valid[(extent[:,0]>=u)&(extent[:,1]>=v)]
                keys.append((low[keep,0]+u)*self.stride+low[keep,1]+v);tris.append(keep)
        key=np.concatenate(keys);tid=np.concatenate(tris);o=np.argsort(key);q,at=np.unique(key[o],return_index=True)
        self.bins=dict(zip(q,np.split(tid[o],at[1:])))

    @staticmethod
    def project(p):
        return p[:,1:]-p[:,:1]*[.13719,.07613]

    def winding(self,p):
        p=np.asarray(p,float);res=np.zeros(len(p),np.int16)
        ids=np.flatnonzero(np.all((p>=self.lo)&(p<=self.hi),axis=1))
        if not len(ids):return res
        uv=self.project(p[ids])+[2.11e-10,-1.31e-10]
        ix=np.floor((uv-self.origin)/self.pitch).astype(int)
        key=ix[:,0]*self.stride+ix[:,1];o=np.argsort(key);uniq,at=np.unique(key[o],return_index=True)
        for k,block in zip(uniq,np.split(o,at[1:])):
            tri=self.bins.get(k)
            if tri is None:continue
            for sub in np.array_split(block,max(1,int(np.ceil(len(block)*len(tri)/150000)))):
                ds=uv[sub,None,:]-self.a[tri]
                u=(ds[:,:,0]*self.c[tri,1]-ds[:,:,1]*self.c[tri,0])*self.iv[tri]
                v=(self.b[tri,0]*ds[:,:,1]-self.b[tri,1]*ds[:,:,0])*self.iv[tri]
                x=self.x[tri]+u*self.xb[tri]+v*self.xc[tri]
                hit=(u>=0)&(v>=0)&(u+v<1)&(x>p[ids[sub],0:1])
                res[ids[sub]]=np.sum(hit*self.sign[tri][None],axis=1)
        return res

    def inside(self,p):
        return (self.winding(p)%2)!=0


def closest_triangles(q,xyz):
    """Exact Euclidean projection to each actual triangle: interior plane
    projection or the nearest point of its three boundary segments."""
    a,b,c=xyz.transpose(2,0,1,3);ab=b-a;ac=c-a;ap=q[:,None,:]-a
    aa=np.sum(ab*ab,axis=-1);bb=np.sum(ab*ac,axis=-1);cc=np.sum(ac*ac,axis=-1)
    x=np.sum(ap*ab,axis=-1);y=np.sum(ap*ac,axis=-1);det=aa*cc-bb*bb;safe=np.maximum(det,1e-24)
    u=(cc*x-bb*y)/safe;v=(aa*y-bb*x)/safe
    bary=np.stack([1-u-v,u,v],axis=-1);pt=np.sum(bary[:,:,:,None]*xyz,axis=2)
    d=np.sum((pt-q[:,None,:])**2,axis=-1)
    d=np.where((det>1e-22)&(bary.min(axis=-1)>=0.),d,np.inf)
    for i,j in ((0,1),(1,2),(2,0)):
        v=xyz[:,:,j]-xyz[:,:,i]
        u=np.clip(np.sum((q[:,None,:]-xyz[:,:,i])*v,axis=-1)/np.maximum(np.sum(v*v,axis=-1),1e-24),0,1)
        point=xyz[:,:,i]+u[:,:,None]*v
        dd=np.sum((point-q[:,None,:])**2,axis=-1);take=dd<d
        b=np.zeros_like(bary);b[:,:,i]=1-u;b[:,:,j]=u
        bary=np.where(take[:,:,None],b,bary);d=np.minimum(d,dd)
    return bary,np.sqrt(d)


class ExactNearest:
    def __init__(self,p,t):
        self.xyz=np.asarray(p,float)[t];self.center=self.xyz.mean(1)
        self.normal=unit(np.cross(self.xyz[:,1]-self.xyz[:,0],self.xyz[:,2]-self.xyz[:,0]))
        self.radius=np.linalg.norm(self.xyz-self.center[:,None],axis=2).max(1)
        self.tree=cKDTree(self.center);lv=np.floor(np.log2(np.maximum(self.radius,1e-8))).astype(int)
        self.buckets=[]
        for level in np.unique(lv):
            ii=np.flatnonzero(lv==level)
            self.buckets.append((ii,cKDTree(self.center[ii]),float(self.radius[ii].max())))

    def query(self,p):
        p=np.asarray(p,float)
        if not len(p):return dict(distance=np.empty(0),triangle=np.empty(0,int),bary=np.empty((0,3)),point=np.empty((0,3)),normal=np.empty((0,3)))
        _,ii=self.tree.query(p,k=min(12,len(self.xyz)))
        if ii.ndim==1:ii=ii[:,None]
        b,d=closest_triangles(p,self.xyz[ii]);jj=np.argmin(d,axis=1);kk=np.arange(len(p))
        best=d[kk,jj].copy();idx=ii[kk,jj].copy();bar=b[kk,jj].copy()
        # Triangle lower distance bound is center distance - vertex radius.
        # Radius buckets let us query every triangle that could beat best.
        for ii,tree,rmax in self.buckets:
            near=tree.query_ball_point(p,best+rmax+1e-10)
            lens=np.fromiter(map(len,near),int,len(p));owner=np.repeat(np.arange(len(p)),lens)
            if not len(owner):continue
            cand=ii[np.concatenate(near).astype(int)]
            good=np.linalg.norm(self.center[cand]-p[owner],axis=1)<=best[owner]+self.radius[cand]+1e-10
            owner=owner[good];cand=cand[good]
            for start in range(0,len(cand),50000):
                k=owner[start:start+50000];j=cand[start:start+50000]
                ba,di=closest_triangles(p[k],self.xyz[j,None]);di=di[:,0];ba=ba[:,0]
                o=np.lexsort((di,k));ks=k[o];choose=o[np.r_[True,ks[1:]!=ks[:-1]]]
                take=di[choose]<best[k[choose]];choose=choose[take];i=k[choose]
                best[i]=di[choose];idx[i]=j[choose];bar[i]=ba[choose]
        point=np.sum(self.xyz[idx]*bar[:,:,None],axis=1)
        return dict(distance=best,triangle=idx,bary=bar,point=point,normal=self.normal[idx])


class ContactSurface:
    def __init__(self,p,t):
        self.cross=CrossingSurface(p,t);self.nearest=ExactNearest(p,t)

    def query(self,p):
        w=self.cross.winding(p);ids=np.flatnonzero(w%2)
        nearest=self.nearest.query(p[ids]);nearest.update(winding=w,ids=ids)
        return nearest


def audit(p,support,t,reverse=True):
    """Independent parity/triangle exact distance with orientation conflict
    diagnostic. P99 is among inside vertices only, never the whole mesh."""
    surface=ContactSurface(support,t);a=surface.query(p);ids=a["ids"];d=a["distance"]*1000
    sign=np.sum((p[ids]-a["point"])*a["normal"],axis=1)
    rec=dict(count=int(len(ids)),p99_mm=float(np.percentile(d,99)) if len(d) else 0.,
             max_mm=float(d.max(initial=0)),over2=int((d>2).sum()),
             nearest_outward_conflict=int((sign>0).sum()),
             inside_positive_winding=int((a["winding"][ids]>0).sum()),
             inside_negative_winding=int((a["winding"][ids]<0).sum()),
             even_nonzero_winding=int(np.count_nonzero((a["winding"]!=0)&(a["winding"]%2==0))))
    if reverse:
        skin=ContactSurface(p,t);w=skin.cross.winding(support);idx=np.flatnonzero(w%2==0)
        d=skin.nearest.query(support[idx])["distance"]*1000
        rec["reverse_outside_count"]=int(len(idx))
        rec["reverse_outside_p99_mm"]=float(np.percentile(d,99)) if len(d) else 0.
        rec["reverse_outside_max_mm"]=float(d.max(initial=0))
        rec["reverse_outside_over2"]=int((d>2).sum())
        rec["reverse_nonunit_winding_count"]=int((w!=1).sum())
    return rec
