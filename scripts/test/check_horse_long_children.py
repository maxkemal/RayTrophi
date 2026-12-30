"""Reference expansion of the native area/nearest-three child root and clump lanes.
Uses the engine's PCG seed convention for every new long child, not pixel estimates.
Run on a directory emitted by check_horse_long_groom.py."""
import json,struct,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
d=Path(sys.argv[1]);ts=np.fromfile(d/'surface.f32',dtype='<f4',offset=4).reshape(-1,6,3);stats={}
dtype=np.dtype([('slot','<u4'),('u','<f4'),('v','<f4'),('seed','<f4'),('r0','<f4'),('r1','<f4'),('len','<f4'),('layer','<f4'),('single','<u4'),('p','<f4',(16,3))])
for k,name in enumerate(('Sin1Mane','Sin1Forelock','Sin1Tail')):
    blob=(d/('guides'+str(k)+'.raw')).read_bytes();N,=struct.unpack_from('<I',blob);sub=np.frombuffer(blob,'<u4',N,4);gg=np.frombuffer(blob,dtype=dtype,offset=4+N*4);cfg=json.loads((d/(name+'.json')).read_bytes())['params']
    f=ts[sub,:3];ar=.5*np.linalg.norm(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]),axis=1);cdf=np.cumsum(ar.astype(float));cdf=(cdf/cdf[-1]).astype(np.float32)
    K=cfg['interpolatedPerGuide'];gi=np.repeat(np.arange(len(gg),dtype=np.uint32),K);ci=np.tile(np.arange(K,dtype=np.uint32),len(gg));state=np.uint32(54321+len(name))+gi*np.uint32(2654435761)+(ci+np.uint32(1))*np.uint32(2246822519);state=state*np.uint32(747796405)+np.uint32(2891336453)
    def draw(st):
        st=st*np.uint32(747796405)+np.uint32(2891336453);u=((st>>((st>>np.uint32(28))+np.uint32(4)))^st)*np.uint32(277803737);return st,(((u>>np.uint32(22))^u)>>np.uint32(8)).astype(np.float32)/np.float32(16777216)
    state,selector=draw(state);state,u=draw(state);state,v=draw(state);flip=u+v>1;u[flip]=1-u[flip];v[flip]=1-v[flip];ix=np.searchsorted(cdf,selector,side='right').clip(0,N-1);face=f[ix];root=face[:,0]*(1-u-v)[:,None]+face[:,1]*u[:,None]+face[:,2]*v[:,None]
    err=np.linalg.norm(root-(face.astype(float)*np.c_[1.-u.astype(float)-v,u,v][:,:,None]).sum(1),axis=1)
    G=gg['p'][:,0];ds,ids=cKDTree(G).query(root,k=3);wt=1/np.maximum(ds*ds,1.e-8);wt/=wt.sum(1)[:,None];cent=np.sum(G[ids]*wt[:,:,None],1)
    pull=np.minimum(np.linalg.norm(cent-root,axis=1),cfg['childRadius'])*cfg['clumpiness'];sep=cKDTree(root).query(root,k=2)[0][:,1]
    assert len(np.unique(root,axis=0))==len(root) and max(err)*1000<.3 and np.all(pull<=cfg['childRadius']*cfg['clumpiness']+1e-10)
    stats[name]=dict(children=len(root),distinct=len(np.unique(root,axis=0)),closest_neighbor_median_mm=float(np.median(sep)*1000),max_barycentric_root_error_mm=float(max(err)*1000),clump_shift_root_mm=0.,clump_tip_mm_p50_p95_max=np.quantile(pull*1000,[.50,.95,1]).tolist())
    if k==0:
        stats[name]['child_root_strip_width_mm']=float(np.ptp(root[:,0])*1000);assert np.ptp(root[:,0])<=.04001
(d/'child_style.json').write_text(json.dumps(stats,indent=2),'utf8');print(json.dumps(stats,indent=2))
