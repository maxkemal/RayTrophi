#!/usr/bin/env python3
"""LSS surface containment, half-open ownership and candidate-box diagnostic."""
import numpy as np
rng=np.random.default_rng(5718)
n=300_000
def unit(v):return v/np.linalg.norm(v,axis=1,keepdims=True)
p0=(rng.uniform(-5,5,(n,3))).astype(np.float32)
axis=unit(rng.normal(size=(n,3)))
length=np.exp(rng.uniform(np.log(.001),np.log(.1),n))
p1=(p0+axis*length[:,None]).astype(np.float32)
r0=np.exp(rng.uniform(np.log(1e-5),np.log(4e-4),n)).astype(np.float32)
r1=(r0*rng.uniform(.1,1,n)).astype(np.float32)
# Reference analytic LSS axis from the actual float32 endpoint representation.
a=p0.astype(np.float64);b=p1.astype(np.float64);axis=unit(b-a)
mid=(p0+p1)*np.float32(.5);rm=(r0+r1)*np.float32(.5)
pad=(np.maximum(abs(p0),abs(p1))+np.maximum(r0,r1)[:,None])*np.float32(9.536743164e-7)+np.float32(2e-7)+np.linalg.norm(p1-p0,axis=1)[:,None]*np.float32(.001)
outerLo=np.minimum(p0-r0[:,None],p1-r1[:,None]);outerHi=np.maximum(p0+r0[:,None],p1+r1[:,None])
def bounds(p,q,r,s):
    return np.maximum(outerLo,np.minimum(p-r[:,None],q-s[:,None])-pad),np.minimum(outerHi,np.maximum(p+r[:,None],q+s[:,None])+pad)
lo0,hi0=bounds(p0,mid,r0,rm);lo1,hi1=bounds(mid,p1,rm,r1)
base_normal=unit(np.cross(axis,rng.normal(size=(n,3))))
for case in ("body","mid","cap0","cap1"):
    u=rng.uniform(0,1,n) if case=="body" else np.full(n,.5 if case=="mid" else 0 if case=="cap0" else 1)
    rad=(r0*(1-u)+r1*u)
    normal=base_normal
    if case.startswith("cap"):
        z=rng.uniform(0,1,n)*(1 if case=="cap1" else -1)
        normal=normal*np.sqrt(1-z*z)[:,None]+axis*z[:,None]
    point=a+(b-a)*u[:,None]+normal*rad[:,None]
    # Owner follows actual projected hit coordinate (not the shading u).
    proj=np.sum((point-a)*axis,axis=1);owner=proj>=np.linalg.norm(b-a,axis=1)*.5
    lo=np.where(owner[:,None],lo1,lo0);hi=np.where(owner[:,None],hi1,hi0)
    original_contains=np.all((point>=outerLo)&(point<=outerHi),axis=1)
    owned_contains=np.all((point>=lo)&(point<=hi),axis=1)
    assert np.all(owned_contains[original_contains]),case
    assert np.all(lo>=outerLo) and np.all(hi<=outerHi)
    print(case,n,"owned bounds PASS; unique owner by < / >= half")
# Surface area proxy for isotropic rays, NOT a measured GPU traversal count.
def area(lo,hi):
    x,y,z=(hi-lo).T;return 2*(x*y+x*z+y*z)
baseLo=np.minimum(p0-r0[:,None],p1-r1[:,None]);baseHi=np.maximum(p0+r0[:,None],p1+r1[:,None])
ratio=(area(lo0,hi0)+area(lo1,hi1))/area(baseLo,baseHi)
print("micro combined box surface / original: median",float(np.median(ratio)),"p95",float(np.percentile(ratio,95)))
assert np.median(ratio)<.7
