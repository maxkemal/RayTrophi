#!/usr/bin/env python3
# Independent geometry proof: compare rounded tapered LSS with two orthogonal
# triangle strips in a local segment frame. No SDK implementation copied.
import numpy as np
rng=np.random.default_rng(82025);n=600000
length=np.exp(rng.uniform(np.log(.004),np.log(.08),n))
r0=np.exp(rng.uniform(np.log(1e-5),np.log(2e-4),n));r1=r0*rng.uniform(.08,1,n)
axis=np.zeros((n,3));axis[:,2]=1
def unit(v):return v/np.linalg.norm(v,axis=1,keepdims=True)
# Aim towards body/cap neighbourhood; random transverse/axial directions.
target=np.column_stack([rng.uniform(-1.8,1.8,n)*r0,rng.uniform(-1.8,1.8,n)*r0,rng.uniform(-.015,1.015,n)*length])
D=unit(rng.normal(size=(n,3)));D[:n//10]=unit(np.column_stack([rng.normal(0,.02,n//10),rng.normal(0,.02,n//10),rng.choice([-1,1],n//10)]))
O=target-D*(length*rng.uniform(.05,2,n))[:,None]
tmin=1e-7;tmax=length*4
ox,oy,oz=O.T;dx,dy,dz=D.T;sl=(r1-r0)/length;m=r0+sl*oz
A=dx*dx+dy*dy-(sl*dz)**2;B=2*(ox*dx+oy*dy-m*sl*dz);C=ox*ox+oy*oy-m*m
disc=B*B-4*A*C
def bodyroot(sign):
    with np.errstate(divide='ignore',invalid='ignore'):t=(-B+sign*np.sqrt(np.maximum(0,disc)))/(2*A)
    z=oz+t*dz;return (disc>=0)&(t>=tmin)&(t<=tmax)&(z>=0)&(z<=length)
body=bodyroot(-1)|bodyroot(1)
def cap(zc,r,first):
    q=ox*dx+oy*dy+(oz-zc)*dz;di=q*q-ox*ox-oy*oy-(oz-zc)**2+r*r
    a=-q-np.sqrt(np.maximum(di,0));b=-q+np.sqrt(np.maximum(di,0))
    # Same exposed hemisphere convention as current analytic shader.
    def ok(t):
        z=oz+t*dz
        return (di>=0)&(t>=tmin)&(t<=tmax)&((z<=0) if first else (z>=length))
    return ok(a)|ok(b)
hit=body|cap(0,r0,True)|cap(length,r1,False)
# Plane x=0 (normal X) and y=0 (normal Y). Keep the more face-on sheet
# per incoming ray, so crossed sheets never double-count an opacity event.
def test(scale,extend,cap_quads=False,analytic=False):
    radius=np.maximum(r0,r1)
    with np.errstate(divide='ignore',invalid='ignore'):
        tx=-ox/dx;ty=-oy/dy
    zx=oz+tx*dz;zy=oz+ty*dz
    rx=(r0+sl*np.clip(zx,0,length))*scale;ry=(r0+sl*np.clip(zy,0,length))*scale
    if analytic:rx=radius*scale;ry=rx
    hx=(tx>=tmin)&(tx<=tmax)&(zx>=-extend*radius)&(zx<=length+extend*radius)&(np.abs(oy+tx*dy)<=rx)
    hy=(ty>=tmin)&(ty<=tmax)&(zy>=-extend*radius)&(zy<=length+extend*radius)&(np.abs(ox+ty*dx)<=ry)
    cand=np.where(abs(dx)>=abs(dy),hx,hy)
    if cap_quads:
        with np.errstate(divide='ignore',invalid='ignore'):ta=(-radius-oz)/dz;tb=(length+radius-oz)/dz
        hcap=lambda t:(t>=tmin)&(t<=tmax)&(abs(ox+t*dx)<=radius*scale)&(abs(oy+t*dy)<=radius*scale)
        cand=cand|hcap(ta)|hcap(tb)
    covered=cand&hit if analytic else cand
    tp=np.count_nonzero(covered&hit);fn=np.count_nonzero(~covered&hit);fp=np.count_nonzero(covered&~hit)
    print("scale",scale,"extension",extend,"caps",cap_quads,"analytic",analytic,"coverage hit",tp,"miss",fn,"extra",fp,"recall",tp/(tp+fn),"precision",tp/max(1,tp+fp))
    return fn,fp
print("rays",n,"LSS hits",np.count_nonzero(hit))
test(1.,0.);test(1.11072,0.);test(np.sqrt(2),1,False,True);test(np.sqrt(2),1,True,True)
