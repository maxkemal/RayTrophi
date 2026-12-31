import numpy as np
rng=np.random.default_rng(6266);N=600000;f=np.float32
def unit(v):return v/np.linalg.norm(v,axis=1,keepdims=True)
def dot(a,b):return np.sum(a*b,axis=1,dtype=f)
p0=rng.uniform(-2,2,(N,3)).astype(f);axis=unit(rng.normal(size=(N,3))).astype(f);L=np.exp(rng.uniform(np.log(.001),np.log(.1),N)).astype(f);p1=(p0+axis*L[:,None]).astype(f)
r0=np.exp(rng.uniform(np.log(1e-5),np.log(4e-4),N)).astype(f);r1=(r0*rng.uniform(.1,1,N)).astype(f);a=p1-p0;alen=np.sqrt(dot(a,a));ad=a/alen[:,None]
# Rays aimed at the segment's neighbourhood, plus near-axis grazing rays.
target=p0+a*rng.uniform(-.1,1.1,(N,1)).astype(f)+unit(rng.normal(size=(N,3))).astype(f)*r0[:,None]*rng.uniform(0,3,(N,1)).astype(f)
direction=unit(rng.normal(size=(N,3))).astype(f);direction[:N//8]=unit(ad[:N//8]+rng.normal(0,1e-4,(N//8,3))).astype(f)
dist=(L*rng.uniform(.01,5,N)).astype(f);o=target-direction*dist[:,None];tmin=f(1e-6);tmax=dist+L*5
def hitbox(lo,hi):
    with np.errstate(divide="ignore",invalid="ignore"):
        t0=(lo-o)/direction;t1=(hi-o)/direction
    near=np.maximum(np.min([t0,t1],axis=0).max(axis=1),tmin);far=np.minimum(np.max([t0,t1],axis=0).min(axis=1),tmax)
    return far>=near
def sphere(center,r):
    oc=o-center;aa=dot(direction,direction);bb=2*dot(oc,direction);cc=dot(oc,oc)-r*r;disc=bb*bb-4*aa*cc;sd=np.sqrt(np.maximum(disc,0));t0=(-bb-sd)/(2*aa);t1=(-bb+sd)/(2*aa)
    valid=lambda t:(disc>=0)&(t>=tmin)&(t<=tmax)
    return np.where(valid(t0),t0,np.where(valid(t1),t1,-1)).astype(f)
paO=dot(o-p0,ad);paD=dot(direction,ad);peO=o-p0-paO[:,None]*ad;peD=direction-paD[:,None]*ad;slope=(r1-r0)/alen;m=r0+slope*paO
A=dot(peD,peD)-slope*slope*paD*paD;B=2*(dot(peO,peD)-m*slope*paD);C=dot(peO,peO)-m*m
lin=abs(A)<1e-8;disc=B*B-4*A*C
with np.errstate(divide="ignore",invalid="ignore"):
    sd=np.sqrt(np.maximum(disc,0));t0=(-B-sd)/(2*A);t1=(-B+sd)/(2*A);tl=-C/B
valid=lambda t:(t>=tmin)&(t<=tmax)&(paO+t*paD>=0)&(paO+t*paD<=alen)
t0=np.where((disc>=0)&valid(t0),t0,np.inf);t1=np.where((disc>=0)&valid(t1),t1,np.inf)
body=np.where(lin,np.where((abs(B)>1e-8)&(tl>=tmin)&(tl<=tmax),tl,np.inf),np.minimum(t0,t1))
s0=sphere(p0,r0);s1=sphere(p1,r1);s0=np.where((s0>0)&(paO+s0*paD<=0),s0,np.inf);s1=np.where((s1>0)&(paO+s1*paD>=alen),s1,np.inf)
t=np.minimum(np.minimum(body,s0),s1);actual=np.isfinite(t)&hitbox(np.minimum(p0-r0[:,None],p1-r1[:,None]),np.maximum(p0+r0[:,None],p1+r1[:,None]))
mid=(p0+p1)*f(.5);rm=(r0+r1)*f(.5);pad=(np.maximum(abs(p0),abs(p1))+np.maximum(r0,r1)[:,None])*f(9.536743164e-7)+f(2e-7)
h0=hitbox(np.minimum(p0-r0[:,None],mid-rm[:,None])-pad,np.maximum(p0+r0[:,None],mid+rm[:,None])+pad);h1=hitbox(np.minimum(mid-rm[:,None],p1-r1[:,None])-pad,np.maximum(mid+rm[:,None],p1+r1[:,None])+pad)
owner=paO+t*paD>=alen*.5;miss=actual&~np.where(owner,h1,h0)

# V2 reads the actual original AABB, adds a 0.1%-length margin, and clamps to
# the original box. This rules out newly admitted AABB candidates.
outerlo=np.minimum(p0-r0[:,None],p1-r1[:,None]);outerhi=np.maximum(p0+r0[:,None],p1+r1[:,None])
pp=pad+alen[:,None]*f(.001)
j0=hitbox(np.maximum(outerlo,np.minimum(p0-r0[:,None],mid-rm[:,None])-pp),np.minimum(outerhi,np.maximum(p0+r0[:,None],mid+rm[:,None])+pp))
j1=hitbox(np.maximum(outerlo,np.minimum(mid-rm[:,None],p1-r1[:,None])-pp),np.minimum(outerhi,np.maximum(mid+rm[:,None],p1+r1[:,None])+pp))
miss2=actual&~np.where(owner,j1,j0);i=np.flatnonzero(miss2)
# A legacy quadratic cap can falsely report because its small-radius sphere
# discriminant suffers cancellation. Distinguish any lost real surface from
# these existing numerical false hits. This is a diagnostic, not universal proof.
point=o[i]+t[i,None]*direction[i];pax=paO[i]+t[i]*paD[i];u=np.clip(pax/alen[i],0,1)
center=p0[i]+a[i]*u[:,None];radius=r0[i]+(r1[i]-r0[i])*u
residual=np.abs(np.linalg.norm(point-center,axis=1)-radius)
valid_lost=np.count_nonzero(residual<=1e-5)
print("original hits",np.count_nonzero(actual),"v1 misses",np.count_nonzero(miss),
      "v2 misses",len(i),"v2 actual-surface misses",valid_lost,"legacy false-hit residual",residual)
assert valid_lost==0 and len(i)<=1
