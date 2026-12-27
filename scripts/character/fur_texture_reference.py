"""Offline reference for the baked fur skin: strand pattern = 3D noise averaged along the fur direction.

    python scripts/character/fur_texture_reference.py wolf OUT.png        (run from the repository root)

`lic` is the part to port. It works on rest positions, so a UV seam leaves no mark. Two scales: single hairs and clumps.
Step count must keep each step at or below one noise cell, or long fur shows a dotted pattern.
"""
import sys, json, pathlib, numpy as np
sys.path.insert(0, 'scripts/character')
import body_cage as bc, body_viewer as bv
from PIL import Image


def load(name):
    A=pathlib.Path('RayTrophiStudio/assets/characters'); b=json.loads((A/f'bodies/{name}.json').read_text(encoding='utf-8')); r=bv.Recorder(json.loads((A/f'rigs/{b["rig"]}.json').read_text(encoding='utf-8')))
    m=bc.make(r,b); return b,r,m
V={'side':np.array([[0,0,1],[0,1,0],[-1,0,0.]]),'front':np.array([[1,0,0],[0,1,0],[0,0,1.]])}
def rotv(yaw,pit=12):
    y,p=np.radians([yaw,pit]); f=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)]); r=np.cross([0,1,0],f); r/=np.linalg.norm(r); return np.array([r,np.cross(f,r),f])
V['q']=rotv(50); V['side']=rotv(90,0); V['foot']=rotv(55,15); V['back']=rotv(140)
def extras(b,m):
    P=[m['points']]; F=[np.array(m['faces'])]; g=m['groups']; pal=np.array([[.62,.5,.4],[.4,.12,.1],[.08,.07,.07]]); C=[pal[np.minimum(g,2)]]; k=len(P[0])
    for s in(1,-1):
        p,f=bc.ball(np.array(b['eye']['center'])*[s,1,1],b['eye']['radius']); f=np.array([(x+x[-1:])[:4] for x in f]); P.append(p);F.append(f+k);C.append(np.tile([.05,.03,.02],(len(f),1)));k+=len(p)
    return np.vstack(P),np.vstack(F),np.vstack(C)
b,r,m=load(sys.argv[1]); P,F,C=extras(b,m); n0=len(m['points'])
res=bc.fur(r,b,m,bc.normals(m['points'],m['faces']))
L,D,K=res[:3]; print(np.shape(L),np.shape(D),np.shape(K),np.quantile(L,[.05,.5,.95]).round(3))
pad=len(P)-n0; L=np.r_[L,np.zeros(pad)]; D=np.vstack([D,np.tile([0,0,-1.],(pad,1))]); K=np.vstack([K,np.zeros((pad,3))])
g=m['groups']; isbody=np.r_[g==0,np.zeros(len(F)-len(g),bool)]
def h(i,s):
    i=i.astype(np.int64); x=(i[...,0]*73856093)^(i[...,1]*19349663)^(i[...,2]*83492791)^s; x=(x^(x>>13))*1274126177; return ((x^(x>>16))&0xffff)/65535.
def noise(q,s):
    f=np.floor(q); t=q-f; t=t*t*(3-2*t); f=f.astype(np.int64); o=0
    for c in range(8):
        d=np.array([c&1,c>>1&1,c>>2&1]); o=o+h(f+d,s)*np.prod(np.where(d,t,1-t),-1)
    return o
def lic(p,d,cell,ln,s,n):
    v=0; w=0
    for k in range(n):
        a=(k/(n-1)-.5); q=1-abs(a)*1.2; v=v+noise((p+d*(a*ln)[...,None])/cell,s)*q; w+=q
    return v/w
def pic(view,size,win,ss=2):
    W,H=size[0]*ss,size[1]*ss; n=5; q=P[F]; u=(np.arange(n)+.5)/n; X0=(q.mean(1)@view.T); s=H/2/win[2]
    vis=(abs(X0[:,0]-win[0])*s<W/2+20)&(abs(X0[:,1]-win[1])*s<H/2+20)
    px=np.sqrt(np.linalg.norm(np.cross(q[:,2]-q[:,0],q[:,3]-q[:,1]),axis=1)/2)*s; n=int(np.clip(np.quantile(px[vis],.995)*1.5,4,40)); u=(np.arange(n)+.5)/n
    a,bb=[x.ravel() for x in np.meshgrid(u,u)]; w=np.stack([(1-a)*(1-bb),a*(1-bb),a*bb,(1-a)*bb],1); f=F[vis]
    N=bc.normals(P,F.tolist()); I=lambda A:np.einsum('sk,fkd->fsd',w,A[f]).reshape(-1,A.shape[1])
    X=I(P); Xv=X@view.T; ix=((Xv[:,0]-win[0])*s+W/2).astype(int); iy=(H/2-(Xv[:,1]-win[1])*s).astype(int); ok=np.where((ix>=0)&(ix<W)&(iy>=0)&(iy<H))[0]
    o=ok[np.argsort(Xv[ok,2])]; buf=np.full((H,W),-1); buf[iy[o],ix[o]]=o; k=buf[buf>=0]; fid=np.repeat(np.where(vis)[0],n*n)[k]
    p=X[k]; nn=I(N)[k]; nn/=np.linalg.norm(nn,axis=1)[:,None]; d=I(D)[k]; d-=nn*(d*nn).sum(1)[:,None]; d/=np.linalg.norm(d,axis=1)[:,None]+1e-9; ln=I(L[:,None])[k,0]; col=I(K)[k]; body=isbody[fid]
    c1=np.clip(ln*.030,.0007,.0014); fine=lic(p,d,c1[:,None],np.clip(ln*.9,.008,.05),1,40); clump=lic(p,d,(c1*4.5)[:,None],np.clip(ln*1.3,.01,.07),2,16)
    hh=np.clip((fine-.5)*3.2,-1,1)*.5+np.clip((clump-.5)*3,-1,1)*.5
    HH=np.zeros((H,W)); HH[buf>=0]=np.where(body,hh,0); gy,gx=np.gradient(HH); G=(-gx[buf>=0][:,None]*view[0]+gy[buf>=0][:,None]*view[1])
    nb=nn+G*1.1*(body[:,None]); nb/=np.linalg.norm(nb,axis=1)[:,None]; l=np.array([-.35,.6,.72])@view; l/=np.linalg.norm(l); sh=.28+.85*np.clip(nb@l,0,1)
    base=np.where(body[:,None],col,np.vstack([C])[fid]); out=base*(1+.45*hh*body)[:,None]*sh[:,None]
    im=np.full((H,W,3),.62); im[buf>=0]=np.clip(out,0,1)**(1/2.2); im=im.reshape(H//ss,ss,W//ss,ss,3).mean((1,3)); return (im*255).astype(np.uint8)
hd=r.rest['head']; H=P[:,1].max()
a=pic(V['q'],(430,350),((hd+[0,-.01,.07])@V['q'][0],(hd+[0,-.01,.07])@V['q'][1],.17)); c=pic(V['side'],(550,350),(-(P[:,2].max()+P[:,2].min())/2 if V['side'][0]@[0,0,1]<0 else (P[:,2].max()+P[:,2].min())/2,H*.5,H*.62))
Image.fromarray(np.hstack([a,c])).save(sys.argv[2])
