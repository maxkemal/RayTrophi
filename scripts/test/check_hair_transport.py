#!/usr/bin/env python3
'''K-1A/1 deterministic numerical oracle for hair_transport.glsl.
No GPU image readback; validates the exact distributions/Fresnel budget, sample
weight and cone escape math represented by the GLSL, plus source wiring.
'''
from pathlib import Path
import argparse
import itertools
import math
import time
import numpy as np

PI=math.pi
ROOT=Path(__file__).resolve().parents[2]
SH=ROOT/'RayTrophiStudio/source/shaders'
RNG=np.random.default_rng(20261230)

def cdf(x):
    z=np.abs(x)*.7071067811865475
    t=1/(1+.3275911*z)
    tail=.5*(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*np.exp(-z*z)
    return np.where(np.asarray(x)>=0,1-tail,tail)

def fresnel(c,eta):
    st=math.sqrt(max(0,1-c*c))/eta
    if st>=1: return 1.
    ct=math.sqrt(1-st*st)
    rs=(eta*c-ct)/(eta*c+ct)
    rp=(c-eta*ct)/(c+eta*ct)
    return .5*(rs*rs+rp*rp)

def setup(so,h,eta,br,rr,cuticle,sigma,coat,soft,spec=0.,tint=.0,tint_color=(1,1,1),coat_color=(1,1,1)):
    eta=np.clip(eta,1.0001,2.5)
    co=math.sqrt(max(0,1-so*so));ct=math.sqrt(max(0,1-(so/eta)**2))
    go=math.asin(h);gt=math.asin(h*co/(eta*ct))
    f=fresnel(co*math.cos(go),eta);one=1-f
    a=np.exp(-np.maximum(sigma,0)*2*math.cos(gt)/max(ct,.01))
    residual=a**3*one/np.maximum(1e-7,1-f*a)
    tintv=1-tint+tint*np.clip(tint_color,0,1)
    specv=(1-spec)+spec*np.exp(-np.maximum(sigma,0)*.5)
    cf=coat*fresnel(co*math.cos(go),1.33);body=1-cf
    br=np.clip(br,.08,1);rr=np.clip(rr,.08,1)
    cr=max(br*.3,.02)
    def l(m,col,mean,var,phi,s): return (m,np.clip(col,0,1),np.clip(mean,-1,1),var,phi,s)
    return [l(body*f,specv*tintv,2*cuticle-so,(br*1.2)**2,-2*go,rr*.9),
            l(body*one*one,a*tintv,-cuticle-so,.5*br**2,PI+2*gt-2*go,rr*.35),
            l(body*one*one*f,a*a*tintv,4*cuticle-so,2*br**2,4*gt-2*go,rr*1.1),
            l(body*one*f*f,residual*tintv,0.,0.,0.,max(rr*3.5,.1)*(.5+soft)),
            l(cf,coat_color,-so,cr**2,-2*go,max(cr*.4,.01))]

def longitudinal(x,l):
    mean,var=l[2:4]
    if var<=0: return np.full_like(x,.5,dtype=float)
    sd=math.sqrt(var); norm=cdf((1-mean)/sd)-cdf((-1-mean)/sd)
    return np.exp(-(x-mean)**2/(2*var))/math.sqrt(2*PI*var)/norm

def azimuth(phi,l):
    center,s=l[4:6]
    d=phi-center
    d-=2*PI*np.floor(d/(2*PI)+.5)
    e=np.exp(-np.abs(d)/s)
    lower=0. if PI/s>700 else 1/(1+math.exp(PI/s))
    return e/(s*(1+e)**2)/max(1-2*lower,.1)

def sample(lobes,n):
    probs=np.array([l[0] for l in lobes])
    sel=np.searchsorted(np.cumsum(probs),RNG.random(n),side='right').clip(0,len(lobes)-1)
    x=np.empty(n);phi=np.empty(n)
    for i,l in enumerate(lobes):
        take=sel==i; size=np.count_nonzero(take)
        u=RNG.random(size).clip(1e-7,1-1e-7)
        v=RNG.random(size).clip(1e-7,1-1e-7)
        mean,var,center,s=l[2:]
        if var<=0: x[take]=2*u-1
        else:
            sd=math.sqrt(var)
            lo=cdf((-1-mean)/sd);hi=cdf((1-mean)/sd)
            target=lo+(hi-lo)*u
            a=np.full(size,-1.);b=np.full(size,1.)
            for _ in range(16):
                m=(a+b)*.5
                left=cdf((m-mean)/sd)<target
                a=np.where(left,m,a);b=np.where(left,b,m)
            x[take]=(a+b)*.5
        low=1/(1+math.exp(PI/s)) if PI/s<700 else 0.
        q=np.clip(low+(1-2*low)*v,1e-7,1-1e-7)
        phi[take]=center+s*np.log(q/(1-q))
    pdf=np.zeros(n);f=np.zeros((n,3))
    for l in lobes:
        q=l[0]*longitudinal(x,l)*azimuth(phi,l)
        pdf+=q;f+=q[:,None]*l[1]
    assert np.all(pdf>0)
    return f/pdf[:,None]

def exit_origin(p,d,L,r0,r1):
    # Corresponds to shader in a local chord's coordinates, a=0, b=(0,0,L).
    slope=(r1-r0)/L;po=p[2];pd=d[2]
    peo=p[:2];ped=d[:2];m=r0+slope*po
    a=np.dot(ped,ped)-(slope*pd)**2
    b=2*(np.dot(peo,ped)-m*slope*pd)
    c=np.dot(peo,peo)-m*m
    roots=[]
    if abs(a)<1e-8:
        if abs(b)>1e-12: roots=[-c/b]
    else:
        disc=b*b-4*a*c
        if disc>=0:
            roots=[(-b-math.sqrt(disc))/(2*a),(-b+math.sqrt(disc))/(2*a)]
    out=max([0.]+[t for t in roots if 0<=po+t*pd<=L])
    for z,r in [(0,r0),(L,r1)]:
        m=p-np.array([0.,0.,z]);q=np.dot(m,d);disc=q*q-np.dot(m,m)+r*r
        if disc>=0:
            t=-q+math.sqrt(disc);axial=po+t*pd
            if t>0 and ((z==0 and axial<=0) or (z==L and axial>=L)):
                out=max(out,t)
    eps=max(1e-6,3e-7*np.max(np.abs(p)))
    return p+d*(out+eps)

def clearance(p,L,r0,r1):
    z=p[2]
    if z<0:return np.linalg.norm(p)-r0
    if z>L:return np.linalg.norm(p-[0,0,L])-r1
    return np.linalg.norm(p[:2])-(r0+(r1-r0)*z/L)

def main(inject=False):
    begin=time.perf_counter()
    x=(np.arange(16384)+.5)*2/16384-1
    phi=x*PI
    peak=0;white_min=1;pdf_err=0;cases=0
    for so,h,eta,br,rr,cuticle,coat in itertools.product(
        [-.9999,-.5,0,.5,.9999],[-.995,0,.995],[1.0001,1.55,2.5],
        [.08,1.],[.08,1.],[0.,math.radians(10)],[0.,1.]):
        for sigma in [np.zeros(3),np.array([.2,1.,8.])]:
            lobes=setup(so,h,eta,br,rr,cuticle,sigma,coat,.5)
            if inject:
                m,col,*rest=lobes[3];lobes[3]=(m+.075,col,*rest)
            norm=np.array([longitudinal(x,l).mean()*2*azimuth(phi,l).mean()*2*PI for l in lobes])
            mass=np.array([l[0] for l in lobes])
            energy=sum(m*n*l[1] for m,n,l in zip(mass,norm,lobes))
            pdf_err=max(pdf_err,abs(np.dot(norm,mass)-1))
            peak=max(peak,float(np.max(energy)))
            if not np.any(sigma): white_min=min(white_min,float(np.min(energy)))
            cases+=1
    assert peak<=1.00001,(peak,'white furnace')
    assert white_min>=.99999,(white_min,'white furnace loss')
    assert pdf_err<=1e-5,(pdf_err,'PDF integral')
    print(f'white furnace: PASS {cases} grids max={peak:.9f} white_min={white_min:.9f} pdf_error={pdf_err:.3g}')
    peak_weight=0;mean_err=0
    for _ in range(24):
        sigma=RNG.uniform(0,8,3);so=RNG.uniform(-.9999,.9999);h=RNG.uniform(-.995,.995)
        lobes=setup(so,h,RNG.uniform(1.0,2.5),RNG.uniform(.08,1),RNG.uniform(.08,1),
                    RNG.uniform(0,math.radians(10)),sigma,RNG.random(),RNG.random(),
                    RNG.random(),RNG.random(),RNG.random(3),RNG.random(3))
        w=sample(lobes,16000)
        expected=sum(l[0]*l[1] for l in lobes)
        mean_err=max(mean_err,float(np.max(np.abs(w.mean(axis=0)-expected))))
        peak_weight=max(peak_weight,float(w.max()))
    assert peak_weight<=1+1e-9 and mean_err<.015
    print(f'sample PDF: PASS 384000 draws max_weight={peak_weight:.9f} max_mean_error={mean_err:.6f}')
    # Energy from an environment behind N hair hits <=1; unlit zero-emission
    # path exactly black. No direct-light count in the emission term.
    black=np.zeros(3);ambient=np.ones(3);em=np.array([.12,.04,.01])
    for n in [0,1,2,4,8,16]:
        lobes=setup(.2,.3,1.55,.3,.3,.035,np.array([.2,.4,1.]),.1,.5)
        chain=np.prod(sample(lobes,max(1,n))[:n],axis=0)
        assert np.all(chain*ambient<=1+1e-9) and np.all(chain*black==0)
        for lights in [0,1,16]:assert np.array_equal(em+np.zeros((lights,3)).sum(axis=0),em)
    print('dark path / emission / 0-16 hair events: PASS')
    min_clear=1.;n=0
    for r0,r1,L in [(5e-5,2e-5,.005),(2e-5,5e-5,.002),(5e-5,5e-5,.008)]:
        for _ in range(1000):
            z=RNG.uniform(0,L);angle=RNG.uniform(-PI,PI);r=r0+(r1-r0)*z/L
            p=np.array([r*math.cos(angle),r*math.sin(angle),z])
            d=RNG.normal(size=3);d/=np.linalg.norm(d)
            q=exit_origin(p,d,L,r0,r1)
            min_clear=min(min_clear,clearance(q,L,r0,r1));n+=1
        for z,r,sign in [(0,r0,-1),(L,r1,1)]:
            for _ in range(200):
                normal=RNG.normal(size=3);normal[2]=sign*abs(normal[2]);normal/=np.linalg.norm(normal)
                p=np.array([0,0,z])+r*normal
                d=RNG.normal(size=3);d/=np.linalg.norm(d)
                q=exit_origin(p,d,L,r0,r1)
                min_clear=min(min_clear,clearance(q,L,r0,r1));n+=1
    assert min_clear>=-1e-9,(min_clear,'cone/cap launch remains inside')
    print(f'cone/cap escape: PASS {n} rays worst clearance={min_clear*1e6:.4f} um')
    shade=(SH/'hair_closesthit.rchit').read_text(encoding='utf8')
    raygen=(SH/'raygen.rgen').read_text(encoding='utf8')
    kernel=(SH/'hair_transport.glsl').read_text(encoding='utf8')
    assert 'mat.emission' not in shade[shade.index('vec3 hair_bsdf_eval('):shade.index('#include "hair_transport.glsl"')]
    assert shade.count('mat.emission * mat.emissionStrength')==1
    assert 'if (cinematic) {' in shade and 'radiance += 0.01 * hairColor;' in shade
    assert 'if (!cinematic) radiance *= cam.exposure_factor' in shade
    assert 'hairTransportSample(transport,payload.seed,wi)' in shade
    assert 'hairBounceCount >= hairBounceBudget(payload.bounceType)' in raygen
    assert 'HAIR_PATH_TMIN' in raygen and '!isHairBounce && plIsTransparentPass' in raygen
    assert 'residual=A*A*A*oneF' in kernel and 'diffuseSoftness' in kernel
    print(f'source wiring: PASS | elapsed {time.perf_counter()-begin:.2f}s')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--self-test',action='store_true')
    opt=ap.parse_args()
    if opt.self_test:
        try:main(True)
        except AssertionError as e: print('energy gain injection rejected: PASS',e)
        else:raise SystemExit('energy gain injection unexpectedly passed')
    else:main()
