#!/usr/bin/env python3
# Float32 comparison to the existing 16-level bisection sample grid.
import numpy as np
F=np.float32; rng=np.random.default_rng(733)
def cdf(x):
    z=np.abs(x)*F(.7071067811865475);t=F(1)/(F(1)+F(.3275911)*z)
    tail=F(.5)*(((((F(1.061405429)*t-F(1.453152027))*t)+F(1.421413741))*t-F(.284496736))*t+F(.254829592))*t*np.exp(-z*z)
    return np.where(x>=0,F(1)-tail,tail)
def poly(x,coeff):
    a=np.full_like(x,F(coeff[0]))
    for b in coeff[1:]:a=a*x+F(b)
    return a
def approx(p):
    p=np.clip(p,F(1e-8),F(.99999994));q=p-F(.5);r=q*q
    center=q*poly(r,[-39.69683028665376,220.9460984245205,-275.9285104469687,138.357751867269,-30.66479806614716,2.506628277459239])/poly(r,[-54.47609879822406,161.5858368580409,-155.6989798598866,66.80131188771972,-13.28068155288572,1.])
    z=np.sqrt(-F(2)*np.log(np.minimum(p,F(1)-p)))
    tail=poly(z,[-.007784894002430293,-.3223964580411365,-2.400758277161838,-2.549732539343734,4.374664141464968,2.938163982698783])/poly(z,[.007784695709041462,.3224671290700398,2.445134137142996,3.754408661907416,1.])
    return np.where(p<F(.02425),tail,np.where(p>F(.97575),-tail,center))
def bisect(a,b,mean,inv,target,n):
    for _ in range(n):
        m=F(.5)*(a+b);left=cdf((m-mean)*inv)<target
        a=np.where(left,m,a);b=np.where(left,b,m)
    return F(.5)*(a+b)
N=1_048_576
mean=rng.uniform(-1,1,N).astype(F);var=np.exp(rng.uniform(np.log(.0004),np.log(2),N)).astype(F)
u=rng.uniform(1e-7,1-1e-7,N).astype(F);u[:4096]=F(1e-7);u[4096:8192]=F(.9999999)
sd=np.sqrt(var);inv=F(1)/sd;bounds0=cdf((-F(1)-mean)/sd);bounds1=cdf((F(1)-mean)/sd)
target=bounds0*(F(1)-u)+bounds1*u
ref=bisect(np.full(N,-1,F),np.full(N,1,F),mean,inv,target,16)
k=np.clip(np.floor((np.clip(mean+sd*approx(target),-1,1)+F(1))*F(32768)),0,65535).astype(np.int32)
def edge(k):return F(-1)+k.astype(F)*F(1/32768)
def bracket(k,width):
    a=edge(k);b=edge(k+width)
    return ((k==0)|(cdf((a-mean)*inv)<target))&((k+width==65536)|(cdf((b-mean)*inv)>=target))
direct=bracket(k,1);block=k&~31;inblock=bracket(block,32)
out=np.where(direct,F(.5)*(edge(k)+edge(k+1)),np.where(inblock,bisect(edge(block),edge(block+32),mean,inv,target,5),ref))
print("samples",N,"exact grid",int(np.count_nonzero(ref==out)),"direct",direct.mean(),"block",((~direct)&inblock).mean(),"fallback",((~direct)&(~inblock)).mean(),"max",float(np.max(np.abs(ref-out))))
assert np.array_equal(ref,out)
