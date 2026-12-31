#!/usr/bin/env python3
"""Unbiased shadowed-light reservoir: exact one-light/empty, MC expectation and weight bound."""
import numpy as np
def pcg(x):
    x=x.astype(np.uint32)
    state=x*np.uint32(747796405)+np.uint32(2891336453)
    word=((state>>((state>>np.uint32(28))+np.uint32(4)))^state)*np.uint32(277803737)
    return (word>>np.uint32(22))^word
def sample(direct,vis,count=1048576):
    direct=np.asarray(direct,np.float32).reshape(-1,3);vis=np.asarray(vis,np.float32).reshape(-1,3)
    n=pcg(np.arange(count,dtype=np.uint32));total=np.float32(0);chosen=np.full(count,-1,np.int32)
    weights=direct.max(axis=1) if len(direct) else np.empty(0,np.float32)
    for i,w in enumerate(weights):
        if w<=0:continue
        total+=w
        salt=np.uint32((((i+1)*0x85EBCA6B)^0xB5297A4D)&0xffffffff)
        u=(pcg(n^salt)>>np.uint32(8)).astype(np.float32)*np.float32(1/16777216)
        chosen[u*total<w]=i
    ref=(direct*vis).sum(axis=0)
    if not total:return ref,np.zeros((count,3),np.float32),total
    assert np.all(chosen>=0)
    result=direct[chosen]*(total/weights[chosen,None])*vis[chosen]
    return ref,result,total
cases=[
    ([],[]),
    ([[.9,.3,.1]],[[.4,.8,.1]]),
    ([[1,.8,.6],[.002,.003,.009]],[[.2,.9,.4],[.5,.6,.9]]),
    ([[1,.2,.1],[.1,.9,.4]],[[0,0,0],[1,.5,.3]]),
    ([[1,0,0],[0,1,0],[0,0,1]],[[.4,.3,.2],[.7,.5,.2],[1,.2,.9]]),
    ([[0,0,0],[.4,.7,.3],[.001,0,.02]],[[1,1,1],[.4,.3,.9],[.2,.1,.6]])]
for i,(d,v) in enumerate(cases):
    ref,x,w=sample(d,v);mean=x.mean(axis=0,dtype=np.float64);se=x.std(axis=0,dtype=np.float64)/np.sqrt(len(x))
    err=np.abs(mean-ref);assert np.all(err<=6*se+2e-6),(i,ref,mean,se)
    assert np.all(x>=0) and np.max(x)<=w+2e-6
    if i<2:assert np.max(np.ptp(x,axis=0))==0 and np.max(err)<2e-6
    print(i,"reference",ref.tolist(),"mean",mean.round(6).tolist(),"max-error",err.max(),"PASS")
