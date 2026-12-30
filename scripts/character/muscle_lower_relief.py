"""KAT-2B: distal skin relief driven by existing carpus/tarsus/cannon landmarks.
No contractile influence; tendon direction is an anatomical estimate from splints.
"""
import numpy as np


def smooth(t):
    t=np.clip(t,0,1); return t*t*(3-2*t)


def tapered_distance(p, rows):
    d=np.full(len(p),np.inf)
    for a,b,r0,r1 in rows:
        v=b-a; t=np.clip((p-a)@v/max(v@v,1e-12),0,1)
        near=a+t[:,None]*v
        d=np.minimum(d,np.linalg.norm(p-near,axis=1)-(r0+t*(r1-r0)))
    return d


def lower_fields(model,p,n,mirror,bone_rows):
    cfg=model.map.spec["appearance_relief"]
    joint=np.zeros(len(p)); shaft=np.zeros(len(p)); channel=np.zeros(len(p))
    for side,sign in (("left",1),("right",-1)):
        for hind in (False,True):
            limb="hind" if hind else "front"; source=model.hind if hind else model.torso
            wrist=model.rig.rest[f"{side}_{limb}.wrist"]; toe=model.rig.rest[f"{side}_{limb}.toe"]
            # Only actual distal limbs; calcaneus reaches above the wrist.
            # Above-wrist bone cues and shaft cues have separate supports.
            ids=np.flatnonzero((p[:,0]*sign>0.035)&((p[:,2]<0) if hind else (p[:,2]>0))&
                  (p[:,1]<wrist[1]+.115)&(p[:,1]>toe[1]-.055))
            q=p[ids];
            if not len(q): continue
            features=("talus","calcaneus","central","t12","t3","t4","ses_med","ses_lat","p1") if hind else ("carpus","fore_sesamoids","fore_p1")
            h=np.zeros(len(q))
            for name in features:
                rows=bone_rows(model,name,source,side=side)
                ds=tapered_distance(q,rows); near=max(0.,float(ds.min()))
                # Relative prominence: skin covers bone at its true local
                # depth. A broad 14-mm profile avoids spikes at short bones.
                width=.014 if name!="calcaneus" else .017
                cue=np.exp(-.5*(np.maximum(0,ds-near)/width)**2)
                # Separate length support avoids remote bone-shaped ridges.
                cy=np.array([x[0][1] for x in rows]+[x[1][1] for x in rows]);
                env=smooth((q[:,1]-(cy.min()-.035))/.030)*smooth(((cy.max()+.035)-q[:,1])/.030)
                h=np.maximum(h,(.0054 if name in ("calcaneus","talus","carpus") else .0045)*cue*env)
            joint[ids]=np.maximum(joint[ids],h)
            main="mt3" if hind else "mc3"; splints=("mt2","mt4") if hind else ("mc2_4",)
            rows=bone_rows(model,main,source,side=side); long_rows=[r for r in rows if abs(r[1][1]-r[0][1])>.06]
            # Cannon centre/axis derives from the authored shafts, rather than
            # the skin ring. Interpolate its actual x/z at each skin height.
            ends=np.array([pt for a,b,_,_ in long_rows for pt in (a,b)]); order=np.argsort(ends[:,1]);ends=ends[order]
            yy=q[:,1]; cx=np.interp(yy,ends[:,1],ends[:,0]);cz=np.interp(yy,ends[:,1],ends[:,2]);
            rad=np.c_[q[:,0]-cx,q[:,2]-cz]; norm=np.maximum(np.linalg.norm(rad,axis=1),.001); d=rad/norm[:,None]
            spl=np.array([a for name in splints for a,_,_,_ in bone_rows(model,name,source,side=side)])
            # Splints lie on the posterior side of the cannon. Tendon runs
            # posteriorly: between this ridge and side of cannon there is a
            # longitudinal groove (past the bone's shaft, not a muscle mass).
            posterior=np.sign(np.mean(spl[:,2])-np.mean(ends[:,2])); posterior=posterior or -1.
            caudal=d[:,1]*posterior; lateral=abs(d[:,0]);
            env=smooth((yy-(ends[0,1]-.022))/.065)*smooth(((ends[-1,1]+.025)-yy)/.065)
            anterior=np.exp(-.5*((1+caudal)/.23)**2)
            tendon=np.exp(-.5*((1-caudal)/.17)**2)
            # Angular width corresponds to ~10-15 mm on the cannon surface.
            groove=np.exp(-.5*((caudal-.55)/.19)**2)*smooth((lateral-.25)/.4)
            shaft[ids]=np.maximum(shaft[ids],env*(.0047*anterior+.0052*tendon))
            channel[ids]=np.maximum(channel[ids],env*.0042*groove)
    def sym(v):return .5*(v+v[mirror])
    # Max avoids stacking 5-mm bone prominence and 5-mm shaft in same spot.
    return sym(joint), sym(shaft), sym(channel)
