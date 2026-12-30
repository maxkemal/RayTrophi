"""Straight long bones under the skin, and the swing of muscle and fat after a hoof strike.

tight_joints: skin changes bone only across the joint itself, so the cannon does not bow.
flesh:        how much soft tissue lies over the bone at each point (0 to 1) and its slope.
swing:        a damped mass on the bone for each limb and the belly; frequencies, damping and the
              share of the strike that reaches each region are estimates, not measured values.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

LIMBS = [f"{s}_{l}" for l in ("front", "hind") for s in ("left", "right")]
FREQUENCY = np.array([8, 8, 7, 7, 4.2])          # Hz: front left, front right, hind left, hind right, belly
DAMPING = np.array([.20, .20, .20, .20, .16])
STRIKE = dict(own=.40, pair=.10, belly=.16)      # share of the hoof's landing speed
CARRY = np.array([.5, .5, .8, .8, .8])[:, None]     # share of the bone acceleration felt by the free mass
LIMIT = .035                                     # metres


def ease(u):
    u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)


def unit(v):
    return v / np.linalg.norm(v)


def tight_joints(rig, p, w, body=None):
    # KAVAL-1 core applies exactly the authored band; retain the viewer
    # connection and legacy three-argument path for historical captures.
    if body is not None:
        import body_cage as bc
        return bc.tight_joints(rig, p, w, body)
    w = w.copy()
    for limb in LIMBS:
        hind = "hind" in limb; low = .045 if hind else .040
        j = [rig.names.index(f"{limb}.{k}") for k in ("lower", "wrist", "toe", "tip")]; R = [rig.rest[rig.names[k]] for k in j]
        own = w[:, j].sum(1) > .98; own &= (w[:, j[1:]].sum(1) > 1e-4) | (np.linalg.norm(p - R[1], axis=1) < .16)
        q = p[own]; a = (q - R[1]) @ unit(unit(R[1] - R[0]) + unit(R[2] - R[1])); b = (q - R[2]) @ unit(unit(R[2] - R[1]) + unit(R[3] - R[2]))
        if hind:                                 # the point of the hock moves with the cannon
            a = a + 1.1 * np.maximum(0, R[1][2] - q[:, 2] - .015)
        u = ease((a + low) / (low + .045)); v = ease((b + .035) / .07); hoof = w[own][:, j[3]]; new = np.zeros((len(q), w.shape[1]))
        new[:, j[0]] = 1 - u; new[:, j[1]] = u * (1 - v); new[:, j[2]] = u * v * (1 - hoof); new[:, j[3]] = u * v * hoof; w[own] = new
    return w


def smooth(points, tris, x, steps):
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]); e = np.vstack([e, e[:, ::-1]]); n = len(points)
    a = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)); a.data[:] = 1
    a = sp.diags(1 / np.maximum(1, np.asarray(a.sum(1)).ravel())) @ a
    for _ in range(steps):
        x = .5 * x + .5 * (a @ x)
    return x


def flesh(p, t, bone, w, names):
    depth = cKDTree(bone).query(p)[0]; s = np.clip((depth - .022) / .11, 0, 1)
    fixed = [i for i, n in enumerate(names) if n.startswith(("tail", "head", "jaw", "tongue")) or "_ear" in n or "_lid" in n or "_eye" in n or n.split(".")[-1] in ("wrist", "toe", "tip")]
    s = smooth(p, t, (s * (1 - w[:, fixed].sum(1)))[:, None], 25)[:, 0]
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]; n = np.cross(b - a, c - a); k = (n * n).sum(1, keepdims=True) + 1e-20
    g = (np.cross(n, c - b) * s[t[:, 0], None] + np.cross(n, a - c) * s[t[:, 1], None] + np.cross(n, b - a) * s[t[:, 2], None]) / k
    out = np.zeros_like(p); area = np.zeros(len(p)); size = np.sqrt(k[:, 0])
    for i in range(3):
        np.add.at(out, t[:, i], g * size[:, None]); np.add.at(area, t[:, i], size)
    return np.c_[out / (area[:, None] + 1e-20), s]


def swing(clip,body=None):
    """Offsets in metres, [frame][region][xyz]."""
    F = clip["frames"]; n = len(F); loop = clip["loop"]; dt = clip["seconds"] / (n if loop else n - 1)
    pos = np.array([[f[0][k + ".upper"] for k in LIMBS] + [f[0]["spine.2"]] for f in F]); tip = np.array([[f[0][k + ".tip"][1] for k in LIMBS] for f in F])
    grad = lambda x: (np.roll(x, -1, 0) - np.roll(x, 1, 0)) / (2 * dt) if loop else np.gradient(x, dt, axis=0)
    acc = grad(grad(pos)); down = -grad(tip); low = tip < tip.min() + .012; hit = np.zeros((n, 5))
    for i in range(n):
        for k in range(4):
            if (i or loop) and low[i, k] and not low[i - 1, k]:
                v = max(down[i - 1, k], down[i - 2, k], 0); hit[i, k] += STRIKE["own"] * v; hit[i, k ^ 1] += STRIKE["pair"] * v; hit[i, 4] += STRIKE["belly"] * v
    freq = FREQUENCY[:, None] * 2 * np.pi; damp = DAMPING[:, None]; x = np.zeros((5, 3)); v = np.zeros((5, 3)); out = np.zeros((n, 5, 3)); sub = 12; h = dt / sub
    for _ in range(5 if loop else 1):            # a loop settles into its own rhythm
        for i in range(n):
            v[:, 1] -= hit[i]; out[i] = x; after = acc[(i + 1) % n if loop else min(i + 1, n - 1)]
            for j in range(sub):
                a = acc[i] + (after - acc[i]) * j / sub; v = v + h * (-freq ** 2 * x - 2 * damp * freq * v - CARRY * a); x = x + h * v
    size = np.linalg.norm(out, axis=2, keepdims=True); out=out * LIMIT * np.tanh(size / LIMIT) / (size + 1e-9)
    if body is not None and body.get("abdominal_motion") is not None: out[:,4]=0. # full belly replaces legacy wob, never both
    return out


def _bump(v,r):
    t=v/r; b=np.maximum(0.,1-t*t)
    return b*b,np.where(abs(t)<1,-4*t*b/r,0.)


def abdominal_basis(points,weights,names,body,triangles=None):
    """Four rest-local vector bases (down/forward visceral mass, breath, chest suspension).

    The first three are compact curls: first-order incompressible before the
    limb exclusion. Optional area-flux correction accounts for that exclusion.
    No vertices, joints, or contacts are created or moved here.
    """
    cfg=body.get("abdominal_motion");p=np.asarray(points,float);out=np.zeros((len(p),4,3))
    if not cfg:return out
    names=list(names);idx=[i for i,n in enumerate(names) if n.startswith(tuple(k+"." for k in LIMBS))]
    trunk=1-ease((np.asarray(weights)[:,idx].sum(1)-.05)/.45)
    xyz=p-np.asarray(cfg["center_m"]);rx,ry,rz=cfg["radii_m"];x,y,z=xyz.T
    X,dX=_bump(x,rx);Y,dY=_bump(y,ry);Z,dZ=_bump(z,rz)
    out[:,0,1]=X*Y*(Z+z*dZ);out[:,0,2]=-X*dY*z*Z
    out[:,1,1]=-X*y*Y*dZ;out[:,1,2]=X*(Y+y*dY)*Z
    out[:,2,0]=x/rx*X*Z*(Y+y*dY);out[:,2,1]=-(X+x*dX)*Z*y/rx*Y
    out[:,:3]*=trunk[:,None,None]
    support=X*Y*Z*trunk
    if triangles is not None:
        tri=np.asarray(triangles,int);a,b,c=p[tri].transpose(1,0,2);f=np.cross(b-a,c-a);norm=np.zeros_like(p);area=np.zeros(len(p));m=np.linalg.norm(f,axis=1)/6.
        for k in tri.T:np.add.at(norm,k,f);np.add.at(area,k,m)
        norm/=np.maximum(1e-15,np.linalg.norm(norm,axis=1,keepdims=True));den=np.dot(area,support)
        if den>1e-15:
            for k in range(3):
                flux=np.dot(area,np.einsum("ij,ij->i",norm,out[:,k]))/den
                out[:,k]-=norm*(support*flux)[:,None]
    cxyz=p-np.asarray(cfg["chest_center_m"]);radio=cfg["chest_radii_m"]
    mask=np.prod([_bump(cxyz[:,j],radio[j])[0] for j in range(3)],axis=0)*trunk
    out[:,3,1]=-mask
    return out


def _advance_mass(x,v,a,dt,hz,zeta,gain):
    """Exact constant forcing step shared with FleshSwingMath.h."""
    w=2*np.pi*hz;d=w*zeta;f=np.sqrt(w*w-d*d);c=np.cos(f*dt);s=np.sin(f*dt)/f;e=np.exp(-d*dt)
    target=-gain*a/(w*w);q=x-target
    return target+(q*c+(v+d*q)*s)*e,(v*c-(d*v+w*w*q)*s)*e


def abdominal_channels(clip,body,rig,name):
    """[frame,4] metre-valued controls, independent internal-mass and respiratory phases.

    Belly viscera lag behind trunk acceleration, then the skin follows with its
    own lag; former translational swing does not participate. Named gaits only.
    One-breath-per-stride for gallop/sprint; walking/rest rhythm is independent
    and must be continuous across preview loop boundaries.
    """
    cfg=body.get("abdominal_motion");F=clip["frames"];n=len(F);result=np.zeros((n,4))
    if not cfg or n<2:return result
    loop=clip["loop"];dt=clip["seconds"]/(n if loop else n-1)
    pos=np.asarray([f[0]["spine.2"] for f in F],float)[:,1:3]
    diff=lambda q:(np.roll(q,-1,axis=0)-np.roll(q,1,axis=0))/(2*dt) if loop else np.gradient(q,dt,axis=0)
    acc=diff(diff(pos));tip=np.array([[f[0][s+"_front.tip"][1] for s in ("left","right")] for f in F]);ground=np.array([rig.rest[s+"_front.tip"][1] for s in ("left","right")]);contact=(tip<=ground+.012).mean(1)
    effort={"idle":0.,"walk":.25,"trot":.50,"gallop":.80,"sprint":1.}.get(name,.25)
    hz=cfg["hz"];damp=cfg["damping"];gain=cfg["carry"];limits=np.array([cfg["vertical_limit_m"],cfg["longitudinal_limit_m"]]);k=1-np.exp(-dt/cfg["skin_follow_tau_s"])
    state=np.zeros(2);v=np.zeros(2);lag=np.zeros(2);chest=0.
    for _ in range(5 if loop else 1):
        for i in range(n):
            result[i,:2]=lag;result[i,3]=chest
            state,v=_advance_mass(state,v,acc[i],dt,hz,damp,gain)
            goal=limits*np.tanh(state/limits)*(1-cfg["effort_stiffen"]*effort)
            lag+=k*(goal-lag);chest+=k*(cfg["chest_sink_m"]*contact[i]-chest)
    t=np.arange(n)*dt
    if name in ("gallop","sprint"):
        gait=rig.motions["gaits"].get(name,{});cycles=gait.get("cycles",1);phase=t*cycles/clip["seconds"]
    else:phase=t*(cfg["idle_breath_hz"] if name=="idle" else cfg["walk_breath_hz"])
    result[:,2]=cfg["breath_m"]*np.sin(2*np.pi*phase)
    return result


def self_test():
    n, f = 120, [({**{k + ".upper": np.array([0, 1., 0]) for k in LIMBS}, **{k + ".tip": np.array([0, max(0, .3 - i / 60 * 1.0) if k == LIMBS[0] else 0., 0]) for k in LIMBS}, "spine.2": np.array([0, 1.2, 0])}, {}) for i in range(120)]
    q = swing(dict(frames=f, seconds=2., loop=False)); land = 18
    assert abs(q[:land - 1]).max() < 1e-9 and q[land:land + 4, 0, 1].min() < -.002, "a strike pushes the flesh down"
    assert abs(q[-1]).max() < abs(q).max() * .05 and abs(q[:, 0]).max() > 2 * abs(q[:, 1]).max(), "it dies out and stays strongest on its own limb"
    print("PASS soft swing self-test")


if __name__ == "__main__":
    self_test()
