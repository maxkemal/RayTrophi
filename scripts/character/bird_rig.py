"""One bird mesh with bones: rest pose = standing with folded wings. Reference for Animation/BirdBody.cpp.
   Shapes and wing geometry come from bird_body.py; every feather is a rigid blade bound to at most four bones."""
import os,sys
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from bird_body import Bird,CROW,HAWK,OWL,GULL,DUCK,rx,axis,lerp,spline,feather
VN=(0.,.26,.61,.80,1.); RN=(0.,3.5,7.)                                 # covert nodes along the arm, and by row
CUM=(0,.0045,.0100,.0165,.0240,.0325,.0415,.0505); LEN=(.0125,.0150,.0180,.0212,.0245,.0280,.0315,.0350)
CELL=dict(flight=0,flight_under=1,tail=2,tail_under=3,greater=4,covert=5,margin=6,wing_under=7,back=8,nape=9,flank=10,breast=11,thigh=12,scapular=13,belly=14,boot=15)
sm=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)); unit=lambda v:v/(np.linalg.norm(v)+1e-12)
class Rand:                                                             # the same small generator in C++
    def __init__(s,seed): s.s=seed*2654435761%4294967296
    def u(s): s.s=(s.s*1664525+1013904223)%4294967296; return s.s/4294967296.
    def n(s): return (s.u()+s.u()+s.u()+s.u()-2)*1.7320508
def basis(y,z): z=unit(z); y=unit(y-z*(y@z)); return np.c_[np.cross(y,z),y,z]

class BirdRig(Bird):
    # --- bones ----------------------------------------------------------
    def leg(s,q,sd,B):
        """Joint positions and frames of one leg in the body frame; angles are world angles, B turns world to body."""
        G=s.S['leg']; dirn=lambda a:B@np.array([0,-np.cos(np.radians(a)),np.sin(np.radians(a))]); sp=np.array([G['splay']*sd,0,0]); side=B@np.array([1.,0,0])
        h=np.array(G['hip'])*[sd,1,1]; kn=h+G['femur']*dirn(q['hip'])+np.array([.002*sd,0,0]); an=kn+G['tibia']*dirn(q['knee'])+sp*.65; ft=an+G['tarsus']*dirn(q['ankle'])+sp*.35
        fr=[(np.cross(np.eye(3)[0],[0,1,0]),0)]; out=[]
        for a,b in ((h,kn),(kn,an),(an,ft)): out.append((basis(np.cross(unit(b-a),side),b-a),a))
        so,tr=G['sole'],G['toe']; pl,cu=q.get('foot',0),q.get('curl',0); toes=[]
        for az,L in zip(G['spread'],G['toes']):
            az=np.radians(az*sd); Y=np.array([[np.cos(az),0,np.sin(az)],[0,1,0],[-np.sin(az),0,np.cos(az)]])
            h_=np.array([[0,so],[.16,so*1.02],[.40,tr*1.18],[.62,tr*1.02],[.84,tr*.90],[1.,tr*.92]])*[L,1]-[0,so]
            R1=B@Y@rx(-(pl-cu*.9)); R2=B@Y@rx(-(pl-cu*2.4)); m=ft+R1@np.array([0,h_[2,1],h_[2,0]]); toes.append((R1,ft)); toes.append((R2,m))
        return [h,kn,an,ft],out+toes
    def covert(s,w,f,r,v):
        """Open-wing frame of a small covert: row r 0 at the leading edge .. 7, v along the arm."""
        p=w['p']; lead=lambda t:lerp(p[0],p[2],t/.62)+w['A'][:,2]*.012*np.sin(np.pi*t/.62)*(1-1.2*f) if t<.62 else lerp(p[2],p[4],(t-.62)/.38)
        arm=lambda t:lerp(p[0],p[1],t/.28) if t<.28 else lerp(p[1],p[2],(t-.28)/.34) if t<.62 else lerp(p[2],p[4],(t-.62)/.38)
        t=min(v*.96+.03,.99); R=w['A'] if t<.62 else w['H']; o=lerp(lead(t),arm(t)-R[:,2]*.008,.135*r)+R[:,2]*.0065*max(1-r/2,0)*(1-.4*t); a=np.radians(lerp(-96+60*max(t-.62,0)/.38,-91,f))
        z=R@np.array([np.cos(a),0,np.sin(a)]); y=R[:,1]; x=np.cross(y,z); z=axis(x,4)@z; y=np.cross(z,x); return o+R[:,1]*(.0085*(1-.62*t)*np.interp(r,[0,1,2,7],[.35,.95,1.20,1.25])+.0016),np.c_[x,y,z],t
    def shield(s,r,v,L,odd=0.,dk=0.):
        k=.01+.98*v; return s.lay(k,s.front(k)-np.interp(r,range(8),CUM)*(1.12-.25*k),k+(.45-k)*.07+dk,L,.0050+.0003*odd,.0074)
    def wingframes(s,w,f,roll):
        """Left wing bones in the body frame: 4 arm stations, scapular, flight feathers, 15 covert nodes."""
        tb=sm(roll); out=[]; p=w['p']; wk=s.S['width']**.5
        for i in range(4): Q=w['A'] if i<2 else w['H']; out.append((basis(Q[:,1],p[i+1]-p[i]),p[i]-w['A'][:,1]*.0065*tb))
        out.append((axis([0,0,1],lerp(w['elev']*.8,-72.,tb)),np.array(s.S['shoulder']))); out+=[(q['R'],q['o']) for q in w['feathers']]
        for r in RN:
            for v in VN: o,R,_=s.covert(w,f,r,v); o,R=s.blend(o,R,*s.shield(r,v,np.interp(r,range(8),LEN)*wk),tb); out.append((R,o))
        return out
    def names(s):
        n=['root','body','neck.1','neck.2','neck.3','head','jaw']; par=[-1,0,1,2,3,4,5]; nf=len(s.S['primaries'])+len(s.S['secondaries'])+len(s.S['tertials'])
        def add(x,p): n.append(x); par.append(n.index(p)); 
        for d in ('left_','right_'):
            add(d+'lid.upper','head'); add(d+'lid.lower','head')
            for i,x in enumerate(('arm','forearm','hand','finger')): add(d+'wing.'+x,'body' if i==0 else d+'wing.'+('arm','forearm','hand')[i-1])
            add(d+'scapular','body'); nT,nS=len(s.S['tertials']),len(s.S['secondaries'])
            for i in range(nf): add(d+'feather.%02d'%i,d+('wing.arm' if i<nT else 'wing.forearm' if i<nT+nS else 'wing.hand'))
            for i in range(15): add(d+'covert.%02d'%i,d+'wing.'+('arm','forearm','hand','finger','finger')[i%5])
            for i in range(6): add(d+'tail.%d'%i,'body')
            for i,x in enumerate(('thigh','shin','tarsus')): add(d+'leg.'+x,'body' if i==0 else d+'leg.'+('thigh','shin')[i-1])
            for i in range(4): add(d+'toe.%d.1'%i,d+'leg.tarsus'); add(d+'toe.%d.2'%i,d+'toe.%d.1'%i)
        return n,par
    def bodyframes(s,q):
        """All bones in the body frame, in names() order."""
        S=s.S; fr=s.chain(neck=q.get('neck',(0,0,0)),head=q.get('head',0),pull=q.get('pull',0)); R=q['R']; B=R.T; out=[(B,-B@np.array(q.get('at',[0,0,0]),float)/S['scale']),(np.eye(3),np.zeros(3))]
        for (Rk,r,o) in fr[1:]: out.append((Rk,o))
        Rh,rh,oh=fr[4]; turn=axis([0,1,0],q.get('yaw',0)); out[-1]=(Rh@turn,oh); Rh=Rh@turn; hd=lambda x:Rh@(np.asarray(x,float)-rh)+oh; b=S['bill']; out.append((Rh@rx(q.get('gape',0)),hd([0,b['y'],b['z']-.012])))
        w0=q.get('wing',{}); e=np.array(S['eye'][0]); T=rx(-q.get('tail',0.)); fan=q.get('fan',0.)
        for sd in (1,-1):
            mir=np.diag([sd,1.,1.]); m=lambda Ro:(mir@Ro[0]@mir,mir@Ro[1]); k=q.get('blink',0.)
            ax=unit(np.array([.36*sd,0,-.93*sd])*sd)                    # hinge through the eye, along the slit
            for deg in (-52*k,30*k): out.append((Rh@axis(ax*1.,deg*sd),hd(e*[sd,1,1])))
            wp={**w0,**(q.get('wing_r',{}) if sd<0 else {})}; w=s.wing(**wp); w['elev']=wp.get('elev',0); out+=[m(x) for x in s.wingframes(w,wp.get('fold',0),wp.get('roll',0))]
            for i in range(6): a=np.radians(180-(1.0+i*(1.1+9.0*fan))); z=T@np.array([np.sin(a),0,np.cos(a)]); y=T[:,1]; x=np.cross(y,z); y=axis(z,-4)@y; out.append(m((np.c_[np.cross(y,z),y,z],np.array(S['tail_root'])+np.array([.0022*(i+.5),-.0009*i,0]))))
            l=q['leg'][0 if sd>0 else 1] if isinstance(q['leg'],list) else q['leg']; out+=s.leg(l,sd,B)[1]
        return out
    def frames(s,q):
        """World frames: rotation, origin in metres."""
        R=q['R']; at=np.array(q.get('at',[0,0,0]),float); k=s.S['scale']; return [(R@Rk,R@o*k+at) for Rk,o in s.bodyframes(q)]
    def stand(s,**k):
        q=s.S['stand']; R=rx(-q['pitch']); p=dict(R=R,neck=q['neck'],head=q['head'],pull=.22,wing=dict(fold=1.,roll=1.),leg=dict(q['legs']),tail=-3,fan=0.); p.update(k)
        ft=s.leg(p['leg'],1,R.T)[0][3]; p['at']=[0,(s.S['leg']['sole']-(R@ft)[1])*s.S['scale'],0]; return p

    # --- mesh, in the body frame of the rest pose -------------------------
    def put(s,part,P,uv,wt,wrap=False,flip=False,cap=False):
        """P n x k grid; wt: list of (bone, weight) for the whole piece, or one list per row, or one per point."""
        n,k,_=P.shape; q=s.parts.setdefault(part,dict(P=[],uv=[],f=[],w=[],n=0)); b=q['n']; q['P'].append(P.reshape(-1,3)); q['uv'].append(np.asarray(uv,float).reshape(-1,2)); q['n']+=n*k
        q['w']+=([wt]*(n*k) if isinstance(wt[0],tuple) else [x for x in wt for _ in range(k)] if len(wt)==n and n*k!=n else list(wt))
        for i in range(n-1):
            for j in range(k if wrap else k-1):
                a,c,d,e=b+i*k+j,b+i*k+(j+1)%k,b+(i+1)*k+(j+1)%k,b+(i+1)*k+j; q['f']+=[(a,d,c),(a,e,d)] if flip else [(a,c,d),(a,d,e)]
        if cap:
            for j in range(1,k-1): a=b+(n-1)*k; q['f'].append((a,a+j+1,a+j) if flip else (a,a+j,a+j+1))
    def blade(s,part,cell,o,R,L,W,wt,vane=.5,slot=0.,tip=1.,bend=.05,n=5,k=3,cup=.10,mir=None,under=False):
        P=feather(L,W,vane,slot,tip,bend,n,cup)[:,::(1 if k==5 else 2)]; full=feather(L,W,vane,0.,tip,bend,n,cup)[:,::(1 if k==5 else 2)]
        t=full[:,k//2,2]/L; u=full[:,:,0]/(W*np.where(np.arange(k)>k//2,vane,1-vane)); c=CELL[cell]; g=P@R.T+o; m=.04
        uv=np.stack([(c%4+m+(1-2*m)*(.5+.5*np.where(slot>0,P[:,:,0]/(W*np.where(np.arange(k)>k//2,vane,1-vane)),u)))/4,1-(c//4+m+(1-2*m)*np.repeat(t[:,None],k,1))/4],-1)
        f=mir is not None and mir[0]<0; s.put(part,g*(mir if mir is not None else 1),uv,wt,flip=f^under)
    def tubes(s,part,P,r,wt,n=10,uv=(.5,.5),smooth=1):
        """Closed tube along P; wt one list per given station (nearest one is used after smoothing)."""
        m=len(P); Q=spline(np.c_[P,r],smooth) if smooth>1 else np.c_[P,r]; r=np.abs(Q[:,3]); Q=Q[:,:3]; T=np.gradient(Q,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; th=np.linspace(0,2*np.pi,n,endpoint=False)[:,None]; G=[]
        for p,t,k in zip(Q,T,r): a=unit(np.array([1.,0,0])-t*t[0]); b=np.cross(t,a); G.append(p+k*(np.cos(th)*a+np.sin(th)*b))
        G=np.array(G); w=[wt(i/(len(G)-1)) for i in range(len(G))]; s.put(part,G,np.broadcast_to(uv,(len(G)*n,2)),w,wrap=True,cap=True); return G,w
    def shingle(s,Q,W,size,way,cell,start,seed=3,lift=8.,lay=.40,avoid=(),wide=.72):
        n,k,_=Q.shape; rg=Rand(seed)
        for i in range(start,n-1):
            L=size(i); c=Q[i].mean(0); m=int(np.clip(np.floor(2*np.pi*np.linalg.norm(Q[i]-c,axis=1).mean()/(L*lay)+.5),10,46))
            for j in range(m):
                e=[rg.n() for _ in range(3)]; u=((j+.5*(i%2))/m*k)%k; a=int(u); b=(a+1)%k; w=u-a; at=lambda q:Q[q,a]*(1-w)+Q[q,b]*w; p=at(i)
                if any(np.linalg.norm(p-q)<d for q,d in avoid): continue
                z=unit(at(i+way)-at(i-way)); x=Q[i,b]-Q[i,a]; y=unit(np.cross(z,x))
                if y@(p-c)<0: y=-y
                x=np.cross(y,z); z=axis(y,e[0]*4)@axis(x,-lift+e[1]*1.6)@z; x=unit(np.cross(y,z)); y=np.cross(z,x); s.blade('Feathers',cell(i,u/k),p-y*L*.012,np.c_[x,y,z],L*(1+e[2]*.06),L*wide,W[i][a if isinstance(W[i][0],list) else slice(None)],tip=1.2,bend=.10,cup=.14)
    def build(s):
        S=s.S; G=S['leg']; s.parts={}; nm,_=s.names(); I={x:i for i,x in enumerate(nm)}; q=s.stand(); s.rest=q; F=s.bodyframes(q); fr=s.chain(neck=q['neck'],head=q['head'],pull=q['pull']); rg=Rand(7); wk=S['width']**.5
        name=[k for k,v in (('hawk',HAWK),('crow',CROW),('owl',OWL),('gull',GULL),('duck',DUCK)) if v is S][0]
        z0,z1,y0,y1={'hawk':(.098,.208,-.045,.065),'crow':(.110,.235,-.0525,.0725),'owl':(.110,.235,-.0525,.0725),'gull':(.110,.235,-.0525,.0725),'duck':(.110,.235,-.0525,.0725)}[name]
        view=lambda P:np.stack([np.clip((z1-P[...,2])/(z1-z0),.002,.998),np.clip((P[...,1]-y0)/(y1-y0),.002,.998)],-1)
        # trunk, neck and head
        NA=96; r=spline(S['trunk'],6); a=np.linspace(0,2*np.pi,NA,endpoint=False); c,sn=np.cos(a),np.sin(a); e=.92
        P0=np.stack([np.stack([p[4]*np.sign(sn)*np.abs(sn)**e,p[1]+np.where(c>0,p[2],p[3])*np.sign(c)*np.abs(c)**e,np.full(NA,p[0])],1) for p in r]); P=s.skull(P0)
        def nw(z):
            Z=S['neck']; c_=[sm((z-(Z[k]-.020))/.040) for k in range(4)]; w=[1-c_[0]]+[c_[k]*(1-c_[k+1]) for k in range(3)]+[c_[3]]; o=sorted(range(5),key=lambda k:(-w[k],k))[:4]; t=sum(w[k] for k in o); return [(1+k,w[k]/t) for k in o if w[k]>1e-6]
        def bent(P):
            out=np.zeros_like(P); f=[(np.eye(3),np.zeros(3),np.zeros(3))]+fr[1:]
            for ix in np.ndindex(P.shape[:-1]): out[ix]=sum(w*(f[k-1][0]@(P[ix]-f[k-1][1])+f[k-1][2]) for k,w in nw(P[ix][2]))
            return out
        W=[nw(p[0]) for p in r]; Q=bent(P); s.put('Body',Q,view(s.unroll(P0)),W,wrap=True,cap=True); Rh,rh,oh=fr[4]; hd=lambda P:(P-rh)@Rh.T+oh; HE=[(I['head'],1.)]
        eye=np.array(S['eye'][0]); er=S['eye'][1]; line=S['color']['line']>0; T=np.array(S['trunk'])
        def coat(i,u):
            z=T_[i]; w=1-abs(2*u-1); side=(w-.44)/.14
            if side>.5: return 'breast' if z<.110 or line else 'nape'
            return 'nape' if z>.080 else 'flank' if side>.05 and line else 'back'
        st=3; keep=int(np.sum(r[::st,0]<S['feathers_to'])); T_=r[::st,0]; s.shingle(Q[::st][:keep],W[::st],lambda i:float(np.interp(T_[i],[-.12,-.05,.03,.09,.13],[.030,.034,.032,.024,.0145])),-1,coat,1,avoid=[(hd(eye*[d,1,1]),er*1.12) for d in (1,-1)])
        # bill
        b=S['bill']; org=np.array([0,b['y'],b['z']]); th=np.linspace(0,np.pi,17); co,si=np.cos(th),np.sin(th); pw=lambda x,k:np.sign(x)*np.abs(x)**k
        U,B_,w_=(spline(np.array(x,float).reshape(len(x),-1),4)*b['size'] for x in (b['top'],b['cut'],b['w'])); P=np.stack([np.stack([wi[0]*pw(co,.72),bo[1]+(to[1]-bo[1])*si**.90,bo[0]+(to[0]-bo[0])*si**.90],1) for to,bo,wi in zip(U,B_,w_)])+org; s.put('Bill',hd(P),view(P),HE,wrap=True,cap=True)
        V,vw=(spline(np.array(x,float).reshape(len(x),-1),4)*b['size'] for x in (b['under'],b['uw'])); k_=int(np.argmax(B_[:,0]))+1; cy=np.interp(V[:,0],B_[:k_,0],B_[:k_,1])-.0003
        P=np.stack([np.stack([wi[0]*pw(co,.8),c0+(uo[1]-c0)*si**.85,np.full(17,uo[0])],1) for uo,wi,c0 in zip(V,vw,cy)])+org; s.put('Bill',hd(P),view(P),[(I['jaw'],1.)],wrap=True,cap=True,flip=True)
        # eyes and lids
        yel=view(np.array(s.gape(.12))); dark=view(eye)
        aim=S.get('eye_aim',(.93,.02,.36))
        for sd,d in ((1,'left_'),(-1,'right_')):
            o=eye*[sd,1,1]; ax=unit(np.array([aim[0]*sd,aim[1],aim[2]])); e1=unit(np.cross([0,1,0],ax)); e2=np.cross(ax,e1); t=np.linspace(0,np.pi,17); ph=np.linspace(0,2*np.pi,20,endpoint=False)
            P=np.array([[o+er*(np.cos(x)*ax+np.sin(x)*(np.cos(y)*e1+np.sin(y)*e2)) for y in ph] for x in t]); k_=np.where(t<np.pi/2,np.minimum(np.sin(np.minimum(t,np.pi/2))/np.sin(np.radians(74)),1.035),1.035); uv=np.array([[(.5+.48*kk*np.cos(y),.5+.48*kk*np.sin(y)) for y in ph] for kk in k_]); s.put('Eyes',hd(P),uv,HE,wrap=True)
            if S.get('facial_disc',0):
                nr_d=10; n_a=28; dc=o+ax*(er*.58); u_d=np.linspace(0.,1.,nr_d)[:,None]; rd=er*(1.08+1.52*u_d); ad=np.linspace(0,2*np.pi,n_a,endpoint=False)[None]
                dish=-.0030*np.sin(np.pi*u_d)-.0062*(u_d**2.0)-.0032*np.maximum(0.,np.cos(ad)*sd)*(u_d**1.4)
                D=dc+rd[...,None]*(np.cos(ad)[...,None]*e1+np.sin(ad)[...,None]*e2)+ax*dish[...,None]
                s.put('Body',hd(D),view(D),HE,wrap=True); continue
            for av,am,bn in (((-.33*sd,.93,.10),76 if S['brow'] else 72,'lid.upper'),((-.33*sd,-.93,-.08),73,'lid.lower')):
                av=unit(np.array(av)); u1=unit(np.cross(av,[0,0,1])); u2=np.cross(av,u1); tl=np.radians(np.r_[np.linspace(0,am*.93,8),am*.955,am*.97,am]); rad=er*np.interp(tl/tl[-1],[0,.96,1],[1.05,1.045,1.01])
                P=np.array([[o+R_*(np.cos(x)*av+np.sin(x)*(np.cos(y)*u1+np.sin(y)*u2)) for y in ph] for x,R_ in zip(tl,rad)]); uv=np.array([[yel if i>=9 and S['cere'] else dark]*20 for i in range(len(tl))]); s.put('Body',hd(P),uv,[(I[d+bn],1.)],wrap=True)
        # wings
        wq=s.wing(fold=1.,roll=1.); fo=wq['feathers']; nI=len(S['tertials'])+len(S['secondaries'])
        def nodes(row,v):                                          # weights of a point of the covert sheet on its 15 bones
            i=min(int(np.searchsorted(VN,v,side='right'))-1,3); a_=(v-VN[i])/(VN[i+1]-VN[i]); j=0 if row<3.5 else 1; b_=(row-RN[j])/3.5; w=[('covert.%02d'%(5*(j+y)+i+x),(b_ if y else 1-b_)*(a_ if x else 1-a_)) for y in (0,1) for x in (0,1)]; return [x for x in w if x[1]>1e-6]
        deep=lambda v:.0085*(1-.62*(.96*v+.03))*2.05+.0022          # from the covert sheet to the underside of the open wing
        for sd,d in ((1,'left_'),(-1,'right_')):
            mir=np.array([sd,1.,1.]); jr=Rand(3); B0=lambda x:I[d+x]
            for n_,x in enumerate(fo):
                wt=[(B0('feather.%02d'%n_),1.)]; P_=x['kind']=='P'; kw=dict(vane=x['vane'],slot=x['slot'],tip=.75 if P_ else 1.,bend=.06 if P_ else .045,n=11,k=5,mir=mir); s.blade('Feathers','flight',x['o'],x['R'],x['L'],x['W'],wt,**kw); s.blade('Feathers','flight_under',x['o']-x['R'][:,1]*.0004,x['R'],x['L'],x['W'],wt,under=True,**kw)
            for row in range(2):
                for n_,x in enumerate(fo):
                    if x['kind']!='P': m=n_/(nI-1); k0=.03+.88*m; L=(.074,.047)[row]; D=(.070,.057)[row]; lv=(.0052,.0066)[row]; Wd=(.0235,.0205)[row]
                    else: m=x['i']/9; k0=.84+.15*m; L=(.060,.034)[row]; D=(.074,.060)[row]; lv=(.0010,.0030)[row]-.0012*m; Wd=(.0170,.0150)[row]
                    L*=wk*(1+(jr.u()*2-1)*.05); o,R=s.lay(k0,s.front(k0)-D,k0+(.45-k0)*.12+(jr.u()*2-1)*.008,L,lv-.002-.0016*m,lv+.0008-.0016*m); s.blade('Feathers','greater' if row==0 or x['kind']=='P' else 'covert',o,R,L,Wd*wk,[(B0('feather.%02d'%n_),1.)],vane=.45,tip=1.3,bend=.07,n=7,k=5,mir=mir); s.blade('Feathers','wing_under',o-R[:,1]*.0004,R,L,Wd*wk,[(B0('feather.%02d'%n_),1.)],vane=.45,tip=1.3,bend=.07,n=7,k=5,mir=mir,under=True)
            for row in range(8):
                for c_ in range(15):
                    v=(c_+.5*(row%2))/14.5; L=LEN[row]*wk*(1+(jr.u()*2-1)*.07); o,R=s.shield(row,v,L,c_%2,(jr.u()*2-1)*.012)
                    wt=[(B0(x),g) for x,g in nodes(row,v)]; s.blade('Feathers','margin' if row==0 and v>.35 and S['cere'] else 'covert',o,R,L,(.0112+.0009*row)*wk,wt,tip=1.1,bend=.09,n=6,mir=mir); s.blade('Feathers','wing_under',o-R[:,1]*.0004,R,L,(.0112+.0009*row)*wk,wt,tip=1.1,bend=.09,n=6,mir=mir,under=True)
            g=[]; ww=[]                                            # skin fold: a flat sleeve under the covert sheet
            for v in np.linspace(0,1,20):
                ring=[]
                for r_,z_ in ((.2,.35),(2,.15),(4.5,.15),(6.6,.4),(6.6,.7),(4.5,.85),(2,.85),(.2,.7)): o,R=s.shield(r_,v,.02); ring.append((o-R[:,1]*deep(v)*z_)*mir); ww.append([(B0(x),y) for x,y in nodes(r_,v)])
                g.append(ring)
            cu=CELL['covert']; s.put('Feathers',np.array(g),np.broadcast_to([(cu%4+.3)/4,1-(cu//4+.3)/4],(160,2)),ww,wrap=True,cap=True,flip=sd>0)
            for row in range(5):                                   # under-wing coverts
                for c_ in range(16):
                    v=min((c_+.5*(row%2))/15.5,1.); r_=1.4+1.4*row; Lu=(.040-.014*v)*wk; o,R=s.shield(r_,v,Lu); s.blade('Feathers','wing_under',o-R[:,1]*(deep(v)+.0006*(4-row)),np.c_[-R[:,0],-R[:,1],R[:,2]],Lu,(.0230-.005*v)*wk,[(B0(x),y) for x,y in nodes(r_,v)],tip=1.1,bend=.08,mir=mir)
            for i in range(9):                                     # scapulars
                for j in range(6):
                    k=(j+.5*(i%2))/5.5; a_=np.radians(14+58*k); L=np.interp(i,[0,3,8],[.030,.044,.050])*(1-.25*k*(i/8)); zz=.078-.0135*i-.012*k; ex,ey=np.interp(zz,[-.06,.0,.08],[.046,.056,.049])+.015*k**.7+.001,np.interp(zz,[-.06,.0,.08],[.036,.0435,.041])+.0015+.004*k
                    o=np.array([ex*np.sin(a_),ey*np.cos(a_)+.001,zz]); nn=unit(np.array([np.sin(a_)/ex,np.cos(a_)/ey,0])); z=np.array([.10-.22*k+rg.n()*.04,-.02,-1.]); z=unit(z-nn*(z@nn)); x=np.cross(nn,z); z=axis(x,-3.5+3*k+rg.n())@z; y=np.cross(z,x); q_=float(sm(k*1.2)); s.blade('Feathers','scapular',o,np.c_[x,y,z],L,.026,[(I['body'],1-q_),(B0('scapular'),q_)] if 0<q_<1 else [(B0('scapular') if q_>=1 else I['body'],1.)],tip=1.1,bend=.06,n=6,cup=.14,mir=mir)
            for i,L in enumerate(S['tail'][::-1]):                  # tail and its coverts
                Rt,ot=F[I['left_tail.%d'%i]]; wt=[(B0('tail.%d'%i),1.)]; kw=dict(vane=.45,tip=1.15,bend=.02,n=9,k=5,mir=mir); s.blade('Feathers','tail',ot,Rt,L,.0300*S['tail_width'],wt,**kw); s.blade('Feathers','tail_under',ot-Rt[:,1]*.0004,Rt,L,.0300*S['tail_width'],wt,under=True,**kw)
                for u,LL in ((0,.075),(1,.050)):
                    for ud in (1,-1): R=Rt if ud>0 else np.c_[-Rt[:,0],-Rt[:,1],Rt[:,2]]; s.blade('Feathers',('scapular' if u else 'tail') if ud>0 else 'belly',ot+np.array([.0008*i,(.006+.0035*u-.0007*i)*ud,.010+.012*u]),R,LL,.030,wt,tip=1.1,bend=.04,n=6,mir=mir)
            (h,kn,an,ft),_=s.leg(q['leg'],1,q['R'].T); th_,sh,ta=[(B0('leg.'+x),1.) for x in ('thigh','shin','tarsus')]; two=lambda a_,b_,t:[(a_[0],1-t),(b_[0],t)] if 0<t<1 else [a_ if t<=0 else b_]
            wl=lambda u:two(th_,sh,float(sm((u*5-.6)/.8))); leg=np.array([lerp(h,kn,.5),kn,lerp(kn,an,.3),lerp(kn,an,.6),lerp(kn,an,.86),an]); rad=np.array([.020*G['thigh'],.0225*G['thigh'],.0190*G['thigh'],.0128*G['thigh'],.0072*1.05*G['thick']**.5,.0045*1.05*G['thick']**.5])
            tuv=lambda x:[(CELL[x]%4+.3)/4,1-(CELL[x]//4+.3)/4]; Q_,w_=s.tubes('Feathers',leg*mir,rad,wl,14,tuv('thigh'),4); N=len(Q_); s.shingle(Q_,w_,lambda i:float(np.interp(i,[0,N*.4,N-1],[.019,.026,.011])),1,lambda i,u:'thigh',max(2,int(N*(.06 if G['boot'] else .24))))
            wa=lambda u:two(sh,ta,float(sm((u*5-.6)/.8))); s.tubes('Legs',np.array([lerp(kn,an,.90),an,lerp(an,ft,.15),lerp(an,ft,.5),lerp(an,ft,.88),ft])*mir,np.array([.0034,.0042,.0031,.0027,.0030,.0036])*G['thick'],wa,10)
            if G['boot']:
                hb=G['boot']>1.5; br=[.022,.020,.016,.013,.0095] if hb else [.0100,.0088,.0074,.0070,.0052]
                Q_,w_=s.tubes('Feathers',np.array([lerp(kn,an,.86),an,lerp(an,ft,.35),lerp(an,ft,.72),lerp(an,ft,.98 if hb else .95)])*mir,br,lambda u:two(sh,ta,float(sm((u*4-.6)/.8))),12,tuv('boot'),4); N=len(Q_); s.shingle(Q_,w_,lambda i:float(np.interp(i,[0,N-1],[.022 if hb else .017,.011 if hb else .009])),1,lambda i,u:'boot',1)
            so,tr=G['sole'],G['toe']; toe_lines=[]
            for ti,L in enumerate(G['toes']):
                R1,o1=F[I['left_toe.%d.1'%ti]]; h_=np.array([[0,so],[.16,so*1.02],[.40,tr*1.18],[.62,tr*1.02],[.84,tr*.90],[1.,tr*.92]])*[L,1]-[0,so]; fine=spline(np.array([o1+R1@np.array([0,y,z]) for z,y in h_]),7); u=np.linspace(0,1,len(fine)); rd=tr*np.interp(u,[0,.2,.5,1],[1.25,1.10,.98,.80])
                for kn_ in (.30,.58,.84): rd=rd*(1+.13*np.exp(-((u-kn_)/.055)**2))
                rd=rd*(1+.014*np.sign(np.sin(u*np.pi*22+1e-9))); rd[-1]*=.80; t1,t2=(B0('toe.%d.1'%ti),1.),(B0('toe.%d.2'%ti),1.); s.tubes('Legs',fine*mir,rd,lambda x:two(t1,t2,float(sm((x-.33)/.14))),12)
                nl=8; tl=G['talon']*(1.12 if ti<2 else .92); a0=np.arctan2(h_[5,1]-h_[4,1],h_[5,0]-h_[4,0])+np.radians(16); c_=[fine[-1]+R1@np.array([0,tr*.22,-tr*.35])]
                for x in a0-np.radians(np.linspace(0,86,nl)): c_.append(c_[-1]+R1@np.array([0,np.sin(x),np.cos(x)])*tl/nl)
                s.tubes('Claws',np.array(c_)*mir,tr*.74*(1-np.linspace(0,1,nl+1)**1.25)+.00012,lambda x:[t2],8); toe_lines.append(fine*mir)
            if G.get('web',0)>0 and len(toe_lines)>=4:
                bup=q['R'].T[:,1]*mir*(tr*.35)
                for a_i,b_i in ((1,2),(2,3)):
                    la,lb=toe_lines[a_i],toe_lines[b_i]; nw=10; idx=np.round(np.linspace(0,len(la)-1,nw)).astype(int)
                    pa,pb=la[idx],lb[idx]; mid=.5*(pa+pb)-bup
                    s.put('Legs',np.stack([pa,mid,pb],axis=1),np.broadcast_to((.5,.5),(nw*3,2)),[ta],flip=(sd<0))
        # to metres in the world, with normals
        R=q['R']; at=np.array(q['at']); out={}
        for k,x in s.parts.items():
            P=np.vstack(x['P'])@R.T*S['scale']+at; f=np.array(x['f']); n=np.zeros_like(P); m=np.cross(P[f[:,1]]-P[f[:,0]],P[f[:,2]]-P[f[:,0]]); [np.add.at(n,f[:,i],m) for i in range(3)]; out[k]=dict(P=P,N=n/(np.linalg.norm(n,axis=1)[:,None]+1e-20),uv=np.vstack(x['uv']),f=f,w=x['w'])
        return out
def skin(parts,F0,F1):
    """Linear blend skinning, as the engine does it."""
    M=[(b[0]@a[0].T,b[1]-b[0]@a[0].T@a[1]) for a,b in zip(F0,F1)]; R=np.array([m[0] for m in M]); T=np.array([m[1] for m in M]); out={}
    for k,x in parts.items():
        i=np.array([[w[j][0] if j<len(w) else 0 for j in range(4)] for w in x['w']]); g=np.array([[w[j][1] if j<len(w) else 0. for j in range(4)] for w in x['w']]); out[k]=sum(g[:,j:j+1]*(np.einsum('nij,nj->ni',R[i[:,j]],x['P'])+T[i[:,j]]) for j in range(4))
    return out
if __name__=='__main__':
    for S in (HAWK,CROW):
        b=BirdRig(S); p=b.build(); n,_=b.names(); print(len(n),'bones',{k:len(v['f']) for k,v in p.items()},sum(len(v['f']) for v in p.values()),'triangles')
        for k,v in p.items(): assert len(v['w'])==len(v['P'])==len(v['uv']),k; assert max(abs(sum(y for _,y in w)-1) for w in v['w'])<1e-6; assert len(b.bodyframes(b.rest))==len(n)
