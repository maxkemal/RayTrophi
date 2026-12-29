"""Bird family reference: skeleton, folding wing with one bone per flight feather, body and feathers.

Body frame: x left, y up, z forward, metres, flight attitude. Wing plane axes: U outward, F forward, D dorsal.
"""
import numpy as np

CROW = dict(
    # z, centre y, half height above, half height below, half width
    trunk=[[-.124,.005,.005,.005,.009],[-.110,.005,.012,.013,.019],[-.087,.002,.023,.028,.032],[-.055,.000,.034,.045,.044],
           [-.018,.000,.041,.057,.0515],[.020,.000,.0435,.059,.054],[.052,.002,.0425,.054,.0515],[.078,.005,.0395,.046,.0465],
           [.098,.008,.0360,.0385,.0410],[.116,.011,.0325,.0325,.0355],[.132,.0125,.0300,.0285,.0315],[.146,.0130,.0282,.0262,.0288],
           [.159,.0125,.0245,.0235,.0252],[.170,.0110,.0190,.0190,.0200],[.179,.0092,.0138,.0142,.0135],[.185,.0080,.0095,.0102,.0085]],
    neck=[.082,.102,.120,.138], head_y=.010,
    # bill outline from its root: z forward, y up; top = culmen, cut = edge of the upper bill, w = half width
    bill=dict(z=.172, y=.0072, size=1., top=[[0,.0118],[.012,.0116],[.024,.0102],[.036,.0072],[.046,.0030],[.0530,-.0022],[.0562,-.0056]],
              cut=[[0,.0002],[.012,-.0002],[.024,-.0006],[.036,-.0014],[.046,-.0030],[.0530,-.0050],[.0560,-.0062]], w=[.0098,.0090,.0074,.0055,.0036,.0019,.0004],
              under=[[0,-.0088],[.012,-.0092],[.024,-.0082],[.036,-.0066],[.046,-.0056],[.0525,-.0056]], uw=[.0090,.0082,.0066,.0046,.0026,.0005]),
    eye=([.0232,.0180,.1575],.0052),
    shoulder=[.030,.020,.056], shoulder_folded=[.0540,.027,.058],
    arm=(.062,.077,.046,.032),
    spread=(-24,22,-6,-14), folded=(-97,50,-93,-94),
    primaries=[.150,.157,.168,.188,.216,.240,.252,.246,.220,.160],
    secondaries=[.146,.145,.144,.143,.142,.140,.137,.133], tertials=[.122,.104,.086],
    tail=[.160,.163,.165,.166,.167,.168], tail_root=[0,.006,-.112],
    leg=dict(hip=[.023,-.004,-.034], femur=.046, tibia=.080, tarsus=.060, toes=(.028,.036,.046,.036), thick=1., claw=1., thigh=.86, splay=0., boot=0., sole=.0036, toe=.0030, spread=(180,-26,2,30), talon=.0115),
    width=1., slot=.44, cere=0., feathers_to=.128, brow=0., tail_width=1., scale=1.,
    stand=dict(pitch=32, neck=(14,0,-20), head=-24, legs=dict(hip=70,knee=-34,ankle=24,foot=0,curl=0)),
    fly=dict(amp=1., fan=.22, glide_fan=.35, dihedral=7, tips=2),
    color=dict(back=(.022,.024,.031), belly=(.020,.021,.026), head=(.022,.024,.030), covert=(.022,.024,.034), flight=(.018,.020,.030), under=(.024,.026,.034), fringe=(.040,.044,.062),
               bill=(.020,.020,.021), leg=(.022,.022,.023), cere=(.02,.02,.021), iris=(.030,.016,.008), dark=(.012,.012,.016), streak=0., bar=0., fringe_w=.25, tail=(.018,.020,.030), tail_bar=0., thigh=(.022,.024,.031), thigh_bar=0., edge=(.022,.024,.034), spot=0., mark=(.012,.012,.016), bar_w=0., line=0.))

# Buzzard, drawn in crow-sized units (same body length) and scaled up at the end.
HAWK = dict(CROW,
    trunk=[[-.124,.006,.006,.006,.012],[-.110,.006,.014,.015,.024],[-.087,.003,.026,.031,.038],[-.055,.000,.037,.047,.050],
           [-.018,.000,.045,.059,.0580],[.020,.001,.0480,.0610,.0610],[.052,.003,.0470,.056,.0585],[.078,.007,.0430,.0480,.0520],
           [.098,.011,.0385,.0410,.0455],[.116,.015,.0350,.0360,.0405],[.132,.0172,.0325,.0325,.0372],[.146,.0168,.0315,.0300,.0350],
           [.158,.0152,.0285,.0258,.0305],[.168,.0132,.0232,.0210,.0236],[.176,.0112,.0158,.0148,.0138],[.183,.0102,.0112,.0122,.0090]],
    bill=dict(z=.1795, y=.0026, size=.90, top=[[0,.0216],[.0060,.0207],[.0120,.0180],[.0180,.0131],[.0225,.0068],[.0250,.0000],[.0256,-.0060],[.0246,-.0112],[.0228,-.0152]],
              cut=[[0,.0010],[.0050,.0004],[.0100,-.0006],[.0145,-.0011],[.0175,-.0022],[.0190,-.0050],[.0200,-.0085],[.0210,-.0122],[.0222,-.0153]], w=[.0100,.0096,.0088,.0076,.0061,.0046,.0034,.0021,.0005],
              under=[[0,-.0062],[.0050,-.0066],[.0100,-.0062],[.0140,-.0046],[.0164,-.0026]], uw=[.0090,.0085,.0075,.0054,.0018]), cere=1., brow=1.5,
    eye=([.0234,.0208,.1560],.0084), shoulder=[.034,.022,.054], shoulder_folded=[.0640,.030,.060],
    arm=(.090,.100,.050,.036), spread=(-20,18,-4,-12), folded=(-99,55,-93,-94),
    primaries=[.166,.170,.178,.194,.216,.238,.252,.252,.232,.180],
    secondaries=[.166,.166,.165,.164,.163,.162,.160,.158,.156,.153,.149], tertials=[.142,.128,.110,.088],
    tail=[.166,.171,.174,.176,.177,.178], tail_width=1.35, width=1.22, slot=.50, scale=1.15,
    leg=dict(hip=[.030,-.006,-.030], femur=.050, tibia=.084, tarsus=.050, toes=(.027,.030,.041,.034), thick=1.85, claw=1.5, thigh=1.0, splay=.016, boot=1., sole=.0062, toe=.0043, spread=(180,-36,2,38), talon=.0172),
    stand=dict(pitch=42, neck=(10,-4,-20), head=-28, legs=dict(hip=66,knee=-26,ankle=12,foot=0,curl=0)),
    fly=dict(amp=.72, fan=.45, glide_fan=.95, dihedral=9, tips=6),
    color=dict(back=(.115,.045,.022), belly=(.66,.54,.39), head=(.120,.078,.052), covert=(.270,.092,.034), flight=(.050,.043,.042), under=(.70,.65,.58), fringe=(.40,.170,.075),
               bill=(.030,.032,.040), leg=(.80,.40,.010), cere=(.86,.52,.012), iris=(.34,.31,.27), dark=(.016,.011,.009), streak=.95, bar=.9, bar_w=.30, fringe_w=.70,
               tail=(.52,.44,.36), tail_bar=.28, thigh=(.250,.088,.034), thigh_bar=.85, edge=(.66,.56,.44), spot=.95, mark=(.170,.055,.018), line=1.))

# Tawny Owl (Strix aluco): body 0.38 m, wingspan 0.94 m, mass 0.475 kg, bill 0.020 m, tarsus 0.038 m.
# Round wide head (>=75% shoulder width), hidden neck, twin facial discs with dark rim,
# large forward-facing eyes (~19% head width), short hooked downward bill, short tail & feathered legs.
OWL = dict(CROW,
    trunk=[[-.104,.004,.008,.010,.020],[-.088,.004,.022,.028,.038],[-.068,.002,.038,.052,.058],[-.042,.000,.052,.068,.076],
           [-.012,.000,.060,.076,.088],[.020,.004,.062,.074,.091],[.052,.008,.060,.068,.088],[.080,.012,.056,.060,.080],
           [.102,.016,.052,.054,.072],[.120,.019,.052,.052,.070],[.136,.021,.052,.050,.070],[.150,.022,.051,.048,.068],
           [.162,.022,.047,.044,.062],[.170,.021,.040,.038,.052],[.176,.020,.029,.028,.038],[.180,.019,.016,.016,.022]],
    neck=[.094,.112,.128,.144], head_y=.022,
    bill=dict(z=.176, y=.007, size=.74, top=[[0,.014],[.004,.013],[.008,.010],[.012,.005],[.015,-.002],[.017,-.010],[.016,-.016]],
              cut=[[0,.000],[.004,-.001],[.008,-.003],[.012,-.007],[.015,-.012],[.016,-.016],[.0158,-.0168]], w=[.007,.0064,.0052,.0038,.0024,.0012,.0004],
              under=[[0,-.005],[.004,-.0055],[.008,-.005],[.012,-.0035]], uw=[.0062,.0055,.0040,.0016]),
    cere=.4, brow=0., facial_disc=1., eye_aim=(.06, .00, .998),
    eye=([.0265,.0255,.1735],.0124), shoulder=[.050,.024,.052], shoulder_folded=[.090,.028,.056],
    arm=(.090,.108,.052,.036), spread=(-20,18,-4,-10), folded=(-98,54,-93,-94),
    primaries=[.128,.134,.144,.156,.170,.182,.188,.185,.170,.140],
    secondaries=[.134,.134,.133,.132,.130,.128,.126,.124,.121,.118,.114], tertials=[.108,.096,.082],
    tail=[.106,.110,.113,.115,.116,.117], tail_width=1.35, width=1.40, slot=.22, scale=.96,
    leg=dict(hip=[.036,-.004,-.022], femur=.038, tibia=.046, tarsus=.028, toes=(.024,.028,.035,.030), thick=1.7, claw=1.4, thigh=2.0, splay=.012, boot=2.0, sole=.0055, toe=.0040, spread=(180,-36,2,38), talon=.015),
    stand=dict(pitch=62, neck=(4,-2,-10), head=-48, legs=dict(hip=72,knee=-22,ankle=8,foot=0,curl=0)),
    fly=dict(amp=.88, fan=.35, glide_fan=.65, dihedral=6, tips=3),
    color=dict(back=(.20,.12,.07), belly=(.66,.58,.46), head=(.24,.15,.09), covert=(.26,.16,.09), flight=(.15,.10,.06), under=(.70,.62,.50), fringe=(.42,.29,.18),
               bill=(.48,.43,.28), leg=(.58,.50,.40), cere=(.38,.30,.22), iris=(.02,.015,.012), dark=(.05,.03,.018), streak=.90, bar=.85, bar_w=.32, fringe_w=.55,
               tail=(.24,.15,.09), tail_bar=.65, thigh=(.64,.56,.44), thigh_bar=.35, edge=(.56,.46,.35), spot=.85, mark=(.14,.08,.04), line=0.))

# Herring Gull (Larus argentatus): body 0.60 m, wingspan 1.44 m (span/body ~2.4), mass 1.05 kg, bill 0.054 m, tarsus 0.064 m.
# Slender hooked bill with red gonys spot, long narrow wings with black outer primary tips only, webbed feet.
GULL = dict(CROW,
    trunk=[[-.126,.004,.005,.005,.009],[-.112,.004,.012,.013,.019],[-.088,.002,.024,.029,.033],[-.056,.000,.035,.046,.045],
           [-.018,.000,.042,.058,.052],[.020,.000,.044,.060,.054],[.054,.002,.042,.054,.051],[.080,.006,.038,.046,.046],
           [.102,.010,.034,.038,.040],[.122,.014,.030,.032,.034],[.140,.016,.028,.028,.030],[.156,.016,.027,.026,.028],
           [.170,.014,.024,.023,.024],[.182,.012,.019,.018,.019],[.191,.010,.013,.013,.013],[.198,.008,.009,.009,.008]],
    neck=[.086,.108,.130,.152], head_y=.012,
    bill=dict(z=.188, y=.007, size=1.02, top=[[0,.0072],[.014,.0070],[.028,.0066],[.040,.0056],[.048,.0032],[.0525,-.0012],[.0545,-.0052]],
              cut=[[0,.0002],[.014,.0000],[.028,-.0002],[.040,-.0008],[.048,-.0022],[.0525,-.0054],[.0545,-.0060]], w=[.0072,.0066,.0056,.0044,.0030,.0016,.0004],
              under=[[0,-.0048],[.014,-.0050],[.028,-.0048],[.040,-.0054],[.048,-.0034]], uw=[.0066,.0060,.0048,.0034,.0014]),
    gonys_spot=1., wingtip_black=5,
    eye=([.0215,.0185,.170],.0056), shoulder=[.032,.020,.056], shoulder_folded=[.056,.027,.058],
    arm=(.118,.150,.076,.058), spread=(-16,14,-2,-8), folded=(-98,52,-93,-94),
    primaries=[.142,.150,.162,.182,.208,.236,.264,.282,.272,.225],
    secondaries=[.134,.134,.133,.132,.131,.130,.128,.126,.124,.121,.118], tertials=[.112,.098,.082],
    tail=[.148,.150,.152,.153,.154,.155], tail_width=1.05, width=.84, slot=.10, scale=1.24,
    leg=dict(hip=[.024,-.005,-.032], femur=.048, tibia=.082, tarsus=.064, toes=(.022,.038,.046,.038), thick=1.0, claw=.7, thigh=.85, splay=.006, boot=0., sole=.0034, toe=.0030, spread=(180,-34,0,34), talon=.0075, web=1.0),
    stand=dict(pitch=24, neck=(16,0,-18), head=-20, legs=dict(hip=72,knee=-32,ankle=22,foot=0,curl=0)),
    fly=dict(amp=.80, fan=.20, glide_fan=.40, dihedral=6, tips=4),
    color=dict(back=(.48,.51,.56), belly=(.93,.93,.93), head=(.95,.95,.95), covert=(.50,.53,.58), flight=(.04,.04,.05), under=(.91,.91,.92), fringe=(.90,.91,.92),
               bill=(.84,.68,.08), leg=(.80,.58,.54), cere=(.84,.68,.08), iris=(.80,.74,.18), dark=(.04,.04,.05), streak=0., bar=0., bar_w=0., fringe_w=.40,
               tail=(.95,.95,.95), tail_bar=0., thigh=(.93,.93,.93), thigh_bar=0., edge=(.93,.93,.93), spot=0., mark=(.86,.10,.06), line=0.))

# Mallard Duck (Anas platyrhynchos): body 0.58 m, wingspan 0.90 m, mass 1.10 kg, bill 0.056 m, tarsus 0.038 m.
# Horizontal boat trunk (~12 deg), slender neck with white ring & chestnut breast, distinct round head,
# broad flat spatulate bill (~45% head height at base), short tail, short rearward webbed legs.
DUCK = dict(CROW,
    trunk=[[-.126,.004,.006,.006,.012],[-.110,.004,.016,.018,.025],[-.084,.002,.030,.036,.042],[-.050,.000,.042,.052,.054],
           [-.012,.000,.048,.062,.060],[.028,.000,.048,.062,.059],[.064,.004,.043,.052,.052],[.094,.012,.033,.038,.040],
           [.118,.022,.021,.021,.022],[.140,.032,.018,.018,.018],[.160,.038,.018,.018,.018],[.176,.042,.025,.024,.025],
           [.192,.042,.028,.026,.028],[.208,.039,.025,.023,.025],[.220,.034,.018,.018,.019],[.228,.030,.012,.013,.014]],
    neck=[.098,.122,.146,.168], head_y=.038,
    bill=dict(z=.216, y=.026, size=1.0, top=[[0,.0155],[.012,.0115],[.024,.0082],[.036,.0068],[.046,.0060],[.054,.0046],[.058,.0012]],
              cut=[[0,-.0010],[.012,-.0012],[.024,-.0014],[.036,-.0015],[.046,-.0015],[.054,-.0014],[.058,-.0005]], w=[.0132,.0136,.0140,.0145,.0142,.0122,.0072],
              under=[[0,-.0085],[.012,-.0078],[.024,-.0068],[.036,-.0058],[.046,-.0048],[.054,-.0032]], uw=[.0124,.0128,.0130,.0132,.0124,.0068]),
    neck_ring=1.,
    eye=([.0220,.0450,.198],.0052), shoulder=[.036,.022,.052], shoulder_folded=[.060,.028,.056],
    arm=(.062,.072,.042,.028), spread=(-22,20,-5,-12), folded=(-98,52,-93,-94),
    primaries=[.134,.140,.150,.166,.188,.208,.220,.218,.196,.150],
    secondaries=[.132,.131,.130,.129,.128,.126,.124,.121], tertials=[.112,.096,.080],
    tail=[.086,.090,.093,.095,.096,.096], tail_width=1.15, width=1.02, slot=.25, scale=1.12,
    leg=dict(hip=[.028,-.010,-.056], femur=.036, tibia=.056, tarsus=.038, toes=(.016,.034,.044,.034), thick=1.15, claw=.60, thigh=.95, splay=.010, boot=0., sole=.0034, toe=.0034, spread=(180,-34,0,34), talon=.0055, web=1.0),
    stand=dict(pitch=12, neck=(26,0,-24), head=-14, legs=dict(hip=78,knee=-38,ankle=26,foot=0,curl=0)),
    fly=dict(amp=1.08, fan=.28, glide_fan=.40, dihedral=5, tips=2),
    color=dict(back=(.24,.21,.18), belly=(.68,.67,.64), head=(.03,.24,.10), covert=(.28,.23,.18), flight=(.22,.19,.16), under=(.86,.86,.84), fringe=(.10,.22,.48),
               bill=(.68,.62,.10), leg=(.88,.34,.02), cere=(.68,.62,.10), iris=(.08,.05,.03), dark=(.04,.03,.02), streak=.25, bar=.15, bar_w=.18, fringe_w=.35,
               tail=(.52,.50,.48), tail_bar=0., thigh=(.56,.54,.50), thigh_bar=.15, edge=(.78,.76,.72), spot=0., mark=(.32,.11,.05), line=0.))


def rx(a): c,s=np.cos(np.radians(a)),np.sin(np.radians(a)); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def axis(v,a):
    v=np.array(v,float); v/=np.linalg.norm(v); a=np.radians(a); K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def lerp(a,b,t): return np.asarray(a,float)*(1-t)+np.asarray(b,float)*t
def spline(rows,n):
    """Catmull-Rom through the rows, n steps per gap."""
    P=np.array(rows,float); Q=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]); out=[]
    for i in range(1,len(Q)-2):
        for k in range(n):
            t=k/n; a,b,c,d=Q[i-1:i+3]; out.append(.5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    return np.array(out+[P[-1]])

class Mesh:
    def __init__(s): s.p=[];s.v=[];s.f=[];s.m=[];s.c=[];s.t=[];s.n=0
    def rest(s,Q,k=1): s.p[-k]=np.c_[Q.reshape(-1,3)[:,2],Q.reshape(-1,3)[:,1],np.ones(Q.size//3),np.zeros(Q.size//3)]      # head paint: side view position
    def add(s,P,col,tu):
        s.p.append(np.zeros((len(P),4)))
        b=s.n; s.v.append(P); s.n+=len(P); s.c.append(np.broadcast_to(col,(len(P),3))); s.t.append(tu); return b
    def grid(s,P,mat,wrap=False,col=(0,0,0),bar=0.,flip=False,streak=0.):
        """tu: along the shaft, across the vane, bars, streak - read by the feather shader and by the texture baker."""
        n,k,_=P.shape; fe=k==5 and not wrap; tu=np.zeros((n,k,4))
        if fe: tu[...,0]=(1-(1-np.linspace(0,1,n))**1.55)[:,None]; tu[...,1]=np.array([-1,-.5,0,.5,1]); tu[...,2]=bar; tu[...,3]=streak
        else: tu[...,0]=-1
        b=s.add(P.reshape(-1,3),np.asarray(col,float).reshape(-1,3) if np.ndim(col)>1 else col,tu.reshape(-1,4))
        for i in range(n-1):
            for j in range(k if wrap else k-1):
                q=(j+1)%k; f=(b+i*k+j,b+i*k+q,b+(i+1)*k+q,b+(i+1)*k+j); s.f.append(f[::-1] if flip else f); s.m.append(mat)
    def cap(s,ring,mat,col=(0,0,0)):
        t=np.zeros((len(ring),4)); t[:,0]=-1; b=s.add(np.array(ring),col,t); s.f.append(tuple(range(b,b+len(ring)))); s.m.append(mat)
    def done(s): s.col=np.vstack(s.c); s.tu=np.vstack(s.t); s.pr=np.vstack(s.p); return np.vstack(s.v),s.f,s.m

def feather(L,W,out=.42,slot=0.0,tip=1.0,bend=.05,n=11,cup=.10):
    """Flat blade: x across (positive = leading side), z along the shaft, y up. out = share of the leading vane."""
    t=1-(1-np.linspace(0,1,n))**1.55; a=np.sin(np.pi*np.clip(t/.34,0,1)/2)**.8*.72+.28
    h=min(.95*W*tip/L,.6); end=np.sqrt(np.clip(1-np.clip((t-1+h)/h,0,1)**2.0,0,1)); end[-1]=.06; w=W*a*end
    if slot: w=w*(1-slot*np.clip((t-.52)/.16,0,1)**2*(3-2*np.clip((t-.52)/.16,0,1)))
    P=np.zeros((n,5,3))
    for j,u in enumerate((-1,-.5,0,.5,1)):
        x=w*(u*(out if u>0 else 1-out)); P[:,j]=np.c_[x, -bend*L*t**2-cup*np.abs(x)+(.0005 if u==0 else 0), L*t]
    return P

class Bird:
    def __init__(s,S=CROW): s.S=S
    # --- skeleton -------------------------------------------------------
    def wing(s,fold=0.,elev=0.,sweep=0.,twist=0.,hand=0.,roll=0.,spreadp=0.,lift=0.):
        """Left wing joints and feather frames in the body frame. roll 0 flat .. 1 against the body side."""
        S=s.S; f=fold; A=axis([0,0,1],elev*(1-roll)-72*roll)@axis([0,1,0],-sweep*(1-roll))
        A=axis([0,1,0],7.5*roll)@axis([1,0,0],6*roll)@A@axis([1,0,0],twist*(1-roll))
        H=A@axis([0,0,1],hand*(1-roll))@axis([1,0,0],twist*.8*(1-roll))
        ang=lerp(S['spread'],S['folded'],f); d=lambda R,a:R@np.array([np.cos(np.radians(a)),0,np.sin(np.radians(a))])
        p=[lerp(S['shoulder'],S['shoulder_folded'],roll)]
        for k in range(4): p.append(p[-1]+S['arm'][k]*d(A if k<2 else H,ang[k]))
        for k in (3,4): p[k]=p[k]-A[:,1]*.0075*roll          # the folded hand lies under the forearm
        F=[]; nP=len(S['primaries']); nS=len(S['secondaries']); nT=len(S['tertials']); tot=nP+nS+nT
        for i,L in enumerate(S['tertials'][::-1]):              # nearest the body first
            u=i/(nT); F.append(('T',i,p[1]+(p[0]-p[1])*(.30+.35*(nT>3))*(1-u),A,lerp(-101+5*u,-90,f),L,.040*S['width'],0,.45))
        for i in range(nS):
            u=(i+.3)/nS; j=nS-1-i; F.append(('S',i,lerp(p[1],p[2],u),A if hand==0 else A@axis([0,0,1],hand*.35*u*u*(1-roll)),lerp(-95+15*u,-90.5,f),S['secondaries'][j],.0360*S['width']**.7,0,.42))
        for i in range(nP):
            u=i/(nP-1); q=lerp(p[2]-A[:,1]*.0075*roll,p[3],min(u/.62,1)) if u<=.62 else lerp(p[3],p[4],(u-.62)/.38)
            a=lerp(-79+(61+spreadp)*u**1.05,-91+1.6*u,f); F.append(('P',i,q,H,a,S['primaries'][i],(.0345-.0075*u)*S['width'],S['slot']*np.clip((i-4)/1.5,0,1)*(i<9),.40-.16*u))
        out=[]
        for k,(g,i,o,R,a,L,W,sl,vane) in enumerate(F):
            z=d(R,a); y=R[:,1]; x=np.cross(y,z); r=axis(z,(5.0*(1-f)+1.0*f))      # shingle: trailing side tucked over the next one
            y=r@y; x=r@x; o=o+R[:,1]*(.0030-.0115*k/len(F))*(.35+.65*f)
            if lift: z2=axis(x,-lift*(.4+.6*(k/len(F))))@z; y=np.cross(z2,x); z=z2
            Rf=np.c_[x,y,z]
            if roll>0:                                       # tertials on top, each following feather one step lower and further under
                if g!='P': m=(i if g=='T' else nT+i)/(nT+nS-1); k0=.10+.74*m; tg=s.lay(k0,s.front(k0)-.078-.012*(1-m),.10+.66*m,L,.0040-.0044*m,.0066-.0060*m)
                else: m=i/(nP-1); k0=.62+.34*m; tg=s.lay(k0,s.front(.8)-.086-.010*m,.42+.40*m,L,-.0010-.0022*m,.0004-.0026*m)
                o,Rf=s.blend(o,Rf,*tg,roll*roll*(3-2*roll))
            out.append(dict(kind=g,i=i,o=o,R=Rf,L=L,W=W,slot=sl,vane=vane))
        return dict(p=p,A=A,H=H,feathers=out)

    # --- folded wing: its own rounded surface over the body side; k 0 upper edge (back) .. 1 lower edge, z along the body
    def front(s,k): return s.S['shoulder_folded'][2]+.026-.040*(2*k-.75)**2
    def side(s,z,k):
        T=np.array(s.S['trunk']); T=np.vstack([[-.300,.010,.010,.010,.012],[-.200,.009,.016,.016,.026],T[T[:,0]>-.080]]); c,u,d,w=(np.interp(z,T[:,0],T[:,j]) for j in (1,2,3,4))
        q=lerp(.80,np.interp(z,[-.26,-.12,-.03,.03,.085],[.10,-.30,-.56,-.64,-.56]),k); y=c+q*(u if q>0 else d); f=np.clip((s.front(np.clip(k,0,1))-z)/.034,0,1); f=np.sin(f*np.pi/2)**.8
        h=.0025+.0150*s.S['width']**.5*f*max(1-abs(2*k-.96)**3.2,0)*np.interp(z,[-.20,-.10,.0],[.12,.45,1.]); x=w*np.sqrt(1-q*q); n=np.array([x/w**2,q/(u if q>0 else d),0]); return np.array([x,y,z])+n/np.linalg.norm(n)*h
    def lay(s,k0,z0,k1,L,l0,l1):
        """Frame of a rigid feather lying on that surface: root (k0,z0), tip near k1, l0/l1 height of root and tip above it."""
        def at(z,k):
            e=.002; p=s.side(z,k); n=np.cross(s.side(z+e,k)-p,s.side(z,k+e)-p); n/=np.linalg.norm(n); return p,(n if n[0]>0 else -n)
        a,na=at(z0,k0); b,nb=at(z0-L*.97,k1); m,nm=at(z0-L*.5,(k0+k1)/2); a=a+na*l0; b=b+nb*(l1+.075*L); sag=max((m-(a+b)/2)@nm,0)
        z=b-a; z/=np.linalg.norm(z); y=nm-z*(nm@z); y/=np.linalg.norm(y); return a+y*sag*.55,np.c_[np.cross(y,z),y,z]
    @staticmethod
    def blend(o,R,o2,R2,t):
        if t<=0: return o,R
        if t>=1: return o2,R2
        Z=lerp(R[:,2],R2[:,2],t); Z/=np.linalg.norm(Z); Y=lerp(R[:,1],R2[:,1],t); Y-=Z*(Y@Z); Y/=np.linalg.norm(Y); return lerp(o,o2,t),np.c_[np.cross(Y,Z),Y,Z]

    def drape(s,o,R,L,layer,roll,at=.42,high=.86):
        """Lay one feather on the body side; roll blends from its free frame."""
        if roll<=0: return o,R
        T=np.array(s.S['trunk']); z=R[:,2]; m=o+z*L*at
        def surf(y,zz):
            c,u,d,w=(np.interp(zz,T[:,0],T[:,k]) for k in (1,2,3,4)); e=u if y>c else d; q=np.clip((y-c)/e,-.90,high)
            x=w*np.sqrt(1-q*q); n=np.array([x/w**2,q/e,0]); return np.array([x,c+q*e,zz]),n/np.linalg.norm(n)
        zz=max(m[2],-.075); p,n=surf(m[1],zz); q,_=surf(m[1],zz-.03); slope=(q[0]-p[0])/.03
        z2=np.array([0,z[1],z[2]]); z2[0]=slope*.9; z2=z2-n*(z2@n)*.75; z2/=np.linalg.norm(z2); y=n-z2*(n@z2); y/=np.linalg.norm(y); x=np.cross(y,z2)
        p=p+n*(.0030+layer); p[2]=m[2]; o2=p-z2*L*at; t=roll*roll*(3-2*roll)
        Z=lerp(z,z2,t); Z/=np.linalg.norm(Z); Y=lerp(R[:,1],y,t); Y-=Z*(Y@Z); Y/=np.linalg.norm(Y); return lerp(o,o2,t),np.c_[np.cross(Y,Z),Y,Z]

    def chain(s,pitch=0.,neck=(0,0,0),head=0.,pull=0.):
        """Frames (R,o) of body and neck pieces in the body frame; angles nose-up."""
        z=s.S['neck']; o=np.array([0,.004,z[0]]); R=np.eye(3); fr=[(np.eye(3),np.zeros(3),np.zeros(3))]
        for k in range(4):
            R=R@rx(-(neck[k] if k<3 else head)); rest=np.array([0,.004+.006*k/3,z[k]]); fr.append((R,rest,o.copy()))
            if k<3: o=o+R@(np.array([0,.004+.006*(k+1)/3,z[k+1]])-rest)*(1-pull)
        return fr
    def skull(s,P):
        """Brow ridge, eye socket and the hollow between eye and bill, as part of the skin."""
        e=np.array(s.S['eye'][0]); R=s.S['eye'][1]; b=s.S['brow']; Q=P.copy(); A=P*[0,1,1]+np.abs(P)*[1,0,0]; n=A-[0,.012,0]; n[...,2]=0; n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9
        dz=(A[...,2]-e[2])/R; dy=(A[...,1]-e[1])/R; sd=A[...,0]>.004
        t=dy-(.60-.20*dz-.05*dz*dz); edge=np.clip((t+.16)/.26,0,1); edge=edge*edge*(3-2*edge)                 # bony shelf: sharp lower edge, sloping down to the bill
        ridge=edge*np.exp(-(np.clip(t-.10,0,9)/.95)**2)*np.exp(-(np.abs(dz-.15)/1.9)**4)
        sock=np.exp(-((dy+.10)/.95)**2-((dz-.15)/1.35)**2); lore=np.exp(-((dy+.25)/.75)**2-((dz-1.9)/.75)**2)
        Q+=n*(-R*((.10+.16*b)*sock*(1-edge)+.12*b*lore)*sd)[...,None]*np.sign(P[...,0:1])**[1,0,0]
        Q+=np.array([1.,-.10,.05])*(R*(.08+.29*b)*ridge*sd)[...,None]*np.where(P[...,0:1]<0,[-1,1,1],[1,1,1]); return Q

    def unroll(s,P):
        """Side view position, except that the crown and the throat, seen edge on from the side, open out beyond the outline."""
        T=np.array(s.S['trunk']); z=P[...,2]; c,u,d,g=(np.interp(z,T[:,0],T[:,k]) for k in (1,2,3,4)); h=np.where(P[...,1]>c,u,d); q=(P[...,1]-c)/h; a=np.sin(np.arctan2(np.abs(q),np.abs(P[...,0])/g)); w=np.where(a>.6,.6+.8*(np.arcsin(a)-np.arcsin(.6)),a); R=P.copy(); R[...,1]=c+np.sign(q)*w*h; return R
    def gape(s,t):
        """Corner line of the mouth on the skin, 0 at the bill .. 1 under the eye."""
        S=s.S; T=np.array(S['trunk']); b=S['bill']; z=b['z']+.0030-.0330*t; y=b['y']+.0004+.0052*t**1.4; c,u,d,w=(np.interp(z,T[:,0],T[:,k]) for k in (1,2,3,4)); e=u if y>c else d
        return np.array([max(w*np.sqrt(max(1-((y-c)/e)**2,.05)),.0088)+.0002,y,z])

    def skin(s,P,fr,hard=False):
        Z=s.S['neck']; z=P[...,2]; W=np.zeros(z.shape+(5,)); c=[np.clip((z-(Z[k]-.020))/.040,0,1) for k in range(4)]; c=[x*x*(3-2*x) for x in c]
        W[...,0]=1-c[0]
        for k in range(3): W[...,k+1]=c[k]*(1-c[k+1]) if k else c[0]*(1-c[1])
        W[...,4]=c[3]; W/=W.sum(-1,keepdims=True)
        if hard: W[:]=0; W[...,4]=1
        return sum(W[...,k:k+1]*((P-r)@R.T+o) for k,(R,r,o) in enumerate(fr))

    # --- mesh -----------------------------------------------------------
    def build(s,pose):
        S=s.S; C=S['color']; M=s.mesh=Mesh(); G=S['leg']; mix=lambda a,b,t:tuple(lerp(a,b,float(np.clip(t,0,1)))); fr=s.chain(neck=pose.get('neck',(0,0,0)),head=pose.get('head',0),pull=pose.get('pull',0))
        NA=144; r=spline(S['trunk'],10); a=np.linspace(0,2*np.pi,NA,endpoint=False)
        c,sn=np.cos(a),np.sin(a); e=.92
        P=np.stack([np.stack([q[4]*np.sign(sn)*np.abs(sn)**e, q[1]+np.where(c>0,q[2],q[3])*np.sign(c)*np.abs(c)**e, np.full(NA,q[0])],1) for q in r]); P0=P; P=s.skull(P)
        def coat(i,u):                                     # u: 0 top of the back .. .5 belly
            z=r[i,0]; w=1-abs(2*u-1); side=np.clip((w-.44)/.14,0,1); c=mix(C['back'],C['belly'],side)
            if S.get('neck_ring',0):                       # Mallard: chestnut breast, white neck ring, green head
                breast=np.clip((z-.045)/.025,0,1)*np.clip((.126-z)/.015,0,1)*np.clip((w-.35)/.20,0,1)
                c=mix(c,C['mark'],breast)
                c=mix(c,C['head'],np.clip((z-.134)/.016,0,1))
                ring=np.exp(-((z-.128)/.0065)**2)
                c=mix(c,(.94,.94,.92),ring)
            else:
                c=mix(c,C['head'],(z-.070)/.035*(1-(.95 if C['line'] else .55)*np.clip((w-.62)/.16,0,1)))
            if C['line']: c=mix(c,C['dark'],.62*np.exp(-((w-.47)/.055)**2)*np.clip((z-.095)/.02,0,1)*np.clip((.150-z)/.006,0,1)); c=mix(c,C['belly'],.45*np.exp(-((w-.33)/.05)**2)*np.clip((z-.140)/.01,0,1))
            if C['line']: c=mix(c,(.40,.36,.32),.75*np.clip((z-.160)/.008,0,1)*np.exp(-((w-.50)/.20)**2))
            return c
        Q=s.skin(P,fr); M.grid(Q,'body',True,[coat(i,j/NA) for i in range(len(r)) for j in range(NA)]); M.rest(s.unroll(P0)); M.cap(Q[0][::-1],'body',C['back']); M.cap(Q[-1],'body',C['head']); M.rest(s.unroll(P0[-1]))
        if pose.get('contour',1): shingle(M,Q[::5][:int(np.sum(r[::5,0]<S['feathers_to']))],-1,lambda i:np.interp(r[i*5,0],[-.12,-.05,.03,.09,.13,.16,.185],[.030,.034,.032,.024,.0145,.009,.005]),1,color=lambda i,u:coat(i*5,u),streak=C['streak'],avoid=[(s.skin(np.array(S['eye'][0])*[q,1,1],fr,True),S['eye'][1]*1.12) for q in (1,-1)])
        # bill: arches between the culmen and the cutting edge, then the lower bill under it
        b=S['bill']; jaw=pose.get('gape',0); org=np.array([0,b['y'],b['z']]); th=np.linspace(0,np.pi,21)
        T_,B_,w_=(spline(np.array(q,float).reshape(len(q),-1),5) for q in (b['top'],b['cut'],b['w'])); T_,B_,w_=T_*b['size'],B_*b['size'],w_*b['size']
        P3=np.stack([np.stack([wi[0]*np.sign(np.cos(th))*np.abs(np.cos(th))**.72, bo[1]+(to[1]-bo[1])*np.sin(th)**.90, bo[0]+(to[0]-bo[0])*np.sin(th)**.90],1) for to,bo,wi in zip(T_,B_,w_)])
        def shade(p):                                       # cere: its front edge slants back towards the cutting edge
            if not S['cere']: return C['bill']
            return mix(C['cere'],C['bill'],(p[2]-(.0040+.0066*np.clip(p[1]/.0185,0,1)))/.0009)
        Q=s.skin(P3+org,fr,True); M.grid(Q,'bill',True,[shade(p) for p in P3.reshape(-1,3)]); M.rest(P3+org); M.cap(Q[-1],'bill',C['bill'])
        U_,uw=(spline(np.array(q,float).reshape(len(q),-1),5) for q in (b['under'],b['uw'])); U_,uw=U_*b['size'],uw*b['size']; cy=np.interp(U_[:,0],B_[:,0][:np.argmax(B_[:,0])+1],B_[:,1][:np.argmax(B_[:,0])+1])-.0003
        P4=np.stack([np.stack([wi[0]*np.sign(np.cos(th))*np.abs(np.cos(th))**.8, c0+(uo[1]-c0)*np.sin(th)**.85, np.full(21,uo[0])],1) for uo,wi,c0 in zip(U_,uw,cy)])
        def lower_shade(p):
            col=mix(C['cere'],mix(C['bill'],(.30,.27,.27),.35 if S['cere'] else 0),(p[2]-.0060)/.0012) if S['cere'] else C['bill']
            if S.get('gonys_spot',0) and p[2]>.034 and p[2]<.047 and p[1]<-.001:
                col=C['mark']
            return col
        P5=(P4-[0,0,-.012])@rx(jaw).T+[0,0,-.012]; Q=s.skin(P5+org,fr,True); M.grid(Q,'bill',True,[lower_shade(p) for p in P4.reshape(-1,3)]); M.rest(P4+org); M.cap(Q[-1],'bill',C['bill'])
        if S['cere'] and not pose.get('painted',1):         # nostril
            for sd in (1,-1):
                a_=np.linspace(0,2*np.pi,12,endpoint=False); M.grid(s.skin(np.stack([np.stack([np.full(12,sd*(.0080+.0005*(1-k_))),.0098+.0009*k_*np.sin(a_),.0050+.0015*k_*np.cos(a_)],1) for k_ in (1.,.6,.05)])+org,fr,True),'bill',True,(.02,.012,.006))
        if pose.get('guide'):
            for sd in (1,-1):
                m2=Mesh(); B_=tube(m2,np.array([s.gape(t)*[sd,1,1] for t in np.linspace(0,1,8)]),np.full(8,.0007),'leg',8,3); M.grid(s.skin(B_,fr,True),'leg',True,C['dark'])
        # eyes
        aim=S.get('eye_aim',(.93,.02,.36))
        for sd in (1,-1):
            th=np.linspace(0,np.pi,25)[:,None]; ph=np.linspace(0,2*np.pi,20,endpoint=False)[None]; o,R_=np.array(S['eye'][0])*[sd,1,1],S['eye'][1]
            ax=np.array([aim[0]*sd,aim[1],aim[2]]); ax/=np.linalg.norm(ax); e1=np.cross([0,1,0],ax); e1/=np.linalg.norm(e1); e2=np.cross(ax,e1)
            E=o+R_*(np.cos(th)[...,None]*ax+np.sin(th)[...,None]*(np.cos(ph)[...,None]*e1+np.sin(ph)[...,None]*e2))
            M.grid(s.skin(E,fr,True),'eye',True,(.01,.008,.006)); k_=np.sin(np.minimum(th,np.pi/2))/np.sin(np.radians(74)); t_=np.zeros((25,20,4)); t_[...,0]=.5+.5*k_*np.cos(ph); t_[...,1]=.5+.5*k_*np.sin(ph); t_[...,2]=k_*(1+9*(th>np.pi/2)); M.t[-1]=t_.reshape(-1,4)
            if S.get('facial_disc',0):
                # Twin large round owl facial discs with pale concave dish, clear dark ruff rim, and smooth sweep back into head
                nr_d=10; u_d=np.linspace(0.,1.,nr_d)[:,None]; rd=R_*(1.08+1.52*u_d); ad=np.linspace(0,2*np.pi,28,endpoint=False)[None]
                dc=o+ax*(R_*.58)
                dish=-.0030*np.sin(np.pi*u_d)-.0062*(u_d**2.0)-.0032*np.maximum(0.,np.cos(ad)*sd)*(u_d**1.4)
                D=dc+rd[...,None]*(np.cos(ad)[...,None]*e1+np.sin(ad)[...,None]*e2)+ax*dish[...,None]
                dcols=[]
                for ri in range(nr_d):
                    ur=ri/(nr_d-1)
                    if ri==nr_d-1: col=mix(C['dark'],C['head'],.40)
                    elif ri>=nr_d-3: col=C['dark']
                    else: col=mix(C['belly'],C['head'],.12+.20*ur)
                    dcols.extend([col]*28)
                M.grid(s.skin(D,fr,True),'body',True,dcols)
            else:
                lc=mix(C['dark'],C['head'],.45)
                for av,am in (((-.33*sd,.93,.10),76 if S['brow'] else 72),((-.33*sd,-.93,-.08),73)):          # edges arch around the pupil
                    av=np.array(av)/np.linalg.norm(av); u1=np.cross(av,[0,0,1]); u1/=np.linalg.norm(u1); u2=np.cross(av,u1); tl=np.radians(np.linspace(0,am,22))[:,None]
                    Q=o+R_*np.interp(tl,[0,tl.max()*.96,tl.max()],[1.05,1.045,1.01])[...,None]*(np.cos(tl)[...,None]*av+np.sin(tl)[...,None]*(np.cos(ph)[...,None]*u1+np.sin(ph)[...,None]*u2))
                    M.grid(s.skin(Q,fr,True),'body',True,[mix(lc,mix(C['cere'],C['dark'],.45 if av[1]<0 else .75),float(np.clip((t_-tl.max()*.955)/.02,0,1))) for t_ in np.repeat(tl[:,0],20)])
        # wings
        for sd in (() if pose.get('head_only') else (1,-1)):
            w=s.wing(**{**pose.get('wing',{}),**(pose.get('wing_r',{}) if sd<0 else {})}); mir=np.array([sd,1,1]); f=pose.get('wing',{}).get('fold',0); p=w['p']; put=lambda Q,m,wr=False,c=None,bar=0.:M.grid(Q*mir,m,wr,C[m] if c is None else c,bar,sd>0,C['spot'] if m=='covert' and not wr else 0.)
            nP_tot=len(S['primaries']); wt_blk=S.get('wingtip_black',0)
            for q in w['feathers']:
                g=feather(q['L'],q['W']*1.0,q['vane'],q['slot'],1.0 if q['kind']!='P' else .75,bend=.045 if q['kind']!='P' else .06)
                fcol=C['flight'] if (not wt_blk or (q['kind']=='P' and q['i']>=nP_tot-wt_blk)) else C['covert']
                put(g@q['R'].T+q['o'],'flight',c=fcol,bar=C['bar'])
            rl=pose['wing'].get('roll',0); tb=rl*rl*(3-2*rl); wk=S['width']**.5; nI=len(S['tertials'])+len(S['secondaries']); jr=np.random.default_rng(3); jit=lambda a_:1+jr.uniform(-a_,a_)
            for row,(ln,wd,up,zz) in enumerate(((.46,.95,.0022,.000),(.30,.85,.0040,-.004))):          # greater, median coverts ride on the same bones
                for n_,q in enumerate(w['feathers']):
                    L=q['L']*ln if q['kind']!='P' else .145*ln*(1.12-.35*q['i']/9); W_=q['W']*wd; o,Rf=q['o']+q['R'][:,1]*up+q['R'][:,2]*zz,q['R']; sp_=0.
                    if tb>0:
                        if q['kind']!='P': m=n_/(nI-1); k0=.03+.88*m; L2=(.074,.047)[row]*wk*jit(.05); D_=(.070,.057)[row]; lv=(.0052,.0066)[row]; W2=(.0235,.0205)[row]*wk
                        else: m=q['i']/9; k0=.84+.15*m; L2=(.060,.034)[row]*wk*jit(.05); D_=(.074,.060)[row]; lv=(.0010,.0030)[row]-.0012*m; W2=(.0170,.0150)[row]*wk
                        o,Rf=s.blend(o,Rf,*s.lay(k0,s.front(k0)-D_,k0+(.45-k0)*.12+jr.uniform(-.008,.008),L2,lv-.002-.0016*m,lv+.0008-.0016*m),tb); L=lerp(L,L2,tb); W_=lerp(W_,W2,tb)
                    put(feather(float(L),float(W_),.45,0,1.3,.07)@Rf.T+o,'covert',c=mix(C['covert'],C['flight'],(.55,.15)[row]) if q['kind']!='P' else mix(C['covert'],C['flight'],.8))
            # arm with the skin fold (patagium) in front of it
            n=18; top=[];
            lead=lambda t:lerp(p[0],p[2],t/.62)+w['A'][:,2]*.012*np.sin(np.pi*t/.62)*(1-1.2*f) if t<.62 else lerp(p[2],p[4],(t-.62)/.38)
            arm=lambda t:lerp(p[0],p[1],t/.28) if t<.28 else lerp(p[1],p[2],(t-.28)/.34) if t<.62 else lerp(p[2],p[4],(t-.62)/.38)
            for t in np.linspace(0,1,n):
                a0,a1=lead(t),arm(t); D=w['A'][:,1] if t<.62 else w['H'][:,1]; bk=(a1-a0); lb=np.linalg.norm(bk); 
                R=w['A'] if t<.62 else w['H']; back=-R[:,2] if f<.5 or t<.62 else -R[:,0]*(-1)
                fd=R@np.array([-np.sin(np.radians(0)),0,1]); th=.0085*(1-.62*t)
                ring=[a0+fd*.006*(1-.4*t), a0+D*th*.8, lerp(a0,a1,.6)+D*th, a1-fd*.012+D*th*.6, a1-fd*.022, a1-fd*.010-D*th*.6, lerp(a0,a1,.5)-D*th*.8, a0-D*th*.6]
                rl=pose['wing'].get('roll',0); mid=lerp(a0,a1,.5); o2,_=s.drape(mid,w['A'],.001,.0015,rl); top.append([mid+(q-mid)*(1-.92*rl)+(o2-mid) for q in ring])
            put(np.array(top),'covert',True,C['covert'])
            # lesser coverts: shingled back from the leading edge when open, tiled as a shield on the shoulder when folded
            NR,NC=8,15; cum=(0,.0045,.0100,.0165,.0240,.0325,.0415,.0505); ln_=(.0125,.0150,.0180,.0212,.0245,.0280,.0315,.0350)
            for row in range(NR):
                for c_ in range(NC):
                    v=(c_+.5*(row%2))/(NC-.5); t=min(v*.96+.03,.99); R=w['A'] if t<.62 else w['H']; o=lerp(lead(t),arm(t)-R[:,2]*.008,0.+.135*row)+R[:,2]*.0065*max(1-row/2,0)*(1-.4*t)
                    a=np.radians(lerp(-96+60*max(t-.62,0)/.38,-91,f)); z=R@np.array([np.cos(a),0,np.sin(a)]); y=R[:,1]; x=np.cross(y,z); th=.0085*(1-.62*t); z=axis(x,4)@z; y=np.cross(z,x); L=(.0185+.0024*row-.007*t)*wk*jit(.05)
                    o=o+R[:,1]*(th*np.interp(row,[0,1,2,7],[.35,.95,1.20,1.25])+.0016); Rf=np.c_[x,y,z]; W_=(.0165+.0008*row-.005*t)*wk
                    if tb>0:
                        k0=.01+.98*v; L2=ln_[row]*wk*jit(.07); o,Rf=s.blend(o,Rf,*s.lay(k0,s.front(k0)-cum[row]*(1.12-.25*k0),k0+(.45-k0)*.07+jr.uniform(-.012,.012),L2,.0050+.0003*(c_%2),.0074),tb); L=lerp(L,L2,tb); W_=lerp(W_,(.0112+.0009*row)*wk,tb)
                    eg=np.clip(1.-row*.65,0,1)*np.clip((v-.30)/.25,0,1) if S['cere'] else 0; put(feather(float(L),float(W_),.5,0,1.1,.09,8)@Rf.T+o,'covert',c=mix(C['covert'],C['edge'],eg))
            if pose['wing'].get('roll',0)<.6:                                                 # under-wing coverts
                for row in range(5):
                    for t in np.linspace(.01,.97,20):
                        t=min(t+(row%2)*.024,.99); R=w['A'] if t<.62 else w['H']; o=lerp(lead(t),arm(t)-R[:,2]*.030*(1-.6*t),.02+.23*row); a=np.radians(lerp(-96+60*max(t-.62,0)/.38,-91,f))
                        z=R@np.array([np.cos(a),0,np.sin(a)]); y=-R[:,1]; x=np.cross(y,z); z=axis(x,-3)@z; y=np.cross(z,x); L=.040-.014*t
                        M.grid((feather(L,.0200-.005*t,.5,0,1.1,.08,6)@np.c_[x,y,z].T+o+y*(.0085*(1-.62*t)*.85+.0006*(4-row)))*mir,'body',False,C['belly'],0.,sd>0,C['streak']*.4)
        # scapulars: cover the wing root
            rng=np.random.default_rng(7)
            for i in range(9):
                for j in range(6):
                    k=(j+.5*(i%2))/5.5; a=np.radians(lerp(10+48*k,14+58*k,pose['wing'].get('roll',0))); rl=pose['wing'].get('roll',0); L=np.interp(i,[0,3,8],[.030,.044,.050])*(1-.25*(1-rl))*(1-.25*k*(i/8))
                    zz=.078-.0135*i-.012*k*rl; ex,ey=np.interp(zz,[-.06,.0,.08],[.046,.056,.049])+.015*rl*k**.7+.001,np.interp(zz,[-.06,.0,.08],[.036,.0435,.041])+.0015+.004*rl*k
                    base=np.array([ex*np.sin(a),ey*np.cos(a)+.001,zz]); nn=np.array([np.sin(a)/ex,np.cos(a)/ey,0]); nn/=np.linalg.norm(nn); z=np.array([.10-.22*k*rl+rng.normal(0,.04),-.02+.10*(1-rl)*0,-1.]); z-=nn*(z@nn); z/=np.linalg.norm(z)
                    x=np.cross(nn,z); z=axis(x,-3.5+3*rl*k+rng.normal(0,1))@z; y=np.cross(z,x); put(feather(L,.026,.5,0,1.1,.06,7,.14)@np.c_[x,y,z].T+base,'covert')
        # tail fan
        fan=pose.get('fan',0.); tp=pose.get('tail',0.); T=rx(-tp); o=np.array(S['tail_root'])
        for sd in (() if pose.get('head_only') else (1,-1)):
            for i,L in enumerate(S['tail'][::-1]):
                a=np.radians(180-(1.0+(i)*(1.1+9.0*fan))*sd); z=T@np.array([np.sin(a),0,np.cos(a)]); y=T[:,1]; x=np.cross(y,z); y=axis(z,-4*sd)@y; x=np.cross(y,z)
                M.grid(feather(L,.0300*S['tail_width'],.45 if sd>0 else .55,0,1.15,.02)@np.c_[x,y,z].T+o+np.array([.0022*(i+.5)*sd,-.0009*i,0]),'flight',col=C['tail'],bar=C['tail_bar'],flip=True)
            for i in range(6):
                for u,LL in ((0,.075),(1,.050)):
                    a=np.radians(180-(1+i*(1.5+7*fan))*sd); z=T@np.array([np.sin(a),.02-.05*u,np.cos(a)]); z/=np.linalg.norm(z)
                    for ud in (1,-1):
                        y=T[:,1]*ud; x=np.cross(y,z); M.grid(feather(LL,.030,.5,0,1.1,.04,7)@np.c_[x,np.cross(z,x),z].T+o+np.array([.003*(i)*sd,(.006+.0035*u-.0007*i)*ud,.010+.012*u]),'covert',col=(C['covert'] if u else C['tail']) if ud>0 else C['belly'],flip=True)
        # legs
        info=[]
        for k,sd in enumerate(() if pose.get('head_only') else (1,-1)):
            q=pose['leg'][k] if isinstance(pose.get('leg'),list) else pose.get('leg',dict(hip=-30,knee=75,ankle=-80,foot=0,curl=0))
            B=pose['R'].T; dirn=lambda a:B@np.array([0,-np.cos(np.radians(a)),np.sin(np.radians(a))])     # angles from straight down, forward positive, in the world
            h=np.array(G['hip'])*[sd,1,1]; kn=h+G['femur']*dirn(q['hip'])+np.array([.002*sd,0,0]); sp=np.array([G['splay']*sd,0,0]); an=kn+G['tibia']*dirn(q['knee'])+sp*.65; ft=an+G['tarsus']*dirn(q['ankle'])+sp*.35
            pts=np.array([lerp(h,kn,.5),kn,lerp(kn,an,.3),lerp(kn,an,.6),lerp(kn,an,.86),an]); rad=[x*(G['thigh'] if n_<4 else 1.05*G['thick']**.5) for n_,x in enumerate((.020,.0225,.0190,.0128,.0072,.0045))]; bc=C['thigh']
            Q=tube(M,pts,rad,'body',14,4,bc); shingle(M,Q,1,lambda i:float(np.interp(i,[0,len(Q)*.4,len(Q)-1],[.019,.026,.011])),1,start=max(2,int(len(Q)*(.24 if not G['boot'] else .06))),color=lambda i,u:bc,bar=C['thigh_bar']); tube(M,np.array([lerp(kn,an,.90),an,lerp(an,ft,.15),lerp(an,ft,.5),lerp(an,ft,.88),ft]),np.array([.0034,.0042,.0031,.0027,.0030,.0036])*G['thick'],'leg',10,1,C['leg'])
            if G['boot']:
                br=[.022,.020,.016,.013,.0095] if G['boot']>1.5 else [.0100,.0088,.0074,.0070,.0052]
                B2=tube(M,np.array([lerp(kn,an,.86),an,lerp(an,ft,.35),lerp(an,ft,.72),lerp(an,ft,.98 if G['boot']>1.5 else .95)]),br,'body',12,4,bc); shingle(M,B2,1,lambda i:float(np.interp(i,[0,len(B2)-1],[.022 if G['boot']>1.5 else .017,.011 if G['boot']>1.5 else .009])),1,color=lambda i,u:mix(bc,C['belly'],.25*(i/len(B2))),bar=C['thigh_bar'],start=1)
            pl=q.get('foot',0); cu=q.get('curl',0)
            toe_lines=[]
            for ti,(az,L) in enumerate(zip(G['spread'],G['toes'])):
                az=np.radians(az*(1 if sd>0 else -1)); X=np.array([np.sin(az),0,np.cos(az)]); so,tr=G['sole'],G['toe']
                h=np.array([[0,so],[.16,so*1.02],[.40,tr*1.18],[.62,tr*1.02],[.84,tr*.90],[1.,tr*.92]])*[L,1]-[0,so]      # centre line above the ground
                def walk(p0,angs,lens):
                    out=[p0]
                    for a_,l_ in zip(angs,lens): out.append(out[-1]+B@np.array([X[0]*np.cos(a_),np.sin(a_),X[2]*np.cos(a_)])*l_)
                    return out
                d=np.diff(h,axis=0); ang=np.arctan2(d[:,1],d[:,0])+np.radians(pl-cu*np.arange(1,6)*.6); pts_=walk(ft,ang,np.linalg.norm(d,axis=1))
                fine=spline(np.array(pts_),9); toe_lines.append(fine); u_=np.linspace(0,1,len(fine)); rad_=tr*np.interp(u_,[0,.2,.5,1],[1.25,1.10,.98,.80])
                for kn_ in (.30,.58,.84): rad_=rad_*(1+.13*np.exp(-((u_-kn_)/.055)**2))                                # knuckles
                rad_=rad_*(1+.014*np.sign(np.sin(u_*np.pi*22))); rad_[-1]*=.80
                tube(M,fine,rad_,'leg',12,1,[mix(C['leg'],tuple(.55*x for x in C['leg']),.55*(np.sin(q_*np.pi*22)<-.55)) for q_ in np.repeat(u_,12)])
                nl=8; tl=G['talon']*(1.12 if ti<2 else .92); a0=ang[-1]+np.radians(16); q0=fine[-1]+B@np.array([0,tr*.22,0])-B@X*tr*.35
                cl_=walk(q0,a0-np.radians(np.linspace(0,86,nl)),[tl/nl]*nl); tube(M,np.array(cl_),tr*.74*(1-np.linspace(0,1,nl+1)**1.25)+.00012,'bill',10,2,C['bill'])
            if G.get('web',0)>0 and len(toe_lines)>=4:
                for a_i,b_i in ((1,2),(2,3)):
                    la,lb=toe_lines[a_i],toe_lines[b_i]; nw=10; idx=np.linspace(0,len(la)-1,nw).astype(int)
                    pa,pb=la[idx],lb[idx]; mid=.5*(pa+pb)-B[:,1]*(G['toe']*.35)
                    M.grid(np.stack([pa,mid,pb],axis=1),'leg',False,tuple(.82*x for x in C['leg']),flip=(sd<0))
            info.append(ft)
        v,fc,m=M.done(); R=pose['R']; o=np.array(pose.get('at',[0,0,0])); return (v@R.T)*S['scale']+o,fc,m,[(R@x)*S['scale']+o for x in info]

def shingle(M,Q,way,size,step,lift=8.,start=1,color=None,streak=0.,bar=0.,avoid=()):
    """Contour feathers laid over a ring grid; way -1: they point to lower rings."""
    n,k,_=Q.shape; rng=np.random.default_rng(3)
    for i in range(start,n-1,step):
        L=size(i); c=Q[i].mean(0); m=int(np.clip(round(2*np.pi*np.linalg.norm(Q[i]-c,axis=1).mean()/(L*.40)),10,46))
        for j in range(m):
            u=((j+.5*(i//step%2))/m*k)%k; a=int(u); b=(a+1)%k; w=u-a; at=lambda q:Q[q,a]*(1-w)+Q[q,b]*w
            p=at(i); z=at(i+way)-at(i-way)
            if any(np.linalg.norm(p-q)<d_ for q,d_ in avoid): continue
            z/=np.linalg.norm(z)+1e-9; x=Q[i,b]-Q[i,a]; y=np.cross(z,x); y/=np.linalg.norm(y)+1e-9
            if y@(p-c)<0: y=-y
            x=np.cross(y,z); z=axis(y,rng.normal(0,4))@axis(x,-lift+rng.normal(0,1.6))@z; x=np.cross(y,z); x/=np.linalg.norm(x); y=np.cross(z,x); M.grid(feather(L*(1+rng.normal(0,.06)),L*.72,.5,0,1.2,.10,7)@np.c_[x,y,z].T+p-y*L*.012,'body',col=color(i,u/k),streak=streak,bar=bar,flip=True)

def tube(M,P,r,mat,n=10,smooth=3,col=(0,0,0)):
    P=spline(np.c_[P,r],smooth) if smooth>1 else np.c_[P,r]; r=np.abs(P[:,3]); P=P[:,:3]; T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; ref=np.array([1.,0,0]); Q=[]
    for p,t,k in zip(P,T,r):
        a=ref-t*(ref@t); a/=np.linalg.norm(a); b=np.cross(t,a); th=np.linspace(0,2*np.pi,n,endpoint=False)[:,None]; Q.append(p+k*(np.cos(th)*a+np.sin(th)*b))
    M.grid(np.array(Q),mat,True,col); M.cap(Q[-1],mat,col[-1] if np.ndim(col)>1 else col); return np.array(Q)

def stand(b,**k):
    q=b.S['stand']; R=rx(-q['pitch']); p=dict(R=R,neck=q['neck'],head=q['head'],pull=.22,wing=dict(fold=1.,roll=1.),leg=dict(q['legs']),tail=-3,fan=0.); p.update(k)
    _,_,_,ft=b.build(p); p['at']=[0,b.S['leg']['sole']*b.S['scale']-ft[0][1],0]; return p
def fly(b,phase,power=1.,pitch=4,bank=0.):
    """power 0 glide .. 1 full beat, so a beat can fade into a glide."""
    S=b.S['fly']; w=2*np.pi*(phase%1); p=phase%1; amp=S['amp']*power
    up=np.sin(np.pi*np.clip((p-.46)/.50,0,1))**1.6; dn=np.sin(np.pi*np.clip((p+.02)/.50,0,1)) if p<.5 else 0
    g=dict(fold=.05,elev=S['dihedral'],sweep=0,twist=0,hand=-3+S['tips']*.8,lift=S['tips'],spreadp=S['tips']*.6)
    f=dict(fold=.50*up*(.6+.4*amp)+.03,elev=12+40*np.cos(w-.10)*amp,sweep=(-6-13*np.cos(w))*amp,twist=(9*dn-14*up)*amp,hand=(15*dn-44*up)*amp,lift=(9*dn-6*up)*amp,spreadp=5*dn)
    wing={k:float(g[k]*(1-power)+f[k]*power) for k in g}; bob=.010*np.cos(w+np.pi*.15)*amp
    return dict(R=axis([0,0,1],bank)@rx(-pitch),at=[0,.5-bob,0],neck=(-2,0,0),head=2-pitch,wing=wing,leg=dict(hip=88,knee=-97,ankle=-97,foot=-172,curl=-25),tail=2+3*np.sin(w)*power,fan=lerp(S['glide_fan'],S['fan'],power))

def settle(b,u,base):
    """0 wings open while standing .. 1 folded: the wrist closes first, then the wing rolls to the side."""
    sm=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)); p=dict(base); p['wing']=dict(fold=float(sm(u/.75)),roll=float(sm((u-.22)/.78)),elev=float(34*(1-sm(u/.8))),hand=float(-10*np.sin(np.pi*np.clip(u,0,1)))); p['fan']=.5*(1-float(sm(u))); return p
