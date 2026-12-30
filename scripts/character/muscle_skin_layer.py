"""KAS-2: deterministic offline skin/fat/connective tissue on KAT-2C.

Input is the pinned corrected AĞ-1 skin and its accepted frozen R/K fields.
One shared, closed support is the unified muscle/filler/bone-facing surface.
No new muscle volume fit, no prior-frame state, no random numbers.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix,diags
import body_cage as bc
import muscle_layer as ml


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def smooth(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)


def vertex_area(p,t):
    f=p[t];double=np.linalg.norm(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]),axis=1)
    return np.bincount(t.ravel(),weights=np.repeat(double/6.,3),minlength=len(p))


def signed_volume(p,t):
    x=p-p.mean(0);a,b,c=x[t].transpose(1,0,2)
    return float(np.einsum("ij,ij->i",a,np.cross(b,c)).sum()/6.)


def layer_volume(inner,outer,t):
    """Difference of true closed oriented support and outer layer meshes.
    Not sum of requested nominal thicknesses."""
    return signed_volume(outer,t)-signed_volume(inner,t)


def tissue_maps(rig,p,cfg):
    keys=("skin_mm","fat_mm","bind","slide_mm")
    out=np.tile([cfg["default"][k] for k in keys],(len(p),1)).astype(float)
    anchor=np.zeros(len(p));weights={}
    for row in cfg["regions"]:
        w=np.zeros(len(p))
        joint=row["joint"]
        for side in (("left","right") if "{side}" in joint else ("mid",)):
            sign=-1. if side=="right" else 1.
            name=joint.format(side=side)
            center=rig.rest[name]+np.array(row["local_mm"])*np.array([sign,1,1])*.001
            radius=np.asarray(row["radius_mm"])*.001
            r=np.linalg.norm((p-center)/radius,axis=1)
            w=np.maximum(w,1-smooth(r))
        values=np.array([row[k] for k in keys])
        out=(1-w[:,None])*out+w[:,None]*values
        if row.get("bone_anchor"):anchor=np.maximum(anchor,w)
        weights[row["id"]]=w
    _,mi=cKDTree(p).query(p*[-1,1,1])
    out=.5*(out+out[mi]);anchor=.5*(anchor+anchor[mi])
    return dict(skin=out[:,0]*.001,fat=out[:,1]*.001,
                bind=out[:,2],slide=out[:,3]*.001,bone_anchor=(anchor>.65)&(out[:,2]>.78),
                anchor_strength=anchor,mirror=mi,values=out,regions=weights)


class SkinLayer:
    def __init__(self,model,source):
        self.model=model;self.rig=model.rig
        self.cfg=model.map.spec["skin_layer"]
        p,w,q,_=bc.subdivide(model.map.p,model.mesh["weights"],model.map.q.tolist())
        self.p=np.asarray(p,float);self.q=np.asarray(q,int);self.w=np.asarray(w,float)
        self.tri=ml.triangulate(self.q)
        if not np.array_equal(self.tri,source["rest_triangles"]):
            raise ValueError("Pinned AĞ-1 triangle identity mismatch")
        archive=source["rest_base_points"].astype(float)
        if np.max(abs(archive-self.p))>2e-6:raise ValueError("Pinned AĞ-1 positions mismatch")
        # R/K measured actual outer KAT-2B displacements, pinned to this input.
        R=source["rest_effort025_points"].astype(float)-archive
        K=source["rest_effort1_points"].astype(float)-archive
        _,fields,_,_=bc.subdivide(model.map.p,model.part.fields,model.map.q.tolist())
        names=[g["id"] for g in model.part.patches[:model.part.n_groups]]
        self.bulge=ml.FrozenBulge(self.p,self.tri,R,K,fields,names)
        self.maps=tissue_maps(self.rig,self.p,self.cfg)
        e,pair,count=ml.adjacency(self.q)
        self.e=e;self.a,self.b=e.T
        self.deg=np.bincount(e.ravel(),minlength=len(p))
        self.W=self.bulge.W
        # Reference spring lengths are the frozen 0.25 shape (before pose);
        # skin/fat outer shell measured in the same closed topology.
        # Frozen REST skin is the material-area reference, not its offset
        # inner surface. Using the latter in the previous implementation
        # expanded small folded regions even at rest and created spikes.
        reference=self.p+self.bulge.displacement(.25)
        reference=self._bone_project_skin(reference,self.p,model.identity)
        n=self._carrier_normals(reference)
        # Physical reference-space opposite skin clearance and curvature
        # bound for the *fat* layer. Thin folds cannot fit a thick layer.
        # Skin thickness remains its fixed authored regional attribute.
        ray=ml.RayTree(reference,self.tri).first(reference-n*.00035,-n,.08)+.00035
        edge=reference[self.b]-reference[self.a];dn=n[self.b]-n[self.a]
        k=np.sum(dn*edge,axis=1)/np.maximum(np.sum(edge*edge,axis=1),1e-12)
        rad=np.where(k>0,.42/np.maximum(k,1e-6),.08)
        inward=np.full(len(reference),.08)
        np.minimum.at(inward,self.a,rad);np.minimum.at(inward,self.b,rad)
        safe=np.minimum(ray*.40,inward)
        requested=self.maps["fat"].copy()
        self.reference_fat=np.maximum(0.,np.minimum(requested,safe-self.maps["skin"]))
        # Smooth the capacity transition only downwards, cannot create a
        # column deeper than geometric clearance.
        for _ in range(3):
            self.reference_fat=np.minimum(self.reference_fat,.65*self.reference_fat+.35*(self.W@self.reference_fat))
        self.reference=reference
        self.reference_area=vertex_area(reference,self.tri)
        self.reference_mass=self.reference_area*self.reference_fat
        self.reference_requested_mass=float(self.reference_area@requested)
        self.reference_capacity_limited=int(np.count_nonzero(self.reference_fat<requested-1e-8))
        self.reference_support=reference-n*(self.maps["skin"]+self.reference_fat)[:,None]
        fatouter=reference-n*self.maps["skin"][:,None]
        self.reference_fat_volume=layer_volume(self.reference_support,fatouter,self.tri)
        self.rest_lengths=np.linalg.norm(self.reference[self.a]-self.reference[self.b],axis=1)
        base_tri=self.tri
        # Triangle-edge adjacency for the local post-solve gate.
        ee=np.sort(np.stack([base_tri,np.roll(base_tri,-1,axis=1)],axis=2).reshape(-1,2),axis=1)
        ff=np.repeat(np.arange(len(base_tri)),3);o=np.lexsort((ee[:,1],ee[:,0]));ee=ee[o];ff=ff[o]
        _,first,count=np.unique(ee,axis=0,return_index=True,return_counts=True);idx=first[count==2]
        self.di_edges=ee[idx];self.di_faces=np.c_[ff[idx],ff[idx+1]]
        self.rest_normal=unit(np.cross(self.reference[base_tri[:,1]]-self.reference[base_tri[:,0]],
                                       self.reference[base_tri[:,2]]-self.reference[base_tri[:,0]]))
        if self.reference_fat_volume<=0:raise ValueError("nonpositive reference fat volume")

    def _carrier_normals(self,p):
        # Same smoothed outer carrier normal is used for offset, gap and
        # skin thickness. Never recompute it from the (thin-fold) offset
        # support, whose self-contact can reverse normals.
        n=unit(bc.normals(p,self.q))
        for _ in range(5):n=unit(.65*n+.35*(self.W@n))
        return n

    def _bone_project_skin(self,p,base,mat):
        # Correct actual *outer skin* penetrating bone, not every inward
        # fat offset (projecting that inward surface created discontinuous
        # artificial lumps on skin). Extend the actual gradient smoothly
        # to neighboring skin, still within total 20mm.
        x=p.copy()
        for _ in range(2):
            sd=self.model.bones.evaluate(x,mat)
            ids=np.flatnonzero(sd<.00025)
            if len(ids):
                q=x[ids];eps=.0004
                grad=np.column_stack([(self.model.bones.evaluate(q+axis,mat)-self.model.bones.evaluate(q-axis,mat))/(2*eps) for axis in np.eye(3)*eps])
                delta=np.zeros_like(x);delta[ids]=unit(grad)*np.minimum(.010,.00035-sd[ids])[:,None]
                broad=delta
                for _ in range(4):broad=.6*broad+.4*(self.W@broad)
                x+=.72*delta+.65*broad
                d=x-base;l=np.linalg.norm(d,axis=1)
                x=base+d*np.minimum(1,.020/np.maximum(l,1e-12))[:,None]
        return x

    def _pose_effort(self,mat,effort):
        # Contraction derives from actual rest-to-posed attachment length.
        # Effort remains independent of loading; shortness raises effective
        # effort continuously (no threshold or per-frame state).
        base=float(effort if not isinstance(effort,dict) else effort.get("default",.25))
        result=dict(default=base)
        for g in self.model.part.patches:
            coord=g["path"];j=g["joints"];key=g["side"]+"/"+g["id"]
            if isinstance(effort,dict):e=float(effort.get(key,effort.get(g["id"],base)))
            else:e=base
            if len(coord)>1 and g["rest_length"]>1e-8:
                p=np.einsum("nij,nj->ni",mat[j,:,:3],coord)+mat[j,:,3]
                ratio=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()/g["rest_length"])
            else:ratio=1.
            short=np.clip((1-ratio)/.28,0,1)
            result[key]=float(np.clip(e+(1-e)*.35*short,0,1))
        return result

    def prepare(self,mat=None,effort=.25):
        mat=self.model.identity if mat is None else np.asarray(mat,float)
        blend=(self.w@mat.reshape(len(mat),12)).reshape(-1,3,4)
        rot=blend[:,:,:3];trans=blend[:,:,3]
        base=np.einsum("nij,nj->ni",rot,self.p)+trans
        e=self._pose_effort(mat,effort)
        relief=self.bulge.displacement(e)
        shift=np.einsum("nij,nj->ni",rot,relief)
        desired=self._bone_project_skin(base+shift,base,mat)
        sn=self._carrier_normals(desired)
        support=desired-sn*(self.maps["skin"]+self.reference_fat)[:,None]
        anchor=np.einsum("nij,nj->ni",rot,self.reference)+trans
        # Local fat material moves over graph edges. Mass flux is antisymmetric
        # and independent of absolute grid density.
        area=np.maximum(vertex_area(desired,self.tri),1e-10)
        mass=self.reference_mass.copy();a,b=self.a,self.b
        flux_total=0.
        for _ in range(int(self.cfg["fat_diffusion_steps"])):
            h=mass/area
            flux=.08*(h[b]-h[a])*np.minimum(area[a],area[b])/np.maximum(self.deg[a],self.deg[b])
            mass+=np.bincount(a,weights=flux,minlength=len(mass))-np.bincount(b,weights=flux,minlength=len(mass))
            flux_total+=float(np.abs(flux).sum())
        fat=np.clip(mass/area,0.,self.reference_fat*2.0+.0001)
        for _ in range(4):fat=.65*fat+.35*(self.W@fat)
        # Do not flow bulk fat back into a reference fold that cannot fit it.
        fat=np.minimum(fat,self.reference_fat*2.0)
        fat*=self.reference_mass.sum()/max(float(area@fat),1e-12)
        pr=dict(base=base,support=support,normal=sn,anchor=anchor,mat=mat,
                fat=fat,desired=desired,rot=rot,effort=e,relief=shift,
                mass_error_pct=100*(mass.sum()/self.reference_mass.sum()-1),
                fat_flux_cm3=flux_total*1e6)
        return pr

    def _project(self,p,prepared,depth,bindings):
        n=prepared["normal"];base=prepared["base"];support=prepared["support"];anchor=prepared["anchor"]
        if bindings:
            diff=p-anchor;tangent=diff-n*np.sum(diff*n,axis=1,keepdims=True)
            # Sliding constraint is tangential. Tight bone anchors may slide
            # no more than 3 mm; elsewhere use the JSON elastic slide limit.
            p-=tangent*(.22*self.maps["bind"])[:,None]
            diff=p-anchor;tangent=diff-n*np.sum(diff*n,axis=1,keepdims=True)
            allowance=self.maps["slide"].copy()
            allowance[self.maps["bone_anchor"]]=np.minimum(allowance[self.maps["bone_anchor"]],.0029)
            l=np.linalg.norm(tangent,axis=1)
            p+=tangent*(np.minimum(1,allowance/np.maximum(l,1e-12))-1)[:,None]
        # Nonpenetration: actual shared support and a minimum tissue column,
        # not independent per-muscle radial pushes.
        gap=np.sum((p-support)*n,axis=1)
        deficit=depth-gap
        p+=n*np.maximum(deficit,.22*deficit)[:,None]
        # Bound on correction relative to the posed bone carrier. Existing
        # bone defects may conflict with a bound; report, never hide.
        d=p-base;length=np.linalg.norm(d,axis=1)
        p=base+d*np.minimum(1,.020/np.maximum(length,1e-12))[:,None]
        return p

    def _local_repair(self,p,prepared,depth,bindings):
        """Fixed local relaxation on new sharp or flipped triangle corners.
        Original base sharp features (hoof/eye) are not erased globally."""
        base=prepared["base"];t=self.tri
        n0=unit(np.cross(base[t[:,1]]-base[t[:,0]],base[t[:,2]]-base[t[:,0]]))
        fa,fb=self.di_faces.T;cos25=np.cos(np.deg2rad(25.))
        ordinary=np.sum(n0[fa]*n0[fb],axis=1)>=cos25
        history=[]
        for _ in range(6):
            n=unit(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]))
            flip=np.sum(n*n0,axis=1)<=0
            sharp=ordinary&(np.sum(n[fa]*n[fb],axis=1)<cos25)
            history.append((int(flip.sum()),int(sharp.sum())))
            mask=np.zeros(len(p));mask[t[flip].ravel()]=1;mask[self.di_edges[sharp].ravel()]=1
            if not mask.any():continue
            mask=np.maximum(mask,.55*(self.W@mask))
            d=p-base;avg=self.W@d
            p=base+d*(1-.65*mask[:,None])+.50*avg*mask[:,None]
            p=self._project(p,prepared,depth,bindings)
        return p,history

    def solve(self,prepared,bindings=True):
        """Fixed-step positional solve, no temporal memory or random inputs."""
        support=prepared["support"];n=prepared["normal"];skin=self.maps["skin"];fat=prepared["fat"]
        depth=skin+fat;p=support+n*depth[:,None]
        a,b=self.a,self.b
        mobility=1-.80*self.maps["bind"] if bindings else np.ones(len(p))
        for _ in range(int(self.cfg["steps"])):
            v=p[b]-p[a];length=np.linalg.norm(v,axis=1)
            correction=(length-self.rest_lengths)/np.maximum(mobility[a]+mobility[b],1e-12)
            direction=v/np.maximum(length[:,None],1e-12)
            d=direction*correction[:,None]
            # Simultaneous position-based edge correction. Denominator is
            # actual vertex degree, so high-valence poles stay stable.
            acc=np.column_stack([np.bincount(a,weights=d[:,j]*mobility[a],minlength=len(p))-
                  np.bincount(b,weights=d[:,j]*mobility[b],minlength=len(p)) for j in range(3)])
            p+=.92*acc/np.maximum(self.deg[:,None],1)
            p=self._project(p,prepared,depth,bindings)
        p,history=self._local_repair(p,prepared,depth,bindings)
        # Exact integrated fat volume of closed outer/inner surfaces:
        # final skin offset is fixed; solve a single conservative thickness
        # scale while retaining same solved tangential position.
        ref=self.reference_fat_volume
        v0=signed_volume(support,self.tri)
        start=p.copy()
        def build(scale):
            target=skin+fat*scale
            candidate=start+n*((scale-1)*fat)[:,None]
            candidate=self._project(candidate,prepared,target,bindings)
            outer=candidate-n*skin[:,None]
            return candidate,outer,signed_volume(outer,self.tri)-v0
        lo,hi=.1,3.2
        for _ in range(15):
            mid=(lo+hi)*.5
            if build(mid)[2]<ref:lo=mid
            else:hi=mid
        p,fat_outer,actual=build((lo+hi)*.5)
        gap=np.sum((p-support)*n,axis=1)
        bind_anchor=p-prepared["anchor"];tangent=bind_anchor-n*np.sum(bind_anchor*n,axis=1,keepdims=True)
        draw=self.maps["bone_anchor"];slide=np.linalg.norm(tangent,axis=1)
        strain=np.abs(np.linalg.norm(p[b]-p[a],axis=1)/np.maximum(self.rest_lengths,1e-12)-1)
        t=self.tri;face=unit(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]))
        base=prepared["base"];n0=unit(np.cross(base[t[:,1]]-base[t[:,0]],base[t[:,2]]-base[t[:,0]]))
        fa,fb=self.di_faces.T;cos25=np.cos(np.deg2rad(25.))
        rot=np.mean(prepared["rot"][t],axis=1)
        expected=unit(np.einsum("nij,nj->ni",rot,self.rest_normal))
        sd=self.model.bones.evaluate(p,prepared["mat"])
        metric=dict(fat_volume_cm3=actual*1e6,reference_fat_cm3=ref*1e6,
                    fat_volume_error_pct=abs(actual/ref-1)*100,
                    fat_mass_flux_cm3=prepared["fat_flux_cm3"],mass_flux_error_pct=abs(prepared["mass_error_pct"]),
                    max_bone_slide_mm=float(np.max(slide[draw],initial=0)*1000),bone_anchor_vertices=int(draw.sum()),
                    strain_p95_pct=float(np.percentile(strain,95)*100),max_strain_pct=float(strain.max()*100),
                    support_column_inside=int((gap<-.00001).sum()),
                    reference_capacity_limited_vertices=self.reference_capacity_limited,
                    reference_requested_fat_mass_cm3=self.reference_requested_mass*1e6,
                    reference_available_fat_mass_cm3=float(self.reference_mass.sum()*1e6),
                    min_support_gap_mm=float(gap.min()*1000),
                    bone_penetration_mm=float(np.maximum(0,-sd).max()*1000),
                    max_displacement_mm=float(np.linalg.norm(p-base,axis=1).max()*1000),
                    muscle_displacement_mm=float(np.linalg.norm(prepared["relief"],axis=1).max()*1000),
                    new_flips=int((np.sum(face*n0,axis=1)<=0).sum()),
                    transported_flips=int((np.sum(face*expected,axis=1)<=0).sum()),
                    new_sharp_edges=int(((np.sum(n0[fa]*n0[fb],axis=1)>=cos25)&
                                        (np.sum(face[fa]*face[fb],axis=1)<cos25)).sum()),
                    fat_thickness_min_mm=float((gap-skin).min()*1000),fat_thickness_max_mm=float((gap-skin).max()*1000),
                    skin_thickness_error_mm=float(np.max(abs(np.linalg.norm(p-fat_outer,axis=1)-skin))*1000),
                    repair_history=history)
        return dict(points=p,support=support,fat_outer=fat_outer,skin_thickness=skin,
                    fat_thickness=gap-skin,metric=metric)

# KAS-2 second turn. Preserve the first-pass solver as a reproducible
# baseline; this local contact extension retains its frozen R/K and shared
# support/fat carrier. No change to the archived closed muscle volumes.
class SkinLayerRound2(SkinLayer):
    def __init__(self,model,source):
        import skin_contact as sc
        super().__init__(model,source)
        self.contact=sc
        self.w=np.asarray(source["rest_weights"],float)
        if "dense_group_fields" in source:
            names=[g["id"] for g in model.part.patches[:model.part.n_groups]]
            self.bulge=ml.FrozenBulge(self.p,self.tri,
                source["rest_effort025_points"].astype(float)-source["rest_base_points"].astype(float),
                source["rest_effort1_points"].astype(float)-source["rest_base_points"].astype(float),
                source["dense_group_fields"],names)
            self.W=self.bulge.W
        if self.w.shape!=(len(self.p),len(model.rig.names)):
            raise ValueError("new exact dense post-joint weights are required")
        self.eye_locked=np.asarray(source["eye_protected"],bool)
        self.eye_gain=np.asarray(source["eye_gain"],float)
        if self.eye_locked.shape!=(len(self.p),):raise ValueError("eye mask")
        # Freeze exact corrected eye at rest. No reimported old-eye offsets.
        self.reference=self.p+(self.reference-self.p)*self.eye_gain[:,None]
        self.reference[self.eye_locked]=self.p[self.eye_locked]
        self.rest_lengths=np.linalg.norm(self.reference[self.a]-self.reference[self.b],axis=1)
        t=self.tri;self.rest_normal=unit(np.cross(self.reference[t[:,1]]-self.reference[t[:,0]],self.reference[t[:,2]]-self.reference[t[:,0]]))
        # The physical target is the original reference-fat volume formed by
        # the same new base and authored tissue fields BEFORE any correction.
        # It must not be reduced to fit contact.
        self.unmodified_reference_volume=self.reference_fat_volume

    def _project(self,p,prepared,depth,bindings):
        p=super()._project(p,prepared,depth,bindings)
        p[self.eye_locked]=prepared["base"][self.eye_locked]
        return p

    def _nested_support(self,desired,normal,depth,radial,transported):
        """Only source offsets that lie outside the actual desired skin
        (or in a nonunit winding fold). Try inward directions at the exact
        physical column thickness before any local FAT compression. Skin
        depth is never reduced, no global support shrink or target refit.
        """
        index=self.contact.CrossingSurface(desired,self.tri)
        original=desired-normal*depth[:,None]
        support=original.copy();n=normal.copy()
        w0=index.winding(support);ids=np.flatnonzero(w0!=1)
        moved=np.zeros(len(desired),bool);compressed=np.zeros(len(desired),bool)
        accepted_depth=depth.copy()
        if len(ids):
            inward=-normal[ids]
            rad=unit(radial[ids]);trans=-unit(transported[ids])
            # Restrict proposed directions to the physical inward hemisphere.
            axis=np.broadcast_to([0.,1.,0.],inward.shape).copy()
            near_vertical=abs(inward[:,1])>.82;axis[near_vertical]=[1.,0.,0.]
            t1=unit(np.cross(inward,axis));t2=unit(np.cross(inward,t1))
            directions=np.stack([inward,trans,unit(.65*inward+.35*rad),unit(.35*inward+.65*rad),
                                 unit(inward+.70*t1),unit(inward-.70*t1),
                                 unit(inward+.70*t2),unit(inward-.70*t2),
                                 unit(inward+1.40*t1),unit(inward-1.40*t1),
                                 unit(inward+1.40*t2),unit(inward-1.40*t2)],axis=1)
            align=np.sum(directions*inward[:,None],axis=2)
            chosen=np.zeros(len(ids),bool);skin=self.maps["skin"][ids];fat=np.maximum(0.,depth[ids]-skin)
            for fac in (1.,.75,.5,.25,0.):
                rem=np.flatnonzero(~chosen)
                if not len(rem):break
                rr=ids[rem];th=skin[rem]+fat[rem]*fac
                candidate=desired[rr,None,:]+directions[rem]*th[:,None,None]
                winding=index.winding(candidate.reshape(-1,3)).reshape(candidate.shape[:2])
                valid=(winding==1)&(align[rem]>.35)
                score=np.where(valid,1.-align[rem],np.inf)
                j=np.argmin(score,axis=1);good=np.isfinite(score[np.arange(len(rem)),j])
                if not good.any():continue
                sel=rem[good];rr=ids[sel];jj=j[good]
                support[rr]=candidate[good,jj];n[rr]=-directions[sel,jj]
                accepted_depth[rr]=skin[sel]+fat[sel]*fac;moved[rr]=True
                compressed[rr]=fac<1.;chosen[sel]=True
        w1=index.winding(support);shift=np.linalg.norm(support-original,axis=1)
        info=dict(original_outside_count=int(np.count_nonzero(w0%2==0)),
                  original_nonunit_count=int(np.count_nonzero(w0!=1)),
                  moved_vertices=int(moved.sum()),fat_compressed_vertices=int(compressed.sum()),
                  impossible_vertices=int(np.count_nonzero(w1!=1)),
                  final_outside_count=int(np.count_nonzero(w1%2==0)),
                  support_shift_max_mm=float(shift.max(initial=0)*1000),
                  support_volume_change_cm3=float((signed_volume(support,self.tri)-signed_volume(original,self.tri))*1e6),
                  skin_thickness_changed_mm=0.0)
        available=np.maximum(0,accepted_depth-self.maps["skin"])
        info["fat_compressed_nominal_l"]=float(vertex_area(desired,self.tri)@np.maximum(0,depth-accepted_depth)*1000)
        return support,n,available,compressed,info

    def prepare(self,mat=None,effort=.25):
        pr=super().prepare(mat,effort)
        # Frozen transferred result remains zero through the eye collar even
        # after the R/K neighbor filtering and bone projection.
        desired=pr["base"]+(pr["desired"]-pr["base"])*self.eye_gain[:,None]
        desired[self.eye_locked]=pr["base"][self.eye_locked]
        n=self._carrier_normals(desired)
        rest_n=self._carrier_normals(self.p)
        transported=np.einsum("nij,nj->ni",pr["rot"],rest_n)
        jac=np.array([self.rig.rest[z] for z in self.rig.names])
        mat=pr["mat"];joint=np.einsum("nij,nj->ni",mat[:,:,:3],jac)+mat[:,:,3]
        center=self.w@joint;radial=center-desired
        depth=self.maps["skin"]+self.reference_fat
        support,n,available,compressed,info=self._nested_support(desired,n,depth,radial,transported)
        # If physical depth could not fit, local fat is conserved by the
        # original global target, not forced into the fold. Transport
        # thickness to safe available neighboring/central carrier area.
        area=np.maximum(vertex_area(desired,self.tri),1e-10)
        fat=pr["fat"].copy()
        fat[compressed]=np.minimum(fat[compressed],available[compressed])
        target=float(self.reference_mass.sum());missing=target-float(area@fat)
        safe=(~compressed)&(~self.eye_locked)&(self.maps["bind"]<.72)&(available>.001)
        scale=np.where(safe,available,0.)
        # Equal global column mass; actual closed-shell volume solved again.
        if missing>0 and float(area@scale)>0:fat+=missing*scale/float(area@scale)
        elif missing<0:fat*=target/max(float(area@fat),1e-12)
        pr.update(desired=desired,support=support,normal=n,fat=np.maximum(fat,0),
                  nested=info,contact=self.contact.ContactSurface(support,self.tri))
        return pr

    def _bound_candidates(self,p,ids,prepared,bindings):
        """Eye remains fixed, same 20mm displacement and authored tangent
        bounds. Candidate verification happens AFTER these constraints."""
        p=np.asarray(p,float).copy();n=prepared["normal"][ids];base=prepared["base"][ids]
        if bindings:
            diff=p-prepared["anchor"][ids];t=diff-n*np.sum(diff*n,axis=1,keepdims=True)
            allowance=self.maps["slide"][ids].copy()
            anchor=self.maps["bone_anchor"][ids]
            allowance[anchor]=np.minimum(allowance[anchor],.0029)
            ln=np.linalg.norm(t,axis=1);p+=t*(np.minimum(1,allowance/np.maximum(ln,1e-12))-1)[:,None]
        d=p-base;l=np.linalg.norm(d,axis=1)
        p=base+d*np.minimum(1,.020/np.maximum(l,1e-12))[:,None]
        locked=self.eye_locked[ids];p[locked]=base[locked]
        return p

    def _contact_step(self,p,pr,ids,bindings):
        """True winding-zero exterior candidates only. For a parity-inside
        point whose nearest face is an inward/internal fold, never pull it
        inside another overlapping layer simply to change parity."""
        idx=pr["contact"];w=idx.cross.winding(p[ids])
        ids=ids[w!=0]
        if not len(ids):return np.zeros_like(p),dict(deep=0,resolved=0,conflict=0)
        nearest=idx.nearest.query(p[ids]);d=nearest["distance"]
        deep=(d>.0012)&(~self.eye_locked[ids])
        ids=ids[deep]
        if not len(ids):return np.zeros_like(p),dict(deep=0,resolved=0,conflict=0)
        n=pr["normal"][ids];near={k:v[deep] for k,v in nearest.items()}
        original=p[ids].copy();normal=near["normal"]
        # Only a real verified exterior and non-inward move is allowed.
        candidate=near["point"]+normal*.0004
        candidate=self._bound_candidates(candidate,ids,pr,bindings)
        move=candidate-original
        gap=np.sum((candidate-pr["support"][ids])*n,axis=1)
        align=np.sum(move*n,axis=1)
        valid=(idx.cross.winding(candidate)==0)&(align>=-.00025)&(gap>=self.maps["skin"][ids]-.0002)
        result=original.copy();result[valid]=candidate[valid]
        unresolved=np.flatnonzero(~valid)
        conflict=int(unresolved.size)
        if len(unresolved):
            j=ids[unresolved];q=original[unresolved];n0=n[unresolved]
            axis=np.broadcast_to([0.,1.,0.],n0.shape).copy();axis[abs(n0[:,1])>.82]=[1.,0.,0.]
            a=unit(np.cross(n0,axis));b=unit(np.cross(n0,a))
            dirs=np.stack([n0,unit(n0+.8*a),unit(n0-.8*a),unit(n0+.8*b),unit(n0-.8*b),
                           a,-a,b,-b],axis=1)
            # Search bounded exterior points, not parity-only transitions.
            # Select smallest actual change after cap/tether/contact checks.
            radius=np.array([.004,.008,.012,.018,.026])
            probe=(q[:,None,None,:]+dirs[:,:,None,:]*radius[None,None,:,None]).reshape(len(j),-1,3)
            rid=np.repeat(j,probe.shape[1]);flat=self._bound_candidates(probe.reshape(-1,3),rid,pr,bindings)
            probe=flat.reshape(probe.shape)
            wind=idx.cross.winding(flat).reshape(probe.shape[:2])
            move=probe-q[:,None];gap=np.sum((probe-pr["support"][j,None,:])*n0[:,None],axis=2)
            legit=(wind==0)&(gap>=self.maps["skin"][j,None]-.0002)&(np.sum(move*n0[:,None],axis=2)>=-.00025)
            score=np.where(legit,np.linalg.norm(move,axis=2),np.inf)
            best=np.argmin(score,axis=1);ok=np.isfinite(score[np.arange(len(j)),best])
            result[unresolved[ok]]=probe[ok,best[ok]]
            valid[unresolved[ok]]=True
        shift=np.zeros_like(p);shift[ids]=result-original
        return shift,dict(deep=int(len(ids)),resolved=int(valid.sum()),conflict=conflict)

    def _bone_step(self,p,pr,active):
        """Actual vertices and triangle centroids; Newton step on source
        implicit bone field, not an unsigned closest-bone-center push."""
        n=len(p);t=self.tri;ids=np.flatnonzero(active)
        faces=np.flatnonzero(active[t].any(axis=1))
        point=np.vstack([p[ids],p[t[faces]].mean(1)])
        sd=self.model.bones.evaluate(point,pr["mat"]);bad=np.flatnonzero(sd<-.00245)
        out=np.zeros_like(p);cnt=np.zeros(n)
        if len(bad):
            q=point[bad];eps=.00035
            grad=np.column_stack([(self.model.bones.evaluate(q+v,pr["mat"])-self.model.bones.evaluate(q-v,pr["mat"]))/(2*eps) for v in np.eye(3)*eps])
            move=grad*((-.00215-sd[bad])/np.maximum(np.sum(grad*grad,axis=1),1e-9))[:,None]
            length=np.linalg.norm(move,axis=1);move*=np.minimum(1,.014/np.maximum(length,1e-12))[:,None]
            direct=bad<len(ids);vi=ids[bad[direct]]
            ok=~self.eye_locked[vi];vi=vi[ok];out[vi]=move[direct][ok];cnt[vi]=1
            fi=faces[bad[~direct]-len(ids)]
            refs=t[fi];free=~self.eye_locked[refs]
            factor=3/np.maximum(1,free.sum(1))
            fmove=move[~direct]*factor[:,None]
            for k in range(3):
                valid=free[:,k];jj=refs[valid,k]
                np.add.at(out,jj,fmove[valid]);np.add.at(cnt,jj,1.)
        return out/np.maximum(cnt[:,None],1.),dict(violations=int(len(bad)),max_mm=float(np.maximum(0,-sd).max(initial=0)*1000))

    def _propagate(self,d):
        # Local boundary continuity, without averaging away actual contact
        # displacements. Only neighboring unchanged vertices get the collar.
        m=np.linalg.norm(d,axis=1)>1e-8
        broad=d
        for _ in range(2):broad=.5*broad+.5*(self.W@broad)
        return d+np.where(m[:,None],0.,.45*broad)

    def _compensate_fat(self,p,pr,moved,bindings):
        """Compensate closed volume in safe untouched regions, not at solved
        contacts, locked eye, or bone anchors. Same immutable reference target."""
        n=pr["normal"];support=pr["support"];skin=self.maps["skin"]
        target=self.reference_fat_volume;v0=signed_volume(support,self.tri)
        fat=np.maximum(0,np.sum((p-support)*n,axis=1)-skin)
        winding=pr["contact"].cross.winding(p)
        bone=self.model.bones.evaluate(p,pr["mat"])
        unsafe=moved|self.eye_locked|self.maps["bone_anchor"]|(winding!=0)|(bone<.004)
        collar=unsafe.astype(float)
        for _ in range(3):collar=np.maximum(collar,.8*(self.W@collar))
        safe=(1-np.clip(collar,0,1))*fat
        safe[unsafe]=0
        ids=np.arange(len(p))
        def make(s):
            q=p+n*(safe*s)[:,None]
            q=self._bound_candidates(q,ids,pr,bindings)
            out=q-n*skin[:,None]
            return q,out,signed_volume(out,self.tri)-v0
        lo,hi=-.95,1.6
        for _ in range(13):
            mid=(lo+hi)*.5
            if make(mid)[2]<target:lo=mid
            else:hi=mid
        q,out,actual=make((lo+hi)*.5)
        return q,out,actual,dict(safe_vertices=int((safe>0).sum()),
            compensation_max_mm=float(np.linalg.norm(q-p,axis=1).max()*1000),
            compensation_scale=float((lo+hi)*.5))

    def solve(self,prepared,bindings=True):
        import time
        initial=super().solve(prepared,bindings)
        p=initial["points"].copy();before=p.copy();pr=prepared;n=pr["normal"]
        all_ids=np.arange(len(p));active=np.ones(len(p),bool);moved=np.zeros(len(p),bool);history=[]
        first=pr["contact"].query(p);depth=first["distance"]*1000
        initial_p99=float(np.percentile(depth,99)) if len(depth) else 0.
        for _ in range(3):
            ids=np.flatnonzero(active)
            dc,cm=self._contact_step(p,pr,ids,bindings)
            q=self._bound_candidates(p+self._propagate(dc),all_ids,pr,bindings)
            db,bm=self._bone_step(q,pr,active)
            q=self._bound_candidates(q+self._propagate(db),all_ids,pr,bindings)
            delta=np.linalg.norm(q-p,axis=1);recent=delta>1e-7
            moved|=recent;p=q
            active=recent|((self.W@recent.astype(float))>0)
            active|=(self.W@active.astype(float))>0
            history.append(dict(contact=cm,bone=bm,changed_vertices=int(recent.sum())))
        p,fat_outer,actual,comp=self._compensate_fat(p,pr,moved,bindings)
        support=pr["support"];skin=self.maps["skin"];gap=np.sum((p-support)*n,axis=1)
        bind_diff=p-pr["anchor"];tangent=bind_diff-n*np.sum(bind_diff*n,axis=1,keepdims=True)
        slide=np.linalg.norm(tangent,axis=1);a,b=self.a,self.b
        strain=abs(np.linalg.norm(p[a]-p[b],axis=1)/np.maximum(self.rest_lengths,1e-12)-1)
        t=self.tri;base=pr["base"];f=unit(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]))
        n0=unit(np.cross(base[t[:,1]]-base[t[:,0]],base[t[:,2]]-base[t[:,0]]))
        fa,fb=self.di_faces.T;cos25=np.cos(np.deg2rad(25.));rot=np.mean(pr["rot"][t],axis=1)
        expected=unit(np.einsum("nij,nj->ni",rot,self.rest_normal))
        metric=dict(initial["metric"])
        metric.update(fat_volume_cm3=actual*1e6,fat_volume_error_pct=abs(actual/self.reference_fat_volume-1)*100,
            max_bone_slide_mm=float(slide[self.maps["bone_anchor"]].max(initial=0)*1000),
            strain_p95_pct=float(np.percentile(strain,95)*100),max_strain_pct=float(strain.max()*100),
            support_column_inside=int((gap<-.00001).sum()),min_support_gap_mm=float(gap.min()*1000),
            max_displacement_mm=float(np.linalg.norm(p-base,axis=1).max()*1000),
            new_flips=int((np.sum(f*n0,axis=1)<=0).sum()),transported_flips=int((np.sum(f*expected,axis=1)<=0).sum()),
            new_sharp_edges=int(((np.sum(n0[fa]*n0[fb],axis=1)>=cos25)&(np.sum(f[fa]*f[fb],axis=1)<cos25)).sum()),
            fat_thickness_min_mm=float((gap-skin).min()*1000),fat_thickness_max_mm=float((gap-skin).max()*1000),
            skin_thickness_error_mm=float(np.max(abs(np.linalg.norm(p-fat_outer,axis=1)-skin))*1000),
            protected_eye_displacement_mm=float(np.linalg.norm(p[self.eye_locked]-base[self.eye_locked],axis=1).max(initial=0)*1000),
            initial_support_inside_count=int(len(first["ids"])),initial_support_p99_mm=initial_p99,
            local_contact_change_max_mm=float(np.linalg.norm(p-before,axis=1).max()*1000),
            local_contact_change_p95_mm=float(np.percentile(np.linalg.norm(p-before,axis=1),95)*1000),
            nested_support=pr["nested"],contact_history=history,fat_compensation=comp)
        return dict(points=p,support=support,fat_outer=fat_outer,skin_thickness=skin,fat_thickness=gap-skin,metric=metric)
