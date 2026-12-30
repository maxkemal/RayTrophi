
#include "Hair/HairSystem.h"
#include "HairSurfaceFrame.h"
#include "HairGuideDynamicsRuntime.h"
#include "HairGuideFramePolar.h"
#include "PerfProfile.h"
#include "Triangle.h"
#include "TriangleMesh.h"
#include "Quaternion.h"
#include <mutex>

namespace Hair {

void HairSystem::updateSkinnedGroom(const std::string& groomName, const std::vector<Matrix4x4>& boneMatrices) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    auto it = m_grooms.find(groomName);
    if (it == m_grooms.end()) return;
    
    HairGroom& groom = it->second;
    if (!groom.isVisible) { GuideDynamics::suspend(*this,groom); return; }
    if (groom.bound.empty()) return;

    // Hash every actual pose/transform/shape channel; a fixed simulation clock
    // also wakes a dynamic groom when the visible skeleton is momentarily still.
    const bool moved=GuideDynamics::poseChanged(*this,groom,boneMatrices,m_envTime,m_envForce!=nullptr);
    if(ChildSurface::canDeferGoal(*this,groom)&&(moved||GpuGuideGoal::has(*this,groomName))){
        if(moved){RTPERF_FRAME_SCOPE("sim.hair.gpu_goal_defer");GpuGuideGoal::mark(*this,groomName,boneMatrices);m_bvhDirty=m_cpuBvhDirty=true;}
        return;
    }
    // SceneUI re-visits this exact published pose after the ordered viewport
    // upload. It needs neither a second CPU pose nor a second GPU upload.
    // The explicit CPU consumer ForceScope still materializes on demand.
    if(!moved&&!groom.isDirty&&!GpuGuideGoal::forcing&&GpuGuideGoal::has(*this,groomName)){
        RTPERF_FRAME_SCOPE("sim.hair.gpu_goal_duplicate_skip");return;
    }
    const bool deferred=GpuGuideGoal::consume(*this,groomName);
    if(!deferred&&!moved&&!groom.isDirty&&!GuideDynamics::wake(*this,groom))return;
    RTPERF_FRAME_SCOPE("sim.hair.step");
    if(groom.isDirty) ChildSurface::notifyFrameGroomEdit(*this,groomName);
    groom.isDirty = false; // We are processing it now

    bool anyChange = false;

    // Lock the scalp meshes once, and hoist the node-level matrices out of the loop:
    // rootMat is the SAME for every strand of a groom (it is the mesh node transform),
    // so inverting/transposing it per strand was pure per-frame waste.
    const auto boundLocked = groom.bound.lockMeshes();
    const int boundCount   = (int)groom.bound.size();
    const Matrix4x4 bindNormal=groom.initialMeshTransform.inverse().transpose();
    float horseScale=0.f;std::vector<uint32_t> priorContacts;bool neckBindingCold=false;
    const bool orderedGpu=!GpuGuideGoal::forcing&&RasterPoseHandoff::active&&RasterPoseHandoff::active->deferring&&!RasterPoseHandoff::active->rt&&boundLocked.size()==1&&boundLocked[0]&&boundLocked[0]->geometry;
    if(orderedGpu){
        std::lock_guard guard(GuideDynamics::guard);
        if(auto it=GuideDynamics::systems.find(this);it!=GuideDynamics::systems.end()){
            if(auto scale=it->second.frame.horseScale.find(groom.boundMeshName);scale!=it->second.frame.horseScale.end())horseScale=scale->second;
            for(const auto& [n,s]:it->second.grooms)if(s.neck.topology==boundLocked[0]->geometry.get())
                priorContacts.insert(priorContacts.end(),s.neck.skinVertices.begin(),s.neck.skinVertices.end());
            if(horseScale>0)for(const auto& [name,h]:m_grooms){
                if(!h.isVisible||h.params.useMeshMap||!GuideDynamics::dynamic(h)||h.bound.meshes.size()!=1||h.bound.meshes[0].lock()!=boundLocked[0])continue;
                auto e=it->second.grooms.find(name);if(e==it->second.grooms.end()){neckBindingCold=true;break;}
                const auto& st=e->second.neck;
                if(st.topology!=boundLocked[0]->geometry.get()||st.guides!=h.guides.data()||st.count!=h.guides.size()||st.points!=h.params.pointsPerStrand||st.vertexCount!=boundLocked[0]->geometry->get_vertex_count()){neckBindingCold=true;break;}
            }
        }
    }
    const auto& posedSurface=ChildSurface::frameSurface(*this,groom,&boneMatrices,
        orderedGpu?ChildSurface::SurfaceNeed::Guide:ChildSurface::SurfaceNeed::Full,horseScale,&priorContacts,neckBindingCold);

    // Each guide is independent (reads the scalp, writes only its own points), so this
    // parallelises cleanly. Signed loop variable: MSVC only implements OpenMP 2.0.
    const int guideCount = (int)groom.guides.size();
    {
    RTPERF_FRAME_SCOPE("sim.hair.guide_pose");
    #pragma omp parallel for schedule(static)
    for (int gi = 0; gi < guideCount; ++gi) {
        HairStrand& strand = groom.guides[gi];
        // Unsigned compare on purpose: an unbound strand carries 0xFFFFFFFF, which a
        // signed compare would read as -1 and wrongly accept.
        if (strand.triangleIndex >= (uint32_t)boundCount) continue;
        Triangle scratch;   // per-thread stack facade
        const Triangle* triPtr = groom.bound.resolve(boundLocked, strand.triangleIndex, scratch);
        if (!triPtr) continue;
        const Triangle& tri = *triPtr;

        float u = strand.barycentricUV.u;
        float v = strand.barycentricUV.v;
        float w = 1.0f - u - v;

        // 1. Calculate BIND FRAME (B0)
        Vec3 rawV0 = tri.getOriginalVertexPosition(0);
        Vec3 rawV1 = tri.getOriginalVertexPosition(1);
        Vec3 rawV2 = tri.getOriginalVertexPosition(2);
        
        Vec3 rawN0 = ChildSurface::unit(tri.getOriginalVertexNormal(0)*w +
                       tri.getOriginalVertexNormal(1)*u + tri.getOriginalVertexNormal(2)*v,Vec3(0,1,0));
        
        // Consistent tangent in local bind space
        Vec3 rawT0 = ChildSurface::tangent(rawV1-rawV0,rawN0);

        // ORIGIN of the bind frame must be the point the rest pose was authored around,
        // not a freshly measured one. restGroomedPositions comes from generation, where
        // the root was sampled off the scalp's CURRENT surface via sampleTriangleSurface;
        // re-deriving the origin here from getOriginalVertexPosition + initialMeshTransform
        // lands in a different space whenever the scalp was posed (or the node transform
        // is not identity), and the constant difference is added to every strand — which
        // is exactly the "hair follows the object but sits far away" symptom. baseRootPos
        // is the generation-time root and is by construction in the same space as the rest
        // pose, so (rest - P0) stays the small root-relative shape offset it is meant to be.
        // The rotation part was already correct, so the measured frame axes are kept.
        Vec3 P0 = strand.baseRootPos;
        Vec3 N0 = ChildSurface::unit(bindNormal.transform_vector(rawN0),Vec3(0,1,0));
        Vec3 T0 = ChildSurface::tangent(groom.initialMeshTransform.transform_vector(rawT0),N0);
        
        Vec3 B0 = Vec3::cross(N0, T0).normalize();
        T0 = Vec3::cross(B0, N0).normalize();

        // 2. Actual posed triangle: skin each vertex (including ShapeBase)
        // first, then barycentric interpolation. Interpolating weights before
        // skinning gives cross terms and can detach roots from the skin.
        const auto* f = posedSurface.boundFace(strand.triangleIndex);
        if (!f) continue;
        Vec3 P1 = posedSurface.mix(*f, &ChildSurface::Vertex::p, u, v);
        Vec3 N1 = ChildSurface::unit(posedSurface.mix(*f, &ChildSurface::Vertex::n, u, v), N0);
        Vec3 T1 = ChildSurface::tangent(posedSurface.vertices[f->v[1]].p - posedSurface.vertices[f->v[0]].p, N1);
        Vec3 B1 = Vec3::cross(N1, T1).normalize();
        // For short laid fur the first triangle edge is not a material direction.
        // Under shear adjacent triangles may rotate that edge very differently.
        // Transport the orthonormal frame by the polar rotation of BOTH edges;
        // roots, guide lengths and the long dynamic mane/tail path stay unchanged.
        if (!groom.params.useDynamics && strand.baseLength > 0.f &&
            strand.baseLength <= GuideDynamics::shortLength) {
            auto edges = [](const Vec3& u, const Vec3& v, const Vec3& t, const Vec3& b) {
                return GuideFrame::Edges2{Vec3::dot(u,t),Vec3::dot(u,b),Vec3::dot(v,t),Vec3::dot(v,b)};
            };
            const auto a = edges(groom.initialMeshTransform.transform_vector(rawV1-rawV0),
                                 groom.initialMeshTransform.transform_vector(rawV2-rawV0),T0,B0);
            const auto& vtx = posedSurface.vertices;
            const auto b = edges(vtx[f->v[1]].p-vtx[f->v[0]].p,vtx[f->v[2]].p-vtx[f->v[0]].p,T1,B1);
            float cs, sn;
            if (GuideFrame::twist(a,b,cs,sn)) {
                T1 = ChildSurface::unit(T1*cs+B1*sn,T1);
                B1 = ChildSurface::unit(Vec3::cross(N1,T1),B1);
            }
        }
        strand.rootNormal = N1;

        // 3. Construct Frame-to-Frame Transformation Matrix (R)
        // We want R that transforms (X0, Y0, Z0) to (X1, Y1, Z1)
        // Basis matrices (as columns): M0 = [T0 B0 N0], M1 = [T1 B1 N1]
        // R = M1 * M0^-1 = M1 * M0^T (since orthonormal)
        Matrix4x4 R;
        R.m[0][0] = T1.x*T0.x + B1.x*B0.x + N1.x*N0.x;
        R.m[0][1] = T1.x*T0.y + B1.x*B0.y + N1.x*N0.y;
        R.m[0][2] = T1.x*T0.z + B1.x*B0.z + N1.x*N0.z;
        R.m[1][0] = T1.y*T0.x + B1.y*B0.x + N1.y*N0.x;
        R.m[1][1] = T1.y*T0.y + B1.y*B0.y + N1.y*N0.y;
        R.m[1][2] = T1.y*T0.z + B1.y*B0.z + N1.y*N0.z;
        R.m[2][0] = T1.z*T0.x + B1.z*B0.x + N1.z*N0.x;
        R.m[2][1] = T1.z*T0.y + B1.z*B0.y + N1.z*N0.y;
        R.m[2][2] = T1.z*T0.z + B1.z*B0.z + N1.z*N0.z;
        R.m[3][3] = 1.0f;

        if (strand.groomedPositions.size() != strand.restGroomedPositions.size()) {
            strand.restGroomedPositions = strand.groomedPositions;
        }

        for (size_t i = 0; i < strand.groomedPositions.size(); ++i) {
            Vec3 oldPt = strand.restGroomedPositions[i];
            Vec3 localOffset = oldPt - P0;
            Vec3 revolvedOffset = R.transform_vector(localOffset); 
            strand.groomedPositions[i] = P1 + revolvedOffset;
        }
    }
    } // guide pose diagnostics
    anyChange = guideCount > 0;

    if (anyChange) {
        ChildSurface::PaletteScope surfacePalette(boneMatrices);
        NeckContact::Scope skinContact(posedSurface,boundLocked.size()==1&&boundLocked[0]?boundLocked[0]->geometry.get():nullptr);
        GuideDynamics::TickScope tick;
        restyleGroom(groomName, m_envForce, m_envTime);   // apply the scene force field in the Verlet
        if(!GpuGuideGoal::forcing)m_bvhDirty = true;
    }
}



} // namespace Hair
