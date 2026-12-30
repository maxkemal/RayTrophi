#include "Hair/BodyMane.h"

#include "Animation/BodyCage.h"
#include "Animation/RigBodyMotion.h"
#include "Animation/RigTemplates.h"
#include "Hair/BodyScaleHelper.h"
#include "Hair/HairSystem.h"
#include "HairChildSurface.h"
#include "HairCinematicLighting.h"
#include "HorseLongGroom.h"
#include "Renderer.h"
#include "Triangle.h"
#include "scene_ui.h"

#include <algorithm>
#include <cmath>

namespace Hair {
namespace {

std::string uniqueManeName(const HairSystem& system, const std::string& requested) {
    const std::string base = requested.empty() ? "HairGroom_mane" : requested;
    std::string candidate = base;
    for (int suffix = 1; system.exists(candidate); ++suffix) {
        candidate = base + "_" + std::to_string(suffix);
    }
    return candidate;
}

// Game cards consume one *_mane group; keep its established single LOD budget.
// Cinematic has three distinct native grooms, so forelock guides never steal a
// mane child's nearest-3 slots at the poll and each material can be edited.
bool createHorseLong(UIContext& ctx,const std::string& base,
                     const std::vector<std::shared_ptr<Triangle>>& tris,bool cinematic,
                     std::vector<HairGroom>* out,bool initCoat) {
    if(tris.empty())return false;
    const float scale=meshBindHeightOf(tris)/HorseLong::ReferenceHeight;
    if(!(scale>1e-5f))return false;
    auto cv=[](const Vec3& v){return HorseLong::V{v.x,v.y,v.z};};
    auto vec=[](HorseLong::V v){return Vec3(v.x,v.y,v.z);};
    std::vector<HorseLong::Triangle> surface(tris.size());
    for(size_t i=0;i<tris.size();++i)for(int j=0;j<3;++j){
        surface[i].p[j]=cv(tris[i]->getOriginalVertexPosition(j)/scale);
        surface[i].n[j]=cv(tris[i]->getOriginalVertexNormal(j));
    }
    auto groups=HorseLong::build(surface);
    if(std::any_of(groups.begin(),groups.end(),[](const auto& g){return g.guides.empty();})){
        SCENE_LOG_WARN("[BodyMane] Horse root surface missing; retaining legacy mane fallback");return false;
    }
    auto& sys=ctx.renderer.getHairSystem();
    const auto xf=tris.front()->getTransformMatrix(),nx=xf.inverse().transpose();
    for(unsigned groomID=0;groomID<(cinematic?3u:1u);++groomID){
        HairGroom g;g.name=uniqueManeName(sys,base+(groomID==2?"_tail":groomID==1?"_forelock":"_mane"));
        g.initialMeshTransform=xf;g.transform.setIdentity();g.boundMeshName=tris.front()->getNodeName();
        auto& mp=g.params;mp.useMeshMap=false;mp.useDynamics=true;mp.interpolatedPerGuide=HorseLong::Children;
        mp.pointsPerStrand=HorseLong::Points;mp.useBSpline=true;mp.subdivisions=0;mp.rootRadius=(groomID==2?.000088f:.000079f)*scale;mp.tipRadius=.000004f*scale;
        mp.clumpiness=.33f;mp.gravity=0.f;mp.forceInfluence=0;mp.childRadius=.012f*scale;
        mp.frizz=.003f;mp.roughness=.005f;mp.physicsMass=1;mp.physicsDamping=.95f;mp.physicsStiffness=.10f;
        auto& m=g.material;m.colorMode=HairMaterialParams::ColorMode::MELANIN;m.melanin=.39f;m.melaninRedness=.35f;
        m.randomValue=.035f;m.randomHue=.018f;m.roughness=.20f;m.radialRoughness=.26f;m.specularTint=.70f;
        m.tint=0;m.ior=1.46f;m.diffuseSoftness=.33f;
        std::vector<std::shared_ptr<Triangle>> bound;std::vector<float> lens;
        for(unsigned k=(cinematic?groomID:0u);k<(cinematic?groomID+1:3u);++k){
            const auto& group=groups[k];uint32_t baseSlot=uint32_t(bound.size());
            for(auto f:group.faces)bound.push_back(tris[f]);
            for(const auto& q:group.guides){
                const auto& tri=*tris[group.faces[q.slot]];const float w=1-q.u-q.v;
                HairStrand s{};s.strandID=uint32_t(g.guides.size());s.type=StrandType::GUIDE;
                s.meshMaterialID=tri.getMaterialID();s.materialID=mp.defaultMaterialID;s.randomSeed=q.seed;
                s.triangleIndex=baseSlot+q.slot;s.barycentricUV=Vec2(q.u,q.v);
                s.rootUV=tri.t_ref(0)*w+tri.t_ref(1)*q.u+tri.t_ref(2)*q.v;
                s.rootNormal=ChildSurface::unit(nx.transform_vector(tri.getOriginalVertexNormal(0)*w+tri.getOriginalVertexNormal(1)*q.u+tri.getOriginalVertexNormal(2)*q.v),Vec3(0,1,0));
                s.rootRadius=q.r0*scale;s.tipRadius=q.r1*scale;s.hasCoatColor=false;
                s.baseRootPos=xf.transform_point(vec(q.p[0])*scale);
                for(unsigned j=0;j<HorseLong::Points;++j){
                    float u=float(j)/(HorseLong::Points-1);auto p=xf.transform_point(vec(q.p[j])*scale);
                    s.points.push_back({p,HorseLong::radius(q,u)*scale,u});s.groomedPositions.push_back(p);
                }
                s.baseLength=s.length();s.restGroomedPositions=s.groomedPositions;
                lens.push_back(s.baseLength);g.guides.push_back(std::move(s));
            }
        }
        mp.guideCount=uint32_t(g.guides.size());std::nth_element(lens.begin(),lens.begin()+lens.size()/2,lens.end());mp.length=lens[lens.size()/2];
        g.bound.build(bound);const auto name=g.name;
        if(!sys.appendGroom(std::move(g)))return false;
        CinematicLighting::set(sys,name,3);
        auto* added=sys.getGroom(name);
        // Capture bind curves once; re-pose immediately if authored mid-animation.
        // Future ticks still use the same fixed-step guide collision/latency solver.
        if(added->bound.hasSkinData())sys.updateSkinnedGroom(name,ctx.renderer.finalBoneMatrices);
        else sys.regenerateInterpolated(name);
        if(out)out->push_back(*added);
    }
    if(auto* coat=initCoat?sys.getGroom(base):nullptr;coat&&coat->boundMeshName==tris.front()->getNodeName()&&coat->params.useMeshMap){
        auto& m=coat->material;m.roughness=.34f;m.radialRoughness=.36f;m.specularTint=.76f;
        m.tint=.25f;m.tintColor=Vec3(1,.78f,.56f); // packed per-root bay colour is retained
    }
    return true;
}

struct TriCache {
    Vec3 a, b, c;
    Vec3 n;
    Vec3 bmin, bmax;
};

Vec3 closestPointOnTri(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;
    const float d1 = Vec3::dot(ab, ap);
    const float d2 = Vec3::dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    const Vec3 bp = p - b;
    const float d3 = Vec3::dot(ab, bp);
    const float d4 = Vec3::dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        return a + ab * v;
    }

    const Vec3 cp = p - c;
    const float d5 = Vec3::dot(ab, cp);
    const float d6 = Vec3::dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / (d2 - d6);
        return a + ac * w;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    return a + ab * v + ac * w;
}

bool closestBoundRoot(const ChildSurface::Surface& surface,const Vec3& desired,HairStrand& strand){
    float best=std::numeric_limits<float>::max(),u=0,v=0;const ChildSurface::Face* chosen=nullptr;
    for(const auto& f:surface.allFaces){
        const auto a=surface.vertices[f.v[0]].rest,b=surface.vertices[f.v[1]].rest,c=surface.vertices[f.v[2]].rest;
        const auto ab=b-a,ac=c-a;const float aa=ab.length_squared(),bb=ac.length_squared(),cross=Vec3::dot(ab,ac),den=aa*bb-cross*cross;
        if(den<=1e-20f)continue;const auto cp=closestPointOnTri(desired,a,b,c),d=cp-a;const float dist=(cp-desired).length_squared();
        if(dist>=best)continue;best=dist;u=std::clamp((bb*Vec3::dot(d,ab)-cross*Vec3::dot(d,ac))/den,0.f,1.f);v=std::clamp((aa*Vec3::dot(d,ac)-cross*Vec3::dot(d,ab))/den,0.f,1.f-u);chosen=&f;
    }
    if(!chosen)return false;
    // Exact same posed vertex-first barycentric frame as the animated guide.
    const float w=1.f-u-v;strand.triangleIndex=chosen->slot;strand.barycentricUV=Vec2(u,v);
    strand.baseRootPos=surface.mix(*chosen,&ChildSurface::Vertex::p,u,v);
    strand.rootNormal=ChildSurface::unit(surface.mix(*chosen,&ChildSurface::Vertex::n,u,v),Vec3(0,1,0));
    strand.rootUV=Vec2(chosen->uv[0].u*w+chosen->uv[1].u*u+chosen->uv[2].u*v,chosen->uv[0].v*w+chosen->uv[1].v*u+chosen->uv[2].v*v);
    strand.meshMaterialID=chosen->material;
    strand.points[0].position=strand.baseRootPos;strand.groomedPositions[0]=strand.baseRootPos;strand.restGroomedPositions[0]=strand.baseRootPos;
    return true;
}

bool projectOutsideSurface(Vec3& p,
                           const std::vector<TriCache>& tris,
                           float minClear,
                           bool snapAlways,
                           Vec3* outNormal = nullptr) {
    float bestD2 = 1e20f;
    Vec3 bestCp = p;
    Vec3 bestN(0.0f, 1.0f, 0.0f);
    for (const auto& t : tris) {
        if (p.x < t.bmin.x - 0.12f || p.x > t.bmax.x + 0.12f ||
            p.y < t.bmin.y - 0.12f || p.y > t.bmax.y + 0.12f ||
            p.z < t.bmin.z - 0.12f || p.z > t.bmax.z + 0.12f) {
            continue;
        }
        const Vec3 cp = closestPointOnTri(p, t.a, t.b, t.c);
        const Vec3 diff = p - cp;
        const float d2 = Vec3::dot(diff, diff);
        if (d2 < bestD2) {
            bestD2 = d2;
            bestCp = cp;
            bestN = t.n;
        }
    }
    if (bestD2 >= 1e19f) {
        return false;
    }
    if (outNormal) {
        *outNormal = bestN;
    }
    const float signedDist = Vec3::dot(p - bestCp, bestN);
    if (snapAlways || signedDist < minClear) {
        p = bestCp + bestN * minClear;
        return true;
    }
    return false;
}

} // namespace

void maybeCreateBodyManeGroom(UIContext& ctx,
                              const std::string& mesh_name,
                              const std::string& base_groom_name,
                              const HairGenerationParams& base_params,
                              const std::vector<std::shared_ptr<Triangle>>& triangles,
                              std::vector<HairGroom>* out_created,bool initialize_created_coat) {
    const std::string cinematicSuffix="__Anatomy_skin",gameSuffix="_Body";
    const bool cinematic=mesh_name.size()>cinematicSuffix.size()&&mesh_name.ends_with(cinematicSuffix);
    const bool game=mesh_name.size()>gameSuffix.size()&&mesh_name.ends_with(gameSuffix);
    if(!base_params.useMeshMap||(!cinematic&&!game))return;
    const std::string charName=mesh_name.substr(0,mesh_name.size()-(cinematic?cinematicSuffix.size():gameSuffix.size()));
    std::string rigTemplateId;
    for (const auto& model : ctx.scene.importedModelContexts) {
        if (model.importName == charName) {
            rigTemplateId = model.rigTemplateId;
            break;
        }
    }
    if (rigTemplateId.empty()) {
        SCENE_LOG_WARN("[BodyMane] Could not resolve rigTemplateId for character '" + charName + "'");
        return;
    }

    const nlohmann::json* bodyDef = nullptr;
    for (const auto& def : RigBody::definitions()) {
        if (def.value("rig", std::string()) == rigTemplateId) {
            bodyDef = &def;
            break;
        }
    }
    if (!bodyDef) {
        SCENE_LOG_WARN("[BodyMane] No body definition matches rigTemplateId '" + rigTemplateId + "'");
        return;
    }
    if (!bodyDef->contains("mane") || !(*bodyDef)["mane"].is_object()) {
        return; // Species without a mane (e.g. wolf, fox, puma)
    }

    const auto& maneDoc = (*bodyDef)["mane"];
    if (!maneDoc.contains("crest") || !maneDoc["crest"].is_array() || maneDoc["crest"].size() < 2) {
        SCENE_LOG_WARN("[BodyMane] Invalid mane.crest for rig '" + rigTemplateId + "'");
        return;
    }

    if(rigTemplateId=="horse"&&createHorseLong(ctx,base_groom_name,triangles,cinematic,out_created,initialize_created_coat))return;

    const float tmplH = Hair::templateBindHeightOf(rigTemplateId);
    const float bodyH = Hair::meshBindHeightOf(triangles);
    const float scale = (tmplH > 1e-4f && bodyH > 1e-4f) ? std::clamp(bodyH / tmplH, 0.1f, 5.0f) : 1.0f;

    const auto& crest = maneDoc["crest"];
    const float tailZ = maneDoc.value("tail_z", -999.0f) * scale;
    const float tailLen = maneDoc.value("tail_length", 0.0f) * scale;
    const float crestRadius = 0.045f * scale;
    const float tailRadius = 0.03f * scale;

    auto readV3 = [](const nlohmann::json& j, const char* k, Vec3 def) -> Vec3 {
        if (j.contains(k) && j[k].is_array() && j[k].size() >= 3) {
            return Vec3(j[k][0].get<float>(), j[k][1].get<float>(), j[k][2].get<float>());
        }
        return def;
    };
    const Vec3 sideDir = readV3(maneDoc, "side", Vec3(0.85f, -0.52f, 0.0f)).normalize();
    const Vec3 foreDir = readV3(maneDoc, "forelock_dir", Vec3(0.0f, -0.75f, 0.66f)).normalize();
    const Vec3 tailDir = readV3(maneDoc, "tail_dir", Vec3(0.0f, -0.96f, -0.28f)).normalize();
    const Vec3 maneColor = readV3(maneDoc, "color", Vec3(0.008f, 0.006f, 0.005f));
    const float forelockZ = crest.size() >= 2 ? crest[crest.size() - 2][0].get<float>() * scale : 999.0f;

    // Precompute cumulative arc-length along crest polyline for a continuous gap-free root row.
    std::vector<float> crestArc(crest.size(), 0.0f);
    for (size_t i = 1; i < crest.size(); ++i) {
        const float dz = (crest[i][0].get<float>() - crest[i - 1][0].get<float>()) * scale;
        const float dy = (crest[i][1].get<float>() - crest[i - 1][1].get<float>()) * scale;
        crestArc[i] = crestArc[i - 1] + std::sqrt(dz * dz + dy * dy);
    }
    const float totalCrestLen = crestArc.back();
    const float sideSign = (sideDir.x >= 0.0f) ? 1.0f : -1.0f;
    const Vec3 oneSideN(sideSign, 0.0f, 0.0f);

    std::vector<std::shared_ptr<Triangle>> maneTris;
    std::vector<TriCache> bodyNearTris;
    float cMinZ = 1e9f, cMaxZ = -1e9f, cMinY = 1e9f, cMaxY = -1e9f;
    for (size_t i = 0; i < crest.size(); ++i) {
        const float cz = crest[i][0].get<float>() * scale;
        const float cy = crest[i][1].get<float>() * scale;
        cMinZ = (std::min)(cMinZ, cz);
        cMaxZ = (std::max)(cMaxZ, cz);
        cMinY = (std::min)(cMinY, cy);
        cMaxY = (std::max)(cMaxY, cy);
    }
    const float padNear = 0.45f * scale;
    for (const auto& tri : triangles) {
        const Vec3 a = tri->getOriginalVertexPosition(0);
        const Vec3 b = tri->getOriginalVertexPosition(1);
        const Vec3 cPos = tri->getOriginalVertexPosition(2);
        const Vec3 c = (a + b + cPos) * (1.0f / 3.0f);
        if (c.z >= cMinZ - padNear && c.z <= cMaxZ + padNear &&
            c.y >= cMinY - padNear && c.y <= cMaxY + padNear) {
            Vec3 n = tri->getOriginalVertexNormal(0) +
                     tri->getOriginalVertexNormal(1) +
                     tri->getOriginalVertexNormal(2);
            if (n.length() < 1e-5f) {
                n = Vec3::cross(b - a, cPos - a);
            }
            if (n.length() > 1e-6f) {
                TriCache tc;
                tc.a = a;
                tc.b = b;
                tc.c = cPos;
                tc.n = n.normalize();
                tc.bmin = Vec3((std::min)({a.x, b.x, cPos.x}),
                               (std::min)({a.y, b.y, cPos.y}),
                               (std::min)({a.z, b.z, cPos.z}));
                tc.bmax = Vec3((std::max)({a.x, b.x, cPos.x}),
                               (std::max)({a.y, b.y, cPos.y}),
                               (std::max)({a.z, b.z, cPos.z}));
                bodyNearTris.push_back(tc);
            }
        }
        float bestD2 = 1e9f;
        for (size_t i = 0; i + 1 < crest.size(); ++i) {
            const float z0 = crest[i][0].get<float>() * scale, y0 = crest[i][1].get<float>() * scale;
            const float z1 = crest[i + 1][0].get<float>() * scale, y1 = crest[i + 1][1].get<float>() * scale;
            const float dz = z1 - z0, dy = y1 - y0;
            const float seg2 = dz * dz + dy * dy;
            const float t = seg2 > 1e-8f ? std::clamp(((c.z - z0) * dz + (c.y - y0) * dy) / seg2, 0.0f, 1.0f) : 0.0f;
            const float pz = z0 + dz * t, py = y0 + dy * t;
            const float d2 = c.x * c.x + (c.z - pz) * (c.z - pz) + (c.y - py) * (c.y - py);
            if (d2 < bestD2) bestD2 = d2;
        }
        if ((bestD2 <= crestRadius * crestRadius && (c.z < forelockZ || std::abs(c.x) <= 0.025f * scale)) ||
            (tailLen > 0.01f * scale && c.z <= tailZ + tailRadius)) {
            maneTris.push_back(tri);
        }
    }
    if (maneTris.empty()) {
        SCENE_LOG_WARN("[BodyMane] No crest/tail triangles found on '" + mesh_name + "'");
        return;
    }

    auto& system = ctx.renderer.getHairSystem();
    const std::string maneName = uniqueManeName(system, base_groom_name + "_mane");
    HairGenerationParams mp = base_params;
    mp.useMeshMap = false;
    mp.useDynamics = true; // separate long groom; body coat remains static by default
    mp.guideCount = std::clamp<uint32_t>(static_cast<uint32_t>((std::max)(maneTris.size() * 3u, size_t(420))), 420u, 1000u);
    mp.interpolatedPerGuide = (std::max)(base_params.interpolatedPerGuide, 3u);
    mp.length = 0.28f * scale;
    mp.clumpiness = 0.60f;
    mp.gravity = 0.35f;
    system.generateOnMesh(maneTris, mp, maneName);

    if (auto* mg = system.getGroom(maneName)) {
        const ChildSurface::Surface surface(*mg,&ctx.renderer.finalBoneMatrices,false);
        const auto bindXf=mg->initialMeshTransform, invBind=bindXf.inverse();
        auto localRoot=[&](const HairStrand& strand){const auto* f=surface.boundFace(strand.triangleIndex);return f?invBind.transform_point(surface.mix(*f,&ChildSurface::Vertex::rest,strand.barycentricUV.u,strand.barycentricUV.v)):invBind.transform_point(strand.baseRootPos);};
        // Count crest (non-tail) guides so we can distribute their roots continuously from withers to poll.
        size_t crestGuideCount = 0;
        for (const auto& strand : mg->guides) {
            if (strand.points.size() < 2) continue;
            const Vec3 r0 = localRoot(strand);
            if (!(tailLen > 0.01f * scale && r0.z <= tailZ + tailRadius)) {
                ++crestGuideCount;
            }
        }
        size_t crestSlot = 0;

        for (size_t sIdx = 0; sIdx < mg->guides.size(); ++sIdx) {
            auto& strand = mg->guides[sIdx];
            strand.hasCoatColor = true;
            strand.coatColor = maneColor;
            if (strand.points.size() < 2) continue;
            Vec3 root = localRoot(strand);
            Vec3 rootN = strand.rootNormal.length() > 1e-4f
                ? strand.rootNormal.normalize()
                : Vec3(0.0f, 1.0f, 0.0f);

            bool isTail = false;
            float targetLen = 0.28f * scale;
            Vec3 targetDir = sideDir;
            if (tailLen > 0.01f * scale && root.z <= tailZ + tailRadius) {
                isTail = true;
                targetLen = tailLen;
                targetDir = tailDir;
            } else {
                const float u = (crestGuideCount > 1)
                    ? static_cast<float>(crestSlot) / static_cast<float>(crestGuideCount - 1)
                    : 0.5f;
                const uint32_t rowIdx = static_cast<uint32_t>(crestSlot & 1u);
                ++crestSlot;
                const float targetArc = u * totalCrestLen;
                size_t seg = 0;
                while (seg + 2 < crest.size() && crestArc[seg + 1] < targetArc) {
                    ++seg;
                }
                const float segLenArc = (std::max)(1e-5f, crestArc[seg + 1] - crestArc[seg]);
                const float t = std::clamp((targetArc - crestArc[seg]) / segLenArc, 0.0f, 1.0f);
                const float pz = (crest[seg][0].get<float>() + (crest[seg + 1][0].get<float>() - crest[seg][0].get<float>()) * t) * scale;
                const float py = (crest[seg][1].get<float>() + (crest[seg + 1][1].get<float>() - crest[seg][1].get<float>()) * t) * scale;
                targetLen = (crest[seg][2].get<float>() + (crest[seg + 1][2].get<float>() - crest[seg][2].get<float>()) * t) * scale;

                const uint32_t h = static_cast<uint32_t>(sIdx) * 2654435761u + 97u;
                const float lenVar = 0.90f + 0.20f * (static_cast<float>(h & 0xFFFFu) / 65535.0f);
                targetLen = std::clamp(targetLen * lenVar, 0.16f * scale, 0.34f * scale);
                root.z = pz;
                root.y = py - (0.008f + 0.006f * static_cast<float>(rowIdx)) * scale;
                if (root.z >= forelockZ) {
                    // Forelock starts tightly between ears and falls onto forehead.
                    targetDir = foreDir;
                    root.x = sideSign * (rowIdx == 0 ? 0.004f : -0.004f) * scale;
                } else {
                    // Continuous 2-row mane root shifted strictly to one side of the crest.
                    root.x = sideSign * (0.010f + 0.008f * static_cast<float>(rowIdx)) * scale;
                }
                // Preserve the designed crest distribution, but actually change the
                // binding to the nearest valid mane face. No lifted/off-surface root.
                closestBoundRoot(surface,bindXf.transform_point(root),strand);
                rootN=strand.rootNormal;
            }

            if(isTail){if(const auto* face=surface.boundFace(strand.triangleIndex)){
                const float u=strand.barycentricUV.u,v=strand.barycentricUV.v;
                strand.baseRootPos=surface.mix(*face,&ChildSurface::Vertex::p,u,v);
                strand.rootNormal=ChildSurface::unit(surface.mix(*face,&ChildSurface::Vertex::n,u,v),rootN);
                strand.points[0].position=strand.groomedPositions[0]=strand.restGroomedPositions[0]=strand.baseRootPos;
                rootN=strand.rootNormal;}}
            strand.baseLength = targetLen;
            const size_t n = strand.points.size();
            const float segLen = targetLen / static_cast<float>(n - 1);
            // Lift cleanly off the crest for the first 15%, then drape strictly to ONE side along the neck.
            const Vec3 liftVec = (Vec3(0.0f, 0.65f, 0.0f) + oneSideN * 0.76f).normalize();
            const Vec3 drapeVec = isTail
                ? (targetDir + Vec3(0.0f, -0.65f, 0.0f) + invBind.transform_vector(rootN) * 0.15f).normalize()
                : (root.z >= forelockZ
                    ? (targetDir * 0.65f + Vec3(0.0f, -0.76f, 0.0f)).normalize()
                    : (targetDir * 0.48f + Vec3(0.0f, -0.88f, 0.0f)).normalize());
            for (size_t i = 1; i < n; ++i) {
                const float f = static_cast<float>(i) / static_cast<float>(n - 1);
                const float archW = isTail
                    ? (1.0f - f) * 0.20f
                    : (f <= 0.15f ? (1.0f - f / 0.15f) : 0.0f);
                const Vec3 stepDir = bindXf.transform_vector(liftVec * archW + drapeVec * (1.0f - archW)).normalize();
                Vec3 nextPos = strand.points[i - 1].position + stepDir * segLen;
                if (!isTail) {
                    // Project every strand point outside the nearest body surface (12 mm clearance).
                    const float minClear = (0.010f + 0.005f * f) * scale;
                    Vec3 local=invBind.transform_point(nextPos);
                    if(projectOutsideSurface(local, bodyNearTris, minClear, false, nullptr))nextPos=bindXf.transform_point(local);
                }
                strand.points[i].position = nextPos;
                strand.groomedPositions[i] = nextPos;
                if (i < strand.restGroomedPositions.size()) {
                    strand.restGroomedPositions[i] = nextPos;
                }
            }
            strand.prevPositions.clear(); // re-initialize after authoring, no fake timestep
            if (strand.restGroomedPositions.size() != strand.groomedPositions.size()) {
                strand.restGroomedPositions = strand.groomedPositions;
            }
        }
        mg->isDirty = true;
        ChildSurface::PaletteScope surfacePalette(ctx.renderer.finalBoneMatrices);
        system.regenerateInterpolated(maneName);
        if (out_created) out_created->push_back(*mg);
    }
}

} // namespace Hair
