/*
 * =========================================================================
 * Project:       RayTrophi Studio
 * File:          HairSystem.cpp
 * Author:        Kemal Demirtaş
 * Description:   Main hair/fur management system implementation
 *                Handles strand generation, interpolation, and BVH building
 * =========================================================================
 */

#include "Hair/HairSystem.h"
#include "HairSurfaceFrame.h"
#include "HairRenderVisibility.h"
#include "HairGroomEdit.h"
#include "HairCinematicLighting.h"
#include "HairGuideDynamicsRuntime.h"
#include "Hair/HairDynamicsClock.h"
#include "Animation/RigBodyMotion.h"
#include "Hair/BodyScaleHelper.h"
#include "Animation/BodyCage.h"
#include "scene_data.h"
#include "PerfProfile.h"
#include "SimulationWorld.h"
#include "Triangle.h"
#include "TriangleMesh.h"
#include "Vec3.h"
#include "Vec2.h"

#include <random>
#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <Quaternion.h>
#include <execution>
#include <numeric>

namespace Hair {
namespace {thread_local bool groomMetadataOnly=false;struct GroomMetadataScope {bool old=groomMetadataOnly;GroomMetadataScope(){groomMetadataOnly=true;}~GroomMetadataScope(){groomMetadataOnly=old;}};}
// Called at the final pose boundary, equally for CPU/GPU and Player. Capsules
// are data-only and attached to canonical bone slots, not new simulation bones.
void publishGuideDynamics(HairSystem& system,const SceneData& scene,const std::vector<Matrix4x4>& palette,double time,bool playing,bool skinnedReady){
    using namespace GuideDynamics;Frame next;next.time=time;next.running=playing;next.published=true;
    if(!skinnedReady){std::lock_guard lock(guard);systems[&system].rigidFrame=std::move(next);return;}
    std::unordered_set<std::string> wanted;
    { // Metadata-only capsule ownership scan; never materialize static guide positions.
        GroomMetadataScope scope;for(const auto& name:system.getGroomNames())if(const auto* g=system.getGroom(name);g&&g->isVisible&&dynamic(*g)&&g->bound.hasSkinData())wanted.insert(g->boundMeshName);
    }
    for(const auto& model:scene.importedModelContexts){
        if(!wanted.count(model.importName+"_Body")&&!wanted.count(model.importName+"__Anatomy_skin"))continue;
        const nlohmann::json* profile=nullptr;for(const auto& def:RigBody::definitions())if(def.value("rig",std::string())==model.rigTemplateId&&def.contains("hair_collision_capsules")){profile=&def["hair_collision_capsules"];break;}
        if(!profile||!profile->is_object()||!profile->contains("capsules")||!(*profile)["capsules"].is_array())continue;
        const float ref=templateBindHeightOf(model.rigTemplateId);float top=0;for(const auto& node:model.skeletonNodes)top=std::max(top,node.globalBindTransform.m[1][3]);const float scale=ref>1e-5f?top/ref:0.f;if(!(scale>0.f&&std::isfinite(scale)))continue;
        auto slot=[&](const std::string& role)->int {for(const auto& r:model.rigAnatomy.roles)if(r.role==role){auto i=scene.boneData.boneNameToIndex.find(r.bone);if(i!=scene.boneData.boneNameToIndex.end()&&i->second<palette.size())return int(i->second);}return -1;};
        struct BindCaps {Vec3 a,b;float r;int sa,sb;};std::vector<BindCaps> bind;
        for(const auto& row:(*profile)["capsules"]){try{const int a=slot(row.at("a_role").get<std::string>()),b=slot(row.at("b_role").get<std::string>());if(a<0||b<0)continue;auto x=row.at("a_m").get<std::array<float,3>>(),y=row.at("b_m").get<std::array<float,3>>();float r=row.at("radius_m").get<float>();if(!(r>0&&r<2.f&&std::isfinite(r))||!std::all_of(x.begin(),x.end(),[](float v){return std::isfinite(v);})||!std::all_of(y.begin(),y.end(),[](float v){return std::isfinite(v);}))continue;bind.push_back({Vec3(x[0],x[1],x[2])*scale,Vec3(y[0],y[1],y[2])*scale,r*scale,a,b});}catch(const std::exception&){continue;}}
        if(bind.empty())continue;
        for(const auto& member:model.members)if(const auto mesh=std::dynamic_pointer_cast<TriangleMesh>(member);mesh&&mesh->transform&&(mesh->nodeName==model.importName+"_Body"||mesh->nodeName==model.importName+"__Anatomy_skin")){
            const auto world=mesh->transform->getFinal();const float size=std::max({world.transform_vector(Vec3(1,0,0)).length(),world.transform_vector(Vec3(0,1,0)).length(),world.transform_vector(Vec3(0,0,1)).length()});
            if(model.rigTemplateId=="horse")next.horseScale[mesh->nodeName]=scale;
            auto& caps=next.body[mesh->nodeName];caps.reserve(bind.size());for(const auto& c:bind)caps.push_back({world.transform_point(palette[c.sa].transform_point(c.a)),world.transform_point(palette[c.sb].transform_point(c.b)),c.r*size});}
    }
    std::lock_guard lock(guard);auto& state=systems[&system];state.rigidFrame={time,true,playing,{}};state.frame=std::move(next);
}

// ============================================================================
// Constants
// ============================================================================

constexpr float PI = 3.14159265358979323846f;
constexpr float TWO_PI = 2.0f * PI;

// ============================================================================
// Random Number Generator (thread-safe)
// ============================================================================

// Cheap counter-based RNG for the per-child generator.
//
// generateChildStrand used ThreadSafeRNG, i.e. a std::mt19937 CONSTRUCTED PER CHILD.
// Seeding mt19937 initialises 624 words of state — utterly disproportionate for the
// handful of values a child needs, and the procedural path regenerates every child of
// every guide on every frame of a skinned animation. This is a PCG-style bijective hash
// on a counter: same statistical quality for jitter, a few ALU ops, no state to seed.
//
// NOTE: this changes the random *sequence*, so the per-child jitter pattern of an
// existing groom looks different (still stable and deterministic — same seed, same
// result, in any order, on any thread). Materialized children saved in a project file
// are loaded from binary and are unaffected.
class FastChildRNG {
public:
    explicit FastChildRNG(uint32_t seed) : m_state(seed * 747796405u + 2891336453u) {}

    float random() {
        m_state = m_state * 747796405u + 2891336453u;
        uint32_t w = ((m_state >> ((m_state >> 28u) + 4u)) ^ m_state) * 277803737u;
        w = (w >> 22u) ^ w;
        // 24-bit mantissa → [0,1)
        return (float)(w >> 8) * (1.0f / 16777216.0f);
    }
    float random(float lo, float hi) { return lo + (hi - lo) * random(); }

private:
    uint32_t m_state;
};

class ThreadSafeRNG {
public:
    ThreadSafeRNG(uint32_t seed = 42) : gen(seed), dist(0.0f, 1.0f) {}
    
    float random() { return dist(gen); }
    float random(float min, float max) { return min + (max - min) * dist(gen); }
    
    void seed(uint32_t s) { gen.seed(s); }
    
private:
    std::mt19937 gen;
    std::uniform_real_distribution<float> dist;
};

// ============================================================================
// HairBoundSurface — (flat mesh, face) scalp binding, see HairSystem.h
// ============================================================================

void HairBoundSurface::clear() {
    meshes.clear();
    faceMesh.clear();
    faceIndex.clear();
    legacy.clear();
    invalidateSkinCache();
}

void HairBoundSurface::build(const std::vector<std::shared_ptr<Triangle>>& tris) {
    clear();
    if (tris.empty()) return;

    // Any facade without a parentMesh means this is a pre-flat standalone soup; the
    // compact form cannot represent it, so keep the whole list as-is.
    for (const auto& t : tris) {
        if (!t || !t->parentMesh) { legacy = tris; return; }
    }

    faceMesh.reserve(tris.size());
    faceIndex.reserve(tris.size());
    // Dedup by raw pointer — a groom binds to a handful of sibling meshes at most, so a
    // linear scan beats a hash map here.
    std::vector<TriangleMesh*> seen;
    for (const auto& t : tris) {
        TriangleMesh* raw = t->parentMesh.get();
        uint32_t slot = 0;
        bool found = false;
        for (uint32_t i = 0; i < (uint32_t)seen.size(); ++i) {
            if (seen[i] == raw) { slot = i; found = true; break; }
        }
        if (!found) {
            slot = (uint32_t)seen.size();
            seen.push_back(raw);
            meshes.push_back(t->parentMesh);
        }
        faceMesh.push_back(slot);
        faceIndex.push_back(t->faceIndex);
    }
}

std::vector<std::shared_ptr<TriangleMesh>> HairBoundSurface::lockMeshes() const {
    std::vector<std::shared_ptr<TriangleMesh>> locked;
    locked.reserve(meshes.size());
    for (const auto& w : meshes) locked.push_back(w.lock());
    return locked;
}

const Triangle* HairBoundSurface::resolve(const std::vector<std::shared_ptr<TriangleMesh>>& locked,
                                          size_t i, Triangle& scratch) const {
    if (!legacy.empty()) {
        if (i >= legacy.size()) return nullptr;
        return legacy[i].get();
    }
    if (i >= faceIndex.size()) return nullptr;
    const uint32_t m = faceMesh[i];
    if (m >= locked.size() || !locked[m]) return nullptr;
    // Assign the members directly instead of going through the facade constructor: the
    // constructor also recomputes a bounding box, which nothing on the hair path reads.
    // Re-assigning parentMesh costs an atomic refcount pair, so skip it while a scan
    // stays inside one mesh — face slots are laid out in mesh-major blocks.
    if (scratch.parentMesh.get() != locked[m].get()) scratch.parentMesh = locked[m];
    scratch.faceIndex = faceIndex[i];
    return &scratch;
}

std::vector<std::shared_ptr<Triangle>> HairBoundSurface::materialize() const {
    if (!legacy.empty()) return legacy;
    std::vector<std::shared_ptr<Triangle>> out;
    auto locked = lockMeshes();
    out.reserve(faceIndex.size());
    for (size_t i = 0; i < faceIndex.size(); ++i) {
        const uint32_t m = faceMesh[i];
        if (m >= locked.size() || !locked[m]) continue;
        out.push_back(std::make_shared<Triangle>(locked[m], faceIndex[i]));
    }
    return out;
}

bool HairBoundSurface::isAlive() const {
    if (!legacy.empty()) return true;
    for (const auto& w : meshes) {
        if (!w.expired()) return true;
    }
    return false;
}

bool HairBoundSurface::hasSkinData() const {
    if (m_skinCached) return m_skinCachedValue;
    bool result = false;
    if (!legacy.empty()) {
        result = legacy[0] && legacy[0]->hasSkinData();
    } else {
        for (const auto& w : meshes) {
            if (auto m = w.lock()) {
                if (m->hasSkinWeights()) { result = true; break; }
            }
        }
    }
    m_skinCachedValue = result;
    m_skinCached = true;
    return result;
}

// ============================================================================
// HairSystem Implementation
// ============================================================================

HairSystem::HairSystem() {
    // Embree scene will be created on demand
}

HairSystem::~HairSystem() {
    ChildSurface::forgetFrame(*this);
    GuideDynamics::forget(*this);
    CinematicLighting::clear(*this);
    releaseCpuBVH();
}

void HairSystem::addMaterial(const std::string& name, const HairMaterialParams& params) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    m_materials[name] = params;
}

HairMaterialParams* HairSystem::getSharedMaterial(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    auto it = m_materials.find(name);
    return (it != m_materials.end()) ? &it->second : nullptr;
}

const HairMaterialParams* HairSystem::getSharedMaterial(const std::string& name) const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    auto it = m_materials.find(name);
    return (it != m_materials.end()) ? &it->second : nullptr;
}

void HairSystem::removeMaterial(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    m_materials.erase(name);
    
    // Unassign from all grooms using it
    for (auto& [gName, groom] : m_grooms) {
        if (groom.materialName == name) {
            groom.materialName = "";
        }
    }
}

std::vector<std::string> HairSystem::getMaterialNames() const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    std::vector<std::string> names;
    names.reserve(m_materials.size());
    for (const auto& [name, mat] : m_materials) {
        names.push_back(name);
    }
    return names;
}

void HairSystem::assignMaterialToGroom(const std::string& groomName, const std::string& materialName) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    auto it = m_grooms.find(groomName);
    if (it != m_grooms.end()) {
        it->second.materialName = materialName;
    }
}


std::vector<std::string> HairSystem::getGroomNames() const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    std::vector<std::string> names;
    names.reserve(m_grooms.size());
    for (const auto& [name, groom] : m_grooms) {
        names.push_back(name);
    }
    return names;
}


// ============================================================================
// Strand Generation
// ============================================================================

void HairSystem::generateOnMesh(
    const std::vector<std::shared_ptr<Triangle>>& triangles,
    const HairGenerationParams& params,
    const std::string& groomName
) {
    if (triangles.empty()) return;
    
    // Create or get existing groom
    ChildSurface::forgetFrame(*this,groomName);
    GuideDynamics::forget(*this,groomName);
    HairGroom& groom = m_grooms[groomName];
    groom.name = groomName;
    groom.params = params;
    groom.guides.clear();
    groom.interpolated.clear();
    groom.isDirty = true;
    m_statsDirty = true;
    // Material is already default initialized in HairGroom struct, 
    // but we could explicitly set it if needed (e.g. from a global default).

    
    // Store bound mesh name and initial transform. The binding keeps (mesh, face) pairs,
    // NOT a facade per face — see HairBoundSurface.
    groom.boundMeshName = triangles[0]->getNodeName();
    groom.bound.build(triangles);
    // Hair is generated in world space, so start with identity transform
    // Store the initial mesh transform for delta calculation when mesh moves
    groom.transform.setIdentity();
    groom.initialMeshTransform = triangles[0]->getTransformMatrix();
    
    // Calculate total surface area for uniform distribution
    std::vector<float> triangleAreas;
    triangleAreas.reserve(triangles.size());
    float totalArea = 0.0f;
    
    for (const auto& tri : triangles) {
        Vec3 v0 = tri->getV0();
        Vec3 v1 = tri->getV1();
        Vec3 v2 = tri->getV2();
        
        Vec3 edge1 = v1 - v0;
        Vec3 edge2 = v2 - v0;
        float area = 0.5f * Vec3::cross(edge1, edge2).length();
        
        triangleAreas.push_back(area);
        totalArea += area;
    }
    
    if (totalArea < 1e-6f) return;
    
    // Build CDF for importance sampling triangles by area (culling zero-fur triangles and
    // scaling density inversely with fur_length when useMeshMap is on so short-furred
    // regions like face and paws receive >=3x higher strand density).
    std::vector<float> cdf;
    cdf.reserve(triangles.size());
    float cumulative = 0.0f;
    const float refFurLen = (std::max)(params.length, 0.02f);
    for (size_t ti = 0; ti < triangles.size(); ++ti) {
        float weight = triangleAreas[ti];
        if (params.useMeshMap) {
            const auto& parent = triangles[ti]->parentMesh;
            const uint32_t fi = triangles[ti]->faceIndex;
            if (parent && parent->geometry) {
                const auto* furLen = parent->geometry->get_attribute_data<float>("fur_length");
                if (furLen && fi * 3 + 2 < parent->geometry->indices.size()) {
                    const uint32_t i0 = parent->geometry->indices[fi * 3 + 0];
                    const uint32_t i1 = parent->geometry->indices[fi * 3 + 1];
                    const uint32_t i2 = parent->geometry->indices[fi * 3 + 2];
                    if (furLen[i0] < 0.001f && furLen[i1] < 0.001f && furLen[i2] < 0.001f) {
                        weight = 0.0f;
                    } else {
                        const float avgLen = (furLen[i0] + furLen[i1] + furLen[i2]) / 3.0f;
                        const float densityBoost = std::clamp(
                            refFurLen / (std::max)(avgLen, 0.005f), 1.0f, 4.0f);
                        weight *= densityBoost;
                    }
                }
            }
        }
        cumulative += weight;
        cdf.push_back(cumulative);
    }
    if (cumulative <= 1e-12f) {
        groom.guides.clear();
        return;
    }
    for (float& c : cdf) c /= cumulative;
    
    // Generate guide strands. Each guide is independent (samples the surface, builds its
    // own strand), so pre-size and fill in parallel. A per-guide deterministic RNG (seeded
    // by guide index) replaces the old single sequential stream — this both unblocks the
    // parallel-for AND makes the guide layout STABLE (order-independent) across runs.
    const uint32_t guideSeedBase = 12345u + static_cast<uint32_t>(groomName.length());
    groom.guides.assign(params.guideCount, HairStrand{});

    // Skinned scalps must have their rest root captured in BIND space (see the per-strand
    // branch below). Queried once — it is the same authority updateSkinnedGroom uses.
    const bool meshSkinned = groom.bound.hasSkinData();

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(params.guideCount); ++i) {
        ThreadSafeRNG rng(guideSeedBase + static_cast<uint32_t>(i) * 2654435761u);

        // Sample triangle by area (retry up to 8 times if interpolated fur_length < 0.001 m)
        size_t triIndex = 0;
        float u = 0.0f, v = 0.0f;
        float mapFurLen = 1.0f;
        bool hasMapLen = false;
        bool hasMapDir = false;
        bool hasMapColor = false;
        Vec3 mapDirLocal(0, 1, 0);
        Vec3 mapColor(0.4f, 0.25f, 0.15f);

        for (int attempt = 0; attempt < 8; ++attempt) {
            float r = rng.random();
            auto it = std::lower_bound(cdf.begin(), cdf.end(), r);
            triIndex = std::distance(cdf.begin(), it);
            triIndex = std::min(triIndex, triangles.size() - 1);

            u = rng.random();
            v = rng.random();
            if (u + v > 1.0f) {
                u = 1.0f - u;
                v = 1.0f - v;
            }
            if (!params.useMeshMap) break;

            const auto& parent = triangles[triIndex]->parentMesh;
            const uint32_t fi = triangles[triIndex]->faceIndex;
            if (!parent || !parent->geometry || fi * 3 + 2 >= parent->geometry->indices.size()) break;
            const auto& geom = *parent->geometry;
            const uint32_t i0 = geom.indices[fi * 3 + 0];
            const uint32_t i1 = geom.indices[fi * 3 + 1];
            const uint32_t i2 = geom.indices[fi * 3 + 2];
            const float w = 1.0f - u - v;

            const auto* furLenAttr = geom.get_attribute_data<float>("fur_length");
            if (furLenAttr) {
                hasMapLen = true;
                mapFurLen = furLenAttr[i0] * w + furLenAttr[i1] * u + furLenAttr[i2] * v;
                if (mapFurLen < 0.001f && attempt < 7) continue;
            }
            const auto* furDirAttr = geom.get_attribute_data<Vec3>("fur_dir");
            if (furDirAttr) {
                hasMapDir = true;
                mapDirLocal = furDirAttr[i0] * w + furDirAttr[i1] * u + furDirAttr[i2] * v;
            }
            const auto* coatColAttr = geom.get_attribute_data<Vec3>("coat_color");
            if (coatColAttr) {
                hasMapColor = true;
                mapColor = coatColAttr[i0] * w + coatColAttr[i1] * u + coatColAttr[i2] * v;
            }
            break;
        }

        const auto& tri = triangles[triIndex];

        Vec3 normal;
        Vec2 rootUV;
        Vec3 rootPos;
        if (meshSkinned) {
            // Capture the rest root in the mesh's BIND pose, independent of the frame the
            // timeline happens to be on when the groom is (re)generated. sampleTriangleSurface
            // reads getV0()/getN0() — the CURRENT, possibly skinned/posed surface — so if hair
            // is created while the character is mid-animation, baseRootPos/restGroomedPositions
            // land in that posed space while updateSkinnedGroom and bakeGroomToRest treat
            // baseRootPos as the world-BIND root, producing the "hair spawns at the wrong place
            // depending on which frame the object was on" offset. Rebuild the root from the
            // original (bind-local) vertices through initialMeshTransform — the exact space
            // updateSkinnedGroom uses for P0/N0 — so it matches regardless of the current pose.
            // Barycentric convention (v0*w + v1*u + v2*v) mirrors sampleTriangleSurface exactly.
            float w = 1.0f - u - v;
            Vec3 bl = tri->getOriginalVertexPosition(0) * w +
                      tri->getOriginalVertexPosition(1) * u +
                      tri->getOriginalVertexPosition(2) * v;
            Vec3 bn = (tri->getOriginalVertexNormal(0) * w +
                       tri->getOriginalVertexNormal(1) * u +
                       tri->getOriginalVertexNormal(2) * v).normalize();
            rootPos = groom.initialMeshTransform.transform_point(bl);
            normal  = groom.initialMeshTransform.transform_vector(bn).normalize();
            Vec2 uv0 = tri->t_ref(0), uv1 = tri->t_ref(1), uv2 = tri->t_ref(2);
            rootUV = Vec2(uv0.x * w + uv1.x * u + uv2.x * v,
                          uv0.y * w + uv1.y * u + uv2.y * v);
        } else {
            rootPos = sampleTriangleSurface(*tri, u, v, normal, rootUV);
        }

        HairStrand& strand = groom.guides[i];
        strand.strandID = static_cast<uint32_t>(i);
        strand.materialID = params.defaultMaterialID;
        strand.meshMaterialID = tri->getMaterialID();
        strand.type = StrandType::GUIDE;
        strand.rootUV = rootUV;
        strand.randomSeed = rng.random();

        // Calculate strand length with variation
        float lengthVariation = 1.0f + (rng.random() - 0.5f) * 2.0f * params.lengthVariation;
        float strandLength = params.length * lengthVariation;
        if (params.useMeshMap && hasMapLen) {
            strandLength = (mapFurLen >= 0.001f) ? (params.length * mapFurLen * lengthVariation) : 0.0f;
        }

        Vec3 guideDir = normal;
        if (params.useMeshMap && hasMapDir) {
            const Matrix4x4& xform = meshSkinned ? groom.initialMeshTransform : tri->getTransformMatrix();
            Vec3 worldDir = xform.transform_vector(mapDirLocal);
            if (worldDir.length_squared() > 1e-12f) {
                worldDir.normalize();
                const float lift = std::clamp(params.lift, 0.0f, 1.0f);
                Vec3 blended = worldDir * (1.0f - lift) + normal * lift;
                if (blended.length_squared() > 1e-12f) {
                    guideDir = blended.normalize();
                }
            }
        }
        if (params.useMeshMap && hasMapColor) {
            strand.hasCoatColor = true;
            strand.coatColor = mapColor;
        } else {
            strand.hasCoatColor = false;
        }

        strand.baseRootPos = rootPos;
        strand.baseLength = strandLength;
        strand.rootNormal = normal;

        strand.points.resize(params.pointsPerStrand);
        strand.groomedPositions.resize(params.pointsPerStrand);
        float div = (params.pointsPerStrand > 1) ? static_cast<float>(params.pointsPerStrand - 1) : 1.0f;
        for (uint32_t p = 0; p < params.pointsPerStrand; ++p) {
            float t = static_cast<float>(p) / div;
            strand.groomedPositions[p] = rootPos + guideDir * (t * strandLength);
        }

        // Skinning Data Initialization
        strand.triangleIndex = (uint32_t)triIndex;
        strand.barycentricUV = Vec2(u, v);
        // Rest shape (for deformation delta) — snapshot of the freshly built groom pose.
        strand.restGroomedPositions = strand.groomedPositions;
    }

    
    // Apply initial styling to the newly created guides
    restyleGroom(groomName);
    
    m_bvhDirty = true;
}


void HairSystem::generateFur(
    const std::vector<std::shared_ptr<Triangle>>& triangles,
    const HairGenerationParams& undercoatParams,
    const HairGenerationParams& guardParams,
    const std::string& groomName
) {
    // Generate undercoat (short, dense)
    HairGenerationParams undercoat = undercoatParams;
    undercoat.defaultMaterialID = undercoatParams.defaultMaterialID;
    
    std::string undercoatName = groomName + "_undercoat";
    generateOnMesh(triangles, undercoat, undercoatName);
    
    // Mark as undercoat type
    if (m_grooms.count(undercoatName)) {
        for (auto& strand : m_grooms[undercoatName].guides) {
            strand.type = StrandType::FUR_UNDERCOAT;
        }
    }
    
    // Generate guard hairs (long, sparse)
    HairGenerationParams guard = guardParams;
    guard.defaultMaterialID = guardParams.defaultMaterialID;
    
    std::string guardName = groomName + "_guard";
    generateOnMesh(triangles, guard, guardName);
    
    // Mark as guard type
    if (m_grooms.count(guardName)) {
        for (auto& strand : m_grooms[guardName].guides) {
            strand.type = StrandType::FUR_GUARD;
        }
    }
}

bool HairSystem::importAlembic(const std::string& filepath, const std::string& groomName) {
    // TODO: Implement Alembic import using Alembic library
    // For now, return false (not implemented)
    (void)filepath;
    (void)groomName;
    return false;
}

// ============================================================================
// Child Strand Interpolation
// ============================================================================

// Single source of truth for one interpolated child's geometry (see HairSystem.h).
// Deterministic per (guideIndex, childIndex): a self-contained per-child RNG seed makes
// this callable in any order / in parallel and produces identical results for the
// materialized (interpolateChildren) and procedural (Vulkan upload) paths.
void generateChildStrand(HairStrand& child, const HairStrand& guide,
                         uint32_t guideIndex, uint32_t childIndex,
                         const HairGenerationParams& params, uint32_t baseSeed) {
    FastChildRNG rng(baseSeed
                     + guideIndex * 2654435761u
                     + (childIndex + 1u) * 2246822519u);

    child.materialID     = guide.materialID;
    child.meshMaterialID = guide.meshMaterialID;
    child.type           = StrandType::INTERPOLATED;
    child.rootUV         = guide.rootUV;
    child.coatColor      = guide.coatColor;
    child.hasCoatColor   = guide.hasCoatColor;
    child.randomSeed     = rng.random();
    child.rootRadius     = guide.rootRadius * rng.random(0.7f, 1.0f);

    // Offset child root from guide root (consumed before the point loop → stable per child)
    const float offsetRadius = params.childRadius;
    const float offsetAngle  = rng.random() * TWO_PI;
    const Vec3  offset(cosf(offsetAngle) * offsetRadius, 0.0f, sinf(offsetAngle) * offsetRadius);

    child.points.resize(guide.points.size());
    for (size_t p = 0; p < guide.points.size(); ++p) {
        const HairPoint& guidePoint = guide.points[p];
        HairPoint&       childPoint = child.points[p];

        childPoint.v_coord = guidePoint.v_coord;
        const float t = childPoint.v_coord;

        // Clumpiness: tips pull in (clump>=0) or flare out (clump<0) with t^2 falloff.
        const float clump = params.clumpiness * guide.clumpScale;
        float spreadFactor;
        if (clump >= 0.0f) spreadFactor = 1.0f - powf(t, 2.0f) * clump;
        else               spreadFactor = 1.0f + powf(t, 2.0f) * fabsf(clump);

        childPoint.position = guidePoint.position + offset * spreadFactor;

        // Unique child-only high-frequency variation
        if (params.frizz > 0.0f) {
            const Vec3 jvec(rng.random() - 0.5f, rng.random() - 0.5f, rng.random() - 0.5f);
            childPoint.position = childPoint.position + jvec * (params.frizz * t * 0.01f);
        }

        childPoint.radius = guidePoint.radius * rng.random(0.7f, 1.0f);
    }
}

void HairSystem::interpolateChildren(HairGroom& groom) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    GroomEdit::refreshChildren(*this,groom);
}
void GroomEdit::refreshChildren(HairSystem& system,HairGroom& groom) {
    // Procedural mode (#1, default): do NOT materialize children — the Vulkan upload
    // generates them on the fly from the guides, so keeping a persistent copy here would
    // just burn RAM. CPU/OptiX (which read groom.interpolated) therefore see guides only
    // until they are ported to generateChildStrand().
    if (system.proceduralChildren()) {
        groom.interpolated.clear();
        return;
    }

    if (groom.guides.empty() || groom.params.interpolatedPerGuide == 0) {
        groom.interpolated.clear();
        return;
    }

    const uint32_t childrenPerGuide = groom.params.interpolatedPerGuide;
    const size_t   guideCount       = groom.guides.size();
    const uint32_t baseSeed         = 54321u + static_cast<uint32_t>(groom.name.length());

    // Pre-size so every (guide, child) writes a FIXED slot — no shared push_back, so the
    // whole thing parallelises per-guide. generateChildStrand is the shared generator, so
    // this materialized path is byte-identical to the procedural Vulkan upload.
    const auto& surface=ChildSurface::frameSurface(system,groom,ChildSurface::activePalette);
    groom.interpolated.assign(guideCount * childrenPerGuide, HairStrand{});

    #pragma omp parallel for schedule(static)
    for (int gi = 0; gi < static_cast<int>(guideCount); ++gi) {
        for (uint32_t c = 0; c < childrenPerGuide; ++c) {
            HairStrand& child = groom.interpolated[static_cast<size_t>(gi) * childrenPerGuide + c];
            ChildSurface::generate(child, groom, surface, static_cast<uint32_t>(gi), c, baseSeed);
            child.strandID = static_cast<uint32_t>(guideCount + static_cast<size_t>(gi) * childrenPerGuide + c);
        }
    }
}

// ============================================================================
// BVH Building (Embree Curves)
// ============================================================================

void HairSystem::buildBVH(bool includeInterpolated) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    // DEFERRED — see the declaration. Only the CPU/Embree renderer and brush picking ever
    // read this scene, but every caller here rebuilds it after any groom change, which on
    // a skinned animation meant a full Embree rebuild of thousands of curves EVERY FRAME
    // while Vulkan RT / OptiX did the actual rendering and never touched it. Record the
    // request; ensureBVH() does the work the first time somebody actually traces a ray.
    m_bvhIncludeInterpolated = includeInterpolated;
    m_cpuBvhDirty = true;   // rebuilt lazily, on the first trace that needs it
    m_bvhDirty    = false;  // the "geometry changed" latch clears here, exactly as before
}

void HairSystem::ensureBVH() const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    GpuGuideGoal::syncAll(*const_cast<HairSystem*>(this));GuideDynamics::syncAll(*this);
    if (!m_cpuBvhDirty && m_embreeScene) return;
    m_cpuBvhDirty = false;
    // The BVH is a cache: building it does not change what the object represents, but the
    // build does touch non-const state (per-groom dirty flags), so the const entry point
    // drives the non-const impl here rather than making the whole groom map mutable.
    const_cast<HairSystem*>(this)->buildBVHImpl(m_bvhIncludeInterpolated);
}



// ============================================================================
// GPU Data Preparation
// ============================================================================


HairGPUData HairSystem::prepareGPUData() const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    GpuGuideGoal::syncAll(*const_cast<HairSystem*>(this));GuideDynamics::syncAll(*this);
    HairGPUData gpuData;
    
    std::vector<HairStrand> allStrands;
    for (const auto& [name, groom] : m_grooms) {
        if (!RenderVisibility::drawable(groom)) continue;
        allStrands.insert(allStrands.end(), groom.guides.begin(), groom.guides.end());
        allStrands.insert(allStrands.end(), groom.interpolated.begin(), groom.interpolated.end());
    }
    
    gpuData.buildFromStrands(allStrands);
    return gpuData;
}

// ============================================================================
// OptiX GPU Data Export
// ============================================================================

bool HairSystem::getOptiXCurveData(
    std::vector<float>& outVertices4,
    std::vector<unsigned int>& outIndices,
    std::vector<uint32_t>& outStrandIDs,
    std::vector<float>& outTangents3,
    std::vector<float>& outRootUVs2,
    std::vector<float>& outStrandV,
    size_t& outVertexCount,
    size_t& outSegmentCount,
    bool includeInterpolated
) const {
    outVertices4.clear();
    outIndices.clear();
    outStrandIDs.clear();
    outTangents3.clear();
    outRootUVs2.clear();
    outStrandV.clear();
    outVertexCount = 0;
    outSegmentCount = 0;

    bool globalUseBSpline = false;
    
    for (const auto& [name, groom] : m_grooms) {
        if (!RenderVisibility::drawable(groom)) continue;
        std::vector<float> v4;
        std::vector<unsigned int> indices;
        std::vector<uint32_t> strands_uint;
        std::vector<float> tangents;
        std::vector<float> uvs;
        std::vector<float> strandVs;
        size_t vc = 0, sc = 0;
        HairMaterialParams dummyParams;
        int dummyID = 0;
        int dummyMeshID = -1;
        
        bool isBSpline = getOptiXCurveDataByGroom(name, v4, indices, strands_uint, tangents, uvs, strandVs, vc, sc, dummyParams, dummyID, dummyMeshID, includeInterpolated);
        if (isBSpline) globalUseBSpline = true;
        
        // Offset indices for global buffer
        unsigned int indexOffset = (unsigned int)outVertexCount;
        for (auto& idx : indices) idx += indexOffset;
        
        outVertices4.insert(outVertices4.end(), v4.begin(), v4.end());
        outIndices.insert(outIndices.end(), indices.begin(), indices.end());
        outStrandIDs.insert(outStrandIDs.end(), strands_uint.begin(), strands_uint.end());
        outTangents3.insert(outTangents3.end(), tangents.begin(), tangents.end());
        outRootUVs2.insert(outRootUVs2.end(), uvs.begin(), uvs.end());
        outStrandV.insert(outStrandV.end(), strandVs.begin(), strandVs.end());
        
        outVertexCount += vc;
        outSegmentCount += sc;
    }
    
    return globalUseBSpline;
}
bool HairSystem::getOptiXCurveDataByGroom(
    const std::string& groomName,
    std::vector<float>& outVertices4,
    std::vector<unsigned int>& outIndices,
    std::vector<uint32_t>& outStrandIDs,
    std::vector<float>& outTangents3,
    std::vector<float>& outRootUVs2,
    std::vector<float>& outStrandV,
    size_t& outVertexCount,
    size_t& outSegmentCount,
    HairMaterialParams& outMatParams,
    int& outMatID,
    int& outMeshMatID,
    bool includeInterpolated
) const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    GpuGuideGoal::sync(*const_cast<HairSystem*>(this),groomName);GuideDynamics::sync(*this,groomName);
    auto it = m_grooms.find(groomName);
    if (it == m_grooms.end()) return false;
    
    const auto& groom = it->second;
    if (!groom.isVisible) return false;
    outMatParams = groom.material;
    outMatID = groom.params.defaultMaterialID;
    
    // Get representative mesh material ID from the first strand
    outMeshMatID = -1;
    if (!groom.guides.empty()) {
        outMeshMatID = groom.guides[0].meshMaterialID;
    } else if (!groom.interpolated.empty()) {
        outMeshMatID = groom.interpolated[0].meshMaterialID;
    }
    
    const Matrix4x4& transform = it->second.transform;
    
    // Calculate average scale for radius adjustment
    float sx = Vec3(transform.m[0][0], transform.m[1][0], transform.m[2][0]).length();
    float sy = Vec3(transform.m[0][1], transform.m[1][1], transform.m[2][1]).length();
    float sz = Vec3(transform.m[0][2], transform.m[1][2], transform.m[2][2]).length();
    float avgScale = (sx + sy + sz) / 3.0f;

    bool useBSpline = groom.params.useBSpline;
    
    outVertices4.clear();
    outIndices.clear();
    outStrandIDs.clear();
    outTangents3.clear();
    outRootUVs2.clear();
    outVertexCount = 0;
    outSegmentCount = 0;

    std::vector<const HairStrand*> allStrands;
    for (const auto& s : groom.guides) allStrands.push_back(&s);
    if (includeInterpolated) {
        for (const auto& s : groom.interpolated) allStrands.push_back(&s);
    }
    
    for (const auto* strand : allStrands) {
        size_t nPoints = strand->points.size();
        if (nPoints < 2) continue;
        
        size_t strandStartIdx = outVertexCount;
        
        if (useBSpline) {
            // Triple endpoints for B-Splines
            Vec3 p0 = transform.transform_point(strand->points[0].position);
            float r0 = std::max(strand->points[0].radius * avgScale, 1e-5f);
            for (int j = 0; j < 2; ++j) {
                outVertices4.push_back(p0.x); outVertices4.push_back(p0.y); outVertices4.push_back(p0.z); outVertices4.push_back(r0);
                outVertexCount++;
            }

            for (const auto& pt : strand->points) {
                Vec3 p = transform.transform_point(pt.position);
                float r = std::max(pt.radius * avgScale, 1e-5f);
                outVertices4.push_back(p.x); outVertices4.push_back(p.y); outVertices4.push_back(p.z); outVertices4.push_back(r);
                outVertexCount++;
            }

            Vec3 pn = transform.transform_point(strand->points.back().position);
            float rn = std::max(strand->points.back().radius * avgScale, 1e-5f);
            for (int j = 0; j < 2; ++j) {
                outVertices4.push_back(pn.x); outVertices4.push_back(pn.y); outVertices4.push_back(pn.z); outVertices4.push_back(rn);
                outVertexCount++;
            }

            for (size_t i = 0; i < nPoints + 1; ++i) {
                outIndices.push_back(static_cast<unsigned int>(strandStartIdx + i));
                outSegmentCount++;
                
                size_t idx0 = (i < 1) ? 0 : (i - 1);
                size_t idx1 = (i >= nPoints) ? (nPoints - 1) : i;
                Vec3 v0 = transform.transform_point(strand->points[idx0].position);
                Vec3 v1 = transform.transform_point(strand->points[idx1].position);
                Vec3 tangent = (v1 - v0);
                if (tangent.length_squared() < 1e-8f && nPoints > 1) {
                     tangent = transform.transform_point(strand->points[1].position) - transform.transform_point(strand->points[0].position);
                }
                tangent = (tangent).normalize();
                outTangents3.push_back(tangent.x); outTangents3.push_back(tangent.y); outTangents3.push_back(tangent.z);
                outStrandIDs.push_back(strand->strandID);
                outRootUVs2.push_back(strand->rootUV.u); outRootUVs2.push_back(strand->rootUV.v);
                
                // Calculate V for the segment (middle of the segment)
                float v_segment = static_cast<float>(i + 0.5f) / (nPoints - 1);
                outStrandV.push_back(v_segment);
            }
        } else {
            for (const auto& pt : strand->points) {
                Vec3 p = transform.transform_point(pt.position);
                float r = std::max(pt.radius * avgScale, 1e-5f);
                outVertices4.push_back(p.x); outVertices4.push_back(p.y); outVertices4.push_back(p.z); outVertices4.push_back(r);
                outVertexCount++;
            }

            for (size_t i = 0; i < nPoints - 1; ++i) {
                outIndices.push_back(static_cast<unsigned int>(strandStartIdx + i));
                outSegmentCount++;
                
                Vec3 p0 = transform.transform_point(strand->points[i].position);
                Vec3 p1 = transform.transform_point(strand->points[i+1].position);
                Vec3 delta = p1 - p0;
                Vec3 tangent = delta.length_squared() > 1e-9f ? delta.normalize() : Vec3(0, 1, 0);
                outTangents3.push_back(tangent.x); outTangents3.push_back(tangent.y); outTangents3.push_back(tangent.z);
                outStrandIDs.push_back(strand->strandID);
                outRootUVs2.push_back(strand->rootUV.u); outRootUVs2.push_back(strand->rootUV.v);
                
                // Calculate V for the segment (middle of the segment)
                float v_segment = static_cast<float>(i + 0.5f) / (nPoints - 1);
                outStrandV.push_back(v_segment);
            }
        }
    }
    
    return useBSpline;
}

// ============================================================================
// Accessors
// ============================================================================

void HairSystem::refreshStats() const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    m_totalStrandCount = 0;
    m_totalPointCount = 0;
    for (const auto& [name, groom] : m_grooms) {
        size_t strandsInGroom = groom.guides.size() + groom.interpolated.size();
        m_totalStrandCount += strandsInGroom;
        m_totalPointCount += strandsInGroom * groom.params.pointsPerStrand;
    }
    m_statsDirty = false;
}

size_t HairSystem::getTotalStrandCount() const {
    if (m_statsDirty) refreshStats();
    return m_totalStrandCount;
}

size_t HairSystem::getTotalPointCount() const {
    if (m_statsDirty) refreshStats();
    return m_totalPointCount;
}

HairGroom* HairSystem::getGroom(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if(!groomMetadataOnly&&!GpuGuideGoal::forcing){if(!GpuGuideGoal::ordered())GpuGuideGoal::sync(*this,name);if(!GuideDynamics::gpuOrdered())GuideDynamics::sync(*this,name);}
    auto it = m_grooms.find(name);
    return (it != m_grooms.end()) ? &it->second : nullptr;
}

const HairGroom* HairSystem::getGroom(const std::string& name) const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if(!groomMetadataOnly&&!GpuGuideGoal::forcing){if(!GpuGuideGoal::ordered())GpuGuideGoal::sync(*const_cast<HairSystem*>(this),name);if(!GuideDynamics::gpuOrdered())GuideDynamics::sync(*this,name);}
    auto it = m_grooms.find(name);
    return (it != m_grooms.end()) ? &it->second : nullptr;
}

void HairSystem::clearAll() {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    ChildSurface::forgetFrame(*this);
    GuideDynamics::forget(*this);
    CinematicLighting::clear(*this);
    m_grooms.clear();
    m_geomToGroom.clear();
    m_geomToTangentOffset.clear();
    m_smoothTangents.clear();
    m_statsDirty = true;
    
    // Release Embree scene to free memory
    releaseCpuBVH();
    m_bvhDirty = true;
    m_cpuBvhDirty = true;
}

void HairSystem::removeGroom(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    ChildSurface::forgetFrame(*this,name);
    GuideDynamics::forget(*this,name);
    CinematicLighting::set(*this,name,0);
    auto it = m_grooms.find(name);
    if (it != m_grooms.end()) {
        m_grooms.erase(it);
        m_statsDirty = true;
        
        // Also clear geometry mappings that might reference this groom
        // This is a brutal clear, but safe since buildBVH will rebuild everything
        if (m_grooms.empty()) {
             m_geomToGroom.clear();
             m_geomToTangentOffset.clear();
             m_smoothTangents.clear();
        }
        
        m_bvhDirty = true;
    }
}

bool HairSystem::renameGroom(const std::string& oldName, const std::string& newName) {
    if (oldName == newName || newName.empty()) return false;
    
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    
    // Check if new name is already taken
    if (m_grooms.count(newName)) return false;
    
    GpuGuideGoal::sync(*this,oldName);GuideDynamics::sync(*this,oldName);
    auto it = m_grooms.find(oldName);
    if (it != m_grooms.end()) {
        // Create new entry
        ChildSurface::forgetFrame(*this,oldName);
        ChildSurface::forgetFrame(*this,newName);
        GuideDynamics::forget(*this,oldName);
        GuideDynamics::forget(*this,newName);
        HairGroom groom = std::move(it->second);
        groom.name = newName;
        
        // Remove old entry and insert new one
        m_grooms.erase(it);
        m_grooms[newName] = std::move(groom);
        CinematicLighting::rename(*this,oldName,newName);
        
        // Update auxiliary mappings if they point to this name
        for (auto& pair : m_geomToGroom) {
            if (pair.second == oldName) {
                pair.second = newName;
            }
        }
        
        m_bvhDirty = true; 
        return true;
    }
    
    return false;
}


// ===================================
// styling logic moved below to restyleGroom
// ===================================


// ============================================================================
// Internal Helpers
// ============================================================================

Vec3 HairSystem::sampleTriangleSurface(
    const Triangle& tri,
    float u, float v,
    Vec3& outNormal,
    Vec2& outUV
) const {
    Vec3 v0 = tri.getV0();
    Vec3 v1 = tri.getV1();
    Vec3 v2 = tri.getV2();
    
    Vec3 n0 = tri.getN0();
    Vec3 n1 = tri.getN1();
    Vec3 n2 = tri.getN2();
    
    // Barycentric interpolation
    float w = 1.0f - u - v;
    
    Vec3 position = v0 * w + v1 * u + v2 * v;
    outNormal = (n0 * w + n1 * u + n2 * v).normalize();
    
    // UV interpolation (using public members t0, t1, t2)
    Vec2 uv0 = tri.t_ref(0);
    Vec2 uv1 = tri.t_ref(1);
    Vec2 uv2 = tri.t_ref(2);
    outUV.x = uv0.x * w + uv1.x * u + uv2.x * v;
    outUV.y = uv0.y * w + uv1.y * u + uv2.y * v;
    
    return position;
}

void HairSystem::applyGravityToStrand(HairStrand& strand, float gravity) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (strand.points.empty()) return;
    
    // Simple gravity: bend downward based on distance from root
    float strandLength = strand.length();
    
    for (size_t i = 1; i < strand.points.size(); ++i) {
        float t = strand.points[i].v_coord;
        float gravityOffset = t * t * gravity * strandLength;
        strand.points[i].position.y -= gravityOffset;
    }
}

void HairSystem::applyCurlToStrand(HairStrand& strand, float frequency, float radius) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (strand.points.empty() || frequency <= 0.0f) return;
    if (radius <= 0.0f) return;
    
    // Get tangent direction
    Vec3 tangent = (strand.points.back().position - strand.points.front().position).normalize();
    Vec3 bitangent = Vec3::cross(tangent, Vec3(0, 1, 0)).normalize();
    if (bitangent.length() < 0.1f) {
        bitangent = Vec3::cross(tangent, Vec3(1, 0, 0)).normalize();
    }
    Vec3 normal = Vec3::cross(bitangent, tangent);
    
    for (size_t i = 1; i < strand.points.size(); ++i) {
        float t = strand.points[i].v_coord;
        float angle = t * frequency * TWO_PI + strand.randomSeed * TWO_PI;
        
        Vec3 offset = bitangent * (cosf(angle) * radius * t) +
                      normal * (sinf(angle) * radius * t);
        
        strand.points[i].position = strand.points[i].position + offset;
    }
}

// ============================================================================
// Transform & Binding
// ============================================================================

void HairSystem::updateGroomTransform(const std::string& groomName, const Matrix4x4& currentMeshTransform) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    auto it = m_grooms.find(groomName);
    if (it == m_grooms.end()) return;
    
    HairGroom& groom = it->second;
    
    // [FIX] Skinned grooms handle their own transform (Identity + Vertex Deformation)
    // Applying rigid transform on top would cause Double Transformation.
    if (groom.bound.hasSkinData()) return;
    
    // Calculate delta transform: currentTransform * inverse(initialTransform)
    // This gives us the relative movement from when hair was generated
    Matrix4x4 initialInverse = groom.initialMeshTransform.inverse();
    Matrix4x4 deltaTransform = currentMeshTransform * initialInverse;
    
    // Check if transform actually changed
    bool transformChanged = false;
    for (int i = 0; i < 4 && !transformChanged; ++i) {
        for (int j = 0; j < 4 && !transformChanged; ++j) {
            if (std::abs(groom.transform.m[i][j] - deltaTransform.m[i][j]) > 1e-6f) {
                transformChanged = true;
            }
        }
    }
    
    if (transformChanged) {
        groom.transform = deltaTransform;
        groom.isDirty = true;
        m_bvhDirty = true;
    }
}

void HairSystem::updateRigidDynamicGroom(const std::string& groomName, const Matrix4x4& currentMeshTransform) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    auto it=m_grooms.find(groomName);if(it==m_grooms.end())return;auto& groom=it->second;
    if(!groom.isVisible){GuideDynamics::suspend(*this,groom);return;}
    if(groom.bound.hasSkinData())return;
    const bool moved=GuideDynamics::poseChanged(*this,groom,{},m_envTime,m_envForce!=nullptr);
    if(!moved&&!groom.isDirty&&!GuideDynamics::wake(*this,groom))return;
    RTPERF_FRAME_SCOPE("sim.hair.step");
    const Matrix4x4 delta=currentMeshTransform*groom.initialMeshTransform.inverse();
    const auto locked=groom.bound.lockMeshes();const auto norm=currentMeshTransform.inverse().transpose();
    #pragma omp parallel for schedule(static)
    for(int gi=0;gi<int(groom.guides.size());++gi){auto& strand=groom.guides[gi];
        if(strand.restGroomedPositions.size()!=strand.groomedPositions.size())strand.restGroomedPositions=strand.groomedPositions;
        for(size_t i=0;i<strand.groomedPositions.size();++i)strand.groomedPositions[i]=delta.transform_point(strand.restGroomedPositions[i]);
        Triangle scratch;if(const auto* tri=groom.bound.resolve(locked,strand.triangleIndex,scratch)){float u=strand.barycentricUV.u,v=strand.barycentricUV.v;strand.rootNormal=GuideDynamics::unit(norm.transform_vector(tri->getOriginalVertexNormal(0)*(1.f-u-v)+tri->getOriginalVertexNormal(1)*u+tri->getOriginalVertexNormal(2)*v),strand.rootNormal);}}
    groom.isDirty=false;groom.transform.setIdentity();GuideDynamics::TickScope tick;
    restyleGroom(groomName,m_envForce,m_envTime);m_bvhDirty=true;
}

Vec3 HairSystem::getTransformedPosition(const HairStrand& strand, size_t pointIndex, const Matrix4x4& transform) const {
    if (pointIndex >= strand.points.size()) return Vec3(0, 0, 0);

    const Vec3& localPos = strand.points[pointIndex].position;
    return transform.transform_point(localPos);
}

void HairSystem::markDirty(const std::string& groomName) {
    ChildSurface::forgetFrame(*this,groomName);
    m_statsDirty = true;
    auto it = m_grooms.find(groomName);
    if (it != m_grooms.end()) {
        it->second.isDirty = true;
        m_bvhDirty = true;
    }
}

void HairSystem::rebindGroomsToScene(const std::vector<std::shared_ptr<Hittable>>& sceneObjects) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    ChildSurface::forgetFrame(*this);

    std::unordered_set<std::string> wanted;
    for (const auto& [name, groom] : m_grooms) {
        if (!groom.boundMeshName.empty() && !groom.bound.isAlive()) wanted.insert(groom.boundMeshName);
    }
    if (wanted.empty()) return;

    // Rebuild the (mesh, face) binding straight from the scene. Face slots must line up
    // with what generation produced, because HairStrand::triangleIndex indexes into them:
    // generation walked every sibling TriangleMesh sharing the node name in scene order
    // and emitted faces 0..n-1 for each, so we reproduce exactly that walk.
    std::unordered_map<std::string, HairBoundSurface> rebuilt;
    for (const auto& obj : sceneObjects) {
        if (auto tmesh = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (!tmesh->geometry || !wanted.count(tmesh->nodeName)) continue;
            HairBoundSurface& bs = rebuilt[tmesh->nodeName];
            const uint32_t slot = (uint32_t)bs.meshes.size();
            bs.meshes.push_back(tmesh);
            const size_t n = tmesh->num_triangles();
            bs.faceMesh.reserve(bs.faceMesh.size() + n);
            bs.faceIndex.reserve(bs.faceIndex.size() + n);
            for (size_t f = 0; f < n; ++f) {
                bs.faceMesh.push_back(slot);
                bs.faceIndex.push_back((uint32_t)f);
            }
            continue;
        }
        // Pre-flat standalone soup (legacy projects).
        if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
            const std::string& n = tri->getNodeName();
            if (wanted.count(n)) rebuilt[n].legacy.push_back(tri);
        }
    }

    for (auto& [name, groom] : m_grooms) {
        if (groom.boundMeshName.empty() || groom.bound.isAlive()) continue;
        auto it = rebuilt.find(groom.boundMeshName);
        if (it == rebuilt.end() || it->second.empty()) continue;
        // A generated mane carries a non-contiguous face subset. A project
        // re-open must keep its guide face indices and child sampling domain.
        auto subset=std::move(groom.bound.faceIndex);
        auto subsetMeshes=std::move(groom.bound.faceMesh);
        groom.bound = it->second;
        if(!subset.empty()&&subset.size()==subsetMeshes.size()&&groom.bound.meshes.size()==1&&std::all_of(subsetMeshes.begin(),subsetMeshes.end(),[](uint32_t m){return m==0;})&&std::all_of(subset.begin(),subset.end(),[&](uint32_t x){return x<groom.bound.faceIndex.size();})){groom.bound.faceIndex=std::move(subset);groom.bound.faceMesh=std::move(subsetMeshes);}
        groom.bound.invalidateSkinCache();
        groom.isDirty = true;
        m_bvhDirty = true;
    }
}

bool HairSystem::regenerateGroom(const std::string& groomName, const HairGenerationParams& params) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    auto it = m_grooms.find(groomName);
    if (it == m_grooms.end()) return false;
    // Facades exist only for the duration of this call.
    const auto tris = it->second.bound.materialize();
    if (tris.empty()) return false;
    generateOnMesh(tris, params, groomName);
    return true;
}

void HairSystem::updateAllTransforms(const std::vector<std::shared_ptr<Hittable>>& sceneObjects, const std::vector<Matrix4x4>& boneMatrices) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (m_grooms.empty()) return;

    // Self-heal the scalp bindings first. They are derived from the scene and never
    // serialized, so after a project reload every groom starts unbound — and the old
    // fallback scanned world.objects for `Triangle`, which a flat scene has none of, so
    // hair silently stopped following its mesh. This is a no-op once everything is bound.
    bool needRebind = false;
    for (const auto& [name, groom] : m_grooms) {
        if (!groom.boundMeshName.empty() && !groom.bound.isAlive()) { needRebind = true; break; }
    }
    if (needRebind) rebindGroomsToScene(sceneObjects);
    GuideDynamics::BatchScope batch(*this);
    for (auto& [name, groom] : m_grooms) {
        if (!groom.isVisible) { GuideDynamics::suspend(*this,groom); continue; }
        if (groom.boundMeshName.empty() || groom.bound.empty()) continue;

        if (groom.bound.hasSkinData()) {
            updateSkinnedGroom(name, boneMatrices);
            continue; // Skinned grooms drive their own positions; no rigid transform on top
        }

        // Rigid: read the scalp's current matrix through a stack facade (slot 0 is enough,
        // every sibling of a node shares the node transform).
        auto locked = groom.bound.lockMeshes();
        Triangle scratch;
        const Triangle* tri = groom.bound.resolve(locked, 0, scratch);
        if (!tri) continue;
        const Matrix4x4 currentXform = tri->getTransformMatrix();
        if (GuideDynamics::dynamic(groom)) {
            // Dynamic hair must SWING when the object moves (node/timeline anim, gizmo drag),
            // not just rigid-follow — otherwise the strands look frozen while the mesh moves.
            // (Force fields are applied inside its Verlet.)
            updateRigidDynamicGroom(name, currentXform);
        } else {
            updateGroomTransform(name, currentXform);
            // Non-dynamic hair still bends statically under an active force field (the static
            // path in restyleGroomImpl keeps the strand local and evaluates the field in world
            // via groom.transform — no baking). Re-apply only when the field time changes so a
            // constant/absent field converges instead of restyling every frame.
            if (m_envForce) {
                static std::unordered_map<std::string, float> s_lastStaticEnvTime;
                float& lt = s_lastStaticEnvTime[name];
                if (lt != m_envTime || groom.isDirty) {
                    lt = m_envTime;
                    restyleGroom(name, m_envForce, m_envTime);
                    m_bvhDirty = true;
                }
            }
        }
    }
    { RTPERF_FRAME_SCOPE("sim.hair.constraints"); batch.flush(); }
    for(auto& job:batch.s.jobs){
        if(job.groom->bound.hasSkinData()){ChildSurface::PaletteScope palette(boneMatrices);interpolateChildren(*job.groom);}
        else interpolateChildren(*job.groom);
    }
}

void HairSystem::updateFromMeshTransform(const std::string& meshName, const Matrix4x4& meshTransform) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    // Find all grooms bound to this mesh and update them
    for (auto& [groomName, groom] : m_grooms) {
        if (groom.boundMeshName == meshName) {
            updateGroomTransform(groomName, meshTransform);
        }
    }
}

HairGroom* HairSystem::getGroomByMesh(const std::string& meshName) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    GpuGuideGoal::syncAll(*this);GuideDynamics::syncAll(*this);
    for (auto& [groomName, groom] : m_grooms) {
        if (groom.boundMeshName == meshName) {
            return &groom;
        }
    }
    return nullptr;
}

void HairSystem::addStrandsAtPosition(const std::string& groomName, const Vec3& position, 
                                       const Vec3& normal, float radius, int count) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    GpuGuideGoal::sync(*this,groomName);GuideDynamics::sync(*this,groomName);
    auto it = m_grooms.find(groomName);
    if (it == m_grooms.end()) return;
    
    HairGroom& groom = it->second;
    
    // Transform world position back to hair local space
    // Hair is stored in world space from initial generation, but if mesh moved
    // we need to transform brush position to match hair's original coordinate space
    Matrix4x4 inverseTransform = groom.transform.inverse();
    Vec3 localPosition = inverseTransform.transform_point(position);
    Vec3 localNormal = inverseTransform.transform_vector(normal).normalize();
    
    // Simple random generator
    static std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist01(0.0f, 1.0f);
    
    // Create a coordinate frame from normal
    Vec3 up = localNormal;
    Vec3 right = Vec3::cross(up, Vec3(0, 1, 0)).normalize();
    if (right.length() < 0.1f) {
        right = Vec3::cross(up, Vec3(1, 0, 0)).normalize();
    }
    Vec3 forward = Vec3::cross(right, up).normalize();
    
        std::vector<HairStrand> newStrands(count);
    std::vector<int> indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    uint32_t currentGuideCount = static_cast<uint32_t>(groom.guides.size());

    // Lock the scalp meshes once for the whole batch; each worker binds its own stack
    // facade against them (see HairBoundSurface::resolve).
    const auto boundLocked = groom.bound.lockMeshes();
    const size_t boundCount = groom.bound.size();

    std::for_each(std::execution::par_unseq, indices.begin(), indices.end(), [&](int i) {
        // Thread-local random generator for thread safety
        thread_local std::mt19937 tl_gen(42 + i + currentGuideCount);
        std::uniform_real_distribution<float> dist01(0.0f, 1.0f);
        
        // Random position within radius
        float angle = dist01(tl_gen) * 6.283f;
        float r = dist01(tl_gen) * radius;
        Vec3 offset = right * (std::cos(angle) * r) + forward * (std::sin(angle) * r);
        Vec3 rootPos = localPosition + offset;
        
        // Create strand
        HairStrand strand;
        strand.rootNormal = localNormal;
        strand.strandID = currentGuideCount + i;
        strand.type = StrandType::GUIDE;
        strand.randomSeed = dist01(tl_gen);
        
        float length = groom.params.length * (1.0f - groom.params.lengthVariation * dist01(tl_gen));
        
        strand.baseRootPos = rootPos;
        strand.baseLength = length;
        strand.rootNormal = localNormal;
        
        strand.materialID = groom.guides.empty() ? (uint16_t)0 : groom.guides[0].materialID;
        strand.points.resize(groom.params.pointsPerStrand);
        strand.groomedPositions.resize(groom.params.pointsPerStrand);
        for (uint32_t p = 0; p < groom.params.pointsPerStrand; ++p) {
            float t = static_cast<float>(p) / (groom.params.pointsPerStrand - 1);
            strand.groomedPositions[p] = rootPos + localNormal * (t * length);
        }
        
        // --- SKINNING FIX FOR BRUSH-ADDED STRANDS ---
        // We need barycentric coords and triangle index for skinning to work.
        // For now, we find the closest face in the scalp binding.
        strand.triangleIndex = 0;
        strand.barycentricUV = Vec2(0.33f, 0.33f); // Fallback
        strand.restGroomedPositions = strand.groomedPositions;

        float minDistSq = 1e30f;
        Triangle scratch;   // one stack facade per worker, rebound per slot
        for (size_t tIdx = 0; tIdx < boundCount; ++tIdx) {
            const Triangle* tri = groom.bound.resolve(boundLocked, tIdx, scratch);
            if (!tri) continue;
            Vec3 cnt = (tri->getV0() + tri->getV1() + tri->getV2()) * 0.333333f;
            Vec3 cntLocal = inverseTransform.transform_point(cnt);
            float distSq = (cntLocal - rootPos).length_squared();
            if (distSq < minDistSq) {
                minDistSq = distSq;
                strand.triangleIndex = (uint32_t)tIdx;
                // Rough barycentric approximation, ideally we project rootPos onto the triangle
                strand.barycentricUV = Vec2(0.33f, 0.33f);
            }
        }
        
        newStrands[i] = std::move(strand);
    });

    groom.guides.insert(groom.guides.end(), std::make_move_iterator(newStrands.begin()), std::make_move_iterator(newStrands.end()));

    
    restyleGroom(groomName);
    groom.isDirty = true;
    m_bvhDirty = true;
    m_statsDirty = true;
}


void HairSystem::removeStrandsAtPosition(const std::string& groomName, const Vec3& position, 
                                          float radius) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    GpuGuideGoal::sync(*this,groomName);GuideDynamics::sync(*this,groomName);
    auto it = m_grooms.find(groomName);
    if (it == m_grooms.end()) return;
    
    HairGroom& groom = it->second;
    
    // Transform world position to local space
    Matrix4x4 inverseTransform = groom.transform.inverse();
    Vec3 localPosition = inverseTransform.transform_point(position);
    
    float radiusSq = radius * radius;
    
    // Remove guides within radius (comparing in local space)
    auto removeFunc = [&](std::vector<HairStrand>& strands) {
        strands.erase(
            std::remove_if(std::execution::par_unseq, strands.begin(), strands.end(), 
                [&](const HairStrand& s) {
                    Vec3 diff = s.rootPosition() - localPosition;
                    return (diff.x * diff.x + diff.y * diff.y + diff.z * diff.z) < radiusSq;
                }
            ),
            strands.end()
        );
    };
    
    size_t oldGuideCount = groom.guides.size();
    size_t oldInterpCount = groom.interpolated.size();
    
    removeFunc(groom.guides);
    removeFunc(groom.interpolated);
    
    if (groom.guides.size() != oldGuideCount || groom.interpolated.size() != oldInterpCount) {
        groom.isDirty = true;
        m_bvhDirty = true;
        m_statsDirty = true;
    }
}

void HairSystem::restyleGroom(const std::string& name, const Physics::ForceFieldManager* forceManager, float time) {
    GuideDynamics::ForceScope force({forceManager,[](const void* obj,float t,const Vec3& p,const Vec3& v){return static_cast<const Physics::ForceFieldManager*>(obj)->evaluateAtFiltered(p,t,v,false,true,true,false);},time});
    restyleGroomImpl(name, {}, time);
}

void HairSystem::restyleGroom(const std::string& name,
                              const RayTrophiSim::SimulationForceFieldSnapshot* forceSnapshot,
                              float time) {
    GuideDynamics::ForceScope force({forceSnapshot,[](const void* obj,float t,const Vec3& p,const Vec3& v){return static_cast<const RayTrophiSim::SimulationForceFieldSnapshot*>(obj)->evaluateAt(p,t,v,RayTrophiSim::SimulationSystemKind::Hair);},time});
    restyleGroomImpl(name, {}, time);
}

void HairSystem::restyleGroomImpl(const std::string& name,
                                  const std::function<Vec3(const Vec3&, const Vec3&)>&,
                                  float time) {
    const auto forceSampler=GuideDynamics::currentForce;
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if(!GpuGuideGoal::forcing){if(!GpuGuideGoal::ordered())GpuGuideGoal::sync(*this,name);if(!GuideDynamics::gpuOrdered())GuideDynamics::sync(*this,name);}

    auto it = m_grooms.find(name);
    if (it == m_grooms.end()) return;
    
    HairGroom& groom = it->second;
    const HairGenerationParams& params = groom.params;
    const bool dynamics=GuideDynamics::dynamic(groom);
    auto* st=dynamics?&GuideDynamics::scratch(*this,groom):nullptr;
    if(!dynamics&&params.useDynamics)GuideDynamics::forget(*this,name);
    std::vector<Vec3> unusedPos;std::vector<float> unusedLen;
    auto& styled=st?st->styled:unusedPos;auto& lengths=st?st->lengths:unusedLen;
    
    {
    RTPERF_FRAME_SCOPE("sim.hair.restyle");
    // 1. Update all guide strands based on new styling params. Each strand is independent
    // (styling reads/writes only its own points; frizz uses a per-strand-seeded local RNG;
    // forceSampler is a read-only field evaluation), so parallelise across guides — this is
    // the hot path when dragging clumpiness/gravity/curl sliders on a dense groom.
    #pragma omp parallel for schedule(static)
    for (int si = 0; si < static_cast<int>(groom.guides.size()); ++si) {
        HairStrand& strand = groom.guides[si];
        strand.points.resize(params.pointsPerStrand);
        
        // Initialize groomedPositions if they don't exist or if point count changed
        // IMPORTANT: We do NOT do this every time, because skinning modifies groomedPositions.
        // We only initialize it here once (or if points count changes) using Bind Pose.
        if (strand.groomedPositions.size() != params.pointsPerStrand) {
            strand.groomedPositions.resize(params.pointsPerStrand);
            Vec3 rootPos = strand.baseRootPos;
            Vec3 normal = strand.rootNormal;
            float strandLength = strand.baseLength;
            float div = (params.pointsPerStrand > 1) ? (float)(params.pointsPerStrand - 1) : 1.0f;
            for (uint32_t p = 0; p < params.pointsPerStrand; ++p) {
                float t = static_cast<float>(p) / div;
                strand.groomedPositions[p] = rootPos + normal * (t * strandLength);
            }
        }
        

        float div = (params.pointsPerStrand > 1) ? (float)(params.pointsPerStrand - 1) : 1.0f;
        // The original per-point RNG was re-seeded with the same strand ID.
        // Preserve its first three draws and float expression; reuse only within this strand.
        Vec3 frizzJitter{};
        if (params.frizz > 0.0f) {
            ThreadSafeRNG rng(strand.strandID + 12345);
            frizzJitter = Vec3((rng.random()-0.5f)*2,(rng.random()-0.5f)*2,(rng.random()-0.5f)*2);
        }
        for (uint32_t p = 0; p < params.pointsPerStrand; ++p) {
            float t = static_cast<float>(p) / div;
            HairPoint& point = strand.points[p];
            point.v_coord = t;
            
            // Re-apply the same logic as generateOnMesh to find the "Goal/Rest" position
            Vec3 goalPos = strand.groomedPositions[p];

            // Extract implied normal and length from groomed positions for styling
            Vec3 impliedDiff = strand.groomedPositions.back() - strand.groomedPositions.front();
            float strandLength = impliedDiff.length();
            Vec3 normal = impliedDiff.normalize();
            if (strandLength < 1e-4f) { normal = Vec3(0, 1, 0); strandLength = 1e-4f; }
            
            if (params.waveAmplitude > 0.0f && params.waveFrequency > 0.0f) {
                float wave = sinf(t * params.waveFrequency * TWO_PI + strand.randomSeed * TWO_PI);
                Vec3 bitangent = (std::abs(normal.y) < 0.9f) ? Vec3::cross(normal, Vec3(0,1,0)) : Vec3::cross(normal, Vec3(1,0,0));
                bitangent.normalize();
                goalPos = goalPos + bitangent * (wave * params.waveAmplitude * t);
            }

            if (params.curlRadius > 0.0f && params.curlFrequency > 0.0f) {
                float angle = t * params.curlFrequency * TWO_PI + strand.randomSeed * TWO_PI;
                Vec3 bitangent = (std::abs(normal.y) < 0.9f) ? Vec3::cross(normal, Vec3(0,1,0)) : Vec3::cross(normal, Vec3(1,0,0));
                bitangent.normalize();
                Vec3 binormal = Vec3::cross(normal, bitangent).normalize();
                goalPos = goalPos + (bitangent * cosf(angle) + binormal * sinf(angle)) * (params.curlRadius * t);
            }

            if (params.roughness > 0.0f) {
                Vec3 noise(
                    sinf(t * 3.0f + strand.randomSeed * 10.0f),
                    sinf(t * 4.2f + 1.5f + strand.randomSeed * 11.0f),
                    sinf(t * 2.7f + 0.8f + strand.randomSeed * 9.0f)
                );
                goalPos = goalPos + noise * (params.roughness * t * strandLength * 0.2f);
            }

            if (params.frizz > 0.0f) {
                goalPos = goalPos + frizzJitter * (params.frizz * t * strandLength * 0.05f);
            }

            // Gravity droops the GOAL shape in BOTH modes. Dynamic hair used to shape-match
            // to a gravity-LESS straight rest (gravity was applied only as a tiny per-step
            // Verlet force that the 10%/step shape-matching immediately cancelled), so it
            // barely drooped and "weight did nothing" — the core "not physical" complaint.
            // t*t gives a natural root-anchored bend that grows toward the tip, scaled by the
            // strand length so it reads consistently across hair sizes.
            if (params.gravity > 0.0f) {
                goalPos.y -= t * t * params.gravity * strandLength;
            }

            if (!dynamics || !GuideDynamics::dynamicGuide(true,strand.baseLength)) {
                // Static styling remains the exact old rest/force path, also for short coat.
                if (params.forceInfluence > 0.0f) {
                    Vec3 currentWorldPos = groom.transform.transform_point(goalPos);
                    Vec3 force = forceSampler(currentWorldPos, Vec3(0,0,0),time);
                    goalPos = goalPos + force * (params.forceInfluence * t * t * 0.1f);
                }
                point.position = goalPos;
            }
            if(dynamics){const size_t i=size_t(si)*params.pointsPerStrand+p;styled[i]=goalPos;lengths[i]=p?(strand.groomedPositions[p]-strand.groomedPositions[p-1]).length():0.f;}

            point.radius = params.rootRadius * (1.0f - t) + params.tipRadius * t;
        }

        // --- Length Constraint Pass ---
        // Also applies to physics to ensure hair doesn't stretch infinitely
        if (params.pointsPerStrand > 1 && (!dynamics || !GuideDynamics::dynamicGuide(true,strand.baseLength))) {
            const int iterations=1;
            for (int iter = 0; iter < iterations; ++iter) {
                for (uint32_t p = 1; p < params.pointsPerStrand; ++p) {
                    float targetSegLen = (strand.groomedPositions[p] - strand.groomedPositions[p-1]).length();
                    Vec3 prev = strand.points[p-1].position;
                    Vec3 segDir = strand.points[p].position - prev;
                    float l = segDir.length();
                    
                    if (l > 1e-6f) {
                        strand.points[p].position = prev + (segDir / l) * targetSegLen;
                    } else {
                        strand.points[p].position = prev + strand.rootNormal * targetSegLen;
                    }
                }
            }
        }
        if(dynamics&&!GuideDynamics::dynamicGuide(true,strand.baseLength))for(uint32_t p=0;p<params.pointsPerStrand;++p)styled[size_t(si)*params.pointsPerStrand+p]=strand.points[p].position;
    }

    // [FIX] Skinned grooms have their positions updated to current World Space directly.
    // So we must ensure their transform is Identity to prevent double transformation.
    if (groom.bound.hasSkinData()) {
        groom.transform.setIdentity();
    }

    } // restyle diagnostics
    if(dynamics&&GuideDynamics::submit(*this,groom,*st))return; // batch refreshes children after solve
    // 2. Interpolate children
    interpolateChildren(groom);
    
   // m_bvhDirty = true;
}

void HairSystem::regenerateInterpolated(const std::string& groomName) {
    restyleGroom(groomName);
}

void HairSystem::setGravity(const std::string& groomName, float gravity) {
    if (HairGroom* g = getGroom(groomName)) {
        g->params.gravity = gravity;
        restyleGroom(groomName);
    }
}

void HairSystem::setClumpiness(const std::string& groomName, float clump) {
    if (HairGroom* g = getGroom(groomName)) {
        g->params.clumpiness = clump;
        restyleGroom(groomName);
    }
}

void HairSystem::bakeGroomToRest(const std::string& groomName) {
    if (groomName.empty()) return;
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    GpuGuideGoal::sync(*this,groomName);GuideDynamics::sync(*this,groomName);
    auto it = m_grooms.find(groomName);
    if (it == m_grooms.end()) return;
    HairGroom& groom = it->second;

    // Helper to get position/normal from barycentrics (Copy from updateSkinnedGroom logic)
    auto getPos = [](const Triangle& tri, float u, float v, bool original) {
        float w = 1.0f - u - v;
        if (original) {
            return tri.getOriginalVertexPosition(0) * w + 
                   tri.getOriginalVertexPosition(1) * u + 
                   tri.getOriginalVertexPosition(2) * v;
        } else {
            return tri.getVertexPosition(0) * w + 
                   tri.getVertexPosition(1) * u + 
                   tri.getVertexPosition(2) * v;
        }
    };
    auto getNorm = [](const Triangle& tri, float u, float v, bool original) {
        float w = 1.0f - u - v;
        if (original) {
            return (tri.getOriginalVertexNormal(0) * w + 
                    tri.getOriginalVertexNormal(1) * u + 
                    tri.getOriginalVertexNormal(2) * v).normalize();
        } else {
            return (tri.getVertexNormal(0) * w + 
                    tri.getVertexNormal(1) * u + 
                    tri.getVertexNormal(2) * v).normalize();
        }
    };

    // Lock the scalp meshes once for the whole loop; the stack facade below is rebound
    // per strand (see HairBoundSurface::resolve).
    const auto boundLocked = groom.bound.lockMeshes();
    const size_t boundCount = groom.bound.size();
    Triangle boundScratch;

    for (auto& strand : groom.guides) {
        if (!strand.groomedPositions.empty()) {
            // Ensure rest capacity
            if (strand.restGroomedPositions.size() != strand.groomedPositions.size()) {
                strand.restGroomedPositions.resize(strand.groomedPositions.size());
            }

            // Case 1: Skinned Mesh
            const Triangle* boundTri = (strand.triangleIndex < boundCount)
                ? groom.bound.resolve(boundLocked, strand.triangleIndex, boundScratch)
                : nullptr;
            if (boundTri) {
                const Triangle& tri = *boundTri;
                
                // 1. Calculate Old Frame (Bind Pose)
                // [FIX] P0 must be World Space at Generation time, so apply Initial Transform
                Vec3 rawN0 = getNorm(tri, strand.barycentricUV.u, strand.barycentricUV.v, true);
                // Same bind-frame origin as updateSkinnedGroom — the two must agree or a
                // bake and the next skinned update disagree about where "rest" lives.
                Vec3 P0 = strand.baseRootPos;
                Vec3 N0 = groom.initialMeshTransform.transform_vector(rawN0).normalize();
                
                // 2. Calculate New Frame (Current Pose)
                Vec3 P1 = getPos(tri, strand.barycentricUV.u, strand.barycentricUV.v, false);
                Vec3 N1 = getNorm(tri, strand.barycentricUV.u, strand.barycentricUV.v, false);
                
                // 3. Compute Rotation (align N0 to N1)
                Quaternion rot = Quaternion::rotationBetween(N0, N1);
                Matrix4x4 R = rot.toMatrix();
                // We need Inverse Rotation for baking: New -> Old
                // R^{-1} = R^T (for rotation matrices)
                
                for (size_t i = 0; i < strand.groomedPositions.size(); ++i) {
                    // Forward: New = P1 + R * (Old - P0)
                    // Inverse: Old - P0 = R^T * (New - P1)
                    //          Old = P0 + R^T * (New - P1)
                    
                    Vec3 currentPt = strand.groomedPositions[i];
                    Vec3 offsetInCurrent = currentPt - P1;
                    Vec3 offsetInRest = R.transpose().transform_vector(offsetInCurrent);
                    strand.restGroomedPositions[i] = P0 + offsetInRest;
                }
            } else {
                // Case 2: Rigid / Static (Just Copy)
                strand.restGroomedPositions = strand.groomedPositions;
            }
        }
    }
}


// ============================================================================
// Serialization Implementation
// ============================================================================

void to_json(nlohmann::json& j, const HairGenerationParams& p) {
    j = nlohmann::json{
        {"guideCount", p.guideCount},
        {"interpolatedPerGuide", p.interpolatedPerGuide},
        {"pointsPerStrand", p.pointsPerStrand},
        {"length", p.length},
        {"lengthVariation", p.lengthVariation},
        {"rootRadius", p.rootRadius},
        {"tipRadius", p.tipRadius},
        {"clumpiness", p.clumpiness},
        {"childRadius", p.childRadius},
        {"curlFrequency", p.curlFrequency},
        {"curlRadius", p.curlRadius},
        {"waveFrequency", p.waveFrequency},
        {"waveAmplitude", p.waveAmplitude},
        {"frizz", p.frizz},
        {"roughness", p.roughness},
        {"gravity", p.gravity},
        {"defaultMaterialID", p.defaultMaterialID},

        {"useTangentShading", p.useTangentShading},
        {"useBSpline", p.useBSpline},
        {"subdivisions", p.subdivisions},
        {"forceInfluence", p.forceInfluence},
        
        {"useDynamics", p.useDynamics},
        {"physicsDamping", p.physicsDamping},
        {"physicsStiffness", p.physicsStiffness},
        {"physicsMass", p.physicsMass},
        {"useMeshMap", p.useMeshMap},
        {"lift", p.lift}
    };
}


void from_json(const nlohmann::json& j, HairGenerationParams& p) {
    p.guideCount = j.value("guideCount", 1000u);
    p.interpolatedPerGuide = j.value("interpolatedPerGuide", 4u);
    p.pointsPerStrand = j.value("pointsPerStrand", 8u);
    p.length = j.value("length", 0.1f);
    p.lengthVariation = j.value("lengthVariation", 0.2f);
    p.rootRadius = j.value("rootRadius", 0.001f);
    p.tipRadius = j.value("tipRadius", 0.0001f);
    p.clumpiness = j.value("clumpiness", 0.5f);
    p.childRadius = j.value("childRadius", 0.01f);
    p.curlFrequency = j.value("curlFrequency", 0.0f);
    p.curlRadius = j.value("curlRadius", 0.01f);
    p.waveFrequency = j.value("waveFrequency", 0.0f);
    p.waveAmplitude = j.value("waveAmplitude", 0.0f);
    p.frizz = j.value("frizz", 0.0f);
    p.roughness = j.value("roughness", 0.0f);
    p.gravity = j.value("gravity", 0.0f);
    p.defaultMaterialID = j.value("defaultMaterialID", (uint16_t)0);
    p.useTangentShading = j.value("useTangentShading", true);
    p.useBSpline = j.value("useBSpline", true);
    p.subdivisions = j.value("subdivisions", 2u);
    p.forceInfluence = j.value("forceInfluence", 1.0f);
    
    p.useDynamics = j.value("useDynamics", false);
    p.physicsDamping = j.value("physicsDamping", 0.95f);
    p.physicsStiffness = j.value("physicsStiffness", 0.1f);
    p.physicsMass = j.value("physicsMass", 1.0f);
    p.useMeshMap = j.value("useMeshMap", false);
    p.lift = j.value("lift", 0.25f);
}
static nlohmann::json mat4ToJson(const Matrix4x4& m) {
    nlohmann::json j = nlohmann::json::array();
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 4; ++k)
            j.push_back(m.m[i][k]);
    return j;
}

static Matrix4x4 jsonToMat4(const nlohmann::json& j) {
    Matrix4x4 m;
    if (j.is_array() && j.size() == 16) {
        int idx = 0;
        for (int i = 0; i < 4; ++i)
            for (int k = 0; k < 4; ++k)
                m.m[i][k] = j[idx++];
    }
    return m;
}

nlohmann::json HairSystem::serialize(std::ostream* binaryOut) const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    GpuGuideGoal::syncAll(*const_cast<HairSystem*>(this));GuideDynamics::syncAll(*this);
    nlohmann::json j;
    j["materials"] = m_materials;
    nlohmann::json grooms_arr = nlohmann::json::array();

    for (const auto& [name, groom] : m_grooms) {
        nlohmann::json g;
        g["name"] = name;
        g["boundMeshName"] = groom.boundMeshName;
        const auto locked=groom.bound.lockMeshes();
        if(locked.size()==1&&locked[0]&&!groom.bound.faceIndex.empty()&&groom.bound.faceIndex.size()!=locked[0]->num_triangles())g["boundFaceSubset"]=groom.bound.faceIndex;
        // Preserve a saved subset while awaiting its transient scalp rebind.
        if(locked.empty()&&!groom.bound.faceIndex.empty())g["boundFaceSubset"]=groom.bound.faceIndex;
        g["params"] = groom.params;
        g["transform"] = mat4ToJson(groom.transform);
        g["initialMeshTransform"] = mat4ToJson(groom.initialMeshTransform);
        g["materialName"] = groom.materialName;
        g["visible"] = groom.isVisible;
        g["material"] = groom.material;
        if (const auto n=CinematicLighting::get(*this,name); n>0)
            g["material"]["cinematic_bounces"]=n;

        if (binaryOut) {
            // Binary Serialization (Fast)
            g["storage"] = "binary";
            // v2 appends scalp-binding + rest pose; v3 appends per-strand coatColor.
            g["binaryVersion"] = 3;
            
            // Record start offset
            std::streampos startPos = binaryOut->tellp();
            g["binaryOffset"] = (long long)startPos;
            
            // Write Guides
            uint32_t numGuides = (uint32_t)groom.guides.size();
            binaryOut->write(reinterpret_cast<const char*>(&numGuides), sizeof(numGuides));
            for (const auto& strand : groom.guides) {
                // Write Metadata
                binaryOut->write(reinterpret_cast<const char*>(&strand.strandID), sizeof(strand.strandID));
                binaryOut->write(reinterpret_cast<const char*>(&strand.materialID), sizeof(strand.materialID));
                int type = (int)strand.type;
                binaryOut->write(reinterpret_cast<const char*>(&type), sizeof(type));
                binaryOut->write(reinterpret_cast<const char*>(&strand.rootRadius), sizeof(strand.rootRadius));
                binaryOut->write(reinterpret_cast<const char*>(&strand.tipRadius), sizeof(strand.tipRadius));
                binaryOut->write(reinterpret_cast<const char*>(&strand.randomSeed), sizeof(strand.randomSeed));
                binaryOut->write(reinterpret_cast<const char*>(&strand.rootUV), sizeof(strand.rootUV));
                binaryOut->write(reinterpret_cast<const char*>(&strand.rootNormal), sizeof(strand.rootNormal));
                binaryOut->write(reinterpret_cast<const char*>(&strand.baseRootPos), sizeof(strand.baseRootPos));
                binaryOut->write(reinterpret_cast<const char*>(&strand.baseLength), sizeof(strand.baseLength));
                binaryOut->write(reinterpret_cast<const char*>(&strand.clumpScale), sizeof(strand.clumpScale));
                binaryOut->write(reinterpret_cast<const char*>(&strand.meshMaterialID), sizeof(strand.meshMaterialID));
                
                // Write Points
                uint32_t numPoints = (uint32_t)strand.points.size();
                binaryOut->write(reinterpret_cast<const char*>(&numPoints), sizeof(numPoints));
                if (numPoints > 0) {
                    binaryOut->write(reinterpret_cast<const char*>(strand.points.data()), numPoints * sizeof(HairPoint));
                }

                // Write Groomed Positions (Usually control points)
                uint32_t numGroomed = (uint32_t)strand.groomedPositions.size();
                binaryOut->write(reinterpret_cast<const char*>(&numGroomed), sizeof(numGroomed));
                if (numGroomed > 0) {
                    binaryOut->write(reinterpret_cast<const char*>(strand.groomedPositions.data()), numGroomed * sizeof(Vec3));
                }

                // v2: scalp binding + rest pose
                binaryOut->write(reinterpret_cast<const char*>(&strand.triangleIndex), sizeof(strand.triangleIndex));
                binaryOut->write(reinterpret_cast<const char*>(&strand.barycentricUV), sizeof(strand.barycentricUV));
                uint32_t numRest = (uint32_t)strand.restGroomedPositions.size();
                binaryOut->write(reinterpret_cast<const char*>(&numRest), sizeof(numRest));
                if (numRest > 0) {
                    binaryOut->write(reinterpret_cast<const char*>(strand.restGroomedPositions.data()), numRest * sizeof(Vec3));
                }
                const uint8_t hasCoat = strand.hasCoatColor ? 1u : 0u;
                binaryOut->write(reinterpret_cast<const char*>(&hasCoat), sizeof(hasCoat));
                binaryOut->write(reinterpret_cast<const char*>(&strand.coatColor), sizeof(strand.coatColor));
            }

            // Write Interpolated (Optional - can be regenerated, but saving preserves exact state)
            uint32_t numInterpolated = (uint32_t)groom.interpolated.size();
            binaryOut->write(reinterpret_cast<const char*>(&numInterpolated), sizeof(numInterpolated));
            // Same binary format for interpolated strands...
            // Optimization: Maybe skip saving interpolated and just regenerate?
            // BUT: If user Painted heavily, regeneration might lose detail if not deterministic.
            // Let's save them for safety.
            for (const auto& strand : groom.interpolated) {
                // ... (Copy/Paste same logic or helper function?)
                // Helper would be better but let's keep it inline for this specific task
                binaryOut->write(reinterpret_cast<const char*>(&strand.strandID), sizeof(strand.strandID));
                binaryOut->write(reinterpret_cast<const char*>(&strand.materialID), sizeof(strand.materialID));
                int type = (int)strand.type;
                binaryOut->write(reinterpret_cast<const char*>(&type), sizeof(type));
                binaryOut->write(reinterpret_cast<const char*>(&strand.rootRadius), sizeof(strand.rootRadius));
                binaryOut->write(reinterpret_cast<const char*>(&strand.tipRadius), sizeof(strand.tipRadius));
                binaryOut->write(reinterpret_cast<const char*>(&strand.randomSeed), sizeof(strand.randomSeed));
                binaryOut->write(reinterpret_cast<const char*>(&strand.rootUV), sizeof(strand.rootUV));
                binaryOut->write(reinterpret_cast<const char*>(&strand.rootNormal), sizeof(strand.rootNormal));
                binaryOut->write(reinterpret_cast<const char*>(&strand.baseRootPos), sizeof(strand.baseRootPos));
                binaryOut->write(reinterpret_cast<const char*>(&strand.baseLength), sizeof(strand.baseLength));
                binaryOut->write(reinterpret_cast<const char*>(&strand.clumpScale), sizeof(strand.clumpScale));
                binaryOut->write(reinterpret_cast<const char*>(&strand.meshMaterialID), sizeof(strand.meshMaterialID));
                
                uint32_t numPoints = (uint32_t)strand.points.size();
                binaryOut->write(reinterpret_cast<const char*>(&numPoints), sizeof(numPoints));
                if (numPoints > 0) binaryOut->write(reinterpret_cast<const char*>(strand.points.data()), numPoints * sizeof(HairPoint));

                uint32_t numGroomed = (uint32_t)strand.groomedPositions.size();
                binaryOut->write(reinterpret_cast<const char*>(&numGroomed), sizeof(numGroomed));
                if (numGroomed > 0) binaryOut->write(reinterpret_cast<const char*>(strand.groomedPositions.data()), numGroomed * sizeof(Vec3));

                // v2: scalp binding + rest pose
                binaryOut->write(reinterpret_cast<const char*>(&strand.triangleIndex), sizeof(strand.triangleIndex));
                binaryOut->write(reinterpret_cast<const char*>(&strand.barycentricUV), sizeof(strand.barycentricUV));
                uint32_t numRest = (uint32_t)strand.restGroomedPositions.size();
                binaryOut->write(reinterpret_cast<const char*>(&numRest), sizeof(numRest));
                if (numRest > 0) binaryOut->write(reinterpret_cast<const char*>(strand.restGroomedPositions.data()), numRest * sizeof(Vec3));
                const uint8_t hasCoat = strand.hasCoatColor ? 1u : 0u;
                binaryOut->write(reinterpret_cast<const char*>(&hasCoat), sizeof(hasCoat));
                binaryOut->write(reinterpret_cast<const char*>(&strand.coatColor), sizeof(strand.coatColor));
            }

            std::streampos endPos = binaryOut->tellp();
            g["binarySize"] = (long long)(endPos - startPos);

        } else {
            // Legacy JSON Fallback
            g["storage"] = "json";
            g["guides"] = groom.guides;
            g["interpolated"] = groom.interpolated;
        }

        grooms_arr.push_back(g);
    }

    j["grooms"] = grooms_arr;
    return j;
}

void HairSystem::deserialize(const nlohmann::json& j, std::istream* binaryIn) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    clearAll();

    if (j.contains("materials")) {
        m_materials = j["materials"].get<std::unordered_map<std::string, HairMaterialParams>>();
    }

    if (j.contains("grooms")) {
        for (const auto& g : j["grooms"]) {
            std::string name = g.value("name", "undefined");
            HairGroom& groom = m_grooms[name];
            
            groom.name = name;
            groom.boundMeshName = g.value("boundMeshName", "");
            if(g.contains("boundFaceSubset")&&g["boundFaceSubset"].is_array()){groom.bound.faceIndex=g["boundFaceSubset"].get<std::vector<uint32_t>>();groom.bound.faceMesh.assign(groom.bound.faceIndex.size(),0u);}
            if (g.contains("params")) groom.params = g["params"];
            if (g.contains("transform")) groom.transform = jsonToMat4(g["transform"]);
            if (g.contains("initialMeshTransform")) groom.initialMeshTransform = jsonToMat4(g["initialMeshTransform"]);
            groom.materialName = g.value("materialName", "");
            groom.isVisible = g.value("visible", true);
            if (g.contains("material")) {
                groom.material = g["material"];
                const auto& m=g["material"];
                if(m.contains("cinematic_bounces")&&m["cinematic_bounces"].is_number_integer()) {
                    // Out-of-range/malformed project fields cannot enable the mode.
                    const auto n=m["cinematic_bounces"].get<int64_t>();
                    if(n>0&&n<=CinematicLighting::MaxBounces)
                        CinematicLighting::set(*this,name,static_cast<unsigned>(n));
                }
            }
            
            std::string storage = g.value("storage", "json");
            const int binVersion = g.value("binaryVersion", 1);

            if (storage == "binary" && binaryIn) {
                // Load from binary stream
                long long offset = g.value("binaryOffset", 0LL);
                binaryIn->seekg(offset);
                
                auto readStrand = [&](HairStrand& s) {
                    binaryIn->read(reinterpret_cast<char*>(&s.strandID), sizeof(s.strandID));
                    binaryIn->read(reinterpret_cast<char*>(&s.materialID), sizeof(s.materialID));
                    int type;
                    binaryIn->read(reinterpret_cast<char*>(&type), sizeof(type));
                    s.type = (StrandType)type;
                    binaryIn->read(reinterpret_cast<char*>(&s.rootRadius), sizeof(s.rootRadius));
                    binaryIn->read(reinterpret_cast<char*>(&s.tipRadius), sizeof(s.tipRadius));
                    binaryIn->read(reinterpret_cast<char*>(&s.randomSeed), sizeof(s.randomSeed));
                    binaryIn->read(reinterpret_cast<char*>(&s.rootUV), sizeof(s.rootUV));
                    binaryIn->read(reinterpret_cast<char*>(&s.rootNormal), sizeof(s.rootNormal));
                    binaryIn->read(reinterpret_cast<char*>(&s.baseRootPos), sizeof(s.baseRootPos));
                    binaryIn->read(reinterpret_cast<char*>(&s.baseLength), sizeof(s.baseLength));
                    binaryIn->read(reinterpret_cast<char*>(&s.clumpScale), sizeof(s.clumpScale));
                    binaryIn->read(reinterpret_cast<char*>(&s.meshMaterialID), sizeof(s.meshMaterialID));
                    
                    uint32_t numPoints;
                    binaryIn->read(reinterpret_cast<char*>(&numPoints), sizeof(numPoints));
                    if (numPoints > 0) {
                        s.points.resize(numPoints);
                        binaryIn->read(reinterpret_cast<char*>(s.points.data()), numPoints * sizeof(HairPoint));
                    }

                    uint32_t numGroomed;
                    binaryIn->read(reinterpret_cast<char*>(&numGroomed), sizeof(numGroomed));
                    if (numGroomed > 0) {
                        s.groomedPositions.resize(numGroomed);
                        binaryIn->read(reinterpret_cast<char*>(s.groomedPositions.data()), numGroomed * sizeof(Vec3));
                    }

                    if (binVersion >= 2) {
                        binaryIn->read(reinterpret_cast<char*>(&s.triangleIndex), sizeof(s.triangleIndex));
                        binaryIn->read(reinterpret_cast<char*>(&s.barycentricUV), sizeof(s.barycentricUV));
                        uint32_t numRest;
                        binaryIn->read(reinterpret_cast<char*>(&numRest), sizeof(numRest));
                        if (numRest > 0) {
                            s.restGroomedPositions.resize(numRest);
                            binaryIn->read(reinterpret_cast<char*>(s.restGroomedPositions.data()), numRest * sizeof(Vec3));
                        }
                        if (binVersion >= 3) {
                            uint8_t hasCoat = 0u;
                            binaryIn->read(reinterpret_cast<char*>(&hasCoat), sizeof(hasCoat));
                            s.hasCoatColor = (hasCoat != 0u);
                            binaryIn->read(reinterpret_cast<char*>(&s.coatColor), sizeof(s.coatColor));
                        }
                    } else {
                        // v1 never stored the binding; the rest pose is the loaded groom pose,
                        // which is what the pre-v2 runtime effectively used anyway.
                        s.restGroomedPositions = s.groomedPositions;
                    }
                };

                // Read Guides
                uint32_t numGuides;
                binaryIn->read(reinterpret_cast<char*>(&numGuides), sizeof(numGuides));
                groom.guides.resize(numGuides);
                for(uint32_t i=0; i<numGuides; ++i) readStrand(groom.guides[i]);

                // Read Interpolated
                uint32_t numInterpolated;
                binaryIn->read(reinterpret_cast<char*>(&numInterpolated), sizeof(numInterpolated));
                groom.interpolated.resize(numInterpolated);
                for(uint32_t i=0; i<numInterpolated; ++i) readStrand(groom.interpolated[i]);

            } else {
                // Legacy JSON Load
                if (g.contains("guides")) {
                    groom.guides = g["guides"].get<std::vector<HairStrand>>();
                }
                if (g.contains("interpolated")) {
                    groom.interpolated = g["interpolated"].get<std::vector<HairStrand>>();
                }
            }
            
            groom.isDirty = true;
            m_statsDirty = true;
        }
    }

    m_bvhDirty = true;
    m_statsDirty = true;
}


// ============================================================================
// GPU Grooming / Brushing Implementation
// ============================================================================

bool HairSystem::appendGroom(HairGroom&& groom) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (groom.name.empty() || groom.guides.empty()) {
        return false;
    }
    const auto name = groom.name;
    if (!m_grooms.try_emplace(name, std::move(groom)).second) {
        return false;
    }
    ChildSurface::forgetFrame(*this,name);
    GuideDynamics::forget(*this,name);
    m_statsDirty = true;
    m_cpuBvhDirty = true;
    m_bvhDirty = true;
    return true;
}

} // namespace Hair
