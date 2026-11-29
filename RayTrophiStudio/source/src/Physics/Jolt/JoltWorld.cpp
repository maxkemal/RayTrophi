#include "JoltWorld.h"

#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/SoftBody/SoftBodySharedSettings.h>
#include <Jolt/Physics/SoftBody/SoftBodyCreationSettings.h>
#include <Jolt/Physics/SoftBody/SoftBodyMotionProperties.h>

#include "JoltTypes.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

JPH_SUPPRESS_WARNINGS

namespace RayTrophiSim {
namespace JoltIntegration {

namespace {

// ---- Layers --------------------------------------------------------------
namespace Layers {
static constexpr JPH::ObjectLayer NON_MOVING = 0;
static constexpr JPH::ObjectLayer MOVING = 1;
static constexpr JPH::ObjectLayer SENSOR = 2;
static constexpr JPH::ObjectLayer NUM_LAYERS = 3;
}

namespace BroadPhaseLayers {
static constexpr JPH::BroadPhaseLayer NON_MOVING(0);
static constexpr JPH::BroadPhaseLayer MOVING(1);
static constexpr JPH::uint NUM_LAYERS(2);
}

class BPLayerInterfaceImpl final : public JPH::BroadPhaseLayerInterface {
public:
    JPH::uint GetNumBroadPhaseLayers() const override { return BroadPhaseLayers::NUM_LAYERS; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override {
        return (layer == Layers::NON_MOVING) ? BroadPhaseLayers::NON_MOVING
                                             : BroadPhaseLayers::MOVING;
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer) const override { return "JoltWorld"; }
#endif
};

class ObjectVsBroadPhaseLayerFilterImpl final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer layer1, JPH::BroadPhaseLayer layer2) const override {
        if (layer1 == Layers::NON_MOVING || layer1 == Layers::SENSOR) {
            return layer2 == BroadPhaseLayers::MOVING;
        }
        return true;
    }
};

class ObjectLayerPairFilterImpl final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override {
        if (a == Layers::NON_MOVING) return b == Layers::MOVING;
        if (a == Layers::SENSOR) return b == Layers::MOVING;
        if (b == Layers::SENSOR) return a == Layers::MOVING;
        return true;
    }
};

class IgnoreSensorObjectLayerFilter final : public JPH::ObjectLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer layer) const override {
        return layer != Layers::SENSOR;
    }
};

// ---- Contact capture listener --------------------------------------------
// Accumulates impact events from the physics job threads during Update. Reading
// bodies is allowed inside the callbacks (they are locked for read); we must NOT
// touch the BodyInterface here. Events are drained on the main thread after the
// step. The impulse is estimated from the PRE-SOLVE relative velocity (Jolt has
// not run the constraint solver yet at OnContactAdded) and the reduced mass.
class ContactCaptureListener final : public JPH::ContactListener {
public:
    void setEnabled(bool e) { enabled_.store(e, std::memory_order_relaxed); }
    bool enabled() const { return enabled_.load(std::memory_order_relaxed); }

    void drain(std::vector<ContactEvent>& out) {
        std::lock_guard<std::mutex> lk(mutex_);
        out.swap(events_);
        events_.clear();
    }
    void clear() {
        std::lock_guard<std::mutex> lk(mutex_);
        events_.clear();
    }

    void OnContactAdded(const JPH::Body& b1, const JPH::Body& b2,
                        const JPH::ContactManifold& m, JPH::ContactSettings&) override {
        capture(b1, b2, m, /*is_new=*/true);
    }
    void OnContactPersisted(const JPH::Body& b1, const JPH::Body& b2,
                            const JPH::ContactManifold& m, JPH::ContactSettings&) override {
        capture(b1, b2, m, /*is_new=*/false);
    }

private:
    void capture(const JPH::Body& b1, const JPH::Body& b2,
                 const JPH::ContactManifold& m, bool is_new) {
        if (!enabled_.load(std::memory_order_relaxed)) return;
        if (m.mRelativeContactPointsOn1.empty()) return;

        const JPH::RVec3 wp = m.GetWorldSpaceContactPointOn1(0);
        const JPH::Vec3 n = m.mWorldSpaceNormal;  // points from shape 1 toward shape 2
        // Pre-solve relative velocity at the contact point. >0 along n => the two
        // bodies are approaching (a real impact), <=0 => resting / separating.
        const bool sensor_pair = b1.IsSensor() || b2.IsSensor();
        const JPH::Vec3 v_rel = b1.GetPointVelocity(wp) - b2.GetPointVelocity(wp);
        const float closing = v_rel.Dot(n);
        if (!sensor_pair && closing < kMinClosingSpeed) return;

        // Only DYNAMIC bodies have finite mass; static AND kinematic act as
        // infinite mass (inverse 0). GetInverseMass() asserts Dynamic, so guard on
        // IsDynamic() and use the unchecked accessor.
        const float inv_m1 = b1.IsDynamic() ? b1.GetMotionPropertiesUnchecked()->GetInverseMassUnchecked() : 0.0f;
        const float inv_m2 = b2.IsDynamic() ? b2.GetMotionPropertiesUnchecked()->GetInverseMassUnchecked() : 0.0f;
        const float inv_sum = inv_m1 + inv_m2;
        const float reduced_mass = (inv_sum > 0.0f) ? (1.0f / inv_sum) : 0.0f;

        ContactEvent e;
        e.body_a = b1.GetID().GetIndexAndSequenceNumber();
        e.body_b = b2.GetID().GetIndexAndSequenceNumber();
        e.point = toRT(wp);
        e.normal = toRT(n);
        e.closing_speed = closing;
        e.impulse = sensor_pair ? 0.0f : (reduced_mass * closing);
        e.is_new = is_new;
        e.is_sensor = sensor_pair;

        std::lock_guard<std::mutex> lk(mutex_);
        if (events_.size() < kMaxEvents) events_.push_back(e);
    }

    static constexpr float kMinClosingSpeed = 0.25f;  // m/s; ignore resting jitter
    static constexpr std::size_t kMaxEvents = 8192;   // hard cap (busy scenes)

    std::atomic<bool> enabled_{ false };
    std::mutex mutex_;
    std::vector<ContactEvent> events_;
};

// ---- Process-wide Jolt registration (refcounted) -------------------------
std::mutex g_jolt_reg_mutex;
int g_jolt_refcount = 0;

void TraceImpl(const char* fmt, ...) {
    va_list list;
    va_start(list, fmt);
    char buffer[1024];
    std::vsnprintf(buffer, sizeof(buffer), fmt, list);
    va_end(list);
    std::printf("[Jolt] %s\n", buffer);
}

#ifdef JPH_ENABLE_ASSERTS
bool AssertFailedImpl(const char* expr, const char* msg, const char* file, JPH::uint line) {
    std::printf("[Jolt][ASSERT] %s:%u: (%s) %s\n", file, line, expr, msg ? msg : "");
    return true; // trigger a breakpoint in the debugger
}
#endif

void ensureJoltRegistered() {
    std::lock_guard<std::mutex> lock(g_jolt_reg_mutex);
    if (g_jolt_refcount++ == 0) {
        JPH::RegisterDefaultAllocator();
        JPH::Trace = TraceImpl;
        JPH_IF_ENABLE_ASSERTS(JPH::AssertFailed = AssertFailedImpl;)
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    }
}

void releaseJoltRegistered() {
    std::lock_guard<std::mutex> lock(g_jolt_reg_mutex);
    if (g_jolt_refcount > 0 && --g_jolt_refcount == 0) {
        JPH::UnregisterTypes();
        delete JPH::Factory::sInstance;
        JPH::Factory::sInstance = nullptr;
    }
}

inline JPH::BodyID toBodyID(JoltBodyHandle h) { return JPH::BodyID(h); }

} // namespace

// ---- Impl ----------------------------------------------------------------
struct JoltWorld::Impl {
    bool initialized = false;

    std::unique_ptr<JPH::TempAllocatorImpl> temp_allocator;
    std::unique_ptr<JPH::JobSystemThreadPool> job_system;

    // Filters MUST outlive physics_system (PhysicsSystem::Init stores refs to
    // them), so declare them before physics_system => destructed AFTER it.
    BPLayerInterfaceImpl bp_layer_interface;
    ObjectVsBroadPhaseLayerFilterImpl obj_vs_bp_filter;
    ObjectLayerPairFilterImpl obj_layer_pair_filter;
    // Must outlive physics_system (SetContactListener stores a raw pointer), so
    // declare it BEFORE physics_system => destructed AFTER it.
    ContactCaptureListener contact_listener;

    std::unique_ptr<JPH::PhysicsSystem> physics_system;
    std::vector<JPH::BodyID> bodies;
    // Soft bodies hold a reference to their shared settings; keep the refs alive for
    // the world's lifetime so the simulating bodies never dangle.
    std::vector<JPH::Ref<JPH::SoftBodySharedSettings>> soft_settings;
};

JoltWorld::JoltWorld() : impl_(std::make_unique<Impl>()) {}

JoltWorld::~JoltWorld() { shutdown(); }

bool JoltWorld::init(const Config& cfg) {
    if (impl_->initialized) return true;

    ensureJoltRegistered();

    impl_->temp_allocator = std::make_unique<JPH::TempAllocatorImpl>(16 * 1024 * 1024);

    const int threads = (cfg.num_threads >= 0)
                            ? cfg.num_threads
                            : std::max(1, (int)std::thread::hardware_concurrency() - 1);
    impl_->job_system = std::make_unique<JPH::JobSystemThreadPool>(
        JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, threads);

    impl_->physics_system = std::make_unique<JPH::PhysicsSystem>();
    impl_->physics_system->Init(cfg.max_bodies, 0, cfg.max_body_pairs, cfg.max_contact_constraints,
                                impl_->bp_layer_interface, impl_->obj_vs_bp_filter,
                                impl_->obj_layer_pair_filter);
    impl_->physics_system->SetGravity(toJolt(cfg.gravity));
    impl_->physics_system->SetContactListener(&impl_->contact_listener);

    impl_->initialized = true;
    return true;
}

void JoltWorld::shutdown() {
    if (!impl_->initialized) return;

    clearBodies();
    impl_->physics_system.reset();   // destroy before releasing Factory
    impl_->job_system.reset();
    impl_->temp_allocator.reset();
    impl_->initialized = false;

    releaseJoltRegistered();
}

bool JoltWorld::isInitialized() const { return impl_->initialized; }

JoltBodyHandle JoltWorld::createBody(const JoltBodyDesc& desc) {
    if (!impl_->initialized) return kInvalidBody;

    // Resolve the effective motion type up front: a Mesh shape needs it to decide
    // between an exact triangle MeshShape (static only) and a ConvexHull (moving).
    const JoltMotionType effective_motion =
        (!desc.dynamic && desc.motion_type == JoltMotionType::Dynamic)
            ? JoltMotionType::Static
            : desc.motion_type;
    const bool is_dynamic = effective_motion == JoltMotionType::Dynamic;
    const bool is_kinematic = effective_motion == JoltMotionType::Kinematic;

    JPH::ShapeRefC shape;
    switch (desc.shape) {
        case JoltShapeType::Box: {
            JPH::Vec3 he = toJolt(desc.half_extents);
            float min_extent = std::min({ he.GetX(), he.GetY(), he.GetZ() });
            float convex_radius = std::min(JPH::cDefaultConvexRadius, 0.5f * std::max(0.0f, min_extent));
            JPH::BoxShapeSettings s(he, convex_radius);
            s.SetEmbedded();
            JPH::ShapeSettings::ShapeResult r = s.Create();
            if (r.HasError()) return kInvalidBody;
            shape = r.Get();
            break;
        }
        case JoltShapeType::Sphere: {
            JPH::SphereShapeSettings s(std::max(1e-4f, desc.radius));
            s.SetEmbedded();
            JPH::ShapeSettings::ShapeResult r = s.Create();
            if (r.HasError()) return kInvalidBody;
            shape = r.Get();
            break;
        }
        case JoltShapeType::Capsule: {
            JPH::CapsuleShapeSettings s(std::max(1e-4f, desc.half_height), std::max(1e-4f, desc.radius));
            s.SetEmbedded();
            JPH::ShapeSettings::ShapeResult r = s.Create();
            if (r.HasError()) return kInvalidBody;
            shape = r.Get();
            break;
        }
        case JoltShapeType::Mesh: {
            if (desc.mesh_vertices.size() < 3 || desc.mesh_indices.size() < 3)
                return kInvalidBody;
            const JPH::uint vcount = (JPH::uint)desc.mesh_vertices.size();
            if (effective_motion == JoltMotionType::Static) {
                // Static: exact triangle MeshShape — the true mesh boundary (rocks,
                // terrain, hulls), not an OBB. Jolt forbids MeshShape on a moving
                // body, so this branch is static-only.
                JPH::VertexList verts;
                verts.reserve(desc.mesh_vertices.size());
                for (const Vec3& v : desc.mesh_vertices)
                    verts.push_back(JPH::Float3(v.x, v.y, v.z));
                JPH::IndexedTriangleList tris;
                tris.reserve(desc.mesh_indices.size() / 3);
                for (std::size_t t = 0; t + 2 < desc.mesh_indices.size(); t += 3) {
                    const JPH::uint a = desc.mesh_indices[t + 0];
                    const JPH::uint b = desc.mesh_indices[t + 1];
                    const JPH::uint c = desc.mesh_indices[t + 2];
                    if (a >= vcount || b >= vcount || c >= vcount) continue;
                    if (a == b || b == c || a == c) continue;
                    tris.push_back(JPH::IndexedTriangle(a, b, c, 0));
                }
                if (tris.empty()) return kInvalidBody;
                JPH::MeshShapeSettings s(std::move(verts), std::move(tris));
                s.SetEmbedded();
                JPH::ShapeSettings::ShapeResult r = s.Create();
                if (r.HasError()) return kInvalidBody;
                shape = r.Get();
            } else {
                // Dynamic / Kinematic: Jolt forbids a concave MeshShape on a moving
                // body, so the collider has to be built from convex parts.
                //
                // ★ ONE HULL PER CONNECTED COMPONENT, not one hull for the body.
                //
                // A single hull over every vertex is only honest when the body is
                // one connected lump. An exact fracture shard frequently is not:
                // a Voronoi cell cutting across a water tower takes a piece of one
                // plank and a piece of the next, with air between them. Hulling
                // that pair together spans the gap, and the shard collides as a
                // solid brick that is mostly empty space — the visible mesh and
                // the thing physics reacts to stop being the same object.
                //
                // Components come free: the resolver hands us WELDED, indexed
                // vertices, so "connected" is just shared indices.
                std::vector<int> parent(desc.mesh_vertices.size());
                for (std::size_t i = 0; i < parent.size(); ++i)
                    parent[i] = static_cast<int>(i);
                std::function<int(int)> find = [&](int x) {
                    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
                    return x;
                };
                auto unite = [&](int a, int b) {
                    const int ra = find(a), rb = find(b);
                    if (ra != rb) parent[ra] = rb;
                };
                for (std::size_t t = 0; t + 2 < desc.mesh_indices.size(); t += 3) {
                    const JPH::uint a = desc.mesh_indices[t + 0];
                    const JPH::uint b = desc.mesh_indices[t + 1];
                    const JPH::uint c = desc.mesh_indices[t + 2];
                    if (a >= vcount || b >= vcount || c >= vcount) continue;
                    unite(static_cast<int>(a), static_cast<int>(b));
                    unite(static_cast<int>(b), static_cast<int>(c));
                }
                std::unordered_map<int, JPH::Array<JPH::Vec3>> components;
                for (std::size_t i = 0; i < desc.mesh_vertices.size(); ++i) {
                    const Vec3& v = desc.mesh_vertices[i];
                    components[find(static_cast<int>(i))].push_back(
                        JPH::Vec3(v.x, v.y, v.z));
                }

                auto makeHull = [](const JPH::Array<JPH::Vec3>& points) -> JPH::ShapeRefC {
                    if (points.size() < 4) return {};   // no 3D hull from a sliver
                    JPH::ConvexHullShapeSettings s(points, JPH::cDefaultConvexRadius);
                    s.SetEmbedded();
                    JPH::ShapeSettings::ShapeResult r = s.Create();
                    return r.HasError() ? JPH::ShapeRefC{} : r.Get();
                };

                // A body shattered into hundreds of specks would build a compound
                // more expensive than the collision it serves. Past that, one hull
                // is the cheaper lie.
                constexpr std::size_t kMaxCompoundParts = 64;
                std::vector<JPH::ShapeRefC> parts;
                if (components.size() > 1 && components.size() <= kMaxCompoundParts) {
                    parts.reserve(components.size());
                    for (const auto& entry : components) {
                        JPH::ShapeRefC hull = makeHull(entry.second);
                        if (hull.GetPtr() != nullptr) parts.push_back(std::move(hull));
                    }
                }

                if (parts.size() > 1) {
                    JPH::StaticCompoundShapeSettings s;
                    s.SetEmbedded();
                    // The vertices are already world-space at rest and the body is
                    // created at identity, so every part sits at the origin with no
                    // rotation of its own.
                    for (const JPH::ShapeRefC& part : parts)
                        s.AddShape(JPH::Vec3::sZero(), JPH::Quat::sIdentity(), part);
                    JPH::ShapeSettings::ShapeResult r = s.Create();
                    if (r.HasError()) return kInvalidBody;
                    shape = r.Get();
                } else {
                    JPH::Array<JPH::Vec3> points;
                    points.reserve(desc.mesh_vertices.size());
                    for (const Vec3& v : desc.mesh_vertices)
                        points.push_back(JPH::Vec3(v.x, v.y, v.z));
                    JPH::ShapeRefC hull = makeHull(points);
                    if (hull.GetPtr() == nullptr) return kInvalidBody;
                    shape = hull;
                }
            }
            break;
        }
        case JoltShapeType::HeightField: {
            const uint32_t n = desc.heightfield_sample_count;
            if (n < 4 || (n % 2u) != 0 ||
                desc.heightfield_samples.size() != static_cast<size_t>(n) * static_cast<size_t>(n)) {
                return kInvalidBody;
            }
            JPH::HeightFieldShapeSettings s(
                desc.heightfield_samples.data(),
                toJolt(desc.heightfield_offset),
                toJolt(desc.heightfield_scale),
                n);
            s.mBlockSize = (n >= 8 && (n % 4u) == 0) ? 4u : 2u;
            s.SetEmbedded();
            JPH::ShapeSettings::ShapeResult r = s.Create();
            if (r.HasError()) return kInvalidBody;
            shape = r.Get();
            break;
        }
        default:
            return kInvalidBody;
    }

    JPH::RVec3 pos;
    JPH::Quat rot;
    decomposeToJolt(desc.transform, pos, rot);

    const bool force_static = (desc.shape == JoltShapeType::HeightField);
    const JPH::EMotionType motion = force_static
        ? JPH::EMotionType::Static
        : (is_dynamic ? JPH::EMotionType::Dynamic
                      : (is_kinematic ? JPH::EMotionType::Kinematic : JPH::EMotionType::Static));
    const JPH::ObjectLayer layer = desc.is_sensor
        ? Layers::SENSOR
        : ((!force_static && (is_dynamic || is_kinematic)) ? Layers::MOVING : Layers::NON_MOVING);

    JPH::BodyCreationSettings settings(shape, pos, rot, motion, layer);
    settings.mIsSensor = desc.is_sensor;
    if (desc.is_sensor && is_kinematic && !force_static) {
        settings.mCollideKinematicVsNonDynamic = true;
    }
    settings.mFriction = desc.friction;
    settings.mRestitution = desc.restitution;
    settings.mAllowSleeping = desc.sleep_enabled;
    settings.mLinearDamping = desc.linear_damping;
    settings.mAngularDamping = desc.angular_damping;
    settings.mGravityFactor = desc.gravity_scale;
    if (is_dynamic || is_kinematic) {
        settings.mLinearVelocity = toJolt(desc.initial_linear_velocity);
        settings.mAngularVelocity = toJolt(desc.initial_angular_velocity);
    }
    if (is_dynamic) {
        if (desc.mass > 0.0f) {
            settings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
            settings.mMassPropertiesOverride.mMass = desc.mass;
        }
    }

    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    const JPH::EActivation act = ((is_dynamic || is_kinematic) && desc.start_active)
                                     ? JPH::EActivation::Activate
                                     : JPH::EActivation::DontActivate;
    JPH::BodyID id = bi.CreateAndAddBody(settings, act);
    if (id.IsInvalid()) return kInvalidBody;

    impl_->bodies.push_back(id);
    return id.GetIndexAndSequenceNumber();
}

JoltBodyHandle JoltWorld::createSoftBody(const JoltSoftBodyDesc& desc) {
    if (!impl_->initialized) return kInvalidBody;
    if (desc.vertices.empty() || desc.indices.size() < 3) return kInvalidBody;

    JPH::Ref<JPH::SoftBodySharedSettings> settings = new JPH::SoftBodySharedSettings();

    // Vertices: distribute the total mass evenly (inverse mass per particle).
    const float per_vertex_inv_mass =
        (desc.total_mass > 0.0f)
            ? (float)desc.vertices.size() / desc.total_mass
            : 1.0f;
    settings->mVertices.reserve(desc.vertices.size());
    for (std::size_t vi = 0; vi < desc.vertices.size(); ++vi) {
        const Vec3& v = desc.vertices[vi];
        JPH::SoftBodySharedSettings::Vertex sv;
        sv.mPosition = JPH::Float3(v.x, v.y, v.z);
        sv.mVelocity = JPH::Float3(0.0f, 0.0f, 0.0f);
        // Pinned vertices get infinite mass (invMass = 0) so they stay fixed at
        // their rest world position — the cloth/soft body hangs from them.
        const bool pinned = (vi < desc.vertex_pinned.size()) && desc.vertex_pinned[vi] != 0;
        sv.mInvMass = pinned ? 0.0f : per_vertex_inv_mass;
        settings->mVertices.push_back(sv);
    }

    // Faces from the triangle list (skip degenerate / out-of-range).
    const uint32_t vcount = (uint32_t)desc.vertices.size();
    for (std::size_t t = 0; t + 2 < desc.indices.size(); t += 3) {
        const uint32_t a = desc.indices[t + 0];
        const uint32_t b = desc.indices[t + 1];
        const uint32_t c = desc.indices[t + 2];
        if (a >= vcount || b >= vcount || c >= vcount) continue;
        if (a == b || b == c || a == c) continue;
        settings->AddFace(JPH::SoftBodySharedSettings::Face(a, b, c));
    }
    if (settings->mFaces.empty()) return kInvalidBody;

    // Auto-build edge (and distance-bend) constraints from the faces. A single
    // VertexAttributes is repeated for every vertex (compliance = inverse stiffness).
    JPH::SoftBodySharedSettings::VertexAttributes va(
        /*compliance=*/desc.compliance,
        /*shearCompliance=*/desc.compliance,
        /*bendCompliance=*/desc.compliance);
    settings->CreateConstraints(&va, 1, JPH::SoftBodySharedSettings::EBendType::Distance);

    // [RESOLUTION-INDEPENDENT STIFFNESS] CreateConstraints stamps every edge with the SAME raw
    // compliance, which makes a denser (more subdivided) mesh behave SOFTER: N edges in series have
    // total compliance N*C, so the more you subdivide the same cloth the more it sags — it "feels
    // heavier" even though the MASS is unchanged (per-vertex = total_mass / N, total conserved).
    // A continuum spring has stiffness k = EA/L  =>  compliance ∝ L, so scale each edge's compliance
    // by its rest length (reference 1 unit). Macroscopic stiffness then stays constant across
    // subdivision levels; the compliance/stiffness knob now means "per unit edge length". Bend
    // springs are emitted as edges too (EBendType::Distance), so this covers stretch + bend.
    constexpr float kComplianceRefLen = 1.0f;
    for (auto& e : settings->mEdgeConstraints) {
        e.mCompliance *= (e.mRestLength / kComplianceRefLen);
    }

    settings->Optimize();

    // Vertices are already world-space; create at the origin with identity rotation.
    JPH::SoftBodyCreationSettings cs(settings, JPH::RVec3::sZero(), JPH::Quat::sIdentity(),
                                     Layers::MOVING);
    cs.mNumIterations = (uint32_t)std::max(1, desc.num_iterations);
    cs.mLinearDamping = desc.damping;
    cs.mPressure = desc.pressure;
    cs.mFriction = desc.friction;
    cs.mRestitution = desc.restitution;
    cs.mGravityFactor = desc.gravity_factor;
    cs.mVertexRadius = desc.vertex_radius;
    cs.mFacesDoubleSided = desc.two_sided;
    cs.mUpdatePosition = true;
    cs.mMakeRotationIdentity = false;  // keep our world-space rest pose untouched

    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    JPH::BodyID id = bi.CreateAndAddSoftBody(cs, JPH::EActivation::Activate);
    if (id.IsInvalid()) return kInvalidBody;

    impl_->bodies.push_back(id);
    impl_->soft_settings.push_back(settings);  // keep the shared settings alive
    return id.GetIndexAndSequenceNumber();
}

bool JoltWorld::getBodyWorldBounds(JoltBodyHandle handle, Vec3& minimum, Vec3& maximum) const {
    if (!impl_->initialized || handle == kInvalidBody) {
        return false;
    }
    JPH::BodyLockRead lock(impl_->physics_system->GetBodyLockInterface(), toBodyID(handle));
    if (!lock.Succeeded()) {
        return false;
    }
    const auto& bounds = lock.GetBody().GetWorldSpaceBounds();
    minimum = toRT(bounds.mMin);
    maximum = toRT(bounds.mMax);
    return true;
}

bool JoltWorld::getSoftBodyVertices(JoltBodyHandle handle, std::vector<Vec3>& out) const {
    out.clear();
    if (!impl_->initialized || handle == kInvalidBody) return false;
    JPH::BodyID id = toBodyID(handle);
    JPH::BodyLockRead lock(impl_->physics_system->GetBodyLockInterface(), id);
    if (!lock.Succeeded()) return false;
    const JPH::Body& body = lock.GetBody();
    if (!body.IsSoftBody()) return false;

    const JPH::SoftBodyMotionProperties* mp =
        static_cast<const JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
    const JPH::RMat44 com = body.GetCenterOfMassTransform();
    const auto& verts = mp->GetVertices();
    out.reserve(verts.size());
    for (const auto& v : verts) {
        // mPosition is relative to the body's center of mass.
        out.push_back(toRT(com * v.mPosition));
    }
    return true;
}

bool JoltWorld::getSoftBodyVertexVelocities(JoltBodyHandle handle, std::vector<Vec3>& out) const {
    out.clear();
    if (!impl_->initialized || handle == kInvalidBody) return false;
    JPH::BodyID id = toBodyID(handle);
    JPH::BodyLockRead lock(impl_->physics_system->GetBodyLockInterface(), id);
    if (!lock.Succeeded()) return false;
    const JPH::Body& body = lock.GetBody();
    if (!body.IsSoftBody()) return false;

    const JPH::SoftBodyMotionProperties* mp =
        static_cast<const JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
    const JPH::RMat44 com = body.GetCenterOfMassTransform();
    const auto& verts = mp->GetVertices();
    out.reserve(verts.size());
    for (const auto& v : verts) {
        // mVelocity is stored in the body's COM-local frame; rotate (no translate)
        // into world to match getSoftBodyVertices().
        out.push_back(toRT(com.Multiply3x3(v.mVelocity)));
    }
    return true;
}

void JoltWorld::addSoftBodyVertexVelocities(JoltBodyHandle handle, const std::vector<Vec3>& dv) {
    if (!impl_->initialized || handle == kInvalidBody || dv.empty()) return;
    JPH::BodyID id = toBodyID(handle);
    bool any = false;
    {
        JPH::BodyLockWrite lock(impl_->physics_system->GetBodyLockInterface(), id);
        if (!lock.Succeeded()) return;
        JPH::Body& body = lock.GetBody();
        if (!body.IsSoftBody()) return;
        JPH::SoftBodyMotionProperties* mp =
            static_cast<JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
        const JPH::RMat44 com = body.GetCenterOfMassTransform();
        auto& verts = mp->GetVertices();
        const std::size_t n = std::min(verts.size(), dv.size());
        for (std::size_t i = 0; i < n; ++i) {
            auto& vert = verts[i];
            if (vert.mInvMass <= 0.0f) continue;  // pinned: never push
            // World delta -> COM-local frame (transpose of the rotation).
            vert.mVelocity += com.Multiply3x3Transposed(toJolt(dv[i]));
            any = true;
        }
    }
    // Wake a settled cloth so a force field that starts mid-rest still moves it.
    if (any) impl_->physics_system->GetBodyInterface().ActivateBody(id);
}

void JoltWorld::setSoftBodyVertices(JoltBodyHandle handle, const std::vector<Vec3>& positions,
                                    const std::vector<Vec3>* velocities) {
    if (!impl_->initialized || handle == kInvalidBody || positions.empty()) return;
    JPH::BodyID id = toBodyID(handle);
    {
        JPH::BodyLockWrite lock(impl_->physics_system->GetBodyLockInterface(), id);
        if (!lock.Succeeded()) return;
        JPH::Body& body = lock.GetBody();
        if (!body.IsSoftBody()) return;
        JPH::SoftBodyMotionProperties* mp =
            static_cast<JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
        // Particles are stored relative to the body's center of mass; map the target
        // WORLD positions back into that frame (inverse of getSoftBodyVertices' com*).
        const JPH::RMat44 com = body.GetCenterOfMassTransform();
        const JPH::RMat44 inv_com = com.InversedRotationTranslation();
        auto& verts = mp->GetVertices();
        const std::size_t n = std::min(verts.size(), positions.size());
        const bool have_vel = velocities && velocities->size() >= n;
        for (std::size_t i = 0; i < n; ++i) {
            if (verts[i].mInvMass <= 0.0f) continue;  // pinned: leave on its pin
            const JPH::Vec3 local_pos = JPH::Vec3(inv_com * toJoltR(positions[i]));
            verts[i].mPosition = local_pos;
            // Match previous position so the solver doesn't infer a spurious one-step
            // velocity from the teleport; the explicit velocity below is authoritative.
            verts[i].mPreviousPosition = local_pos;
            verts[i].mVelocity = have_vel
                ? com.Multiply3x3Transposed(toJolt((*velocities)[i]))
                : JPH::Vec3::sZero();
        }
    }
    impl_->physics_system->GetBodyInterface().ActivateBody(id);
}

void JoltWorld::solveSoftBodySelfCollisions(JoltBodyHandle handle, float vertex_radius, int iterations) {
    if (!impl_->initialized || handle == kInvalidBody || vertex_radius <= 0.0f) return;
    JPH::BodyID id = toBodyID(handle);
    JPH::BodyLockWrite lock(impl_->physics_system->GetBodyLockInterface(), id);
    if (!lock.Succeeded()) return;
    JPH::Body& body = lock.GetBody();
    if (!body.IsSoftBody()) return;

    JPH::SoftBodyMotionProperties* mp =
        static_cast<JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
    auto& verts = mp->GetVertices();
    const uint32_t n = (uint32_t)verts.size();
    if (n < 2) return;

    const float min_dist = vertex_radius * 2.0f;
    const float min_dist_sq = min_dist * min_dist;
    const float cell = std::max(min_dist, 1.0e-4f);
    const float inv_cell = 1.0f / cell;
    const int iters = std::clamp(iterations, 1, 16);

    // Exclude vertex pairs that are already tied together by a structural/shear/bend
    // constraint (mesh edges + the diagonal "opposite corner" pairs CreateConstraints
    // derives from each quad). Without this, any vertex_radius bigger than about half
    // the mesh's edge/diagonal spacing makes the self-collision push fight the edge
    // constraint every substep (one pulls the pair together, the other shoves them
    // apart) -> visible jitter/explosion; a smaller radius avoids the fight but then
    // never reaches far enough to catch an actual fold-through. Skipping the pair
    // entirely lets radius be set close to the real vertex spacing safely.
    std::unordered_set<uint64_t> excluded;
    const auto& edges = mp->GetSettings()->mEdgeConstraints;
    excluded.reserve(edges.size() * 2);
    for (const auto& e : edges) {
        const uint32_t a = std::min(e.mVertex[0], e.mVertex[1]);
        const uint32_t b = std::max(e.mVertex[0], e.mVertex[1]);
        excluded.insert(((uint64_t)a << 32) | b);
    }

    auto cellCoord = [&](const JPH::Vec3& p, int32_t& cx, int32_t& cy, int32_t& cz) {
        cx = (int32_t)std::floor(p.GetX() * inv_cell);
        cy = (int32_t)std::floor(p.GetY() * inv_cell);
        cz = (int32_t)std::floor(p.GetZ() * inv_cell);
    };
    auto cellHash = [](int32_t cx, int32_t cy, int32_t cz) -> uint64_t {
        return (uint64_t)(uint32_t)cx * 73856093u ^ (uint64_t)(uint32_t)cy * 19349663u ^
               (uint64_t)(uint32_t)cz * 83492791u;
    };

    std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
    grid.reserve((std::size_t)n * 2);

    for (int iter = 0; iter < iters; ++iter) {
        grid.clear();
        for (uint32_t i = 0; i < n; ++i) {
            int32_t cx, cy, cz;
            cellCoord(verts[i].mPosition, cx, cy, cz);
            grid[cellHash(cx, cy, cz)].push_back(i);
        }

        for (uint32_t i = 0; i < n; ++i) {
            auto& vi = verts[i];
            int32_t cx, cy, cz;
            cellCoord(vi.mPosition, cx, cy, cz);

            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const auto git = grid.find(cellHash(cx + dx, cy + dy, cz + dz));
                        if (git == grid.end()) continue;
                        for (uint32_t j : git->second) {
                            if (j <= i) continue;
                            if (excluded.count(((uint64_t)i << 32) | j)) continue;
                            auto& vj = verts[j];

                            const JPH::Vec3 delta = vj.mPosition - vi.mPosition;
                            const float dist_sq = delta.LengthSq();
                            if (dist_sq >= min_dist_sq || dist_sq < 1.0e-12f) continue;

                            const float inv_i = vi.mInvMass;
                            const float inv_j = vj.mInvMass;
                            const float weight_sum = inv_i + inv_j;
                            if (weight_sum <= 1.0e-8f) continue;  // both pinned: nothing to push

                            const float dist = std::sqrt(dist_sq);
                            const JPH::Vec3 normal = delta / std::max(dist, 1.0e-6f);
                            const float wi = inv_i / weight_sum;
                            const float wj = inv_j / weight_sum;

                            const JPH::Vec3 push = normal * (min_dist - dist);
                            vi.mPosition -= push * wi;
                            vj.mPosition += push * wj;

                            // Kill approaching relative normal velocity so pushed-apart
                            // layers don't immediately re-interpenetrate next substep.
                            const JPH::Vec3 rel_v = vj.mVelocity - vi.mVelocity;
                            const float vn = rel_v.Dot(normal);
                            if (vn < 0.0f) {
                                const JPH::Vec3 impulse = normal * (-vn);
                                vi.mVelocity -= impulse * wi;
                                vj.mVelocity += impulse * wj;
                            }
                        }
                    }
                }
            }
        }
    }
}

void JoltWorld::removeBody(JoltBodyHandle handle) {
    if (!impl_->initialized || handle == kInvalidBody) return;
    JPH::BodyID id = toBodyID(handle);
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    bi.RemoveBody(id);
    bi.DestroyBody(id);
    impl_->bodies.erase(std::remove(impl_->bodies.begin(), impl_->bodies.end(), id),
                        impl_->bodies.end());
}

void JoltWorld::clearBodies() {
    if (!impl_->initialized) return;
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    for (JPH::BodyID id : impl_->bodies) {
        bi.RemoveBody(id);
        bi.DestroyBody(id);
    }
    impl_->bodies.clear();
    impl_->soft_settings.clear();  // release shared settings once no body references them
}

std::size_t JoltWorld::bodyCount() const { return impl_->bodies.size(); }

void JoltWorld::update(float dt, int collision_steps) {
    if (!impl_->initialized || dt <= 0.0f) return;
    impl_->physics_system->Update(dt, std::max(1, collision_steps),
                                  impl_->temp_allocator.get(), impl_->job_system.get());
}

void JoltWorld::optimizeBroadPhase() {
    if (!impl_->initialized) return;
    impl_->physics_system->OptimizeBroadPhase();
}

void JoltWorld::setGravity(const Vec3& g) {
    if (!impl_->initialized) return;
    impl_->physics_system->SetGravity(toJolt(g));
}

Matrix4x4 JoltWorld::getBodyTransform(JoltBodyHandle handle) const {
    if (!impl_->initialized || handle == kInvalidBody) return Matrix4x4::identity();
    JPH::BodyID id = toBodyID(handle);
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    JPH::RVec3 pos = bi.GetPosition(id);
    JPH::Quat rot = bi.GetRotation(id);
    return composeRT(pos, rot);
}

void JoltWorld::setBodyTransform(JoltBodyHandle handle, const Matrix4x4& transform) {
    if (!impl_->initialized || handle == kInvalidBody) return;
    JPH::RVec3 pos;
    JPH::Quat rot;
    decomposeToJolt(transform, pos, rot);
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    bi.SetPositionAndRotation(toBodyID(handle), pos, rot, JPH::EActivation::Activate);
}

Vec3 JoltWorld::getBodyPosition(JoltBodyHandle handle) const {
    if (!impl_->initialized || handle == kInvalidBody) return Vec3(0.0f);
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    return toRT(bi.GetPosition(toBodyID(handle)));
}

Vec3 JoltWorld::getBodyLinearVelocity(JoltBodyHandle handle) const {
    if (!impl_->initialized || handle == kInvalidBody) return Vec3(0.0f);
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    return toRT(bi.GetLinearVelocity(toBodyID(handle)));
}

void JoltWorld::setBodyLinearVelocity(JoltBodyHandle handle, const Vec3& v) {
    if (!impl_->initialized || handle == kInvalidBody) return;
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    bi.SetLinearVelocity(toBodyID(handle), toJolt(v));
}

Vec3 JoltWorld::getBodyAngularVelocity(JoltBodyHandle handle) const {
    if (!impl_->initialized || handle == kInvalidBody) return Vec3(0.0f);
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    return toRT(bi.GetAngularVelocity(toBodyID(handle)));
}

void JoltWorld::setBodyAngularVelocity(JoltBodyHandle handle, const Vec3& w) {
    if (!impl_->initialized || handle == kInvalidBody) return;
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    bi.SetAngularVelocity(toBodyID(handle), toJolt(w));
}

Vec3 JoltWorld::getBodyCenterOfMass(JoltBodyHandle handle) const {
    if (!impl_->initialized || handle == kInvalidBody) return Vec3(0.0f);
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    return toRT(bi.GetCenterOfMassPosition(toBodyID(handle)));
}

Vec3 JoltWorld::getBodyPointVelocity(JoltBodyHandle handle, const Vec3& world_point) const {
    if (!impl_->initialized || handle == kInvalidBody) return Vec3(0.0f);
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    return toRT(bi.GetPointVelocity(toBodyID(handle), toJoltR(world_point)));
}

bool JoltWorld::isBodyActive(JoltBodyHandle handle) const {
    if (!impl_->initialized || handle == kInvalidBody) return false;
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    return bi.IsActive(toBodyID(handle));
}

void JoltWorld::activateBody(JoltBodyHandle handle) {
    if (!impl_->initialized || handle == kInvalidBody) return;
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    bi.ActivateBody(toBodyID(handle));
}

void JoltWorld::addForce(JoltBodyHandle handle, const Vec3& force, bool wake) {
    if (!impl_->initialized || handle == kInvalidBody) return;
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    bi.AddForce(toBodyID(handle), toJolt(force),
                wake ? JPH::EActivation::Activate : JPH::EActivation::DontActivate);
}

void JoltWorld::addForceAtPoint(JoltBodyHandle handle, const Vec3& force,
                                const Vec3& world_point, bool wake) {
    if (!impl_->initialized || handle == kInvalidBody) return;
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    bi.AddForce(toBodyID(handle), toJolt(force), toJoltR(world_point),
                wake ? JPH::EActivation::Activate : JPH::EActivation::DontActivate);
}

void JoltWorld::addTorque(JoltBodyHandle handle, const Vec3& torque, bool wake) {
    if (!impl_->initialized || handle == kInvalidBody) return;
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    bi.AddTorque(toBodyID(handle), toJolt(torque),
                 wake ? JPH::EActivation::Activate : JPH::EActivation::DontActivate);
}

void JoltWorld::setContactCaptureEnabled(bool enabled) {
    impl_->contact_listener.setEnabled(enabled);
    if (!enabled) impl_->contact_listener.clear();
}

bool JoltWorld::contactCaptureEnabled() const {
    return impl_->contact_listener.enabled();
}

void JoltWorld::drainContactEvents(std::vector<ContactEvent>& out) {
    impl_->contact_listener.drain(out);
}

bool JoltWorld::raycast(const Vec3& origin, const Vec3& direction, float max_distance,
                        RaycastHit& out) const {
    if (!impl_->initialized || !std::isfinite(max_distance) || max_distance <= 0.0f) {
        return false;
    }
    const float length = direction.length();
    if (!std::isfinite(length) || length <= 1.0e-6f) {
        return false;
    }
    const JPH::RRayCast ray(toJoltR(origin), toJolt(direction * (max_distance / length)));
    JPH::RayCastResult hit;
    const IgnoreSensorObjectLayerFilter ignore_sensors;
    if (!impl_->physics_system->GetNarrowPhaseQuery().CastRay(
            ray, hit, JPH::BroadPhaseLayerFilter(), ignore_sensors)) {
        return false;
    }
    out.body = hit.mBodyID.GetIndexAndSequenceNumber();
    out.distance = hit.mFraction * max_distance;
    const JPH::RVec3 hit_position = ray.GetPointOnRay(hit.mFraction);
    out.point = toRT(hit_position);
    out.normal = Vec3(0.0f);
    JPH::BodyLockRead lock(impl_->physics_system->GetBodyLockInterface(), hit.mBodyID);
    if (lock.Succeeded()) {
        out.normal = toRT(lock.GetBody().GetWorldSpaceSurfaceNormal(
            hit.mSubShapeID2, hit_position));
    }
    return true;
}

namespace {
bool castClosest(const JPH::NarrowPhaseQuery& query, const JPH::Shape& shape,
                 const JPH::Quat& orientation, const Vec3& origin, const Vec3& direction,
                 float max_distance, RaycastHit& out) {
    if (!std::isfinite(max_distance) || max_distance <= 0.0f ||
        !std::isfinite(origin.length_squared())) {
        return false;
    }
    const float length = direction.length();
    if (!std::isfinite(length) || length <= 1.0e-6f) {
        return false;
    }
    const JPH::RShapeCast cast(
        &shape, JPH::Vec3::sReplicate(1.0f),
        JPH::RMat44::sRotationTranslation(orientation, toJoltR(origin)),
        toJolt(direction * (max_distance / length)));
    JPH::ShapeCastSettings cast_settings;
    JPH::ClosestHitCollisionCollector<JPH::CastShapeCollector> collector;
    const IgnoreSensorObjectLayerFilter ignore_sensors;
    query.CastShape(cast, cast_settings, toJoltR(origin), collector,
                    JPH::BroadPhaseLayerFilter(), ignore_sensors);
    if (!collector.HadHit()) {
        return false;
    }
    const JPH::ShapeCastResult& hit = collector.mHit;
    out.body = hit.mBodyID2.GetIndexAndSequenceNumber();
    out.distance = std::clamp(hit.mFraction * max_distance, 0.0f, max_distance);
    out.point = origin + direction * (out.distance / length);
    const Vec3 axis = toRT(hit.mPenetrationAxis);
    out.normal = axis.length_squared() > 1.0e-8f ? axis.normalize() * -1.0f : Vec3(0.0f);
    return true;
}
} // namespace

bool JoltWorld::sphereCast(const Vec3& origin, float radius, const Vec3& direction,
                           float max_distance, RaycastHit& out) const {
    if (!impl_->initialized || !std::isfinite(radius) || radius <= 0.0f) {
        return false;
    }
    JPH::SphereShape shape(radius);
    shape.SetEmbedded();
    return castClosest(impl_->physics_system->GetNarrowPhaseQuery(), shape,
                       JPH::Quat::sIdentity(), origin, direction, max_distance, out);
}

bool JoltWorld::capsuleCast(const Vec3& center, const Vec3& up, float radius, float height,
                            const Vec3& direction, float max_distance, RaycastHit& out) const {
    if (!impl_->initialized || !std::isfinite(radius) || radius <= 0.0f ||
        !std::isfinite(height) || height < 2.0f * radius ||
        !std::isfinite(up.length_squared()) || up.length_squared() < 1.0e-8f) {
        return false;
    }
    const float half_cylinder = 0.5f * height - radius;
    if (half_cylinder < 1.0e-5f) {
        return sphereCast(center, radius, direction, max_distance, out);
    }
    JPH::CapsuleShape shape(half_cylinder, radius);
    shape.SetEmbedded();
    const auto orientation = JPH::Quat::sFromTo(JPH::Vec3::sAxisY(), toJolt(up.normalize()));
    return castClosest(impl_->physics_system->GetNarrowPhaseQuery(), shape,
                       orientation, center, direction, max_distance, out);
}

} // namespace JoltIntegration
} // namespace RayTrophiSim
