#include "JoltWorld.h"
#include "PerfProfile.h"

#include <cfloat>
#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyFilter.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/TransformedShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Constraints/FixedConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/SliderConstraint.h>
#include <Jolt/Physics/Constraints/DistanceConstraint.h>
#include <Jolt/Physics/Body/BodyLockMulti.h>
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
static constexpr JPH::ObjectLayer SMALL_DEBRIS = 3;
static constexpr JPH::ObjectLayer NUM_LAYERS = 4;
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
        // Debris still participates in rigid contacts and sensors.
        if (a == Layers::SMALL_DEBRIS) {
            a = Layers::MOVING;
        }
        if (b == Layers::SMALL_DEBRIS) {
            b = Layers::MOVING;
        }
        if (a == Layers::NON_MOVING) return b == Layers::MOVING;
        if (a == Layers::SENSOR) return b == Layers::MOVING;
        if (b == Layers::SENSOR) return a == Layers::MOVING;
        return true;
    }
};

class IgnoreSensorObjectLayerFilter final : public JPH::ObjectLayerFilter {
public:
    explicit IgnoreSensorObjectLayerFilter(bool character = false) : character_(character) {}

    bool ShouldCollide(JPH::ObjectLayer layer) const override {
        return layer != Layers::SENSOR && (!character_ || layer != Layers::SMALL_DEBRIS);
    }

private:
    bool character_;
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

    void setSensorEnabled(bool e) {
        sensor_enabled_.store(e, std::memory_order_relaxed);
        if (!e) forgetAllSensorPairs();
    }
    void drainSensor(std::vector<SensorEvent>& out) {
        std::lock_guard<std::mutex> lk(sensor_mutex_);
        out.swap(sensor_events_);
        sensor_events_.clear();
    }
    // Drop every tracked pair touching `handle` without emitting an exit event.
    void forgetBody(JoltBodyHandle handle) {
        std::lock_guard<std::mutex> lk(sensor_mutex_);
        for (auto it = sensor_pairs_.begin(); it != sensor_pairs_.end();) {
            if (it->second.sensor == handle || it->second.other == handle) it = sensor_pairs_.erase(it);
            else ++it;
        }
    }
    void forgetAllSensorPairs() {
        std::lock_guard<std::mutex> lk(sensor_mutex_);
        sensor_pairs_.clear();
        sensor_events_.clear();
    }

    void OnContactAdded(const JPH::Body& b1, const JPH::Body& b2,
                        const JPH::ContactManifold& m, JPH::ContactSettings&) override {
        if (sensor_enabled_.load(std::memory_order_relaxed) && (b1.IsSensor() || b2.IsSensor())) {
            const bool first_is_sensor = b1.IsSensor();
            const JoltBodyHandle h1 = b1.GetID().GetIndexAndSequenceNumber();
            const JoltBodyHandle h2 = b2.GetID().GetIndexAndSequenceNumber();
            const uint64_t key = pairKey(h1, h2);
            std::lock_guard<std::mutex> lk(sensor_mutex_);
            PairState& st = sensor_pairs_[key];
            if (st.count++ == 0) {
                st.sensor = first_is_sensor ? h1 : h2;
                st.other = first_is_sensor ? h2 : h1;
                if (sensor_events_.size() < 8192) sensor_events_.push_back({ st.sensor, st.other, true });
            }
        }
        capture(b1, b2, m, /*is_new=*/true);
    }
    void OnContactRemoved(const JPH::SubShapeIDPair& pair) override {
        if (!sensor_enabled_.load(std::memory_order_relaxed)) return;
        const uint64_t key = pairKey(pair.GetBody1ID().GetIndexAndSequenceNumber(),
                                     pair.GetBody2ID().GetIndexAndSequenceNumber());
        std::lock_guard<std::mutex> lk(sensor_mutex_);
        auto it = sensor_pairs_.find(key);
        if (it == sensor_pairs_.end()) return;   // not a sensor pair (or already forgotten)
        if (--it->second.count <= 0) {
            if (sensor_events_.size() < 8192)
                sensor_events_.push_back({ it->second.sensor, it->second.other, false });
            sensor_pairs_.erase(it);
        }
    }
    // Jointed bodies do not collide with each other (Unity's Joint.enableCollision
    // default): a hinge pivot sits on the shared edge, so contact would fight the
    // motor and the limits. Called from the physics job threads.
    JPH::ValidateResult OnContactValidate(const JPH::Body& b1, const JPH::Body& b2,
                                          JPH::RVec3Arg, const JPH::CollideShapeResult&) override {
        if (!has_joint_pairs_.load(std::memory_order_acquire))
            return JPH::ValidateResult::AcceptAllContactsForThisBodyPair;
        const uint64_t key = pairKey(b1.GetID().GetIndexAndSequenceNumber(),
                                     b2.GetID().GetIndexAndSequenceNumber());
        std::lock_guard<std::mutex> lk(joint_mutex_);
        return joint_pairs_.count(key) ? JPH::ValidateResult::RejectAllContactsForThisBodyPair
                                       : JPH::ValidateResult::AcceptAllContactsForThisBodyPair;
    }
    void addJointPair(JoltBodyHandle a, JoltBodyHandle b) {
        if (a == kInvalidBody || b == kInvalidBody) return;   // joint to the world: nothing to filter
        std::lock_guard<std::mutex> lk(joint_mutex_);
        ++joint_pairs_[pairKey(a, b)];
        has_joint_pairs_.store(true, std::memory_order_release);
    }
    void removeJointPair(JoltBodyHandle a, JoltBodyHandle b) {
        if (a == kInvalidBody || b == kInvalidBody) return;
        std::lock_guard<std::mutex> lk(joint_mutex_);
        auto it = joint_pairs_.find(pairKey(a, b));
        if (it != joint_pairs_.end() && --it->second <= 0) joint_pairs_.erase(it);
        has_joint_pairs_.store(!joint_pairs_.empty(), std::memory_order_release);
    }
    void clearJointPairs() {
        std::lock_guard<std::mutex> lk(joint_mutex_);
        joint_pairs_.clear();
        has_joint_pairs_.store(false, std::memory_order_release);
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

    struct PairState { JoltBodyHandle sensor = kInvalidBody; JoltBodyHandle other = kInvalidBody; int count = 0; };
    static uint64_t pairKey(JoltBodyHandle a, JoltBodyHandle b) {
        if (a > b) std::swap(a, b);
        return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    }

    static constexpr float kMinClosingSpeed = 0.25f;  // m/s; ignore resting jitter
    static constexpr std::size_t kMaxEvents = 8192;   // hard cap (busy scenes)

    std::atomic<bool> enabled_{ false };
    std::mutex mutex_;
    std::vector<ContactEvent> events_;

    std::atomic<bool> sensor_enabled_{ false };
    std::mutex sensor_mutex_;
    std::unordered_map<uint64_t, PairState> sensor_pairs_;
    std::vector<SensorEvent> sensor_events_;

    std::atomic<bool> has_joint_pairs_{ false };
    std::mutex joint_mutex_;
    std::unordered_map<uint64_t, int> joint_pairs_;   // jointed body pair -> joint count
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
        TraceImpl("Physics version %d.%d.%d",
                  JPH_VERSION_MAJOR, JPH_VERSION_MINOR, JPH_VERSION_PATCH);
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
    std::unordered_set<JoltBodyHandle> suspended_agents;

    struct ConstraintEntry {
        JPH::Ref<JPH::TwoBodyConstraint> constraint;   // null => free slot
        JoltConstraintType type = JoltConstraintType::Hinge;
        JoltBodyHandle body_a = kInvalidBody;
        JoltBodyHandle body_b = kInvalidBody;
        JPH::RVec3 local_a = JPH::RVec3::sZero();      // Distance: anchors in body-local space
        JPH::RVec3 local_b = JPH::RVec3::sZero();      // (world space when body_b is the world)
    };
    std::vector<ConstraintEntry> constraints;
    std::vector<uint32_t> free_constraints;
    std::size_t live_constraints = 0;

    void removeConstraintSlot(uint32_t idx) {
        if (idx >= constraints.size() || !constraints[idx].constraint) return;
        physics_system->RemoveConstraint(constraints[idx].constraint.GetPtr());
        contact_listener.removeJointPair(constraints[idx].body_a, constraints[idx].body_b);
        constraints[idx] = ConstraintEntry{};
        free_constraints.push_back(idx);
        --live_constraints;
    }
    void removeConstraintsOfBody(JoltBodyHandle h) {
        for (uint32_t i = 0; i < constraints.size(); ++i) {
            if (constraints[i].constraint && (constraints[i].body_a == h || constraints[i].body_b == h))
                removeConstraintSlot(i);
        }
    }
    // Soft bodies hold a reference to their shared settings; keep the refs alive for
    // the world's lifetime so the simulating bodies never dangle.
    std::vector<JPH::Ref<JPH::SoftBodySharedSettings>> soft_settings;

    // Kinematic characters (null => free slot). Destroyed before the physics system.
    std::vector<JPH::Ref<JPH::CharacterVirtual>> characters;
    std::vector<uint32_t> free_characters;
    JPH::CharacterVirtual* character(JoltCharacterHandle h) const {
        return h < characters.size() ? characters[h].GetPtr() : nullptr;
    }
    void clearCharacters() {
        characters.clear();
        free_characters.clear();
    }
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

    clearBodies();   // also clears constraints and characters
    impl_->clearCharacters();
    impl_->physics_system.reset();   // destroy before releasing Factory
    impl_->job_system.reset();
    impl_->temp_allocator.reset();
    impl_->initialized = false;

    releaseJoltRegistered();
}

bool JoltWorld::isInitialized() const { return impl_->initialized; }

JoltBodyHandle JoltWorld::createBody(const JoltBodyDesc& desc, bool small_debris) {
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
    const auto moving_layer = small_debris ? Layers::SMALL_DEBRIS : Layers::MOVING;
    const JPH::ObjectLayer layer = desc.is_sensor
        ? Layers::SENSOR
        : ((!force_static && (is_dynamic || is_kinematic)) ? moving_layer : Layers::NON_MOVING);

    JPH::BodyCreationSettings settings(shape, pos, rot, motion, layer);
    settings.mIsSensor = desc.is_sensor;
    if (desc.is_sensor && !force_static) {
        // Let sensors also report static/kinematic bodies (Jolt skips them by default).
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

namespace {
class ColliderTriangleCollector final : public JPH::TransformedShapeCollector {
public:
    ColliderTriangleCollector(const JPH::AABox& bounds, std::size_t limit,
                              JoltColliderGeometry& output)
        : bounds_(bounds), limit_(limit), output_(output) {}

    void AddHit(const JPH::TransformedShape& leaf) override {
        JPH::Shape::GetTrianglesContext context;
        leaf.GetTrianglesStart(context, bounds_, leaf.mShapePositionCOM);
        constexpr int batchSize = JPH::Shape::cGetTrianglesMinTrianglesRequested;
        std::array<JPH::Float3, batchSize * 3> vertices;
        for (;;) {
            const int count = leaf.GetTrianglesNext(context, batchSize, vertices.data());
            if (count == 0) {
                return;
            }
            for (int triangle = 0; triangle < count; ++triangle) {
                if (output_.triangles.size() == limit_) {
                    output_.truncated = true;
                    ForceEarlyOut();
                    return;
                }
                JoltColliderGeometry::Triangle points;
                for (std::size_t corner = 0; corner < points.size(); ++corner) {
                    const auto& point = vertices[3 * triangle + corner];
                    const JPH::Vec3 relative(point.x, point.y, point.z);
                    points[corner] = toRT(leaf.mShapePositionCOM + JPH::RVec3(relative));
                }
                output_.triangles.push_back(points);
            }
        }
    }

private:
    const JPH::AABox& bounds_;
    std::size_t limit_;
    JoltColliderGeometry& output_;
};
}

bool JoltWorld::getBodyColliderGeometry(JoltBodyHandle handle, std::size_t maxTriangles,
                                       JoltColliderGeometry& output) const {
    output.triangles.clear();
    output.shape = {};
    output.truncated = false;
    if (!impl_->initialized || handle == kInvalidBody) {
        return false;
    }
    JPH::BodyLockRead lock(impl_->physics_system->GetBodyLockInterface(), toBodyID(handle));
    if (!lock.SucceededAndIsInBroadPhase() || lock.GetBody().IsSoftBody()) {
        return false;
    }

    const JPH::Body& body = lock.GetBody();
    const auto shape = body.GetTransformedShape();
    const auto type = static_cast<std::size_t>(shape.mShape->GetSubType());
    output.shape = JPH::sSubShapeTypeNames[type];
    // Compound and decorated shapes must resolve to transformed leaves before
    // calling GetTrianglesStart. Jolt performs both steps in shipped builds.
    const auto& bounds = body.GetWorldSpaceBounds();
    ColliderTriangleCollector collector(bounds, maxTriangles, output);
    shape.CollectTransformedShapes(bounds, collector);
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

void JoltWorld::syncSuspendedAgents(const std::vector<JoltBodyHandle>& handles) {
    if (!impl_->initialized) {
        return;
    }
    auto& suspended = impl_->suspended_agents;
    auto& bi = impl_->physics_system->GetBodyInterface();
    for (auto it = suspended.begin(); it != suspended.end();) {
        if (std::find(handles.begin(), handles.end(), *it) != handles.end()) {
            ++it;
            continue;
        }
        bi.AddBody(toBodyID(*it), JPH::EActivation::DontActivate);
        it = suspended.erase(it);
    }
    for (const auto handle : handles) {
        if (handle != kInvalidBody && bi.IsAdded(toBodyID(handle))) {
            impl_->contact_listener.forgetBody(handle);
            bi.RemoveBody(toBodyID(handle));
            suspended.insert(handle);
        }
    }
}

void JoltWorld::removeBody(JoltBodyHandle handle) {
    if (!impl_->initialized || handle == kInvalidBody) return;
    JPH::BodyID id = toBodyID(handle);
    impl_->removeConstraintsOfBody(handle);   // before the body dies (constraints hold raw Body*)
    impl_->contact_listener.forgetBody(handle);
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    impl_->suspended_agents.erase(handle);
    if (bi.IsAdded(id)) {
        bi.RemoveBody(id);
    }
    bi.DestroyBody(id);
    impl_->bodies.erase(std::remove(impl_->bodies.begin(), impl_->bodies.end(), id),
                        impl_->bodies.end());
}

void JoltWorld::clearBodies() {
    if (!impl_->initialized) return;
    impl_->clearCharacters();
    clearConstraints();
    impl_->contact_listener.forgetAllSensorPairs();
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    for (JPH::BodyID id : impl_->bodies) {
        if (bi.IsAdded(id)) {
            bi.RemoveBody(id);
        }
        bi.DestroyBody(id);
    }
    impl_->suspended_agents.clear();
    impl_->bodies.clear();
    impl_->soft_settings.clear();  // release shared settings once no body references them
}

std::size_t JoltWorld::bodyCount() const { return impl_->bodies.size(); }

void JoltWorld::update(float dt, int collision_steps) {
    if (!impl_->initialized || dt <= 0.0f) return;
    RTPERF_FRAME_SCOPE("sim.jolt.solve");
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
    const auto id = toBodyID(handle);
    bi.SetPositionAndRotation(id, pos, rot, bi.IsAdded(id)
        ? JPH::EActivation::Activate : JPH::EActivation::DontActivate);
}

void JoltWorld::moveKinematic(JoltBodyHandle handle, const Matrix4x4& transform, float dt) {
    if (!impl_->initialized || handle == kInvalidBody || !(dt > 0.0f)) return;
    JPH::RVec3 pos;
    JPH::Quat rot;
    decomposeToJolt(transform, pos, rot);
    JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    const JPH::BodyID id = toBodyID(handle);
    if (!bi.IsAdded(id) || bi.GetMotionType(id) != JPH::EMotionType::Kinematic) return;
    bi.MoveKinematic(id, pos, rot, dt);
}

JoltMotionType JoltWorld::getBodyMotionType(JoltBodyHandle handle) const {
    if (!impl_->initialized || handle == kInvalidBody) return JoltMotionType::Static;
    const JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
    const JPH::BodyID id = toBodyID(handle);
    if (!bi.IsAdded(id)) return JoltMotionType::Static;
    switch (bi.GetMotionType(id)) {
        case JPH::EMotionType::Dynamic: return JoltMotionType::Dynamic;
        case JPH::EMotionType::Kinematic: return JoltMotionType::Kinematic;
        default: return JoltMotionType::Static;
    }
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

void JoltWorld::addImpulse(JoltBodyHandle handle, const Vec3& impulse) {
    if (!impl_->initialized || handle == kInvalidBody) return;
    impl_->physics_system->GetBodyInterface().AddImpulse(toBodyID(handle), toJolt(impulse));
}

void JoltWorld::addImpulseAtPoint(JoltBodyHandle handle, const Vec3& impulse,
                                  const Vec3& world_point) {
    if (!impl_->initialized || handle == kInvalidBody) return;
    impl_->physics_system->GetBodyInterface().AddImpulse(toBodyID(handle), toJolt(impulse),
                                                         toJoltR(world_point));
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

void JoltWorld::setSensorEventsEnabled(bool enabled) { impl_->contact_listener.setSensorEnabled(enabled); }
void JoltWorld::drainSensorEvents(std::vector<SensorEvent>& out) { impl_->contact_listener.drainSensor(out); }

JoltConstraintHandle JoltWorld::createConstraint(const JoltConstraintDesc& d) {
    if (!impl_->initialized || d.body_a == kInvalidBody) return kInvalidConstraint;
    if (d.body_b == d.body_a) return kInvalidConstraint;

    JPH::Vec3 axis = toJolt(d.axis);
    if (axis.LengthSq() < 1.0e-10f) axis = JPH::Vec3::sAxisY();
    axis = axis.Normalized();
    const JPH::Vec3 normal = axis.GetNormalizedPerpendicular();
    const JPH::RVec3 pa = toJoltR(d.anchor);

    JPH::Ref<JPH::TwoBodyConstraintSettings> settings;
    switch (d.type) {
        case JoltConstraintType::Fixed: {
            auto* s = new JPH::FixedConstraintSettings();
            s->mSpace = JPH::EConstraintSpace::WorldSpace;
            s->mAutoDetectPoint = true;
            settings = s;
            break;
        }
        case JoltConstraintType::Hinge: {
            auto* s = new JPH::HingeConstraintSettings();
            s->mSpace = JPH::EConstraintSpace::WorldSpace;
            s->mPoint1 = s->mPoint2 = pa;
            s->mHingeAxis1 = s->mHingeAxis2 = axis;
            s->mNormalAxis1 = s->mNormalAxis2 = normal;
            if (d.limits_enabled) {
                s->mLimitsMin = std::clamp(d.limit_min, -JPH::JPH_PI, 0.0f);
                s->mLimitsMax = std::clamp(d.limit_max, 0.0f, JPH::JPH_PI);
            }
            s->mMotorSettings.SetTorqueLimit(std::max(d.motor_max_force, 0.0f));
            settings = s;
            break;
        }
        case JoltConstraintType::Slider: {
            auto* s = new JPH::SliderConstraintSettings();
            s->mSpace = JPH::EConstraintSpace::WorldSpace;
            s->mAutoDetectPoint = false;
            s->mPoint1 = s->mPoint2 = pa;
            s->mSliderAxis1 = s->mSliderAxis2 = axis;
            s->mNormalAxis1 = s->mNormalAxis2 = normal;
            if (d.limits_enabled) {
                s->mLimitsMin = std::min(d.limit_min, 0.0f);
                s->mLimitsMax = std::max(d.limit_max, 0.0f);
            }
            s->mMotorSettings.SetForceLimit(std::max(d.motor_max_force, 0.0f));
            settings = s;
            break;
        }
        case JoltConstraintType::Distance: {
            auto* s = new JPH::DistanceConstraintSettings();
            s->mSpace = JPH::EConstraintSpace::WorldSpace;
            s->mPoint1 = pa;
            s->mPoint2 = toJoltR(d.anchor_b);
            s->mMinDistance = d.min_distance;
            s->mMaxDistance = d.max_distance;
            if (s->mMinDistance >= 0.0f && s->mMaxDistance >= 0.0f && s->mMinDistance > s->mMaxDistance)
                std::swap(s->mMinDistance, s->mMaxDistance);
            settings = s;
            break;
        }
        default:
            return kInvalidConstraint;
    }

    JPH::Ref<JPH::TwoBodyConstraint> created;
    {
        const bool to_world = (d.body_b == kInvalidBody);
        JPH::BodyID ids[2] = { toBodyID(d.body_a), toBodyID(to_world ? d.body_a : d.body_b) };
        JPH::BodyLockMultiWrite lock(impl_->physics_system->GetBodyLockInterface(), ids, to_world ? 1 : 2);
        JPH::Body* a = lock.GetBody(0);
        if (!a) return kInvalidConstraint;
        JPH::Body* b = to_world ? &JPH::Body::sFixedToWorld : lock.GetBody(1);
        if (!b) return kInvalidConstraint;
        created = settings->Create(*a, *b);
    }
    if (!created) return kInvalidConstraint;
    impl_->physics_system->AddConstraint(created.GetPtr());
    impl_->contact_listener.addJointPair(d.body_a, d.body_b);

    JoltWorld::Impl::ConstraintEntry e;
    e.constraint = created;
    e.type = d.type;
    e.body_a = d.body_a;
    e.body_b = d.body_b;
    if (d.type == JoltConstraintType::Distance) {
        JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
        e.local_a = bi.GetWorldTransform(toBodyID(d.body_a)).InversedRotationTranslation() * toJoltR(d.anchor);
        e.local_b = (d.body_b == kInvalidBody)
            ? toJoltR(d.anchor_b)
            : bi.GetWorldTransform(toBodyID(d.body_b)).InversedRotationTranslation() * toJoltR(d.anchor_b);
    }
    uint32_t idx;
    if (!impl_->free_constraints.empty()) {
        idx = impl_->free_constraints.back();
        impl_->free_constraints.pop_back();
        impl_->constraints[idx] = std::move(e);
    } else {
        idx = static_cast<uint32_t>(impl_->constraints.size());
        impl_->constraints.push_back(std::move(e));
    }
    ++impl_->live_constraints;
    return idx;
}

void JoltWorld::removeConstraint(JoltConstraintHandle handle) {
    if (!impl_->initialized) return;
    impl_->removeConstraintSlot(handle);
}

void JoltWorld::clearConstraints() {
    if (!impl_->initialized) return;
    for (uint32_t i = 0; i < impl_->constraints.size(); ++i) impl_->removeConstraintSlot(i);
    impl_->constraints.clear();
    impl_->free_constraints.clear();
    impl_->live_constraints = 0;
    impl_->contact_listener.clearJointPairs();
}

std::size_t JoltWorld::constraintCount() const { return impl_->live_constraints; }

bool JoltWorld::setConstraintMotor(JoltConstraintHandle handle, JoltMotorMode mode, float target) {
    if (!impl_->initialized || handle >= impl_->constraints.size()) return false;
    auto& e = impl_->constraints[handle];
    if (!e.constraint) return false;
    JPH::EMotorState st = JPH::EMotorState::Off;
    if (mode == JoltMotorMode::Velocity) st = JPH::EMotorState::Velocity;
    else if (mode == JoltMotorMode::Position) st = JPH::EMotorState::Position;

    if (e.type == JoltConstraintType::Hinge) {
        auto* h = static_cast<JPH::HingeConstraint*>(e.constraint.GetPtr());
        if (mode == JoltMotorMode::Velocity) h->SetTargetAngularVelocity(target);
        else if (mode == JoltMotorMode::Position) h->SetTargetAngle(target);
        h->SetMotorState(st);
    } else if (e.type == JoltConstraintType::Slider) {
        auto* sl = static_cast<JPH::SliderConstraint*>(e.constraint.GetPtr());
        if (mode == JoltMotorMode::Velocity) sl->SetTargetVelocity(target);
        else if (mode == JoltMotorMode::Position) sl->SetTargetPosition(target);
        sl->SetMotorState(st);
    } else {
        return false;
    }
    if (mode != JoltMotorMode::Off) {
        JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
        bi.ActivateBody(toBodyID(e.body_a));
        if (e.body_b != kInvalidBody) bi.ActivateBody(toBodyID(e.body_b));
    }
    return true;
}

bool JoltWorld::getConstraintValue(JoltConstraintHandle handle, float& out) const {
    if (!impl_->initialized || handle >= impl_->constraints.size()) return false;
    const auto& e = impl_->constraints[handle];
    if (!e.constraint) return false;
    switch (e.type) {
        case JoltConstraintType::Hinge:
            out = static_cast<const JPH::HingeConstraint*>(e.constraint.GetPtr())->GetCurrentAngle();
            return true;
        case JoltConstraintType::Slider:
            out = static_cast<const JPH::SliderConstraint*>(e.constraint.GetPtr())->GetCurrentPosition();
            return true;
        case JoltConstraintType::Distance: {
            JPH::BodyInterface& bi = impl_->physics_system->GetBodyInterface();
            const JPH::RVec3 pa = bi.GetWorldTransform(toBodyID(e.body_a)) * e.local_a;
            const JPH::RVec3 pb = (e.body_b == kInvalidBody)
                ? e.local_b
                : bi.GetWorldTransform(toBodyID(e.body_b)) * e.local_b;
            out = static_cast<float>((pa - pb).Length());
            return true;
        }
        default:
            out = 0.0f;
            return true;
    }
}

std::size_t JoltWorld::overlapSphere(const Vec3& center, float radius,
                                     std::vector<JoltBodyHandle>& out, bool include_sensors) const {
    out.clear();
    if (!impl_->initialized || !std::isfinite(radius) || radius <= 0.0f ||
        !std::isfinite(center.length_squared())) {
        return 0;
    }
    JPH::SphereShape shape(radius);
    shape.SetEmbedded();
    JPH::CollideShapeSettings cs;
    JPH::AllHitCollisionCollector<JPH::CollideShapeCollector> collector;
    const IgnoreSensorObjectLayerFilter ignore_sensors;
    const JPH::ObjectLayerFilter all_layers;
    const JPH::ObjectLayerFilter& layer_filter = include_sensors
        ? static_cast<const JPH::ObjectLayerFilter&>(all_layers)
        : static_cast<const JPH::ObjectLayerFilter&>(ignore_sensors);
    impl_->physics_system->GetNarrowPhaseQuery().CollideShape(
        &shape, JPH::Vec3::sReplicate(1.0f), JPH::RMat44::sTranslation(toJoltR(center)), cs,
        toJoltR(center), collector, JPH::BroadPhaseLayerFilter(), layer_filter);
    for (const JPH::CollideShapeResult& r : collector.mHits) {
        const JoltBodyHandle h = r.mBodyID2.GetIndexAndSequenceNumber();
        if (std::find(out.begin(), out.end(), h) == out.end()) out.push_back(h);
    }
    return out.size();
}

void JoltWorld::drainContactEvents(std::vector<ContactEvent>& out) {
    impl_->contact_listener.drain(out);
}

bool JoltWorld::raycast(const Vec3& origin, const Vec3& direction, float max_distance,
                        RaycastHit& out) const {
    return raycastIgnoring(origin, direction, max_distance, kInvalidBody, out);
}

namespace {
class QueryBodyFilter final : public JPH::BodyFilter {
public:
    QueryBodyFilter(JoltBodyHandle single, const std::vector<JoltBodyHandle>* more)
        : single_(single), more_(more) {}

    bool ShouldCollide(const JPH::BodyID& id) const override {
        const auto handle = id.GetIndexAndSequenceNumber();
        return handle != single_ &&
               (!more_ || std::find(more_->begin(), more_->end(), handle) == more_->end());
    }

private:
    JoltBodyHandle single_;
    const std::vector<JoltBodyHandle>* more_;
};
} // namespace

bool JoltWorld::raycastIgnoring(const Vec3& origin, const Vec3& direction, float max_distance,
                                JoltBodyHandle ignore, RaycastHit& out, bool character_query,
                                const std::vector<JoltBodyHandle>* extra_ignore) const {
    if (!impl_->initialized || !std::isfinite(max_distance) || max_distance <= 0.0f) {
        return false;
    }
    const float length = direction.length();
    if (!std::isfinite(length) || length <= 1.0e-6f) {
        return false;
    }
    const JPH::RRayCast ray(toJoltR(origin), toJolt(direction * (max_distance / length)));
    JPH::RayCastResult hit;
    const IgnoreSensorObjectLayerFilter ignore_sensors(character_query);
    if (!impl_->physics_system->GetNarrowPhaseQuery().CastRay(
            ray, hit, JPH::BroadPhaseLayerFilter(), ignore_sensors,
            QueryBodyFilter(ignore, extra_ignore))) {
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

std::size_t JoltWorld::capsuleCastAll(const Vec3& center, float radius, float height,
                                      const Vec3& direction, float max_distance,
                                      const std::vector<JoltBodyHandle>& ignore,
                                      std::vector<RaycastHit>& out) const {
    out.clear();
    if (!impl_->initialized || !std::isfinite(radius) || radius <= 0.0f ||
        !std::isfinite(height) || !std::isfinite(center.length_squared()) ||
        !std::isfinite(max_distance) || max_distance <= 0.0f) {
        return 0;
    }
    const float length = direction.length();
    if (!std::isfinite(length) || length <= 1.0e-6f) {
        return 0;
    }
    const float half_cylinder = (std::max)(0.0f, 0.5f * height - radius);
    JPH::ShapeRefC shape;
    if (half_cylinder < 1.0e-5f) {
        shape = new JPH::SphereShape(radius);
    } else {
        shape = new JPH::CapsuleShape(half_cylinder, radius);
    }
    const JPH::RShapeCast cast(
        shape, JPH::Vec3::sReplicate(1.0f),
        JPH::RMat44::sTranslation(toJoltR(center)),
        toJolt(direction * (max_distance / length)));
    JPH::ShapeCastSettings settings;
    JPH::AllHitCollisionCollector<JPH::CastShapeCollector> collector;
    const IgnoreSensorObjectLayerFilter ignore_sensors(true);
    const QueryBodyFilter body_filter(kInvalidBody, &ignore);
    impl_->physics_system->GetNarrowPhaseQuery().CastShape(
        cast, settings, toJoltR(center), collector, JPH::BroadPhaseLayerFilter(),
        ignore_sensors, body_filter);
    out.reserve(collector.mHits.size());
    for (const JPH::ShapeCastResult& hit : collector.mHits) {
        RaycastHit h;
        h.body = hit.mBodyID2.GetIndexAndSequenceNumber();
        h.distance = std::clamp(hit.mFraction * max_distance, 0.0f, max_distance);
        h.point = center + direction * (h.distance / length);
        const Vec3 axis = toRT(hit.mPenetrationAxis);
        h.normal = axis.length_squared() > 1.0e-8f ? axis.normalize() * -1.0f : Vec3(0.0f);
        out.push_back(h);
    }
    return out.size();
}

// ---- Kinematic character ---------------------------------------------------
namespace {
// The capsule centre sits half the height above the shape origin, so the character
// position (shape origin) IS the feet point.
JPH::ShapeRefC makeCharacterCapsule(float radius, float height) {
    const float half_cylinder = (std::max)(1.0e-3f, 0.5f * height - radius);
    JPH::RotatedTranslatedShapeSettings shape_settings(
        JPH::Vec3(0.0f, 0.5f * height, 0.0f), JPH::Quat::sIdentity(),
        new JPH::CapsuleShape(half_cylinder, radius));
    const JPH::ShapeSettings::ShapeResult result = shape_settings.Create();
    return result.HasError() ? JPH::ShapeRefC() : result.Get();
}

// CharacterVirtual projects gravity onto the contact plane even at rest.
// Cancel only that slide, keeping the solver's normal penetration correction.
class CharacterRestContacts final : public JPH::CharacterContactListener {
public:
    void OnContactSolve(const JPH::CharacterVirtual* character, const JPH::BodyID& body,
                        const JPH::SubShapeID&, JPH::RVec3Arg, JPH::Vec3Arg normal,
                        JPH::Vec3Arg contact_velocity, const JPH::PhysicsMaterial*,
                        JPH::Vec3Arg incoming, JPH::Vec3& solved) override {
        if (body != character->GetGroundBodyID() || !contact_velocity.IsNearZero() ||
            character->IsSlopeTooSteep(normal)) {
            return;
        }
        const JPH::Vec3 up = character->GetUp();
        const float vertical = incoming.Dot(up);
        if (vertical >= 0.0f || !(incoming - up * vertical).IsNearZero()) {
            return;
        }
        const JPH::Vec3 slide = incoming - normal * incoming.Dot(normal);
        const JPH::Vec3 tangent = solved - normal * solved.Dot(normal);
        if ((tangent - slide).IsNearZero()) {
            solved -= tangent;
        }
    }
};

class CharacterPushContacts final : public JPH::CharacterContactListener {
public:
    CharacterPushContacts(const JPH::BodyLockInterface& bodies,
                          JPH::Vec3Arg desired_horizontal, float step_height,
                          const JPH::BodyID& support_body, JPH::Vec3& stair_step_up)
        : bodies_(bodies), desired_horizontal_(desired_horizontal), step_height_(step_height),
          support_body_(support_body), stair_step_up_(stair_step_up) {}

    bool blocksStairStep(const JPH::CharacterVirtual& character) const {
        for (const auto& contact : character.GetActiveContacts()) {
            if (isPushObstacle(character, contact)) {
                return true;
            }
        }
        return false;
    }

    void OnContactAdded(const JPH::CharacterVirtual* character,
                        const JPH::CharacterContact& contact,
                        JPH::CharacterContactSettings& settings) override {
        if (isPushObstacle(*character, contact)) {
            // A prop can receive a push without its tumbling flank carrying the walker.
            settings.mCanPushCharacter = false;
            // ExtendedUpdate solves ordinary contacts before reading this step-up vector.
            // Veto stair assist even when this prop first touches the character in this step.
            stair_step_up_ = JPH::Vec3::sZero();
        }
    }

    void OnContactPersisted(const JPH::CharacterVirtual* character,
                            const JPH::CharacterContact& contact,
                            JPH::CharacterContactSettings& settings) override {
        OnContactAdded(character, contact, settings);
    }

    void OnContactSolve(const JPH::CharacterVirtual* character, const JPH::BodyID& body,
                        const JPH::SubShapeID&, JPH::RVec3Arg, JPH::Vec3Arg normal,
                        JPH::Vec3Arg, const JPH::PhysicsMaterial*, JPH::Vec3Arg incoming,
                        JPH::Vec3& solved) override {
        const JPH::Vec3 up = character->GetUp();
        const float extra_up = solved.Dot(up) - (std::max)(0.0f, incoming.Dot(up));
        if (extra_up <= 0.0f || !isPushObstacle(*character, body, normal)) {
            return;
        }

        // Sliding on a tilted face can turn forward movement into ascent even with
        // a stationary contact. Remove that ascent and keep the result outside the face.
        solved -= up * extra_up;
        const JPH::Vec3 lateral_normal = normal - up * normal.Dot(up);
        const float lateral_sq = lateral_normal.LengthSq();
        const float into_face = solved.Dot(normal);
        if (into_face < 0.0f && lateral_sq > 1.0e-8f) {
            solved -= lateral_normal * (into_face / lateral_sq);
        }
    }

private:
    bool isPushObstacle(const JPH::CharacterVirtual& character,
                        const JPH::CharacterContact& contact) const {
        return contact.mMotionTypeB == JPH::EMotionType::Dynamic &&
               !contact.mIsSensorB && !contact.mWasDiscarded &&
               isPushObstacle(character, contact.mBodyB, contact.mContactNormal);
    }

    bool isPushObstacle(const JPH::CharacterVirtual& character, const JPH::BodyID& body,
                        JPH::Vec3Arg normal) const {
        if (body.IsInvalid() || body == support_body_ ||
            normal.Dot(desired_horizontal_) >= -1.0e-5f) {
            return false;
        }
        const JPH::BodyLockRead lock(bodies_, body);
        if (!lock.Succeeded() || !lock.GetBody().IsDynamic()) {
            return false;
        }
        const JPH::Vec3 up = character.GetUp();
        const auto& bounds = lock.GetBody().GetWorldSpaceBounds();
        const auto top_delta = JPH::RVec3(bounds.GetSupport(up)) - character.GetPosition();
        return JPH::Vec3(top_delta).Dot(up) > step_height_ + character.GetCharacterPadding();
    }

    const JPH::BodyLockInterface& bodies_;
    JPH::Vec3 desired_horizontal_;
    float step_height_;
    JPH::BodyID support_body_;
    JPH::Vec3& stair_step_up_;
};
} // namespace

JoltCharacterHandle JoltWorld::createCharacter(const JoltCharacterDesc& desc) {
    if (!impl_->initialized || !std::isfinite(desc.radius) || desc.radius <= 0.0f ||
        !std::isfinite(desc.height) || desc.height < 2.0f * desc.radius ||
        !std::isfinite(desc.up.length_squared()) || desc.up.length_squared() < 1.0e-8f ||
        !std::isfinite(desc.feet.length_squared())) {
        return kInvalidCharacter;
    }
    const JPH::ShapeRefC capsule = makeCharacterCapsule(desc.radius, desc.height);
    if (!capsule) return kInvalidCharacter;

    const JPH::Vec3 up = toJolt(desc.up).Normalized();
    JPH::Ref<JPH::CharacterVirtualSettings> settings = new JPH::CharacterVirtualSettings();
    settings->mUp = up;
    settings->mMaxSlopeAngle = JPH::DegreesToRadians(desc.max_slope_deg);
    settings->mMass = desc.mass;
    settings->mMaxStrength = desc.max_strength;
    settings->mShape = capsule;
    settings->mEnhancedInternalEdgeRemoval = true;
    // Contacts within the lowest `radius` of the capsule count as supporting ground.
    settings->mSupportingVolume = JPH::Plane(up, -desc.radius);

    const JPH::Quat rotation = JPH::Quat::sFromTo(JPH::Vec3::sAxisY(), up);
    JPH::Ref<JPH::CharacterVirtual> character = new JPH::CharacterVirtual(
        settings, toJoltR(desc.feet), rotation, impl_->physics_system.get());

    uint32_t index;
    if (!impl_->free_characters.empty()) {
        index = impl_->free_characters.back();
        impl_->free_characters.pop_back();
        impl_->characters[index] = character;
    } else {
        index = static_cast<uint32_t>(impl_->characters.size());
        impl_->characters.push_back(character);
    }
    return index;
}

void JoltWorld::removeCharacter(JoltCharacterHandle handle) {
    if (!impl_->initialized || !impl_->character(handle)) return;
    impl_->characters[handle] = nullptr;
    impl_->free_characters.push_back(handle);
}

bool JoltWorld::stepCharacter(JoltCharacterHandle handle, float dt, const JoltCharacterStep& step,
                              JoltCharacterState& out) {
    JPH::CharacterVirtual* ch = impl_->initialized ? impl_->character(handle) : nullptr;
    if (!ch || !std::isfinite(dt) || dt <= 0.0f ||
        !std::isfinite(step.up.length_squared()) || step.up.length_squared() < 1.0e-8f) {
        return false;
    }
    const JPH::Vec3 up = toJolt(step.up).Normalized();
    const JPH::Vec3 gravity = toJolt(step.gravity);
    ch->SetUp(up);
    ch->SetRotation(JPH::Quat::sFromTo(JPH::Vec3::sAxisY(), up));

    // Vertical component carried over from the previous step; the horizontal part is
    // re-derived from the input every step (follows the Jolt character sample).
    const JPH::Vec3 current = ch->GetLinearVelocity();
    const JPH::Vec3 current_vertical = up * current.Dot(up);
    const JPH::Vec3 ground_velocity = ch->GetGroundVelocity();
    const bool grounded = ch->GetGroundState() == JPH::CharacterBase::EGroundState::OnGround;
    JPH::Vec3 velocity;
    bool jumped = false;
    if (grounded && (current_vertical - up * ground_velocity.Dot(up)).Dot(up) < 0.1f) {
        velocity = ground_velocity;
        if (step.jump && step.jump_speed > 0.0f) {
            velocity += up * step.jump_speed;
            jumped = true;
        }
    } else if (step.jump && step.allow_air_jump && step.jump_speed > 0.0f) {
        // Coyote jump: the caller decided the character only just left the ground.
        velocity = up * step.jump_speed;
        jumped = true;
    } else {
        velocity = current_vertical;
    }
    velocity += gravity * dt;
    JPH::Vec3 horizontal = toJolt(step.desired_velocity);
    horizontal -= up * horizontal.Dot(up);
    velocity += horizontal;
    ch->SetLinearVelocity(velocity);

    JPH::CharacterVirtual::ExtendedUpdateSettings update_settings;
    update_settings.mStickToFloorStepDown = -up * (std::max)(0.0f, step.stick_to_floor);
    const float step_height = (std::max)(0.0f, step.walk_stairs);
    update_settings.mWalkStairsStepUp = up * step_height;
    CharacterPushContacts push_contacts(impl_->physics_system->GetBodyLockInterface(),
                                        horizontal, step_height, ch->GetGroundBodyID(),
                                        update_settings.mWalkStairsStepUp);
    const bool pushing = grounded && !jumped && horizontal.LengthSq() > 1.0e-8f;
    CharacterRestContacts rest_contacts;
    const bool resting = grounded && !jumped && horizontal.IsNearZero() &&
                         ground_velocity.IsNearZero();
    const bool install_listener = (pushing || resting) && ch->GetListener() == nullptr;
    if (pushing && step_height > 0.0f && push_contacts.blocksStairStep(*ch)) {
        update_settings.mWalkStairsStepUp = JPH::Vec3::sZero();
    }
    if (install_listener) {
        if (pushing) {
            ch->SetListener(&push_contacts);
        } else {
            ch->SetListener(&rest_contacts);
        }
    }
    const IgnoreSensorObjectLayerFilter ignore_sensors(true);
    ch->ExtendedUpdate(dt, gravity, update_settings, JPH::BroadPhaseLayerFilter(),
                       ignore_sensors, JPH::BodyFilter(), JPH::ShapeFilter(),
                       *impl_->temp_allocator);
    if (install_listener) {
        ch->SetListener(nullptr);
    }

    const auto ground = ch->GetGroundState();
    out.feet = toRT(ch->GetPosition());
    out.velocity = toRT(ch->GetLinearVelocity());
    out.on_ground = ground == JPH::CharacterBase::EGroundState::OnGround;
    out.on_steep = ground == JPH::CharacterBase::EGroundState::OnSteepGround;
    const bool touching = out.on_ground || out.on_steep;
    out.ground_normal = touching ? toRT(ch->GetGroundNormal()) : toRT(up);
    out.ground_velocity = touching ? toRT(ch->GetGroundVelocity()) : Vec3(0.0f);
    out.ground_body = touching ? ch->GetGroundBodyID().GetIndexAndSequenceNumber() : kInvalidBody;
    out.jumped = jumped;
    return true;
}

bool JoltWorld::setCharacterCapsule(JoltCharacterHandle handle, float radius, float height,
                                    bool must_fit) {
    JPH::CharacterVirtual* ch = impl_->initialized ? impl_->character(handle) : nullptr;
    if (!ch || !std::isfinite(radius) || radius <= 0.0f || !std::isfinite(height) ||
        height < 2.0f * radius) {
        return false;
    }
    const JPH::ShapeRefC capsule = makeCharacterCapsule(radius, height);
    if (!capsule) return false;
    // FLT_MAX skips the overlap test; otherwise accept only the usual contact slop.
    const float max_penetration = must_fit
        ? 1.5f * impl_->physics_system->GetPhysicsSettings().mPenetrationSlop : FLT_MAX;
    const IgnoreSensorObjectLayerFilter ignore_sensors(true);
    return ch->SetShape(capsule, max_penetration, JPH::BroadPhaseLayerFilter(), ignore_sensors,
                        JPH::BodyFilter(), JPH::ShapeFilter(), *impl_->temp_allocator);
}

bool JoltWorld::setCharacterFeet(JoltCharacterHandle handle, const Vec3& feet) {
    JPH::CharacterVirtual* ch = impl_->initialized ? impl_->character(handle) : nullptr;
    if (!ch || !std::isfinite(feet.length_squared())) return false;
    ch->SetPosition(toJoltR(feet));
    ch->SetLinearVelocity(JPH::Vec3::sZero());
    const IgnoreSensorObjectLayerFilter ignore_sensors(true);
    ch->RefreshContacts(JPH::BroadPhaseLayerFilter(), ignore_sensors, JPH::BodyFilter(),
                        JPH::ShapeFilter(), *impl_->temp_allocator);
    return true;
}

JoltWorld::VehicleWorldAccess JoltWorld::vehicleWorldAccess() const {
    if (!impl_ || !impl_->initialized || !impl_->physics_system) return {};
    return {impl_->physics_system.get(), Layers::MOVING, Layers::NON_MOVING};
}

uint32_t JoltWorld::rawBodyId(JoltBodyHandle handle) const {
    if (!impl_ || !impl_->initialized || handle >= impl_->bodies.size()) {
        return JPH::BodyID::cInvalidBodyID;
    }
    return impl_->bodies[handle].GetIndexAndSequenceNumber();
}

} // namespace JoltIntegration
} // namespace RayTrophiSim
