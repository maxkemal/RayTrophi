#pragma once

// Faz 1: a thin, RayTrophi-typed wrapper around a single Jolt PhysicsSystem.
//
// JoltWorld owns the per-world Jolt objects (PhysicsSystem, TempAllocator,
// JobSystemThreadPool, broad-phase / object-layer filters) and handles the
// process-wide Jolt registration (allocator/factory/types) with refcounting
// so several worlds or a re-init are safe.
//
// This header deliberately exposes ONLY RayTrophi types (::Vec3, ::Matrix4x4)
// via a pimpl, so consumers (RigidBodySystem, UI, serializer) never need to
// include Jolt headers or match Jolt's compile-time defines.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "Vec3.h"
#include "Matrix4x4.h"

namespace RayTrophiSim {
namespace JoltIntegration {

using JoltBodyHandle = uint32_t;
static constexpr JoltBodyHandle kInvalidBody = 0xffffffffu;

enum class JoltShapeType {
    Box,        // half_extents
    Sphere,     // radius
    Capsule,    // radius + half_height (cylinder half-length, excludes caps)
    Mesh,       // exact triangle mesh (mesh_vertices + mesh_indices, world space)
    HeightField // static square heightfield (heightfield_samples + sample_count)
};

enum class JoltMotionType {
    Static,
    Dynamic,
    Kinematic
};

struct JoltBodyDesc {
    JoltShapeType shape = JoltShapeType::Box;

    // Shape dimensions (already in world scale; JoltWorld bakes scale into the
    // shape, not the body pose).
    Vec3 half_extents = Vec3(0.5f, 0.5f, 0.5f); // Box
    float radius = 0.5f;                         // Sphere / Capsule
    float half_height = 0.5f;                    // Capsule

    // Mesh shape (JoltShapeType::Mesh): WORLD-space triangle soup. Vertices are the
    // object's rest world positions; indices are a triangle list (3 per face) into
    // them. A STATIC body builds an exact triangle MeshShape (the true mesh boundary,
    // not an OBB); a Dynamic/Kinematic body builds a ConvexHull from the same points
    // (Jolt cannot simulate a concave mesh as a moving body). The body is created at
    // identity, so the rest world pose IS the shape (mirrors the soft-body path).
    std::vector<Vec3>     mesh_vertices;
    std::vector<uint32_t> mesh_indices;

    // HeightField shape (JoltShapeType::HeightField, static only): row-major square
    // height samples (heightfield_sample_count * heightfield_sample_count, even >= 4).
    std::vector<float> heightfield_samples;
    uint32_t heightfield_sample_count = 0;
    Vec3 heightfield_offset = Vec3(0.0f, 0.0f, 0.0f);
    Vec3 heightfield_scale = Vec3(1.0f, 1.0f, 1.0f);

    Matrix4x4 transform = Matrix4x4::identity(); // initial world pose (rot+trans)

    bool dynamic = true;        // legacy alias; motion_type is authoritative
    JoltMotionType motion_type = JoltMotionType::Dynamic;
    bool is_sensor = false;     // trigger/overlap volume (ignored by solid ray/shape casts)
    float mass = 1.0f;          // dynamic only; <= 0 => auto from shape volume
    float friction = 0.5f;
    float restitution = 0.2f;
    Vec3 initial_linear_velocity = Vec3(0.0f, 0.0f, 0.0f);
    Vec3 initial_angular_velocity = Vec3(0.0f, 0.0f, 0.0f);
    float linear_damping = 0.05f;
    float angular_damping = 0.05f;
    float gravity_scale = 1.0f;
    bool sleep_enabled = true;

    bool start_active = true;    // dynamic bodies: begin awake
};

// Description for a deformable soft body built from a triangle mesh. Vertices and
// indices are WORLD-space at rest (the body is created at the origin with identity
// rotation, so the rest pose IS the world pose). Edges/bend constraints are derived
// automatically from the faces. A closed mesh + pressure > 0 inflates (balloons /
// soft solids); pressure 0 + two_sided is cloth.
struct JoltSoftBodyDesc {
    std::vector<Vec3>     vertices;     // welded rest positions (world space)
    std::vector<uint32_t> indices;      // triangle list, 3 indices per face, into `vertices`
    float total_mass = 1.0f;           // distributed evenly over the vertices (kg)
    float compliance = 0.0f;           // edge inverse-stiffness (0 = stiff)
    float pressure = 0.0f;             // closed-volume inflation; 0 = off (cloth)
    float damping = 0.1f;              // linear velocity damping
    int   num_iterations = 5;          // solver iterations per step
    float friction = 0.2f;
    float restitution = 0.0f;
    float gravity_factor = 1.0f;
    float vertex_radius = 0.0f;        // collision thickness per vertex (m)
    bool  two_sided = false;           // treat faces as double-sided for collision
    // Per-vertex pin flags (parallel to `vertices`; empty / shorter => those
    // vertices are free). A pinned vertex gets infinite mass (invMass = 0) so it
    // stays fixed at its rest world position — used to hang cloth from corners /
    // an edge.
    std::vector<uint8_t> vertex_pinned;
};

// One captured collision contact (drained after each update). The impulse is an
// ESTIMATE computed at contact time from the pre-solve relative velocity and the
// pair's reduced mass — enough to threshold "hard hit" events (e.g. trigger
// fracture). Bodies are sorted body_a.id < body_b.id (Jolt convention), so
// body_a may be the static one.
struct ContactEvent {
    JoltBodyHandle body_a = kInvalidBody;
    JoltBodyHandle body_b = kInvalidBody;
    Vec3 point = Vec3(0.0f, 0.0f, 0.0f);    // world-space contact point
    Vec3 normal = Vec3(0.0f, 0.0f, 0.0f);   // world normal, points from body_a toward body_b
    float closing_speed = 0.0f;             // approach speed along the normal (m/s, >0 = approaching)
    float impulse = 0.0f;                   // est. normal impulse = reduced_mass * closing_speed (kg·m/s)
    bool is_new = false;                    // true: first touch (OnContactAdded); false: persisted
    bool is_sensor = false;                 // true if either body is a trigger sensor
};

// Result of a closest-hit world ray query. Queries are intentionally read-only
// and return RayTrophi math types so gameplay/camera code does not depend on
// Jolt headers. The distance is measured from origin in world units.
struct RaycastHit {
    JoltBodyHandle body = kInvalidBody;
    Vec3 point = Vec3(0.0f, 0.0f, 0.0f);
    // Closest-hit queries currently do not calculate a surface normal.
    Vec3 normal = Vec3(0.0f);
    float distance = 0.0f;
};

// ---- Constraints (joints) ----------------------------------------------------
enum class JoltConstraintType { Fixed, Hinge, Slider, Distance };
enum class JoltMotorMode { Off, Velocity, Position };
using JoltConstraintHandle = uint32_t;
static constexpr JoltConstraintHandle kInvalidConstraint = 0xffffffffu;

struct JoltConstraintDesc {
    JoltConstraintType type = JoltConstraintType::Hinge;
    JoltBodyHandle body_a = kInvalidBody;   // required
    JoltBodyHandle body_b = kInvalidBody;   // kInvalidBody => attached to the static world
    Vec3 anchor = Vec3(0.0f);               // world-space pivot (Hinge/Slider), point on A (Distance)
    Vec3 anchor_b = Vec3(0.0f);             // Distance only: world-space point on B
    Vec3 axis = Vec3(0.0f, 1.0f, 0.0f);     // world hinge axis / slider direction (normalized internally)
    bool limits_enabled = false;
    float limit_min = 0.0f;                 // Hinge: radians ([-pi,0]), Slider: metres (<=0)
    float limit_max = 0.0f;                 // Hinge: radians ([0,pi]), Slider: metres (>=0)
    float min_distance = -1.0f;             // Distance: <0 => use current distance
    float max_distance = -1.0f;
    float motor_max_force = 1000.0f;        // N (Slider) / N*m torque (Hinge)
};

// One sensor enter/exit transition (drained after each update).
struct SensorEvent {
    JoltBodyHandle sensor = kInvalidBody;
    JoltBodyHandle other = kInvalidBody;
    bool entered = true;
};

// ---- Kinematic character (JPH::CharacterVirtual) -------------------------------
// A virtual capsule that slides along walls, walks up steps, sticks to slopes and
// falls under gravity. It is NOT a physics body: other bodies see it only through
// the impulses it applies while pushing. `feet` is the capsule's bottom point.
using JoltCharacterHandle = uint32_t;
static constexpr JoltCharacterHandle kInvalidCharacter = 0xffffffffu;

struct JoltCharacterDesc {
    float radius = 0.3f;
    float height = 1.8f;           // total height, feet -> top of the capsule
    float max_slope_deg = 50.0f;   // steeper surfaces are not walkable
    float mass = 70.0f;            // kg, weight applied to bodies it stands on
    float max_strength = 100.0f;   // N, maximum force used to push dynamic bodies
    Vec3 feet = Vec3(0.0f);
    Vec3 up = Vec3(0.0f, 1.0f, 0.0f);
};

struct JoltCharacterStep {
    Vec3 desired_velocity = Vec3(0.0f);   // world-space, perpendicular to `up`
    bool jump = false;                    // honoured while standing on walkable ground
    bool allow_air_jump = false;          // also honour `jump` off the ground (coyote time)
    float jump_speed = 0.0f;              // m/s along `up`
    Vec3 gravity = Vec3(0.0f, -9.81f, 0.0f);
    Vec3 up = Vec3(0.0f, 1.0f, 0.0f);
    float stick_to_floor = 0.5f;          // m, max step-down that keeps the character grounded
    float walk_stairs = 0.4f;             // m, max step-up height (0 disables)
};

struct JoltCharacterState {
    Vec3 feet = Vec3(0.0f);
    Vec3 velocity = Vec3(0.0f);
    bool on_ground = false;               // standing on walkable ground
    bool on_steep = false;                // touching ground that is too steep to stand on
    Vec3 ground_normal = Vec3(0.0f, 1.0f, 0.0f);
    Vec3 ground_velocity = Vec3(0.0f);
    JoltBodyHandle ground_body = kInvalidBody;
    bool jumped = false;                  // this step applied jump_speed
};

struct JoltColliderGeometry {
    static constexpr std::size_t maxDebugTriangles = 1024;
    using Triangle = std::array<Vec3, 3>;
    std::vector<Triangle> triangles;
    std::string_view shape;
    bool truncated = false;
};

class JoltWorld {
public:
    struct Config {
        Vec3 gravity = Vec3(0.0f, -9.81f, 0.0f);
        uint32_t max_bodies = 10240;
        uint32_t max_body_pairs = 16384;
        uint32_t max_contact_constraints = 8192;
        int num_threads = -1;   // -1 => hardware_concurrency() - 1
    };

    JoltWorld();
    ~JoltWorld();

    JoltWorld(const JoltWorld&) = delete;
    JoltWorld& operator=(const JoltWorld&) = delete;

    // No `= Config{}` default argument: clang rejects a default argument that needs the
    // nested struct's default member initializers inside the enclosing class definition.
    bool init(const Config& cfg);
    bool init() { return init(Config{}); }
    void shutdown();
    bool isInitialized() const;

    // Body lifecycle
    JoltBodyHandle createBody(const JoltBodyDesc& desc, bool small_debris = false);
    // Create a deformable soft body from a triangle mesh (see JoltSoftBodyDesc).
    // Returns kInvalidBody on empty/degenerate input. Soft bodies live in the same
    // world as rigid bodies and collide with them automatically.
    JoltBodyHandle createSoftBody(const JoltSoftBodyDesc& desc);
    // Read back the deformed vertex positions (world space) of a soft body, in the
    // same order as the JoltSoftBodyDesc::vertices used to create it. Returns false
    // if the handle is not a live soft body. `out` is resized to the vertex count.
    bool getSoftBodyVertices(JoltBodyHandle handle, std::vector<Vec3>& out) const;
    // Read back the per-vertex WORLD-space velocities of a soft body, same order as
    // createSoftBody's vertices. Returns false if the handle is not a live soft body.
    // Used to feed the relative velocity into force fields (e.g. drag) per vertex.
    bool getSoftBodyVertexVelocities(JoltBodyHandle handle, std::vector<Vec3>& out) const;
    // Add a per-vertex WORLD-space velocity delta to a soft body (dv[i] added to
    // vertex i). Pinned vertices (invMass == 0) are skipped so a force field can't
    // tear them off their pin. `dv` shorter than the vertex count leaves the rest
    // untouched. Used to drive soft bodies / cloth with external force fields.
    void addSoftBodyVertexVelocities(JoltBodyHandle handle, const std::vector<Vec3>& dv);
    // Teleport a soft body's particles to absolute WORLD positions (same vertex
    // order/count as createSoftBody), optionally setting their WORLD velocities.
    // Used to RESUME a cached soft-body frame when the timeline plays past the RAM
    // cache: a freshly (re)created soft body is built at its REST shape, so without
    // this it would re-animate from rest. The edge rest-lengths stay intact (built
    // from the rest mesh at creation); only the live particle state is moved. Pinned
    // vertices (invMass==0) are left on their pin. velocities==nullptr zeroes them.
    void setSoftBodyVertices(JoltBodyHandle handle, const std::vector<Vec3>& positions,
                             const std::vector<Vec3>* velocities = nullptr);
    // Push apart any of the body's own vertices that ended up closer than
    // 2*vertex_radius after this frame's update() (Jolt's soft body solver only
    // collides vertices against OTHER bodies' shapes — it has no internal
    // self-collision, so cloth folds through itself without this). Operates
    // directly on the live SoftBodyMotionProperties vertices (COM-local space,
    // so no world transform round-trip); pinned vertices (invMass == 0) act as
    // immovable anchors via the usual inverse-mass weighting. No-op if the
    // handle isn't a live soft body or vertex_radius <= 0.
    void solveSoftBodySelfCollisions(JoltBodyHandle handle, float vertex_radius, int iterations = 4);
    void removeBody(JoltBodyHandle handle);
    // Replace the set of temporarily nonblocking agent bodies, retaining their handles.
    void syncSuspendedAgents(const std::vector<JoltBodyHandle>& handles);
    void clearBodies();
    std::size_t bodyCount() const;

    // Simulation
    void update(float dt, int collision_steps = 1);
    void optimizeBroadPhase();   // call once after the initial body batch
    void setGravity(const Vec3& g);

    // Body state (RT types; transforms are rotation+translation, no scale)
    Matrix4x4 getBodyTransform(JoltBodyHandle handle) const;
    bool getBodyWorldBounds(JoltBodyHandle handle, Vec3& minimum, Vec3& maximum) const;
    // Reads the cooked rigid shape at its live pose. Returns false for a stale
    // handle or a body that is unavailable in the broad phase.
    bool getBodyColliderGeometry(JoltBodyHandle handle, std::size_t maxTriangles,
                                 JoltColliderGeometry& output) const;
    void setBodyTransform(JoltBodyHandle handle, const Matrix4x4& transform);
    // Kinematic bodies: reach `transform` at the end of the next `dt` step by setting the
    // body's velocity (Jolt MoveKinematic). Unlike setBodyTransform (a teleport), dynamic
    // bodies in the way are pushed with the real motion and contacts see its speed.
    void moveKinematic(JoltBodyHandle handle, const Matrix4x4& transform, float dt);
    Vec3 getBodyPosition(JoltBodyHandle handle) const;
    Vec3 getBodyLinearVelocity(JoltBodyHandle handle) const;
    void setBodyLinearVelocity(JoltBodyHandle handle, const Vec3& v);
    Vec3 getBodyAngularVelocity(JoltBodyHandle handle) const;
    void setBodyAngularVelocity(JoltBodyHandle handle, const Vec3& w);
    Vec3 getBodyCenterOfMass(JoltBodyHandle handle) const;
    // World-space velocity of the body AT a world point (linear + angular
    // contribution). Used by fluid-coupling drag so off-centre sample points
    // see the rotational part of the body's motion.
    Vec3 getBodyPointVelocity(JoltBodyHandle handle, const Vec3& world_point) const;
    bool isBodyActive(JoltBodyHandle handle) const;
    // Static for a stale handle or an uninitialised world.
    JoltMotionType getBodyMotionType(JoltBodyHandle handle) const;
    void activateBody(JoltBodyHandle handle);

    // ---- External forces (accumulated, consumed by the next update()) --------
    // Call BEFORE update(). `wake` activates a sleeping body so a settled
    // floater still reacts when the water around it starts moving; pass false
    // to let a resting body stay asleep.
    void addForce(JoltBodyHandle handle, const Vec3& force, bool wake = true);
    void addForceAtPoint(JoltBodyHandle handle, const Vec3& force,
                         const Vec3& world_point, bool wake = true);
    void addTorque(JoltBodyHandle handle, const Vec3& torque, bool wake = true);
    // Instantaneous impulse in kg*m/s (Jolt divides by mass: dv = J / m). Wakes the
    // body. The point form also adds the angular part about the centre of mass.
    void addImpulse(JoltBodyHandle handle, const Vec3& impulse);
    void addImpulseAtPoint(JoltBodyHandle handle, const Vec3& impulse, const Vec3& world_point);

    // ---- Contact events (impact detection; foundation for fracture) ----------
    // Off by default (zero cost). Enable when a consumer needs impact data; the
    // contact listener then accumulates events across update() from the physics
    // job threads. Drain them on the main thread AFTER update() returns. Only
    // approaching contacts above a small speed threshold are captured.
    void setContactCaptureEnabled(bool enabled);
    bool contactCaptureEnabled() const;
    void drainContactEvents(std::vector<ContactEvent>& out);  // swaps out + clears the buffer

    // ---- Sensor enter/exit events --------------------------------------------
    // Off by default. Independent of contact capture. Drain on the main thread
    // after update(); entered=true on the first touching shape pair, entered=false
    // when the last one separates. Removing a body drops its pairs silently.
    void setSensorEventsEnabled(bool enabled);
    void drainSensorEvents(std::vector<SensorEvent>& out);  // swap + clear

    // ---- Constraints ---------------------------------------------------------
    // Joints are removed automatically when either body is removed.
    JoltConstraintHandle createConstraint(const JoltConstraintDesc& desc);
    void removeConstraint(JoltConstraintHandle handle);
    void clearConstraints();
    // Velocity: rad/s (hinge) or m/s (slider); Position: rad / m target. Only Hinge
    // & Slider; returns false otherwise (or for a stale handle).
    bool setConstraintMotor(JoltConstraintHandle handle, JoltMotorMode mode, float target);
    // Hinge: current angle (rad); Slider: current position (m); Distance: current
    // length; Fixed: 0. False if stale.
    bool getConstraintValue(JoltConstraintHandle handle, float& out) const;
    std::size_t constraintCount() const;

    // Bodies whose shape overlaps the sphere. Sensors excluded unless include_sensors.
    std::size_t overlapSphere(const Vec3& center, float radius,
                              std::vector<JoltBodyHandle>& out,
                              bool include_sensors = false) const;

    // Closest collision along a world-space ray. `direction` need not be
    // normalized; max_distance is expressed in the same units as the world.
    // Returns false when no body is hit or the world is not initialized.
    bool raycast(const Vec3& origin, const Vec3& direction, float max_distance,
                 RaycastHit& out) const;
    bool raycastIgnoring(const Vec3& origin, const Vec3& direction, float max_distance,
                         JoltBodyHandle ignore, RaycastHit& out,
                         bool character_query = false,
                         const std::vector<JoltBodyHandle>* extra_ignore = nullptr) const;

    // Sweeps a sphere along a world-space ray. This is intended for camera
    // probes and small gameplay actors; it reports the first blocking body.
    bool sphereCast(const Vec3& origin, float radius, const Vec3& direction,
                    float max_distance, RaycastHit& out) const;
    bool capsuleCast(const Vec3& center, const Vec3& up, float radius, float height,
                     const Vec3& direction, float max_distance, RaycastHit& out) const;
    // Vertical capsule (axis +Y, `height` end to end, centre at `center`) swept along
    // `direction` for max_distance, reporting EVERY body it touches except those in
    // `ignore` (and sensors). A body already overlapping at the start is reported at
    // distance 0; `normal` points from the body toward the capsule. Returns the count.
    std::size_t capsuleCastAll(const Vec3& center, float radius, float height,
                               const Vec3& direction, float max_distance,
                               const std::vector<JoltBodyHandle>& ignore,
                               std::vector<RaycastHit>& out) const;

    // ---- Kinematic character ---------------------------------------------------
    // Characters are destroyed by clearBodies()/shutdown() (handles become stale).
    JoltCharacterHandle createCharacter(const JoltCharacterDesc& desc);
    void removeCharacter(JoltCharacterHandle handle);
    // Advances one step. Returns false for a stale handle / uninitialised world.
    bool stepCharacter(JoltCharacterHandle handle, float dt, const JoltCharacterStep& step,
                       JoltCharacterState& out);
    // Teleport (spawn / reset): moves the character, zeroes its velocity, refreshes contacts.
    // Swaps the capsule (feet stay the shape origin). must_fit=true refuses the swap when
    // the new capsule would overlap geometry (standing up under a ceiling) and returns
    // false; must_fit=false always succeeds (shrinking).
    bool setCharacterCapsule(JoltCharacterHandle handle, float radius, float height,
                             bool must_fit);
    bool setCharacterFeet(JoltCharacterHandle handle, const Vec3& feet);

    struct VehicleWorldAccess {
        void* physicsSystem = nullptr;
        uint32_t movingLayer = 1;
        uint32_t nonMovingLayer = 0;
    };
    VehicleWorldAccess vehicleWorldAccess() const;
    uint32_t rawBodyId(JoltBodyHandle handle) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace JoltIntegration
} // namespace RayTrophiSim
