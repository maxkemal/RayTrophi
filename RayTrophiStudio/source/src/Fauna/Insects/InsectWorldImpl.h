#pragma once

#include "Fauna/InsectWorld.h"
#include "InsectSpecies.h"

#include <cstdint>
#include <vector>

// Full Fauna::InsectWorld implementation for Living World packages B2 + B3:
// ring hysteresis, 8 m cells, deterministic population, suitability, reason, ledger,
// cell-indexed attractors with capacity reservations, 10 Hz behaviour priority machine,
// cubic Bezier flight with wind/jitter/ground clearance, and zero-alloc steady stepping.
namespace Fauna::Insects {

class InsectWorldImpl final : public InsectWorld {
  public:
    InsectWorldImpl();

    bool setSpecies(const std::string& json_text, std::string& error) override;
    bool enableSpecies(const std::string& id, bool enabled) override;
    std::vector<SpeciesInfo> species() const override;

    void configure(const InsectSettings& settings) override;
    InsectSettings settings() const override;

    void advance(const InsectInput& input) override;
    void disturb(const Vec3& at, float radius) override;

    std::span<const Pose> poses() const override;
    std::span<const Event> events() const override;
    InsectStats stats() const override;

    std::vector<Suitability> suitabilityAt(const Vec3& at,
                                           const InsectInput& input) const override;

    std::vector<uint8_t> snapshot() const override;
    bool restore(std::span<const uint8_t> state) override;

  private:
    enum class Behavior : uint8_t {
        Wander = 0,
        FlyingToAttractor = 1,
        Perched = 2,
        Fleeing = 3,
        Hidden = 4,
    };

    struct PendingDisturb {
        Vec3 at{0.0f, 0.0f, 0.0f};
        float radius = 0.0f;
    };

    struct Individual {
        LiveWorld::EntityKey key;
        uint16_t species = 0;
        uint8_t state = 0; // 0 = flying, 1 = perched, 2 = hidden
        uint8_t leaving = 0;
        Behavior behavior = Behavior::Wander;
        uint8_t has_target_attractor = 0;
        uint8_t has_last_attractor = 0;
        uint8_t pad_ = 0;

        Vec3 pos{0.0f, 0.0f, 0.0f};
        float ground_y = 0.0f;
        uint8_t ground_valid = 0;
        float yaw = 0.0f;
        float pitch = 0.0f;
        float roll = 0.0f;
        float base_scale = 1.0f;
        float fade = 1.0f;
        float prev_fade = 1.0f;
        float wing_phase = 0.0f;
        float wing_stroke = 0.0f;
        float wing_rest = 0.0f;
        float glow = 0.0f;
        float glow_phase = 0.0f;
        float dist_sq = 0.0f;

        // Behaviour timers & flight curve
        float decision_timer = 0.0f;
        float state_timer = 0.0f;
        float hide_recovery_timer = 0.0f;
        float flight_t = 0.0f;
        float flight_duration = 1.0f;
        float swarm_split_timer = 0.0f;
        uint32_t rng_counter = 0;

        Vec3 p0{0.0f, 0.0f, 0.0f};
        Vec3 p1{0.0f, 0.0f, 0.0f};
        Vec3 p2{0.0f, 0.0f, 0.0f};
        Vec3 p3{0.0f, 0.0f, 0.0f};
        Vec3 flee_origin{0.0f, 0.0f, 0.0f};
        float flee_clear_dist = 2.0f;
        Vec3 swarm_center{0.0f, 0.0f, 0.0f};

        LiveWorld::EntityKey target_attractor;
        LiveWorld::EntityKey last_attractor;
    };

    struct CachedAttractor {
        Vec3 up{0, 1, 0};
        LiveWorld::EntityKey key;
        LiveWorld::Cell cell;
        Vec3 at{0.0f, 0.0f, 0.0f};
        float radius = 0.0f;
        float strength = 1.0f;
        uint16_t capacity = 1;
        uint16_t reserved = 0;
        AttractorKind kind = AttractorKind::Flower;
        bool active = true;
    };

    struct CellRange {
        int32_t x = 0;
        int32_t z = 0;
        uint32_t begin = 0;
        uint32_t end = 0;
    };

    struct Reservation {
        LiveWorld::EntityKey attractor_key;
        uint16_t count = 0;
    };

    struct CandidateKeyOrder {
        bool operator()(const Individual& a, const Individual& b) const;
    };

    void updateAttractorCache(const InsectInput& input);
    const CellRange* findCellRange(int32_t cx, int32_t cz) const;
    int32_t findAttractorByKey(const LiveWorld::EntityKey& key) const;
    uint16_t reservationCount(const LiveWorld::EntityKey& key) const;
    void addReservation(const LiveWorld::EntityKey& key);
    void releaseReservation(const LiveWorld::EntityKey& key);
    void rebuildReservationCounts();

    Suitability evaluateSuitability(uint16_t species_index, const Vec3& at,
                                    const LiveWorld::ClockSample& clock,
                                    const LiveWorld::Environment* env,
                                    const std::vector<CachedAttractor>& attractors,
                                    const std::vector<CellRange>& ranges,
                                    uint32_t known_attractors,
                                    bool use_spatial_grid,
                                    LiveWorld::EnvironmentSample* out_env = nullptr) const;

    void generateRingCandidates(const InsectInput& input,
                                const LiveWorld::ClockSample& step_clock,
                                float ring_radius, bool rebuild_full_scale,
                                bool query_ground_for_new,
                                std::vector<Individual>& out);
    void rebuild(const InsectInput& input, int64_t target_step);
    void stepOnce(const InsectInput& input, int64_t step_index,
                  const LiveWorld::ClockSample& step_clock);
    void updateIndividualBehaviour(Individual& ind, const InsectInput& input,
                                   const LiveWorld::ClockSample& step_clock,
                                   const LiveWorld::EnvironmentSample& env,
                                   bool hour_season_ok, bool weather_ok);
    void beginFlightTo(Individual& ind, const Vec3& target, const InsectSpecies& sp,
                       bool has_attractor, const LiveWorld::EntityKey& attractor_key);
    bool pickAttractorTarget(Individual& ind, const InsectSpecies& sp,
                             const LiveWorld::ClockSample& step_clock,
                             const LiveWorld::Environment* env);
    void pickWanderTarget(Individual& ind, const InsectSpecies& sp, const Viewer& viewer,
                          const LiveWorld::ClockSample& step_clock,
                          const LiveWorld::Environment* env);
    void writePoseFromIndividual(const Individual& ind, Pose& out) const;
    void blendPoses(double clock_seconds);
    void updateStatsFromActive();

    static int64_t stepIndexFor(double seconds);
    static bool keyLess(const LiveWorld::EntityKey& a, const LiveWorld::EntityKey& b);
    static bool cellLess(int32_t ax, int32_t az, int32_t bx, int32_t bz);
    static float wrap01(float v);
    static float lerpWrapped01(float a, float b, float t);

    InsectSettings settings_;
    std::vector<InsectSpecies> species_;

    bool has_step_ = false;
    uint64_t habitat_revision_ = 0;
    bool needs_rebuild_ = true;
    int64_t current_step_ = 0;
    double last_seconds_ = 0.0;
    float last_day_fraction_ = 0.5f;
    float last_year_fraction_ = 0.5f;

    bool cache_valid_ = false;
    uint64_t cached_attractor_revision_ = 0;
    uint32_t cached_known_attractors_ = 0;
    std::vector<CachedAttractor> cached_attractors_;
    std::vector<CellRange> cell_ranges_;
    std::vector<Reservation> reservations_;

    std::vector<PendingDisturb> pending_disturbs_;
    std::vector<Individual> active_;
    std::vector<Individual> scratch_candidates_;
    std::vector<Individual> scratch_next_;
    std::vector<size_t> scratch_order_;
    std::vector<Pose> prev_step_poses_;
    std::vector<Pose> curr_step_poses_;
    std::vector<Pose> poses_;
    std::vector<Event> events_;
    InsectStats stats_;
};

} // namespace Fauna::Insects
