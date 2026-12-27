#pragma once

#include "AnimalSpecies.h"
#include "../FaunaBehaviors.h"
#include "Fauna/AnimalWorld.h"
#include "PredatorHunt.h"

#include <cstdint>
#include <vector>

// Implementation of Fauna::AnimalWorld (Living World package H2).
// Platform-independent, zero scene/engine dependencies, zero steady-state allocations.
namespace Fauna::Animals {

class AnimalWorldImpl final : public AnimalWorld {
  public:
    AnimalWorldImpl();

    bool setSpecies(const std::string& json_text, std::string& error) override;
    bool enableSpecies(const std::string& id, bool enabled) override;
    std::vector<AnimalSpeciesInfo> species() const override;

    void configure(const AnimalSettings& settings) override;
    AnimalSettings settings() const override;

    void advance(const AnimalInput& input) override;
    bool birdStrike(const LiveWorld::EntityKey& key, float damage,
                    LiveWorld::ChangeLedger& ledger, double now) override;
    void disturb(const Vec3& at, float radius) override;

    std::span<const AnimalPose> poses() const override;
    std::span<const Intake> intakes() const override;
    AnimalStats stats() const override;
    size_t memoryBytes() const override;

    bool inspect(const LiveWorld::EntityKey& key, AnimalPose& pose,
                 AnimalNeeds& needs) const override;
    void around(const Vec3& at, float radius,
                std::vector<LiveWorld::EntityKey>& out) const override;

    std::vector<uint8_t> snapshot() const override;
    bool restore(std::span<const uint8_t> state) override;

  private:
    struct PendingDisturb {
        Vec3 at{0.0f, 0.0f, 0.0f};
        float radius = 0.0f;
    };

    friend struct AttackProbe;
    struct Record;
    static void applyHit(Record& prey, float hp, const Vec3& away,
                         LiveWorld::ChangeLedger* ledger, double now);
    struct Record {
        float hp = 100.0f;
        float pursuit_s = 0.0f;
        float lunge_s = 0.0f;
        bool attacking = false;
        bool attack_player_target = false;
        LiveWorld::EntityKey key;
        uint64_t herd = 0;
        uint16_t species = 0;
        AnimalForm form = AnimalForm::Record;
        AnimalAct act = AnimalAct::Rest;

        Vec3 pos{0.0f, 0.0f, 0.0f};
        Vec3 prev_pos{0.0f, 0.0f, 0.0f};
        Vec3 up{0.0f, 1.0f, 0.0f};
        Vec3 goal{0.0f, 0.0f, 0.0f};
        uint8_t has_goal = 0;
        uint8_t leaving_dry = 0;
        uint8_t fleeing = 0;
        uint8_t dead = 0;
        uint8_t hunt_phase = 0;
        uint8_t pad_[3] = {0, 0, 0};

        float yaw = 0.0f;
        float prev_yaw = 0.0f;
        float scale = 1.0f;
        float speed_mps = 0.0f;
        float stride = 0.0f;
        float stride_m = 0.0f;
        float prev_stride = 0.0f;
        float act_seconds = 0.0f;
        float flee_timer = 0.0f;
        float flee_delay = 0.0f;
        float hunt_timer = 0.0f;
        float ground_y = 0.0f;
        uint32_t chase_seq = 0;

        Behaviors::ClimbState climb;
        AnimalDecision decision;
        Cue memory = Cue::None;
        int64_t sensed_step = -1;
        AnimalNeeds needs;
        int64_t last_record_step = 0;
        Vec3 flee_dir{0.0f, 0.0f, 1.0f};
        Vec3 home{0.0f, 0.0f, 0.0f};
        LiveWorld::EntityKey prey_key;
    };

    struct HerdCenter {
        uint64_t herd = 0;
        Vec3 sum{0.0f, 0.0f, 0.0f};
        uint32_t count = 0;
        uint8_t startled = 0;
        Vec3 flee_dir{0.0f, 0.0f, 1.0f};
        bool heard = false;
        bool blocked = false;
    };

    void rebuild(const AnimalInput& input, int64_t fast_step, int64_t record_step,
                 bool keep_living = false);
    void updateForms(const AnimalInput& input, int64_t record_step);
    void catchUpRecord(Record& r, const AnimalInput& input, int64_t target_record_step);
    void stepRecordCoarse(Record& r, const AnimalInput& input,
                          const LiveWorld::ClockSample& clock, float dt);
    bool attack(Record& r, const AnimalInput& input, double now, float dt,
                float& speed, float& yaw);
    void stepFastAnimal(Record& r, const AnimalInput& input,
                        const LiveWorld::ClockSample& clock, float dt);
    void buildHerdCenters(const AnimalInput& input);
    float strollYaw(const Record& r, double seconds) const;
    const HerdCenter* findHerdCenter(uint64_t herd) const;
    void writePose(const Record& r, AnimalPose& out) const;
    void rebuildPoses(double clock_seconds);

    static int64_t fastStepFor(double seconds);
    static int64_t recordStepFor(double seconds);
    static bool keyLess(const LiveWorld::EntityKey& a, const LiveWorld::EntityKey& b);
    static float wrapAngle(float a);
    static float angleDiff(float from, float to);

    AnimalSettings settings_;
    std::vector<AnimalSpecies> species_;

    bool has_step_ = false;
    uint64_t habitat_revision_ = 0;
    bool needs_rebuild_ = true;
    bool density_changed_ = false; // resize the population, keep the living where they are
    int64_t current_fast_step_ = 0;
    int64_t current_record_step_ = 0;
    double last_seconds_ = 0.0;
    uint32_t record_cursor_ = 0;

    std::vector<Record> records_;
    std::vector<size_t> near_indices_;
    std::vector<size_t> scratch_order_;
    std::vector<HerdCenter> herd_centers_;
    std::vector<PendingDisturb> pending_disturbs_;
    std::vector<AnimalPose> poses_;
    std::vector<Intake> intakes_;
    AnimalStats stats_;
};

} // namespace Fauna::Animals
