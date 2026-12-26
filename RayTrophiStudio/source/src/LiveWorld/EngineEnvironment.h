#pragma once
#include "LiveWorld/Environment.h"
#include "Water/WaterShoreField.h"
#include <functional>

class World;

namespace LiveWorld {

// Fractions at world second zero are explicit so loading a clock never integrates dt.
ClockSample calendarAt(ClockSample clock, double dayOrigin, double yearOrigin);

class EngineEnvironment final : public Environment {
  public:
    using Query = std::function<void(const Vec3&, const ClockSample&, uint32_t, EnvironmentSample&)>;
    struct Readers {
        Query climate, terrain, water, soil;
    };
    explicit EngineEnvironment(const World* world = nullptr);
    explicit EngineEnvironment(Readers readers);
    EnvironmentSample sample(const Vec3& at, const ClockSample& clock,
                             uint32_t channels) const override;

  private:
    Readers readers_;
    // Simulation thread only. The shared shore queue publishes by version.
    mutable Water::ShoreFieldData shore_;
    mutable uint64_t version_ = 0;
    void water(const Vec3& at, uint32_t channels, EnvironmentSample& out) const;
    bool useEngineWater_ = false;
};

} // namespace LiveWorld
