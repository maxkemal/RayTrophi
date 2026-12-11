#include "Physics/SimDomainScheduler.h"

#include "Core/RuntimeFrameStep.h"
#include "Game/GameRuntime.h"
#include "ParticleSimulation.h"
#include "PerfProfile.h"
#include "SimulationDomainLanes.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <utility>
#include <vector>

namespace RayTrophiSim::DomainScheduler {

namespace {

enum class Reason : int {
    None = 0,
    AlwaysActive,
    Proximity,
    Interaction,
    ExplicitWake,
    ExplicitSleep,
    OutOfRange,
    BudgetLimit,
    ManualIdle,
    PlaytestStop,
    SimBudget,      // slept by the measured sim_budget_ms enforcement
    GasCap,         // slept by max_active_gas_domains
    LifetimeExpired // max_lifetime_s reached
};

const char* reasonName(Reason reason) {
    switch (reason) {
    case Reason::AlwaysActive: return "always_active";
    case Reason::Proximity: return "proximity";
    case Reason::Interaction: return "interaction";
    case Reason::ExplicitWake: return "explicit_wake";
    case Reason::ExplicitSleep: return "explicit_sleep";
    case Reason::OutOfRange: return "out_of_range";
    case Reason::BudgetLimit: return "budget_limit";
    case Reason::ManualIdle: return "manual_idle";
    case Reason::PlaytestStop: return "playtest_stop";
    case Reason::SimBudget: return "sim_budget";
    case Reason::GasCap: return "gas_cap";
    case Reason::LifetimeExpired: return "lifetime_expired";
    default: return "none";
    }
}

const char* stateName(DomainRuntimeState state) {
    switch (state) {
    case DomainRuntimeState::Asleep: return "asleep";
    case DomainRuntimeState::Dormant: return "dormant";
    default: return "active";
    }
}

// Scheduler-side bookkeeping of one domain (the step loop never reads it).
struct Rec {
    std::string name;       // slot identity: a renamed/replaced domain resets it
    bool fresh = true;
    float far_s = 0.0f;     // continuously beyond sleep_radius_m
    float idle_s = 0.0f;    // since the last awake-justifying signal
    float asleep_s = 0.0f;  // since the domain went to sleep
    bool pin_awake = false; // explicit wake request outstanding
    bool pin_asleep = false;// explicit sleep request outstanding
    Reason reason = Reason::None;
    float distance = 0.0f;
    bool interaction = false;
    // O7: rewritten every live tick from the Candidate verdicts.
    float active_s = 0.0f;       // seconds spent Active (lifetime clock)
    bool expired = false;        // max_lifetime_s reached
    bool budget_slept = false;   // slept by sim_budget_ms enforcement
    bool gas_capped = false;     // slept by max_active_gas_domains
};

struct Provider {
    std::string name;
    FocusProvider fn;
};

struct Candidate {
    std::size_t system = 0;
    std::size_t domain = 0;
    bool want = true;
    bool mandatory = false;
    int priority = 0;
    float distance = 0.0f;
    bool was_active = false;
    Reason want_reason = Reason::None;
    // O7
    bool protected_awake = false; // budget_exempt, explicit wake pin or disabled
    bool gas = false;             // enabled domain with a gas lane
    bool expired = false;
    bool budget_slept = false;
    bool gas_capped = false;
    float sort_distance = 0.0f;   // distance with sleep stickiness applied
};

std::vector<Provider>& providers() {
    static std::vector<Provider> list;
    return list;
}
std::vector<std::vector<Rec>>& records() {
    static std::vector<std::vector<Rec>> list;
    return list;
}

bool g_was_live = false;
bool g_over_limit = false;
int g_last_active = 0;
int g_last_tier = -1;
// User overrides (IPC); -1 = follow the tier default. A tier change drops them.
int g_override_max_active = -1;
float g_override_budget_ms = -1.0f;
int g_override_pressure_check_interval = 0; // 0 = auto (default 8)
int g_override_max_live_substeps = -1;      // -1 = auto, 0 = uncapped, 1..256 = cap
int g_override_gpu_resident = -1;           // -1 = auto (live runtime), 0 = off, 1 = on
std::string g_last_nearest;

// ---- O7 budget enforcement state (main thread only) ----------------------
bool g_budget_enforce = true;          // toggle; effective only when budget > 0
int g_max_active_gas = 0;              // 0 = unlimited
constexpr std::size_t kWindowMax = 24; // samples in the sliding window
constexpr std::size_t kMinSamples = 8; // samples needed before a decision
constexpr double kWakeFraction = 0.6;  // mean below this share of budget may wake
constexpr int kWakeHoldBase = 120;     // samples to hold after a sleep decision
constexpr int kWakeHoldMax = 1920;
std::deque<double> g_window;           // cost per sim step (ms)
std::uint64_t g_last_perf_count = 0;   // last consumed "simulation.timeline" count
int g_budget_level = 0;                // domains currently put to sleep by budget
int g_samples_since_change = 0;
int g_wake_hold = kWakeHoldBase;
bool g_last_change_was_wake = false;
std::uint64_t g_over_budget_frames = 0; // samples whose own cost exceeded budget
double g_window_ms = 0.0;               // mean cost over the window
bool g_window_valid = false;
bool g_budget_enforced_now = false;

void resetBudgetState() {
    g_window.clear();
    g_budget_level = 0;
    g_samples_since_change = 0;
    g_wake_hold = kWakeHoldBase;
    g_last_change_was_wake = false;
    g_over_budget_frames = 0;
    g_window_ms = 0.0;
    g_window_valid = false;
    g_budget_enforced_now = false;
    rtperf::Section section;
    g_last_perf_count = rtperf::get("simulation.timeline", section) ? section.count : 0;
}

// Pulls at most one new cost sample (the timeline step cost since the last
// tick). Returns true when a sample was added. Host wall time: step + submit.
bool sampleCost(float budget_ms) {
    rtperf::Section step;
    if (!rtperf::get("simulation.timeline", step)) return false;
    if (step.count == g_last_perf_count) return false; // no step ran since last tick
    g_last_perf_count = step.count;
    double ms = step.last_ms;
    rtperf::Section submit;
    if (rtperf::get("simulation.compute_submit", submit)) ms += submit.last_ms;
    if (!std::isfinite(ms) || ms < 0.0) return false;
    g_window.push_back(ms);
    while (g_window.size() > kWindowMax) g_window.pop_front();
    double sum = 0.0;
    for (double v : g_window) sum += v;
    g_window_ms = sum / static_cast<double>(g_window.size());
    g_window_valid = true;
    if (budget_ms > 0.0f && ms > static_cast<double>(budget_ms)) ++g_over_budget_frames;
    ++g_samples_since_change;
    return true;
}

// One budget decision per refilled window. `eligible` caps the level.
void updateBudgetLevel(bool enforce, float budget_ms, int eligible) {
    if (!enforce) {
        g_budget_level = 0;
        g_last_change_was_wake = false;
        g_wake_hold = kWakeHoldBase;
        return;
    }
    if (g_window.size() < kMinSamples) return;
    double sum = 0.0;
    for (double v : g_window) sum += v;
    const double mean = sum / static_cast<double>(g_window.size());
    if (mean > static_cast<double>(budget_ms)) {
        if (g_budget_level < eligible) {
            // A sleep right after a wake means the wake was premature: wait longer.
            if (g_last_change_was_wake && g_samples_since_change < g_wake_hold) {
                g_wake_hold = std::min(g_wake_hold * 2, kWakeHoldMax);
            }
            ++g_budget_level;
            g_last_change_was_wake = false;
            g_samples_since_change = 0;
            g_window.clear(); // judge the next level on fresh samples only
        }
    } else if (g_budget_level > 0 &&
               mean < kWakeFraction * static_cast<double>(budget_ms) &&
               g_samples_since_change >= g_wake_hold) {
        --g_budget_level;
        g_last_change_was_wake = true;
        g_samples_since_change = 0;
        if (g_budget_level == 0) g_wake_hold = kWakeHoldBase;
        g_window.clear();
    }
}

struct TierDefaults {
    int max_active;
    float budget_ms;
    int max_live_substeps;
};
TierDefaults tierDefaults(AppRuntime::RuntimeQualityTier tier) {
    switch (tier) {
    case AppRuntime::RuntimeQualityTier::MobileLowPower: return {1, 8.0f, 8};
    case AppRuntime::RuntimeQualityTier::DesktopHigh: return {4, 20.0f, 24};
    default: return {2, 12.0f, 16};
    }
}

void syncTier() {
    const int tier = static_cast<int>(AppRuntime::currentQualityTier());
    if (tier != g_last_tier) {
        g_last_tier = tier;
        g_override_max_active = -1;
        g_override_budget_ms = -1.0f;
        g_override_max_live_substeps = -1;
        g_override_gpu_resident = -1;
    }
}
int effectiveMaxActive() {
    syncTier();
    return g_override_max_active >= 0
        ? g_override_max_active
        : tierDefaults(AppRuntime::currentQualityTier()).max_active;
}
float effectiveBudgetMs() {
    syncTier();
    return g_override_budget_ms >= 0.0f
        ? g_override_budget_ms
        : tierDefaults(AppRuntime::currentQualityTier()).budget_ms;
}

struct Focus {
    Vec3 position;
    std::string source;
};

void gatherFocus(SceneData& scene, std::vector<Focus>& out) {
    out.clear();
    for (const auto& provider : providers()) {
        Vec3 p;
        if (provider.fn && provider.fn(p) && std::isfinite(p.x) && std::isfinite(p.y) &&
            std::isfinite(p.z)) {
            out.push_back({p, provider.name});
        }
    }
    if (const auto camera = scene.getActiveCamera()) {
        const Vec3 p = camera->lookfrom;
        if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
            out.push_back({p, "camera"});
        }
    }
}

float distanceToBox(const Vec3& p, const Vec3& mn, const Vec3& mx) {
    const float dx = std::max({mn.x - p.x, 0.0f, p.x - mx.x});
    const float dy = std::max({mn.y - p.y, 0.0f, p.y - mx.y});
    const float dz = std::max({mn.z - p.z, 0.0f, p.z - mx.z});
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// Nearest focus distance; no focus at all reads as 0 (stay awake: the safe
// failure for a scheduler is "did not sleep", not "slept the whole level").
float nearestFocus(const std::vector<Focus>& foci, const Vec3& mn, const Vec3& mx,
                   std::string* source) {
    if (foci.empty()) {
        if (source) source->clear();
        return 0.0f;
    }
    float best = std::numeric_limits<float>::max();
    for (const auto& focus : foci) {
        const float d = distanceToBox(focus.position, mn, mx);
        if (d < best) {
            best = d;
            if (source) *source = focus.source;
        }
    }
    return best;
}

// An enabled, bounded force field (an msf ignite pulse is one) whose region
// overlaps the domain keeps it awake for as long as it exists. Infinite fields
// (global wind, gravity) deliberately do not: they would hold every domain.
bool interactionOverlaps(SceneData& scene, const Vec3& mn, const Vec3& mx) {
    for (const auto& field : scene.force_field_manager.getForceFields()) {
        if (!field || !field->enabled) continue;
        if (field->shape == Physics::ForceFieldShape::Infinite) continue;
        if (!(field->falloff_radius > 0.0f)) continue;
        if (distanceToBox(field->position, mn, mx) <= field->falloff_radius) return true;
    }
    return false;
}

std::vector<Rec>& recsFor(std::size_t system, ParticleSimulationSystem& runtime) {
    auto& all = records();
    if (all.size() <= system) all.resize(system + 1);
    auto& recs = all[system];
    const auto& domains = runtime.gridDomains();
    if (recs.size() != domains.size()) recs.resize(domains.size());
    for (std::size_t i = 0; i < domains.size(); ++i) {
        if (recs[i].name != domains[i].name) {
            recs[i] = Rec{};
            recs[i].name = domains[i].name;
        }
    }
    return recs;
}

void wakeAllAndForget() {
    // Back to the pre-scheduler behaviour. Slots are reset by the caller.
    records().clear();
    g_over_limit = false;
    g_last_active = 0;
    resetBudgetState();
}

void sanitizeRadii(const SimulationGridDomainDesc& desc, float& wake, float& sleep) {
    wake = std::isfinite(desc.wake_radius_m) ? std::max(desc.wake_radius_m, 0.0f) : 0.0f;
    sleep = std::isfinite(desc.sleep_radius_m) ? desc.sleep_radius_m : wake + 1.0f;
    if (!(sleep > wake)) sleep = wake + 1.0f;
}

} // namespace

// ---------------------------------------------------------------------------

void registerFocusProvider(const std::string& name, FocusProvider provider) {
    for (auto& entry : providers()) {
        if (entry.name == name) {
            entry.fn = std::move(provider);
            return;
        }
    }
    providers().push_back({name, std::move(provider)});
}

bool unregisterFocusProvider(const std::string& name) {
    auto& list = providers();
    const auto it = std::remove_if(list.begin(), list.end(),
        [&](const Provider& p) { return p.name == name; });
    const bool found = it != list.end();
    list.erase(it, list.end());
    return found;
}

bool isLiveGameRuntime() {
#ifdef RT_PLAYER
    return true;
#else
    return Game::playtestActive();
#endif
}

void tick(SceneData& scene, float dt, bool live) {
    if (!live) {
        if (g_was_live) {
            // Playtest stop (or leaving the live runtime): everything Active.
            for (auto& system : scene.particle_systems) {
                if (!system.runtime) continue;
                for (auto& slot : system.runtime->gridDomainRuntimeSlots()) {
                    slot.state = DomainRuntimeState::Active;
                }
            }
            wakeAllAndForget();
            g_was_live = false;
        }
        return;
    }
    if (!g_was_live) resetBudgetState(); // never judge by samples from before the live run
    g_was_live = true;
    if (!std::isfinite(dt) || dt < 0.0f) dt = 0.0f;

    std::vector<Focus> foci;
    gatherFocus(scene, foci);

    std::vector<Candidate> candidates;
    for (std::size_t s = 0; s < scene.particle_systems.size(); ++s) {
        auto& system = scene.particle_systems[s];
        if (!system.runtime) continue;
        auto& runtime = *system.runtime;
        auto& slots = runtime.gridDomainRuntimeSlots();
        auto& recs = recsFor(s, runtime);
        const auto& domains = runtime.gridDomains();
        for (std::size_t d = 0; d < domains.size(); ++d) {
            const auto& desc = domains[d];
            auto& rec = recs[d];
            auto& slot = slots[d];
            Candidate c;
            c.system = s;
            c.domain = d;
            c.priority = desc.runtime_priority;
            c.was_active = slot.state == DomainRuntimeState::Active;
            // Lifetime clock: seconds the domain has actually been stepping.
            if (c.was_active && desc.enabled) rec.active_s += dt;
            c.protected_awake = desc.budget_exempt || rec.pin_awake || !desc.enabled;
            c.gas = desc.enabled && simulationDomainHasGas(desc);

            rec.distance = nearestFocus(foci, desc.bounds_min, desc.bounds_max, nullptr);
            rec.interaction = interactionOverlaps(scene, desc.bounds_min, desc.bounds_max);
            c.distance = rec.distance;

            float wake_r = 0.0f, sleep_r = 0.0f;
            sanitizeRadii(desc, wake_r, sleep_r);
            const float delay = std::isfinite(desc.sleep_delay_s)
                ? std::max(desc.sleep_delay_s, 0.0f) : 0.0f;

            bool signal = false; // awake-justifying right now
            if (desc.runtime_policy == DomainRuntimePolicy::AlwaysActive || !desc.enabled) {
                c.want = true;
                c.mandatory = true;
                c.want_reason = Reason::AlwaysActive;
                rec.pin_awake = rec.pin_asleep = false;
                signal = true;
            } else if (rec.interaction) {
                c.want = true;
                c.mandatory = true;
                c.want_reason = Reason::Interaction;
                rec.pin_asleep = false;
                signal = true;
            } else if (rec.pin_awake) {
                c.want = true;
                c.mandatory = true;
                c.want_reason = Reason::ExplicitWake;
                signal = true;
            } else if (rec.pin_asleep) {
                c.want = false;
                c.want_reason = Reason::ExplicitSleep;
            } else if (desc.runtime_policy == DomainRuntimePolicy::Manual) {
                c.want = false;
                c.want_reason = Reason::ManualIdle;
            } else { // Proximity
                if (rec.distance <= wake_r) {
                    c.want = true;
                    c.want_reason = Reason::Proximity;
                    rec.far_s = 0.0f;
                    signal = true;
                } else if (rec.fresh && rec.distance > sleep_r) {
                    // First sight of a far domain: asleep from the first tick,
                    // not after sleep_delay_s of stepping something nobody sees.
                    c.want = false;
                    c.want_reason = Reason::OutOfRange;
                    rec.far_s = delay;
                } else if (c.was_active) {
                    if (rec.distance > sleep_r) {
                        rec.far_s += dt;
                        c.want = rec.far_s < delay;
                    } else {
                        rec.far_s = 0.0f; // hysteresis band: keep the state
                        c.want = true;
                    }
                    c.want_reason = c.want ? Reason::Proximity : Reason::OutOfRange;
                } else {
                    c.want = false;
                    c.want_reason = Reason::OutOfRange;
                }
            }
            rec.idle_s = signal ? 0.0f : rec.idle_s + dt;
            rec.fresh = false;

            // O7 lifetime: a domain that has stepped for max_lifetime_s freezes
            // (Asleep keeps buffers and particles, so the last state keeps rendering).
            // Overrides every wake reason except an explicit wake, which resets
            // the clock (requestWake).
            const float max_life = std::isfinite(desc.max_lifetime_s) ? desc.max_lifetime_s : 0.0f;
            c.expired = desc.enabled && max_life > 0.0f && rec.active_s >= max_life;
            if (c.expired) {
                c.want = false;
                c.mandatory = false;
                c.want_reason = Reason::LifetimeExpired;
            }
            // Slept-by-us domains look 15% farther when ordering, so two domains at
            // similar distances do not trade places every frame.
            c.sort_distance = c.distance * ((rec.budget_slept || rec.gas_capped) ? 1.15f : 1.0f);
            candidates.push_back(c);
        }
    }

    // ---- limit: mandatory (AlwaysActive / interaction / pinned) first, then
    // the rest by priority, then proximity, already-active winning ties. ------
    const int max_active = effectiveMaxActive();
    int mandatory = 0;
    std::vector<Candidate*> optional;
    for (auto& c : candidates) {
        if (!c.want) continue;
        if (c.mandatory) ++mandatory;
        else optional.push_back(&c);
    }
    std::sort(optional.begin(), optional.end(), [](const Candidate* a, const Candidate* b) {
        if (a->priority != b->priority) return a->priority > b->priority;
        if (a->was_active != b->was_active) return a->was_active;
        return a->distance < b->distance;
    });
    g_over_limit = max_active > 0 && mandatory > max_active;
    if (max_active > 0) {
        const int allowed = std::max(max_active - mandatory, 0);
        for (std::size_t i = static_cast<std::size_t>(allowed); i < optional.size(); ++i) {
            optional[i]->want = false;
            optional[i]->want_reason = Reason::BudgetLimit;
        }
    }

    // ---- O7 gas cap: only max_active_gas_domains gas domains keep stepping;
    // the nearest / highest priority stay. Exempt domains always stay (and count).
    if (g_max_active_gas > 0) {
        std::vector<Candidate*> gas;
        int exempt_gas = 0;
        for (auto& c : candidates) {
            if (!c.want || !c.gas) continue;
            if (c.protected_awake) ++exempt_gas;
            else gas.push_back(&c);
        }
        std::sort(gas.begin(), gas.end(), [](const Candidate* a, const Candidate* b) {
            if (a->priority != b->priority) return a->priority > b->priority;
            return a->sort_distance < b->sort_distance;
        });
        const std::size_t allowed =
            static_cast<std::size_t>(std::max(g_max_active_gas - exempt_gas, 0));
        for (std::size_t i = allowed; i < gas.size(); ++i) {
            gas[i]->want = false;
            gas[i]->gas_capped = true;
            gas[i]->want_reason = Reason::GasCap;
        }
    }

    // ---- O7 measured budget: sample the step cost, move the sleep level, then
    // sleep that many unprotected domains (lowest priority, then farthest).
    {
        const float budget_ms = effectiveBudgetMs();
        const bool enforce = g_budget_enforce && budget_ms > 0.0f;
        g_budget_enforced_now = enforce;
        sampleCost(budget_ms);
        std::vector<Candidate*> eligible;
        int protected_active = 0;
        for (auto& c : candidates) {
            if (!c.want) continue;
            if (c.protected_awake) ++protected_active;
            else eligible.push_back(&c);
        }
        // Keep at least one domain stepping when nothing is protected.
        const int max_level = std::max(
            static_cast<int>(eligible.size()) - (protected_active > 0 ? 0 : 1), 0);
        updateBudgetLevel(enforce, budget_ms, max_level);
        const int level = std::min(g_budget_level, max_level);
        if (enforce && level > 0) {
            std::sort(eligible.begin(), eligible.end(),
                [](const Candidate* a, const Candidate* b) {
                    if (a->priority != b->priority) return a->priority < b->priority;
                    return a->sort_distance > b->sort_distance;
                });
            for (int i = 0; i < level; ++i) {
                eligible[static_cast<std::size_t>(i)]->want = false;
                eligible[static_cast<std::size_t>(i)]->budget_slept = true;
                eligible[static_cast<std::size_t>(i)]->want_reason = Reason::SimBudget;
            }
        }
    }

    // ---- apply -----------------------------------------------------------
    int active_count = 0;
    for (const auto& c : candidates) {
        auto& runtime = *scene.particle_systems[c.system].runtime;
        auto& slot = runtime.gridDomainRuntimeSlots()[c.domain];
        auto& rec = records()[c.system][c.domain];
        const auto& desc = runtime.gridDomains()[c.domain];
        rec.expired = c.expired;
        rec.budget_slept = c.budget_slept;
        rec.gas_capped = c.gas_capped;
        if (c.want) {
            slot.state = DomainRuntimeState::Active;
            rec.asleep_s = 0.0f;
            rec.reason = c.want_reason;
            ++active_count;
        } else {
            if (slot.state == DomainRuntimeState::Active) {
                slot.state = DomainRuntimeState::Asleep;
                rec.asleep_s = 0.0f;
            } else {
                rec.asleep_s += dt;
            }
            rec.reason = c.want_reason;
            if (slot.state == DomainRuntimeState::Asleep && desc.dormant_after_s > 0.0f &&
                rec.asleep_s >= desc.dormant_after_s) {
                slot.state = DomainRuntimeState::Dormant;
            }
            // Expired + release_on_expire: Dormant makes the step loop give the
            // GPU buffers back (particles are synced to the host first).
            if (c.expired && desc.release_on_expire) {
                slot.state = DomainRuntimeState::Dormant;
            }
        }
    }
    g_last_active = active_count;
}

// ---------------------------------------------------------------------------
// Control surface
// ---------------------------------------------------------------------------

namespace {

bool findDomain(SceneData& scene, const std::string& name, std::size_t& system,
                std::size_t& domain, std::string& error) {
    if (name.empty()) {
        error = "domain name is required";
        return false;
    }
    for (std::size_t s = 0; s < scene.particle_systems.size(); ++s) {
        auto& entry = scene.particle_systems[s];
        if (!entry.runtime) continue;
        const auto& domains = entry.runtime->gridDomains();
        for (std::size_t d = 0; d < domains.size(); ++d) {
            if (domains[d].name == name) {
                system = s;
                domain = d;
                return true;
            }
        }
    }
    error = "no simulation domain named '" + name + "'";
    return false;
}

} // namespace

int pressureCheckInterval() {
    if (g_override_pressure_check_interval > 0) {
        return g_override_pressure_check_interval;
    }
    // Sweep across {4, 8, 12, 16, 24} on GameMixed64 and matter4emiter showed
    // stride 8 minimizes both total wall time and wasted CG iterations; runtime
    // callers can still override 1..64 via sim.runtime_config pressure_check_interval.
    return 8;
}

int maxLiveSubsteps() {
    syncTier();
    if (g_override_max_live_substeps >= 0) {
        return g_override_max_live_substeps;
    }
    if (!isLiveGameRuntime()) {
        return 0;
    }
    return tierDefaults(AppRuntime::currentQualityTier()).max_live_substeps;
}

bool gpuResidentEnabled() {
    if (g_override_gpu_resident >= 0) {
        return g_override_gpu_resident != 0;
    }
    return isLiveGameRuntime();
}

nlohmann::json configJson() {
    syncTier();
    const auto tier = AppRuntime::currentQualityTier();
    const auto defaults = tierDefaults(tier);
    return {{"tier", AppRuntime::qualityTierName(tier)},
            {"max_active_domains", effectiveMaxActive()},
            {"sim_budget_ms", effectiveBudgetMs()},
            {"budget_enforce", g_budget_enforce},
            {"max_active_gas_domains", g_max_active_gas},
            {"pressure_check_interval", g_override_pressure_check_interval},
            {"effective_pressure_check_interval", pressureCheckInterval()},
            {"max_live_substeps", g_override_max_live_substeps >= 0
                ? g_override_max_live_substeps : maxLiveSubsteps()},
            {"effective_max_live_substeps", maxLiveSubsteps()},
            {"max_live_substeps_overridden", g_override_max_live_substeps >= 0},
            {"tier_default_max_live_substeps", defaults.max_live_substeps},
            {"gpu_resident", gpuResidentEnabled()},
            {"gpu_resident_overridden", g_override_gpu_resident >= 0},
            {"tier_default_max_active_domains", defaults.max_active},
            {"tier_default_sim_budget_ms", defaults.budget_ms},
            {"max_active_domains_overridden", g_override_max_active >= 0},
            {"sim_budget_ms_overridden", g_override_budget_ms >= 0.0f}};
}

bool applyConfig(const nlohmann::json& patch, std::string& error) {
    if (!patch.is_object()) {
        error = "config patch must be an object";
        return false;
    }
    int max_active = g_override_max_active;
    float budget = g_override_budget_ms;
    int check_interval = g_override_pressure_check_interval;
    int live_substeps = g_override_max_live_substeps;
    int gpu_resident = g_override_gpu_resident;
    bool enforce = g_budget_enforce;
    int max_gas = g_max_active_gas;
    bool reset = false;
    for (auto it = patch.begin(); it != patch.end(); ++it) {
        const std::string& key = it.key();
        const auto& value = it.value();
        if (key == "max_active_domains") {
            if (!value.is_number_integer() || value.get<long long>() < 0 ||
                value.get<long long>() > 4096) {
                error = "max_active_domains must be an integer in [0,4096] (0 = unlimited)";
                return false;
            }
            max_active = static_cast<int>(value.get<long long>());
        } else if (key == "sim_budget_ms") {
            if (!value.is_number() || !std::isfinite(value.get<double>()) ||
                value.get<double>() < 0.0 || value.get<double>() > 1.0e6) {
                error = "sim_budget_ms must be a finite number >= 0 (0 = unlimited)";
                return false;
            }
            budget = static_cast<float>(value.get<double>());
        } else if (key == "pressure_check_interval") {
            if (!value.is_number_integer() || value.get<long long>() < 0 ||
                value.get<long long>() > 64) {
                error = "pressure_check_interval must be an integer in [0,64] (0 = auto)";
                return false;
            }
            check_interval = static_cast<int>(value.get<long long>());
        } else if (key == "max_live_substeps") {
            if (!value.is_number_integer() || value.get<long long>() < -1 ||
                value.get<long long>() > 256) {
                error = "max_live_substeps must be an integer in [-1,256] (-1 = auto, 0 = uncapped)";
                return false;
            }
            live_substeps = static_cast<int>(value.get<long long>());
        } else if (key == "gpu_resident") {
            if (!value.is_boolean()) {
                error = "gpu_resident must be a boolean";
                return false;
            }
            gpu_resident = value.get<bool>() ? 1 : 0;
        } else if (key == "budget_enforce") {
            if (!value.is_boolean()) {
                error = "budget_enforce must be a boolean";
                return false;
            }
            enforce = value.get<bool>();
        } else if (key == "max_active_gas_domains") {
            if (!value.is_number_integer() || value.get<long long>() < 0 ||
                value.get<long long>() > 4096) {
                error = "max_active_gas_domains must be an integer in [0,4096] (0 = unlimited)";
                return false;
            }
            max_gas = static_cast<int>(value.get<long long>());
        } else if (key == "reset_to_tier_defaults") {
            if (!value.is_boolean()) {
                error = "reset_to_tier_defaults must be a boolean";
                return false;
            }
            reset = value.get<bool>();
        } else {
            error = "unknown runtime config field: " + key;
            return false;
        }
    }
    if (reset) {
        g_override_max_active = -1;
        g_override_budget_ms = -1.0f;
        g_override_pressure_check_interval = 0;
        g_override_max_live_substeps = -1;
        g_override_gpu_resident = -1;
        g_budget_enforce = true;
        g_max_active_gas = 0;
    } else {
        g_budget_enforce = enforce;
        g_max_active_gas = max_gas;
        g_override_max_active = max_active;
        g_override_budget_ms = budget;
        g_override_pressure_check_interval = check_interval;
        g_override_max_live_substeps = live_substeps;
        g_override_gpu_resident = gpu_resident;
    }
    return true;
}

bool requestWake(SceneData& scene, const std::string& domain, std::string& error) {
    std::size_t s = 0, d = 0;
    if (!findDomain(scene, domain, s, d, error)) return false;
    auto& runtime = *scene.particle_systems[s].runtime;
    auto& recs = recsFor(s, runtime);
    recs[d].pin_awake = true;
    recs[d].pin_asleep = false;
    recs[d].reason = Reason::ExplicitWake;
    // An explicit wake restarts the lifetime clock (and thus un-expires).
    recs[d].active_s = 0.0f;
    recs[d].expired = false;
    runtime.gridDomainRuntimeSlots()[d].state = DomainRuntimeState::Active;
    return true;
}

bool requestSleep(SceneData& scene, const std::string& domain, std::string& error) {
    std::size_t s = 0, d = 0;
    if (!findDomain(scene, domain, s, d, error)) return false;
    auto& runtime = *scene.particle_systems[s].runtime;
    if (runtime.gridDomains()[d].runtime_policy == DomainRuntimePolicy::AlwaysActive) {
        error = "domain '" + domain + "' has runtime_policy always_active and is never slept; "
                "set its policy to proximity or manual first (sim.domain_policy)";
        return false;
    }
    auto& recs = recsFor(s, runtime);
    recs[d].pin_asleep = true;
    recs[d].pin_awake = false;
    recs[d].reason = Reason::ExplicitSleep;
    // The state flips at the next tick: only a live runtime schedules, and the
    // editor path must not be put to sleep from outside it.
    return true;
}

bool requestDormant(SceneData& scene, const std::string& domain, bool force_manual,
                    std::string& error) {
    std::size_t s = 0, d = 0;
    if (!findDomain(scene, domain, s, d, error)) return false;
    auto& runtime = *scene.particle_systems[s].runtime;
    auto& desc = runtime.gridDomains()[d];
    if (desc.runtime_policy == DomainRuntimePolicy::AlwaysActive) {
        if (!force_manual) {
            error = "domain '" + domain + "' has runtime_policy always_active and is never "
                    "dormant; set its policy to proximity or manual first (sim.domain_policy)";
            return false;
        }
        desc.runtime_policy = DomainRuntimePolicy::Manual;
    }
    auto& recs = recsFor(s, runtime);
    recs[d].pin_asleep = true;
    recs[d].pin_awake = false;
    recs[d].reason = Reason::ExplicitSleep;
    recs[d].asleep_s = std::max(recs[d].asleep_s, std::max(desc.dormant_after_s, 1.0f));
    auto& slots = runtime.gridDomainRuntimeSlots();
    if (d < slots.size()) {
        slots[d].state = DomainRuntimeState::Dormant;
    }
    runtime.releaseGridDomainBuffers(d, &scene.getSimulationWorld().compute());
    return true;
}

const char* policyName(int policy) {
    switch (static_cast<DomainRuntimePolicy>(policy)) {
    case DomainRuntimePolicy::Proximity: return "proximity";
    case DomainRuntimePolicy::Manual: return "manual";
    default: return "always_active";
    }
}

bool parsePolicy(const std::string& name, int& out) {
    if (name == "always_active") out = static_cast<int>(DomainRuntimePolicy::AlwaysActive);
    else if (name == "proximity") out = static_cast<int>(DomainRuntimePolicy::Proximity);
    else if (name == "manual") out = static_cast<int>(DomainRuntimePolicy::Manual);
    else return false;
    return true;
}

nlohmann::json policyToJson(const SimulationGridDomainDesc& desc) {
    return {{"policy", policyName(static_cast<int>(desc.runtime_policy))},
            {"wake_radius_m", desc.wake_radius_m},
            {"sleep_radius_m", desc.sleep_radius_m},
            {"sleep_delay_s", desc.sleep_delay_s},
            {"dormant_after_s", desc.dormant_after_s},
            {"priority", desc.runtime_priority},
            {"budget_exempt", desc.budget_exempt},
            {"max_lifetime_s", desc.max_lifetime_s},
            {"release_on_expire", desc.release_on_expire}};
}

bool applyPolicyJson(SimulationGridDomainDesc& desc, const nlohmann::json& patch,
                     std::string& error) {
    if (!patch.is_object()) {
        error = "policy patch must be an object";
        return false;
    }
    SimulationGridDomainDesc work;
    work.runtime_policy = desc.runtime_policy;
    work.wake_radius_m = desc.wake_radius_m;
    work.sleep_radius_m = desc.sleep_radius_m;
    work.sleep_delay_s = desc.sleep_delay_s;
    work.dormant_after_s = desc.dormant_after_s;
    work.runtime_priority = desc.runtime_priority;
    work.budget_exempt = desc.budget_exempt;
    work.max_lifetime_s = desc.max_lifetime_s;
    work.release_on_expire = desc.release_on_expire;
    const auto number = [&](const char* key, float lo, float hi, float& out) {
        if (!patch.contains(key)) return true;
        const auto& v = patch[key];
        if (!v.is_number() || !std::isfinite(v.get<double>()) || v.get<double>() < lo ||
            v.get<double>() > hi) {
            error = std::string(key) + " must be a finite number in [" + std::to_string(lo) +
                    ", " + std::to_string(hi) + "]";
            return false;
        }
        out = static_cast<float>(v.get<double>());
        return true;
    };
    for (auto it = patch.begin(); it != patch.end(); ++it) {
        const std::string& key = it.key();
        if (key != "policy" && key != "wake_radius_m" && key != "sleep_radius_m" &&
            key != "sleep_delay_s" && key != "dormant_after_s" && key != "priority" &&
            key != "budget_exempt" && key != "max_lifetime_s" &&
            key != "release_on_expire" && key != "domain") {
            error = "unknown domain policy field: " + key;
            return false;
        }
    }
    if (patch.contains("policy")) {
        int parsed = 0;
        if (!patch["policy"].is_string() ||
            !parsePolicy(patch["policy"].get<std::string>(), parsed)) {
            error = "policy must be one of: always_active, proximity, manual";
            return false;
        }
        work.runtime_policy = static_cast<DomainRuntimePolicy>(parsed);
    }
    if (!number("wake_radius_m", 0.0f, 1.0e6f, work.wake_radius_m) ||
        !number("sleep_radius_m", 0.0f, 1.0e6f, work.sleep_radius_m) ||
        !number("sleep_delay_s", 0.0f, 1.0e5f, work.sleep_delay_s) ||
        !number("dormant_after_s", 0.0f, 1.0e6f, work.dormant_after_s) ||
        !number("max_lifetime_s", 0.0f, 1.0e7f, work.max_lifetime_s)) {
        return false;
    }
    for (const char* key : {"budget_exempt", "release_on_expire"}) {
        if (patch.contains(key) && !patch[key].is_boolean()) {
            error = std::string(key) + " must be a boolean";
            return false;
        }
    }
    if (patch.contains("budget_exempt")) work.budget_exempt = patch["budget_exempt"].get<bool>();
    if (patch.contains("release_on_expire")) {
        work.release_on_expire = patch["release_on_expire"].get<bool>();
    }
    if (patch.contains("priority")) {
        const auto& v = patch["priority"];
        if (!v.is_number_integer() || v.get<long long>() < -1000000 ||
            v.get<long long>() > 1000000) {
            error = "priority must be an integer in [-1000000, 1000000]";
            return false;
        }
        work.runtime_priority = static_cast<int>(v.get<long long>());
    }
    if (!(work.sleep_radius_m > work.wake_radius_m)) {
        error = "sleep_radius_m must be greater than wake_radius_m (hysteresis)";
        return false;
    }
    desc.runtime_policy = work.runtime_policy;
    desc.wake_radius_m = work.wake_radius_m;
    desc.sleep_radius_m = work.sleep_radius_m;
    desc.sleep_delay_s = work.sleep_delay_s;
    desc.dormant_after_s = work.dormant_after_s;
    desc.runtime_priority = work.runtime_priority;
    desc.budget_exempt = work.budget_exempt;
    desc.max_lifetime_s = work.max_lifetime_s;
    desc.release_on_expire = work.release_on_expire;
    return true;
}

bool domainPolicy(SceneData& scene, const std::string& domain, const nlohmann::json& patch,
                  nlohmann::json& out, std::string& error) {
    std::size_t s = 0, d = 0;
    if (!findDomain(scene, domain, s, d, error)) return false;
    auto& desc = scene.particle_systems[s].runtime->gridDomains()[d];
    const bool has_fields = patch.is_object() &&
        std::any_of(patch.begin(), patch.end(),
                    [](const nlohmann::json&) { return true; }) &&
        !(patch.size() == 1 && patch.contains("domain"));
    if (has_fields && !applyPolicyJson(desc, patch, error)) return false;
    out = policyToJson(desc);
    out["domain"] = desc.name;
    return true;
}

nlohmann::json status(SceneData& scene) {
    std::vector<Focus> foci;
    gatherFocus(scene, foci);
    nlohmann::json domains = nlohmann::json::array();
    nlohmann::json slept_by_budget = nlohmann::json::array();
    nlohmann::json expired_ids = nlohmann::json::array();
    nlohmann::json gas_capped_ids = nlohmann::json::array();
    int active = 0, asleep = 0, dormant = 0;
    for (std::size_t s = 0; s < scene.particle_systems.size(); ++s) {
        auto& entry = scene.particle_systems[s];
        if (!entry.runtime) continue;
        auto& runtime = *entry.runtime;
        auto& slots = runtime.gridDomainRuntimeSlots();
        auto& recs = recsFor(s, runtime);
        const auto& list = runtime.gridDomains();
        for (std::size_t d = 0; d < list.size(); ++d) {
            const auto& desc = list[d];
            std::string nearest;
            const float distance =
                nearestFocus(foci, desc.bounds_min, desc.bounds_max, &nearest);
            switch (slots[d].state) {
            case DomainRuntimeState::Asleep: ++asleep; break;
            case DomainRuntimeState::Dormant: ++dormant; break;
            default: ++active; break;
            }
            nlohmann::json row = policyToJson(desc);
            row["system"] = entry.name;
            row["name"] = desc.name;
            row["index"] = d;
            row["enabled"] = desc.enabled;
            row["state"] = stateName(slots[d].state);
            row["wake_reason"] = reasonName(recs[d].reason);
            row["distance_to_focus"] = distance;
            row["nearest_focus"] = nearest;
            row["interaction_hold"] =
                interactionOverlaps(scene, desc.bounds_min, desc.bounds_max);
            row["steps"] = slots[d].steps;
            row["seconds_idle"] = recs[d].idle_s;
            row["seconds_asleep"] =
                slots[d].state == DomainRuntimeState::Active ? 0.0f : recs[d].asleep_s;
            row["pinned_awake"] = recs[d].pin_awake;
            row["pinned_asleep"] = recs[d].pin_asleep;
            // none | settled (natural: range, manual, pin, max_active) | budget |
            // lifetime | gas_cap. The first three are the O7 enforcement verdicts.
            const char* sleep_reason = "none";
            if (slots[d].state != DomainRuntimeState::Active) {
                if (recs[d].expired) sleep_reason = "lifetime";
                else if (recs[d].gas_capped) sleep_reason = "gas_cap";
                else if (recs[d].budget_slept) sleep_reason = "budget";
                else sleep_reason = "settled";
            }
            row["sleep_reason"] = sleep_reason;
            row["lifetime_active_s"] = recs[d].active_s;
            row["expired"] = recs[d].expired;
            if (recs[d].budget_slept) slept_by_budget.push_back(desc.name);
            if (recs[d].expired) expired_ids.push_back(desc.name);
            if (recs[d].gas_capped) gas_capped_ids.push_back(desc.name);
            row["buffers_released"] = slots[d].buffers_released;
            row["particle_owner"] =
                runtime.isDomainDeviceResident(d) ? "device" : "host";
            domains.push_back(std::move(row));
        }
    }
    nlohmann::json focus_list = nlohmann::json::array();
    for (const auto& f : foci) {
        focus_list.push_back({{"source", f.source},
                              {"position", {f.position.x, f.position.y, f.position.z}}});
    }
    nlohmann::json global = configJson();
    rtperf::Section section;
    const bool measured = rtperf::get("simulation.timeline", section);
    const float budget = effectiveBudgetMs();
    global["live"] = g_was_live;
    global["active_count"] = active;
    global["asleep_count"] = asleep;
    global["dormant_count"] = dormant;
    global["over_limit"] = g_over_limit;
    // v1: reported only. Absent measurement is reported as null, never as 0.
    global["last_sim_ms"] = measured ? nlohmann::json(section.last_ms) : nlohmann::json();
    global["over_budget"] = measured && budget > 0.0f && section.last_ms > budget;
    // O7. Cost = host wall time of one sim step (+ submit); null until a step ran.
    global["enforced"] = g_was_live && g_budget_enforced_now;
    global["over_budget_frames"] = g_over_budget_frames;
    global["window_ms"] = g_window_valid ? nlohmann::json(g_window_ms) : nlohmann::json();
    global["window_samples"] = g_window.size();
    global["budget_sleep_level"] = g_budget_level;
    global["slept_by_budget"] = std::move(slept_by_budget);
    global["expired"] = std::move(expired_ids);
    global["gas_capped"] = std::move(gas_capped_ids);
    global["focus_points"] = std::move(focus_list);
    return {{"global", std::move(global)}, {"domains", std::move(domains)}};
}

} // namespace RayTrophiSim::DomainScheduler
