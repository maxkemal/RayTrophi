#include "Physics/SimDomainScheduler.h"

#include "Core/RuntimeFrameStep.h"
#include "Game/GameRuntime.h"
#include "ParticleSimulation.h"
#include "PerfProfile.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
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
    PlaytestStop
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

    // ---- apply -----------------------------------------------------------
    int active_count = 0;
    for (const auto& c : candidates) {
        auto& runtime = *scene.particle_systems[c.system].runtime;
        auto& slot = runtime.gridDomainRuntimeSlots()[c.domain];
        auto& rec = records()[c.system][c.domain];
        const auto& desc = runtime.gridDomains()[c.domain];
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
    } else {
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
            {"priority", desc.runtime_priority}};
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
            key != "domain") {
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
        !number("dormant_after_s", 0.0f, 1.0e6f, work.dormant_after_s)) {
        return false;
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
    global["focus_points"] = std::move(focus_list);
    return {{"global", std::move(global)}, {"domains", std::move(domains)}};
}

} // namespace RayTrophiSim::DomainScheduler
