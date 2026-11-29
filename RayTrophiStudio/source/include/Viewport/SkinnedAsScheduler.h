#pragma once

// Pure scheduling logic for the RayFusion skinned-BLAS refit queue. No Vulkan,
// no backend types: the caller measures each slot (is it in the camera frustum,
// how tall is it on screen) and this decides which slots get the frame's refit
// budget. Keeping it pure is what makes the policy testable without a GPU.
//
// Policy (budgeted mode):
//   1. OVERDUE first: any slot that has been behind its pose for at least
//      maxDeferFrames frames, stalest first. This is the starvation bound and it
//      applies to every slot regardless of visibility -- a character walking
//      back into view is never traced with a pose older than the bound.
//   2. ELIGIBLE next: in-frustum slots whose projected height is at least
//      minScreenPx, largest on screen first, stalest as tie-break.
//   3. Everything else (off-frustum or smaller than minScreenPx) is DEFERRED,
//      not dropped: it ages until rule 1 picks it up. Leftover budget is NOT
//      spent on deferred slots; an off-screen refit still costs a BLAS update
//      plus a TLAS refresh, and spending spare budget on it would make the
//      deferral a no-op exactly in the common one-character scene.
//   Visible-but-over-budget slots are counted separately (deferredBudget).
//
// Known trade-off: an off-screen character can still cast a shadow or appear
// in a reflection inside the view. Its traced pose then updates once per
// maxDeferFrames frames (default 15, ~4 Hz at 60 Hz) instead of every pose.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace Backend {

struct SkinnedAsSlotView {
    bool inFrustum = true;
    // Projected screen height in pixels (bounding-sphere diameter, i.e. an
    // over-estimate). +inf = camera inside the bound or size unknown-but-big.
    float screenPx = std::numeric_limits<float>::infinity();
};

struct SkinnedAsPolicy {
    // 8 px: below this a character is a few pixels of shadow/reflection and a
    // stale pose is not resolvable. Matches the plan's "min_screen_px" knob.
    static constexpr float kDefaultMinScreenPx = 8.0f;
    // Starvation bound in raster frames. 0 disables deferral entirely (every
    // stale slot is immediately overdue, i.e. pure stalest-first).
    static constexpr uint32_t kDefaultMaxDeferFrames = 15;
    static constexpr uint32_t kMaxDeferFramesLimit = 600;

    float minScreenPx = kDefaultMinScreenPx;
    uint32_t maxDeferFrames = kDefaultMaxDeferFrames;
};

// Result of the most recent plan() call.
struct SkinnedAsPlanStats {
    uint32_t stale = 0;              // slots behind their pose at plan time
    uint32_t planned = 0;            // slots handed to the caller
    uint32_t overdue = 0;            // planned (or queued) via the starvation bound
    uint32_t deferredOffscreen = 0;  // stale, not overdue, outside the frustum
    uint32_t deferredSmall = 0;      // stale, not overdue, below minScreenPx
    uint32_t deferredBudget = 0;     // overdue/eligible but past the budget
    // Oldest pose any slot was serving at plan time, in frames since it first
    // went stale. With the policy above it stays <= maxDeferFrames + a few.
    uint64_t maxStalenessFrames = 0;
};

// Cumulative counters (slot-frames). They survive reset() on purpose: reset()
// runs on every AS rebuild, and a counter that silently drops back to zero
// between two IPC reads turns a delta check into a negative number.
struct SkinnedAsTotals {
    uint64_t plans = 0;
    uint64_t planned = 0;
    uint64_t overdue = 0;
    uint64_t deferredOffscreen = 0;
    uint64_t deferredSmall = 0;
    uint64_t deferredBudget = 0;
    uint64_t peakStalenessFrames = 0;
};

class SkinnedAsScheduler {
public:
    static constexpr std::uint64_t kNotStale = UINT64_MAX;

    void reset(std::size_t count, std::uint64_t generation) {
        completed_.assign(count, generation);
        staleSince_.assign(count, kNotStale);
        last_ = {};
    }

    std::size_t size() const { return completed_.size(); }

    // The fast path: a held pose compares two integers per slot.
    bool needsRefit(std::size_t index, std::uint64_t generation) const {
        return completed_[index] != generation;
    }

    void complete(std::size_t index, std::uint64_t generation) {
        completed_[index] = generation;
        staleSince_[index] = kNotStale;
    }

    // desired[i]: generation slot i must reach. views[i]: what the camera sees.
    // frame: monotonically increasing raster frame number. budget: max slots.
    // Returns slot indices in refit order (at most `budget`).
    std::vector<std::size_t> plan(const std::vector<std::uint64_t>& desired,
                                  const std::vector<SkinnedAsSlotView>& views,
                                  std::uint64_t frame,
                                  std::size_t budget,
                                  const SkinnedAsPolicy& policy) {
        struct Candidate {
            std::size_t slot;
            std::uint64_t staleness;
            float screenPx;
        };
        std::vector<Candidate> overdue;
        std::vector<Candidate> eligible;
        SkinnedAsPlanStats stats{};
        const std::size_t count = (std::min)({size(), desired.size(), views.size()});
        const float minPx = policy.minScreenPx > 0.0f ? policy.minScreenPx : 0.0f;
        for (std::size_t slot = 0; slot < count; ++slot) {
            if (!needsRefit(slot, desired[slot])) {
                staleSince_[slot] = kNotStale;
                continue;
            }
            if (staleSince_[slot] == kNotStale || staleSince_[slot] > frame) {
                staleSince_[slot] = frame;
            }
            const std::uint64_t staleness = frame - staleSince_[slot];
            ++stats.stale;
            stats.maxStalenessFrames = (std::max)(stats.maxStalenessFrames, staleness);
            const SkinnedAsSlotView& view = views[slot];
            const Candidate candidate{slot, staleness, view.screenPx};
            if (staleness >= policy.maxDeferFrames) {
                overdue.push_back(candidate);
            } else if (!view.inFrustum) {
                ++stats.deferredOffscreen;
            } else if (!(view.screenPx >= minPx)) {   // NaN counts as small
                ++stats.deferredSmall;
            } else {
                eligible.push_back(candidate);
            }
        }
        std::sort(overdue.begin(), overdue.end(), [](const Candidate& a, const Candidate& b) {
            if (a.staleness != b.staleness) return a.staleness > b.staleness;
            return a.slot < b.slot;
        });
        std::sort(eligible.begin(), eligible.end(), [](const Candidate& a, const Candidate& b) {
            if (a.screenPx != b.screenPx) return a.screenPx > b.screenPx;
            if (a.staleness != b.staleness) return a.staleness > b.staleness;
            return a.slot < b.slot;
        });
        std::vector<std::size_t> order;
        order.reserve((std::min)(budget, overdue.size() + eligible.size()));
        stats.overdue = static_cast<std::uint32_t>(overdue.size());
        for (const auto& c : overdue) {
            if (order.size() >= budget) { ++stats.deferredBudget; continue; }
            order.push_back(c.slot);
        }
        for (const auto& c : eligible) {
            if (order.size() >= budget) { ++stats.deferredBudget; continue; }
            order.push_back(c.slot);
        }
        stats.planned = static_cast<std::uint32_t>(order.size());

        last_ = stats;
        ++totals_.plans;
        totals_.planned += stats.planned;
        totals_.overdue += stats.overdue;
        totals_.deferredOffscreen += stats.deferredOffscreen;
        totals_.deferredSmall += stats.deferredSmall;
        totals_.deferredBudget += stats.deferredBudget;
        totals_.peakStalenessFrames =
            (std::max)(totals_.peakStalenessFrames, stats.maxStalenessFrames);
        return order;
    }

    const SkinnedAsPlanStats& lastPlan() const { return last_; }
    const SkinnedAsTotals& totals() const { return totals_; }

private:
    std::vector<std::uint64_t> completed_;
    std::vector<std::uint64_t> staleSince_;
    SkinnedAsPlanStats last_{};
    SkinnedAsTotals totals_{};
};

// ---------------------------------------------------------------------------
// Backend glue, defined in src/Viewport/RayFusionSceneAS.cpp. Declared here (not
// in VulkanBackend.h) so the status/IPC plumbing does not touch a header that
// half the project includes.
class RayFusionSceneASResources;

// nullptr when there is no scene-AS state yet.
const SkinnedAsScheduler* rayFusionSkinnedAsScheduler(const RayFusionSceneASResources* state);

// Process-wide policy (all viewport backends). Values are clamped on set:
// minScreenPx to [0, 4096], maxDeferFrames to [0, kMaxDeferFramesLimit].
SkinnedAsPolicy skinnedAsPolicy();
void setSkinnedAsPolicy(const SkinnedAsPolicy& policy);

} // namespace Backend
