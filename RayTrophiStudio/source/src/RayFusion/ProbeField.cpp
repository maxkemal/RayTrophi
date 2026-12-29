#include "RayFusion/ProbeField.h"

#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include "ProbePriority.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>

namespace RayFusion {
namespace {
std::atomic<uint64_t> nextFieldId{1};
bool validGrid(const Grid& grid, std::string& error) {
    uint64_t total = 1;
    if (!std::isfinite(grid.spacing) || grid.spacing <= 0 ||
        grid.targetUpdates == 0 || grid.targetUpdates > 1024) {
        error = "spacing must be finite and positive; targetUpdates must be 1..1024";
        return false;
    }
    for (unsigned axis = 0; axis < 3; ++axis) {
        if (grid.counts[axis] == 0 || grid.counts[axis] > 128) {
            error = "each probe grid dimension must be 1..128";
            return false;
        }
        total *= grid.counts[axis];
        const auto lo = grid.minimum[axis];
        const double maxWorldCoordinate = (std::max)(std::abs(static_cast<double>(lo)),
            std::abs(static_cast<double>(lo) + grid.counts[axis])) * grid.spacing;
        if (lo < -1000000000LL || lo > 1000000000LL ||
            !std::isfinite(maxWorldCoordinate) ||
            maxWorldCoordinate > (std::numeric_limits<float>::max)() / 4.0) {
            error = "probe grid world coordinates exceed the supported range";
            return false;
        }
    }
    if (total > 32768) {
        error = "probe grid exceeds the 32768 probe memory bound";
        return false;
    }
    return true;
}
bool validRevision(const Revision& revision, std::string& error) {
    if (!revision.deviceEpoch || !revision.sceneEpoch) {
        error = "nonzero device and scene epochs are required";
        return false;
    }
    return true;
}
bool validPacket(const ProbePacket& packet) {
    for (const auto& texel : packet) {
        for (float value : texel.irradiance)
            if (!std::isfinite(value) || value < 0) return false;
        for (float value : texel.distance)
            if (!std::isfinite(value) || value < 0) return false;
        const double mean = texel.distance[0];
        const double mean2 = mean * mean;
        const double second = texel.distance[1];
        if (second + 1e-5 * (std::max)(mean2, 1.0) < mean2) return false;
    }
    return true;
}
} // namespace

bool Revision::operator==(const Revision& rhs) const {
    return deviceEpoch == rhs.deviceEpoch && sceneEpoch == rhs.sceneEpoch &&
        geometry == rhs.geometry && lighting == rhs.lighting;
}

namespace {
// Per-field scheduling state, keyed by field id. It lives here and not in
// ProbeField because ProbeField.h reaches IBackend.h: a new member there
// rebuilds most of the engine.
struct FieldExtras {
    struct Urgent { uint32_t slot; Cell cell; };
    std::deque<Urgent> urgent;            // nearest first, one pass after another
    std::vector<uint64_t> resetSerial;    // ticket serial that must drop history
    // Oldest generation still accepted. A soft refresh does not raise it: work
    // in flight across one is a frame old, not wrong, and rejecting it threw
    // away 28% of the traced probes in a scene where something always moves.
    uint64_t oldestGeneration = 0;
    bool releaseInFlight = false;
    bool hasFocus = false;
    float focus[3]{};
};
std::mutex extrasMutex;
std::unordered_map<const ProbeField*, std::shared_ptr<FieldExtras>> extrasByField;

std::shared_ptr<FieldExtras> extrasOf(const ProbeField* field) {
    std::lock_guard<std::mutex> lock(extrasMutex);
    auto& entry = extrasByField[field];
    if (!entry) entry = std::make_shared<FieldExtras>();
    return entry;
}
void resetExtras(const ProbeField* field, uint64_t generation) {
    std::lock_guard<std::mutex> lock(extrasMutex);
    auto fresh = std::make_shared<FieldExtras>();
    fresh->oldestGeneration = generation;
    extrasByField[field] = std::move(fresh);
}
} // namespace

// The constructor also clears what a destroyed field at this address left behind.
ProbeField::ProbeField() : m_fieldId(nextFieldId.fetch_add(1, std::memory_order_relaxed)) {
    resetExtras(this, 0);
}

uint32_t prioritizeProbes(const ProbeField& field, const float center[3], float radius,
                          uint32_t passes) {
    const Grid& grid = field.grid();
    if (field.stats().total == 0u || !(radius > 0.0f) || !(grid.spacing > 0.0f)) return 0u;
    std::vector<std::pair<float, FieldExtras::Urgent>> hits;
    for (uint32_t z = 0; z < grid.counts[2]; ++z)
        for (uint32_t y = 0; y < grid.counts[1]; ++y)
            for (uint32_t x = 0; x < grid.counts[0]; ++x) {
                const Cell cell{grid.minimum[0] + x, grid.minimum[1] + y, grid.minimum[2] + z};
                float d2 = 0.0f;
                for (int axis = 0; axis < 3; ++axis) {
                    const float d = (static_cast<float>(cell[axis]) + 0.5f) * grid.spacing - center[axis];
                    d2 += d * d;
                }
                if (d2 <= radius * radius) hits.push_back({d2, {field.slotIndex(cell), cell}});
            }
    std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first < b.first : a.second.slot < b.second.slot;
    });
    const auto extras = extrasOf(&field);
    // A later change supersedes what is still queued for the same probes.
    std::unordered_set<uint32_t> again;
    for (const auto& hit : hits) again.insert(hit.second.slot);
    auto& queue = extras->urgent;
    queue.erase(std::remove_if(queue.begin(), queue.end(),
        [&](const auto& u) { return again.count(u.slot) != 0u; }), queue.end());
    for (uint32_t pass = 0; pass < passes; ++pass)
        for (const auto& hit : hits) queue.push_back(hit.second);
    return static_cast<uint32_t>(hits.size());
}

void releaseProbeInFlight(const ProbeField& field) { extrasOf(&field)->releaseInFlight = true; }

void setProbeFocus(const ProbeField& field, const float point[3]) {
    const auto extras = extrasOf(&field);
    for (int axis = 0; axis < 3; ++axis) extras->focus[axis] = point[axis];
    extras->hasFocus = true;
}

Budget budgetForQuality(const std::string& quality) {
    // Async ring-buffered GPU trace costs ~0.09-0.32 ms for 16-64 probes/frame.
    // Keep auto/balanced responsive (~32 probes/f -> <2 s full fill, <0.1 s walk
    // refill) instead of starving at 5 probes/f under the 192-ray bounce budget.
    if (quality == "performance") return {32, 16, 4096};
    if (quality == "quality") return {128, 48, 12288};
    if (quality == "full") return {256, 64, 16384};
    return {64, 32, 8192}; // auto and balanced
}

bool ProbeField::configure(const Grid& grid, Revision revision, std::string& error) {
    error.clear();
    if (!validGrid(grid, error) || !validRevision(revision, error)) return false;
    // Allocate before mutating so allocation failure leaves the old field intact.
    std::vector<Slot> slots(std::size_t(grid.counts[0]) * grid.counts[1] * grid.counts[2]);
    m_grid = grid;
    m_revision = revision;
    m_slots.swap(slots);
    ++m_generation;
    m_cursor = 0;
    m_accepted = m_rejected = 0;
    resetExtras(this, m_generation);
    assignCells(true);
    return true;
}

uint32_t ProbeField::slotFor(const Cell& cell) const {
    uint32_t coords[3];
    for (unsigned a = 0; a < 3; ++a) {
        const int64_t n = m_grid.counts[a];
        coords[a] = static_cast<uint32_t>((cell[a] % n + n) % n);
    }
    return (coords[2] * m_grid.counts[1] + coords[1]) * m_grid.counts[0] + coords[0];
}

bool ProbeField::contains(const Cell& cell) const {
    if (m_slots.empty()) return false;
    for (unsigned a = 0; a < 3; ++a)
        if (cell[a] < m_grid.minimum[a] ||
            cell[a] >= m_grid.minimum[a] + m_grid.counts[a]) return false;
    return true;
}

void ProbeField::assignCells(bool clearAll) {
    for (uint32_t z = 0; z < m_grid.counts[2]; ++z)
        for (uint32_t y = 0; y < m_grid.counts[1]; ++y)
            for (uint32_t x = 0; x < m_grid.counts[0]; ++x) {
                const Cell cell{m_grid.minimum[0] + x, m_grid.minimum[1] + y,
                                m_grid.minimum[2] + z};
                auto& slot = m_slots[slotFor(cell)];
                if (clearAll || slot.cell != cell) {
                    slot = {};
                    slot.cell = cell;
                }
            }
}

bool ProbeField::scroll(const Cell& minimum, std::string& error) {
    error.clear();
    if (m_slots.empty()) { error = "probe field is not configured"; return false; }
    Grid next = m_grid;
    next.minimum = minimum;
    if (!validGrid(next, error)) return false;
    m_grid = next;
    // Tickets for retained world cells remain valid. Recycled slots reject old
    // tickets by cell + serial, including an out-and-back camera movement.
    assignCells(false);
    return true;
}

bool ProbeField::invalidate(Revision revision, std::string& error) {
    error.clear();
    if (m_slots.empty()) { error = "probe field is not configured"; return false; }
    if (!validRevision(revision, error)) return false;
    if (revision == m_revision) return true;
    m_revision = revision;
    ++m_generation;
    m_cursor = 0;
    resetExtras(this, m_generation);
    assignCells(true);
    return true;
}

bool ProbeField::refresh(Revision revision, std::string& error) {
    error.clear();
    if (m_slots.empty()) { error = "probe field is not configured"; return false; }
    if (!validRevision(revision, error)) return false;
    if (revision == m_revision) return true;
    m_revision = revision;
    ++m_generation;   // outstanding tickets still land, but do not count as done
    // The cursor is NOT reset: a refresh that fires every frame must keep
    // sweeping forward, not restart at slot 0 and starve the rest.
    for (auto& slot : m_slots) {
        slot.updates = 0;
    }
    return true;
}

std::vector<Ticket> ProbeField::schedule(const Budget& budget) {
    std::vector<Ticket> batch;
    if (m_slots.empty() || !budget.raysPerProbe) return batch;
    const auto count = static_cast<uint32_t>(m_slots.size());
    const uint32_t limit = (std::min)({budget.maxProbes, budget.maxRays / budget.raysPerProbe, count});
    batch.reserve(limit);
    const auto extras = extrasOf(this);
    if (extras->releaseInFlight) {
        for (auto& slot : m_slots) slot.inFlight = false;
        extras->releaseInFlight = false;
    }
    extras->resetSerial.resize(count, 0u);

    // Pass 0: probes around a light that just changed. They take up to three
    // quarters of the SAME budget, so the frame costs what it did before and
    // the sweep below never stops.
    const uint32_t urgentLimit = (std::max)(1u, limit - limit / 4u);
    while (!extras->urgent.empty() && batch.size() < urgentLimit) {
        const auto next = extras->urgent.front();
        if (next.slot < count && m_slots[next.slot].cell == next.cell) {
            auto& slot = m_slots[next.slot];
            if (slot.inFlight) break;   // its second pass needs the first one back
            slot.serial = ++m_serial;
            slot.inFlight = true;
            extras->resetSerial[next.slot] = slot.serial;
            batch.push_back({m_fieldId, m_generation, slot.serial, next.slot, slot.cell, m_revision});
        }
        extras->urgent.pop_front();
    }

    // Pass 1: prioritize newly exposed / never-traced (!valid) cells so camera
    // scrolling fills the leading edge immediately instead of waiting behind
    // soft refreshes of already-valid probes.
    const auto take = [&](uint32_t index) {
        auto& slot = m_slots[index];
        slot.serial = ++m_serial;
        slot.inFlight = true;
        batch.push_back({m_fieldId, m_generation, slot.serial, index, slot.cell, m_revision});
    };
    const auto due = [&](uint32_t index) {
        const auto& slot = m_slots[index];
        return !slot.valid && !slot.inFlight && slot.updates < m_grid.targetUpdates;
    };
    if (extras->hasFocus && batch.size() < limit) {
        std::vector<std::pair<float, uint32_t>> holes;
        for (uint32_t index = 0; index < count; ++index) {
            if (!due(index)) continue;
            float d2 = 0.0f;
            for (int axis = 0; axis < 3; ++axis) {
                const float d = (static_cast<float>(m_slots[index].cell[axis]) + 0.5f) *
                                    m_grid.spacing - extras->focus[axis];
                d2 += d * d;
            }
            holes.push_back({d2, index});
        }
        const size_t n = (std::min)(holes.size(), static_cast<size_t>(limit - batch.size()));
        std::partial_sort(holes.begin(), holes.begin() + n, holes.end());
        for (size_t i = 0; i < n; ++i) take(holes[i].second);
    } else {
        for (uint32_t scanned = 0; scanned < count && batch.size() < limit; ++scanned) {
            const uint32_t index = (m_cursor + scanned) % count;
            if (due(index)) take(index);
        }
    }

    // Pass 2: sweep remaining budget across already-valid slots due for refresh,
    // advancing m_cursor so repeated soft refreshes cover the entire grid.
    for (uint32_t scanned = 0; scanned < count && batch.size() < limit; ++scanned) {
        const uint32_t index = m_cursor;
        m_cursor = (m_cursor + 1) % count;
        auto& slot = m_slots[index];
        if (!slot.valid || slot.inFlight || slot.updates >= m_grid.targetUpdates) continue;
        slot.serial = ++m_serial;
        slot.inFlight = true;
        batch.push_back({m_fieldId, m_generation, slot.serial, index, slot.cell, m_revision});
    }
    return batch;
}

bool ProbeField::matches(const Ticket& ticket) const {
    if (ticket.field != m_fieldId || ticket.generation > m_generation ||
        ticket.generation < extrasOf(this)->oldestGeneration ||
        (ticket.generation == m_generation && !(ticket.revision == m_revision)) ||
        ticket.slot >= m_slots.size()) return false;
    const auto& slot = m_slots[ticket.slot];
    return slot.inFlight && slot.cell == ticket.cell && slot.serial == ticket.serial;
}

bool ProbeField::publish(const Ticket& ticket, const ProbePacket& packet,
                         float historyWeight, std::string& error) {
    error.clear();
    if (!matches(ticket)) {
        ++m_rejected;
        error = "stale, cancelled or already completed probe ticket";
        return false;
    }
    if (!std::isfinite(historyWeight) || historyWeight < 0 || historyWeight > 0.98f ||
        !validPacket(packet)) {
        ++m_rejected;
        error = "invalid radiance, distance moments or history weight; packet was not published";
        return false;
    }
    auto& slot = m_slots[ticket.slot];
    const auto extras = extrasOf(this);
    const bool dropHistory = ticket.slot < extras->resetSerial.size() &&
        extras->resetSerial[ticket.slot] == ticket.serial;
    const float history = slot.valid && !dropHistory ? historyWeight : 0.0f;
    for (uint32_t t = 0; t < kProbeTexels; ++t)
        for (unsigned c = 0; c < 4; ++c) {
            slot.packet[t].irradiance[c] = history * slot.packet[t].irradiance[c] +
                (1.0f - history) * packet[t].irradiance[c];
            slot.packet[t].distance[c] = history * slot.packet[t].distance[c] +
                (1.0f - history) * packet[t].distance[c];
        }
    // Measured before the last soft refresh: usable, but the slot is still due.
    if (ticket.generation == m_generation) ++slot.updates;
    slot.valid = true;
    slot.inFlight = false;
    ++m_accepted;
    return true;
}

bool ProbeField::cancel(const Ticket& ticket) {
    if (!matches(ticket)) return false;
    m_slots[ticket.slot].inFlight = false;
    return true;
}

const ProbePacket* ProbeField::lookup(const Cell& cell) const {
    if (!contains(cell)) return nullptr;
    const auto& slot = m_slots[slotFor(cell)];
    return slot.valid && slot.cell == cell ? &slot.packet : nullptr;
}

Stats ProbeField::stats() const {
    Stats out;
    out.total = static_cast<uint32_t>(m_slots.size());
    out.accepted = m_accepted;
    out.rejected = m_rejected;
    for (const auto& slot : m_slots) {
        out.valid += slot.valid ? 1u : 0u;
        out.inFlight += slot.inFlight ? 1u : 0u;
        out.pending += !slot.inFlight && slot.updates < m_grid.targetUpdates ? 1u : 0u;
    }
    return out;
}

float momentVisibility(float mean, float meanSquare, float distance) {
    if (!std::isfinite(mean) || !std::isfinite(meanSquare) || !std::isfinite(distance) ||
        mean < 0 || meanSquare < 0 || distance < 0) return 0;
    if (double(meanSquare) + 1e-5 * (std::max)(double(mean) * mean, 1.0) <
        double(mean) * mean) return 0;
    if (distance <= mean) return 1;
    const double variance = (std::max)(double(meanSquare) - double(mean) * mean, 0.0);
    const double delta = double(distance) - mean;
    const double weight = variance / (variance + delta * delta);
    return static_cast<float>(weight * weight * weight);
}
} // namespace RayFusion
