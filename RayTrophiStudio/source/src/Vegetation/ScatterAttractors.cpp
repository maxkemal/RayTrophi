#include "Vegetation/ScatterAttractors.h"
#include <algorithm>
#include "Vegetation/FloweringState.h"
#include <cmath>

namespace Vegetation {
namespace {
uint64_t cellId(int32_t x, int32_t z) {
    return (uint64_t(uint32_t(x)) << 32) | uint32_t(z);
}
bool equal(const Fauna::Attractor& a, const Fauna::Attractor& b) {
    return a.key == b.key && a.kind == b.kind && a.active == b.active &&
           a.at.x == b.at.x && a.at.y == b.at.y && a.at.z == b.at.z &&
           a.up.x == b.up.x && a.up.y == b.up.y && a.up.z == b.up.z &&
           a.radius == b.radius && a.strength == b.strength && a.capacity == b.capacity;
}
} // namespace

void ScatterAttractors::clear() {
    published_ = 0;
    cells_.clear();
    dirty_ = true;
}

void ScatterAttractors::insert(const Fauna::Attractor& point) {
    if (!point.key.valid()) return;
    const auto cell = LiveWorld::cellAt(point.at.x, point.at.z);
    cells_[cellId(cell.x, cell.z)].push_back(point);
}

void ScatterAttractors::addShore(const Water::ShoreFieldData& field, uint64_t source) {
    const auto& d = field.desc;
    const auto& sd = field.signedDistance;
    if (!source || d.width < 2 || d.height < 2 || sd.size() != size_t(d.width) * d.height ||
        sd.size() > UINT32_MAX / 2 || !(d.worldSizeX > 0 && d.worldSizeZ > 0)) return;
    published_ |= Fauna::kindBit(Fauna::AttractorKind::Shore);
    dirty_ = true;
    // One point per grid edge crossing. Number by original edge, never accepted order.
    for (uint32_t i = 0; i < sd.size(); ++i) {
        const auto x = i % d.width, z = i / d.width;
        for (uint32_t axis = 0; axis < 2; ++axis) {
            if (axis ? z + 1 >= d.height : x + 1 >= d.width) continue;
            const float a = sd[i], b = sd[i + (axis ? d.width : 1)];
            if (!std::isfinite(a) || !std::isfinite(b) || (a < 0) == (b < 0)) continue;
            const float f = a / (a - b);
            Fauna::Attractor point;
            point.kind = Fauna::AttractorKind::Shore;
            point.at = Vec3(d.worldOriginX + (x + (axis ? 0.f : f)) * d.worldSizeX / (d.width - 1),
                            d.waterElevation,
                            d.worldOriginZ + (z + (axis ? f : 0.f)) * d.worldSizeZ / (d.height - 1));
            point.key = {source, LiveWorld::cellAt(point.at.x, point.at.z), i * 2 + axis};
            insert(point);
        }
    }
}

bool ScatterAttractors::update(const Fauna::Viewer& viewer, const LiveWorld::ChangeLedger& ledger,
                                const LiveWorld::ClockSample& clock, bool flowering) {
    const double now = clock.seconds;
    const bool rewind = now < last_;
    last_ = now;
    if (!dirty_ && !clock.jumped && !rewind && ledger_ == &ledger &&
        revision_ == ledger.revision() && season_ == floweringState().revision() && flowering_ == flowering &&
        ((viewer.at.x - viewer_.at.x) * (viewer.at.x - viewer_.at.x) +
         (viewer.at.z - viewer_.at.z) * (viewer.at.z - viewer_.at.z) < 0.0625f) &&
        viewer.ring_m == viewer_.ring_m && (next_ < 0 || now < next_)) return false;

    viewer_ = viewer;
    season_ = floweringState().revision();
    flowering_ = flowering;
    dirty_ = false;
    ledger_ = &ledger;
    revision_ = ledger.revision();
    next_ = -1;
    scratch_.clear();
    sources_.clear();
    const float radius = (std::max)(viewer.ring_m, 0.f) + LiveWorld::kCellMeters;
    const auto lo = LiveWorld::cellAt(viewer.at.x - radius, viewer.at.z - radius);
    const auto hi = LiveWorld::cellAt(viewer.at.x + radius, viewer.at.z + radius);
    for (int x = lo.x; x <= hi.x; ++x) {
        for (int z = lo.z; z <= hi.z; ++z) {
            auto it = cells_.find(cellId(x, z));
            if (it == cells_.end()) continue;
            for (auto point : it->second) {
                ++visits;
                const float dx = point.at.x - viewer.at.x, dz = point.at.z - viewer.at.z;
                if (dx * dx + dz * dz > radius * radius) continue;
                if (point.kind == Fauna::AttractorKind::Flower) {
                    point.active = flowering && floweringState().shown(point.key) &&
                        !ledger.holds(point.key, LiveWorld::ChangeKind::Removed, now) &&
                        !ledger.holds(point.key, LiveWorld::ChangeKind::Depleted, now);
                    if (std::find(sources_.begin(), sources_.end(), point.key.source) == sources_.end()) {
                        sources_.push_back(point.key.source);
                        const double t = ledger.nextTransition(point.key.source, now);
                        if (t >= 0 && (next_ < 0 || t < next_)) next_ = t;
                    }
                }
                scratch_.push_back(point);
            }
        }
    }
    if (known_attractors == published_ &&
        std::equal(points_.begin(), points_.end(), scratch_.begin(), scratch_.end(), equal)) {
        return false;
    }
    known_attractors = published_;
    points_.swap(scratch_);
    ++attractor_revision;
    return true;
}
} // namespace Vegetation
