#include "Regrowth.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace LiveWorld {
namespace {
constexpr double day=86400;
bool valid(const GrowthRule& r) {
    return r.start>=0 && r.start<365 && r.end>=0 && r.end<=365 &&
           r.start!=r.end && r.days>0 && std::isfinite(r.days);
}
double span(const GrowthRule& r) {return r.end>r.start?r.end-r.start:365-r.start+r.end;}
// The integral of the annual growth gate. Works on negative dates too.
double integral(const GrowthRule& r,double date) {
    double cycles=std::floor((date-r.start)/365);
    return cycles*span(r)+std::clamp(date-r.start-cycles*365,0.,span(r));
}
}
double Regrowth::deadline(const GrowthRule& r,const ClockSample& c) {
    if (!valid(r) || !std::isfinite(c.year_fraction)) return -1;
    double date=365.*c.year_fraction;
    double target=integral(r,date)+r.days;
    // An exact end-of-season completion belongs to this year, not next spring.
    double cycles=std::ceil(target/span(r))-1;
    double due=r.start+cycles*365+(target-cycles*span(r));
    return c.seconds+(due-date)*day;
}

bool Regrowth::record(ChangeLedger& ledger,EntityKey key,PlantKind kind,
                      Harvest harvest,const ClockSample& c) const {
    if (!key.valid() || !std::isfinite(c.seconds) || c.seconds<0) return false;
    if (harvest==Harvest::Manual)
        return ledger.record({key,ChangeKind::Removed,c.seconds,-1});
    if (!enabled || size_t(kind)>=rules.size()) return false;
    if (ledger.holds(key,ChangeKind::Removed,c.seconds) ||
        ledger.holds(key,ChangeKind::Removed,std::numeric_limits<double>::max())) return false;
    const auto& rule=rules[size_t(kind)];
    double end=deadline(rule,c);
    if (!std::isfinite(end) || end<=c.seconds) return false;
    // A grazed grass tuft disappears. Browsing a shrub only removes its yield.
    auto type=harvest==Harvest::Grazed && kind!=PlantKind::Grass
        ? ChangeKind::Depleted : ChangeKind::Removed;
    if (ledger.holds(key,type,c.seconds)) return false;
    return ledger.record({key,type,c.seconds,end-c.seconds});
}

double Regrowth::fraction(const Change& change,PlantKind kind,const ClockSample& c) const {
    if (c.seconds<change.at_seconds || !change.holds(c.seconds)) return 1;
    if (change.restore_seconds<0 || size_t(kind)>=rules.size()) return 0;
    const auto& r=rules[size_t(kind)];
    if (!valid(r)) return 0;
    // Recover the harvest date from elapsed world seconds, never from frame count.
    double elapsed=(c.seconds-change.at_seconds)/day;
    double now=double(c.year_fraction)*365;
    double start=now-elapsed;
    return std::clamp((integral(r,now)-integral(r,start))/r.days,0.,1.);
}
} // namespace LiveWorld
