#include "Api/RtApiWorldTime.h"
#include "../LiveWorld/Calendar.h"
#include "../LiveWorld/Regrowth.h"

namespace rtapi {
using Json=nlohmann::json;
Result worldTimeGet(Json& out) {
    auto v=LiveWorld::calendarView();
    out={{"regrowth",LiveWorld::plantGrowth().enabled},{"hour",v.hour},{"day_of_year",v.day},{"latitude",v.latitude},{"drive_sun",v.drive},
         {"rate",LiveWorld::worldState().clock.rate},
         {"sunrise",v.sunrise?Json(*v.sunrise):Json(nullptr)},
         {"sunset",v.sunset?Json(*v.sunset):Json(nullptr)}};
    return Result::success();
}
Result worldTimeSet(const Json& p,Json& out) {
    std::string error;
    if (!LiveWorld::setCalendar(p,error)) return Result::fail(error);
    return worldTimeGet(out);
}
}
