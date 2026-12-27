#pragma once
#include "json.hpp"

namespace Fauna::Animals {
struct AttackProbe {
    static nlohmann::json run();
};
}
