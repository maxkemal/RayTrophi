#include "VfxDomainUI.h"
#include "VfxLibraryUI.h"

namespace VfxDomainUI {
void tick() {
    using Json = nlohmann::json;
    static std::string last;
    Json result;
    if (!rtapi::gameEffectsCommand("capture.tick", Json::object(), result).ok) {
        return;
    }
    if (result.value("state", "") != "complete") {
        last.clear();
        return;
    }
    const auto key = result.at("project").get<std::string>() + "/" +
                     result.at("id").get<std::string>();
    if (key != last) {
        VfxLibraryUI::notifyCaptureSucceeded(result);
        VfxLibraryUI::browse();
        last = key;
    }
}
} // namespace VfxDomainUI
