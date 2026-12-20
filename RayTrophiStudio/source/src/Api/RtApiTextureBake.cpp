#include "Api/RtApiProject.h"

#include "TextureBakeService.h"

namespace rtapi {

Result textureBakeStart() {
    std::string error;
    if (!TextureBakeService::start(&error)) {
        return Result::fail(error.empty() ? "Texture bake could not start." : error);
    }
    return Result::success();
}

Result textureBakeStatus(TextureBakeStatus& out) {
    const TextureBakeService::Status status = TextureBakeService::status();
    out.locked = TextureBakeService::locked();
    out.running = status.running;
    out.done = status.done;
    out.total = status.total;
    out.reused = status.reused;
    out.migrated = status.migrated;
    out.built = status.built;
    out.failed = status.failed;
    out.project_changed = status.projectChanged;
    return Result::success();
}

} // namespace rtapi
