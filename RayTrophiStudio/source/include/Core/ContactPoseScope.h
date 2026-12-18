#pragma once

#include "Matrix4x4.h"
#include "TriangleMesh.h"
#include <vector>

namespace AppRuntime {

// GPU skinning leaves CPU P at the last CPU evaluation. Borrow the palette
// only during a shared frame step and update queried meshes on demand.
class ContactPoseScope {
    using Palette = std::vector<Matrix4x4>;
    inline static thread_local const Palette* active_ = nullptr;
    const Palette* previous_;

public:
    explicit ContactPoseScope(const Palette& palette) : previous_(active_) {
        active_ = &palette;
    }

    ~ContactPoseScope() {
        active_ = previous_;
    }

    static const Palette* currentPalette() {
        return active_;
    }

    static void sync(TriangleMesh& mesh) {
        if (active_ && !active_->empty()) {
            mesh.applySkinning(*active_);
        }
    }
};

} // namespace AppRuntime
