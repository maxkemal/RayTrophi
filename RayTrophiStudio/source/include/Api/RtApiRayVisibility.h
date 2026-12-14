#pragma once

// Per-object ray visibility: whether the camera sees an object and whether it
// casts shadows, independent of the visible/hidden switch (setObjectVisible).
// Storage and mask encoding: Backend/ObjectRayVisibility.h. Implemented in
// RtApiObjectVisibility.cpp; IPC scene.set_ray_visibility / get_ray_visibility.

#include <string>

#include "Api/RtApiResult.h"

namespace rtapi {

struct ObjectRayVisibility {
    bool camera = true;   // primary/camera, bounce and reflection rays; raster main pass
    bool shadow = true;   // direct-light shadow rays; raster shadow atlas
    int mask = 0xFF;      // instance mask the Vulkan paths use while the object is visible
    bool visible = true;  // the outliner eye (setObjectVisible); hidden wins over both flags
};

// Fails when no scene entry carries the name. Marks the project modified.
Result setObjectRayVisibility(const std::string& name, bool camera, bool shadow);
// Transient visibility for gameplay. Uses the same backend masks without dirtying the project.
Result setRuntimeObjectRayVisibility(const std::string& name, bool camera, bool shadow);
Result getObjectRayVisibility(const std::string& name, ObjectRayVisibility& out);

}  // namespace rtapi
