#pragma once

#include "Vec3.h"
#include "json.hpp"

#include <string>
#include <vector>

struct SceneData;

namespace BoneAttachment {

struct Entry {
    std::string object_name;
    std::string character;
    std::string bone_name;
    Vec3 offset{0.0f, 0.0f, 0.0f};
    Vec3 rotation_deg{0.0f, 0.0f, 0.0f};
    Vec3 scale{1.0f, 1.0f, 1.0f};
    bool enabled = true;
};

// Attaches (or updates an existing attachment for) `entry.object_name` to a skeleton bone.
// When `keepWorldPose` is true, computes local offset/rotation/scale from the object's
// current world transform relative to the target bone's current world transform.
bool attach(SceneData& scene,
            const Entry& entry,
            bool keepWorldPose,
            Entry* outEntry,
            std::string& error);

// Removes the bone attachment for `objectName`.
bool detach(const std::string& objectName, std::string& error);

// Lists all registered attachments, optionally filtered by `characterFilter`.
std::vector<Entry> list(const std::string& characterFilter = "");

// Returns true if any bone attachment is currently registered.
bool hasAny();

// Clears all attachments, or only those belonging to `characterFilter`.
void clear(const std::string& characterFilter = "");

// Evaluates all enabled attachments against live rig joint globals (including
// PhysicalAnimation corrections) and updates attached objects' rigid Transforms.
// Returns true if at least one object's Transform changed.
bool apply(SceneData& scene);

nlohmann::json entryToJson(const Entry& entry);
bool entryFromJson(const nlohmann::json& j, Entry& out, std::string& error);

nlohmann::json serialize();
void deserialize(const nlohmann::json& j);

} // namespace BoneAttachment
