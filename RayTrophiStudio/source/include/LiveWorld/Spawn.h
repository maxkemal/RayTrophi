#pragma once

#include "LiveWorld/EntityKey.h"
#include "Vec3.h"

#include <cstdint>
#include <string>

// Objects that appear and disappear while the world runs, in Studio and in the Player.
// Types only; the service is package W1 of docs/dev/LIVING_WORLD_WORK_PACKAGES.md. Owner: Claude.
namespace LiveWorld {

// A slot is reused after despawn, its generation is not: an old handle is refused instead of
// reaching the object that took its place. Handles are not saved; save the EntityKey.
struct SpawnHandle {
    uint32_t slot = 0;
    uint32_t generation = 0; // 0 = no object

    bool valid() const { return generation != 0; }
    friend bool operator==(const SpawnHandle&, const SpawnHandle&) = default;
};

struct SpawnRequest {
    std::string source;      // scene object to copy, or a mesh path inside the package
    EntityKey key;           // optional; needed when the ledger must remember this object
    Vec3 at{0.0f, 0.0f, 0.0f};
    Vec3 rotation_deg{0.0f, 0.0f, 0.0f};
    Vec3 scale{1.0f, 1.0f, 1.0f};
    bool collision = false;  // answers rays and character contact
    bool rigid_body = false; // implies collision
};

} // namespace LiveWorld
