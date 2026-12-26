#pragma once
#include "Texture.h"
#include <map>
#include <tuple>

namespace MaterialImageIdentity {
// Immutable pixels may share a descriptor across imports. The first edit
// clears source_content_id and gets the object's private key instead.
inline uint64_t key(const Texture* t, TextureType type, bool linear, bool single) {
    using Identity = std::tuple<uint64_t, TextureType, bool, bool, bool, bool, bool>;
    static std::mutex mutex;
    static std::map<Identity, uint64_t> identities;
    const Identity id{t->source_content_id, type, linear, single,
                      t->is_hdr, t->is_srgb, t->is_aces};
    std::lock_guard lock(mutex);
    auto [entry, added] = identities.try_emplace(id);
    if (added) {
        entry->second = Texture::nextUid();
    }
    return entry->second << 2;
}

inline bool sharedAlpha(const Texture* base, const Texture* opacity) {
    // Sampling alpha on an sRGB view does not apply its RGB transfer function.
    return base && opacity && opacity->has_alpha && base->has_alpha &&
           (base == opacity || (base->source_content_id &&
            base->source_content_id == opacity->source_content_id &&
            base->is_hdr == opacity->is_hdr));
}

inline bool sharedAlpha(int64_t base, int64_t opacity) {
    // Small integers are already device handles.
    return base >= (1ll << 32) && opacity >= (1ll << 32) &&
           sharedAlpha(reinterpret_cast<const Texture*>(base),
                       reinterpret_cast<const Texture*>(opacity));
}
} // namespace MaterialImageIdentity
