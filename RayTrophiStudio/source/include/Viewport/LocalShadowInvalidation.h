#pragma once

// Per-object shadow cache policy for LOCAL (point / spot / area) lights.
//
// Modelled on Unreal's "Shadow Cache Invalidation Behavior". A local light's
// shadow faces are cached; this says what makes an object's content count as
// "changed" for them:
//
//   auto   animated content invalidates (any transform / pose change)
//   rigid  only a change of the object's placement (anchor + visibility)
//          invalidates; wind / deformation sway does not
//   static never invalidates; the object is drawn whenever a face is redrawn
//          for another reason but never forces a redraw itself
//
// Directional (sun) cascades do not read this: they keep their own policy.
//
// The stored value has a fourth state, Unset ("never authored"). It resolves
// in ONE place (resolve below): wind-animated foliage defaults to rigid,
// everything else to auto. An explicit "auto" is therefore distinguishable
// from the default and really means "wind invalidates".

#include <cstdint>
#include <string>

namespace LocalShadowInvalidation {

enum class Mode : std::uint8_t { Unset = 0, Auto = 1, Rigid = 2, Static = 3 };

inline const char* name(Mode m) {
    switch (m) {
        case Mode::Rigid: return "rigid";
        case Mode::Static: return "static";
        default: return "auto";
    }
}

// Accepts the three public values; false for anything else.
inline bool parse(const std::string& text, Mode& out) {
    if (text == "auto") { out = Mode::Auto; return true; }
    if (text == "rigid") { out = Mode::Rigid; return true; }
    if (text == "static") { out = Mode::Static; return true; }
    return false;
}

inline Mode fromStored(int stored) {
    return (stored >= 1 && stored <= 3) ? static_cast<Mode>(stored) : Mode::Unset;
}

// THE resolution point. `windAnimated`: the object's instances are moved by
// the foliage wind system (CPU transform rewrites every frame).
inline Mode resolve(Mode stored, bool windAnimated) {
    if (stored != Mode::Unset) return stored;
    return windAnimated ? Mode::Rigid : Mode::Auto;
}

} // namespace LocalShadowInvalidation
