#pragma once

#include "Material.h"
#include "Paint/PaintTextureSet.h"

namespace Paint {

// A pigment-only page never captured sources for unpainted PBR channels.
// Keep those bindings, including any new textures assigned while the page was live.
inline void restorePaintBindings(Material& material, const PaintTextureSet& set) {
    const auto restore = [&](PaintChannel channel, auto& property) {
        const auto page = set.getTexture(channel);
        if (page && property.texture == page) {
            property.texture = set.getSourceTexture(channel);
        }
    };
    restore(PaintChannel::BaseColor, material.albedoProperty);
    restore(PaintChannel::Normal, material.normalProperty);
    restore(PaintChannel::Roughness, material.roughnessProperty);
    restore(PaintChannel::Metallic, material.metallicProperty);
    restore(PaintChannel::Emission, material.emissionProperty);
    restore(PaintChannel::Mask, material.heightProperty);
    restore(PaintChannel::Transmission, material.transmissionProperty);
    restore(PaintChannel::Opacity, material.opacityProperty);
}

} // namespace Paint
