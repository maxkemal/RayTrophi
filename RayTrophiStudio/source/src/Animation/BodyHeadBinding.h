#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace BodyHeadBinding {
// Coarse cage ownership, before the detail builder adds mandible, lid
// and ear influences. The relative row index is species-neutral.
template<class Weights, class Json>
Weights ringWeights(const Weights &original, int rowFromSkull, int column,
                    int head, const Json &body) {
    if (!body.contains("head_band") || rowFromSkull < -1) return original;
    const auto &band = body["head_band"];
    if (!band.is_object()) throw std::invalid_argument("invalid_body_definition: head_band");
    if (band.contains("enabled")) {
        if (!band["enabled"].is_boolean()) {
            throw std::invalid_argument("invalid_body_definition: head_band enabled");
        }
        if (!band["enabled"].template get<bool>()) return original;
    }
    const auto collarValue = band.find("neck_collar_head_share");
    if (collarValue == band.end() || !collarValue->is_number()) {
        throw std::invalid_argument("invalid_body_definition: head_band neck collar");
    }
    const double collar = collarValue->template get<double>();
    const auto releaseValue = band.find("throat_release");
    if (releaseValue != band.end() && !releaseValue->is_number()) {
        throw std::invalid_argument("invalid_body_definition: head_band throat release");
    }
    const double release = releaseValue == band.end() ? 1. : releaseValue->template get<double>();
    if (!std::isfinite(collar) || collar < 0 || collar > 1 ||
        !std::isfinite(release) || release < 0 || release > 1 || head < 0) {
        throw std::invalid_argument("invalid_body_definition: head_band");
    }
    // Preserve the compliant ventral collar and first two throat arcs
    // while the dorsal and lateral skull rows follow the actual skull.
    const double u = std::clamp((column - 4.) / 4., 0., 1.);
    const double throat = release * u * u * (3 - 2 * u);
    const double share = rowFromSkull == -1 ? collar * (1 - throat)
                        : rowFromSkull <= 1 ? 1 - throat : 1.;
    if (share >= 1) return Weights{{head, 1.}};
    if (share <= 0) return original;
    Weights result;
    for (const auto &[joint, weight] : original) result[joint] = weight * (1 - share);
    result[head] += share;
    for (auto it = result.begin(); it != result.end();) {
        if (it->second <= 1e-6) {
            it = result.erase(it);
        } else {
            ++it;
        }
    }
    return result;
}
} // namespace BodyHeadBinding
