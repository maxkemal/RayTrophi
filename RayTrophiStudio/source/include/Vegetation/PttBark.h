#pragma once
// Bark surface field shared by the trunk relief and the bark texture.
// Ported from ProcThreeTree src/{bark,bark-patterns}.js, commit 3f0e5cf63ac037567bad71b8d886efa21f92c377
// (MIT, Copyright (c) 2026 SamG-Coder and contributors). Texts: assets/licenses/procthreetree.

#include "Vegetation/PttNoise.h"
#include "Vegetation/Recipe.h"

#include <array>

namespace Vegetation::Ptt {

struct BarkSample {
    double x = 0.0, y = 0.0, edge = 1.0, face = 0.0;
    double drift = 0.0, grain = 0.0, chip = 0.0, grit = 0.0;
    double wound = 0.0, core = 0.0, rings = 0.0, collar = 0.0, scar = 0.0;
    double groove = 0.0, relief = 0.0, stain = 0.0, fleck = 0.0;
};

// The noise source must outlive the field.
class BarkField {
public:
    BarkField(const NoiseSource& noise, const Recipe& recipe);
    BarkSample sample(double u, double v) const;
    bool nativePaper() const { return paper_ != Paper::None && paper_ != Paper::Generic; }
    bool displacesTrunk() const { return coarse_; }

private:
    enum class Paper { None, Generic, Silver, River, White };
    Paper paper_ = Paper::None;
    struct Site {
        double x = 0.0, y = 0.0, size = 0.0, slant = 0.0, stretch = 0.0;
    };
    void fractures(BarkSample& s) const;
    void finish(BarkSample& s, double u, double v) const;
    enum class Finish { None, Fine, Mottled, Scroll, Fibrous, Lenticel, Satin, Cherry };
    Finish finish_ = Finish::None;
    bool coarse_ = false;
    bool diamond_ = false;
    bool cork_ = false;
    bool shaggy_ = false;

    const NoiseSource& noise_;
    bool scarred_ = false;
    bool net_ = false;
    bool smoothSkin_ = false;
    bool fluted_ = false;
    bool block_ = false;
    bool scaly_ = false;
    int wrinkleAcross_ = 0, wrinkleAlong_ = 0;
    double width_ = 0.235, checks_ = 0.24, rough_ = 0.83;
    std::array<Site, 12> sites_{};
    double grainLean_ = 0.0, depth_ = 1.0;
    int faceAcross_ = 0, faceAlong_ = 0, columns_ = 0, length_ = 0, forks_ = 0;
};

} // namespace Vegetation::Ptt
