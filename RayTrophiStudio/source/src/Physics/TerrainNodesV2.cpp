/**
 * @file TerrainNodesV2.cpp
 * @brief Implementation of terrain nodes using V2 NodeSystem
 */

#include "TerrainNodesV2.h"
#include "NodeSystem/NodeRegistry.h"
#include "scene_data.h"
#include "TerrainManager.h"
#include "TerrainErosionLem.h"
#include "TerrainRiverNetworkCore.h"
#include "InstanceManager.h"
#include "FoliageAssetLibrary.h"
#include "TerrainSatMapNodes.h"
#include "TerrainSurfaceNodes.h"
#include "TerrainCurveNodes.h"
#include "TerrainCurveSceneSnapshot.h"
#include "TerrainRoadCarveNode.h"
#include "TerrainRoadNetworkNode.h"
#include "TerrainRoadFieldsOutput.h"
#include "TerrainPaintEvaluation.h"
#include "TerrainSemanticMap.h"
#include "RiverSpline.h"
#include "Water/WaterWorld.h"
#include "SnowComputeGPU.h"
#include "globals.h"
#include "PerfProfile.h"
#include "Platform/Platform.h"
#include "stb_image.h"
#include "stb_image_write.h"
#include <cmath>
#include <algorithm>
#include <cfloat>  // FLT_MAX
#include <limits>
#include <fstream>
#include <string>
#include <cstring>
#include <cctype>
#include <queue>
#include <deque>
#include <functional>
#include <utility>
#include <unordered_set>
#include "perlin.h" // Legacy gradient noise; terrain nodes use the landform substrate below
#include <image_resample.h>
#include <image_filters.h>

namespace TerrainNodesV2 {

    // GPU droplet erosion deliberately lets many invocations update the same
    // height buffer. On sufficiently steep procedural input a bad intermediate
    // can otherwise become NaN/Inf (or a finite runaway) and later poison mesh
    // bounds/BVH construction. Keep the solver result inside a generous envelope
    // around its input and restore only anomalous samples from that input.
    static size_t repairHydraulicHeightField(std::vector<float>& values,
                                             const std::vector<float>& input,
                                             float heightScale) {
        if (values.size() != input.size() || values.empty()) return 0;

        float inputMin = FLT_MAX;
        float inputMax = -FLT_MAX;
        for (float value : input) {
            if (!std::isfinite(value)) continue;
            inputMin = (std::min)(inputMin, value);
            inputMax = (std::max)(inputMax, value);
        }
        if (inputMin == FLT_MAX) {
            inputMin = 0.0f;
            inputMax = 0.0f;
        }

        const float safeHeightScale = (std::max)(std::abs(heightScale), 0.001f);
        const float sourceRelief = (std::max)(inputMax - inputMin, 0.0f);
        // Allow two complete source-relief ranges of erosion/deposition, with a
        // minimum 1 km world-space allowance for nearly flat source fields.
        const float excursion = (std::max)(sourceRelief * 2.0f, 1000.0f / safeHeightScale);
        const float safeMin = inputMin - excursion;
        const float safeMax = inputMax + excursion;

        size_t repaired = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            const float value = values[i];
            if (std::isfinite(value) && value >= safeMin && value <= safeMax) continue;
            values[i] = std::isfinite(input[i]) ? input[i] : 0.0f;
            ++repaired;
        }
        return repaired;
    }

    static size_t repairNonFiniteHeightField(std::vector<float>& values) {
        size_t repaired = 0;
        for (float& value : values) {
            if (std::isfinite(value)) continue;
            value = 0.0f;
            ++repaired;
        }
        return repaired;
    }

    // ------------------------------------------------------------------------
    // Landform noise substrate
    //
    // Every procedural terrain node samples this core, so its statistics are a
    // published contract rather than an implementation detail:
    //
    //   landformFbm        -> [0,1], mean 0.500, p0.5..p99.5 ~ 0.06..0.93
    //   landformRidgedFbm  -> [0,1], mean ~0.38, crests reach 1.0
    //   landformBillowFbm  -> [0,1], mean ~0.48, troughs reach 0.0
    //
    // Three properties matter for terrain quality and are deliberately built in:
    //
    // 1. Gradient noise with a quintic fade. Value noise with a cubic fade is
    //    only C1, and its extrema sit on the integer lattice; both facts show up
    //    as axis-aligned blobs and as creases in every curvature/normal-derived
    //    mask downstream.
    // 2. Per-octave rotation and offset. Scaling octaves about a shared origin
    //    (the old `x *= 2.03`) leaves every band aligned to the same lattice and
    //    pins a coherent artefact at the terrain centre, where world x/z are 0.
    // 3. Energy normalisation (divide by sqrt(sum of squared amplitudes) rather
    //    than by their sum). Amplitude then no longer depends on the octave
    //    count, so adding detail bands adds detail instead of flattening the
    //    landform that was already authored.
    // ------------------------------------------------------------------------

    static constexpr float kLandformBillowMean = 0.48f;

    static float landformHash(int x, int y, int seed) {
        uint32_t h = static_cast<uint32_t>(x) * 374761393u +
            static_cast<uint32_t>(y) * 668265263u + static_cast<uint32_t>(seed) * 2246822519u;
        h = (h ^ (h >> 13u)) * 1274126177u;
        h ^= h >> 16u;
        return static_cast<float>(h & 0x00ffffffu) / static_cast<float>(0x01000000u);
    }

    static uint32_t landformGradientHash(int x, int y, int seed) {
        uint32_t h = static_cast<uint32_t>(x) * 374761393u +
            static_cast<uint32_t>(y) * 668265263u + static_cast<uint32_t>(seed) * 2246822519u;
        h = (h ^ (h >> 13u)) * 1274126177u;
        h ^= h >> 16u;
        h *= 2654435761u;
        return h ^ (h >> 15u);
    }

    static const float kLandformGradients[16][2] = {
        { 1.000000f,  0.000000f}, { 0.923880f,  0.382683f},
        { 0.707107f,  0.707107f}, { 0.382683f,  0.923880f},
        { 0.000000f,  1.000000f}, {-0.382683f,  0.923880f},
        {-0.707107f,  0.707107f}, {-0.923880f,  0.382683f},
        {-1.000000f,  0.000000f}, {-0.923880f, -0.382683f},
        {-0.707107f, -0.707107f}, {-0.382683f, -0.923880f},
        { 0.000000f, -1.000000f}, { 0.382683f, -0.923880f},
        { 0.707107f, -0.707107f}, { 0.923880f, -0.382683f}
    };

    // Signed gradient noise on a unit lattice. Practical range is [-1, 1] with
    // std ~0.30; the 16-direction table keeps the field isotropic without the
    // cost of deriving gradients from a permutation table.
    static float landformGradientNoise(float x, float y, int seed) {
        const float fx = std::floor(x), fy = std::floor(y);
        const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
        const float dx = x - fx, dy = y - fy;
        // Quintic fade: zero first AND second derivative at the lattice, so
        // slope and curvature masks stay free of grid-aligned seams.
        const float u = dx * dx * dx * (dx * (dx * 6.0f - 15.0f) + 10.0f);
        const float v = dy * dy * dy * (dy * (dy * 6.0f - 15.0f) + 10.0f);
        auto corner = [&](int cx, int cy) {
            const float* g = kLandformGradients[landformGradientHash(ix + cx, iy + cy, seed) & 15u];
            return g[0] * (dx - static_cast<float>(cx)) + g[1] * (dy - static_cast<float>(cy));
        };
        const float a = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * u;
        const float b = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * u;
        return (a + (b - a) * v) * 1.4142135f;
    }

    // Same field, plus its analytic gradient. The derivative is what lets the
    // fbm below know how steep the terrain already is at the coarser bands.
    static float landformGradientNoiseD(float x, float y, int seed,
                                        float& outDx, float& outDy) {
        const float fx = std::floor(x), fy = std::floor(y);
        const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
        const float dx = x - fx, dy = y - fy;
        const float u = dx * dx * dx * (dx * (dx * 6.0f - 15.0f) + 10.0f);
        const float v = dy * dy * dy * (dy * (dy * 6.0f - 15.0f) + 10.0f);
        const float du = 30.0f * dx * dx * (dx - 1.0f) * (dx - 1.0f);
        const float dv = 30.0f * dy * dy * (dy - 1.0f) * (dy - 1.0f);
        const float* ga = kLandformGradients[landformGradientHash(ix,     iy,     seed) & 15u];
        const float* gb = kLandformGradients[landformGradientHash(ix + 1, iy,     seed) & 15u];
        const float* gc = kLandformGradients[landformGradientHash(ix,     iy + 1, seed) & 15u];
        const float* gd = kLandformGradients[landformGradientHash(ix + 1, iy + 1, seed) & 15u];
        const float va = ga[0] * dx          + ga[1] * dy;
        const float vb = gb[0] * (dx - 1.0f) + gb[1] * dy;
        const float vc = gc[0] * dx          + gc[1] * (dy - 1.0f);
        const float vd = gd[0] * (dx - 1.0f) + gd[1] * (dy - 1.0f);
        const float k = va - vb - vc + vd;
        outDx = (ga[0] + u * (gb[0] - ga[0]) + v * (gc[0] - ga[0]) +
            u * v * (ga[0] - gb[0] - gc[0] + gd[0]) + du * ((vb - va) + v * k)) * 1.4142135f;
        outDy = (ga[1] + u * (gb[1] - ga[1]) + v * (gc[1] - ga[1]) +
            u * v * (ga[1] - gb[1] - gc[1] + gd[1]) + dv * ((vc - va) + u * k)) * 1.4142135f;
        return (va + u * (vb - va) + v * (vc - va) + u * v * k) * 1.4142135f;
    }

    // 3-4-5 rotation plus an irrational-looking offset. Cheap, and it prevents
    // successive octaves from sharing lattice nodes.
    static inline void landformAdvanceOctave(float& x, float& y) {
        const float rx = x * 0.8f - y * 0.6f + 1.7f;
        const float ry = x * 0.6f + y * 0.8f + 9.2f;
        x = rx * 2.0f;
        y = ry * 2.0f;
    }

    // Smooth limiter. Keeps the fbm inside [-1,1] without the flat tops a hard
    // clamp would stamp onto every summit.
    static inline float landformSoftLimit(float value) {
        return value / std::sqrt(1.0f + value * value * 0.42f);
    }

    static float landformSignedFbm(float x, float y, int seed, int octaves, float persistence) {
        float value = 0.0f, amplitude = 1.0f, energy = 0.0f;
        const int bands = clampValue(octaves, 1, 16);
        for (int octave = 0; octave < bands; ++octave) {
            value += landformGradientNoise(x, y, seed + octave * 1013) * amplitude;
            energy += amplitude * amplitude;
            amplitude *= persistence;
            landformAdvanceOctave(x, y);
        }
        if (energy <= 1.0e-6f) return 0.0f;
        return landformSoftLimit(value / std::sqrt(energy) * 1.45f);
    }

    static float landformFbm(float x, float y, int seed, int octaves, float persistence) {
        return landformSignedFbm(x, y, seed, octaves, persistence) * 0.5f + 0.5f;
    }

    // Crest transform. The 1.60 fold spreads |noise| across [0,1]; without it the
    // transform saturates near 1 almost everywhere and the ridge character is
    // lost. Crests land on the zero set of the gradient noise, which is what
    // gives continuous sinuous ridge lines rather than disconnected humps.
    static inline float landformRidgeShape(float noise) {
        const float folded = clampValue(std::abs(noise) * 1.60f, 0.0f, 1.0f);
        return (1.0f - folded) * (1.0f - folded);
    }

    static float landformRidgedFbm(float x, float y, int seed, int octaves, float persistence) {
        float value = 0.0f, amplitude = 1.0f, weight = 0.0f, feedback = 1.0f;
        const int bands = clampValue(octaves, 1, 16);
        for (int octave = 0; octave < bands; ++octave) {
            float ridge = landformRidgeShape(landformGradientNoise(x, y, seed + octave * 1013));
            if (octave > 0) ridge *= feedback;
            feedback = clampValue(ridge * 1.8f, 0.0f, 1.0f);
            value += ridge * amplitude;
            weight += amplitude;
            amplitude *= persistence;
            landformAdvanceOctave(x, y);
        }
        if (weight <= 1.0e-6f) return 0.0f;
        return clampValue(value / weight * 1.15f, 0.0f, 1.0f);
    }

    // Derivative-damped fbm. Each octave is attenuated where the accumulated
    // slope is already steep, which is a cheap stand-in for erosion: material
    // does not pile onto a cliff face. The visible consequence is dendritic,
    // branching ridge networks with broad valleys between them.
    //
    // Plain ridged noise cannot produce that shape. Its crests follow the zero
    // set of a random field, and those are CLOSED curves - the result reads as
    // dried mud crackle, a lattice of polygonal cells, no matter how it is
    // masked or blended afterwards. `ridgeBlend` mixes in just enough crest
    // sharpening for alpine character without restoring the polygons.
    static float landformErodedFbm(float x, float y, int seed, int octaves,
                                   float hurst, float damping, float ridgeBlend) {
        const int bands = clampValue(octaves, 1, 16);
        const float falloff = std::pow(2.0f, -(std::max)(hurst, 0.05f));
        float sum = 0.0f, norm = 0.0f, amplitude = 1.0f;
        float slopeX = 0.0f, slopeY = 0.0f;
        for (int octave = 0; octave < bands; ++octave) {
            float dx = 0.0f, dy = 0.0f;
            const float n = landformGradientNoiseD(x, y, seed + octave * 1013, dx, dy);
            slopeX += dx;
            slopeY += dy;
            const float damp = 1.0f /
                (1.0f + (std::max)(damping, 0.0f) * (slopeX * slopeX + slopeY * slopeY));
            float shaped = n;
            if (ridgeBlend > 0.0f) {
                const float folded = clampValue(std::abs(n) * 1.35f, 0.0f, 1.0f);
                const float crest = (1.0f - folded) * 2.0f - 1.0f;
                shaped = n * (1.0f - ridgeBlend) + crest * ridgeBlend;
            }
            sum += shaped * amplitude * damp;
            norm += amplitude;
            amplitude *= falloff;
            landformAdvanceOctave(x, y);
        }
        return norm > 1.0e-6f ? sum / norm : 0.0f;
    }

    static float landformBillowFbm(float x, float y, int seed, int octaves, float persistence) {
        float value = 0.0f, amplitude = 1.0f, weight = 0.0f;
        const int bands = clampValue(octaves, 1, 16);
        for (int octave = 0; octave < bands; ++octave) {
            const float billow = clampValue(
                std::abs(landformGradientNoise(x, y, seed + octave * 1013)) * 1.90f, 0.0f, 1.0f);
            value += billow * amplitude;
            weight += amplitude;
            amplitude *= persistence;
            landformAdvanceOctave(x, y);
        }
        if (weight <= 1.0e-6f) return 0.0f;
        return clampValue(value / weight * 1.05f, 0.0f, 1.0f);
    }

    static float landformSmoothstep(float edge0, float edge1, float value) {
        if (edge1 <= edge0) return value >= edge1 ? 1.0f : 0.0f;
        const float t = clampValue((value - edge0) / (edge1 - edge0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    // How many octaves a band starting at `wavelengthMeters` may use before its
    // finest detail drops below what the grid can represent. Measured against
    // the band's OWN starting wavelength — measuring a shared nominal feature
    // size instead lets anisotropic or frequency-shifted layers alias while the
    // guard reports success.
    static int landformBandCount(float wavelengthMeters, float cellMeters,
                                 float samplesPerWavelength, int requested) {
        const float floorMeters = (std::max)(samplesPerWavelength, 2.0f) *
            (std::max)(cellMeters, 1.0e-4f);
        float wavelength = (std::max)(wavelengthMeters, 1.0e-4f);
        int count = 1;
        const int target = clampValue(requested, 1, 16);
        while (count < target && wavelength * 0.5f >= floorMeters) {
            wavelength *= 0.5f;
            ++count;
        }
        return count;
    }

    // Lowering-only angle-of-repose relaxation, in metres. Droplet and thermal
    // solvers stall on sub-cell needles; capping the base slope up front is what
    // makes a downstream erosion node act on landforms instead of on noise.
    static void landformLimitSlope(std::vector<float>& heightMeters, int w, int h,
                                   float cellMeters, float degrees, int passes) {
        if (w < 3 || h < 3 || degrees >= 89.0f || heightMeters.size() != static_cast<size_t>(w) * h)
            return;
        const float maxRise = (std::max)(cellMeters, 1.0e-4f) *
            std::tan(clampValue(degrees, 1.0f, 89.0f) * 0.017453292519943295f);
        std::vector<float> scratch(heightMeters.size());
        for (int pass = 0; pass < passes; ++pass) {
            scratch = heightMeters;
            #pragma omp parallel for schedule(static)
            for (int y = 1; y < h - 1; ++y) {
                for (int x = 1; x < w - 1; ++x) {
                    const size_t i = static_cast<size_t>(y) * w + x;
                    const float ceiling = (std::min)({
                        heightMeters[i - 1], heightMeters[i + 1],
                        heightMeters[i - w], heightMeters[i + w] }) + maxRise;
                    scratch[i] = (std::min)(heightMeters[i], ceiling);
                }
            }
            heightMeters.swap(scratch);
        }
    }

    // Rescale so the authored relief is the relief the artist actually gets.
    // A normalised fbm never spans its own theoretical [0,1]: octaves must peak
    // together for that, which is vanishingly rare. Fitting the realised
    // distribution is what makes "Relief = 200 m" mean 200 m of terrain rather
    // than the 20-50 m an unfitted composition delivers.
    static bool landformMeasureUnitRange(const std::vector<float>& values,
                                         float tailFraction,
                                         float& outLow, float& outSpan) {
        if (values.size() < 16) return false;
        std::vector<float> sorted;
        sorted.reserve(values.size());
        for (float value : values) if (std::isfinite(value)) sorted.push_back(value);
        if (sorted.size() < 16) return false;
        const size_t tail = (std::max)(static_cast<size_t>(1), static_cast<size_t>(
            static_cast<double>(sorted.size()) * clampValue(tailFraction, 0.0f, 0.05f)));
        std::nth_element(sorted.begin(), sorted.begin() + tail, sorted.end());
        const float low = sorted[tail];
        std::nth_element(sorted.begin(), sorted.end() - tail - 1, sorted.end());
        const float high = *(sorted.end() - tail - 1);
        const float span = high - low;
        if (!(span > 1.0e-6f)) return false;
        outLow = low;
        outSpan = span;
        return true;
    }

    static void landformApplyUnitRange(std::vector<float>& values, float low, float span) {
        const float inverse = 1.0f / (std::max)(span, 1.0e-6f);
        const int count = static_cast<int>(values.size());
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < count; ++i) {
            values[static_cast<size_t>(i)] =
                clampValue((values[static_cast<size_t>(i)] - low) * inverse, 0.0f, 1.0f);
        }
    }

    // Measuring and applying are separate because two fields sometimes have to
    // share ONE range. Fitting a coarse-band field on its own statistics
    // rescales three octaves up to the full relief, so a blend between it and
    // the full-band field stops being "the same landform with its fine detail
    // removed" and becomes two equally tall terrains cross-faded.
    static void landformFitToUnitRange(std::vector<float>& values, float tailFraction) {
        float low = 0.0f, span = 1.0f;
        if (landformMeasureUnitRange(values, tailFraction, low, span))
            landformApplyUnitRange(values, low, span);
    }

    static NodeSystem::Image2DData buildPackedErosionMap(
        const std::vector<float>& before,
        const std::vector<float>& after,
        int w,
        int h,
        const std::vector<float>* flowMap,
        const std::vector<float>* hardnessMap,
        const std::vector<float>* mask)
    {
        NodeSystem::Image2DData result;
        result.data = std::make_shared<std::vector<float>>(static_cast<size_t>(w) * h * 4, 0.0f);
        result.width = w;
        result.height = h;
        result.channels = 4;
        result.semantic = NodeSystem::ImageSemantic::Mask;

        float maxErosion = 0.0f;
        float maxDeposition = 0.0f;
        float maxFlow = 0.0f;

        const bool hasFlow = flowMap && flowMap->size() == static_cast<size_t>(w) * h;
        const bool hasHardness = hardnessMap && hardnessMap->size() == static_cast<size_t>(w) * h;
        const bool hasMask = mask && mask->size() == static_cast<size_t>(w) * h;

        std::vector<float> localFlow(static_cast<size_t>(w) * h, 0.0f);
        if (!hasFlow) {
            for (int y = 1; y < h - 1; ++y) {
                for (int x = 1; x < w - 1; ++x) {
                    const int idx = y * w + x;
                    const float slopeX = std::fabs(after[idx + 1] - after[idx - 1]) * 0.5f;
                    const float slopeY = std::fabs(after[idx + w] - after[idx - w]) * 0.5f;
                    const float delta = std::fabs(before[idx] - after[idx]);
                    localFlow[idx] = slopeX + slopeY + delta * 2.0f;
                    maxFlow = (std::max)(maxFlow, localFlow[idx]);
                }
            }
        }

        for (int i = 0; i < w * h; ++i) {
            const float erosion = (std::max)(before[i] - after[i], 0.0f);
            const float deposition = (std::max)(after[i] - before[i], 0.0f);
            maxErosion = (std::max)(maxErosion, erosion);
            maxDeposition = (std::max)(maxDeposition, deposition);
            if (hasFlow) {
                maxFlow = (std::max)(maxFlow, (*flowMap)[i]);
            }
        }

        const float logFlowDenom = static_cast<float>(std::log1p((std::max)(maxFlow, 1e-6f)));
        for (int i = 0; i < w * h; ++i) {
            const float erosion = (std::max)(before[i] - after[i], 0.0f);
            const float deposition = (std::max)(after[i] - before[i], 0.0f);
            const float rawFlow = hasFlow ? (*flowMap)[i] : localFlow[i];
            const float normalizedFlow = (logFlowDenom > 0.0f)
                ? (static_cast<float>(std::log1p((std::max)(rawFlow, 0.0f))) / logFlowDenom) : 0.0f;
            const float alpha = hasHardness ? std::clamp((*hardnessMap)[i], 0.0f, 1.0f)
                : (hasMask ? std::clamp((*mask)[i], 0.0f, 1.0f) : 1.0f);

            (*result.data)[i * 4 + 0] = (maxErosion > 1e-6f) ? (erosion / maxErosion) : 0.0f;
            (*result.data)[i * 4 + 1] = (maxDeposition > 1e-6f) ? (deposition / maxDeposition) : 0.0f;
            (*result.data)[i * 4 + 2] = std::clamp(normalizedFlow, 0.0f, 1.0f);
            (*result.data)[i * 4 + 3] = alpha;
        }

        return result;
    }


    // ============================================================================
    // HEIGHTMAP FILE LOADING
    // ============================================================================
    
    void HeightmapInputNode::loadHeightmapFromFile() {
        if (strlen(filePath) == 0) return;
        
        std::string path(filePath);
        
        // SAFETY: Check if path has extension
        size_t dotPos = path.find_last_of('.');
        if (dotPos == std::string::npos || dotPos == path.length() - 1) {
            // No extension found - cannot determine format
            fileLoaded = false;
            return;
        }
        
        std::string ext = path.substr(dotPos + 1);
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        
        loadedHeightData.clear();
        fileLoaded = false;
        
        // Try RAW16 format first (common for heightmaps)
        if (ext == "raw" || ext == "r16") {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file) return;
            
            size_t fileSize = file.tellg();
            file.seekg(0);
            
            // Assume square heightmap, 16-bit
            size_t pixelCount = fileSize / 2;
            int side = (int)std::sqrt((double)pixelCount);
            
            if (side * side * 2 != fileSize) {
                // Try common sizes
                if (fileSize == 1025 * 1025 * 2) side = 1025;
                else if (fileSize == 2049 * 2049 * 2) side = 2049;
                else if (fileSize == 4097 * 4097 * 2) side = 4097;
                else if (fileSize == 513 * 513 * 2) side = 513;
                else if (fileSize == 257 * 257 * 2) side = 257;
            }
            
            loadedWidth = side;
            loadedHeight = side;
            loadedHeightData.resize(side * side);
            
            std::vector<uint16_t> rawData(side * side);
            file.read(reinterpret_cast<char*>(rawData.data()), side * side * 2);
            
            // Convert to normalized float (0-1 range scaled to typical height)
            for (size_t i = 0; i < rawData.size(); i++) {
                loadedHeightData[i] = (float)rawData[i] / 65535.0f; // Normalize 0-1
            }
            
            fileLoaded = true;
            sourceMode = SourceMode::File; // AUTO-SWITCH to File mode
            dirty = true;
            return;
        }
        
        // 8-bit PNG/JPG/BMP via stb_image. A 16-bit PNG takes the linear path below.
        const bool deepPng = ext == "png" && stbi_is_16_bit(path.c_str());
        if (!deepPng && (ext == "png" || ext == "jpg" || ext == "jpeg" || ext == "bmp" || ext == "tga")) {
            int w, h, channels;
            unsigned char* img = stbi_load(path.c_str(), &w, &h, &channels, 1); // Force grayscale
            
            if (img) {
                // Calculate separate strides for X and Y to preserve aspect ratio
                int strideX = 1, strideY = 1;
                if (w > maxResolution) {
                    strideX = (w + maxResolution - 1) / maxResolution;  // Ceiling division
                }
                if (h > maxResolution) {
                    strideY = (h + maxResolution - 1) / maxResolution;  // Ceiling division
                }
                
                loadedWidth = w / strideX;
                loadedHeight = h / strideY;
                rawHeightData.resize(loadedWidth * loadedHeight);

                if (strideX == 1 && strideY == 1) {
                    // Direct copy with sRGB->linear conversion. Apply light dithering
                    // only on small/medium images to break banding; skip for very large inputs.
                    std::mt19937 rng(1337);
                    std::uniform_real_distribution<float> dither_dist(-0.5f / 255.0f, 0.5f / 255.0f);
                    const float gamma = 2.2f;
                    bool high_input = (w >= 3000 || h >= 3000);
                    bool apply_dither = !high_input;
                    for (int y = 0; y < loadedHeight; y++) {
                        for (int x = 0; x < loadedWidth; x++) {
                            int srcIdx = (y * strideY) * w + (x * strideX);
                            float v = (float)img[srcIdx] / 255.0f;
                            v = powf(v, gamma);
                            if (apply_dither) v = v + dither_dist(rng);
                            v = std::clamp(v, 0.0f, 1.0f);
                            rawHeightData[y * loadedWidth + x] = v;
                        }
                    }
                } else {
                    std::vector<uint8_t> dstBuf((size_t)loadedWidth * loadedHeight);
                    int lanczos_a = 2;
                    ImageResample::lanczos_resample_u8(img, w, h, dstBuf.data(), loadedWidth, loadedHeight, lanczos_a);
                    for (int i = 0; i < loadedWidth * loadedHeight; ++i) rawHeightData[i] = dstBuf[i] / 255.0f;
                }

                // Apply frequency separation (high-quality) to loadedHeightData with adaptive params
                try {
                    std::vector<float> fs_out;
                    const bool downsampled_local = !(strideX == 1 && strideY == 1);
                    float fs_sigma = downsampled_local ? 1.4f : 0.6f;
                    float fs_detail_strength = downsampled_local ? 0.8f : 0.97f;
                    ImageFilters::frequency_separation(rawHeightData, loadedWidth, loadedHeight, fs_out, fs_sigma, fs_detail_strength);
                    rawHeightData.swap(fs_out);
                } catch (...) {
                    // ignore failures
                }
                
                stbi_image_free(img);
                applySmoothing();
                fileLoaded = true;
                sourceMode = SourceMode::File; // AUTO-SWITCH to File mode
                dirty = true;
            }
            return;
        }
        
        if (deepPng) {
            int w, h, channels;
            unsigned short* img16 = stbi_load_16(path.c_str(), &w, &h, &channels, 1);
            
            if (img16) {
                // Calculate separate strides for X and Y to preserve aspect ratio
                int strideX = 1, strideY = 1;
                if (w > maxResolution) {
                    strideX = (w + maxResolution - 1) / maxResolution;
                }
                if (h > maxResolution) {
                    strideY = (h + maxResolution - 1) / maxResolution;
                }
                
                loadedWidth = w / strideX;
                loadedHeight = h / strideY;
                rawHeightData.resize(loadedWidth * loadedHeight);

                if (strideX == 1 && strideY == 1) {
                    for (int y = 0; y < loadedHeight; y++) {
                        for (int x = 0; x < loadedWidth; x++) {
                            int srcIdx = (y * strideY) * w + (x * strideX);
                            rawHeightData[y * loadedWidth + x] = (float)img16[srcIdx] / 65535.0f;
                        }
                    }
                } else {
                    std::vector<uint16_t> dstBuf((size_t)loadedWidth * loadedHeight);
                    ImageResample::lanczos_resample_u16(img16, w, h, dstBuf.data(), loadedWidth, loadedHeight, 3);
                    for (int i = 0; i < loadedWidth * loadedHeight; ++i) rawHeightData[i] = dstBuf[i] / 65535.0f;
                }
            
            stbi_image_free(img16);
            applySmoothing();
            fileLoaded = true;
            sourceMode = SourceMode::File; // AUTO-SWITCH to File mode
            dirty = true;
        }    }
     }
    
    void HeightmapInputNode::applySmoothing() {
        if (rawHeightData.empty() || loadedWidth == 0 || loadedHeight == 0) return;
        
        // Start with raw data
        loadedHeightData = rawHeightData;
        
        if (smoothIterations <= 0) return;
        
        std::vector<float> temp = loadedHeightData;
        int w = loadedWidth;
        int h = loadedHeight;
        
        for (int iter = 0; iter < smoothIterations; iter++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    float sum = 0.0f;
                    int count = 0;
                    
                    // 3x3 Box Blur
                    for (int dy = -1; dy <= 1; dy++) {
                        for (int dx = -1; dx <= 1; dx++) {
                            int nx = x + dx;
                            int ny = y + dy;
                            
                            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                                sum += temp[ny * w + nx];
                                count++;
                            }
                        }
                    }
                    loadedHeightData[y * w + x] = sum / count;
                }
            }
            if (iter < smoothIterations - 1) temp = loadedHeightData;
        }
    }
    
    // ============================================================================
    // NOISE GENERATOR IMPLEMENTATION
    // ============================================================================
    
    NodeSystem::PinValue NoiseGeneratorNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        if (!tctx || !tctx->terrain) {
            ctx.addError(id, "No terrain context");
            return NodeSystem::PinValue{};
        }

        const int w = tctx->width;
        const int h = tctx->height;
        if (w < 2 || h < 2) {
            ctx.addError(id, "Terrain resolution is too small to generate noise");
            return NodeSystem::PinValue{};
        }

        auto result = createHeightOutput(w, h);
        auto macroOutput = createMaskOutput(w, h);
        auto ridgeOutput = createMaskOutput(w, h);
        auto valleyOutput = createMaskOutput(w, h);

        const float terrainSize = (std::max)(tctx->scale_xz, 1.0f);
        const float heightScale = (std::max)(std::abs(tctx->scale_y), 0.001f);
        const float cellMeters = terrainSize / static_cast<float>((std::max)(w, h) - 1);
        const float samplesPerBand = resolutionBandLimit
            ? (std::max)(samplesPerDetail, 2.0f) : 2.0f;
        const int requestedBands = clampValue(octaves, 1, 12);
        const float rough = clampValue(terrainRoughness, 0.0f, 1.0f);
        const float relief = (std::max)(reliefMeters, 0.0f);

        // Feature Size is the world-space wavelength of the largest landform.
        // The multifractal generates every finer band from it internally, so a
        // single ladder anchored here replaces the old per-layer coordinate
        // multipliers (0.40 ... 5.2) that made the control read 2.2-2.5x off.
        // Auto sizes the largest landform to the terrain it sits on. A fixed
        // metre value cannot: the shipped 600 m default reads as a broad valley
        // on a 1 km tile and as one of seven repeats on a 4 km one, and past
        // that repeat count the tile carries no landform wider than 600 m at
        // ANY other setting. Measured with terrain.landform_stats on a 4096 m
        // terrain: widening the relief window from a quarter of the tile to
        // half of it added 5% more relief at 600 m against 37% at 2048 m -
        // i.e. at the shipped default the field was already uncorrelated
        // before reaching the tile's own scale.
        const float authoredFeature = autoFeatureSize
            ? terrainSize * 0.45f : featureSizeMeters;
        const float feature = (std::max)(authoredFeature, cellMeters * 4.0f);
        lastFeatureMeters = feature;
        const float hurst = 1.05f - rough * 0.40f;
        // Bands are limited against the shortest wavelength any layer reaches,
        // anisotropic stretch included, rather than against a nominal figure.
        const int bandCount = landformBandCount(feature / 1.6f, cellMeters,
            samplesPerBand, requestedBands);
        // Publish what the guard actually allowed, so the panel can show the gap
        // between the authored band count and the resolvable one.
        lastEffectiveBands = bandCount;
        lastFinestBandMeters = (feature / 1.6f) /
            std::pow(2.0f, static_cast<float>(bandCount - 1));
        const float warpMeters = feature * clampValue(warp_strength, 0.0f, 1.0f);
        const float angle = terrainDirection * 0.017453292519943295f;
        const float rotCos = std::cos(angle), rotSin = std::sin(angle);

        // Two-scale domain warp: a broad meander plus medium sinuosity. Applied
        // before the range rotation so the warp travels with the landform.
        auto warpedCoords = [&](int x, int y, float& outX, float& outZ) {
            const float worldX = ((float)x / (float)(w - 1) - 0.5f) * terrainSize;
            const float worldZ = ((float)y / (float)(h - 1) - 0.5f) * terrainSize;
            const float broad = feature * 2.0f;
            float px = worldX + landformSignedFbm(worldX / broad, worldZ / broad,
                seed + 101, 3, 0.55f) * warpMeters * 0.42f;
            float pz = worldZ + landformSignedFbm((worldX + broad * 1.7f) / broad,
                (worldZ - broad * 0.9f) / broad, seed + 211, 3, 0.55f) * warpMeters * 0.42f;
            const float medium = feature * 0.5f;
            const float mx = px + landformSignedFbm(px / medium, pz / medium,
                seed + 307, 3, 0.55f) * warpMeters * 0.10f;
            const float mz = pz + landformSignedFbm((px + medium * 1.7f) / medium,
                (pz - medium * 0.9f) / medium, seed + 517, 3, 0.55f) * warpMeters * 0.10f;
            outX = (mx * rotCos + mz * rotSin) / feature;
            outZ = (-mx * rotSin + mz * rotCos) / feature;
        };

        std::vector<float> field(static_cast<size_t>(w) * static_cast<size_t>(h), 0.0f);

        if (terrainModel != TerrainNoiseModel::RawNoise) {
            const float valleyAmount = clampValue(valleyStrength, 0.0f, 1.0f);
            // Per-model erosion character. Orogenic dissects hard, Continental
            // keeps broad low basins, Highlands is old, damped and rounded.
            float mfScale = 1.0f, mfHurst = hurst, mfDamping = 0.13f, mfRidge = 0.55f;
            int mfSeed = seed + 709;
            // Landmass organisation, per model: how much dissection the lowland
            // keeps, how much of the relief the dissected shape owns, and how
            // far the massifs themselves stand up.
            //
            // The floor is not a small number. At 0.10 the lowland measured
            // 1.6 m of local relief against 134 m on the tile - a floor, not
            // country - and over half the map came back under 3 degrees. The
            // massif term was the flattener: a smoothstepped 3-band field
            // carrying as much of the range as the whole dissection did.
            float dissectFloor = 0.28f, shapeWeight = 0.95f, upliftWeight = 0.62f;
            if (terrainModel == TerrainNoiseModel::Continental) {
                mfScale = 1.5f; mfHurst = hurst + 0.06f; mfDamping = 0.16f; mfRidge = 0.50f;
                dissectFloor = 0.20f; shapeWeight = 0.85f; upliftWeight = 0.55f;
            } else if (terrainModel == TerrainNoiseModel::Highlands) {
                mfScale = 0.9f; mfHurst = hurst + 0.22f; mfDamping = 0.22f; mfRidge = 0.30f;
                mfSeed = seed + 1301;
                dissectFloor = 0.35f; shapeWeight = 0.95f; upliftWeight = 0.45f;
            }

            const int broadBands = (std::min)(bandCount, 3);
            const int plainBands = (std::min)(bandCount, 6);

            // Pass 1: where the land is high, and where it is not. This runs
            // BEFORE the shape so the shape can read it - crest sharpening has
            // to know whether it is standing on a massif.
            std::vector<float> massifField(field.size(), 0.0f);
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    float qx = 0.0f, qz = 0.0f;
                    warpedCoords(x, y, qx, qz);
                    massifField[static_cast<size_t>(y) * w + x] =
                        terrainModel == TerrainNoiseModel::Continental
                            ? landformSignedFbm(qx * 0.8f, qz * 0.8f, seed + 307,
                                                plainBands, 0.52f) * 0.5f + 0.5f
                        : terrainModel == TerrainNoiseModel::Highlands
                            ? landformBillowFbm(qx * 0.75f, qz * 0.75f, seed + 1103,
                                                broadBands, 0.5f)
                            : landformFbm(qx / 2.2f, qz / 2.2f, seed + 1301,
                                          broadBands, 0.55f);
                }
            }

            // Sparse massifs, and the gentle country between them, as an
            // authored AREA rather than a threshold guessed in field units:
            // take the uplift field's quantile at the requested lowland
            // fraction and rescale above it, with a smoothstep toe so the
            // basin-to-upland transition still has no edge.
            //
            // What this replaces mattered more than it looked. Dissection used
            // to be multiplied by (0.50 + uplift * 0.95), so it never fell
            // below half strength ANYWHERE - measurably, local relief across 64
            // tiles varied by a factor of 1.9, which is a homogeneous fractal,
            // not a landscape. There was nowhere flat to put anything.
            const float lowland = clampValue(lowlandFraction, 0.0f, 0.80f);
            landformFitToUnitRange(massifField, 0.0005f);
            float massifPivot = 0.0f;
            if (lowland > 0.0f && massifField.size() >= 16) {
                std::vector<float> sorted(massifField);
                const size_t k = (std::min)(sorted.size() - 1, static_cast<size_t>(
                    static_cast<double>(sorted.size()) * lowland));
                std::nth_element(sorted.begin(), sorted.begin() + k, sorted.end());
                massifPivot = sorted[k];
            }
            const float massifSpan = (std::max)(1.0f - massifPivot, 1.0e-4f);
            const int massifCells = static_cast<int>(massifField.size());
            int lowlandCells = 0;
            #pragma omp parallel for schedule(static) reduction(+:lowlandCells)
            for (int i = 0; i < massifCells; ++i) {
                const size_t index = static_cast<size_t>(i);
                const float t = clampValue(
                    (massifField[index] - massifPivot) / massifSpan, 0.0f, 1.0f);
                const float shaped = t * t * (3.0f - 2.0f * t);
                massifField[index] = shaped;
                if (shaped < 0.05f) lowlandCells += 1;
            }
            lastLowlandFraction = static_cast<float>(lowlandCells) /
                (std::max)(static_cast<float>(massifCells), 1.0f);

            // Pass 2: the landform shape, at two band counts.
            //
            //   shapeField   the eroded multifractal, every resolvable band
            //   broadField   the SAME field truncated to its coarse bands
            //
            // broadField is not a second landform. Same seed, same start
            // coordinate, same crest blend, fewer octaves - so blending towards
            // it drops fine detail rather than painting different terrain, and
            // the lowlands carry broad rolling ground instead of a shrunk copy
            // of the mountains. That is also why it is fitted with shapeField's
            // range and not its own.
            //
            // ★ Crest sharpening rises with the massif. Rock outcrops where the
            // ground is being pushed up and stripped; lowland is mantled in its
            // own debris and rounds off. A constant crest blend gives the same
            // whaleback everywhere, which is what "the mountains have no rock
            // in them" looks like in a heightfield.
            std::vector<float> shapeField(field.size(), 0.0f);
            std::vector<float> broadField(field.size(), 0.0f);
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t index = static_cast<size_t>(y) * w + x;
                    float qx = 0.0f, qz = 0.0f;
                    warpedCoords(x, y, qx, qz);
                    const float crest = clampValue(
                        mfRidge * (0.40f + 0.85f * massifField[index]), 0.0f, 1.0f);
                    shapeField[index] = landformErodedFbm(qx * mfScale, qz * mfScale,
                        mfSeed, bandCount, mfHurst, mfDamping, crest);
                    broadField[index] = landformErodedFbm(qx * mfScale, qz * mfScale,
                        mfSeed, broadBands, mfHurst, mfDamping, crest);
                }
            }
            // Fitted before composition because the terms below read the shape
            // non-linearly, and an unfitted range would drift with the band
            // count and silently change every one of those constants.
            float shapeLow = 0.0f, shapeSpan = 1.0f;
            if (landformMeasureUnitRange(shapeField, 0.0005f, shapeLow, shapeSpan)) {
                landformApplyUnitRange(shapeField, shapeLow, shapeSpan);
                landformApplyUnitRange(broadField, shapeLow, shapeSpan);
            }

            // Pass 3: compose the model around the organised landmass.
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t index = static_cast<size_t>(y) * w + x;
                    const float massif = massifField[index];
                    const float detailed = shapeField[index];
                    const float broad = broadField[index];
                    // Detail follows relief, which is also what real ground
                    // does: steep country is rough, valley floors are not.
                    const float shape = broad + (detailed - broad) * massif;
                    const float dissect = dissectFloor + (1.0f - dissectFloor) * massif;
                    const float valley = clampValue(1.0f - shape * 1.7f, 0.0f, 1.0f);

                    float height = shape * dissect * shapeWeight + massif * upliftWeight;
                    if (terrainModel == TerrainNoiseModel::Orogenic)
                        height -= valley * valleyAmount * 0.10f * dissect;

                    field[index] = std::isfinite(height) ? height : 0.0f;
                    (*macroOutput.data)[index] = clampValue(massif, 0.0f, 1.0f);
                    (*ridgeOutput.data)[index] = clampValue(detailed * massif, 0.0f, 1.0f);
                    (*valleyOutput.data)[index] = valley;
                }
            }
        } else {
            const int rawBands = landformBandCount(feature, cellMeters,
                samplesPerBand, requestedBands);
            const float persistence = clampValue(persistance, 0.05f, 0.95f);
            const float cellJitter = clampValue(jitter, 0.0f, 1.0f);
            const int noiseSeed = seed;

            // Worley cells on the shared integer hash. The previous sin()-based
            // hash repeated on a diagonal lattice and lost precision far from the
            // origin, which is where the visible tiling came from.
            auto worley = [noiseSeed, cellJitter](float x, float y) {
                const float bx = std::floor(x), by = std::floor(y);
                const int ix = static_cast<int>(bx), iy = static_cast<int>(by);
                const float fx = x - bx, fy = y - by;
                float nearest = 8.0f, second = 8.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const uint32_t hx = landformGradientHash(ix + dx, iy + dy, noiseSeed);
                        const uint32_t hy = landformGradientHash(ix + dx, iy + dy, noiseSeed + 7919);
                        const float ox = static_cast<float>(hx & 0xffffu) / 65535.0f;
                        const float oy = static_cast<float>(hy & 0xffffu) / 65535.0f;
                        const float px = static_cast<float>(dx) + 0.5f + (ox - 0.5f) * cellJitter - fx;
                        const float py = static_cast<float>(dy) + 0.5f + (oy - 0.5f) * cellJitter - fy;
                        const float distance = std::sqrt(px * px + py * py);
                        if (distance < nearest) { second = nearest; nearest = distance; }
                        else if (distance < second) { second = distance; }
                    }
                }
                return second - nearest;
            };

            #pragma omp parallel for schedule(static)
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t index = static_cast<size_t>(y) * w + x;
                    const float worldX = ((float)x / (float)(w - 1) - 0.5f) * terrainSize;
                    const float worldZ = ((float)y / (float)(h - 1) - 0.5f) * terrainSize;
                    const float nx = worldX / feature;
                    const float ny = worldZ / feature;

                    float value = 0.0f;
                    switch (noiseType) {
                        case NoiseType::Voronoi: {
                            float sum = 0.0f, amplitude = 1.0f, weight = 0.0f;
                            float cx = nx, cy = ny;
                            for (int octave = 0; octave < rawBands; ++octave) {
                                sum += clampValue(worley(cx, cy) * 1.35f, 0.0f, 1.0f) * amplitude;
                                weight += amplitude;
                                amplitude *= persistence;
                                cx = cx * 2.0f + 3.1f;
                                cy = cy * 2.0f + 7.7f;
                            }
                            value = weight > 1.0e-6f ? sum / weight : 0.0f;
                            break;
                        }
                        case NoiseType::Simplex: {
                            // Turbulence: absolute-folded fbm. Creases sit at the
                            // zero set, giving eroded badland character.
                            value = std::abs(landformSignedFbm(nx, ny, seed + 31, rawBands, persistence));
                            break;
                        }
                        case NoiseType::Ridge: {
                            const float sharpen = clampValue(ridge_offset, 0.5f, 2.0f);
                            value = std::pow(landformRidgedFbm(nx, ny, seed + 53,
                                rawBands, persistence), sharpen);
                            break;
                        }
                        case NoiseType::Billow: {
                            value = landformBillowFbm(nx, ny, seed + 71, rawBands, persistence);
                            break;
                        }
                        case NoiseType::Warped: {
                            const float wx = landformSignedFbm(nx * 0.5f, ny * 0.5f,
                                seed + 97, (std::min)(rawBands, 3), 0.55f) *
                                clampValue(warp_strength, 0.0f, 1.0f) * 1.5f;
                            const float wy = landformSignedFbm(nx * 0.5f + 5.2f, ny * 0.5f + 1.3f,
                                seed + 131, (std::min)(rawBands, 3), 0.55f) *
                                clampValue(warp_strength, 0.0f, 1.0f) * 1.5f;
                            value = landformFbm(nx + wx, ny + wy, seed + 173, rawBands, persistence);
                            break;
                        }
                        case NoiseType::Perlin:
                        default: {
                            value = landformFbm(nx, ny, seed + 17, rawBands, persistence);
                            break;
                        }
                    }
                    field[index] = std::isfinite(value) ? value : 0.0f;
                }
            }
        }

        // Fit the realised distribution, not the theoretical one. A normalised
        // fbm only reaches its own extremes when every octave peaks together, so
        // an unfitted composition delivered roughly a quarter of the authored
        // Relief. After this, Relief is metres of terrain, measured.
        landformFitToUnitRange(field, 0.0005f);

        const int sampleCount = static_cast<int>(field.size());
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < sampleCount; ++i) field[static_cast<size_t>(i)] *= relief;

        // Angle-of-repose conditioning. Droplet and thermal solvers stall on
        // sub-cell needles, so the base handed to them is slope-bounded first.
        if (slopeLimitDegrees < 89.0f) {
            landformLimitSlope(field, w, h, cellMeters, slopeLimitDegrees, 24);
        }

        // Refit so the authored Relief is what the terrain actually spans after
        // conditioning. Terrain-aware micro geometry belongs to Surface Relief.
        landformFitToUnitRange(field, 0.0f);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < sampleCount; ++i) {
            const size_t index = static_cast<size_t>(i);
            (*result.data)[index] =
                (baseElevationMeters + field[index] * relief) / heightScale;
        }

        // Raw generators have no geological interpretation of their own, so the
        // auxiliary pins publish elevation bands rather than staying silently
        // zero the way they used to whenever a terrain model was not selected.
        if (terrainModel == TerrainNoiseModel::RawNoise) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sampleCount; ++i) {
                const size_t index = static_cast<size_t>(i);
                const float normalized = field[index];
                (*macroOutput.data)[index] = normalized;
                (*ridgeOutput.data)[index] = landformSmoothstep(0.60f, 0.95f, normalized);
                (*valleyOutput.data)[index] = 1.0f - landformSmoothstep(0.05f, 0.40f, normalized);
            }
        }

        ctx.setCachedValue(id, 0, result);
        ctx.setCachedValue(id, 1, macroOutput);
        ctx.setCachedValue(id, 2, ridgeOutput);
        ctx.setCachedValue(id, 3, valleyOutput);
        if (outputIndex == 1) return NodeSystem::PinValue{macroOutput};
        if (outputIndex == 2) return NodeSystem::PinValue{ridgeOutput};
        if (outputIndex == 3) return NodeSystem::PinValue{valleyOutput};
        return result;
    }

    NodeSystem::PinValue MountainRangeNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        if (!tctx || tctx->width < 2 || tctx->height < 2) {
            ctx.addError(id, "Mountain Range requires a terrain context");
            return NodeSystem::PinValue{};
        }
        const auto base = getHeightInput(0, ctx);
        const auto mask = getHeightInput(1, ctx);
        const int w = base.isValid() ? base.width : tctx->width;
        const int h = base.isValid() ? base.height : tctx->height;
        if (mask.isValid() && (mask.width != w || mask.height != h)) {
            ctx.addError(id, "Mountain Range inputs must use the same resolution");
            return NodeSystem::PinValue{};
        }

        std::array<NodeSystem::Image2DData, 6> result = {
            createHeightOutput(w, h), createMaskOutput(w, h), createMaskOutput(w, h),
            createMaskOutput(w, h), createMaskOutput(w, h), createMaskOutput(w, h)
        };
        const float terrainSize = std::isfinite(tctx->scale_xz)
            ? (std::max)(tctx->scale_xz, 1.0f) : 100.0f;
        const float heightScale = std::isfinite(tctx->scale_y)
            ? (std::max)(std::abs(tctx->scale_y), 0.001f) : 10.0f;
        const float rangeCellMeters =
            terrainSize / static_cast<float>((std::max)(w - 1, h - 1));
        const float safeWidthMeters = (std::max)(widthFraction * terrainSize,
            (std::max)(rangeCellMeters * 4.0f, 8.0f));
        const float halfWidth = safeWidthMeters * 0.5f;
        const float halfLength = (std::max)(lengthFraction * terrainSize * 0.5f, 25.0f);
        const float radians = direction * 0.017453292519943295f;
        const float cs = std::cos(radians), sn = std::sin(radians);
        const float cellMeters = terrainSize / static_cast<float>((std::max)(w - 1, h - 1));
        // Each band remains in metres. Four samples per wavelength prevent a
        // resolution change from inventing unresolved high-frequency terrain.
        const float macroScale = (std::max)(safeWidthMeters * 0.72f, 90.0f);
        const float ridgeScale = (std::max)(safeWidthMeters * 0.18f, cellMeters * 4.0f);
        const float detailScale = (std::max)(safeWidthMeters * 0.045f, cellMeters * 4.0f);
        const float foothillScale = (std::max)(safeWidthMeters * 0.30f, cellMeters * 4.0f);
        const auto safeOctaves = [cellMeters](float wavelength, int requested) {
            return landformBandCount(wavelength, cellMeters, 4.0f, requested);
        };
        const int macroOctaves = safeOctaves(macroScale, 4);
        const int ridgeOctaves = safeOctaves(ridgeScale, 5);
        const int detailOctaves = safeOctaves(detailScale, 4);
        const int foothillOctaves = safeOctaves(foothillScale, 4);
        std::array<float, 6> branchRandomValues{};
        for (int i = 0; i < 6; ++i) {
            branchRandomValues[(size_t)i] = landformFbm(
                (float)i * 3.17f, seed * 0.011f, seed + i * 97, 2, 0.5f);
        }
        std::array<float, 5> valleyRandomValues{};
        for (int i = 0; i < 5; ++i) {
            valleyRandomValues[(size_t)i] = landformFbm(
                (float)i * 2.71f, seed * 0.023f, seed + 1201 + i * 67, 2, 0.5f);
        }
        constexpr int massifCount = 7;
        std::array<float, massifCount> massifAnchors{};
        std::array<float, massifCount> massifHeights{};
        std::array<float, massifCount> massifAlongRadii{};
        std::array<float, massifCount> massifAcrossRadii{};
        for (int i = 0; i < massifCount; ++i) {
            const float r0 = landformHash(i, seed + 2903, seed + 17);
            const float r1 = landformHash(i, seed + 3011, seed + 31);
            const float r2 = landformHash(i, seed + 3209, seed + 47);
            const float t = massifCount > 1 ? (float)i / (massifCount - 1) : 0.5f;
            massifAnchors[(size_t)i] = (-0.82f + t * 1.64f) * halfLength +
                (r0 - 0.5f) * halfLength * 0.13f;
            massifHeights[(size_t)i] = 0.62f + r1 * 0.46f;
            massifAlongRadii[(size_t)i] = halfLength / (massifCount - 1) * (0.78f + r2 * 0.52f);
            massifAcrossRadii[(size_t)i] = halfWidth * (0.48f + r0 * 0.30f);
        }
        std::vector<float> generatedMeters(static_cast<size_t>(w) * h, 0.0f);

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t index = static_cast<size_t>(y) * w + x;
                const float worldX = (static_cast<float>(x) / static_cast<float>(w - 1) - centerX) * terrainSize;
                const float worldZ = (static_cast<float>(y) / static_cast<float>(h - 1) - centerY) * terrainSize;
                const float along = worldX * cs + worldZ * sn;
                const float across = -worldX * sn + worldZ * cs;
                const float alongAbs = std::abs(along);
                const float longitudinal = 1.0f - landformSmoothstep(halfLength * 0.72f, halfLength, alongAbs);
                const float warpMacro = landformFbm(along / macroScale + seed * 0.013f,
                    seed * 0.007f, seed, macroOctaves, 0.55f) * 2.0f - 1.0f;
                const float warpMedium = landformFbm(along / ridgeScale - seed * 0.009f,
                    seed * 0.017f, seed + 59, (std::min)(3, ridgeOctaves), 0.52f) * 2.0f - 1.0f;
                const float warpedAcross = across - (warpMacro * 0.78f + warpMedium * 0.22f) *
                    halfWidth * warp * 1.45f;
                const float normalizedDistance = std::abs(warpedAcross) / halfWidth;
                const float broadMass = std::exp(-std::pow(normalizedDistance,
                    1.15f + massif * 1.35f));
                const float ridgeCore = std::exp(-std::pow(normalizedDistance /
                    (0.12f + 0.16f * (1.0f - massif)), ridgeSharpness));
                const float foot = std::exp(-std::pow(normalizedDistance / 1.65f, 1.7f));
                const float peakNoise = landformRidgedFbm(along / ridgeScale + seed * 0.021f,
                    warpedAcross / (ridgeScale * 2.8f) - seed * 0.009f, seed + 131, ridgeOctaves, 0.53f);
                // The broad envelope only locates the range. Its elevation must
                // vary at massif scale or a long range becomes a raised mesa.
                const float massifNoise = landformFbm(
                    along / (macroScale * 0.72f) + seed * 0.0041f,
                    warpedAcross / (macroScale * 1.65f) - seed * 0.0063f,
                    seed + 271, macroOctaves, 0.56f);
                const float summitChain = landformRidgedFbm(
                    along / (macroScale * 0.42f) - seed * 0.0027f,
                    warpedAcross / (macroScale * 2.4f) + seed * 0.0039f,
                    seed + 389, (std::min)(3, macroOctaves), 0.54f);
                const float crestVariation = clampValue(
                    0.38f + massifNoise * 0.50f + summitChain * peakVariation * 0.38f,
                    0.30f, 1.18f);
                const float sideBias = clampValue(1.0f + asymmetry *
                    (warpedAcross >= 0.0f ? 1.0f : -1.0f), 0.15f, 1.85f);
                // Build the orogen from overlapping 2D massifs, not from one
                // extruded ribbon. A smooth p-norm union retains individual
                // summits and creates real saddles between them without max seams.
                float massifPowerSum = 0.0f;
                for (int massifIndex = 0; massifIndex < massifCount; ++massifIndex) {
                    const float da = (along - massifAnchors[(size_t)massifIndex]) /
                        (std::max)(massifAlongRadii[(size_t)massifIndex], cellMeters * 4.0f);
                    const float dc = warpedAcross /
                        (std::max)(massifAcrossRadii[(size_t)massifIndex], cellMeters * 4.0f);
                    const float kernel = std::exp(-(da * da * 1.35f + dc * dc * 0.82f)) *
                        massifHeights[(size_t)massifIndex];
                    massifPowerSum += kernel * kernel * kernel;
                }
                const float massifChain = std::cbrt((std::max)(massifPowerSum, 0.0f));
                float uplift = ((broadMass * (0.16f + massif * 0.12f) +
                    massifChain * (0.62f + massif * 0.16f) * crestVariation) * sideBias +
                    foot * foothills * 0.10f) * longitudinal;
                float ridge = ridgeCore * longitudinal;
                float branchUplift = 0.0f;

                // Alternating side branches originate along the primary spine.
                for (int branchIndex = 0; branchIndex < 6; ++branchIndex) {
                    const float branchRandom = branchRandomValues[(size_t)branchIndex];
                    const float anchor = (-0.42f + branchIndex * 0.168f +
                        (branchRandom - 0.5f) * 0.07f) * halfLength * 2.0f;
                    const float branchAlong = along - anchor;
                    const float branchLength = halfLength * (0.28f + branchRandom * 0.28f);
                    if (branchAlong <= 0.0f || branchAlong >= branchLength) continue;
                    const float side = ((branchIndex + (seed & 1)) & 1) ? 1.0f : -1.0f;
                    const float branchAngle = 0.38f + branchRandom * 0.48f;
                    const float branchAxis = warpedAcross - side * branchAlong * branchAngle;
                    const float branchEnd = std::sin(clampValue(branchAlong / branchLength, 0.0f, 1.0f) * 3.14159265f);
                    const float branchRidge = std::exp(-std::pow(std::abs(branchAxis) /
                        (halfWidth * (0.18f + branchRandom * 0.12f)), 1.55f)) *
                        branchEnd * longitudinal * branches;
                    // Probabilistic/smooth union: intersecting ridges merge
                    // without the hard crease generated by max(a,b).
                    branchUplift = 1.0f - (1.0f - branchUplift) * (1.0f - clampValue(branchRidge, 0.0f, 1.0f));
                    ridge = 1.0f - (1.0f - ridge) * (1.0f - clampValue(branchRidge, 0.0f, 1.0f));
                }

                // Distinct geological bands: ridged rock fabric for the range,
                // anisotropic slope texture, and billow-dominated foothills.
                // Rock fabric comes from the derivative-damped fbm, not from a
                // ridged band. A ridged band at these scales lays closed crest
                // cells over the flanks; combined with the strong anisotropy it
                // previously carried, that read as vertical curtains combed down
                // the slope. Directionality belongs to the range envelope above.
                const float rockFabric = landformErodedFbm(
                    along / ridgeScale + seed * 0.01f,
                    warpedAcross / (ridgeScale * 0.88f) - seed * 0.017f,
                    seed + 47, ridgeOctaves, 0.92f, 0.14f, 0.45f) * 0.5f + 0.5f;
                const float slopeGrooves = landformErodedFbm(
                    along / (detailScale * 1.35f) + seed * 0.031f,
                    warpedAcross / detailScale, seed + 347, detailOctaves,
                    0.88f, 0.10f, 0.55f) * 0.5f + 0.5f;
                const float roundedFoot = landformBillowFbm(
                    worldX / foothillScale, worldZ / foothillScale,
                    seed + 719, foothillOctaves, 0.54f);
                const float interior = clampValue(1.0f - normalizedDistance, 0.0f, 1.0f);

                // Sinuous transverse catchments precondition broad valleys.
                // Hydraulic erosion subsequently selects and matures them; this
                // is a drainage likelihood field, not baked river carving.
                float valleySeed = 0.0f;
                const float drainageBend = (landformFbm(warpedAcross / macroScale,
                    seed * 0.0031f, seed + 1601, 3, 0.53f) - 0.5f) * ridgeScale;
                const float slopeReach = landformSmoothstep(0.04f, 0.18f, normalizedDistance) *
                    (1.0f - landformSmoothstep(1.05f, 1.55f, normalizedDistance));
                for (int valleyIndex = 0; valleyIndex < 5; ++valleyIndex) {
                    const float vr = valleyRandomValues[(size_t)valleyIndex];
                    const float anchor = (-0.40f + valleyIndex * 0.20f + (vr - 0.5f) * 0.08f) *
                        halfLength * 2.0f;
                    const float bend = drainageBend * (0.72f + valleyIndex * 0.11f);
                    const float valleyWidth = (std::max)(ridgeScale * (0.34f + vr * 0.34f), cellMeters * 2.0f);
                    const float distance = std::abs(along - anchor - bend);
                    const float channel = std::exp(-std::pow(distance / valleyWidth, 1.65f));
                    valleySeed = (std::max)(valleySeed, channel * slopeReach * longitudinal);
                }

                // Fine tributaries are a separate anisotropic field. They join
                // the broad transverse catchments instead of appearing as five
                // isolated brush strokes in the diagnostic preview.
                const float tributaryRidges = landformRidgedFbm(
                    along / (ridgeScale * 0.72f) + drainageBend / macroScale,
                    warpedAcross / (ridgeScale * 1.65f), seed + 1877, ridgeOctaves, 0.52f);
                const float tributaries = std::pow(clampValue(tributaryRidges, 0.0f, 1.0f), 3.4f) *
                    slopeReach * longitudinal;
                valleySeed = clampValue((std::max)(valleySeed, tributaries * 0.72f), 0.0f, 1.0f);

                const float fractureA = landformRidgedFbm(
                    (worldX + worldZ * 0.31f) / detailScale,
                    (worldZ - worldX * 0.17f) / (detailScale * 3.2f), seed + 2081, (std::min)(3, detailOctaves), 0.50f);
                const float fractureB = landformRidgedFbm(
                    (worldX - worldZ * 0.24f) / (detailScale * 1.35f),
                    (worldZ + worldX * 0.21f) / (detailScale * 3.8f), seed + 2371, (std::min)(3, detailOctaves), 0.50f);
                const float fracture = clampValue(
                    std::pow((std::max)(fractureA, fractureB), 3.2f) * interior * longitudinal,
                    0.0f, 1.0f);
                const float hardness = clampValue(0.34f + ridge * 0.42f +
                    rockFabric * 0.24f - fracture * 0.36f - valleySeed * 0.18f, 0.0f, 1.0f);
                const float rawMask = mask.isValid() ? (*mask.data)[index] : 1.0f;
                const float authoredMask = std::isfinite(rawMask) ? clampValue(rawMask, 0.0f, 1.0f) : 0.0f;
                const float rawBaseHeight = base.isValid() ? (*base.data)[index] : 0.0f;
                const float baseHeight = std::isfinite(rawBaseHeight) ? rawBaseHeight : 0.0f;
                // Every spectral band owns a metre amplitude. Detail can no
                // longer multiply the full mountain relief into vertical needles.
                const float macroMeters = uplift * reliefMeters;
                const float primaryRidgeMeters = ridgeCore * longitudinal *
                    (0.12f + peakVariation * 0.13f) * reliefMeters * (0.38f + peakNoise * 0.62f);
                const float branchMeters = branchUplift * reliefMeters * branches * 0.13f;
                // Detail bands are centred on the substrate's published means, not
                // on 0.5. A ridged field is bottom-heavy by construction; treating
                // it as symmetric biases every fabric band downward.
                // Both fabrics are now signed fields remapped to [0,1], so they
                // are centred on 0.5 and carry the full authored amplitude.
                const float rockMeters = (rockFabric - 0.5f) * reliefMeters * detail * 0.22f * interior;
                const float grooveMeters = (slopeGrooves - 0.5f) * reliefMeters * detail * 0.09f * interior;
                const float footMeters = (roundedFoot - kLandformBillowMean) * reliefMeters * foothills * 0.055f * foot;
                const float valleyMeters = valleySeed * reliefMeters * (0.12f + branches * 0.10f);
                const float displacementMeters = (std::max)(0.0f, macroMeters + primaryRidgeMeters +
                    branchMeters + rockMeters + grooveMeters + footMeters - valleyMeters);
                generatedMeters[index] = displacementMeters * authoredMask;
                (*result[0].data)[index] = baseHeight + generatedMeters[index] / heightScale;
                (*result[1].data)[index] = clampValue(displacementMeters /
                    (std::max)(reliefMeters, 0.001f) * authoredMask, 0.0f, 1.0f);
                (*result[2].data)[index] = clampValue((std::max)(ridge, rockFabric * interior * 0.62f) * authoredMask, 0.0f, 1.0f);
                (*result[3].data)[index] = clampValue(valleySeed * authoredMask, 0.0f, 1.0f);
                const float geologyInfluence = clampValue(authoredMask * longitudinal *
                    (foot * 0.85f + interior * 0.15f), 0.0f, 1.0f);
                (*result[4].data)[index] = clampValue(0.5f +
                    (hardness - 0.5f) * geologyInfluence, 0.0f, 1.0f);
                (*result[5].data)[index] = clampValue(fracture * authoredMask, 0.0f, 1.0f);
            }
        }

        // A heightfield cannot represent overhangs, but it can still receive a
        // one-cell wall from combined spectral bands. Apply a short, lowering-
        // only angle-of-repose pass to generated relief. It removes numerical
        // needles without blurring valleys or modifying the authored base input.
        const float slopeDegrees = 43.0f + (ridgeSharpness / 8.0f) * 12.0f;
        landformLimitSlope(generatedMeters, w, h, cellMeters, slopeDegrees, 16);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t index = static_cast<size_t>(y) * w + x;
                const float rawBaseHeight = base.isValid() ? (*base.data)[index] : 0.0f;
                const float baseHeight = std::isfinite(rawBaseHeight) ? rawBaseHeight : 0.0f;
                (*result[0].data)[index] = baseHeight + generatedMeters[index] / heightScale;
            }
        }
        for (int i = 0; i < 6; ++i) ctx.setCachedValue(id, i, result[(size_t)i]);
        return outputIndex >= 0 && outputIndex < 6
            ? NodeSystem::PinValue{result[(size_t)outputIndex]}
            : NodeSystem::PinValue{};
    }

    const char* MountainRangeNode::getPresetName(MountainLandformPreset value) {
        switch (value) {
            case MountainLandformPreset::AlpineChain: return "Alpine Chain";
            case MountainLandformPreset::RoundedMassif: return "Rounded Massif";
            case MountainLandformPreset::DesertRanges: return "Desert Ranges";
            case MountainLandformPreset::CoastalMountains: return "Coastal Mountains";
            case MountainLandformPreset::VolcanicHighlands: return "Volcanic Highlands";
            case MountainLandformPreset::Custom: return "Custom";
        }
        return "Alpine Chain";
    }

    void MountainRangeNode::applyPreset(MountainLandformPreset value) {
        preset = value;
        switch (value) {
            case MountainLandformPreset::AlpineChain:
                lengthFraction = 1.05f; widthFraction = 0.28f; reliefMeters = 120.0f;
                ridgeSharpness = 3.2f; warp = 0.32f; branches = 0.62f; detail = 0.24f;
                massif = 0.46f; foothills = 0.38f; peakVariation = 0.58f; asymmetry = 0.12f;
                break;
            case MountainLandformPreset::RoundedMassif:
                lengthFraction = 0.72f; widthFraction = 0.45f; reliefMeters = 76.0f;
                ridgeSharpness = 1.45f; warp = 0.18f; branches = 0.28f; detail = 0.12f;
                massif = 0.88f; foothills = 0.70f; peakVariation = 0.24f; asymmetry = 0.05f;
                break;
            case MountainLandformPreset::DesertRanges:
                lengthFraction = 1.10f; widthFraction = 0.22f; reliefMeters = 62.0f;
                ridgeSharpness = 2.5f; warp = 0.15f; branches = 0.36f; detail = 0.10f;
                massif = 0.38f; foothills = 0.22f; peakVariation = 0.34f; asymmetry = 0.28f;
                break;
            case MountainLandformPreset::CoastalMountains:
                lengthFraction = 1.20f; widthFraction = 0.26f; reliefMeters = 90.0f;
                ridgeSharpness = 2.65f; warp = 0.42f; branches = 0.48f; detail = 0.20f;
                massif = 0.52f; foothills = 0.32f; peakVariation = 0.45f; asymmetry = 0.46f;
                break;
            case MountainLandformPreset::VolcanicHighlands:
                lengthFraction = 0.62f; widthFraction = 0.51f; reliefMeters = 105.0f;
                ridgeSharpness = 1.75f; warp = 0.36f; branches = 0.18f; detail = 0.28f;
                massif = 0.92f; foothills = 0.58f; peakVariation = 0.62f; asymmetry = 0.02f;
                break;
            case MountainLandformPreset::Custom:
                break;
        }
        dirty = true;
    }

    void MountainRangeNode::drawContent() {
        bool edited = false;
        int presetIndex = static_cast<int>(preset);
        const char* presetNames[] = { "Alpine Chain", "Rounded Massif", "Desert Ranges",
                                      "Coastal Mountains", "Volcanic Highlands", "Custom" };
        if (ImGui::Combo("Landform", &presetIndex, presetNames, IM_ARRAYSIZE(presetNames)))
            applyPreset(static_cast<MountainLandformPreset>(presetIndex));
        edited |= ImGui::DragInt("Seed", &seed, 1.0f);
        edited |= ImGui::SliderFloat("Direction", &direction, 0.0f, 360.0f, "%.0f deg");
        edited |= ImGui::SliderFloat("Center X", &centerX, 0.0f, 1.0f);
        edited |= ImGui::SliderFloat("Center Y", &centerY, 0.0f, 1.0f);
        edited |= ImGui::SliderFloat("Length", &lengthFraction, 0.05f, 1.5f, "%.2fx terrain");
        edited |= ImGui::SliderFloat("Range Width", &widthFraction, 0.02f, 1.2f, "%.2fx terrain");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip(
            "Width of the range as a fraction of the terrain, the same unit\n"
            "Length uses. Compare it against Length: a chain is narrow relative\n"
            "to its length, a massif is not.");
        edited |= ImGui::DragFloat("Relief", &reliefMeters, 5.0f, 0.0f, 20000.0f, "%.0f m");
        edited |= ImGui::SliderFloat("Ridge Sharpness", &ridgeSharpness, 0.5f, 8.0f);
        edited |= ImGui::SliderFloat("Warp", &warp, 0.0f, 1.0f);
        edited |= ImGui::SliderFloat("Branches", &branches, 0.0f, 1.0f);
        edited |= ImGui::SliderFloat("Surface Detail", &detail, 0.0f, 1.0f);
        edited |= ImGui::SliderFloat("Massif", &massif, 0.0f, 1.0f);
        edited |= ImGui::SliderFloat("Foothills", &foothills, 0.0f, 1.0f);
        edited |= ImGui::SliderFloat("Peak Variation", &peakVariation, 0.0f, 1.0f);
        edited |= ImGui::SliderFloat("Side Asymmetry", &asymmetry, -1.0f, 1.0f);
        if (edited) { preset = MountainLandformPreset::Custom; dirty = true; }
    }

    NodeSystem::PinValue BasinValleyNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto input = getHeightInput(0, ctx);
        const auto mask = getHeightInput(1, ctx);
        auto* tctx = getTerrainContext(ctx);
        if (!input.isValid() || !tctx || input.width < 2 || input.height < 2) {
            ctx.addError(id, "Basin & Valley requires a height input");
            return NodeSystem::PinValue{};
        }
        if (mask.isValid() && (mask.width != input.width || mask.height != input.height)) {
            ctx.addError(id, "Basin & Valley mask resolution mismatch");
            return NodeSystem::PinValue{};
        }
        const int w = input.width, h = input.height;
        auto heightOut = createHeightOutput(w, h);
        auto valleyOut = createMaskOutput(w, h);
        const float terrainSize = (std::max)(tctx->scale_xz, 1.0f);
        const float heightScale = (std::max)(std::abs(tctx->scale_y), 0.001f);
        const float halfWidth = (std::max)(widthMeters / terrainSize * 0.5f, 1.0f / (std::max)(w, h));
        const float depth = depthMeters / heightScale;
        const float radians = direction * 0.017453292519943295f;
        const float cs = std::cos(radians), sn = std::sin(radians);
        const float centerOffset = center - 0.5f;

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t index = static_cast<size_t>(y) * w + x;
                const float px = static_cast<float>(x) / static_cast<float>(w - 1) - 0.5f;
                const float py = static_cast<float>(y) / static_cast<float>(h - 1) - 0.5f;
                const float along = px * cs + py * sn;
                const float across = -px * sn + py * cs;
                const float noiseBend = (landformFbm(along * 5.0f + seed * 0.011f,
                    seed * 0.019f, seed, 3, 0.55f) * 2.0f - 1.0f) * halfWidth * meander;
                const float waveBend = std::sin((along + seed * 0.0007f) * 18.8495559f) * halfWidth * meander * 0.55f;
                const float normalizedDistance = std::abs(across - centerOffset - noiseBend - waveBend) / halfWidth;
                float valley = 0.0f;
                if (normalizedDistance < 1.0f) {
                    if (profile == ValleyProfile::UShape) {
                        const float shoulderT = clampValue((normalizedDistance - floorWidth) /
                            (std::max)(1.0f - floorWidth, 0.01f), 0.0f, 1.0f);
                        valley = 1.0f - landformSmoothstep(0.0f, shoulderSoftness, shoulderT);
                    } else {
                        valley = std::pow(1.0f - normalizedDistance,
                            0.65f + shoulderSoftness * 1.7f);
                    }
                }
                const float authoredMask = mask.isValid() ? clampValue((*mask.data)[index], 0.0f, 1.0f) : 1.0f;
                valley = clampValue(valley * authoredMask, 0.0f, 1.0f);
                (*heightOut.data)[index] = (*input.data)[index] - depth * valley;
                (*valleyOut.data)[index] = valley;
            }
        }
        ctx.setCachedValue(id, 0, heightOut);
        ctx.setCachedValue(id, 1, valleyOut);
        return outputIndex == 1 ? NodeSystem::PinValue{valleyOut} : NodeSystem::PinValue{heightOut};
    }

    void BasinValleyNode::drawContent() {
        bool edited = false;
        edited |= ImGui::DragInt("Seed", &seed, 1.0f);
        const char* profiles[] = { "V Valley", "U / Glacial Valley" };
        int profileIndex = static_cast<int>(profile);
        if (ImGui::Combo("Profile", &profileIndex, profiles, 2)) {
            profile = static_cast<ValleyProfile>(profileIndex); edited = true;
        }
        edited |= ImGui::SliderFloat("Direction", &direction, 0.0f, 360.0f, "%.0f deg");
        edited |= ImGui::SliderFloat("Position", &center, 0.0f, 1.0f);
        edited |= ImGui::DragFloat("Valley Width", &widthMeters, 5.0f, 1.0f, 100000.0f, "%.0f m");
        edited |= ImGui::DragFloat("Depth", &depthMeters, 2.0f, 0.0f, 10000.0f, "%.0f m");
        if (profile == ValleyProfile::UShape) edited |= ImGui::SliderFloat("Floor Width", &floorWidth, 0.0f, 0.9f);
        edited |= ImGui::SliderFloat("Meander", &meander, 0.0f, 1.0f);
        edited |= ImGui::SliderFloat("Shoulder", &shoulderSoftness, 0.05f, 1.0f);
        if (edited) dirty = true;
    }

    NodeSystem::PinValue TerrainDetailNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto input = getHeightInput(0, ctx);
        const auto mask = getHeightInput(1, ctx);
        auto* tctx = getTerrainContext(ctx);
        if (!input.isValid() || !tctx || input.width < 2 || input.height < 2) {
            ctx.addError(id, "Terrain Detail requires a height input");
            return NodeSystem::PinValue{};
        }
        if (mask.isValid() && (mask.width != input.width || mask.height != input.height)) {
            ctx.addError(id, "Terrain Detail mask resolution mismatch");
            return NodeSystem::PinValue{};
        }
        const int w = input.width, h = input.height;
        auto result = createHeightOutput(w, h);
        const float terrainSize = (std::max)(tctx->scale_xz, 1.0f);
        const float heightScale = (std::max)(std::abs(tctx->scale_y), 0.001f);
        const float macroCycles = terrainSize / (std::max)(macroSizeMeters, 1.0f);
        const float mediumCycles = terrainSize / (std::max)(mediumSizeMeters, 1.0f);
        const float microCycles = terrainSize / (std::max)(microSizeMeters, 0.1f);
        const float mean = preserveMean ? 0.5f : 0.0f;

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t index = static_cast<size_t>(y) * w + x;
                const float u = static_cast<float>(x) / static_cast<float>(w - 1);
                const float v = static_cast<float>(y) / static_cast<float>(h - 1);
                const float macro = landformFbm(u * macroCycles, v * macroCycles, seed, 4, roughness) - mean;
                const float medium = landformFbm(u * mediumCycles, v * mediumCycles, seed + 1709, 4, roughness) - mean;
                const float micro = landformFbm(u * microCycles, v * microCycles, seed + 3253, 3, roughness) - mean;
                const float displacementMeters = macro * macroAmountMeters +
                    medium * mediumAmountMeters + micro * microAmountMeters;
                const float authoredMask = mask.isValid() ? clampValue((*mask.data)[index], 0.0f, 1.0f) : 1.0f;
                (*result.data)[index] = (*input.data)[index] + displacementMeters / heightScale * authoredMask;
            }
        }
        return NodeSystem::PinValue{result};
    }

    void TerrainDetailNode::drawContent() {
        bool edited = false;
        edited |= ImGui::DragInt("Seed", &seed, 1.0f);
        ImGui::TextDisabled("Macro");
        edited |= ImGui::DragFloat("Size##Macro", &macroSizeMeters, 5.0f, 1.0f, 100000.0f, "%.0f m");
        edited |= ImGui::DragFloat("Amount##Macro", &macroAmountMeters, 0.5f, 0.0f, 5000.0f, "%.1f m");
        ImGui::TextDisabled("Medium");
        edited |= ImGui::DragFloat("Size##Medium", &mediumSizeMeters, 2.0f, 1.0f, 50000.0f, "%.0f m");
        edited |= ImGui::DragFloat("Amount##Medium", &mediumAmountMeters, 0.25f, 0.0f, 2000.0f, "%.1f m");
        ImGui::TextDisabled("Micro");
        edited |= ImGui::DragFloat("Size##Micro", &microSizeMeters, 0.5f, 0.1f, 10000.0f, "%.1f m");
        edited |= ImGui::DragFloat("Amount##Micro", &microAmountMeters, 0.1f, 0.0f, 500.0f, "%.1f m");
        edited |= ImGui::SliderFloat("Roughness", &roughness, 0.05f, 0.95f);
        edited |= ImGui::Checkbox("Preserve Mean Height", &preserveMean);
        if (edited) dirty = true;
    }

    // ============================================================================
    // EROSION NODE IMPLEMENTATIONS
    // ============================================================================
    
    NodeSystem::PinValue HydraulicErosionNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        if (!tctx || !tctx->terrain) {
            ctx.addError(id, "No terrain context");
            return NodeSystem::PinValue{};
        }
        
        // Get input heightmap
        auto inputHeight = getHeightInput(0, ctx);
        if (!inputHeight.isValid()) {
            ctx.addError(id, "No valid height input");
            return NodeSystem::PinValue{};
        }
        
        TerrainObject* terrain = tctx->terrain;
        TerrainManager& mgr = TerrainManager::getInstance();
        
        // CRITICAL: Use scale values from TerrainContext (set at evaluation start)
        // This ensures consistent scale throughout the entire node chain
        float preserved_scale_xz = tctx->scale_xz;
        float preserved_scale_y = tctx->scale_y;
        
        // ALWAYS apply input to terrain - handle size mismatch
        if (inputHeight.width != terrain->heightmap.width || 
            inputHeight.height != terrain->heightmap.height) {
            terrain->heightmap.width = inputHeight.width;
            terrain->heightmap.height = inputHeight.height;
            terrain->heightmap.data.resize(inputHeight.width * inputHeight.height);
        }
        const std::vector<float> originalHeight = *inputHeight.data;
        terrain->heightmap.data = *inputHeight.data;
        
        // Apply scale from context (guaranteed valid)
        terrain->heightmap.scale_xz = preserved_scale_xz;
        terrain->heightmap.scale_y = preserved_scale_y;
        terrain->dirty_mesh = true;
        
        // Get optional mask
        std::vector<float> mask;
        auto maskInput = getHeightInput(1, ctx);
        if (maskInput.isValid() && maskInput.data->size() == terrain->heightmap.data.size()) {
            mask = *maskInput.data;
        }
        
        // NEW: Get optional Hardness input
        auto hardnessInput = getHeightInput(2, ctx);
        if (hardnessInput.isValid() && hardnessInput.data->size() == terrain->heightmap.data.size()) {
            terrain->hardnessMap = *hardnessInput.data;
        }
        
        // Run erosion via TerrainManager and collect products emitted by the
        // solver itself. These remain valid even where erosion and deposition
        // cancel in the final height field.
        HydraulicErosionFields fields;
        const auto solveStart = std::chrono::steady_clock::now();
        if (multiPass) {
            std::vector<HydraulicErosionParams> stages(3, params);
            HydraulicErosionParams& conditioning = stages[0];
            conditioning.iterations = (std::max)(1000, static_cast<int>(params.iterations * 0.45f));
            conditioning.dropletLifetime = (std::max)(8, static_cast<int>(params.dropletLifetime * 0.75f));
            conditioning.inertia *= 0.60f;
            conditioning.erodeSpeed *= 0.45f;
            conditioning.depositSpeed *= 0.70f;
            conditioning.erosionRadius = (std::max)(1, params.erosionRadius - 1);
            conditioning.initialWater *= 1.10f;
            conditioning.seed = params.seed ^ 0x9E3779B9u;
            conditioning.removeSpikes = false;
            conditioning.fillPits = false;
            conditioning.smoothSurface = false;

            HydraulicErosionParams& incision = stages[1];
            incision.seed = params.seed ^ 0x85EBCA6Bu;
            incision.removeSpikes = false;
            incision.fillPits = false;
            incision.smoothSurface = false;

            HydraulicErosionParams& maturation = stages[2];
            maturation.iterations = (std::max)(1000, static_cast<int>(params.iterations * 0.35f));
            maturation.dropletLifetime = (std::max)(8, static_cast<int>(params.dropletLifetime * 0.80f));
            maturation.erodeSpeed *= 0.25f;
            maturation.depositSpeed = (std::min)(1.0f, params.depositSpeed * 1.60f);
            maturation.erosionRadius = (std::min)(32, params.erosionRadius + 1);
            maturation.flatSettling *= 1.50f;
            maturation.velocitySettling *= 1.40f;
            maturation.evaporateSpeed = (std::min)(0.5f, params.evaporateSpeed * 1.25f);
            maturation.seed = params.seed ^ 0xC2B2AE35u;

            std::function<void(float)> progress;
            if (!useGPU) progress = [&ctx](float f) { ctx.reportNodeProgress(f); };
            mgr.hydraulicErosionMultiPass(terrain, stages, useGPU, mask, progress, &fields);
        } else if (useGPU) {
            mgr.hydraulicErosionGPU(terrain, params, mask, &fields);
        } else {
            mgr.hydraulicErosion(terrain, params, mask, [&ctx](float f) { ctx.reportNodeProgress(f); }, &fields);
        }
        lastSolveMs = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - solveStart).count();
        lastExecutedPasses = multiPass ? 3 : 1;
        lastStats = fields.stats;
        lastEroded = lastDeposited = lastDischarge = lastSedimentFlux = 0.0;
        for (float value : fields.erosion) lastEroded += value;
        for (float value : fields.deposition) lastDeposited += value;
        for (float value : fields.discharge) lastDischarge += value;
        for (float value : fields.sediment) lastSedimentFlux += value;
        
        // Create output using INPUT dimensions to propagate correctly
        auto result = createHeightOutput(inputHeight.width, inputHeight.height);
        *result.data = terrain->heightmap.data;
        const int w = inputHeight.width;
        const int h = inputHeight.height;
        const size_t pixelCount = static_cast<size_t>(w) * static_cast<size_t>(h);

        const size_t repairedSamples = repairHydraulicHeightField(
            *result.data, originalHeight, preserved_scale_y);
        if (repairedSamples != 0) {
            SCENE_LOG_WARN("[Hydraulic Erosion] Repaired " + std::to_string(repairedSamples) +
                " unstable height samples before terrain/BVH publication.");
            terrain->heightmap.data = *result.data;
        }

        // Apply Edge Falloff before deriving public net aggradation. The
        // deposition field must describe the height this node actually emits,
        // including its optional terminal edge treatment.
        if (this->edgeFalloffWidth > 0.01f) {
            applyEdgeFalloff(*result.data, inputHeight.width, inputHeight.height,
                             this->edgeFalloffWidth, this->edgeFalloffValue);
        }

        // The solver's erosion/deposition arrays are conservative GROSS
        // transport ledgers. Talus can leave one cell and enter the next many
        // times, so publishing that ledger as "deposit thickness" reported
        // 95 m of alluvium over a surface whose net rise was far smaller and
        // painted most of the terrain as sediment. Keep the gross totals in
        // stats for mass closure, but publish net aggradation as the spatial
        // deposition field artists and Soil Depth actually consume.
        TerrainLem::publishNetAggradation(
            originalHeight, *result.data, preserved_scale_y,
            fields.deposition, fields.stats);
        lastStats = fields.stats;
        // terrain.erosion_stats reads TerrainManager's last-run ledger. The
        // solver already published the conservative totals; republish only
        // after the node has replaced gross talus traffic with net spatial
        // aggradation, so API diagnostics and node outputs describe the same
        // terrain without weakening mass-balance accounting.
        mgr.publishLastErosionStats(lastStats);

        // `logarithmic` is for fields that accumulate down the drainage
        // network. Discharge and sediment flux span ridge=~0 to trunk
        // channel=1e5+; dividing that by its maximum leaves 99% of the
        // terrain pressed against zero and only the trunk visible, so every
        // downstream consumer sees a channel with a hard edge instead of a
        // river with tributaries. Compressing here, while the raw range is
        // still present, is the only place the tail can be recovered.
        auto normalizedField = [&](const std::vector<float>& source,
                                   NodeSystem::ImageSemantic semantic,
                                   bool logarithmic = false) {
            auto image = createMaskOutput(w, h);
            image.semantic = semantic;
            if (source.size() != pixelCount) return image;
            float maxValue = 0.0f;
            for (float v : source) if (std::isfinite(v)) maxValue = (std::max)(maxValue, v);
            if (logarithmic) {
                const float denominator = std::log1p(maxValue);
                const float invLog = denominator > 1e-12f ? 1.0f / denominator : 0.0f;
                for (size_t i = 0; i < pixelCount; ++i)
                    (*image.data)[i] = std::isfinite(source[i])
                        ? std::log1p((std::max)(source[i], 0.0f)) * invLog : 0.0f;
                return image;
            }
            const float invMax = maxValue > 1e-12f ? 1.0f / maxValue : 0.0f;
            for (size_t i = 0; i < pixelCount; ++i)
                (*image.data)[i] = std::isfinite(source[i]) ? source[i] * invMax : 0.0f;
            return image;
        };

        auto erosion = normalizedField(fields.erosion, NodeSystem::ImageSemantic::Mask);
        auto deposition = normalizedField(fields.deposition, NodeSystem::ImageSemantic::Mask);
        auto dischargePreview = normalizedField(
            fields.discharge, NodeSystem::ImageSemantic::PhysicalScalar, true);
        auto sediment = normalizedField(fields.sediment, NodeSystem::ImageSemantic::PhysicalScalar, true);
        NodeSystem::Image2DData erosionMap;
        erosionMap.width = w; erosionMap.height = h; erosionMap.channels = 4;
        erosionMap.semantic = NodeSystem::ImageSemantic::Mask;
        erosionMap.data = std::make_shared<std::vector<float>>(pixelCount * 4, 0.0f);
        for (size_t i = 0; i < pixelCount; ++i) {
            (*erosionMap.data)[i * 4] = (*erosion.data)[i];
            (*erosionMap.data)[i * 4 + 1] = (*deposition.data)[i];
            (*erosionMap.data)[i * 4 + 2] = (*dischargePreview.data)[i];
            (*erosionMap.data)[i * 4 + 3] = (*sediment.data)[i];
        }
        terrain->erosionMapRGBA = *erosionMap.data;

        // ★★★★ DISCHARGE, published RAW.
        //
        // `dischargePreview` above is log-normalised because it goes into a
        // preview texture. This is not that: FlowMask - the drainage authority
        // - classifies channels against the field's OWN min and max, and its
        // code says so outright ("a measured discharge in m3/s can sit
        // anywhere"). Handing it a 0..1 field would not fail, it would just
        // answer a different question with the same name, which is the exact
        // trap the pin rename above documents.
        //
        // Until this pin existed the solver's discharge reached nothing but
        // the RGBA preview's blue channel, so every graph without a Watershed
        // node had its Flow mask derived from bare geometry - re-deriving
        // drainage from the height it had just finished eroding, with a
        // conditioning ladder that has no flat resolution in it.
        NodeSystem::Image2DData dischargeOut = createMaskOutput(w, h);
        dischargeOut.semantic = NodeSystem::ImageSemantic::PhysicalScalar;
        dischargeOut.unit = NodeSystem::ImageUnit::CubicMetersPerSecond;
        if (fields.discharge.size() == pixelCount) {
            for (size_t i = 0; i < pixelCount; ++i)
                (*dischargeOut.data)[i] = std::isfinite(fields.discharge[i])
                    ? (std::max)(fields.discharge[i], 0.0f) : 0.0f;
        }

        ctx.setCachedValue(id, 0, result);
        ctx.setCachedValue(id, 1, erosion);
        ctx.setCachedValue(id, 2, deposition);
        ctx.setCachedValue(id, 3, sediment);
        ctx.setCachedValue(id, 4, dischargeOut);

        switch (outputIndex) {
            case 1: return NodeSystem::PinValue{erosion};
            case 2: return NodeSystem::PinValue{deposition};
            case 3: return NodeSystem::PinValue{sediment};
            case 4: return NodeSystem::PinValue{dischargeOut};
            default: return NodeSystem::PinValue{result};
        }
    }

    const char* HydraulicErosionNode::getMultiPassPresetName(HydraulicMultiPassPreset preset) {
        switch (preset) {
            case HydraulicMultiPassPreset::Balanced: return "Balanced";
            case HydraulicMultiPassPreset::Alpine: return "Alpine";
            case HydraulicMultiPassPreset::Humid: return "Humid";
            case HydraulicMultiPassPreset::Arid: return "Arid";
            case HydraulicMultiPassPreset::Custom: return "Custom";
        }
        return "Balanced";
    }

    void HydraulicErosionNode::applyMultiPassPreset(HydraulicMultiPassPreset preset) {
        multiPassPreset = preset;
        if (preset == HydraulicMultiPassPreset::Custom) return;
        params = HydraulicErosionParams();
        switch (preset) {
            case HydraulicMultiPassPreset::Alpine:
                params.iterations = 90000; params.dropletLifetime = 112;
                params.inertia = 0.15f; params.sedimentCapacity = 2.2f;
                params.erodeSpeed = 0.075f; params.depositSpeed = 0.11f;
                params.evaporateSpeed = 0.006f; params.erosionRadius = 3;
                params.initialWater = 1.20f; params.velocitySettling = 1.20f;
                break;
            case HydraulicMultiPassPreset::Humid:
                params.iterations = 110000; params.dropletLifetime = 128;
                params.inertia = 0.10f; params.sedimentCapacity = 2.5f;
                params.erodeSpeed = 0.070f; params.depositSpeed = 0.14f;
                params.evaporateSpeed = 0.003f; params.erosionRadius = 3;
                params.initialWater = 1.35f; params.flatSettling = 1.15f;
                break;
            case HydraulicMultiPassPreset::Arid:
                params.iterations = 55000; params.dropletLifetime = 72;
                params.inertia = 0.18f; params.sedimentCapacity = 1.6f;
                params.erodeSpeed = 0.045f; params.depositSpeed = 0.20f;
                params.evaporateSpeed = 0.025f; params.erosionRadius = 2;
                params.initialWater = 0.75f; params.flatSettling = 1.35f;
                break;
            case HydraulicMultiPassPreset::Balanced:
            case HydraulicMultiPassPreset::Custom:
                break;
        }
        dirty = true;
    }
    
    void HydraulicErosionNode::drawContent() {
        // ---------------------------------------------------------------
        // PANEL SHAPE
        //
        // This node accumulated two solvers' worth of dials: a Monte-Carlo
        // droplet walk and, on top of it, the fluvial cycle. Showing both at
        // full depth made the panel unreadable, and an unreadable panel is not
        // a cosmetic problem -- it is where a wrong default hides.
        //
        // So the top level shows only what changes the RESULT, the cost dials
        // collapse into one Quality preset, and the droplet parameters (which
        // now only add surface texture, because the cycle above builds the
        // network) fold away. Nothing was removed: every value is still here,
        // one disclosure down, and still reachable from script.
        // ---------------------------------------------------------------
        if (ImGui::Checkbox("Use GPU", &useGPU)) dirty = true;
        ImGui::SameLine();
        if (ImGui::Checkbox("Fluvial Cycle", &params.fluvialCycle)) dirty = true;
        if (ImGui::DragFloat("Max Deposition", &params.maxDepositionMeters, 0.25f,
                             0.0f, 500.0f, "%.1f m")) dirty = true;
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Total height one cell may gain over the whole run.\n"
                              "On flat ground the per-pass anti-dam limit goes to zero\n"
                              "and the deposit floor applies unconditionally, while\n"
                              "incision is also zero - so a flat cell can only GAIN\n"
                              "height and the river dams itself with its own load.\n"
                              "0 = uncapped (the old ratcheting behaviour).");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Condition the drainage on the CPU with the exact\n"
                              "priority flood and accumulation sweep, then hand\n"
                              "the GPU the answer.\n"
                              "Off = the GPU pyramid, which approximates both and\n"
                              "is why the GPU disagreed with the CPU about flow\n"
                              "and about valley width. Faster, and wrong.\n"
                              "Only the drainage refresh pays for this.");
        ImGui::TextColored(
            useGPU ? ImVec4(0.4f, 0.7f, 1.0f, 1.0f) : ImVec4(0.4f, 1.0f, 0.7f, 1.0f),
            useGPU ? "Vulkan compute" : "CPU reference");

        if (params.fluvialCycle) {
            const FluvialQuality detected = detectFluvialQuality(params);
            int qualityIndex = static_cast<int>(detected);
            const char* qualityNames[] = { "Draft", "Balanced", "High", "Custom" };
            if (ImGui::Combo("Quality", &qualityIndex, qualityNames, 4)) {
                if (qualityIndex != static_cast<int>(FluvialQuality::Custom)) {
                    applyFluvialQuality(params, static_cast<FluvialQuality>(qualityIndex));
                    dirty = true;
                }
            }
            ImGui::TextDisabled("Quality sets solve budgets only -- same landscape, more converged.");
            if (ImGui::DragFloat("Strength", &params.fluvialTimeStep, 0.02f, 0.0f, 16.0f, "%.2f")) dirty = true;
            if (ImGui::DragFloat("Incision", &params.incisionK, 1.0f, 0.0f, 20000.0f, "%.0f m")) dirty = true;
            if (ImGui::Checkbox("Landslides", &params.massWasting)) dirty = true;
            if (params.massWasting) {
                ImGui::SameLine();
                ImGui::SetNextItemWidth(110.0f);
                if (ImGui::DragFloat("Repose", &params.reposeAngleDegrees, 0.5f, 1.0f, 80.0f, "%.0f deg")) dirty = true;
            }
            ImGui::TextDisabled("Rivers merge by catchment; lakes spill and drain; sediment reaches the sea.");
        } else {
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.35f, 1.0f),
                               "Local-slope droplets only: symmetric erosion,");
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.35f, 1.0f),
                               "standing lakes, no deltas. This is the old behaviour.");
        }

        // ---- Surface texture -------------------------------------------
        if (ImGui::CollapsingHeader("Droplet Detail")) {
            if (params.fluvialCycle)
                ImGui::TextDisabled("The cycle builds the network; these add surface texture.");
            if (ImGui::DragInt("Droplets", &params.iterations, 5000, 1000, 5000000, "%d")) dirty = true;
            if (ImGui::DragInt("Max Lifetime", &params.dropletLifetime, 1, 1, 1024, "%d steps")) dirty = true;
            if (ImGui::DragInt("Erosion Radius", &params.erosionRadius, 1, 1, 32, "%d cells")) dirty = true;
            if (ImGui::SliderFloat("Inertia", &params.inertia, 0.0f, 1.0f)) dirty = true;
            if (ImGui::DragFloat("Erosion Rate", &params.erodeSpeed, 0.01f, 0.0f, 2.0f)) dirty = true;
            if (ImGui::DragFloat("Deposition Rate", &params.depositSpeed, 0.01f, 0.0f, 1.0f)) dirty = true;
            int erosionSeed = static_cast<int>(params.seed);
            if (ImGui::DragInt("Seed", &erosionSeed, 1.0f, 0, 2147483647)) {
                params.seed = static_cast<unsigned int>((std::max)(erosionSeed, 0));
                dirty = true;
            }
            if (ImGui::Checkbox("Multi-Pass", &multiPass)) dirty = true;
            if (multiPass) {
                int presetIndex = static_cast<int>(multiPassPreset);
                const char* presetNames[] = { "Balanced", "Alpine", "Humid", "Arid", "Custom" };
                if (ImGui::Combo("Pass Preset", &presetIndex, presetNames, IM_ARRAYSIZE(presetNames)))
                    applyMultiPassPreset(static_cast<HydraulicMultiPassPreset>(presetIndex));
                ImGui::TextDisabled("Conditioning > Incision > Maturation");
            }
            if (ImGui::TreeNode("Droplet physics")) {
                if (ImGui::DragFloat("Gravity", &params.gravity, 0.1f, 0.0f, 50.0f)) dirty = true;
                if (ImGui::DragFloat("Initial Water", &params.initialWater, 0.01f, 0.01f, 10.0f)) dirty = true;
                if (ImGui::DragFloat("Initial Speed", &params.initialSpeed, 0.01f, 0.01f, 10.0f)) dirty = true;
                if (ImGui::DragFloat("Evaporation", &params.evaporateSpeed, 0.001f, 0.0f, 0.5f)) dirty = true;
                if (ImGui::DragFloat("Minimum Slope", &params.minSlope, 0.0005f, 0.0f, 0.25f, "%.4f")) dirty = true;
                if (ImGui::DragFloat("Capacity", &params.sedimentCapacity, 0.05f, 0.0f, 20.0f)) dirty = true;
                if (ImGui::DragFloat("Uphill Erosion", &params.uphillErosion, 0.01f, 0.0f, 2.0f)) dirty = true;
                if (ImGui::DragFloat("Flat Settling", &params.flatSettling, 0.01f, 0.0f, 4.0f, "%.2fx")) dirty = true;
                if (ImGui::DragFloat("Velocity Settling", &params.velocitySettling, 0.01f, 0.0f, 4.0f, "%.2fx")) dirty = true;
                if (ImGui::DragFloat("Stop Water", &params.minWater, 0.001f, 0.0f, 1.0f, "%.3f")) dirty = true;
                if (ImGui::DragFloat("Stop Speed", &params.minSpeed, 0.001f, 0.0f, 1.0f, "%.3f")) dirty = true;
                ImGui::TreePop();
            }
        }

        // ---- Landscape character ---------------------------------------
        if (params.fluvialCycle && ImGui::CollapsingHeader("Landscape Tuning")) {
            ImGui::SeparatorText("Rain");
            if (ImGui::DragFloat("Rain Rate", &params.rainRate, 0.01f, 1.0e-4f, 100.0f)) dirty = true;
            if (ImGui::SliderFloat("Orographic", &params.orographicRain, 0.0f, 1.0f)) dirty = true;
            if (ImGui::DragFloat("Wind Bearing", &params.rainWindDegrees, 1.0f, -360.0f, 360.0f, "%.0f deg")) dirty = true;
            ImGui::TextDisabled("Orographic rain is the second symmetry breaker after catchment.");

            ImGui::SeparatorText("Stream Power");
            if (ImGui::SliderFloat("Area Exponent m", &params.streamPowerM, 0.0f, 2.0f)) dirty = true;
            if (ImGui::SliderFloat("Slope Exponent n", &params.streamPowerN, 0.1f, 4.0f)) dirty = true;
            ImGui::TextDisabled("m near 0.5 is what makes rivers cut faster than rills.");

            ImGui::SeparatorText("Sediment");
            if (ImGui::DragFloat("Transport Capacity", &params.transportK, 1.0f, 0.0f, 20000.0f, "%.0f")) dirty = true;
            if (ImGui::SliderFloat("Cover Effect", &params.sedimentCover, 0.0f, 1.0f)) dirty = true;
            if (ImGui::DragFloat("Settling Velocity", &params.settlingVelocity, 0.01f, 0.0f, 100.0f)) dirty = true;
            ImGui::TextDisabled("Settling higher: shorter deltas, more valley-floor alluvium.");

            ImGui::SeparatorText("Slopes");
            ImGui::BeginDisabled(!params.massWasting);
            if (ImGui::SliderFloat("Collapse Rate", &params.massWastingRate, 0.0f, 1.0f)) dirty = true;
            if (ImGui::DragInt("Collapse Steps", &params.massWastingSteps, 1, 0, 64)) dirty = true;
            ImGui::EndDisabled();
            if (ImGui::DragFloat("Hillslope Creep", &params.hillslopeDiffusion, 0.01f, 0.0f, 100.0f)) dirty = true;
            if (ImGui::IsItemHovered()) ImGui::SetTooltip(
                "Laplacian diffusion (m^2/cycle). Keep low: high values erase fine channels\n"
                "because incision opens them and diffusion closes them every iteration.\n"
                "0.0 = off, 0.02 = subtle rounding, 0.35+ = strong blur.");
            if (ImGui::DragFloat("Creep Channel Ref", &params.channelRefAreaKm2, 0.001f, 1.0e-6f, 100.0f, "%.4f km2")) dirty = true;
            if (ImGui::IsItemHovered()) ImGui::SetTooltip(
                "Catchment area above which diffusion is suppressed (channels protected).\n"
                "Lower = more channels shielded from blur. 0.005 km^2 shields tributaries;\n"
                "0.05 km^2 leaves small streams unprotected and visible as blur.");


            ImGui::SeparatorText("Published Hydrology");
            if (ImGui::DragFloat("Channel Width Scale", &params.fluvialWidthScale, 0.01f, 0.0f, 100.0f)) dirty = true;
            if (ImGui::DragFloat("Channel Depth Scale", &params.fluvialDepthScale, 0.01f, 0.0f, 100.0f)) dirty = true;
            if (ImGui::DragFloat("Headwater Area", &params.fluvialHeadwaterAreaKm2, 0.002f, 1.0e-6f, 100.0f, "%.4f km2")) dirty = true;
        }

        // ---- Budgets and numerical limits ------------------------------
        if (params.fluvialCycle && ImGui::CollapsingHeader("Solver Budget & Limits")) {
            ImGui::SeparatorText("Convergence budget");
            ImGui::TextDisabled("Owned by Quality. Editing one switches Quality to Custom.");
            if (ImGui::DragInt("Iterations", &params.fluvialIterations, 1, 1, 512)) dirty = true;
            if (ImGui::DragInt("Refresh Every", &params.drainageRefreshInterval, 1, 1, 64)) dirty = true;
            if (ImGui::DragInt("Fill Passes", &params.drainageFillPasses, 4, 8, 4096)) dirty = true;
            if (ImGui::DragInt("Accumulate Passes", &params.drainageAccumulatePasses, 4, 8, 4096)) dirty = true;
            if (ImGui::DragInt("Transport Steps", &params.sedimentRouteSteps, 1, 0, 4096)) dirty = true;
            if (ImGui::DragInt("Coarsest Grid", &params.drainageCoarsestSize, 8, 32, 512)) dirty = true;
            ImGui::TextDisabled("Too low leaves spurious lakes and under-counted trunk rivers,");
            ImGui::TextDisabled("both visible in Last Evaluation below.");

            ImGui::SeparatorText("Flat drainage (Garbrecht & Martz)");
            if (ImGui::DragFloat("Flat Gradient", &params.flatGradient, 1.0e-5f,
                                 0.0f, 0.05f, "%.5f m/m")) dirty = true;
            ImGui::TextDisabled("Slope assumed for a depression-filled flat. A flat has no");
            ImGui::TextDisabled("gradient of its own, so this is what water steers by there.");
            ImGui::TextDisabled("0 = off: flat channels go back to straight, grid-locked and");
            ImGui::TextDisabled("frozen (a flat with no drop cannot incise, so it never");
            ImGui::TextDisabled("reshapes itself). 2e-4 is a real floodplain.");
            if (ImGui::DragInt("Flat Resolve Passes", &params.flatResolvePasses, 8, 0, 8192)) dirty = true;
            ImGui::TextDisabled("GPU only, one cell per pass: the widest flat, in cells, that");
            ImGui::TextDisabled("resolves. Check Unresolved Flat Cells below, not the render.");

            ImGui::SeparatorText("Deposition (fans, aprons, floodplains)");
            if (ImGui::DragInt("Avulsion Every", &params.avulsionInterval, 1, 0, 4096)) dirty = true;
            ImGui::TextDisabled("Transport steps between re-deriving flow direction from the");
            ImGui::TextDisabled("live bed. 0 = off: sediment keeps following a channel its own");
            ImGui::TextDisabled("deposit has already buried, so fans come out as single ridges.");
            if (ImGui::DragInt("Spread Steps", &params.alluviumSteps, 1, 0, 64)) dirty = true;
            if (ImGui::DragFloat("Alluvial Slope", &params.alluviumSlopeDegrees, 0.1f, 0.1f, 20.0f, "%.1f deg")) dirty = true;
            if (ImGui::SliderFloat("Spread Rate", &params.alluviumRate, 0.0f, 1.0f)) dirty = true;
            if (ImGui::SliderFloat("Consolidation", &params.alluviumConsolidation, 0.0f, 1.0f)) dirty = true;
            ImGui::TextDisabled("Loose deposit relaxes to this slope; only material the water");
            ImGui::TextDisabled("actually dropped can move. Consolidation is how fast a deposit");
            ImGui::TextDisabled("stops being mobile - 0 lets old fans keep spreading forever.");

            ImGui::SeparatorText("Numerical limits");
            if (ImGui::SliderFloat("Incision Safety", &params.incisionSafety, 0.0f, 0.95f)) dirty = true;
            if (ImGui::SliderFloat("Deposition Safety", &params.depositionSafety, 0.0f, 0.95f)) dirty = true;
            if (ImGui::DragFloat("Max Step", &params.maxStepMeters, 0.05f, 0.0f, 1000.0f, "%.2f m")) dirty = true;
            if (ImGui::DragFloat("Lake Threshold", &params.lakeEpsilonMeters, 0.005f, 0.0f, 100.0f, "%.3f m")) dirty = true;
            ImGui::TextDisabled("Anti-pit and anti-spike bounds. Max Step 0 selects half a cell.");
            if (ImGui::TreeNode("pow() guards")) {
                if (ImGui::DragFloat("Slope Clamp Min", &params.slopeMin, 0.0001f, 1.0e-6f, 1.0f, "%.5f")) dirty = true;
                if (ImGui::DragFloat("Slope Clamp Max", &params.slopeMax, 0.05f, 1.0e-3f, 100.0f)) dirty = true;
                ImGui::TextDisabled("Guards against inf/NaN on a vertical cell pair.");
                ImGui::TextDisabled("Not physical limits -- do not tune these for looks.");
                ImGui::TreePop();
            }
        }

        if (ImGui::CollapsingHeader("Domain Boundary")) {
            const char* boundaryModes[] = { "Preserve Height", "Open Outlet", "Sea Level" };
            int boundaryMode = static_cast<int>(params.boundaryMode);
            if (ImGui::Combo("Mode", &boundaryMode, boundaryModes, 3)) {
                params.boundaryMode = static_cast<ErosionBoundaryMode>(boundaryMode);
                dirty = true;
            }
            if (params.boundaryMode != ErosionBoundaryMode::Open &&
                ImGui::DragInt("Width", &params.boundaryWidth, 1, 0, 512,
                    params.boundaryWidth == 0 ? "Auto" : "%d cells")) dirty = true;
            if (params.boundaryMode == ErosionBoundaryMode::SeaLevel &&
                ImGui::DragFloat("Sea Level", &params.boundaryLevel, 0.01f, -1000.0f, 1000.0f, "%.3f normalized")) dirty = true;
        }

        if (ImGui::CollapsingHeader("Stabilization")) {
            if (ImGui::Checkbox("Remove Spikes", &params.removeSpikes)) dirty = true;
            if (ImGui::Checkbox("Fill Pits", &params.fillPits)) dirty = true;
            if (ImGui::Checkbox("Smooth Surface", &params.smoothSurface)) dirty = true;
            ImGui::TextDisabled("Post-passes. The cycle already bounds pits and spikes.");
        }

        if (ImGui::CollapsingHeader("Output Falloff")) {
            ImGui::TextDisabled("Applied after simulation to Height Out only.");
            if (ImGui::DragFloat("Fade Width", &edgeFalloffWidth, 1.0f, 0.0f, 256.0f, "%.0f px")) dirty = true;
            if (ImGui::SliderFloat("Fade Value", &edgeFalloffValue, 0.0f, 1.0f)) dirty = true;
        }

        // ---- Superseded, kept until the cycle is proven on real projects
        if (ImGui::CollapsingHeader("Legacy Channel Stages")) {
            if (params.fluvialCycle)
                ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.35f, 1.0f),
                                   "Skipped while the Fluvial Cycle is on.");
            ImGui::TextDisabled("Macro Valleys carves a fixed depth from a one-shot coarse");
            ImGui::TextDisabled("solve: the valley never changes the flow that carved it.");
            ImGui::BeginDisabled(params.fluvialCycle);
            if (ImGui::Checkbox("Mature River Channels", &params.channelEvolution)) dirty = true;
            ImGui::BeginDisabled(!params.channelEvolution);
            if (ImGui::SliderInt("Evolution Passes", &params.channelIterations, 0, 64)) dirty = true;
            if (ImGui::SliderFloat("Bed Incision", &params.channelErosion, 0.0f, 1.0f)) dirty = true;
            if (ImGui::SliderFloat("Channel Deposition", &params.channelDeposition, 0.0f, 1.0f)) dirty = true;
            if (ImGui::SliderFloat("Width Scale", &params.channelWidthScale, 0.1f, 4.0f)) dirty = true;
            if (ImGui::SliderFloat("Depth Scale", &params.channelDepthScale, 0.1f, 4.0f)) dirty = true;
            ImGui::EndDisabled();
            if (ImGui::Checkbox("Macro Valleys", &params.macroDrainage)) dirty = true;
            ImGui::BeginDisabled(!params.macroDrainage);
            if (ImGui::DragFloat("Feature Scale", &params.macroValleyScaleMeters, 2.0f, 20.0f, 6000.0f, "%.0f m")) dirty = true;
            if (ImGui::DragFloat("Macro Headwater", &params.macroHeadwaterAreaKm2, 0.001f, 0.0005f, 25.0f, "%.3f km2")) dirty = true;
            if (ImGui::DragFloat("Macro Incision", &params.macroValleyDepthMeters, 0.25f, 0.0f, 500.0f, "%.1f m")) dirty = true;
            if (ImGui::SliderFloat("Floor Shape", &params.macroValleyFloor, 0.0f, 1.0f)) dirty = true;
            ImGui::EndDisabled();
            ImGui::EndDisabled();
        }

        if (ImGui::CollapsingHeader("Last Evaluation")) {
            ImGui::Text("Passes: %d", lastExecutedPasses);
            ImGui::Text("Solve: %.2f ms", lastSolveMs);
            ImGui::Text("Gross eroded ledger: %.6g", lastEroded);
            ImGui::Text("Gross deposited ledger: %.6g", lastDeposited);
            ImGui::Text("Discharge integral: %.6g", lastDischarge);
            ImGui::Text("Sediment-flux integral: %.6g", lastSedimentFlux);
            ImGui::TextDisabled("Integrals are solver-space values; field pins are normalized.");
            if (params.fluvialCycle) {
                ImGui::SeparatorText("Fluvial Cycle");
                ImGui::Text("Path: %s, %d iterations",
                            lastStats.gpuPath ? "GPU" : "CPU", lastStats.cycleIterations);
                ImGui::Text("Sediment eroded: %.6g", lastStats.eroded);
                ImGui::Text("  deposited: %.6g", lastStats.deposited);
                ImGui::Text("  left domain: %.6g", lastStats.exported);
                ImGui::Text("  still in transit: %.6g", lastStats.carried);
                const bool leaking = std::abs(lastStats.massErrorFraction) > 0.005;
                ImGui::TextColored(leaking ? ImVec4(1.0f, 0.45f, 0.35f, 1.0f)
                                           : ImVec4(0.45f, 1.0f, 0.55f, 1.0f),
                                   "  unaccounted: %.4f%%", lastStats.massErrorFraction * 100.0);
                ImGui::Text("Lake coverage: %.3f%% (%d cells)",
                            lastStats.lakeAreaFraction * 100.0f, lastStats.lakeCells);
                ImGui::Text("Drainage density: %.3f%%", lastStats.drainageDensity * 100.0f);
                ImGui::Text("Largest catchment: %.4f km2", lastStats.maxDrainageAreaKm2);
                // The km2 figure alone is unreadable without knowing the map
                // size, and the panel was showing only that. As a fraction it
                // says outright whether a trunk river exists.
                {
                    const float trunk = lastStats.maxDrainageAreaFraction * 100.0f;
                    ImGui::TextColored(trunk < 10.0f ? ImVec4(1.0f, 0.45f, 0.35f, 1.0f)
                                                     : ImVec4(0.45f, 1.0f, 0.55f, 1.0f),
                                       "  = %.1f%% of the map", trunk);
                }
                ImGui::Text("Deep lakes: %.3f%% (%d cells, deepest %.1f m)",
                            lastStats.deepLakeAreaFraction * 100.0f,
                            lastStats.deepLakeCells, lastStats.deepestLakeMeters);
                // ★★★ An unresolved flat renders as ordinary ground while
                // swallowing every catchment above it, so it can only be seen
                // as a number. -1 is "not measured", which must not read the
                // same as a measured zero.
                if (lastStats.unresolvedFlatCells < 0) {
                    ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.35f, 1.0f),
                                       "Unresolved flats: NOT MEASURED (readback failed)");
                } else if (lastStats.unresolvedFlatCells > 0) {
                    ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.35f, 1.0f),
                                       "Unresolved flats: %d cells (%.3f%%) - raise Flat Resolve Passes",
                                       lastStats.unresolvedFlatCells,
                                       lastStats.unresolvedFlatFraction * 100.0f);
                } else {
                    ImGui::TextColored(ImVec4(0.45f, 1.0f, 0.55f, 1.0f),
                                       "Unresolved flats: 0");
                }

                ImGui::SeparatorText("Deposit shape");
                ImGui::Text("Covered: %.2f%% (%d cells)",
                            lastStats.depositedAreaFraction * 100.0f, lastStats.depositedCells);
                ImGui::Text("Thickness: %.2f m mean, %.2f m deepest",
                            lastStats.meanDepositMeters, lastStats.deepestDepositMeters);
                if (lastStats.meanDepositMeters > 1.0e-4f) {
                    const float ratio = lastStats.deepestDepositMeters / lastStats.meanDepositMeters;
                    ImGui::Text("  peak / mean: %.1f", ratio);
                    ImGui::TextDisabled(ratio > 10.0f
                        ? "  Above ~10 the load is stacking into ridges, not fans."
                        : "  2-4 is fan-like. Check Covered is not near 100%%.");
                }
                ImGui::TextDisabled("Lake coverage high on slopes means an under-converged fill.");
                ImGui::TextDisabled("Unaccounted other than zero means a transport leak.");
                ImGui::TextDisabled("Trunk river below 10%% means the drainage graph is in fragments,");
                ImGui::TextDisabled("however convincing the render looks.");
            }
        }

        if (ImGui::Button("Reset Hydraulic Defaults")) { params = HydraulicErosionParams(); dirty = true; }
    }
    
    NodeSystem::PinValue ThermalErosionNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        if (!tctx || !tctx->terrain) {
            ctx.addError(id, "No terrain context");
            return NodeSystem::PinValue{};
        }
        
        auto inputHeight = getHeightInput(0, ctx);
        if (!inputHeight.isValid()) {
            ctx.addError(id, "No valid height input");
            return NodeSystem::PinValue{};
        }
        
        TerrainObject* terrain = tctx->terrain;
        TerrainManager& mgr = TerrainManager::getInstance();
        const std::vector<float> originalHeight = *inputHeight.data;
        
        // CRITICAL: Use scale values from TerrainContext (set at evaluation start)
        float preserved_scale_xz = tctx->scale_xz;
        float preserved_scale_y = tctx->scale_y;
        
        // ALWAYS apply input to terrain - handle size mismatch
        if (inputHeight.width != terrain->heightmap.width || 
            inputHeight.height != terrain->heightmap.height) {
            terrain->heightmap.width = inputHeight.width;
            terrain->heightmap.height = inputHeight.height;
            terrain->heightmap.data.resize(inputHeight.width * inputHeight.height);
        }
        terrain->heightmap.data = *inputHeight.data;
        
        // Apply scale from context
        terrain->heightmap.scale_xz = preserved_scale_xz;
        terrain->heightmap.scale_y = preserved_scale_y;
        terrain->dirty_mesh = true;
        
        // Get optional mask
        std::vector<float> mask;
        auto maskInput = getHeightInput(1, ctx);
        if (maskInput.isValid() && maskInput.data->size() == terrain->heightmap.data.size()) {
            mask = *maskInput.data;
        }

        // Hardness connected to this node is evaluation-local. Preserve any
        // terrain-authored hardness and never retain a disconnected pin's last
        // image as hidden node state.
        const std::vector<float> preservedTerrainHardness = terrain->hardnessMap;
        std::vector<float> evaluationHardness;
        auto hardnessInput = getHeightInput(2, ctx);
        if (hardnessInput.isValid() && hardnessInput.data->size() == terrain->heightmap.data.size()) {
            evaluationHardness = *hardnessInput.data;
            terrain->hardnessMap = evaluationHardness;
        } else {
            terrain->hardnessMap.clear();
        }
        
        if (useGPU) {
            mgr.thermalErosionGPU(terrain, params, mask);
        } else {
            mgr.thermalErosion(terrain, params, mask, [&ctx](float f) { ctx.reportNodeProgress(f); });
        }
        
        auto result = createHeightOutput(inputHeight.width, inputHeight.height);
        *result.data = terrain->heightmap.data;
        
        // Apply Edge Falloff if enabled
        if (this->edgeFalloffWidth > 0.01f) {
            applyEdgeFalloff(*result.data, inputHeight.width, inputHeight.height, this->edgeFalloffWidth, this->edgeFalloffValue);
        }
        
        auto erosion = createMaskOutput(inputHeight.width, inputHeight.height);
        auto deposition = createMaskOutput(inputHeight.width, inputHeight.height);
        auto talus = createMaskOutput(inputHeight.width, inputHeight.height);
        auto rockExposure = createMaskOutput(inputHeight.width, inputHeight.height);
        const int w = inputHeight.width;
        const int h = inputHeight.height;
        const float cellSize = (std::max)(preserved_scale_xz / (std::max)(w, 1), 1e-5f);
        const float heightScale = (std::max)(std::abs(preserved_scale_y), 1e-5f);
        float maximumChange = 0.0f;
        for (size_t i = 0; i < originalHeight.size(); ++i) {
            maximumChange = (std::max)(maximumChange,
                std::abs((*result.data)[i] - originalHeight[i]));
        }
        const float invMaximumChange = maximumChange > 1e-8f ? 1.0f / maximumChange : 0.0f;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t index = static_cast<size_t>(y) * w + x;
                const float delta = (*result.data)[index] - originalHeight[index];
                (*erosion.data)[index] = clampValue(-delta * invMaximumChange, 0.0f, 1.0f);
                (*deposition.data)[index] = clampValue(delta * invMaximumChange, 0.0f, 1.0f);
                const int xl = (std::max)(x - 1, 0), xr = (std::min)(x + 1, w - 1);
                const int yu = (std::max)(y - 1, 0), yd = (std::min)(y + 1, h - 1);
                const float dx = ((*result.data)[static_cast<size_t>(y) * w + xr] -
                    (*result.data)[static_cast<size_t>(y) * w + xl]) * heightScale /
                    ((std::max)(xr - xl, 1) * cellSize);
                const float dz = ((*result.data)[static_cast<size_t>(yd) * w + x] -
                    (*result.data)[static_cast<size_t>(yu) * w + x]) * heightScale /
                    ((std::max)(yd - yu, 1) * cellSize);
                const float slope = std::sqrt(dx * dx + dz * dz);
                const float talusBand = 1.0f - clampValue(
                    std::abs(slope - params.talusAngle) /
                    (std::max)(params.talusAngle * 0.65f, 0.05f), 0.0f, 1.0f);
                float debrisDetail = 1.0f;
                if (params.fineDetail) {
                    const int debrisCells = (std::max)(1, static_cast<int>(
                        std::round(params.debrisSizeMeters / cellSize)));
                    debrisDetail = 0.62f + 0.38f * landformHash(
                        x / debrisCells, y / debrisCells, 9173);
                }
                (*talus.data)[index] = clampValue(talusBand *
                    (0.35f + 0.65f * (*deposition.data)[index]) * debrisDetail, 0.0f, 1.0f);
                const float hardness = evaluationHardness.size() == originalHeight.size()
                    ? clampValue(evaluationHardness[index], 0.0f, 1.0f) : 0.5f;
                (*rockExposure.data)[index] = clampValue(
                    (*erosion.data)[index] * (0.35f + 0.65f * hardness), 0.0f, 1.0f);
            }
        }
        ctx.setCachedValue(id, 0, result);
        ctx.setCachedValue(id, 1, erosion);
        ctx.setCachedValue(id, 2, deposition);
        ctx.setCachedValue(id, 3, talus);
        ctx.setCachedValue(id, 4, rockExposure);
        terrain->hardnessMap = preservedTerrainHardness;
        if (outputIndex == 1) return erosion;
        if (outputIndex == 2) return deposition;
        if (outputIndex == 3) return talus;
        if (outputIndex == 4) return rockExposure;
        return result;
    }
    
    const char* ThermalErosionNode::getPresetName(ThermalErosionPreset value) {
        switch (value) {
            case ThermalErosionPreset::Balanced: return "Balanced";
            case ThermalErosionPreset::AlpineScree: return "Alpine Scree";
            case ThermalErosionPreset::DesertRock: return "Desert Rock";
            case ThermalErosionPreset::SoftSediment: return "Soft Sediment";
            case ThermalErosionPreset::Custom: return "Custom";
        }
        return "Balanced";
    }

    void ThermalErosionNode::applyPreset(ThermalErosionPreset value) {
        preset = value;
        switch (value) {
            case ThermalErosionPreset::Balanced:
                params.iterations = 32; params.talusAngle = std::tan(31.0f * 0.0174532925f);
                params.erosionAmount = 0.22f; params.anisotropy = 0.12f;
                params.talusSettling = 0.85f; params.sedimentRemoval = 0.02f;
                params.fineDetail = false; params.debrisSizeMeters = 1.2f; break;
            case ThermalErosionPreset::AlpineScree:
                params.iterations = 58; params.talusAngle = std::tan(36.0f * 0.0174532925f);
                params.erosionAmount = 0.30f; params.anisotropy = 0.28f;
                params.talusSettling = 1.18f; params.sedimentRemoval = 0.06f;
                params.fineDetail = true; params.debrisSizeMeters = 2.4f; break;
            case ThermalErosionPreset::DesertRock:
                params.iterations = 42; params.talusAngle = std::tan(39.0f * 0.0174532925f);
                params.erosionAmount = 0.18f; params.anisotropy = 0.62f;
                params.talusSettling = 0.72f; params.sedimentRemoval = 0.18f;
                params.fineDetail = true; params.debrisSizeMeters = 1.6f; break;
            case ThermalErosionPreset::SoftSediment:
                params.iterations = 70; params.talusAngle = std::tan(25.0f * 0.0174532925f);
                params.erosionAmount = 0.34f; params.anisotropy = 0.05f;
                params.talusSettling = 1.35f; params.sedimentRemoval = 0.0f;
                params.fineDetail = false; params.debrisSizeMeters = 0.45f; break;
            case ThermalErosionPreset::Custom: break;
        }
        dirty = true;
    }

    void ThermalErosionNode::drawContent() {
        int presetIndex = static_cast<int>(preset);
        const char* presets[] = { "Balanced", "Alpine Scree", "Desert Rock", "Soft Sediment", "Custom" };
        if (ImGui::Combo("Preset", &presetIndex, presets, IM_ARRAYSIZE(presets)))
            applyPreset(static_cast<ThermalErosionPreset>(presetIndex));
        if (ImGui::Checkbox("Use GPU", &useGPU)) dirty = true;
        ImGui::TextDisabled("GPU uses Vulkan compute; CUDA/CPU remain fallbacks.");
        if (ImGui::DragInt("Iterations", &params.iterations, 1, 1, 500)) dirty = true;
        
        float uiDegrees = std::atan(params.talusAngle) * 180.0f / 3.14159f;
        if (ImGui::DragFloat("Talus Angle", &uiDegrees, 0.1f, 0.0f, 80.0f, "%.1f deg")) {
            params.talusAngle = std::tan(uiDegrees * 3.14159f / 180.0f);
            dirty = true;
        }
        bool physicalEdited = false;
        physicalEdited |= ImGui::DragFloat("Erosion Amount", &params.erosionAmount, 0.01f, 0.0f, 1.0f);
        physicalEdited |= ImGui::SliderFloat("Anisotropy", &params.anisotropy, 0.0f, 1.0f);
        physicalEdited |= ImGui::SliderFloat("Stress Direction", &params.anisotropyDirection, 0.0f, 360.0f, "%.0f deg");
        physicalEdited |= ImGui::SliderFloat("Talus Settling", &params.talusSettling, 0.0f, 2.0f);
        physicalEdited |= ImGui::SliderFloat("Sediment Removal", &params.sedimentRemoval, 0.0f, 1.0f);
        physicalEdited |= ImGui::Checkbox("Fine Debris", &params.fineDetail);
        if (params.fineDetail)
            physicalEdited |= ImGui::DragFloat("Debris Size", &params.debrisSizeMeters, 0.05f, 0.05f, 50.0f, "%.2f m");
        if (physicalEdited) { preset = ThermalErosionPreset::Custom; dirty = true; }

        ImGui::Separator();
        ImGui::Text("Edge Falloff");
        if (ImGui::DragFloat("Fade Width", &this->edgeFalloffWidth, 1.0f, 0.0f, 256.0f, "%.0f px")) dirty = true;
        if (ImGui::SliderFloat("Fade Value", &this->edgeFalloffValue, 0.0f, 1.0f)) dirty = true;
    }
    
    NodeSystem::PinValue FluvialErosionNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        if (!tctx || !tctx->terrain) {
            ctx.addError(id, "No terrain context");
            return NodeSystem::PinValue{};
        }
        
        auto inputHeight = getHeightInput(0, ctx);
        if (!inputHeight.isValid()) {
            ctx.addError(id, "No valid height input");
            return NodeSystem::PinValue{};
        }
        
        TerrainObject* terrain = tctx->terrain;
        TerrainManager& mgr = TerrainManager::getInstance();
        
        // CRITICAL: Preserve scales
        float preserved_scale_xz = tctx->scale_xz;
        float preserved_scale_y = tctx->scale_y;
        
        // Setup terrain data
        if (inputHeight.width != terrain->heightmap.width || 
            inputHeight.height != terrain->heightmap.height) {
            terrain->heightmap.width = inputHeight.width;
            terrain->heightmap.height = inputHeight.height;
            terrain->heightmap.data.resize(inputHeight.width * inputHeight.height);
        }
        const std::vector<float> originalHeight = *inputHeight.data;
        terrain->heightmap.data = *inputHeight.data;
        terrain->heightmap.scale_xz = preserved_scale_xz;
        terrain->heightmap.scale_y = preserved_scale_y;
        
        // Get optional mask
        std::vector<float> mask;
        auto maskInput = getHeightInput(1, ctx);
        if (maskInput.isValid() && maskInput.data->size() == terrain->heightmap.data.size()) {
            mask = *maskInput.data;
        }

        auto hardnessInput = getHeightInput(2, ctx);
        if (hardnessInput.isValid() && hardnessInput.data->size() == terrain->heightmap.data.size()) {
            terrain->hardnessMap = *hardnessInput.data;
        }

        std::vector<float> flowGuide;
        auto flowGuideInput = getHeightInput(3, ctx);
        if (flowGuideInput.isValid() && flowGuideInput.data->size() == terrain->heightmap.data.size()) {
            flowGuide = *flowGuideInput.data;
        }
        
        if (useGPU) {
            // ========================================================
            // GPU WAY: CPU-Parity Stream Power Erosion (Hybrid)
            // ========================================================
            mgr.fluvialErosionGPU(terrain, params, mask, flowGuide);
        } else {
            // ========================================================
            // CPU WAY: Global Hydrological Analysis
            // ========================================================
            mgr.fluvialErosion(terrain, params, mask,
                [&ctx](float f) { ctx.reportNodeProgress(f); }, flowGuide);
        }
        
        auto result = createHeightOutput(inputHeight.width, inputHeight.height);
        *result.data = terrain->heightmap.data;
        
        if (this->edgeFalloffWidth > 0.01f) {
            applyEdgeFalloff(*result.data, inputHeight.width, inputHeight.height, this->edgeFalloffWidth, this->edgeFalloffValue);
        }

        auto erosionMap = buildPackedErosionMap(
            originalHeight,
            *result.data,
            inputHeight.width,
            inputHeight.height,
            terrain->flowMap.empty() ? nullptr : &terrain->flowMap,
            terrain->hardnessMap.empty() ? nullptr : &terrain->hardnessMap,
            mask.empty() ? nullptr : &mask);
        terrain->erosionMapRGBA = *erosionMap.data;

        ctx.setCachedValue(id, 0, result);
        ctx.setCachedValue(id, 1, erosionMap);
        return (outputIndex == 1) ? NodeSystem::PinValue{erosionMap} : NodeSystem::PinValue{result};
    }
    
    void FluvialErosionNode::drawContent() {
        // Old serialized nodes may contain zero inertia from the former stream-power
        // UI.  Particle runoff needs a small directional memory to cross micro-relief.
        params.inertia = std::clamp(params.inertia, 0.12f, 0.98f);
        if (ImGui::Checkbox("Use GPU", &useGPU)) dirty = true;
        ImGui::TextDisabled("GPU uses device-resident particle runoff; CPU mode is unchanged.");
        ImGui::TextDisabled("Optional Flow Guide locks carving to watershed channels.");

        if (ImGui::Button(useGPU ? "Reset GPU Params" : "Reset CPU Params")) {
            params = HydraulicErosionParams();
            params.iterations = 250000;
            params.dropletLifetime = 384;
            params.inertia = 0.25f;
            params.sedimentCapacity = 1.5f;
            params.erosionRadius = 4;
            params.erodeSpeed = 0.12f;
            params.depositSpeed = 0.20f;
            params.evaporateSpeed = 0.001f;
            params.minSlope = 0.003f;
            dirty = true;
        }
        ImGui::TextColored(
            useGPU ? ImVec4(0.4f, 0.7f, 1.0f, 1.0f) : ImVec4(0.4f, 1.0f, 0.7f, 1.0f),
            useGPU ? "Mode: GPU Fluvial Runoff + Deposition" : "Mode: CPU Stream Power River Carver");
        ImGui::TextDisabled("Reach = Travel Length + Water Retention. GPU updates terrain every 32 cells.");
        if (ImGui::DragInt("Runoff Droplets", &params.iterations, 25000, 25000, 1500000, "%d parcels")) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Rainfall coverage and discharge sampling. More parcels reinforce shared channels.");
        if (ImGui::DragInt("Travel Length", &params.dropletLifetime, 4, 32, 1024, "%d cells")) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Total parcel reach. It is internally continued in 32-cell physics segments for stable channel formation.");
        if (ImGui::DragFloat("Flow Inertia", &params.inertia, 0.01f, 0.12f, 0.98f)) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Direction persistence. Too high can overshoot bends; 0.2-0.5 follows terrain well.");
        if (ImGui::DragFloat("Sediment Capacity", &params.sedimentCapacity, 0.05f, 0.1f, 8.0f)) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("How much soil water can carry before settling. Higher values transport material farther.");
        if (ImGui::DragFloat("Erosion Rate", &params.erodeSpeed, 0.01f, 0.01f, 1.5f)) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Channel cutting strength, not travel distance. Excessive values deepen channels rapidly.");
        if (ImGui::DragFloat("Settling Rate", &params.depositSpeed, 0.01f, 0.0f, 1.0f)) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Higher values deposit sediment sooner; lower values carry it farther downstream.");
        float waterRetention = 1.0f - params.evaporateSpeed;
        if (ImGui::DragFloat("Water Retention", &waterRetention, 0.0001f, 0.98f, 0.9999f, "%.4f")) {
            params.evaporateSpeed = 1.0f - waterRetention;
            dirty = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Higher retention means longer rivers. 0.999 is persistent runoff; 0.98 dries quickly.");
        if (ImGui::DragInt("Channel Width", &params.erosionRadius, 1, 1, 12)) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Maximum cross-flow bed radius. Effective range now matches the full 1-12 UI range.");
        if (ImGui::DragFloat("Flat Slope", &params.minSlope, 0.0005f, 0.0001f, 0.05f, "%.4f")) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Below this physical slope, broad catchment guidance and meandering dominate.");
        
        ImGui::Separator();
        ImGui::Text("Edge Falloff");
        if (ImGui::DragFloat("Fade Width", &this->edgeFalloffWidth, 1.0f, 0.0f, 256.0f, "%.0f px")) dirty = true;
        if (ImGui::SliderFloat("Fade Value", &this->edgeFalloffValue, 0.0f, 1.0f)) dirty = true;
    }
    
    NodeSystem::PinValue WindErosionNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        if (!tctx || !tctx->terrain) {
            ctx.addError(id, "No terrain context");
            return NodeSystem::PinValue{};
        }
        
        auto inputHeight = getHeightInput(0, ctx);
        if (!inputHeight.isValid()) {
            ctx.addError(id, "No valid height input");
            return NodeSystem::PinValue{};
        }
        
        TerrainObject* terrain = tctx->terrain;
        TerrainManager& mgr = TerrainManager::getInstance();
        
        // CRITICAL: Use scale values from TerrainContext (set at evaluation start)
        float preserved_scale_xz = tctx->scale_xz;
        float preserved_scale_y = tctx->scale_y;
        
        // ALWAYS apply input to terrain - handle size mismatch
        if (inputHeight.width != terrain->heightmap.width || 
            inputHeight.height != terrain->heightmap.height) {
            terrain->heightmap.width = inputHeight.width;
            terrain->heightmap.height = inputHeight.height;
            terrain->heightmap.data.resize(inputHeight.width * inputHeight.height);
        }
        terrain->heightmap.data = *inputHeight.data;
        
        // Apply scale from context
        terrain->heightmap.scale_xz = preserved_scale_xz;
        terrain->heightmap.scale_y = preserved_scale_y;
        terrain->dirty_mesh = true;
        
        // Get optional mask
        std::vector<float> mask;
        auto maskInput = getHeightInput(1, ctx);
        if (maskInput.isValid() && maskInput.data->size() == terrain->heightmap.data.size()) {
            mask = *maskInput.data;
        }
        
        if (useGPU) {
            mgr.windErosionGPU(terrain, strength, direction, iterations, mask);
        } else {
            mgr.windErosion(terrain, strength, direction, iterations, mask, [&ctx](float f) { ctx.reportNodeProgress(f); });
        }
        
        auto result = createHeightOutput(inputHeight.width, inputHeight.height);
        *result.data = terrain->heightmap.data;
        
        // Apply Edge Falloff if enabled
        if (this->edgeFalloffWidth > 0.01f) {
            applyEdgeFalloff(*result.data, inputHeight.width, inputHeight.height, this->edgeFalloffWidth, this->edgeFalloffValue);
        }
        
        return result;
    }
    
    void WindErosionNode::drawContent() {
        if (ImGui::Checkbox("Use GPU", &useGPU)) dirty = true;
        ImGui::TextDisabled("GPU uses Vulkan compute; CUDA/CPU remain fallbacks.");
        if (ImGui::SliderFloat("Strength", &strength, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Direction", &direction, 0.0f, 360.0f)) dirty = true;
        if (ImGui::DragInt("Iterations", &iterations, 10, 1, 1000)) dirty = true;

        ImGui::Separator();
        ImGui::Text("Edge Falloff");
        if (ImGui::DragFloat("Fade Width", &this->edgeFalloffWidth, 1.0f, 0.0f, 256.0f, "%.0f px")) dirty = true;
        if (ImGui::SliderFloat("Fade Value", &this->edgeFalloffValue, 0.0f, 1.0f)) dirty = true;
    }

    // ============================================================================
    // SEDIMENT DEPOSITION NODE IMPLEMENTATIONS
    // ============================================================================
    

    
    
    
    

    // ============================================================================
    // EROSION WIZARD NODE IMPLEMENTATION
    // ============================================================================
    
    const char* ErosionWizardNode::getPresetName(ErosionPreset p) {
        switch (p) {
            case ErosionPreset::Custom: return "Custom";
            case ErosionPreset::YoungMountains: return "Young Mountains (1-10 My)";
            case ErosionPreset::MatureMountains: return "Mature Mountains (10-50 My)";
            case ErosionPreset::AncientPlateau: return "Ancient Plateau (100+ My)";
            case ErosionPreset::TropicalRainforest: return "Tropical Rainforest";
            case ErosionPreset::AridDesert: return "Arid Desert";
            case ErosionPreset::GlacialCarving: return "Glacial Carving";
            case ErosionPreset::CoastalErosion: return "Coastal Erosion";
            case ErosionPreset::VolcanicTerrain: return "Volcanic Terrain";
            case ErosionPreset::RiverDelta: return "River Delta";
            default: return "Unknown";
        }
    }
    
    void ErosionWizardNode::applyPreset(ErosionPreset p) {
        switch (p) {
            case ErosionPreset::YoungMountains:
                timeScaleMy = 5.0f;
                rainfallFactor = 0.15f;    // Tamed: Was 1.0
                temperatureFactor = 0.1f;
                windFactor = 0.05f;
                break;
            case ErosionPreset::MatureMountains:
                timeScaleMy = 40.0f;
                rainfallFactor = 0.3f;     // Tamed: Was 1.2
                temperatureFactor = 0.2f;
                windFactor = 0.15f;
                break;
            case ErosionPreset::AncientPlateau:
                timeScaleMy = 250.0f;
                rainfallFactor = 0.6f;     // Ancient needs high cumulative work
                temperatureFactor = 0.4f;
                windFactor = 0.3f;
                break;
            case ErosionPreset::TropicalRainforest:
                timeScaleMy = 20.0f;
                rainfallFactor = 0.5f;     // Was 2.0
                temperatureFactor = 0.15f;
                windFactor = 0.1f;
                break;
            case ErosionPreset::AridDesert:
                timeScaleMy = 80.0f;
                rainfallFactor = 0.05f;
                temperatureFactor = 0.5f;
                windFactor = 0.6f;
                break;
            case ErosionPreset::GlacialCarving:
                timeScaleMy = 2.0f;
                rainfallFactor = 0.2f;
                temperatureFactor = 0.6f;  // High freeze-thaw
                windFactor = 0.2f;
                break;
            case ErosionPreset::CoastalErosion:
                timeScaleMy = 15.0f;
                rainfallFactor = 0.25f;
                temperatureFactor = 0.15f;
                windFactor = 0.4f;
                break;
            case ErosionPreset::VolcanicTerrain:
                timeScaleMy = 0.8f;
                rainfallFactor = 0.3f;
                temperatureFactor = 0.4f;
                windFactor = 0.1f;
                break;
            case ErosionPreset::RiverDelta:
                timeScaleMy = 10.0f;
                rainfallFactor = 0.4f;
                temperatureFactor = 0.1f;
                windFactor = 0.05f;
                break;
            default:
                break;
        }
    }
    
    NodeSystem::PinValue ErosionWizardNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto inputHeight = getHeightInput(0, ctx);
        if (!inputHeight.isValid()) {
            ctx.addError(id, "Erosion Wizard requires a valid height input");
            return NodeSystem::PinValue{};
        }

        // The legacy wizard used to mutate TerrainObject from drawContent(),
        // outside graph evaluation/finalize. Keep serialized projects loadable,
        // but make the node deterministic and side-effect free.
        isSimulating = false;
        currentPass = 0;
        cachedTerrain = nullptr;
        cachedMask.clear();
        originalHeight.clear();
        SCENE_LOG_WARN("[ErosionWizard] Legacy simulation is disabled; node is operating as passthrough.");

        if (outputIndex == 0) {
            return inputHeight;
        }

        auto result = createMaskOutput(inputHeight.width, inputHeight.height);
        std::fill(result.data->begin(), result.data->end(), 0.0f);
        return result;
    }
    
    void ErosionWizardNode::drawContent() {
        ImGui::TextWrapped("Legacy node disabled. Existing projects use a safe passthrough.");
        ImGui::BeginDisabled();
        // Preset selector (Disable during sim)
        ImGui::BeginDisabled(isSimulating);
        if (ImGui::BeginCombo("Preset", getPresetName(preset))) {
            for (int i = 0; i <= (int)ErosionPreset::RiverDelta; i++) {
                ErosionPreset p = static_cast<ErosionPreset>(i);
                bool selected = (preset == p);
                if (ImGui::Selectable(getPresetName(p), selected)) {
                    preset = p;
                    if (p != ErosionPreset::Custom) applyPreset(p);
                    dirty = true;
                }
                if (selected) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        
        ImGui::Separator();
        if (ImGui::SliderFloat("Time (My)", &timeScaleMy, 0.1f, 500.0f, "%.1f My")) dirty = true;
        ImGui::Text("Climate:");
        if (ImGui::SliderFloat("Rainfall", &rainfallFactor, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Temperature", &temperatureFactor, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Wind", &windFactor, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderInt("Quality", &qualityLevel, 1, 3)) dirty = true;
        if (!g_hasCUDA) useGPU = false;
        ImGui::BeginDisabled(!g_hasCUDA);
        if (ImGui::Checkbox("Use GPU", &useGPU)) dirty = true;
        ImGui::EndDisabled();
        if (!g_hasCUDA) ImGui::TextDisabled("CUDA required for GPU mode.");
        ImGui::EndDisabled();

        ImGui::Separator();
        
        // STATUS & CONTROLS
        if (isSimulating) {
            // Header
            ImGui::TextColored(ImVec4(0.2f, 1.0f, 0.4f, 1.0f), "Simulating...");
            ImGui::SameLine();
            if (ImGui::Button("Stop")) {
                isSimulating = false;
                SCENE_LOG_INFO("[ErosionWizard] Simulation stopped by user.");
            }
            
            // Progress bar
            float progress = (totalPasses > 0) ? (float)currentPass / (float)totalPasses : 0.0f;
            char overlay[32];
            sprintf(overlay, "Pass %d/%d", currentPass, totalPasses);
            ImGui::ProgressBar(progress, ImVec2(-1, 0), overlay);
            
            // EXECUTE ONE PASS PER FRAME
            if (cachedTerrain && currentPass < totalPasses) {
                TerrainManager& mgr = TerrainManager::getInstance();
                
                // 1. Thermal
                if (temperatureFactor > 0.01f && thermalItersPerPass > 0) {
                    ThermalErosionParams tp;
                    tp.iterations = thermalItersPerPass;
                    // Normalize Talus Angle: UI uses degrees, Kernel uses tangent (h/w)
                    float degrees = 30.0f - temperatureFactor * 10.0f; // Soften as it gets hotter
                    tp.talusAngle = std::tan(degrees * 3.14159f / 180.0f);
                    tp.erosionAmount = 0.4f * temperatureFactor;
                    
                    if (useGPU) mgr.thermalErosionGPU(cachedTerrain, tp, cachedMask);
                    else mgr.thermalErosion(cachedTerrain, tp, cachedMask);
                }
                
                // 2. Hydraulic
                if (rainfallFactor > 0.01f && hydraulicItersPerPass > 0) {
                    HydraulicErosionParams hp;
                    // SCALE ITERATIONS by resolution for consistent density in Wizard
                    int w = cachedTerrain->heightmap.width;
                    int h = cachedTerrain->heightmap.height;
                    float resScale = (float)(w * h) / (512.0f * 512.0f);
                    hp.iterations = static_cast<int>(hydraulicItersPerPass * resScale);
                    
                    hp.erosionRadius = 2; // Fixed radius for stability
                    hp.depositSpeed = 0.2f; // Balanced for consistency
                    hp.sedimentCapacity = 2.0f * rainfallFactor; // Tamed from 12.0
                    hp.evaporateSpeed = 0.012f;
                    hp.erodeSpeed = 0.15f * rainfallFactor; // Tamed from 0.6
                    hp.gravity = 10.0f;
                    hp.dropletLifetime = 128;
                    
                    if (useGPU) mgr.fluvialErosionGPU(cachedTerrain, hp, cachedMask);
                    else mgr.hydraulicErosion(cachedTerrain, hp, cachedMask);
                }
                
                // 3. Wind
                if (windFactor > 0.01f && windItersPerPass > 0) {
                     if (useGPU) mgr.windErosionGPU(cachedTerrain, windFactor * 0.8f, 45.0f, windItersPerPass, cachedMask);
                     else mgr.windErosion(cachedTerrain, windFactor * 0.8f, 45.0f, windItersPerPass, cachedMask);
                }
                
                // Update Mesh & Viewport
                mgr.updateTerrainMesh(cachedTerrain);
                using ::g_bvh_rebuild_pending; // block-scope extern would name the enclosing namespace on conforming compilers
                using ::g_optix_rebuild_pending; // block-scope extern would name the enclosing namespace on conforming compilers
                g_bvh_rebuild_pending = true;
                g_optix_rebuild_pending = true;
                
                currentPass++;
            } else {
                isSimulating = false;
                SCENE_LOG_INFO("[ErosionWizard] Simulation complete!");
            }
        } else {
            ImGui::TextDisabled("Status: Ready (Press Evaluate)");
        }
        ImGui::EndDisabled();
    }

    // ============================================================================
    // OUTPUT NODE IMPLEMENTATIONS
    // ============================================================================
    
    NodeSystem::PinValue HeightOutputNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        if (!tctx || !tctx->terrain) {
            ctx.addError(id, "No terrain context");
            return NodeSystem::PinValue{};
        }
        
        auto inputHeight = getHeightInput(0, ctx);
        if (!inputHeight.isValid()) {
            ctx.addError(id, "No valid height input");
            return NodeSystem::PinValue{};
        }
        
        TerrainObject* terrain = tctx->terrain;
        TerrainManager& mgr = TerrainManager::getInstance();
        
        // CRITICAL: Use scale values from TerrainContext (set at evaluation start)
        // This ensures consistent scale throughout the entire node chain
        float preserved_scale_xz = tctx->scale_xz;
        float preserved_scale_y = tctx->scale_y;
        
        // Resize terrain if dimensions changed
        if (inputHeight.width != terrain->heightmap.width || 
            inputHeight.height != terrain->heightmap.height) {
            terrain->heightmap.width = inputHeight.width;
            terrain->heightmap.height = inputHeight.height;
            terrain->heightmap.data.resize(inputHeight.width * inputHeight.height);
        }
        
        // Apply heightmap data
        terrain->heightmap.data = *inputHeight.data;
        const size_t repairedSamples = repairNonFiniteHeightField(terrain->heightmap.data);
        if (repairedSamples != 0) {
            SCENE_LOG_WARN("[Height Output] Repaired " + std::to_string(repairedSamples) +
                " non-finite height samples before mesh/BVH publication.");
        }
        
        // Apply scale from context (guaranteed valid)
        terrain->heightmap.scale_xz = preserved_scale_xz;
        terrain->heightmap.scale_y = preserved_scale_y;
        
        terrain->dirty_mesh = true;
        terrain->dirty_region.markAllDirty();
        mgr.updateTerrainMesh(terrain);
        
        return NodeSystem::PinValue{}; // Output nodes don't produce data
    }
    
    NodeSystem::PinValue SplatOutputNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        if (!tctx || !tctx->terrain) {
            ctx.addError(id, "No terrain context");
            return NodeSystem::PinValue{};
        }
        
        auto splatInput = getImageInput(0, ctx);
        if (!splatInput.isValid() || splatInput.channels != 4) {
            ctx.addError(id, "Splat input must be a valid RGBA image");
            return NodeSystem::PinValue{};
        }
        
        TerrainObject* terrain = tctx->terrain;
        
        // Apply splat data to terrain if autoApply enabled. Terrain splat maps
        // intentionally use at least 512x512, while graph data follows the
        // height resolution, so the output boundary owns the RGBA resample.
        if (autoApplyToTerrain) {
            TerrainManager& terrainManager = TerrainManager::getInstance();
            if (!terrain->splatMap) terrainManager.initLayers(terrain);
            terrainManager.resizeSplatMap(terrain);
            if (!terrain->splatMap || terrain->splatMap->width <= 0 || terrain->splatMap->height <= 0) {
                ctx.addError(id, "Terrain splat map could not be initialized");
                return NodeSystem::PinValue{};
            }

            int sw = terrain->splatMap->width;
            int sh = terrain->splatMap->height;
            const size_t destinationPixels = static_cast<size_t>(sw) * sh;
            if (terrain->splatMap->pixels.size() != destinationPixels) {
                terrain->splatMap->pixels.resize(destinationPixels);
            }

            const int sourceWidth = splatInput.width;
            const int sourceHeight = splatInput.height;
            for (int y = 0; y < sh; ++y) {
                // Terrain graph images use heightmap row order (row 0 = local
                // Z/UV 0). Texture::pixels uses image-storage order, where row
                // 0 is sampled at UV 1. Paint, autoMask and project import all
                // use the same inversion; perform it once at this output boundary.
                const int terrainRow = (sh - 1) - y;
                const float sourceY = clampValue(
                    ((static_cast<float>(terrainRow) + 0.5f) * sourceHeight / sh) - 0.5f,
                    0.0f, static_cast<float>(sourceHeight - 1));
                const int y0 = static_cast<int>(std::floor(sourceY));
                const int y1 = clampValue(y0 + 1, 0, sourceHeight - 1);
                const float ty = sourceY - static_cast<float>(y0);
                for (int x = 0; x < sw; ++x) {
                    const float sourceX = clampValue(
                        ((static_cast<float>(x) + 0.5f) * sourceWidth / sw) - 0.5f,
                        0.0f, static_cast<float>(sourceWidth - 1));
                    const int x0 = static_cast<int>(std::floor(sourceX));
                    const int x1 = clampValue(x0 + 1, 0, sourceWidth - 1);
                    const float tx = sourceX - static_cast<float>(x0);
                    float weights[4]{};
                    for (int channel = 0; channel < 4; ++channel) {
                        const float v00 = (*splatInput.data)[(static_cast<size_t>(y0) * sourceWidth + x0) * 4 + channel];
                        const float v10 = (*splatInput.data)[(static_cast<size_t>(y0) * sourceWidth + x1) * 4 + channel];
                        const float v01 = (*splatInput.data)[(static_cast<size_t>(y1) * sourceWidth + x0) * 4 + channel];
                        const float v11 = (*splatInput.data)[(static_cast<size_t>(y1) * sourceWidth + x1) * 4 + channel];
                        const float top = v00 + (v10 - v00) * tx;
                        const float bottom = v01 + (v11 - v01) * tx;
                        weights[channel] = clampValue(top + (bottom - top) * ty, 0.0f, 1.0f);
                    }

                    // Rescale only what is actually out of range. This used to
                    // divide by the sum unconditionally, which silently undid
                    // every upstream author's decision to publish weights that
                    // do not add up to one - the composer's dial said one
                    // thing and the sink quietly did another.
                    float sum = weights[0] + weights[1] + weights[2] + weights[3];
                    if (sum <= 1e-6f) { weights[0] = 1.0f; sum = 1.0f; }
                    else if (sum <= 1.0f) { sum = 1.0f; }
                    auto& pixel = terrain->splatMap->pixels[static_cast<size_t>(y) * sw + x];
                    pixel.r = static_cast<uint8_t>(weights[0] / sum * 255.0f + 0.5f);
                    pixel.g = static_cast<uint8_t>(weights[1] / sum * 255.0f + 0.5f);
                    pixel.b = static_cast<uint8_t>(weights[2] / sum * 255.0f + 0.5f);
                    pixel.a = static_cast<uint8_t>(weights[3] / sum * 255.0f + 0.5f);
                }
            }
            terrain->splatMap->m_is_loaded = true;
            terrain->splatMap->updateGPU();

            const auto semanticInput = getImageInput(1, ctx);
            if (semanticInput.isValid()) {
                std::string semanticError;
                if (!TerrainSemanticMap::publish(*terrain, semanticInput, semanticError)) {
                    ctx.addError(id, semanticError);
                    return NodeSystem::PinValue{};
                }
            }
        }
        
        return NodeSystem::PinValue{};
    }
    
    void SplatOutputNode::drawContent() {
        if (ImGui::Checkbox("Apply to Terrain", &autoApplyToTerrain)) dirty = true;
        
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
        
        if (strlen(exportPath) > 0) {
            std::string shortPath = exportPath;
            if (shortPath.length() > 20) {
                shortPath = "..." + shortPath.substr(shortPath.length() - 17);
            }
            ImGui::TextDisabled("%s", shortPath.c_str());
        }
        
        if (ImGui::Button("Export PNG...")) {
            browseForExport = true;
        }
    }
    
    void SplatOutputNode::exportSplatMap(TerrainObject* terrain) {
        if (!terrain || !terrain->splatMap || strlen(exportPath) == 0) return;
        
        int sw = terrain->splatMap->width;
        int sh = terrain->splatMap->height;
        std::vector<uint8_t> rgba(sw * sh * 4);
        
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const int srcIdx = y * sw + x;
                const int dstIdx = ((sh - 1) - y) * sw + x;
                rgba[dstIdx * 4 + 0] = terrain->splatMap->pixels[srcIdx].r;
                rgba[dstIdx * 4 + 1] = terrain->splatMap->pixels[srcIdx].g;
                rgba[dstIdx * 4 + 2] = terrain->splatMap->pixels[srcIdx].b;
                rgba[dstIdx * 4 + 3] = terrain->splatMap->pixels[srcIdx].a;
            }
        }
        
        stbi_write_png(exportPath, sw, sh, 4, rgba.data(), sw * 4);
    }

    // HARDNESS OUTPUT
    NodeSystem::PinValue HardnessOutputNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        if (!tctx || !tctx->terrain) {
            ctx.addError(id, "No terrain context");
            return NodeSystem::PinValue{};
        }
        
        auto hardnessInput = getHeightInput(0, ctx);
        if (!hardnessInput.isValid()) {
            return NodeSystem::PinValue{};
        }
        
        TerrainObject* terrain = tctx->terrain;
        int w = hardnessInput.width;
        int h = hardnessInput.height;
        if (terrain->heightmap.width >= 2 && terrain->heightmap.height >= 2 &&
            (w != terrain->heightmap.width || h != terrain->heightmap.height)) {
            ctx.addError(id, "Hardness resolution must match terrain height resolution");
            return NodeSystem::PinValue{};
        }
        
        // Ensure hardness map matches size
        if (terrain->hardnessMap.size() != (size_t)(w * h)) {
            terrain->hardnessMap.resize(w * h, 0.5f);
        }
        
        // Copy data directly to terrain hardness map
        terrain->hardnessMap = *hardnessInput.data;
        
        // Pass-through for chaining
        return hardnessInput;
    }

    // HARDNESS INPUT
    NodeSystem::PinValue HardnessInputNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        if (!tctx || !tctx->terrain) {
            ctx.addError(id, "No terrain context");
            return NodeSystem::PinValue{};
        }
        
        TerrainObject* terrain = tctx->terrain;
        int w = terrain->heightmap.width;
        int h = terrain->heightmap.height;
        if (w < 2 || h < 2) {
            w = tctx->width;
            h = tctx->height;
        }
        
        auto result = createMaskOutput(w, h);
        
        // If terrain doesn't have a hardness map, create a default one (0.5)
        if (terrain->hardnessMap.size() != (size_t)(w * h)) {
            terrain->hardnessMap.assign(w * h, 0.5f);
        }
        
        *result.data = terrain->hardnessMap;
        return result;
    }

    // ============================================================================
    // MATH NODE IMPLEMENTATIONS
    // ============================================================================
    
    NodeSystem::PinValue MathNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto inputA = getHeightInput(0, ctx);
        auto inputB = getHeightInput(1, ctx);
        if (!inputA.isValid() || !inputB.isValid()) {
            ctx.addError(id, "Math combines two fields; connect both A and B");
            return NodeSystem::PinValue{};
        }
        
        auto result = createHeightOutput(inputA.width, inputA.height);
        
        // Calculate scale ratios if dimensions differ
        float scaleX = 1.0f;
        float scaleY = 1.0f;
        if (inputB.width != inputA.width || inputB.height != inputA.height) {
            scaleX = (float)inputB.width / (float)inputA.width;
            scaleY = (float)inputB.height / (float)inputA.height;
        }
        
        int w = inputA.width;
        int h = inputA.height;
        
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = y * w + x;
                float a = (*inputA.data)[idx];
                float b;
                if (scaleX == 1.0f && scaleY == 1.0f) {
                    b = (*inputB.data)[idx];
                } else {
                    // Nearest Neighbor Resampling for Input B
                    int bx = (std::min)((int)(x * scaleX), inputB.width - 1);
                    int by = (std::min)((int)(y * scaleY), inputB.height - 1);
                    b = (*inputB.data)[by * inputB.width + bx];
                }
                
                switch (operation) {
                    case MathOp::Add: (*result.data)[idx] = a + b; break;
                    case MathOp::Subtract: (*result.data)[idx] = a - b; break;
                    case MathOp::Multiply: (*result.data)[idx] = a * b; break;
                    case MathOp::Divide: (*result.data)[idx] = (b != 0) ? a / b : 0; break;
                    case MathOp::Min: (*result.data)[idx] = (std::min)(a, b); break;
                    case MathOp::Max: (*result.data)[idx] = (std::max)(a, b); break;
                }
            }
        }
        
        return result;
    }
    
    void MathNode::drawContent() {
        const char* opNames[] = { "Add", "Subtract", "Multiply", "Divide", "Min", "Max" };
        int opIdx = (int)operation;
        if (ImGui::Combo("Op", &opIdx, opNames, 6)) {
            operation = (MathOp)opIdx;
            dirty = true;
        }
    }
    
    NodeSystem::PinValue BlendNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto inputA = getHeightInput(0, ctx);
        auto inputB = getHeightInput(1, ctx);
        
        if (!inputA.isValid() || !inputB.isValid()) {
            ctx.addError(id, "Both inputs A and B required");
            return NodeSystem::PinValue{};
        }
        
        if (inputA.width != inputB.width || inputA.height != inputB.height) {
            ctx.addError(id, "Input resolution mismatch; insert a Resample node");
            return NodeSystem::PinValue{};
        }
        
        auto result = createHeightOutput(inputA.width, inputA.height);
        auto maskInput = getHeightInput(2, ctx);
        bool hasMask = maskInput.isValid() && maskInput.data->size() == inputA.data->size();
        
        size_t size = inputA.data->size();
        for (size_t i = 0; i < size; i++) {
            float blend = hasMask ? (*maskInput.data)[i] : alpha;
            (*result.data)[i] = (*inputA.data)[i] * (1.0f - blend) + (*inputB.data)[i] * blend;
        }
        
        return result;
    }
    
    void BlendNode::drawContent() {
        if (ImGui::DragFloat("Alpha", &alpha, 0.01f, 0.0f, 1.0f)) dirty = true;
    }
    
    NodeSystem::PinValue ClampNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto input = getHeightInput(0, ctx);
        if (!input.isValid()) {
            ctx.addError(id, "No valid input");
            return NodeSystem::PinValue{};
        }
        
        auto result = createHeightOutput(input.width, input.height);
        
        for (size_t i = 0; i < input.data->size(); i++) {
            (*result.data)[i] = clampValue((*input.data)[i], minVal, maxVal);
        }
        
        return result;
    }
    
    void ClampNode::drawContent() {
        if (ImGui::DragFloat("Min", &minVal, 0.1f)) dirty = true;
        if (ImGui::DragFloat("Max", &maxVal, 0.1f)) dirty = true;
    }
    
    NodeSystem::PinValue InvertNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto input = getHeightInput(0, ctx);
        if (!input.isValid()) {
            ctx.addError(id, "No valid input");
            return NodeSystem::PinValue{};
        }
        
        auto result = createMaskOutput(input.width, input.height);
        
        for (size_t i = 0; i < input.data->size(); i++) {
            (*result.data)[i] = 1.0f - (*input.data)[i];
        }
        
        return result;
    }

    // ============================================================================
    // MASK NODE IMPLEMENTATIONS
    // ============================================================================
    
    NodeSystem::PinValue SlopeMaskNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        auto input = getHeightInput(0, ctx);
        
        if (!tctx || !input.isValid()) {
            ctx.addError(id, "Invalid context or input");
            return NodeSystem::PinValue{};
        }
        
        int w = input.width;
        int h = input.height;
        auto result = createMaskOutput(w, h);

        const auto metric = getFieldMetric(ctx, w);

        // The loop used to start at 1 and stop at h-1, leaving a one-pixel
        // frame of "perfectly flat" around every slope mask. gradientAt
        // clamps its neighbors and divides by the run it actually walked, so
        // the border gets a correct one-sided gradient instead of no value.
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                const float slope = TerrainFieldMath::slopeDegrees(
                    TerrainFieldMath::gradientAt(*input.data, w, h, x, y, metric));

                float t = 0.0f;
                if (slope >= minSlope && slope <= maxSlope) {
                    t = 1.0f;
                } else if (slope < minSlope) {
                    t = (std::max)(0.0f, 1.0f - (minSlope - slope) / (falloff * (maxSlope - minSlope) + 0.001f));
                } else {
                    t = (std::max)(0.0f, 1.0f - (slope - maxSlope) / (falloff * (maxSlope - minSlope) + 0.001f));
                }
                (*result.data)[idx] = t;
            }
        }
        
        return result;
    }
    
    void SlopeMaskNode::drawContent() {
        if (ImGui::DragFloat("Min Slope", &minSlope, 0.1f, 0.0f, 90.0f)) dirty = true;
        if (ImGui::DragFloat("Max Slope", &maxSlope, 0.1f, 0.0f, 90.0f)) dirty = true;
        if (ImGui::DragFloat("Falloff", &falloff, 0.01f, 0.0f, 1.0f)) dirty = true;
    }
    
    NodeSystem::PinValue HeightMaskNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        auto input = getHeightInput(0, ctx);
        
        if (!input.isValid()) {
            ctx.addError(id, "Invalid input");
            return NodeSystem::PinValue{};
        }
        
        // Get height scale to convert normalized heights to physical units
        float heightScale = (tctx && tctx->terrain) ? tctx->terrain->heightmap.scale_y : 1.0f;
        
        auto result = createMaskOutput(input.width, input.height);
        
        for (size_t i = 0; i < input.data->size(); i++) {
            // Convert normalized height (0-1) to physical height 
            float h = (*input.data)[i] * heightScale;
            float t = 0.0f;
            
            if (h >= minHeight && h <= maxHeight) {
                t = 1.0f;
            } else if (h < minHeight) {
                t = (std::max)(0.0f, 1.0f - (minHeight - h) / (falloff + 0.001f));
            } else {
                t = (std::max)(0.0f, 1.0f - (h - maxHeight) / (falloff + 0.001f));
            }
            (*result.data)[i] = t;
        }
        
        return result;
    }
    
    void HeightMaskNode::drawContent() {
        if (ImGui::DragFloat("Min Height", &minHeight, 1.0f)) dirty = true;
        if (ImGui::DragFloat("Max Height", &maxHeight, 1.0f)) dirty = true;
        if (ImGui::DragFloat("Falloff", &falloff, 0.1f, 0.0f, 100.0f)) dirty = true;
    }
    
    NodeSystem::PinValue CurvatureMaskNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        return computeAdaptiveCurvatureMask(*this, ctx);
    }
    
    void CurvatureMaskNode::drawContent() {
        if (ImGui::DragFloat("Min Curve", &minCurve, 0.01f)) dirty = true;
        if (ImGui::DragFloat("Max Curve", &maxCurve, 0.01f)) dirty = true;
        if (ImGui::Checkbox("Select Convex (Ridges)", &selectConvex)) dirty = true;
    }
    
    // ============================================================================
    // FLOW AND EXPOSURE MASK IMPLEMENTATIONS
    // ============================================================================
    
    // FLOW MASK - Soil/sediment accumulation
    NodeSystem::PinValue FlowMaskNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        auto input = getHeightInput(0, ctx);
        
        if (!tctx || !input.isValid()) {
            ctx.addError(id, "Invalid context or input");
            return NodeSystem::PinValue{};
        }
        
        const int w = input.width;
        const int h = input.height;
        if (w < 2 || h < 2) {
            ctx.addError(id, "Flow Mask requires at least a 2x2 height image");
            return NodeSystem::PinValue{};
        }
        auto result = createMaskOutput(w, h);
        const int pixelCount = w * h;
        const float heightScale = std::max(0.0001f, tctx->scale_y);
        const float cellSize = std::max(0.0001f, tctx->scale_xz / static_cast<float>(std::max(w, h)));

        // Measured discharge wins outright. Blending it with a geometric
        // proxy would produce a third field that is neither, and the whole
        // point of an authority is that there is one answer.
        const auto measured = inputs.size() > 1 ? getHeightInput(1, ctx) : NodeSystem::Image2DData{};
        // sameImageExtent() lives in a later anonymous namespace block; the
        // check is two comparisons, so it is spelled out rather than moving a
        // helper that other nodes below already depend on being where it is.
        const bool haveMeasured = measured.isValid() &&
                                  measured.width == w && measured.height == h;
        lastEvaluated = true;
        lastDischargeMeasured = haveMeasured;
        lastErosionUnwired = false;
        if (!haveMeasured) {
            if (auto* graph = ctx.getGraph()) {
                for (const auto& node : graph->nodes) {
                    if (dynamic_cast<HydraulicErosionNode*>(node.get())) {
                        lastErosionUnwired = true;
                        break;
                    }
                }
            }
        }
        if (measured.isValid() && !haveMeasured) {
            ctx.addError(id, "Flow: Discharge input resolution does not match Height");
            return NodeSystem::PinValue{};
        }

        static constexpr int dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
        static constexpr int dy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
        static constexpr float distance8[8] = {1.41421356f, 1.0f, 1.41421356f, 1.0f,
                                               1.0f, 1.41421356f, 1.0f, 1.41421356f};

        std::vector<float> flow;
        if (haveMeasured) {
            // The erosion sim measured this against the landscape it is
            // actually carving. Re-deriving it from the height would answer a
            // different question with the same name.
            flow.assign(measured.data->begin(), measured.data->begin() + pixelCount);
        } else {

        // Priority-flood removes closed numerical pits and records a guaranteed
        // route to the boundary. Unlike the old implementation, this drainage
        // solution is actually used by the accumulation pass.
        const std::vector<float>& height = *input.data;
        std::vector<float> filledHeight = height;
        std::vector<int> drainageParent(static_cast<size_t>(pixelCount), -1);
        std::vector<uint8_t> processed(static_cast<size_t>(pixelCount), 0);
        std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::greater<std::pair<float, int>>> pq;
        const float eps = std::max(1.0e-7f, 1.0e-5f / heightScale);

        for (int x = 0; x < w; x++) {
            pq.push({ filledHeight[x], x });
            pq.push({ filledHeight[(h - 1) * w + x], (h - 1) * w + x });
            processed[x] = processed[(h - 1) * w + x] = 1;
        }
        for (int y = 1; y < h - 1; y++) {
            pq.push({ filledHeight[y * w], y * w });
            pq.push({ filledHeight[y * w + w - 1], y * w + w - 1 });
            processed[y * w] = processed[y * w + w - 1] = 1;
        }

        while (!pq.empty()) {
            const int idx = pq.top().second;
            pq.pop();
            const float centerFilled = filledHeight[static_cast<size_t>(idx)];
            const int x = idx % w;
            const int y = idx / w;

            for (int d = 0; d < 8; d++) {
                int nx = x + dx8[d], ny = y + dy8[d];
                if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                int nIdx = ny * w + nx;
                if (processed[static_cast<size_t>(nIdx)]) continue;
                const float routedHeight = std::max(filledHeight[static_cast<size_t>(nIdx)], centerFilled + eps);
                filledHeight[static_cast<size_t>(nIdx)] = routedHeight;
                drainageParent[static_cast<size_t>(nIdx)] = idx;
                processed[static_cast<size_t>(nIdx)] = 1;
                pq.push({routedHeight, nIdx});
            }
            if ((idx & 0x7fff) == 0 && ctx.isCancelled()) return NodeSystem::PinValue{};
        }

        // One deterministic D8 receiver per cell creates continuous channel
        // trees. The previous MFD path sprayed every cell into many neighbors,
        // which was the source of the noisy, almost-everywhere grass blending.
        std::vector<int> receiver(static_cast<size_t>(pixelCount), -1);
        for (int y = 1; y < h - 1; ++y) {
            for (int x = 1; x < w - 1; ++x) {
                const int idx = y * w + x;
                float bestSlope = 0.0f;
                int best = -1;
                for (int d = 0; d < 8; ++d) {
                    const int nidx = (y + dy8[d]) * w + (x + dx8[d]);
                    const float drop = (filledHeight[static_cast<size_t>(idx)] -
                                        filledHeight[static_cast<size_t>(nidx)]) * heightScale;
                    const float slope = drop / (distance8[d] * cellSize);
                    if (slope > bestSlope) {
                        bestSlope = slope;
                        best = nidx;
                    }
                }
                receiver[static_cast<size_t>(idx)] = best >= 0 ? best : drainageParent[static_cast<size_t>(idx)];
            }
        }

        // Accumulation must be pushed downstream in RECEIVER order, not in
        // height order. Sorting by filledHeight looks equivalent and is not:
        // priority-flood raises a pit by eps per step, and over a wide flat
        // basin that ladder is smaller than float resolution at those heights
        // (0.5f + 1e-7f == 0.5f), so every cell of a lake compares EQUAL. The
        // tie-break then fell back to pixel index, which has nothing to do
        // with which cell drains into which - so a river's accumulated
        // discharge was handed to cells that had already been visited and
        // never re-emerged past the basin. The channel died at the lake shore
        // and the reach below it read as ungathered terrain.
        //
        // Kahn ordering over the drainage tree is exact regardless of ties.
        std::vector<int> pending(static_cast<size_t>(pixelCount), 0);
        for (int i = 0; i < pixelCount; ++i) {
            const int next = receiver[static_cast<size_t>(i)];
            if (next >= 0 && next != i) ++pending[static_cast<size_t>(next)];
        }
        std::vector<int> order;
        order.reserve(static_cast<size_t>(pixelCount));
        for (int i = 0; i < pixelCount; ++i) {
            if (pending[static_cast<size_t>(i)] == 0) order.push_back(i);
        }
        for (size_t cursor = 0; cursor < order.size(); ++cursor) {
            const int next = receiver[static_cast<size_t>(order[cursor])];
            if (next < 0 || next == order[cursor]) continue;
            if (--pending[static_cast<size_t>(next)] == 0) order.push_back(next);
        }
        // A cycle would silently drop its cells from the traversal, so append
        // whatever Kahn could not reach rather than leaving those cells with
        // only their own rainfall.
        if (order.size() < static_cast<size_t>(pixelCount)) {
            std::vector<uint8_t> visited(static_cast<size_t>(pixelCount), 0);
            for (const int idx : order) visited[static_cast<size_t>(idx)] = 1;
            for (int i = 0; i < pixelCount; ++i) {
                if (!visited[static_cast<size_t>(i)]) order.push_back(i);
            }
        }

        flow.assign(static_cast<size_t>(pixelCount), 1.0f);
        const float retained = clampValue(decay, 0.95f, 1.0f);
        for (const int idx : order) {
            const int next = receiver[static_cast<size_t>(idx)];
            if (next >= 0 && next != idx) {
                flow[static_cast<size_t>(next)] += flow[static_cast<size_t>(idx)] * retained;
            }
            if ((idx & 0x7fff) == 0 && ctx.isCancelled()) return NodeSystem::PinValue{};
        }

        } // derived discharge

        if (tctx->terrain && tctx->publishTerrainState) {
            tctx->terrain->flowMap.resize(static_cast<size_t>(pixelCount));
            for (int i = 0; i < pixelCount; ++i) {
                tctx->terrain->flowMap[static_cast<size_t>(i)] = flow[static_cast<size_t>(i)] * strength;
            }
        }

        // The baseline is the field's own minimum, not the constant 1.0 the
        // derived path happens to start every cell at. A measured discharge in
        // m3/s can sit anywhere; subtracting 1.0 from it would clamp most of
        // the map to zero and classify a river network out of existence. On
        // the derived field the minimum IS 1.0, so this is identical there.
        float maxAccumulation = -std::numeric_limits<float>::max();
        float minAccumulation = std::numeric_limits<float>::max();
        for (const float value : flow) {
            maxAccumulation = std::max(maxAccumulation, value);
            minAccumulation = std::min(minAccumulation, value);
        }
        const float logMaximum = std::max(1.0e-6f, std::log1p(maxAccumulation - minAccumulation));
        const float detailT = static_cast<float>(clampValue(detailLevel, 1, 8) - 1) / 7.0f;
        const float threshold = 0.72f + (0.16f - 0.72f) * detailT;
        const float softness = clampValue(channelSoftness, 0.01f, 0.20f);

        std::vector<float> channelMask(static_cast<size_t>(pixelCount), 0.0f);
        for (int i = 0; i < pixelCount; ++i) {
            const float magnitude = std::log1p(
                std::max(0.0f, flow[static_cast<size_t>(i)] - minAccumulation)) / logMaximum;
            float channel = clampValue((magnitude - (threshold - softness)) / (2.0f * softness), 0.0f, 1.0f);
            channel = channel * channel * (3.0f - 2.0f * channel);
            channelMask[static_cast<size_t>(i)] = channel * (normalize ? magnitude : 1.0f);
        }

        // Expand only existing channels by a few pixels. This controls bank
        // width without the old whole-image blur that polluted every biome.
        for (int pass = 0; pass < clampValue(bankSpread, 0, 4); ++pass) {
            std::vector<float> expanded = channelMask;
            for (int y = 1; y < h - 1; ++y) {
                for (int x = 1; x < w - 1; ++x) {
                    const int idx = y * w + x;
                    float neighborMax = 0.0f;
                    for (int d = 0; d < 8; ++d) {
                        neighborMax = std::max(neighborMax, channelMask[static_cast<size_t>((y + dy8[d]) * w + x + dx8[d])]);
                    }
                    expanded[static_cast<size_t>(idx)] = std::max(channelMask[static_cast<size_t>(idx)], neighborMax * 0.65f);
                }
            }
            channelMask.swap(expanded);
        }

        for (int i = 0; i < pixelCount; ++i) {
            (*result.data)[static_cast<size_t>(i)] = clampValue(channelMask[static_cast<size_t>(i)] * strength, 0.0f, 1.0f);
        }

        // Both outputs come out of one solve. Publishing the sibling into the
        // cache is what makes this an authority rather than a second producer:
        // a consumer reading Discharge and a consumer reading Channel are
        // guaranteed to be looking at the same water.
        NodeSystem::Image2DData discharge;
        discharge.width = w;
        discharge.height = h;
        discharge.channels = 1;
        discharge.semantic = NodeSystem::ImageSemantic::PhysicalScalar;
        discharge.data = std::make_shared<std::vector<float>>(flow);
        if (haveMeasured) {
            discharge.unit = measured.unit;
        } else {
            // Derived accumulation counts contributing cells internally.
            // Publish physical drainage area so the SquareMeters contract is
            // true and thresholds remain stable across map resolution.
            const float cellArea = cellSize * cellSize;
            for (float& value : *discharge.data) value *= cellArea;
            discharge.unit = NodeSystem::ImageUnit::SquareMeters;
        }

        if (outputIndex == 1) {
            ctx.setCachedValue(id, 0, result);
            return discharge;
        }
        ctx.setCachedValue(id, 1, discharge);
        return result;
    }

    void FlowMaskNode::drawContent() {
        // Which landscape is being classified. The dials below choose which
        // channels count as visible; they cannot fix a discharge field that
        // describes a different terrain than the one being rendered.
        if (!lastEvaluated) {
            ImGui::TextColored(ImVec4(0.70f, 0.70f, 0.75f, 1.0f), "Not evaluated yet");
        } else if (lastDischargeMeasured) {
            ImGui::TextColored(ImVec4(0.55f, 0.85f, 0.60f, 1.0f), "Measured discharge");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Classifying the field the erosion sim measured\n"
                                  "against the landscape it is carving.");
            }
        } else if (lastErosionUnwired) {
            // Two answers to "how much water is here", and the render shows
            // one while the physics ran on the other.
            ImGui::TextColored(ImVec4(0.95f, 0.55f, 0.30f, 1.0f),
                               "Derived - erosion sim NOT wired in");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "This graph HAS a Hydraulic Erosion node, but its Discharge\n"
                    "is not connected here. The channels below are derived from\n"
                    "the height alone: no lakes, no infiltration, no erosion\n"
                    "history. You are classifying one landscape and rendering\n"
                    "another, and the result still looks like a river network.\n"
                    "Wire Hydraulic Erosion > Discharge into this node.");
            }
        } else {
            ImGui::TextColored(ImVec4(0.70f, 0.70f, 0.75f, 1.0f),
                               "Derived from height (drainage area)");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("No erosion sim in the graph, so this is a pure\n"
                                  "drainage-area proxy. Defensible, but it knows\n"
                                  "nothing about lakes or infiltration.");
            }
        }
        ImGui::Separator();
        ImGui::SetNextItemWidth(80);
        if (ImGui::SliderInt("Detail", &detailLevel, 1, 8)) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("1: main rivers only, 8: finest tributaries");
        ImGui::SetNextItemWidth(80);
        if (ImGui::SliderInt("Bank Spread", &bankSpread, 0, 4)) dirty = true;
        ImGui::SetNextItemWidth(80);
        if (ImGui::SliderFloat("Strength", &strength, 0.1f, 2.0f)) dirty = true;
        ImGui::SetNextItemWidth(80);
        if (ImGui::SliderFloat("Persistence", &decay, 0.95f, 1.0f, "%.3f")) dirty = true;
        ImGui::SetNextItemWidth(80);
        if (ImGui::SliderFloat("Softness", &channelSoftness, 0.01f, 0.20f, "%.3f")) dirty = true;
        if (ImGui::Checkbox("Normalize", &normalize)) dirty = true;
    }
    
    // EXPOSURE MASK - Sun-facing direction
    NodeSystem::PinValue ExposureMaskNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        auto input = getHeightInput(0, ctx);
        
        if (!tctx || !input.isValid()) {
            ctx.addError(id, "Invalid context or input");
            return NodeSystem::PinValue{};
        }
        
        int w = input.width;
        int h = input.height;
        if (w < 2 || h < 2) {
            ctx.addError(id, "Exposure Mask requires at least a 2x2 height image");
            return NodeSystem::PinValue{};
        }
        auto result = createMaskOutput(w, h);
        
        // Shares the sample metric with every other slope consumer. The
        // gradient here used to be built from normalized heights with no
        // vertical scale, so a 100 m terrain presented a slope a hundred
        // times too shallow and every face read as equally sunlit.
        const auto metric = getFieldMetric(ctx, w);

        // Calculate sun direction vector
        float azimuthRad = sunAzimuth * 3.14159f / 180.0f;
        float elevationRad = sunElevation * 3.14159f / 180.0f;

        // Sun direction (pointing TO the sun)
        float sunX = std::sin(azimuthRad) * std::cos(elevationRad);
        float sunY = std::sin(elevationRad);
        float sunZ = std::cos(azimuthRad) * std::cos(elevationRad);

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                const size_t idx = static_cast<size_t>(y) * w + x;

                // Calculate surface normal from height gradient
                const auto gradient = TerrainFieldMath::gradientComponentsAt(
                    *input.data, w, h, x, y, metric);
                const float dzdx = gradient.dzdx;
                const float dzdy = gradient.dzdy;

                // Normal vector (unnormalized Y is up)
                float nx = -dzdx;
                float ny = 1.0f;
                float nz = -dzdy;
                float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (nlen > 0.001f) { nx /= nlen; ny /= nlen; nz /= nlen; }
                
                // Dot product with sun direction
                float exposure = nx * sunX + ny * sunY + nz * sunZ;
                
                // Apply contrast
                exposure = (exposure - 0.5f) * contrast + 0.5f;
                exposure = clampValue(exposure, 0.0f, 1.0f);
                
                if (invert) exposure = 1.0f - exposure;
                
                (*result.data)[idx] = exposure;
            }
        }
        
        // Fill borders
        for (int x = 0; x < w; x++) {
            (*result.data)[x] = (*result.data)[w + x];
            (*result.data)[(h-1) * w + x] = (*result.data)[(h-2) * w + x];
        }
        for (int y = 0; y < h; y++) {
            (*result.data)[y * w] = (*result.data)[y * w + 1];
            (*result.data)[y * w + w - 1] = (*result.data)[y * w + w - 2];
        }
        
        return result;
    }
    
    void ExposureMaskNode::drawContent() {
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Azimuth", &sunAzimuth, 0.0f, 360.0f, "%.0f\302\260")) {
            while(sunAzimuth < 0) sunAzimuth += 360;
            while(sunAzimuth >= 360) sunAzimuth -= 360;
            dirty = true;
        }
        
        // Visual Compass for Azimuth
        ImGui::SameLine();
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        ImVec2 cp = ImGui::GetCursorScreenPos();
        float c_size = 12.0f;
        cp.x += c_size + 5;
        cp.y += 12.0f;
        drawList->AddCircleFilled(cp, c_size + 2, IM_COL32(40, 40, 40, 255));
        drawList->AddCircle(cp, c_size, IM_COL32(200, 200, 200, 255), 16);
        
        float s_rad = sunAzimuth * 0.0174533f;
        ImVec2 s_needle(cp.x + sinf(s_rad) * c_size, cp.y - cosf(s_rad) * c_size);
        drawList->AddLine(cp, s_needle, IM_COL32(255, 200, 50, 255), 2.0f); // Golden sun color
        drawList->AddText(ImVec2(cp.x - 3, cp.y - c_size - 14), IM_COL32(200, 200, 200, 150), "N");
        ImGui::Dummy(ImVec2(c_size * 2 + 10, 1)); 

        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Elevation", &sunElevation, 0.0f, 90.0f, "%.0f\302\260")) dirty = true;
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Contrast", &contrast, 0.1f, 3.0f)) dirty = true;
        if (ImGui::Checkbox("Invert (Shadow)", &invert)) dirty = true;
    }

    NodeSystem::PinValue TerrainAnalysisNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto flow = getHeightInput(1, ctx);
        auto* tctx = getTerrainContext(ctx);
        if (!height.isValid() || height.width < 2 || height.height < 2 || !tctx) {
            ctx.addError(id, "Terrain Analysis requires a valid height input");
            return NodeSystem::PinValue{};
        }
        if (flow.isValid() && (flow.width != height.width || flow.height != height.height)) {
            ctx.addError(id, "Terrain Analysis flow input must match height resolution");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const size_t pixelCount = static_cast<size_t>(w) * h;
        const float heightScale = (std::max)(tctx->scale_y, 0.1f);
        const float cellSize = (std::max)(tctx->scale_xz / (std::max)(w - 1, 1), 1e-5f);
        std::array<NodeSystem::Image2DData, 5> result = {
            createMaskOutput(w, h), createMaskOutput(w, h), createMaskOutput(w, h),
            createMaskOutput(w, h), createMaskOutput(w, h)
        };

        std::vector<float> meters(pixelCount, 0.0f);
        float minimumHeight = (std::numeric_limits<float>::max)();
        float maximumHeight = (std::numeric_limits<float>::lowest)();
        for (size_t i = 0; i < pixelCount; ++i) {
            meters[i] = (*height.data)[i] * heightScale;
            minimumHeight = (std::min)(minimumHeight, meters[i]);
            maximumHeight = (std::max)(maximumHeight, meters[i]);
        }
        const float relief = (std::max)(maximumHeight - minimumHeight, 0.01f);

        // Integral field supplies broad concavity/valley context in O(N), shared
        // by every output instead of repeating box scans in biome nodes.
        const size_t stride = static_cast<size_t>(w) + 1u;
        std::vector<float> integral(stride * (static_cast<size_t>(h) + 1u), 0.0f);
        for (int y = 0; y < h; ++y) {
            float rowSum = 0.0f;
            for (int x = 0; x < w; ++x) {
                rowSum += meters[static_cast<size_t>(y) * w + x];
                integral[(static_cast<size_t>(y) + 1u) * stride + static_cast<size_t>(x) + 1u] =
                    integral[static_cast<size_t>(y) * stride + static_cast<size_t>(x) + 1u] + rowSum;
            }
        }
        const auto boxAverage = [&](int cx, int cy, int radius) {
            const int x0 = (std::max)(cx - radius, 0), y0 = (std::max)(cy - radius, 0);
            const int x1 = (std::min)(cx + radius, w - 1), y1 = (std::min)(cy + radius, h - 1);
            const size_t ax = static_cast<size_t>(x0), ay = static_cast<size_t>(y0);
            const size_t bx = static_cast<size_t>(x1 + 1), by = static_cast<size_t>(y1 + 1);
            const float sum = integral[by * stride + bx] - integral[ay * stride + bx] -
                integral[by * stride + ax] + integral[ay * stride + ax];
            return sum / static_cast<float>((x1 - x0 + 1) * (y1 - y0 + 1));
        };

        const int nearRadius = clampValue(neighborhoodRadius, 1, (std::max)(1, (std::min)(w, h) / 4));
        const int farRadius = clampValue(nearRadius * 4, nearRadius, (std::max)(nearRadius, (std::min)(w, h) / 3));
        const float valleyDenominator = (std::max)(relief * valleyScale, cellSize * 0.25f);
        const float curvatureDenominator = (std::max)(cellSize * curvatureScale, relief * 0.001f);
        TerrainFieldMath::FieldMetric gradientMetric;
        gradientMetric.worldScale = (std::max)(tctx->scale_xz, 1e-3f);
        gradientMetric.heightScale = 1.0f;
        gradientMetric.cellSize = cellSize;

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int xl = (std::max)(x - 1, 0), xr = (std::min)(x + 1, w - 1);
                const int yu = (std::max)(y - 1, 0), yd = (std::min)(y + 1, h - 1);
                const size_t index = static_cast<size_t>(y) * w + x;
                const float center = meters[index];
                // `meters` is already vertically scaled, so the shared helper
                // runs on a metric whose heightScale is 1.
                const float slope = TerrainFieldMath::slope01(
                    TerrainFieldMath::gradientAt(meters, w, h, x, y, gradientMetric));

                const float localAverage = (
                    meters[static_cast<size_t>(y) * w + xl] +
                    meters[static_cast<size_t>(y) * w + xr] +
                    meters[static_cast<size_t>(yu) * w + x] +
                    meters[static_cast<size_t>(yd) * w + x]) * 0.25f;
                const float concavity = clampValue((localAverage - center) / curvatureDenominator, 0.0f, 1.0f);
                const float convexity = clampValue((center - localAverage) / curvatureDenominator, 0.0f, 1.0f);
                const float valleyRise = (std::max)(boxAverage(x, y, nearRadius),
                    boxAverage(x, y, farRadius)) - center;
                const float valley = clampValue(valleyRise / valleyDenominator, 0.0f, 1.0f);
                const float flatness = 1.0f - clampValue(slope, 0.0f, 1.0f);
                const float terrainWetness = clampValue(
                    valley * 0.58f + concavity * 0.27f + flatness * 0.15f, 0.0f, 1.0f);
                const float flowWetness = flow.isValid()
                    ? clampValue((*flow.data)[index], 0.0f, 1.0f) : 0.0f;

                (*result[0].data)[index] = clampValue(slope, 0.0f, 1.0f);
                (*result[1].data)[index] = concavity;
                (*result[2].data)[index] = convexity;
                (*result[3].data)[index] = valley;
                (*result[4].data)[index] = 1.0f - (1.0f - terrainWetness) * (1.0f - flowWetness);
            }
        }

        for (int i = 0; i < 5; ++i) ctx.setCachedValue(id, i, result[static_cast<size_t>(i)]);
        return (outputIndex >= 0 && outputIndex < 5)
            ? NodeSystem::PinValue{result[static_cast<size_t>(outputIndex)]}
            : NodeSystem::PinValue{};
    }

    void TerrainAnalysisNode::drawContent() {
        bool edited = false;
        edited |= ImGui::SliderFloat("Valley Scale", &valleyScale, 0.005f, 0.5f, "%.3f");
        edited |= ImGui::SliderFloat("Curvature Scale", &curvatureScale, 0.05f, 10.0f, "%.2f");
        edited |= ImGui::SliderInt("Feature Radius", &neighborhoodRadius, 1, 64);
        ImGui::TextDisabled("One solve, five cached fields");
        if (edited) dirty = true;
    }

    namespace {
        constexpr int kHydrologyDx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
        constexpr int kHydrologyDy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

        int decodeFlowDirection(const NodeSystem::Image2DData& field, std::size_t pixelIndex) {
            if (!field.data) return -1;
            return TerrainHydrology::decodeFlowDirection(*field.data, field.channels, pixelIndex);
        }
    }

    NodeSystem::PinValue WatershedAnalysisNode::compute(
        int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        if (!height.isValid() || height.width < 2 || height.height < 2) {
            ctx.addError(id, "Watershed Analysis requires a valid height input");
            return NodeSystem::PinValue{};
        }
        const auto precipitation = getHeightInput(1, ctx);
        const auto waterInputDepth = getHeightInput(2, ctx);
        if (precipitation.isValid() &&
            (precipitation.width != height.width || precipitation.height != height.height)) {
            ctx.addError(id, "Watershed Analysis precipitation input must match height resolution");
            return NodeSystem::PinValue{};
        }
        if (waterInputDepth.isValid() &&
            (waterInputDepth.width != height.width || waterInputDepth.height != height.height)) {
            ctx.addError(id, "Watershed Analysis water-depth input must match height resolution");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const int count = w * h;
        auto* tctx = getTerrainContext(ctx);
        const float cellSizeX = tctx && tctx->terrain
            ? tctx->terrain->heightmap.scale_xz / static_cast<float>((std::max)(w - 1, 1)) : 1.0f;
        const float cellSizeZ = tctx && tctx->terrain
            ? tctx->terrain->heightmap.scale_xz / static_cast<float>((std::max)(h - 1, 1)) : 1.0f;
        const float catchmentCellArea = cellSizeX * cellSizeZ;
        const float rainfallPerCell = (std::max)(rainfall, 0.001f);
        std::array<NodeSystem::Image2DData, 7> result = {
            createHeightOutput(w, h), createMaskOutput(w, h),
            createMaskOutput(w, h), createMaskOutput(w, h), createHeightOutput(w, h),
            createHeightOutput(w, h), createHeightOutput(w, h)
        };
        result[6].semantic = NodeSystem::ImageSemantic::PhysicalScalar;
        result[6].unit = NodeSystem::ImageUnit::Meters;
        result[1].semantic = NodeSystem::ImageSemantic::PhysicalScalar;
        result[1].unit = NodeSystem::ImageUnit::Unitless;
        result[2].semantic = NodeSystem::ImageSemantic::Direction;
        result[2].unit = NodeSystem::ImageUnit::Unitless;
        result[3].semantic = NodeSystem::ImageSemantic::Categorical;
        result[3].unit = NodeSystem::ImageUnit::Identifier;
        result[4].semantic = NodeSystem::ImageSemantic::PhysicalScalar;
        result[4].unit = NodeSystem::ImageUnit::SquareMeters;
        result[5].semantic = NodeSystem::ImageSemantic::PhysicalScalar;
        result[5].unit = NodeSystem::ImageUnit::CubicMeters;
        std::vector<float>& filled = *result[0].data;
        std::vector<int> parent(static_cast<size_t>(count), -1);
        std::vector<uint8_t> visited(static_cast<size_t>(count), 0);

        using QueueEntry = std::pair<float, int>;
        std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<QueueEntry>> frontier;

        const float epsilon = (std::max)(flatEpsilon, 1e-7f);
        const float heightScaleMeters = tctx && tctx->terrain
            ? (std::max)(tctx->terrain->heightmap.scale_y, 1e-6f) : 1.0f;
        const std::vector<float>& originalHeight = *height.data;

        // ---- Hybrid breach-fill (Lindsay 2016) ---------------------------
        // Filling removes a pit by RAISING the basin to its sill. That surface
        // then leaks downstream as a product, not an intermediate: the river
        // mesh takes its elevation from it, the flat classifier reads it, the
        // channel mask is accumulated on it. Two consequences have no symptom
        // of their own. A hill LOWER than the sill is swallowed by the `max`
        // below and stops existing for routing, so the extracted river crosses
        // it. And the mesh sits on a surface the terrain is not at.
        //
        // Breaching removes the same pit by CUTTING the sill down along the
        // path the water would take, so the routed path stays inside terrain
        // that exists. Cheap outlets are breached, expensive ones are filled -
        // a real basin should still become a real lake.
        const float breachBudget = (std::max)(breachBudgetCubicMeters, 0.0f);
        const float breachDepthLimit = (std::max)(breachMaximumDepthMeters, 0.0f) / heightScaleMeters;
        // Distinguishes a real pit from the flood's own epsilon ladder. Both
        // terms matter: the ladder scales with epsilon, and one centimetre is
        // the physical floor below which nothing is worth carving.
        const float pitThreshold = (std::max)(epsilon * 4.0f, 0.01f / heightScaleMeters);
        // A drainage path longer than this is not a sill, it is a catchment.
        // Authored in metres so it means the same thing at any field
        // resolution; the volume budget cannot express this because halving
        // the cell size quarters the cost of every cell of trench.
        const float breachCellRun = 0.5f * (cellSizeX + cellSizeZ);
        const int kBreachWalkLimit = (std::max)(1, (std::min)(4096,
            static_cast<int>(breachMaximumLengthMeters / (std::max)(breachCellRun, 1.0e-3f))));
        int breachCount = 0;
        int filledPitCount = 0;
        double breachVolumeCubicMeters = 0.0;

        // ★★★ The flood runs TWICE, and that is the whole point of the split.
        //
        // Breaching lowers cells on the drainage path of a pit. Those cells
        // have already been popped, so basins conditioned EARLIER kept a level
        // computed against ground that the breach then cut away. The symptom is
        // not subtle once you know it: a lake sitting at its old spill level
        // with a freshly cut channel running parallel to it, a metre away and
        // lower, never draining into it. Descent stayed monotone - the check I
        // reasoned about - but the already-published lake level went stale.
        //
        // So pass 1 only DECIDES and cuts, writing a preprocessed surface, and
        // pass 2 floods that surface with breaching off. Every basin is then
        // conditioned against terrain nothing will move afterwards.
        std::vector<float> breachedHeight = *height.data;
        const auto runFlood = [&](bool allowBreach) -> bool {
            filled = breachedHeight;
            std::fill(parent.begin(), parent.end(), -1);
            std::fill(visited.begin(), visited.end(), 0u);
            frontier = std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<QueueEntry>>();
            const auto seedOutlet = [&](int index) {
                if (visited[static_cast<size_t>(index)]) return;
                visited[static_cast<size_t>(index)] = 1;
                frontier.push({filled[static_cast<size_t>(index)], index});
            };
            for (int x = 0; x < w; ++x) {
                seedOutlet(x);
                seedOutlet((h - 1) * w + x);
            }
            for (int y = 1; y < h - 1; ++y) {
                seedOutlet(y * w);
                seedOutlet(y * w + w - 1);
            }


            breachCount = 0;
            filledPitCount = 0;
            breachVolumeCubicMeters = 0.0;
            int processedCount = 0;
            while (!frontier.empty()) {
            const auto [priority, index] = frontier.top();
            frontier.pop();
            (void)priority;
            if ((++processedCount & 0x3fff) == 0) {
                if (ctx.isCancelled()) return false;
                ctx.reportNodeProgress(0.65f * static_cast<float>(processedCount) /
                    static_cast<float>((std::max)(count, 1)));
            }
            const int x = index % w;
            const int y = index / w;
            for (int direction = 0; direction < 8; ++direction) {
                const int nx = x + kHydrologyDx[direction];
                const int ny = y + kHydrologyDy[direction];
                if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                const int neighbor = ny * w + nx;
                if (visited[static_cast<size_t>(neighbor)]) continue;
                visited[static_cast<size_t>(neighbor)] = 1;
                parent[static_cast<size_t>(neighbor)] = index;
                // The tiny deterministic index term prevents equal-height queue
                // entries from producing platform-dependent drainage trees.
                // Avalanche-mixed: the previous raw LCG product kept a constant
                // difference between adjacent indices, laying sawtooth ramps
                // across flats that steered drainage into repeating diagonal
                // sweeps (the geometric plains artifact).
                uint32_t tieHash = static_cast<uint32_t>(neighbor);
                tieHash ^= tieHash >> 16; tieHash *= 0x7feb352du;
                tieHash ^= tieHash >> 15; tieHash *= 0x846ca68bu;
                tieHash ^= tieHash >> 16;
                const float tie = static_cast<float>(tieHash & 0xffffu) /
                    65535.0f * epsilon * 0.125f;
                const float requiredLevel = filled[static_cast<size_t>(index)] + epsilon + tie;
                const float ownLevel = filled[static_cast<size_t>(neighbor)];
                bool breached = false;
                if (allowBreach && breachBudget > 0.0f && requiredLevel - ownLevel > pitThreshold) {
                    // Cost the cut first, mutate nothing. The walk climbs the
                    // drainage tree toward the outlet and stops as soon as the
                    // path already descends steeply enough to carry the water,
                    // so a sill one cell wide costs one cell of digging.
                    double cost = 0.0;
                    bool affordable = true;
                    int steps = 0;
                    for (int a = index; a >= 0; a = parent[static_cast<size_t>(a)]) {
                        if (++steps > kBreachWalkLimit) { affordable = false; break; }
                        const float target = ownLevel - epsilon * static_cast<float>(steps);
                        if (filled[static_cast<size_t>(a)] <= target) break;
                        // Depth is judged against the ORIGINAL surface, never
                        // against the running value: otherwise successive
                        // breaches through one sill deepen without limit and
                        // each individual cut still looks within budget.
                        if (originalHeight[static_cast<size_t>(a)] - target > breachDepthLimit) {
                            affordable = false;
                            break;
                        }
                        cost += static_cast<double>(filled[static_cast<size_t>(a)] - target) *
                                heightScaleMeters * catchmentCellArea;
                        if (cost > breachBudget) { affordable = false; break; }
                    }
                    if (affordable) {
                        steps = 0;
                        for (int a = index; a >= 0; a = parent[static_cast<size_t>(a)]) {
                            // The measuring pass already rejected anything that
                            // reaches the cap, so this can only end by descent.
                            if (++steps > kBreachWalkLimit) break;
                            const float target = ownLevel - epsilon * static_cast<float>(steps);
                            if (filled[static_cast<size_t>(a)] <= target) break;
                            breachVolumeCubicMeters +=
                                static_cast<double>(filled[static_cast<size_t>(a)] - target) *
                                heightScaleMeters * catchmentCellArea;
                            // Lowering an already-popped ancestor is safe: a
                            // side branch draining into it was at least one
                            // epsilon above it and stays above it, and the run
                            // written here descends by construction.
                            filled[static_cast<size_t>(a)] = target;
                            // The cut must land on the PREPROCESSED SURFACE,
                            // not only on this pass's working value. Pass 2
                            // re-floods `breachedHeight`; anything written only
                            // to `filled` here would vanish with it.
                            breachedHeight[static_cast<size_t>(a)] =
                                (std::min)(breachedHeight[static_cast<size_t>(a)], target);
                        }
                        ++breachCount;
                        breached = true;
                    }
                }
                if (!breached) {
                    if (requiredLevel - ownLevel > pitThreshold) ++filledPitCount;
                    filled[static_cast<size_t>(neighbor)] = (std::max)(ownLevel, requiredLevel);
                }
                frontier.push({filled[static_cast<size_t>(neighbor)], neighbor});
                }
            }
            return true;
        };

        // Pass 1 decides and cuts; its `filled` is thrown away. Pass 2 floods
        // the cut surface with breaching OFF, so nothing moves under a basin
        // after that basin's level has been set.
        if (!runFlood(true)) return NodeSystem::PinValue{};
        // Capture before pass 2 resets them. The meaningful pair is BREACHED
        // from the deciding pass and FILLED from the final one - reading both
        // off the same pass would report zero breaches every time.
        const int breachedPits = breachCount;
        const double breachedVolume = breachVolumeCubicMeters;
        if (breachedPits > 0 && !runFlood(false)) return NodeSystem::PinValue{};

        // The split between these two numbers is the only thing that says which
        // landscape the river network was extracted from. All-filled means the
        // old fictitious surface is back and the mesh will float again;
        // all-breached on terrain that visibly has lakes means the budget is so
        // large that real basins are being drained. Neither reads as an error.
        lastBreachedPits = breachedPits;
        lastFilledPits = filledPitCount;
        lastBreachVolumeCubicMeters = static_cast<float>(breachedVolume);
        SCENE_LOG_INFO("[Watershed] pits breached=" + std::to_string(breachedPits) +
                       " filled=" + std::to_string(filledPitCount) +
                       " breach volume=" + std::to_string(breachedVolume) + " m3");

        // ---- Flat resolution (Garbrecht & Martz) ----
        // The epsilon fill turns plains and filled depressions into almost
        // perfect ramps. Steepest descent over such a ramp sends every cell the
        // same way (parallel "power line" channels that never merge), while
        // perturbing a copy of the surface instead created dither pits that cut
        // rivers mid-plain and one forced merge at each flat's exit. So flats
        // are routed in DIRECTION space: a global BFS gives every flat cell its
        // exit distance, and each cell drains to a neighbor with a STRICTLY
        // smaller exit distance — provably acyclic and sink-free, so a river
        // entering a plain or a lake surface always reaches the far outlet.
        // Which qualifying neighbor is taken is steered by a centering +
        // rotated-dither potential, giving gradual confluences and gentle
        // meanders instead of ruler lines. The published Conditioned Height is
        // never modified here.
        {
            // `drop` below is a NORMALIZED height difference per cell index -
            // it carries neither cellSize nor heightScale. Comparing it against
            // a bare multiple of epsilon (what this used to do) made the flat
            // threshold an accidental function of scale_y and mesh resolution:
            // doubling the field resolution halved the drop per cell while the
            // limit stood still, so refining the terrain classified MORE of it
            // as flat. Convert the authored physical slope into the same units
            // instead. The epsilon floor is not a fudge: a descent smaller than
            // the flood's own ladder is not a measurement of the terrain.
            const float cellRun = 0.5f * (cellSizeX + cellSizeZ);
            const float flatDropLimit = (std::max)(
                flatSlopePercent * 0.01f * cellRun / heightScaleMeters, epsilon * 1.5f);
            std::vector<uint8_t> flatCell(static_cast<size_t>(count), 0u);
            for (int index = 0; index < count; ++index) {
                const int cx = index % w;
                const int cy = index / w;
                float bestDrop = 0.0f;
                int bestNeighbor = -1;
                for (int direction = 0; direction < 8; ++direction) {
                    const int nx = cx + kHydrologyDx[direction];
                    const int ny = cy + kHydrologyDy[direction];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    const int neighbor = ny * w + nx;
                    const float dist = (kHydrologyDx[direction] != 0 && kHydrologyDy[direction] != 0)
                        ? 1.41421356f : 1.0f;
                    const float drop = (filled[static_cast<size_t>(index)] -
                                        filled[static_cast<size_t>(neighbor)]) / dist;
                    if (drop > bestDrop) { bestDrop = drop; bestNeighbor = neighbor; }
                }
                if (bestDrop >= flatDropLimit) {
                    // Confident descent: take the steepest edge directly.
                    // Boundary cells seeded as flood outlets stay roots.
                    if (parent[static_cast<size_t>(index)] >= 0) {
                        parent[static_cast<size_t>(index)] = bestNeighbor;
                    }
                } else {
                    flatCell[static_cast<size_t>(index)] = 1u;
                }
                if ((index & 0x3fff) == 0 && ctx.isCancelled()) return NodeSystem::PinValue{};
            }

            std::vector<int> towardLower(static_cast<size_t>(count), -1);
            std::vector<int> awayHigher(static_cast<size_t>(count), -1);
            std::deque<int> bfsQueue;
            const auto runFlatBfs = [&](std::vector<int>& distance) {
                while (!bfsQueue.empty()) {
                    const int index = bfsQueue.front();
                    bfsQueue.pop_front();
                    const int cx = index % w;
                    const int cy = index / w;
                    for (int direction = 0; direction < 8; ++direction) {
                        const int nx = cx + kHydrologyDx[direction];
                        const int ny = cy + kHydrologyDy[direction];
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                        const int neighbor = ny * w + nx;
                        if (!flatCell[static_cast<size_t>(neighbor)] ||
                            distance[static_cast<size_t>(neighbor)] >= 0) continue;
                        distance[static_cast<size_t>(neighbor)] =
                            distance[static_cast<size_t>(index)] + 1;
                        bfsQueue.push_back(neighbor);
                    }
                }
            };
            for (int index = 0; index < count; ++index) {
                if (!flatCell[static_cast<size_t>(index)]) continue;
                const int cx = index % w;
                const int cy = index / w;
                // A flat cell on the map boundary is itself an outlet (the
                // flood seeded it as a root), so it anchors the exit-distance
                // field exactly like a lower non-flat neighbor would.
                bool nearLowerExit = parent[static_cast<size_t>(index)] < 0;
                bool nearHigherGround = false;
                for (int direction = 0; direction < 8; ++direction) {
                    const int nx = cx + kHydrologyDx[direction];
                    const int ny = cy + kHydrologyDy[direction];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    const int neighbor = ny * w + nx;
                    if (flatCell[static_cast<size_t>(neighbor)]) continue;
                    if (filled[static_cast<size_t>(neighbor)] <
                        filled[static_cast<size_t>(index)]) nearLowerExit = true;
                    else nearHigherGround = true;
                }
                if (nearLowerExit) {
                    towardLower[static_cast<size_t>(index)] = 0;
                    bfsQueue.push_back(index);
                }
                if (nearHigherGround) awayHigher[static_cast<size_t>(index)] = 0;
            }
            runFlatBfs(towardLower);
            for (int index = 0; index < count; ++index) {
                if (awayHigher[static_cast<size_t>(index)] == 0) bfsQueue.push_back(index);
            }
            runFlatBfs(awayHigher);

            int maxAway = 0;
            for (int index = 0; index < count; ++index) {
                maxAway = (std::max)(maxAway, awayHigher[static_cast<size_t>(index)]);
            }
            const auto flatDitherHash = [](int hx, int hy) {
                uint32_t v = static_cast<uint32_t>(hx) * 0x9E3779B9u ^
                             static_cast<uint32_t>(hy) * 0x85EBCA6Bu;
                v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16;
                return static_cast<float>(v & 0xffffu) / 65535.0f;
            };
            const auto flatDither = [&](float px, float py) {
                // Rotated ~23 degrees so the noise lattice never aligns with the
                // grid axes (same lesson as the fluvial meander noise).
                const float qx = (px * 0.92106f - py * 0.38942f) * (1.0f / 17.0f);
                const float qy = (px * 0.38942f + py * 0.92106f) * (1.0f / 17.0f);
                const int ix = static_cast<int>(std::floor(qx));
                const int iy = static_cast<int>(std::floor(qy));
                const float tx = qx - static_cast<float>(ix);
                const float ty = qy - static_cast<float>(iy);
                const float sx = tx * tx * (3.0f - 2.0f * tx);
                const float sy = ty * ty * (3.0f - 2.0f * ty);
                const float a = flatDitherHash(ix, iy) * (1.0f - sx) + flatDitherHash(ix + 1, iy) * sx;
                const float b = flatDitherHash(ix, iy + 1) * (1.0f - sx) + flatDitherHash(ix + 1, iy + 1) * sx;
                return a * (1.0f - sy) + b * sy;
            };
            for (int index = 0; index < count; ++index) {
                if (!flatCell[static_cast<size_t>(index)]) continue;
                if (parent[static_cast<size_t>(index)] < 0) continue; // boundary outlet stays a root
                const int cx = index % w;
                const int cy = index / w;
                const int exitDistance = towardLower[static_cast<size_t>(index)];
                if (exitDistance == 0) {
                    // Exit cell: hand the water to the lowest strictly lower
                    // non-flat neighbor.
                    int best = -1;
                    float bestFill = filled[static_cast<size_t>(index)];
                    for (int direction = 0; direction < 8; ++direction) {
                        const int nx = cx + kHydrologyDx[direction];
                        const int ny = cy + kHydrologyDy[direction];
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                        const int neighbor = ny * w + nx;
                        if (flatCell[static_cast<size_t>(neighbor)]) continue;
                        if (filled[static_cast<size_t>(neighbor)] < bestFill) {
                            bestFill = filled[static_cast<size_t>(neighbor)];
                            best = neighbor;
                        }
                    }
                    if (best >= 0) parent[static_cast<size_t>(index)] = best;
                } else if (exitDistance > 0) {
                    // Interior flat cell: the parent MUST strictly reduce the
                    // exit distance (this alone guarantees an acyclic, sink-free
                    // flat forest that always reaches an exit). Among the
                    // qualifying neighbors, the centering + dither potential
                    // picks WHICH one, so tributaries converge gradually toward
                    // a meandering centerline instead of running parallel and
                    // colliding at a single forced point.
                    int best = -1;
                    float bestPotential = (std::numeric_limits<float>::max)();
                    for (int direction = 0; direction < 8; ++direction) {
                        const int nx = cx + kHydrologyDx[direction];
                        const int ny = cy + kHydrologyDy[direction];
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                        const int neighbor = ny * w + nx;
                        if (!flatCell[static_cast<size_t>(neighbor)]) continue;
                        const int neighborDistance = towardLower[static_cast<size_t>(neighbor)];
                        if (neighborDistance < 0 || neighborDistance >= exitDistance) continue;
                        const float centering = awayHigher[static_cast<size_t>(neighbor)] >= 0
                            ? static_cast<float>(maxAway - awayHigher[static_cast<size_t>(neighbor)])
                            : 0.0f;
                        const float potential = centering * 0.7f +
                            flatDither(static_cast<float>(nx), static_cast<float>(ny)) * 2.0f;
                        if (potential < bestPotential) { bestPotential = potential; best = neighbor; }
                    }
                    if (best >= 0) parent[static_cast<size_t>(index)] = best;
                }
                // exitDistance < 0: an enclosed flat with no exit at all, which
                // a completed priority flood should not produce. Keep the flood
                // parent; the topological validation below cuts any residue.
                if ((index & 0x3fff) == 0 && ctx.isCancelled()) return NodeSystem::PinValue{};
            }
        }

        // Topological order via indegree peeling (children pop before their
        // parent). This is both the deterministic processing order for the
        // accumulation below and the final safety net: any cell left unordered
        // would sit on a residual parent cycle and is cut into a root, so every
        // downstream consumer sees a guaranteed forest.
        std::vector<int> pendingChildren(static_cast<size_t>(count), 0);
        for (int index = 0; index < count; ++index) {
            const int downstream = parent[static_cast<size_t>(index)];
            if (downstream >= 0) ++pendingChildren[static_cast<size_t>(downstream)];
        }
        std::vector<int> topoOrder;
        topoOrder.reserve(static_cast<size_t>(count));
        for (int index = 0; index < count; ++index) {
            if (pendingChildren[static_cast<size_t>(index)] == 0) topoOrder.push_back(index);
        }
        for (size_t head = 0; head < topoOrder.size(); ++head) {
            const int downstream = parent[static_cast<size_t>(topoOrder[head])];
            if (downstream >= 0 && --pendingChildren[static_cast<size_t>(downstream)] == 0) {
                topoOrder.push_back(downstream);
            }
        }
        if (static_cast<int>(topoOrder.size()) < count) {
            // Not cosmetic: every cut cell ends a river in the middle of the land.
            SCENE_LOG_WARN("[Watershed] " + std::to_string(count - static_cast<int>(topoOrder.size())) +
                           " cells sat on drainage loops and were cut; rivers will break there. "
                           "Lower Flat Epsilon (ground gentler than it is routed as flat).");
            std::vector<uint8_t> ordered(static_cast<size_t>(count), 0u);
            for (int index : topoOrder) ordered[static_cast<size_t>(index)] = 1u;
            for (int index = 0; index < count; ++index) {
                if (!ordered[static_cast<size_t>(index)]) {
                    parent[static_cast<size_t>(index)] = -1;
                    topoOrder.push_back(index);
                }
            }
        }

        // Per-cell rain: uniform by default; the optional Precipitation input
        // scales it (snow melt / climate masks), so snow-fed catchments carry
        // visibly more water than rain-shadowed ones.
        std::vector<float> accumulation(static_cast<size_t>(count));
        std::vector<float> runoffVolume(static_cast<size_t>(count), 0.0f);
        const float baseRain = (std::max)(rainfall, 0.001f);
        for (int index = 0; index < count; ++index) {
            const float weight = precipitation.isValid()
                ? clampValue((*precipitation.data)[static_cast<size_t>(index)], 0.0f, 4.0f)
                : 1.0f;
            accumulation[static_cast<size_t>(index)] = baseRain * (std::max)(weight, 0.001f);
            if (waterInputDepth.isValid()) {
                runoffVolume[static_cast<size_t>(index)] = (std::max)(
                    (*waterInputDepth.data)[static_cast<size_t>(index)], 0.0f) * catchmentCellArea;
            }
        }
        for (int index : topoOrder) {
            const int downstream = parent[static_cast<size_t>(index)];
            if (downstream >= 0) {
                accumulation[static_cast<size_t>(downstream)] += accumulation[static_cast<size_t>(index)];
                runoffVolume[static_cast<size_t>(downstream)] += runoffVolume[static_cast<size_t>(index)];
            }
        }
        ctx.reportNodeProgress(0.78f);
        const float maximumAccumulation = *(std::max_element)(accumulation.begin(), accumulation.end());

        // Reverse topological order visits every parent before its children,
        // so the root lookup below is always resolved.
        std::vector<int> basinRoot(static_cast<size_t>(count), -1);
        for (auto it = topoOrder.rbegin(); it != topoOrder.rend(); ++it) {
            const int index = *it;
            const int downstream = parent[static_cast<size_t>(index)];
            basinRoot[static_cast<size_t>(index)] = downstream < 0
                ? index : basinRoot[static_cast<size_t>(downstream)];
        }

        for (int index = 0; index < count; ++index) {
            // Linear contributing-area fraction is the stable contract consumed
            // by River Network thresholds. UI preview may apply its own display
            // curve without changing the hydrology meaning of this field.
            (*result[1].data)[static_cast<size_t>(index)] = maximumAccumulation > 0.0f
                ? accumulation[static_cast<size_t>(index)] / maximumAccumulation : 0.0f;
            const int downstream = parent[static_cast<size_t>(index)];
            if (downstream >= 0) {
                const int dx = downstream % w - index % w;
                const int dy = downstream / w - index / w;
                for (int direction = 0; direction < 8; ++direction) {
                    if (kHydrologyDx[direction] == dx && kHydrologyDy[direction] == dy) {
                        (*result[2].data)[static_cast<size_t>(index)] =
                            static_cast<float>(direction + 1) / 9.0f;
                        break;
                    }
                }
            }
            const uint32_t root = static_cast<uint32_t>((std::max)(basinRoot[static_cast<size_t>(index)], 0));
            const uint32_t hash = root * 747796405u + 2891336453u;
            (*result[3].data)[static_cast<size_t>(index)] =
                static_cast<float>((hash >> 8u) & 0xffffu) / 65535.0f;
            (*result[4].data)[static_cast<size_t>(index)] =
                accumulation[static_cast<size_t>(index)] / rainfallPerCell * catchmentCellArea;
            (*result[5].data)[static_cast<size_t>(index)] = runoffVolume[static_cast<size_t>(index)];
            if ((index & 0x7fff) == 0 && ctx.isCancelled()) return NodeSystem::PinValue{};
        }

        if (tctx && tctx->terrain && tctx->publishTerrainState) {
            tctx->terrain->flowMap = accumulation;
        }
        // Breach depth in metres: how much the conditioning CUT below the
        // input surface. Positive only where a sill was breached; a filled
        // basin leaves this at zero. Published so the carve can commit the cut
        // to the terrain - otherwise routing drains through a ridge that is
        // still standing and the extracted spline climbs it.
        {
            std::vector<float>& breachDepth = *result[6].data;
            // Measured against the PREPROCESSED surface, not the conditioned
            // one. After pass 2 the conditioned surface is filled again inside
            // every basin that stayed a lake, so differencing it would report
            // zero exactly where a breach fed a lake.
            for (int index = 0; index < count; ++index) {
                breachDepth[static_cast<size_t>(index)] = (std::max)(
                    (originalHeight[static_cast<size_t>(index)] -
                     breachedHeight[static_cast<size_t>(index)]) * heightScaleMeters, 0.0f);
            }
        }
        for (int i = 0; i < 7; ++i) ctx.setCachedValue(id, i, result[static_cast<size_t>(i)]);
        ctx.reportNodeProgress(1.0f);
        return (outputIndex >= 0 && outputIndex < 7)
            ? NodeSystem::PinValue{result[static_cast<size_t>(outputIndex)]}
            : NodeSystem::PinValue{};
    }

    void WatershedAnalysisNode::drawContent() {
        bool edited = false;
        edited |= ImGui::SliderFloat("Rainfall", &rainfall, 0.01f, 10.0f, "%.2f");
        edited |= ImGui::SliderFloat("Flat Slope", &flatSlopePercent, 0.0f, 5.0f, "%.3f %%",
                                     ImGuiSliderFlags_Logarithmic);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Below this slope a cell is routed as a flat.\n"
                              "A natural valley floor runs 0.05-0.5 %%, so anything\n"
                              "at or above that swallows real river reaches.\n"
                              "Resolution independent - unlike the old epsilon rule.");
        edited |= ImGui::DragFloat("Breach Budget", &breachBudgetCubicMeters, 100.0f,
                                   0.0f, 1.0e9f, "%.0f m3");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("A pit whose outlet costs less than this to cut is\n"
                              "BREACHED instead of filled, so the routed path stays\n"
                              "inside terrain that exists. 0 = fill only (old behaviour).\n"
                              "Too large and real lake basins drain away.");
        edited |= ImGui::DragFloat("Breach Max Depth", &breachMaximumDepthMeters, 0.5f,
                                   0.0f, 500.0f, "%.1f m");
        edited |= ImGui::DragFloat("Breach Max Length", &breachMaximumLengthMeters, 5.0f,
                                   0.0f, 100000.0f, "%.0f m");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("A sill notch is tens of metres. The volume budget\n"
                              "alone cannot bound this: halving the cell size\n"
                              "quarters the cost of every cell of trench, so the\n"
                              "same budget buys a canal ruled across the valley.");
        edited |= ImGui::SliderFloat("Flat Epsilon", &flatEpsilon, 0.0000001f, 0.001f, "%.7f",
                                     ImGuiSliderFlags_Logarithmic);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Numerical ladder of the flood only - NOT a slope\n"
                              "threshold. Must stay above float resolution\n"
                              "(~6e-8 near h=0.5) or flats develop parallel\n"
                              "'power line' channels.");
        ImGui::TextDisabled("Hybrid breach-fill + flat-routed D8");
        ImGui::TextDisabled("Precipitation input scales rain/cell (snow melt)");
        ImGui::Text("Last solve: %d breached, %d filled", lastBreachedPits, lastFilledPits);
        if (lastBreachedPits == 0 && lastFilledPits > 0)
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.25f, 1.0f),
                               "All pits filled - rivers may float / cross hills");
        if (edited) dirty = true;
    }

    NodeSystem::PinValue LakeBasinNode::compute(
        int outputIndex, NodeSystem::EvaluationContext& ctx) {
        pendingWaterBodies.clear();
        pendingLakeMask = {};
        const auto original = getHeightInput(0, ctx);
        const auto filled = getHeightInput(1, ctx);
        const auto direction = getHeightInput(2, ctx);
        const auto runoffVolume = getHeightInput(3, ctx);
        auto* tctx = getTerrainContext(ctx);
        if (!original.isValid() || !filled.isValid() || !tctx || !tctx->terrain ||
            original.width != filled.width || original.height != filled.height ||
            (direction.isValid() && (direction.width != original.width || direction.height != original.height)) ||
            (runoffVolume.isValid() &&
             (runoffVolume.width != original.width || runoffVolume.height != original.height))) {
            ctx.addError(id, "Lake Basin requires matching original and filled height inputs");
            return NodeSystem::PinValue{};
        }

        const int w = original.width;
        const int h = original.height;
        const int count = w * h;
        const float scaleY = (std::max)(tctx->terrain->heightmap.scale_y, 1e-6f);
        const float cellSizeX = tctx->terrain->heightmap.scale_xz /
            static_cast<float>((std::max)(w - 1, 1));
        const float cellSizeZ = tctx->terrain->heightmap.scale_xz /
            static_cast<float>((std::max)(h - 1, 1));
        const float cellArea = cellSizeX * cellSizeZ;
        const float minimumDepth = minimumDepthMeters / scaleY;

        std::array<NodeSystem::Image2DData, 6> result = {
            createMaskOutput(w, h), createHeightOutput(w, h), createHeightOutput(w, h),
            createMaskOutput(w, h), createMaskOutput(w, h), createMaskOutput(w, h)
        };
        result[5].semantic = NodeSystem::ImageSemantic::Categorical;
        result[5].unit = NodeSystem::ImageUnit::Identifier;
        std::vector<uint8_t> candidate(static_cast<size_t>(count), 0u);
        for (int index = 0; index < count; ++index) {
            const float depth = (*filled.data)[static_cast<size_t>(index)] -
                (*original.data)[static_cast<size_t>(index)];
            candidate[static_cast<size_t>(index)] = depth >= minimumDepth ? 1u : 0u;
        }

        struct BasinComponent {
            std::vector<int> cells;
            int spillIndex = -1;
            int outletIndex = -1;
            float surfaceLevel = 0.0f;
            bool closed = true;
        };
        std::vector<BasinComponent> components;
        std::vector<uint8_t> visited(static_cast<size_t>(count), 0u);
        std::vector<int> queue;
        for (int seed = 0; seed < count; ++seed) {
            if (!candidate[static_cast<size_t>(seed)] || visited[static_cast<size_t>(seed)]) continue;
            BasinComponent component;
            queue.clear();
            queue.push_back(seed);
            visited[static_cast<size_t>(seed)] = 1u;
            for (size_t head = 0; head < queue.size(); ++head) {
                const int index = queue[head];
                component.cells.push_back(index);
                const int x = index % w;
                const int y = index / w;
                constexpr int cardinalDirections[4] = {1, 3, 4, 6};
                for (int cardinalIndex = 0; cardinalIndex < 4; ++cardinalIndex) {
                    const int d = cardinalDirections[cardinalIndex];
                    const int nx = x + kHydrologyDx[d];
                    const int ny = y + kHydrologyDy[d];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    const int neighbor = ny * w + nx;
                    if (candidate[static_cast<size_t>(neighbor)] && !visited[static_cast<size_t>(neighbor)]) {
                        visited[static_cast<size_t>(neighbor)] = 1u;
                        queue.push_back(neighbor);
                    }
                }
            }
            components.push_back(std::move(component));
            if ((seed & 0x3fff) == 0 && ctx.isCancelled()) return NodeSystem::PinValue{};
        }

        // Label first, then find the D8 edge where each depression releases
        // into the downstream drainage network. The lowest such edge is the
        // stable spill level; without a direction input the lowest perimeter
        // cell remains a useful closed-basin fallback.
        std::vector<int> componentLabel(static_cast<size_t>(count), -1);
        for (int componentIndex = 0; componentIndex < static_cast<int>(components.size()); ++componentIndex) {
            for (int index : components[static_cast<size_t>(componentIndex)].cells) {
                componentLabel[static_cast<size_t>(index)] = componentIndex;
            }
        }
        for (int componentIndex = 0; componentIndex < static_cast<int>(components.size()); ++componentIndex) {
            BasinComponent& component = components[static_cast<size_t>(componentIndex)];
            float bestLevel = (std::numeric_limits<float>::max)();
            for (int index : component.cells) {
                const int x = index % w;
                const int y = index / w;
                int outlet = -1;
                if (direction.isValid()) {
                    const int d = decodeFlowDirection(direction, static_cast<size_t>(index));
                    if (d >= 0) {
                        const int nx = x + kHydrologyDx[d];
                        const int ny = y + kHydrologyDy[d];
                        if (nx >= 0 && nx < w && ny >= 0 && ny < h) outlet = ny * w + nx;
                    }
                }
                const bool drainsOutside = outlet >= 0 &&
                    componentLabel[static_cast<size_t>(outlet)] != componentIndex;
                bool perimeter = drainsOutside;
                if (!direction.isValid()) {
                    for (int d = 0; d < 8 && !perimeter; ++d) {
                        const int nx = x + kHydrologyDx[d];
                        const int ny = y + kHydrologyDy[d];
                        perimeter = nx < 0 || nx >= w || ny < 0 || ny >= h ||
                            componentLabel[static_cast<size_t>(ny * w + nx)] != componentIndex;
                    }
                }
                if (perimeter && (*filled.data)[static_cast<size_t>(index)] < bestLevel) {
                    bestLevel = (*filled.data)[static_cast<size_t>(index)];
                    component.spillIndex = index;
                    component.outletIndex = drainsOutside ? outlet : -1;
                    component.closed = !drainsOutside;
                }
            }
            if (component.spillIndex < 0 && !component.cells.empty()) {
                component.spillIndex = *std::min_element(component.cells.begin(), component.cells.end(),
                    [&](int a, int b) { return (*filled.data)[static_cast<size_t>(a)] <
                        (*filled.data)[static_cast<size_t>(b)]; });
                bestLevel = (*filled.data)[static_cast<size_t>(component.spillIndex)];
            }
            component.surfaceLevel = bestLevel;
        }

        std::sort(components.begin(), components.end(), [](const BasinComponent& a, const BasinComponent& b) {
            return a.cells.size() > b.cells.size();
        });
        int acceptedCount = 0;
        for (BasinComponent& component : components) {
            if (acceptedCount >= maximumLakes) break;
            if (component.closed && !includeClosedBasins) continue;

            // A connected physical runoff field turns the geometric basin
            // capacity into a water-budgeted lake. Legacy/disconnected graphs
            // retain the historical spill-level fill exactly.
            if (runoffVolume.isValid() && !component.cells.empty()) {
                float availableVolume = 0.0f;
                if (component.outletIndex >= 0) {
                    availableVolume = (*runoffVolume.data)[static_cast<size_t>(component.outletIndex)];
                }
                if (availableVolume <= 0.0f && component.spillIndex >= 0) {
                    availableVolume = (*runoffVolume.data)[static_cast<size_t>(component.spillIndex)];
                }
                if (availableVolume <= 0.0f) {
                    for (int index : component.cells) {
                        availableVolume = (std::max)(availableVolume,
                            (*runoffVolume.data)[static_cast<size_t>(index)]);
                    }
                }
                availableVolume = (std::max)(availableVolume, 0.0f);

                float minimumGround = component.surfaceLevel;
                for (int index : component.cells) {
                    minimumGround = (std::min)(minimumGround,
                        (*original.data)[static_cast<size_t>(index)]);
                }
                const auto storageAtLevel = [&](float level) {
                    double storage = 0.0;
                    for (int index : component.cells) {
                        const float depth = (std::max)(level -
                            (*original.data)[static_cast<size_t>(index)], 0.0f) * scaleY;
                        storage += static_cast<double>(depth) * cellArea;
                    }
                    return static_cast<float>(storage);
                };
                const float spillCapacity = storageAtLevel(component.surfaceLevel);
                if (availableVolume < spillCapacity) {
                    float low = minimumGround;
                    float high = component.surfaceLevel;
                    for (int iteration = 0; iteration < 24; ++iteration) {
                        const float middle = 0.5f * (low + high);
                        if (storageAtLevel(middle) < availableVolume) low = middle;
                        else high = middle;
                    }
                    component.surfaceLevel = 0.5f * (low + high);
                }
            }

            std::vector<int> wetCells;
            wetCells.reserve(component.cells.size());
            for (int index : component.cells) {
                if ((*original.data)[static_cast<size_t>(index)] < component.surfaceLevel) wetCells.push_back(index);
            }
            if (static_cast<float>(wetCells.size()) * cellArea < minimumAreaSquareMeters) continue;

            WaterBodyData body;
            body.sourceNodeId = static_cast<int>(id);
            body.terrainId = tctx->terrain->id;
            body.type = WaterBodyType::Lake;
            body.cellCount = static_cast<int>(wetCells.size());
            body.surfaceElevation = component.surfaceLevel * scaleY;
            body.area = static_cast<float>(wetCells.size()) * cellArea;
            body.closedBasin = component.closed;
            body.spillGridX = component.spillIndex >= 0 ? component.spillIndex % w : -1;
            body.spillGridY = component.spillIndex >= 0 ? component.spillIndex / w : -1;
            body.outletGridX = component.outletIndex >= 0 ? component.outletIndex % w : -1;
            body.outletGridY = component.outletIndex >= 0 ? component.outletIndex / w : -1;
            body.spillPoint = Vec3(body.spillGridX * cellSizeX, body.surfaceElevation,
                                   body.spillGridY * cellSizeZ);
            body.boundsMin = Vec3((std::numeric_limits<float>::max)(), body.surfaceElevation,
                                  (std::numeric_limits<float>::max)());
            body.boundsMax = Vec3((std::numeric_limits<float>::lowest)(), body.surfaceElevation,
                                  (std::numeric_limits<float>::lowest)());
            Vec3 centroidSum(0.0f);
            for (int index : wetCells) {
                const int x = index % w;
                const int y = index / w;
                const float depthNormalized = (std::max)(component.surfaceLevel -
                    (*original.data)[static_cast<size_t>(index)], 0.0f);
                const float depthMeters = depthNormalized * scaleY;
                const float px = x * cellSizeX;
                const float pz = y * cellSizeZ;
                body.maximumDepth = (std::max)(body.maximumDepth, depthMeters);
                body.volume += depthMeters * cellArea;
                centroidSum = centroidSum + Vec3(px, body.surfaceElevation, pz);
                body.boundsMin.x = (std::min)(body.boundsMin.x, px);
                body.boundsMin.z = (std::min)(body.boundsMin.z, pz);
                body.boundsMax.x = (std::max)(body.boundsMax.x, px);
                body.boundsMax.z = (std::max)(body.boundsMax.z, pz);
                (*result[0].data)[static_cast<size_t>(index)] = 1.0f;
                (*result[1].data)[static_cast<size_t>(index)] = depthNormalized;
                (*result[2].data)[static_cast<size_t>(index)] = component.surfaceLevel;
            }
            body.centroid = centroidSum * (1.0f / static_cast<float>((std::max)(body.cellCount, 1)));
            const uint64_t identitySeed = (static_cast<uint64_t>(static_cast<uint32_t>(id)) << 32u) ^
                static_cast<uint64_t>(static_cast<uint32_t>((std::max)(component.spillIndex, 0)));
            body.id = identitySeed * 11400714819323198485ull;
            body.name = "Lake_" + std::to_string(body.id);

            const float encodedId = static_cast<float>(acceptedCount + 1) /
                static_cast<float>((std::max)(maximumLakes + 1, 2));
            body.fieldValue = encodedId;
            for (int index : wetCells) {
                (*result[5].data)[static_cast<size_t>(index)] = encodedId;
                const int x = index % w;
                const int y = index / w;
                bool shoreline = false;
                for (int d = 0; d < 8 && !shoreline; ++d) {
                    const int nx = x + kHydrologyDx[d];
                    const int ny = y + kHydrologyDy[d];
                    shoreline = nx < 0 || nx >= w || ny < 0 || ny >= h ||
                        (*result[0].data)[static_cast<size_t>(ny * w + nx)] < 0.5f;
                }
                if (shoreline) (*result[3].data)[static_cast<size_t>(index)] = 1.0f;
            }
            if (component.spillIndex >= 0) {
                (*result[4].data)[static_cast<size_t>(component.spillIndex)] = 1.0f;
            }
            pendingWaterBodies.push_back(std::move(body));
            ++acceptedCount;
        }

        for (int i = 0; i < 6; ++i) ctx.setCachedValue(id, i, result[static_cast<size_t>(i)]);
        pendingLakeMask = result[0];
        ctx.reportNodeProgress(1.0f);
        return (outputIndex >= 0 && outputIndex < 6)
            ? NodeSystem::PinValue{result[static_cast<size_t>(outputIndex)]}
            : NodeSystem::PinValue{};
    }

    void LakeBasinNode::publishWaterBodies(TerrainObject* terrain) const {
        if (!terrain) return;
        terrain->waterBodies.erase(
            std::remove_if(terrain->waterBodies.begin(), terrain->waterBodies.end(),
                [&](const WaterBodyData& body) { return body.sourceNodeId == static_cast<int>(id); }),
            terrain->waterBodies.end());
        terrain->waterBodies.insert(terrain->waterBodies.end(),
                                    pendingWaterBodies.begin(), pendingWaterBodies.end());
        // Reserved internal contract: every visible river sink may consume the
        // accepted lake footprint even when its optional Lake Mask pin is not
        // connected. Terrain Fields Output uses human-facing names, so the
        // double-underscore namespace cannot collide with authored fields.
        if (pendingLakeMask.isValid() && pendingLakeMask.data &&
            pendingLakeMask.width == terrain->heightmap.width &&
            pendingLakeMask.height == terrain->heightmap.height) {
            auto& published = terrain->analysisFields["__HydrologyLakeMask"];
            if (!published || published->size() != pendingLakeMask.data->size()) {
                published = std::make_shared<std::vector<float>>(*pendingLakeMask.data);
            } else {
                for (size_t index = 0; index < published->size(); ++index) {
                    (*published)[index] = (std::max)(
                        (*published)[index], (*pendingLakeMask.data)[index]);
                }
            }
        }
    }

    void LakeBasinNode::drawContent() {
        bool edited = false;
        edited |= ImGui::SliderFloat("Min Depth", &minimumDepthMeters, 0.01f, 10.0f, "%.2f m",
                                     ImGuiSliderFlags_Logarithmic);
        edited |= ImGui::SliderFloat("Min Area", &minimumAreaSquareMeters, 0.1f, 100000.0f, "%.1f m2",
                                     ImGuiSliderFlags_Logarithmic);
        edited |= ImGui::SliderInt("Max Lakes", &maximumLakes, 1, 512);
        edited |= ImGui::Checkbox("Include Closed Basins", &includeClosedBasins);
        ImGui::TextDisabled("Detected lakes: %d", static_cast<int>(pendingWaterBodies.size()));
        ImGui::TextDisabled("Level + storage + spill/outlet contract");
        if (edited) dirty = true;
    }

    namespace {
    // Water V4 bodies are named after the graph node that publishes them:
    // <AutoRiver|AutoLake>_T<terrain>_N<node>_<feature>.

    // Takes the published body out of the world so its geometry can be rebuilt.
    // Its material, waves and foam are the user's and stay. A river's name ends
    // in a river id that changes on every evaluation, hence the prefix match.
    bool takePublishedWaterBody(const std::string& name, bool allowSuffix, Water::WaterBody& out) {
        Water::WaterWorld& world = Water::WaterWorld::global();
        for (const Water::WaterBody& body : world.bodies()) {
            if (body.name != name && !(allowSuffix && body.name.rfind(name + "_", 0) == 0)) continue;
            out = body;
            (void)world.removeBody(out.id);
            return true;
        }
        return false;
    }

    template <typename Drop>
    void removeWaterBodiesIf(Drop&& drop) {
        Water::WaterWorld& world = Water::WaterWorld::global();
        std::vector<uint64_t> ids;
        for (const Water::WaterBody& body : world.bodies()) {
            if (drop(body)) ids.push_back(body.id);
        }
        for (uint64_t bodyId : ids) (void)world.removeBody(bodyId);
    }

    // Bodies of one publisher that its latest evaluation did not publish again.
    void removeStaleWaterBodies(const std::string& ownershipPrefix, const std::vector<uint64_t>& published) {
        removeWaterBodiesIf([&](const Water::WaterBody& body) {
            return body.name.rfind(ownershipPrefix, 0) == 0 &&
                std::find(published.begin(), published.end(), body.id) == published.end();
        });
    }

    // Bodies whose publishing node is not in the graph any more. Projects saved
    // while node ids still changed on load carry one such set per open.
    template <typename Node>
    void removeOrphanWaterBodies(const std::string& terrainPrefix, const std::vector<Node*>& publishers) {
        removeWaterBodiesIf([&](const Water::WaterBody& body) {
            if (body.name.rfind(terrainPrefix, 0) != 0) return false;
            const char* digits = body.name.c_str() + terrainPrefix.size();
            char* end = nullptr;
            const unsigned long nodeId = std::strtoul(digits, &end, 10);
            if (end == digits || *end != '_') return false;
            return std::none_of(publishers.begin(), publishers.end(),
                [nodeId](const Node* node) { return node->id == nodeId; });
        });
    }
    } // namespace

    NodeSystem::PinValue LakeSurfaceOutputNode::compute(
        int outputIndex, NodeSystem::EvaluationContext& ctx) {
        (void)outputIndex;
        for (int i = 0; i < 4; ++i) pendingFields[static_cast<size_t>(i)] = getHeightInput(i, ctx);
        const auto& mask = pendingFields[0];
        if (!mask.isValid()) {
            ctx.addError(id, "Lake Surface Output requires Lake Basin fields");
            return NodeSystem::PinValue{};
        }
        for (int i = 1; i < 4; ++i) {
            const auto& field = pendingFields[static_cast<size_t>(i)];
            if (!field.isValid() || field.width != mask.width || field.height != mask.height) {
                ctx.addError(id, "Lake Surface Output inputs must have matching resolutions");
                return NodeSystem::PinValue{};
            }
        }
        return NodeSystem::PinValue{};
    }

    bool LakeSurfaceOutputNode::applyGeneratedLakes(SceneData& scene, TerrainObject* terrain) {
        if (!terrain) return false;
        auto& waterManager = WaterManager::getInstance();
        const std::string ownershipPrefix =
            "AutoLake_T" + std::to_string(terrain->id) + "_N" + std::to_string(id) + "_";

        struct PreservedLake {
            std::string name;
            WaterWaveParams params;
            uint64_t featureId = 0;
            Vec3 anchor = Vec3(0.0f);
            float extent = 0.0f;
            bool hasIdentity = false;
            bool used = false;
        };
        std::vector<int> surfacesToRemove = generatedWaterSurfaceIds;
        std::vector<PreservedLake> preservedLakes;
        preservedLakes.reserve(authoredWaterProfiles.size() + generatedWaterSurfaceIds.size());
        for (const AuthoredWaterProfile& profile : authoredWaterProfiles) {
            PreservedLake preserved;
            preserved.name = profile.name;
            preserved.params = profile.params;
            preserved.featureId = profile.featureId;
            preserved.anchor = profile.anchor;
            preserved.extent = profile.extent;
            preserved.hasIdentity = profile.hasIdentity;
            preservedLakes.push_back(std::move(preserved));
        }
        for (const auto& surface : waterManager.getWaterSurfaces()) {
            const bool serializedOwner = std::find(generatedWaterSurfaceIds.begin(),
                generatedWaterSurfaceIds.end(), surface.id) != generatedWaterSurfaceIds.end();
            const bool matchingProducer = surface.has_generated_identity &&
                surface.generated_terrain_id == terrain->id &&
                surface.generated_node_id == id && surface.type == WaterSurface::Type::Lake;
            if (serializedOwner || matchingProducer || surface.name.rfind(ownershipPrefix, 0) == 0) {
                surfacesToRemove.push_back(surface.id);
                PreservedLake preserved;
                preserved.name = surface.name;
                preserved.params = surface.params;
                preserved.featureId = surface.generated_feature_id;
                preserved.anchor = surface.generated_anchor;
                preserved.extent = surface.generated_extent;
                preserved.hasIdentity = surface.has_generated_identity;

                // Projects saved before generated identity existed still have
                // their generated mesh. Its local bounds provide a reliable
                // one-time migration anchor when lake IDs/names have changed.
                if (!preserved.hasIdentity && surface.flatMesh && surface.flatMesh->geometry &&
                    surface.flatMesh->num_vertices() > 0) {
                    const Vec3* positions = surface.flatMesh->geometry->get_positions_orig();
                    if (positions) {
                        Vec3 boundsMin = positions[0];
                        Vec3 boundsMax = positions[0];
                        for (size_t vertex = 1; vertex < surface.flatMesh->num_vertices(); ++vertex) {
                            boundsMin.x = (std::min)(boundsMin.x, positions[vertex].x);
                            boundsMin.z = (std::min)(boundsMin.z, positions[vertex].z);
                            boundsMax.x = (std::max)(boundsMax.x, positions[vertex].x);
                            boundsMax.z = (std::max)(boundsMax.z, positions[vertex].z);
                        }
                        preserved.anchor = (boundsMin + boundsMax) * 0.5f;
                        preserved.extent = (std::max)(
                            (boundsMax.x - boundsMin.x) * (boundsMax.z - boundsMin.z), 1.0f);
                    }
                }
                auto existing = std::find_if(preservedLakes.begin(), preservedLakes.end(),
                    [&](const PreservedLake& candidate) {
                        return candidate.name == preserved.name ||
                            (preserved.hasIdentity && candidate.hasIdentity &&
                             candidate.featureId == preserved.featureId);
                    });
                if (existing != preservedLakes.end()) *existing = std::move(preserved);
                else preservedLakes.push_back(std::move(preserved));
            }
        }
        std::sort(surfacesToRemove.begin(), surfacesToRemove.end());
        surfacesToRemove.erase(std::unique(surfacesToRemove.begin(), surfacesToRemove.end()), surfacesToRemove.end());
        bool changed = false;
        for (int surfaceId : surfacesToRemove) {
            if (waterManager.getWaterSurface(surfaceId)) {
                waterManager.removeWaterSurface(scene, surfaceId);
                changed = true;
            }
        }
        generatedWaterSurfaceIds.clear();
        for (auto& body : terrain->waterBodies) {
            if ((sourceLakeNodeId < 0 || body.sourceNodeId == sourceLakeNodeId) &&
                body.type == WaterBodyType::Lake) body.waterSurfaceId = -1;
        }
        std::vector<uint64_t> publishedBodies;
        if (!generateWaterMeshes || !pendingFields[0].isValid() ||
            pendingFields[0].width < 2 || pendingFields[0].height < 2) {
            removeStaleWaterBodies(ownershipPrefix, publishedBodies);
            return changed;
        }

        const int w = pendingFields[0].width;
        const int h = pendingFields[0].height;
        const float cellSizeX = terrain->heightmap.scale_xz / static_cast<float>(w - 1);
        const float cellSizeZ = terrain->heightmap.scale_xz / static_cast<float>(h - 1);
        const float scaleY = (std::max)(terrain->heightmap.scale_y, 1e-6f);
        const auto& mask = *pendingFields[0].data;
        const auto& depth = *pendingFields[1].data;
        const auto& lakeIds = *pendingFields[3].data;

        using HalfPoint = std::pair<int, int>;
        const HalfPoint c0{0, 0}, c1{2, 0}, c2{2, 2}, c3{0, 2};
        const HalfPoint e0{1, 0}, e1{2, 1}, e2{1, 2}, e3{0, 1};
        const auto polygonsForCase = [&](int code) {
            std::vector<std::vector<HalfPoint>> polygons;
            switch (code) {
                case 1: polygons = {{c0, e0, e3}}; break;
                case 2: polygons = {{c1, e1, e0}}; break;
                case 3: polygons = {{c0, c1, e1, e3}}; break;
                case 4: polygons = {{c2, e2, e1}}; break;
                case 5: polygons = {{c0, e0, e3}, {c2, e2, e1}}; break;
                case 6: polygons = {{e0, c1, c2, e2}}; break;
                case 7: polygons = {{c0, c1, c2, e2, e3}}; break;
                case 8: polygons = {{c3, e3, e2}}; break;
                case 9: polygons = {{c0, e0, e2, c3}}; break;
                case 10: polygons = {{c1, e1, e0}, {c3, e3, e2}}; break;
                case 11: polygons = {{c0, c1, e1, e2, c3}}; break;
                case 12: polygons = {{e3, e1, c2, c3}}; break;
                case 13: polygons = {{c0, e0, e1, c2, c3}}; break;
                case 14: polygons = {{e0, c1, c2, c3, e3}}; break;
                case 15: polygons = {{c0, c1, c2, c3}}; break;
                default: break;
            }
            return polygons;
        };

        int generatedCount = 0;
        for (auto& body : terrain->waterBodies) {
            if (generatedCount >= maximumGeneratedLakes) break;
            if (body.sourceNodeId < 0 ||
                (sourceLakeNodeId >= 0 && body.sourceNodeId != sourceLakeNodeId) ||
                body.type != WaterBodyType::Lake || body.fieldValue <= 0.0f) continue;

            std::vector<Vec3> positions;
            std::vector<Vec2> uvs;
            std::vector<float> vertexDepth;
            std::vector<float> shoreFactor;
            std::vector<uint32_t> indices;
            std::unordered_map<uint64_t, uint32_t> vertexCache;
            const auto isInside = [&](int x, int y) {
                if (x < 0 || x >= w || y < 0 || y >= h) return false;
                const size_t index = static_cast<size_t>(y) * w + x;
                return mask[index] >= 0.5f && std::fabs(lakeIds[index] - body.fieldValue) <= 1e-5f;
            };
            const auto sampleDepth = [&](int halfX, int halfY) {
                const int x0 = (std::max)(0, (std::min)(halfX / 2, w - 1));
                const int y0 = (std::max)(0, (std::min)(halfY / 2, h - 1));
                const int x1 = (std::min)(x0 + (halfX & 1), w - 1);
                const int y1 = (std::min)(y0 + (halfY & 1), h - 1);
                const float fx = (halfX & 1) ? 0.5f : 0.0f;
                const float fy = (halfY & 1) ? 0.5f : 0.0f;
                const auto at = [&](int x, int y) { return depth[static_cast<size_t>(y) * w + x]; };
                const float a = at(x0, y0) * (1.0f - fx) + at(x1, y0) * fx;
                const float b = at(x0, y1) * (1.0f - fx) + at(x1, y1) * fx;
                return (a * (1.0f - fy) + b * fy) * scaleY;
            };
            const auto getVertex = [&](int halfX, int halfY) -> uint32_t {
                const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(halfY)) << 32u) |
                    static_cast<uint32_t>(halfX);
                const auto found = vertexCache.find(key);
                if (found != vertexCache.end()) return found->second;
                const float px = static_cast<float>(halfX) * 0.5f * cellSizeX;
                const float pz = static_cast<float>(halfY) * 0.5f * cellSizeZ;
                const uint32_t index = static_cast<uint32_t>(positions.size());
                positions.emplace_back(px, body.surfaceElevation + surfaceOffsetMeters, pz);
                uvs.emplace_back(px / uvScaleMeters, pz / uvScaleMeters);
                vertexDepth.push_back(sampleDepth(halfX, halfY));
                const bool edgeVertex = (halfX & 1) || (halfY & 1);
                bool shore = edgeVertex;
                if (!shore) {
                    const int gx = halfX / 2;
                    const int gy = halfY / 2;
                    shore = !isInside(gx - 1, gy) || !isInside(gx + 1, gy) ||
                            !isInside(gx, gy - 1) || !isInside(gx, gy + 1);
                }
                shoreFactor.push_back(shore ? 1.0f : 0.0f);
                vertexCache.emplace(key, index);
                return index;
            };

            // Each lake used to scan the entire terrain. Restrict marching
            // squares to this body's measured bounds: identical shoreline,
            // but cost now follows lake footprint instead of lakeCount * map.
            const int minCellX = clampValue(
                static_cast<int>(std::floor(body.boundsMin.x / cellSizeX)) - 1, 0, w - 2);
            const int maxCellX = clampValue(
                static_cast<int>(std::ceil(body.boundsMax.x / cellSizeX)) + 1, 0, w - 2);
            const int minCellY = clampValue(
                static_cast<int>(std::floor(body.boundsMin.z / cellSizeZ)) - 1, 0, h - 2);
            const int maxCellY = clampValue(
                static_cast<int>(std::ceil(body.boundsMax.z / cellSizeZ)) + 1, 0, h - 2);
            for (int y = minCellY; y <= maxCellY; ++y) {
                for (int x = minCellX; x <= maxCellX; ++x) {
                    const int code = (isInside(x, y) ? 1 : 0) |
                                     (isInside(x + 1, y) ? 2 : 0) |
                                     (isInside(x + 1, y + 1) ? 4 : 0) |
                                     (isInside(x, y + 1) ? 8 : 0);
                    if (code == 0) continue;
                    auto polygons = polygonsForCase(code);
                    for (auto& polygon : polygons) {
                        for (auto& point : polygon) {
                            point.first += x * 2;
                            point.second += y * 2;
                        }
                        float signedArea = 0.0f;
                        for (size_t i = 0; i < polygon.size(); ++i) {
                            const auto& a = polygon[i];
                            const auto& b = polygon[(i + 1) % polygon.size()];
                            signedArea += static_cast<float>(a.first * b.second - b.first * a.second);
                        }
                        if (signedArea > 0.0f) std::reverse(polygon.begin(), polygon.end());
                        const uint32_t first = getVertex(polygon[0].first, polygon[0].second);
                        for (size_t i = 1; i + 1 < polygon.size(); ++i) {
                            indices.push_back(first);
                            indices.push_back(getVertex(polygon[i].first, polygon[i].second));
                            indices.push_back(getVertex(polygon[i + 1].first, polygon[i + 1].second));
                        }
                    }
                }
            }
            if (indices.empty()) continue;

            std::shared_ptr<Transform> transform = terrain->transform;
            if (!transform) transform = std::make_shared<Transform>();
            const std::string surfaceName = ownershipPrefix + std::to_string(body.id);
            WaterWaveParams lakeParams;
            PreservedLake* preservedParams = nullptr;
            // Runtime Water UI state is appended after the node backup and is
            // therefore the newest authority when both describe one feature.
            for (auto candidateIt = preservedLakes.rbegin(); candidateIt != preservedLakes.rend(); ++candidateIt) {
                auto& candidate = *candidateIt;
                if (!candidate.used && (candidate.name == surfaceName ||
                    (candidate.hasIdentity && candidate.featureId == body.id))) {
                    preservedParams = &candidate;
                    break;
                }
            }
            if (!preservedParams && !preservedLakes.empty()) {
                float bestCost = (std::numeric_limits<float>::max)();
                for (auto candidateIt = preservedLakes.rbegin(); candidateIt != preservedLakes.rend(); ++candidateIt) {
                    auto& candidate = *candidateIt;
                    if (candidate.used) continue;
                    const float dx = candidate.anchor.x - body.centroid.x;
                    const float dz = candidate.anchor.z - body.centroid.z;
                    const float distance = std::sqrt(dx * dx + dz * dz);
                    const float areaRatio = (candidate.extent > 0.0f && body.area > 0.0f)
                        ? std::fabs(std::log(candidate.extent / body.area)) : 0.0f;
                    const float cost = distance / (std::max)(terrain->heightmap.scale_xz, 1.0f) +
                        areaRatio * 0.05f;
                    if (cost < bestCost) {
                        bestCost = cost;
                        preservedParams = &candidate;
                    }
                }
            }
            if (preservedParams) {
                // Graph re-evaluation rebuilds lake geometry, but material
                // authorship belongs to Water UI and must survive that rebuild.
                lakeParams = preservedParams->params;
                preservedParams->used = true;
            } else {
                lakeParams.applyPreset(WaterWaveParams::WaterPreset::Lake);
                lakeParams.use_fft_mesh_displacement = false;
                lakeParams.depth_max = (std::max)(body.maximumDepth, 0.25f);
                lakeParams.fft_ocean_size = (std::max)(
                    (std::max)(body.boundsMax.x - body.boundsMin.x,
                               body.boundsMax.z - body.boundsMin.z), 1.0f);
                lakeParams.shore_foam_distance = (std::max)(cellSizeX, cellSizeZ) * 1.5f;
            }
            WaterSurface* surface = waterManager.createWaterFromIndexedMesh(
                scene, surfaceName, positions, uvs, indices, transform,
                WaterSurface::Type::Lake, lakeParams, vertexDepth, shoreFactor);
            if (!surface) continue;
            surface->has_generated_identity = true;
            surface->generated_terrain_id = terrain->id;
            surface->generated_node_id = id;
            surface->generated_feature_id = body.id;
            surface->generated_anchor = body.centroid;
            surface->generated_extent = body.area;
            {
                Water::WaterWorld& ww = Water::WaterWorld::global();
                Water::WaterBody lakeV4;
                if (!takePublishedWaterBody(surfaceName, false, lakeV4)) {
                    Water::applyWaterPreset(Water::WaterPreset::Lake, lakeV4);
                }
                lakeV4.name = surfaceName;
                lakeV4.kind = Water::WaterBodyKind::Lake;
                lakeV4.elevation = body.surfaceElevation + surfaceOffsetMeters;
                lakeV4.defaultDepth = (std::max)(body.maximumDepth, 1.0f);
                lakeV4.boundsMin = Vec3(body.boundsMin.x, lakeV4.elevation - lakeV4.defaultDepth, body.boundsMin.z);
                lakeV4.boundsMax = Vec3(body.boundsMax.x, lakeV4.elevation + 1.0f, body.boundsMax.z);
                lakeV4.legacySourceId = surface->id;
                uint64_t newLakeId = 0;
                if (ww.createBody(lakeV4, newLakeId).ok) publishedBodies.push_back(newLakeId);
            }
            AuthoredWaterProfile authored;
            authored.surfaceId = surface->id;
            authored.name = surface->name;
            authored.params = surface->params;
            authored.featureId = surface->generated_feature_id;
            authored.anchor = surface->generated_anchor;
            authored.extent = surface->generated_extent;
            authored.hasIdentity = true;
            auto savedProfile = std::find_if(authoredWaterProfiles.begin(), authoredWaterProfiles.end(),
                [&](const AuthoredWaterProfile& profile) {
                    return profile.name == authored.name ||
                        (profile.hasIdentity && profile.featureId == authored.featureId);
                });
            if (savedProfile != authoredWaterProfiles.end()) *savedProfile = std::move(authored);
            else authoredWaterProfiles.push_back(std::move(authored));
            body.waterSurfaceId = surface->id;
            generatedWaterSurfaceIds.push_back(surface->id);
            ++generatedCount;
            changed = true;
        }
        removeStaleWaterBodies(ownershipPrefix, publishedBodies);
        return changed;
    }

    void LakeSurfaceOutputNode::drawContent() {
        bool edited = false;
        edited |= ImGui::Checkbox("Generate Water Meshes", &generateWaterMeshes);
        edited |= ImGui::SliderFloat("Surface Offset", &surfaceOffsetMeters, -0.25f, 0.25f, "%.3f m");
        edited |= ImGui::SliderFloat("UV Scale", &uvScaleMeters, 0.1f, 100.0f, "%.2f m",
                                     ImGuiSliderFlags_Logarithmic);
        edited |= ImGui::SliderInt("Max Lakes", &maximumGeneratedLakes, 1, 256);
        ImGui::TextDisabled("Owned surfaces: %d", static_cast<int>(generatedWaterSurfaceIds.size()));
        ImGui::TextDisabled("Marching-squares shoreline mesh");
        if (edited) dirty = true;
    }

    NodeSystem::PinValue RiverNetworkNode::compute(
        int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto accumulation = getHeightInput(0, ctx);
        const auto direction = getImageInput(1, ctx);
        const auto catchmentArea = getHeightInput(2, ctx);
        const auto lakeMask = getHeightInput(3, ctx);
        const auto lakeSpillPoints = inputs.size() > 4
            ? getHeightInput(4, ctx) : NodeSystem::Image2DData{};
        const auto channelExclusion = inputs.size() > 5
            ? getHeightInput(5, ctx) : NodeSystem::Image2DData{};
        if (!accumulation.isValid() || !direction.isValid() ||
            accumulation.width != direction.width || accumulation.height != direction.height ||
            (catchmentArea.isValid() && (catchmentArea.width != accumulation.width ||
                                         catchmentArea.height != accumulation.height)) ||
            (lakeMask.isValid() && (lakeMask.width != accumulation.width ||
                                    lakeMask.height != accumulation.height)) ||
            (lakeSpillPoints.isValid() &&
                (lakeSpillPoints.width != accumulation.width ||
                 lakeSpillPoints.height != accumulation.height)) ||
            (channelExclusion.isValid() &&
                (channelExclusion.width != accumulation.width ||
                 channelExclusion.height != accumulation.height))) {
            ctx.addError(id, "River Network requires matching accumulation, direction and optional lake fields");
            return NodeSystem::PinValue{};
        }

        const int w = accumulation.width;
        const int h = accumulation.height;
        TerrainHydrology::RiverNetworkParams params;
        params.legacyAccumulationThreshold = catchmentThreshold;
        params.minimumCatchmentAreaSquareMeters = minimumCatchmentAreaSquareMeters;
        params.minimumBranchLength = minimumBranchLength;
        params.accumulationIsPhysicalArea =
            accumulation.unit == NodeSystem::ImageUnit::SquareMeters;
        TerrainHydrology::RiverNetworkResult network;
        std::string networkError;
        if (!TerrainHydrology::buildRiverNetwork(
                w, h, *accumulation.data, accumulation.channels,
                *direction.data, direction.channels,
                catchmentArea.isValid() ? catchmentArea.data.get() : nullptr,
                lakeMask.isValid() ? lakeMask.data.get() : nullptr,
                lakeSpillPoints.isValid() ? lakeSpillPoints.data.get() : nullptr,
                channelExclusion.isValid() ? channelExclusion.data.get() : nullptr,
                params, network, &networkError)) {
            ctx.addError(id, "River Network: " + networkError);
            return NodeSystem::PinValue{};
        }

        std::array<NodeSystem::Image2DData, 3> result = {
            createMaskOutput(w, h), createMaskOutput(w, h), createMaskOutput(w, h)
        };
        result[1].semantic = NodeSystem::ImageSemantic::Categorical;
        result[1].unit = NodeSystem::ImageUnit::Identifier;
        *result[0].data = std::move(network.channelStrength);
        *result[1].data = std::move(network.normalizedStreamOrder);
        *result[2].data = std::move(network.sources);
        for (int i = 0; i < 3; ++i) ctx.setCachedValue(id, i, result[static_cast<size_t>(i)]);
        ctx.reportNodeProgress(1.0f);
        return (outputIndex >= 0 && outputIndex < 3)
            ? NodeSystem::PinValue{result[static_cast<size_t>(outputIndex)]}
            : NodeSystem::PinValue{};
    }

    void RiverNetworkNode::drawContent() {
        bool edited = false;
        edited |= ImGui::SliderFloat("Min Catchment Area", &minimumCatchmentAreaSquareMeters,
                                     100.0f, 10000000.0f, "%.0f m2", ImGuiSliderFlags_Logarithmic);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Physical source area used when Catchment Area is connected; stable across map resolution and extent");
        }
        edited |= ImGui::SliderFloat("Catchment", &catchmentThreshold, 0.0001f, 0.25f, "%.4f",
                                     ImGuiSliderFlags_Logarithmic);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Legacy normalized fallback when physical Catchment Area is not connected");
        edited |= ImGui::SliderInt("Min Branch", &minimumBranchLength, 2, 128);
        ImGui::TextDisabled("Strahler ordered channel graph");
        if (edited) dirty = true;
    }

    NodeSystem::PinValue RiverHydraulicsNode::compute(
        int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto bed = getHeightInput(0, ctx);
        const auto catchment = getHeightInput(1, ctx);
        const auto direction = getImageInput(2, ctx);
        const auto channels = getHeightInput(3, ctx);
        auto lakeMask = getHeightInput(4, ctx);
        const auto lakeLevel = getHeightInput(5, ctx);
        const auto referenceHeight = getHeightInput(6, ctx);
        auto* tctx = getTerrainContext(ctx);
        const auto matches = [&](const NodeSystem::Image2DData& image) {
            return image.isValid() && image.width == bed.width && image.height == bed.height;
        };
        if (!bed.isValid() || !matches(catchment) || !matches(direction) || !matches(channels) ||
            !tctx || !tctx->terrain ||
            (lakeMask.isValid() && !matches(lakeMask)) || (lakeLevel.isValid() && !matches(lakeLevel)) ||
            (referenceHeight.isValid() && !matches(referenceHeight))) {
            ctx.addError(id, "River Hydraulics requires matching bed, catchment, direction and channel fields");
            return NodeSystem::PinValue{};
        }

        const int w = bed.width;
        const int h = bed.height;
        const int count = w * h;
        const float scaleY = (std::max)(tctx->terrain->heightmap.scale_y, 1e-6f);
        const float cellX = tctx->terrain->heightmap.scale_xz /
            static_cast<float>((std::max)(w - 1, 1));
        const float cellZ = tctx->terrain->heightmap.scale_xz /
            static_cast<float>((std::max)(h - 1, 1));
        const float rainfallMetersPerSecond =
            (std::max)(rainfallMillimetersPerHour, 0.0f) / 3600000.0f;
        const float runoff = clampValue(runoffCoefficient, 0.0f, 1.0f);
        const float roughness = (std::max)(manningRoughness, 0.005f);
        const float sideSlope = (std::max)(bankSideSlope, 0.0f);

        std::array<NodeSystem::Image2DData, 7> result = {
            createHeightOutput(w, h), createHeightOutput(w, h), createHeightOutput(w, h),
            createHeightOutput(w, h), createHeightOutput(w, h), createHeightOutput(w, h),
            createHeightOutput(w, h)
        };
        result[0].semantic = NodeSystem::ImageSemantic::PhysicalScalar;
        result[0].unit = NodeSystem::ImageUnit::CubicMetersPerSecond;
        for (int i : {1, 2}) {
            result[static_cast<size_t>(i)].semantic = NodeSystem::ImageSemantic::PhysicalScalar;
            result[static_cast<size_t>(i)].unit = NodeSystem::ImageUnit::Meters;
        }
        result[3].semantic = NodeSystem::ImageSemantic::PhysicalScalar;
        result[3].unit = NodeSystem::ImageUnit::MetersPerSecond;
        result[5].semantic = NodeSystem::ImageSemantic::PhysicalScalar;
        result[5].unit = NodeSystem::ImageUnit::Unitless;
        result[6].semantic = NodeSystem::ImageSemantic::Mask;
        result[6].unit = NodeSystem::ImageUnit::Unitless;
        std::vector<int> parent(static_cast<size_t>(count), -1);
        std::vector<int> indegree(static_cast<size_t>(count), 0);
        std::vector<uint8_t> active(static_cast<size_t>(count), 0u);
        std::vector<float> bedSlope(static_cast<size_t>(count), 0.0f);
        std::vector<float> downstreamDistance(static_cast<size_t>(count), 0.0f);

        for (int index = 0; index < count; ++index) {
            if ((*channels.data)[static_cast<size_t>(index)] <= 0.0f) continue;
            if (lakeMask.isValid() && (*lakeMask.data)[static_cast<size_t>(index)] >= 0.5f) continue;
            active[static_cast<size_t>(index)] = 1u;
            const int d = decodeFlowDirection(direction, static_cast<size_t>(index));
            if (d < 0) continue;
            const int x = index % w;
            const int y = index / w;
            const int nx = x + kHydrologyDx[d];
            const int ny = y + kHydrologyDy[d];
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            parent[static_cast<size_t>(index)] = ny * w + nx;
            downstreamDistance[static_cast<size_t>(index)] = std::sqrt(
                static_cast<float>(kHydrologyDx[d] * kHydrologyDx[d]) * cellX * cellX +
                static_cast<float>(kHydrologyDy[d] * kHydrologyDy[d]) * cellZ * cellZ);
        }
        for (int index = 0; index < count; ++index) {
            const int downstream = parent[static_cast<size_t>(index)];
            if (active[static_cast<size_t>(index)] && downstream >= 0 &&
                active[static_cast<size_t>(downstream)]) {
                ++indegree[static_cast<size_t>(downstream)];
            }
        }

        std::vector<int> order;
        order.reserve(static_cast<size_t>(count));
        std::deque<int> queue;
        for (int index = 0; index < count; ++index) {
            if (active[static_cast<size_t>(index)] && indegree[static_cast<size_t>(index)] == 0) {
                queue.push_back(index);
            }
        }
        while (!queue.empty()) {
            const int index = queue.front();
            queue.pop_front();
            order.push_back(index);
            const int downstream = parent[static_cast<size_t>(index)];
            if (downstream >= 0 && active[static_cast<size_t>(downstream)] &&
                --indegree[static_cast<size_t>(downstream)] == 0) {
                queue.push_back(downstream);
            }
        }
        const size_t activeCount = static_cast<size_t>(
            std::count(active.begin(), active.end(), static_cast<uint8_t>(1u)));
        if (order.size() < activeCount) {
            std::vector<uint8_t> inOrder(static_cast<size_t>(count), 0u);
            for (int index : order) inOrder[static_cast<size_t>(index)] = 1u;
            for (int index = 0; index < count; ++index) {
                if (active[static_cast<size_t>(index)] && !inOrder[static_cast<size_t>(index)]) {
                    parent[static_cast<size_t>(index)] = -1;
                    order.push_back(index);
                }
            }
        }

        const auto sectionAtDepth = [&](float width, float depth, float slope,
                                        float& area, float& topWidth, float& velocity) {
            area = depth * (width + sideSlope * depth);
            topWidth = width + 2.0f * sideSlope * depth;
            const float perimeter = width + 2.0f * depth * std::sqrt(1.0f + sideSlope * sideSlope);
            const float hydraulicRadius = area / (std::max)(perimeter, 1e-6f);
            velocity = (1.0f / roughness) * std::pow((std::max)(hydraulicRadius, 1e-6f), 2.0f / 3.0f) *
                std::sqrt((std::max)(slope, minimumBedSlope));
            return area * velocity;
        };

        for (size_t ordinal = 0; ordinal < order.size(); ++ordinal) {
            const int index = order[ordinal];
            const int downstream = parent[static_cast<size_t>(index)];
            const bool inLake = lakeMask.isValid() &&
                (*lakeMask.data)[static_cast<size_t>(index)] > 0.5f;
            const float discharge = (std::max)(0.0f,
                (*catchment.data)[static_cast<size_t>(index)] * rainfallMetersPerSecond * runoff * dischargeScale);
            (*result[0].data)[static_cast<size_t>(index)] = discharge;

            float slope = minimumBedSlope;
            if (downstream >= 0 && downstreamDistance[static_cast<size_t>(index)] > 1e-6f) {
                const float dropMeters = ((*bed.data)[static_cast<size_t>(index)] -
                    (*bed.data)[static_cast<size_t>(downstream)]) * scaleY;
                slope = (std::max)(dropMeters / downstreamDistance[static_cast<size_t>(index)], minimumBedSlope);
            }
            bedSlope[static_cast<size_t>(index)] = slope;
            const float width = clampValue(widthCoefficient *
                std::pow((std::max)(discharge, 1e-6f), widthExponent),
                minimumWidthMeters, maximumWidthMeters);
            float low = minimumDepthMeters;
            float high = maximumDepthMeters;
            // Fourteen bisections already resolve the configured depth range
            // below millimetre scale, while halving the hot hydraulic solve.
            for (int iteration = 0; iteration < 14; ++iteration) {
                const float depth = 0.5f * (low + high);
                float area = 0.0f, topWidth = 0.0f, velocity = 0.0f;
                const float solvedDischarge = sectionAtDepth(width, depth, slope, area, topWidth, velocity);
                if (solvedDischarge < discharge) low = depth;
                else high = depth;
            }
            const float depth = 0.5f * (low + high);
            float area = 0.0f, topWidth = 0.0f, ignoredVelocity = 0.0f;
            sectionAtDepth(width, depth, slope, area, topWidth, ignoredVelocity);
            const float velocity = discharge / (std::max)(area, 1e-6f);
            const float hydraulicDepth = area / (std::max)(topWidth, 1e-6f);
            const float froude = velocity / std::sqrt(9.80665f * (std::max)(hydraulicDepth, 1e-4f));
            const float foam = clampValue((froude - 0.55f) * 0.9f +
                std::sqrt((std::max)(slope, 0.0f)) * 3.5f, 0.0f, 1.0f);
            (*result[1].data)[static_cast<size_t>(index)] = topWidth;
            (*result[2].data)[static_cast<size_t>(index)] = depth;
            (*result[3].data)[static_cast<size_t>(index)] = inLake ? 0.0f : velocity;
            const float existingIncision = referenceHeight.isValid()
                ? (std::max)(((*referenceHeight.data)[static_cast<size_t>(index)] -
                    (*bed.data)[static_cast<size_t>(index)]) * scaleY, 0.0f)
                : 0.0f;
            const float freeboard = clampValue(
                depth * bankFreeboardRatio, minimumFreeboardMeters, maximumFreeboardMeters);
            const float targetIncision = depth + freeboard;
            const float missingIncision = (std::max)(targetIncision - existingIncision, 0.0f);
            const float finalBedHeight = (*bed.data)[static_cast<size_t>(index)] -
                missingIncision / scaleY;
            (*result[4].data)[static_cast<size_t>(index)] = inLake && lakeLevel.isValid()
                ? (*lakeLevel.data)[static_cast<size_t>(index)]
                : finalBedHeight + (depth + surfaceOffsetMeters) / scaleY;
            (*result[5].data)[static_cast<size_t>(index)] = inLake ? 0.0f : froude;
            (*result[6].data)[static_cast<size_t>(index)] = inLake ? 0.0f : foam;
            if ((ordinal & 0x3fffu) == 0u && ctx.isCancelled()) return NodeSystem::PinValue{};
        }

        // Solve the free surface from outlets toward sources, with lakes acting
        // as fixed-level controls. This removes local uphill water surfaces.
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const int index = *it;
            const bool inLake = lakeMask.isValid() &&
                (*lakeMask.data)[static_cast<size_t>(index)] > 0.5f;
            if (inLake) continue;
            const int downstream = parent[static_cast<size_t>(index)];
            if (downstream < 0 || !active[static_cast<size_t>(downstream)]) continue;
            const float requiredStage = (*result[4].data)[static_cast<size_t>(downstream)] +
                minimumSurfaceSlope * downstreamDistance[static_cast<size_t>(index)] / scaleY;
            // The ceiling used to be a flat `maximumDepthMeters` (12 m) for
            // every cell, which is not a hydraulic limit - it is the bisection
            // bound of the Manning solve above, doing a second unrelated job.
            // With minimumSurfaceSlope effectively horizontal, a lake surface
            // propagated upstream unchanged until the bed finally climbed 12 m
            // past it: a dead straight ribbon hanging over the valley floor,
            // ending on a constant-elevation contour. Bound the backwater by
            // the river's OWN solved depth instead, so a channel can never
            // carry a free surface far above the section that produced it.
            const float solvedDepth = (*result[2].data)[static_cast<size_t>(index)];
            const float stageHeadroom = (std::min)(
                (std::max)(solvedDepth, minimumDepthMeters) * backwaterDepthRatio,
                maximumDepthMeters);
            const float maximumStage = (*bed.data)[static_cast<size_t>(index)] + stageHeadroom / scaleY;
            (*result[4].data)[static_cast<size_t>(index)] =
                (std::min)((std::max)((*result[4].data)[static_cast<size_t>(index)], requiredStage), maximumStage);
        }

        // Foam persists downstream of where it is produced: advect it along the
        // flow with a velocity-scaled e-folding length, so rapids leave a
        // decaying whitewater trail instead of stopping at the cell edge. The
        // topological order guarantees every upstream contributor is folded in
        // before its downstream cell is visited, so trails accumulate through
        // confluences transitively.
        if (foamPersistenceMeters > 0.01f) {
            for (size_t ordinal = 0; ordinal < order.size(); ++ordinal) {
                const int index = order[ordinal];
                const int downstream = parent[static_cast<size_t>(index)];
                if (downstream < 0 || !active[static_cast<size_t>(downstream)]) continue;
                const float velocity = (*result[3].data)[static_cast<size_t>(index)];
                const float persistence = foamPersistenceMeters *
                    (0.35f + 0.65f * clampValue(velocity * 0.5f, 0.0f, 1.5f));
                const float carry = std::exp(-downstreamDistance[static_cast<size_t>(index)] /
                    (std::max)(persistence, 0.5f));
                // Foam drifting into still lake water disperses quickly.
                const bool downstreamInLake = lakeMask.isValid() &&
                    (*lakeMask.data)[static_cast<size_t>(downstream)] > 0.5f;
                const float dispersal = downstreamInLake ? 0.25f : 1.0f;
                float& target = (*result[6].data)[static_cast<size_t>(downstream)];
                target = (std::max)(target,
                    (*result[6].data)[static_cast<size_t>(index)] * carry * dispersal);
            }
        }

        for (int i = 0; i < 7; ++i) ctx.setCachedValue(id, i, result[static_cast<size_t>(i)]);
        ctx.reportNodeProgress(1.0f);
        return outputIndex >= 0 && outputIndex < 7
            ? NodeSystem::PinValue{result[static_cast<size_t>(outputIndex)]}
            : NodeSystem::PinValue{};
    }

    void RiverHydraulicsNode::drawContent() {
        bool edited = false;
        ImGui::TextDisabled("Hydrology");
        edited |= ImGui::SliderFloat("Rainfall", &rainfallMillimetersPerHour, 0.0f, 500.0f, "%.1f mm/h");
        edited |= ImGui::SliderFloat("Runoff", &runoffCoefficient, 0.0f, 1.0f, "%.2f");
        edited |= ImGui::SliderFloat("Discharge Scale", &dischargeScale, 0.05f, 20.0f, "%.2f",
                                     ImGuiSliderFlags_Logarithmic);
        ImGui::Separator();
        ImGui::TextDisabled("Channel section");
        edited |= ImGui::SliderFloat("Manning n", &manningRoughness, 0.01f, 0.15f, "%.3f");
        edited |= ImGui::SliderFloat("Width Coefficient", &widthCoefficient, 0.1f, 20.0f, "%.2f");
        edited |= ImGui::SliderFloat("Width Exponent", &widthExponent, 0.2f, 0.8f, "%.2f");
        edited |= ImGui::SliderFloat("Min Width", &minimumWidthMeters, 0.05f, 10.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Max Width", &maximumWidthMeters, minimumWidthMeters, 500.0f, "%.1f m");
        edited |= ImGui::SliderFloat("Min Depth", &minimumDepthMeters, 0.01f, 2.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Max Depth", &maximumDepthMeters, minimumDepthMeters, 50.0f, "%.1f m");
        edited |= ImGui::SliderFloat("Bank Side Slope", &bankSideSlope, 0.0f, 5.0f, "%.2f H:V");
        edited |= ImGui::SliderFloat("Min Bed Slope", &minimumBedSlope, 0.000001f, 0.01f, "%.6f",
                                     ImGuiSliderFlags_Logarithmic);
        edited |= ImGui::SliderFloat("Min Surface Slope", &minimumSurfaceSlope, 0.0f, 0.002f, "%.6f");
        edited |= ImGui::SliderFloat("Backwater Depth", &backwaterDepthRatio, 1.0f, 20.0f, "%.1f x depth");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("How far a backwater may stand above its own bed,\n"
                              "as a multiple of the locally solved normal depth.\n"
                              "Raise it and lake surfaces reach further upstream;\n"
                              "too high and the water ribbon detaches from the valley.");
        edited |= ImGui::SliderFloat("Surface Offset", &surfaceOffsetMeters, 0.0f, 1.0f, "%.3f m");
        edited |= ImGui::SliderFloat("Bank Freeboard", &bankFreeboardRatio, 0.0f, 1.5f, "%.2f x depth");
        edited |= ImGui::SliderFloat("Min Freeboard", &minimumFreeboardMeters, 0.0f, 1.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Max Freeboard", &maximumFreeboardMeters,
                                     minimumFreeboardMeters, 10.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Foam Persistence", &foamPersistenceMeters, 0.0f, 200.0f, "%.0f m");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("How far whitewater trails survive downstream of rapids (e-folding length)");
        }
        ImGui::TextDisabled("Outputs: m3/s, m, m/s, stage, Froude, foam");
        if (edited) dirty = true;
    }

    NodeSystem::PinValue RiverBedCarveNode::compute(
        int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto channels = getHeightInput(1, ctx);
        const auto hydraulicWidth = getHeightInput(2, ctx);
        const auto hydraulicDepth = getHeightInput(3, ctx);
        const auto referenceHeight = getHeightInput(4, ctx);
        const auto waterLevel = getHeightInput(5, ctx);
        const auto lakeMask = getHeightInput(6, ctx);
        const auto glacial = inputs.size() > 7 ? getHeightInput(7, ctx) : NodeSystem::Image2DData{};
        const auto breachDepth = inputs.size() > 8 ? getHeightInput(8, ctx) : NodeSystem::Image2DData{};
        auto* tctx = getTerrainContext(ctx);
        if (!height.isValid() || !channels.isValid() || !tctx ||
            height.width != channels.width || height.height != channels.height ||
            (hydraulicWidth.isValid() &&
                (height.width != hydraulicWidth.width || height.height != hydraulicWidth.height)) ||
            (hydraulicDepth.isValid() &&
                (height.width != hydraulicDepth.width || height.height != hydraulicDepth.height)) ||
            (referenceHeight.isValid() &&
                (height.width != referenceHeight.width || height.height != referenceHeight.height)) ||
            (waterLevel.isValid() &&
                (height.width != waterLevel.width || height.height != waterLevel.height)) ||
            (lakeMask.isValid() &&
                (height.width != lakeMask.width || height.height != lakeMask.height)) ||
            (glacial.isValid() &&
                (height.width != glacial.width || height.height != glacial.height)) ||
            (breachDepth.isValid() &&
                (height.width != breachDepth.width || height.height != breachDepth.height))) {
            ctx.addError(id, "River Bed Carve requires matching height and channel inputs");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const float cellX = (std::max)(tctx->scale_xz / static_cast<float>((std::max)(w - 1, 1)), 1e-5f);
        const float cellZ = (std::max)(tctx->scale_xz / static_cast<float>((std::max)(h - 1, 1)), 1e-5f);
        const float heightScale = (std::max)(tctx->scale_y, 1e-5f);
        const bool useHydraulicWidth = hydraulicWidth.isValid();
        const bool useHydraulicDepth = hydraulicDepth.isValid();
        const float safeMaximumWidth = useHydraulicWidth
            ? tctx->scale_xz * 0.08f : (std::min)(maximumWidth, tctx->scale_xz * 0.04f);
        const float safeMaximumDepth = useHydraulicDepth
            ? heightScale * 0.10f : (std::min)(maximumDepth, heightScale * 0.10f);
        std::vector<float> carveDepth(static_cast<size_t>(w) * h, 0.0f);
        std::vector<float> riverBedDepth(static_cast<size_t>(w) * h, 0.0f);

        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t channelIndex = static_cast<size_t>(y) * w + x;
                if (lakeMask.isValid() && (*lakeMask.data)[channelIndex] >= 0.5f) continue;
                const float strength = clampValue((*channels.data)[channelIndex], 0.0f, 1.0f);
                if (strength <= 0.0f) continue;
                const float scale = std::sqrt(strength);
                const float safeMinimumWidth = (std::min)(minimumWidth, safeMaximumWidth);
                const float safeMinimumDepth = (std::min)(minimumDepth, safeMaximumDepth);
                const float fallbackWidth = safeMinimumWidth +
                    (safeMaximumWidth - safeMinimumWidth) * scale;
                const float fallbackDepth = safeMinimumDepth +
                    (safeMaximumDepth - safeMinimumDepth) * scale;
                // A small bank margin keeps the top-width water ribbon inside
                // the carved cross section instead of clipping the terrain.
                const float width = useHydraulicWidth
                    ? clampValue((*hydraulicWidth.data)[channelIndex] * 1.12f,
                                 safeMinimumWidth, safeMaximumWidth)
                    : fallbackWidth;
                const float depth = useHydraulicDepth
                    ? clampValue((*hydraulicDepth.data)[channelIndex],
                                 safeMinimumDepth, safeMaximumDepth)
                    : fallbackDepth;
                // A sampled height field cannot represent a channel narrower
                // than roughly one cell diagonal. Stamping a sub-pixel disk at
                // each D8 centre left diagonal channels as a dotted sequence.
                // Use the smallest reconstructible footprint for the carve;
                // authored/hydraulic water width itself remains unchanged.
                // Ice cuts a plane, water cuts a line: a glaciated reach is
                // both wider and flat-floored. With no Glacial input this is
                // 0 and every number below is unchanged.
                const float ice = glacial.isValid()
                    ? clampValue((*glacial.data)[channelIndex], 0.0f, 1.0f) : 0.0f;
                const float floorFraction = ice * clampValue(glacialFloorFraction, 0.0f, 0.9f);
                const float authoredRadius = width * 0.5f *
                    (1.0f + ice * clampValue(glacialWidening, 0.0f, 3.0f));
                const float minimumContinuousRadius = 0.55f *
                    std::sqrt(cellX * cellX + cellZ * cellZ);
                const float radius = (std::max)(authoredRadius, minimumContinuousRadius);
                const float authoredWaterRadius = useHydraulicWidth
                    ? authoredRadius / 1.12f : authoredRadius;
                const float waterRadius = (std::max)(authoredWaterRadius, minimumContinuousRadius);
                const int radiusX = (std::max)(1, static_cast<int>(std::ceil(radius / cellX)));
                const int radiusZ = (std::max)(1, static_cast<int>(std::ceil(radius / cellZ)));
                for (int oy = -radiusZ; oy <= radiusZ; ++oy) {
                    const int py = y + oy;
                    if (py < 0 || py >= h) continue;
                    for (int ox = -radiusX; ox <= radiusX; ++ox) {
                        const int px = x + ox;
                        if (px < 0 || px >= w) continue;
                        const float distance = std::sqrt(
                            ox * cellX * ox * cellX + oy * cellZ * oy * cellZ);
                        if (distance > radius) continue;
                        const float channelT = clampValue(
                            distance / (std::max)(waterRadius, 1e-5f), 0.0f, 1.0f);
                        // Flat floor out to floorFraction, then the same
                        // parabolic wall over what remains. At floorFraction 0
                        // this is exactly the old `1 - t*t`.
                        float core;
                        if (channelT <= floorFraction) {
                            core = 1.0f;
                        } else {
                            const float wallT = (channelT - floorFraction) /
                                (std::max)(1.0f - floorFraction, 1e-5f);
                            core = 1.0f - wallT * wallT;
                        }
                        const float exponent = 1.0f + (1.0f - bankSoftness) * 5.0f;
                        const float profile = std::pow((std::max)(core, 0.0f), exponent);
                        const size_t target = static_cast<size_t>(py) * w + px;
                        // Clip the full bank stamp, not only its center. This
                        // prevents a wide river ribbon from cutting submerged
                        // trenches into the accepted lake footprint.
                        if (lakeMask.isValid() && (*lakeMask.data)[target] >= 0.5f) continue;
                        const float waterLevelIncision = referenceHeight.isValid() && waterLevel.isValid()
                            ? (std::max)(((*referenceHeight.data)[target] -
                                (*waterLevel.data)[channelIndex]) * heightScale, 0.0f)
                            : 0.0f;
                        float desiredDepth = waterLevelIncision + depth * profile;
                        if (distance > waterRadius && radius > waterRadius + 1e-5f) {
                            const float apronT = clampValue(
                                (distance - waterRadius) / (radius - waterRadius), 0.0f, 1.0f);
                            const float apron = 1.0f - apronT * apronT * (3.0f - 2.0f * apronT);
                            desiredDepth = waterLevelIncision * apron;
                        }
                        const float existingIncision = referenceHeight.isValid()
                            ? (std::max)(((*referenceHeight.data)[target] - (*height.data)[target]) * heightScale, 0.0f)
                            : 0.0f;
                        // Fluvial erosion may already have produced some or all
                        // of this cross section. Subtract only the missing depth.
                        carveDepth[target] = (std::max)(
                            carveDepth[target], (std::max)(desiredDepth - existingIncision, 0.0f));
                        riverBedDepth[target] = (std::max)(riverBedDepth[target], desiredDepth);
                    }
                }
            }
            if ((y & 0x1f) == 0) {
                if (ctx.isCancelled()) return NodeSystem::PinValue{};
                ctx.reportNodeProgress(0.85f * static_cast<float>(y + 1) / static_cast<float>(h));
            }
        }

        auto carved = createHeightOutput(w, h);
        auto bedMask = createMaskOutput(w, h);
        const float maskDenominator = (std::max)(safeMaximumDepth, 0.001f);
        for (size_t index = 0; index < carveDepth.size(); ++index) {
            if (lakeMask.isValid() && waterLevel.isValid() && (*lakeMask.data)[index] >= 0.5f) {
                // Snow geometry is upstream of the carve in the canonical DAG.
                // Clear it just below open water so the analytical lake surface
                // cannot become buried, without raising the underlying ground.
                const float openWaterCeiling = (*waterLevel.data)[index] - 0.01f / heightScale;
                (*carved.data)[index] = (std::min)((*height.data)[index], openWaterCeiling);
            } else {
                (*carved.data)[index] = (*height.data)[index] - carveDepth[index] / heightScale;
            }
            // The breach cut is applied AFTER the lake branch and outside it,
            // on purpose. It is not a river bed - it is the removal of a sill
            // the drainage solve has already routed through. Leaving it out of
            // one branch puts the ridge back exactly where the water is
            // supposed to leave, which reads as a spline climbing a ridge.
            if (breachDepth.isValid()) {
                (*carved.data)[index] -=
                    (std::max)((*breachDepth.data)[index], 0.0f) / heightScale;
            }
            (*bedMask.data)[index] = clampValue(riverBedDepth[index] / maskDenominator, 0.0f, 1.0f);
        }
        ctx.setCachedValue(id, 0, carved);
        ctx.setCachedValue(id, 1, bedMask);
        ctx.reportNodeProgress(1.0f);
        return outputIndex == 1 ? NodeSystem::PinValue{bedMask} : NodeSystem::PinValue{carved};
    }

    void RiverBedCarveNode::drawContent() {
        bool edited = false;
        edited |= ImGui::SliderFloat("Min Width", &minimumWidth, 0.1f, 25.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Max Width", &maximumWidth, minimumWidth, 100.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Min Depth", &minimumDepth, 0.0f, 5.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Max Depth", &maximumDepth, minimumDepth, 20.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Bank Softness", &bankSoftness, 0.05f, 1.0f, "%.2f");
        ImGui::Separator();
        ImGui::TextDisabled("Glacial cross-section (needs Glacial input)");
        edited |= ImGui::SliderFloat("U Floor", &glacialFloorFraction, 0.0f, 0.9f, "%.2f");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("How much of the section becomes a flat floor where ice worked.\n"
                              "Not a free V-vs-U switch: shape follows the Glacial input,\n"
                              "so the panel cannot claim a cause the graph does not have.");
        }
        edited |= ImGui::SliderFloat("U Widening", &glacialWidening, 0.0f, 3.0f, "%.2f");
        ImGui::TextDisabled("Safety cap: 4%% terrain width / 10%% relief");
        if (edited) dirty = true;
    }

    NodeSystem::PinValue RiverSplineOutputNode::compute(
        int outputIndex, NodeSystem::EvaluationContext& ctx) {
        (void)outputIndex;
        pendingPaths.clear();
        const auto height = getHeightInput(0, ctx);
        const auto accumulation = getHeightInput(1, ctx);
        const auto direction = getImageInput(2, ctx);
        const auto channels = getHeightInput(3, ctx);
        auto lakeMask = getHeightInput(4, ctx);
        const auto lakeLevel = getHeightInput(5, ctx);
        const auto riverWidth = getHeightInput(6, ctx);
        const auto waterDepth = getHeightInput(7, ctx);
        const auto flowSpeed = getHeightInput(8, ctx);
        const auto discharge = getHeightInput(9, ctx);
        const auto froude = getHeightInput(10, ctx);
        const auto foamPotential = getHeightInput(11, ctx);
        const auto riverLevel = getHeightInput(12, ctx);
        auto* tctx = getTerrainContext(ctx);
        // Lake exclusion is a hydrology invariant, not an authoring choice.
        // Lake Basin publishes this reserved field before river scene sinks are
        // evaluated, so disconnected/legacy spline nodes still clip correctly.
        if (!lakeMask.isValid() && tctx && tctx->terrain) {
            const auto internal = tctx->terrain->analysisFields.find("__HydrologyLakeMask");
            if (internal != tctx->terrain->analysisFields.end() && internal->second &&
                internal->second->size() == static_cast<size_t>(height.width * height.height)) {
                lakeMask.data = internal->second;
                lakeMask.width = height.width;
                lakeMask.height = height.height;
                lakeMask.channels = 1;
                lakeMask.semantic = NodeSystem::ImageSemantic::Mask;
            }
        }
        const auto optionalMatches = [&](const NodeSystem::Image2DData& image) {
            return !image.isValid() || (height.width == image.width && height.height == image.height);
        };
        if (!height.isValid() || !accumulation.isValid() || !direction.isValid() || !channels.isValid() ||
            height.width != accumulation.width || height.height != accumulation.height ||
            height.width != direction.width || height.height != direction.height ||
            height.width != channels.width || height.height != channels.height ||
            (lakeMask.isValid() && (height.width != lakeMask.width || height.height != lakeMask.height)) ||
            (lakeLevel.isValid() && (height.width != lakeLevel.width || height.height != lakeLevel.height)) ||
            !optionalMatches(riverWidth) || !optionalMatches(waterDepth) || !optionalMatches(flowSpeed) ||
            !optionalMatches(discharge) || !optionalMatches(froude) || !optionalMatches(foamPotential) ||
            !optionalMatches(riverLevel)) {
            ctx.addError(id, "River Spline Output requires matching height, accumulation, direction and channel inputs");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const int count = w * h;
        std::vector<int> parent(static_cast<size_t>(count), -1);
        std::vector<uint8_t> active(static_cast<size_t>(count), 0);
        std::vector<uint8_t> lakeBlocked(static_cast<size_t>(count), 0);
        std::vector<int> incoming(static_cast<size_t>(count), 0);
        for (int index = 0; index < count; ++index) {
            const bool insideLake = lakeMask.isValid() &&
                (*lakeMask.data)[static_cast<size_t>(index)] >= 0.5f;
            lakeBlocked[static_cast<size_t>(index)] = insideLake ? 1u : 0u;
            active[static_cast<size_t>(index)] =
                (*channels.data)[static_cast<size_t>(index)] > 0.0f &&
                !lakeBlocked[static_cast<size_t>(index)] ? 1u : 0u;
            const int d = decodeFlowDirection(direction, static_cast<size_t>(index));
            if (d >= 0) {
                const int nx = index % w + kHydrologyDx[d];
                const int ny = index / w + kHydrologyDy[d];
                if (nx >= 0 && nx < w && ny >= 0 && ny < h) parent[static_cast<size_t>(index)] = ny * w + nx;
            }
        }
        for (int index = 0; index < count; ++index) {
            const int downstream = parent[static_cast<size_t>(index)];
            if (active[static_cast<size_t>(index)] && downstream >= 0 && active[static_cast<size_t>(downstream)]) {
                ++incoming[static_cast<size_t>(downstream)];
            }
        }

        struct SourceCandidate {
            std::vector<int> fullPath;
            float lengthCells = 0.0f;
        };
        std::vector<SourceCandidate> candidates;
        for (int source = 0; source < count; ++source) {
            if ((source & 0x7fff) == 0 && ctx.isCancelled()) return NodeSystem::PinValue{};
            if (!active[static_cast<size_t>(source)] || incoming[static_cast<size_t>(source)] != 0) continue;
            SourceCandidate candidate;
            // A channel immediately downstream of a lake is a fresh visible
            // outlet. Do not prepend a submerged lake cell: the analytical D8
            // graph still carries discharge across the lake, while its water
            // mesh begins cleanly on the dry side of the shoreline.
            int cursor = source;
            int guard = 0;
            while (cursor >= 0 && active[static_cast<size_t>(cursor)] && guard++ < count) {
                if (!candidate.fullPath.empty()) {
                    const int previous = candidate.fullPath.back();
                    const float dx = static_cast<float>(cursor % w - previous % w);
                    const float dy = static_cast<float>(cursor / w - previous / w);
                    candidate.lengthCells += std::sqrt(dx * dx + dy * dy);
                }
                candidate.fullPath.push_back(cursor);
                cursor = parent[static_cast<size_t>(cursor)];
            }
            // A visible river must terminate at a real outlet, a lake, or the
            // terrain boundary. D8 flats can otherwise terminate in an
            // unresolved interior sink and produce an apparently cut-off water
            // ribbon in the middle of the landscape.
            bool reachedLake = cursor >= 0 && cursor < count &&
                lakeBlocked[static_cast<size_t>(cursor)] != 0u;
            // Include the first lake cell as a short overlap. Lake masks are
            // cell based and their visible shoreline may fall between samples;
            // this prevents a dry-looking gap without carrying the river on
            // through the lake interior.
            if (reachedLake && !candidate.fullPath.empty()) {
                const int previous = candidate.fullPath.back();
                const float dx = static_cast<float>(cursor % w - previous % w);
                const float dy = static_cast<float>(cursor / w - previous / w);
                candidate.lengthCells += std::sqrt(dx * dx + dy * dy);
                candidate.fullPath.push_back(cursor);
            }
            bool reachedBoundary = false;
            if (!candidate.fullPath.empty()) {
                const int endpoint = candidate.fullPath.back();
                const int endpointX = endpoint % w;
                const int endpointY = endpoint / w;
                reachedBoundary = endpointX == 0 || endpointX == w - 1 ||
                    endpointY == 0 || endpointY == h - 1;
            }
            // The inlet includes only its first submerged sample, then stops.
            if (candidate.fullPath.size() >= 2 && (reachedLake || reachedBoundary)) {
                candidates.push_back(std::move(candidate));
            }
        }

        // The longest headwater-to-outlet route claims the main stem first.
        // Tributaries then stop at the first claimed downstream edge. This keeps
        // every drainage edge in exactly one water mesh instead of stacking the
        // shared downstream portion once per source.
        std::sort(candidates.begin(), candidates.end(), [](const SourceCandidate& a, const SourceCandidate& b) {
            return a.lengthCells > b.lengthCells;
        });
        std::vector<uint8_t> claimedEdge(static_cast<size_t>(count), 0);

        const auto sampleField = [w, h](const NodeSystem::Image2DData& image, float x, float y) {
            x = clampValue(x, 0.0f, static_cast<float>(w - 1));
            y = clampValue(y, 0.0f, static_cast<float>(h - 1));
            const int x0 = static_cast<int>(std::floor(x));
            const int y0 = static_cast<int>(std::floor(y));
            const int x1 = (std::min)(x0 + 1, w - 1);
            const int y1 = (std::min)(y0 + 1, h - 1);
            const float tx = x - x0, ty = y - y0;
            const float a = (*image.data)[static_cast<size_t>(y0) * w + x0] * (1.0f - tx) +
                (*image.data)[static_cast<size_t>(y0) * w + x1] * tx;
            const float b = (*image.data)[static_cast<size_t>(y1) * w + x0] * (1.0f - tx) +
                (*image.data)[static_cast<size_t>(y1) * w + x1] * tx;
            return a * (1.0f - ty) + b * ty;
        };

        for (const SourceCandidate& candidate : candidates) {
            std::vector<int> uniquePath;
            uniquePath.reserve(candidate.fullPath.size());
            for (size_t i = 0; i < candidate.fullPath.size(); ++i) {
                const int index = candidate.fullPath[i];
                uniquePath.push_back(index);
                if (i + 1 >= candidate.fullPath.size()) break;
                if (claimedEdge[static_cast<size_t>(index)]) break;
                claimedEdge[static_cast<size_t>(index)] = 1;
            }
            if (static_cast<int>(uniquePath.size()) < minimumSplinePoints) continue;

            PendingPath path;
            const int spacing = (std::max)(pointSpacing, 1);
            for (size_t i = 0; i < uniquePath.size(); i += static_cast<size_t>(spacing)) {
                const int index = uniquePath[i];
                PendingPoint point;
                point.x = static_cast<float>(index % w);
                point.y = static_cast<float>(index / w);
                point.sourceIndex = index;
                path.points.push_back(point);
            }
            const int last = uniquePath.back();
            if (path.points.empty() || std::lround(path.points.back().x) != last % w ||
                std::lround(path.points.back().y) != last / w) {
                PendingPoint point;
                point.x = static_cast<float>(last % w);
                point.y = static_cast<float>(last / w);
                point.sourceIndex = last;
                path.points.push_back(point);
            }
            if (path.points.size() < 2) continue;

            // Corner-cut the extracted D8 polyline before Bezier tangent
            // generation. Unlike repeatedly averaging the same samples this
            // removes axis/diagonal circuit-board corners while retaining the
            // exact source and confluence/outlet endpoints.
            for (int smoothingPass = 0; smoothingPass < 2 && path.points.size() > 2; ++smoothingPass) {
                std::vector<PendingPoint> smoothed;
                smoothed.reserve(path.points.size() * 2);
                smoothed.push_back(path.points.front());
                for (size_t i = 0; i + 1 < path.points.size(); ++i) {
                    PendingPoint q = path.points[i];
                    PendingPoint r = path.points[i + 1];
                    q.x = path.points[i].x * 0.75f + path.points[i + 1].x * 0.25f;
                    q.y = path.points[i].y * 0.75f + path.points[i + 1].y * 0.25f;
                    r.x = path.points[i].x * 0.25f + path.points[i + 1].x * 0.75f;
                    r.y = path.points[i].y * 0.25f + path.points[i + 1].y * 0.75f;
                    // River hydraulics are sparse channel fields: samples away
                    // from the D8 centre are zero, so bilinear sampling a
                    // smoothed XZ point would blend river stage/width/depth
                    // toward zero and bury the water far below the terrain.
                    // Keep each corner-cut point attached to its nearest real
                    // channel sample while only smoothing its horizontal route.
                    q.sourceIndex = path.points[i].sourceIndex;
                    r.sourceIndex = path.points[i + 1].sourceIndex;
                    smoothed.push_back(q);
                    smoothed.push_back(r);
                }
                smoothed.push_back(path.points.back());
                path.points.swap(smoothed);
            }

            path.importance = 0.0f;
            path.lengthCells = 0.0f;
            const auto sampleSource = [&](const NodeSystem::Image2DData& image,
                                          const PendingPoint& point) {
                if (!image.isValid()) return 0.0f;
                if (point.sourceIndex >= 0 && point.sourceIndex < count) {
                    return (*image.data)[static_cast<size_t>(point.sourceIndex)];
                }
                return sampleField(image, point.x, point.y);
            };
            for (size_t i = 0; i < path.points.size(); ++i) {
                PendingPoint& point = path.points[i];
                point.strength = clampValue(sampleSource(accumulation, point), 0.0f, 1.0f);
                const bool onLake = lakeMask.isValid() && sampleSource(lakeMask, point) >= 0.5f;
                point.widthMeters = riverWidth.isValid() ? sampleSource(riverWidth, point) : 0.0f;
                point.depthMeters = waterDepth.isValid() ? sampleSource(waterDepth, point) : 0.0f;
                point.flowSpeed = flowSpeed.isValid() ? sampleSource(flowSpeed, point) : 0.0f;
                point.discharge = discharge.isValid() ? sampleSource(discharge, point) : 0.0f;
                point.froude = froude.isValid() ? sampleSource(froude, point) : 0.0f;
                point.foamPotential = foamPotential.isValid() ? sampleSource(foamPotential, point) : 0.0f;
                point.surfaceHeight = riverLevel.isValid()
                    ? sampleSource(riverLevel, point)
                    : (onLake && lakeLevel.isValid()
                        ? sampleSource(lakeLevel, point)
                        : sampleSource(height, point));
                path.importance = (std::max)(path.importance, point.strength);
                if (i > 0) {
                    const float dx = point.x - path.points[i - 1].x;
                    const float dy = point.y - path.points[i - 1].y;
                    path.lengthCells += std::sqrt(dx * dx + dy * dy);
                }
            }
            // Paths are ordered source -> outlet. Bilinear sampling around D8
            // corners can reintroduce tiny uphill steps, so keep the authored
            // control profile non-increasing before Bezier interpolation.
            for (size_t i = 1; i < path.points.size(); ++i) {
                path.points[i].surfaceHeight = (std::min)(
                    path.points[i].surfaceHeight, path.points[i - 1].surfaceHeight);
            }
            if (path.lengthCells >= 1.5f) {
                path.importance *= std::sqrt(path.lengthCells);
                pendingPaths.push_back(std::move(path));
            }
        }

        std::sort(pendingPaths.begin(), pendingPaths.end(), [](const PendingPath& a, const PendingPath& b) {
            return a.importance > b.importance;
        });
        if (pendingPaths.size() > static_cast<size_t>(maximumRivers)) {
            pendingPaths.resize(static_cast<size_t>(maximumRivers));
        }
        return NodeSystem::PinValue{};
    }

    bool RiverSplineOutputNode::applyGeneratedRivers(SceneData& scene, TerrainObject* terrain) {
        if (!terrain) return false;
        auto& manager = RiverManager::getInstance();
        auto& waterManager = WaterManager::getInstance();
        bool changed = false;
        const std::string ownershipPrefix =
            "AutoRiver_T" + std::to_string(terrain->id) + "_N" + std::to_string(id) + "_";

        struct PreservedRiver {
            int surfaceId = -1;
            std::string name;
            WaterWaveParams params;
            uint64_t featureId = 0;
            Vec3 anchor = Vec3(0.0f);
            float extent = 0.0f;
            bool hasIdentity = false;
            bool used = false;
        };
        std::vector<PreservedRiver> preservedRivers;
        for (const WaterSurface& surface : waterManager.getWaterSurfaces()) {
            const bool matchingProducer = surface.has_generated_identity &&
                surface.generated_terrain_id == terrain->id &&
                surface.generated_node_id == id && surface.type == WaterSurface::Type::River;
            if (!matchingProducer && surface.name.rfind(ownershipPrefix, 0) != 0) continue;

            PreservedRiver preserved;
            preserved.surfaceId = surface.id;
            preserved.name = surface.name;
            preserved.params = surface.params;
            preserved.featureId = surface.generated_feature_id;
            preserved.anchor = surface.generated_anchor;
            preserved.extent = surface.generated_extent;
            preserved.hasIdentity = surface.has_generated_identity;
            if (!preserved.hasIdentity && surface.flatMesh && surface.flatMesh->geometry &&
                surface.flatMesh->num_vertices() > 0) {
                const Vec3* positions = surface.flatMesh->geometry->get_positions_orig();
                if (positions) {
                    Vec3 boundsMin = positions[0];
                    Vec3 boundsMax = positions[0];
                    for (size_t vertex = 1; vertex < surface.flatMesh->num_vertices(); ++vertex) {
                        boundsMin.x = (std::min)(boundsMin.x, positions[vertex].x);
                        boundsMin.z = (std::min)(boundsMin.z, positions[vertex].z);
                        boundsMax.x = (std::max)(boundsMax.x, positions[vertex].x);
                        boundsMax.z = (std::max)(boundsMax.z, positions[vertex].z);
                    }
                    preserved.anchor = (boundsMin + boundsMax) * 0.5f;
                    const float dx = boundsMax.x - boundsMin.x;
                    const float dz = boundsMax.z - boundsMin.z;
                    preserved.extent = std::sqrt(dx * dx + dz * dz);
                }
            }
            preservedRivers.push_back(std::move(preserved));
        }

        std::vector<int> ownedIds = generatedRiverIds;
        for (const RiverSpline& river : manager.getRivers()) {
            if (river.name.rfind(ownershipPrefix, 0) == 0 &&
                std::find(ownedIds.begin(), ownedIds.end(), river.id) == ownedIds.end()) {
                ownedIds.push_back(river.id);
            }
        }
        for (int riverId : ownedIds) {
            if (manager.getRiver(riverId)) {
                manager.removeRiver(scene, riverId);
                changed = true;
            }
        }
        // During project loading WaterManager is restored before Terrain graph
        // evaluation, while RiverManager is restored afterwards. Remove any
        // saved generated surfaces that were not yet linked to a RiverSpline;
        // their authored params are already captured above.
        for (const PreservedRiver& preserved : preservedRivers) {
            if (waterManager.getWaterSurface(preserved.surfaceId)) {
                waterManager.removeWaterSurface(scene, preserved.surfaceId);
                changed = true;
            }
        }
        generatedRiverIds.clear();

        std::vector<uint64_t> publishedBodies;
        const int w = terrain->heightmap.width;
        const int h = terrain->heightmap.height;
        if (w < 2 || h < 2) {
            removeStaleWaterBodies(ownershipPrefix, publishedBodies);
            return changed;
        }
        const float size = terrain->heightmap.scale_xz;
        const float heightScale = terrain->heightmap.scale_y;
        const Matrix4x4 terrainTransform = terrain->transform
            ? terrain->transform->getFinal() : Matrix4x4::identity();
        const auto sampleFinalTerrain = [&](float gridX, float gridY) {
            if (terrain->heightmap.data.size() != static_cast<size_t>(w * h)) return 0.0f;
            gridX = clampValue(gridX, 0.0f, static_cast<float>(w - 1));
            gridY = clampValue(gridY, 0.0f, static_cast<float>(h - 1));
            const int x0 = static_cast<int>(std::floor(gridX));
            const int y0 = static_cast<int>(std::floor(gridY));
            const int x1 = (std::min)(x0 + 1, w - 1);
            const int y1 = (std::min)(y0 + 1, h - 1);
            const float tx = gridX - static_cast<float>(x0);
            const float ty = gridY - static_cast<float>(y0);
            const auto at = [&](int x, int y) {
                return terrain->heightmap.data[static_cast<size_t>(y) * w + x];
            };
            const float top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
            const float bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
            return top + (bottom - top) * ty;
        };

        int branchIndex = 0;
        for (const PendingPath& path : pendingPaths) {
            std::vector<Vec3> worldPoints;
            worldPoints.reserve(path.points.size());
            for (const PendingPoint& point : path.points) {
                const float legacySurfaceOffset = point.depthMeters > 0.0f ? 0.0f : 0.03f;
                const float terrainClearance = point.depthMeters > 0.0f ? 0.015f : 0.03f;
                const float safeSurfaceHeight = (std::max)(point.surfaceHeight,
                    sampleFinalTerrain(point.x, point.y) + terrainClearance / (std::max)(heightScale, 1e-6f));
                const Vec3 local(
                    point.x / static_cast<float>(w - 1) * size,
                    safeSurfaceHeight * heightScale + legacySurfaceOffset,
                    point.y / static_cast<float>(h - 1) * size);
                worldPoints.push_back(terrainTransform.multiplyVector(Vec4(local, 1.0f)).xyz());
            }
            float physicalLength = 0.0f;
            for (size_t i = 1; i < worldPoints.size(); ++i) {
                const float dx = worldPoints[i].x - worldPoints[i - 1].x;
                const float dz = worldPoints[i].z - worldPoints[i - 1].z;
                physicalLength += std::sqrt(dx * dx + dz * dz);
            }
            const float cellSize = size / static_cast<float>((std::max)((std::max)(w, h) - 1, 1));
            const bool hasHydraulicSection = std::any_of(path.points.begin(), path.points.end(),
                [](const PendingPoint& point) { return point.widthMeters > 0.0f; });
            const float geometricWidthCap = (std::min)(size * 0.035f, physicalLength * 0.18f);
            const float widthCap = hasHydraulicSection
                ? geometricWidthCap : (std::min)(maximumWidth, geometricWidthCap);
            if (worldPoints.size() < 2 || physicalLength < (std::max)(cellSize * 3.0f, widthCap * 2.5f) ||
                widthCap < cellSize * 0.35f) {
                continue;
            }
            const uint64_t featureId = static_cast<uint64_t>(branchIndex);
            const std::string riverName = ownershipPrefix + "B" + std::to_string(branchIndex++);
            Vec3 pathAnchor(0.0f);
            for (const Vec3& point : worldPoints) pathAnchor = pathAnchor + point;
            pathAnchor = pathAnchor * (1.0f / static_cast<float>(worldPoints.size()));

            PreservedRiver* preservedParams = nullptr;
            for (auto& candidate : preservedRivers) {
                if (!candidate.used && (candidate.name == riverName ||
                    candidate.name.rfind(riverName + "_", 0) == 0 ||
                    (candidate.hasIdentity && candidate.featureId == featureId))) {
                    preservedParams = &candidate;
                    break;
                }
            }
            if (!preservedParams && !preservedRivers.empty()) {
                float bestCost = (std::numeric_limits<float>::max)();
                for (auto& candidate : preservedRivers) {
                    if (candidate.used) continue;
                    const float dx = candidate.anchor.x - pathAnchor.x;
                    const float dz = candidate.anchor.z - pathAnchor.z;
                    const float distance = std::sqrt(dx * dx + dz * dz);
                    const float lengthRatio = (candidate.extent > 0.0f && physicalLength > 0.0f)
                        ? std::fabs(std::log(candidate.extent / physicalLength)) : 0.0f;
                    const float cost = distance / (std::max)(size, 1.0f) + lengthRatio * 0.05f;
                    if (cost < bestCost) {
                        bestCost = cost;
                        preservedParams = &candidate;
                    }
                }
            }

            RiverSpline* river = manager.createRiver(riverName);
            if (!river) continue;
            const int riverId = river->id;
            if (preservedParams) {
                river->waterParams = preservedParams->params;
                preservedParams->used = true;
            }
            river->followTerrain = false;
            river->lengthSubdivisions = clampValue(static_cast<int>(path.points.size()) * 4, 24, 192);
            for (size_t pointIndex = 0; pointIndex < path.points.size(); ++pointIndex) {
                const PendingPoint& point = path.points[pointIndex];
                const float safeMinimumWidth = (std::min)(minimumWidth, widthCap);
                const float fallbackWidth = safeMinimumWidth +
                    (widthCap - safeMinimumWidth) * std::sqrt(point.strength);
                const float width = point.widthMeters > 0.0f
                    ? clampValue(point.widthMeters, 0.05f, widthCap) : fallbackWidth;
                const float depth = point.depthMeters > 0.0f
                    ? point.depthMeters : (std::max)(width * depthScale, 0.03f);
                river->addControlPoint(worldPoints[pointIndex], width, depth);
                RiverSpline::HydraulicPoint hydraulic;
                hydraulic.discharge = point.discharge;
                hydraulic.flowSpeed = point.flowSpeed;
                hydraulic.froude = point.froude;
                hydraulic.foamPotential = point.foamPotential;
                hydraulic.surfaceElevation = worldPoints[pointIndex].y;
                river->setHydraulicPoint(static_cast<int>(pointIndex), hydraulic);
            }
            // Preserve the smooth XZ route but remove vertical Catmull-Rom
            // overshoot. Zero-Y handles produce a monotone smoothstep between
            // already monotone water-level control points.
            for (BezierControlPoint& controlPoint : river->spline.points) {
                controlPoint.tangentIn.y = 0.0f;
                controlPoint.tangentOut.y = 0.0f;
                controlPoint.autoTangent = false;
            }
            generatedRiverIds.push_back(riverId);
            if (generateWaterMeshes) {
                manager.generateMesh(manager.getRiver(riverId), scene);
                if (WaterSurface* surface = waterManager.getWaterSurface(river->waterSurfaceId)) {
                    surface->has_generated_identity = true;
                    surface->generated_terrain_id = terrain->id;
                    surface->generated_node_id = id;
                    surface->generated_feature_id = featureId;
                    surface->generated_anchor = pathAnchor;
                    surface->generated_extent = physicalLength;
                }
            }
            {
                Water::WaterWorld& ww = Water::WaterWorld::global();
                Water::WaterBody riverV4;
                if (!takePublishedWaterBody(riverName, true, riverV4)) {
                    riverV4.inputPriority = 10;
                    Water::applyWaterPreset(Water::WaterPreset::River, riverV4);
                }
                riverV4.name = river->name;
                riverV4.kind = Water::WaterBodyKind::River;
                riverV4.legacySourceId = river->id;
                riverV4.riverPoints.clear();
                for (size_t pi = 0; pi < river->spline.points.size(); ++pi) {
                    const auto& pt = river->spline.points[pi];
                    Water::WaterRiverPoint wrp;
                    wrp.position = pt.position;
                    wrp.tangentIn = pt.tangentIn;
                    wrp.tangentOut = pt.tangentOut;
                    wrp.width = (std::max)(pt.userData1, 0.25f);
                    wrp.depth = (std::max)(pt.userData2, 0.1f);
                    if (pi < river->hydraulics.size()) {
                        wrp.discharge = river->hydraulics[pi].discharge;
                        wrp.flowSpeed = river->hydraulics[pi].flowSpeed;
                        wrp.froude = river->hydraulics[pi].froude;
                        wrp.foamPotential = river->hydraulics[pi].foamPotential;
                    }
                    riverV4.riverPoints.push_back(wrp);
                }
                uint64_t newRiverId = 0;
                if (ww.createBody(riverV4, newRiverId).ok) publishedBodies.push_back(newRiverId);
            }
            changed = true;
        }
        removeStaleWaterBodies(ownershipPrefix, publishedBodies);
        return changed;
    }

    void RiverSplineOutputNode::drawContent() {
        bool edited = false;
        edited |= ImGui::SliderFloat("Min Width", &minimumWidth, 0.1f, 25.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Max Width", &maximumWidth, minimumWidth, 100.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Depth Scale", &depthScale, 0.01f, 1.0f, "%.2f");
        edited |= ImGui::SliderInt("Min Points", &minimumSplinePoints, 2, 128);
        edited |= ImGui::SliderInt("Point Spacing", &pointSpacing, 1, 32);
        edited |= ImGui::SliderInt("Max Rivers", &maximumRivers, 1, 128);
        edited |= ImGui::Checkbox("Generate Water Mesh", &generateWaterMeshes);
        ImGui::TextDisabled("Owned rivers: %d", static_cast<int>(generatedRiverIds.size()));
        ImGui::TextDisabled("Width also capped by terrain and path length");
        if (edited) dirty = true;
    }

    const char* RiverLakeEasyNode::getPresetName(RiverLakePreset value) {
        switch (value) {
            case RiverLakePreset::TemperateValleys: return "Temperate Valleys";
            case RiverLakePreset::AlpineSnowmelt: return "Alpine Snowmelt";
            case RiverLakePreset::AridCanyons: return "Arid Canyons";
            case RiverLakePreset::TropicalDrainage: return "Tropical Drainage";
            case RiverLakePreset::BroadLowlands: return "Broad Lowlands";
            default: return "Temperate Valleys";
        }
    }

    NodeSystem::PinValue RiverLakeEasyNode::compute(
        int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto precipitation = getHeightInput(1, ctx);
        if (outputIndex == 1) {
            if (!precipitation.isValid()) return NodeSystem::PinValue{};
            bool snowmeltSource = false;
            if (NodeSystem::GraphBase* graph = ctx.getGraph()) {
                for (const auto& link : graph->links) {
                    if (link.endPinId == inputs[1].id) {
                        snowmeltSource = dynamic_cast<SnowClimateNode*>(
                            graph->getPinOwner(link.startPinId)) != nullptr;
                        break;
                    }
                }
            }
            if (!snowmeltSource) return NodeSystem::PinValue{precipitation};

            // SnowClimate publishes meltwater, not total precipitation. Blend
            // it additively over a preset climate baseline instead of treating
            // zero melt as zero rainfall across the whole catchment.
            float baseline = 0.75f, meltGain = 1.25f;
            switch (preset) {
                case RiverLakePreset::AlpineSnowmelt: baseline = 0.25f; meltGain = 2.25f; break;
                case RiverLakePreset::AridCanyons: baseline = 0.35f; meltGain = 0.65f; break;
                case RiverLakePreset::TropicalDrainage: baseline = 1.0f; meltGain = 0.5f; break;
                case RiverLakePreset::BroadLowlands: baseline = 0.85f; meltGain = 0.75f; break;
                default: break;
            }
            auto waterInput = createMaskOutput(precipitation.width, precipitation.height);
            for (size_t index = 0; index < precipitation.pixelCount(); ++index) {
                (*waterInput.data)[index] = clampValue(
                    baseline + (*precipitation.data)[index] * meltGain, 0.001f, 4.0f);
            }
            return NodeSystem::PinValue{waterInput};
        }
        if (!height.isValid()) {
            ctx.addError(id, "River & Lake (Easy) requires a height input");
            return NodeSystem::PinValue{};
        }
        if (expertOverrides) return NodeSystem::PinValue{height};

        struct PresetValues {
            float rainfallMmH, runoff, catchmentAreaM2, lakeDepthM, lakeAreaM2;
            float widthCoefficient, roughness;
            int minimumBranchCells, maximumRivers, maximumLakes;
            bool includeClosedBasins;
        } values{};
        switch (preset) {
            case RiverLakePreset::AlpineSnowmelt:
                values = {18.0f, 0.65f, 2500.0f, 0.15f, 180.0f, 3.8f, 0.045f, 7, 28, 48, true};
                break;
            case RiverLakePreset::AridCanyons:
                values = {8.0f, 0.12f, 30000.0f, 0.45f, 2500.0f, 2.8f, 0.042f, 12, 12, 12, false};
                break;
            case RiverLakePreset::TropicalDrainage:
                values = {90.0f, 0.75f, 1800.0f, 0.08f, 120.0f, 5.5f, 0.050f, 6, 40, 64, true};
                break;
            case RiverLakePreset::BroadLowlands:
                values = {35.0f, 0.45f, 9000.0f, 0.08f, 500.0f, 6.0f, 0.055f, 10, 20, 48, true};
                break;
            case RiverLakePreset::TemperateValleys:
            default:
                values = {25.0f, 0.35f, 5000.0f, 0.10f, 250.0f, 4.5f, 0.035f, 8, 24, 48, true};
                break;
        }

        const float amount = clampValue(waterAmount, 0.0f, 1.0f);
        const float waterFactor = std::exp2((amount - 0.5f) * 2.0f); // 0.5x .. 2x
        NodeSystem::GraphBase* graph = ctx.getGraph();
        const auto nodeById = [graph](uint32_t nodeId) -> NodeSystem::NodeBase* {
            return graph && nodeId != 0 ? graph->getNode(nodeId) : nullptr;
        };
        if (auto* watershed = dynamic_cast<WatershedAnalysisNode*>(nodeById(watershedNodeId))) {
            // Accumulation represents physical contributing area. Storm strength
            // belongs in Hydraulics, otherwise rainfall would be counted twice.
            watershed->rainfall = 1.0f;
        }
        if (auto* network = dynamic_cast<RiverNetworkNode*>(nodeById(networkNodeId))) {
            network->minimumCatchmentAreaSquareMeters = (std::max)(
                values.catchmentAreaM2 / std::pow(waterFactor, 0.75f), 25.0f);
            network->minimumBranchLength = values.minimumBranchCells;
        }
        if (auto* lake = dynamic_cast<LakeBasinNode*>(nodeById(lakeBasinNodeId))) {
            lake->minimumDepthMeters = (std::max)(values.lakeDepthM / std::sqrt(waterFactor), 0.02f);
            lake->minimumAreaSquareMeters = (std::max)(values.lakeAreaM2 / waterFactor, 4.0f);
            lake->maximumLakes = values.maximumLakes;
            lake->includeClosedBasins = values.includeClosedBasins;
        }
        if (auto* hydraulics = dynamic_cast<RiverHydraulicsNode*>(nodeById(hydraulicsNodeId))) {
            hydraulics->rainfallMillimetersPerHour = values.rainfallMmH * waterFactor;
            hydraulics->runoffCoefficient = clampValue(values.runoff *
                (0.80f + amount * 0.40f), 0.0f, 1.0f);
            hydraulics->dischargeScale = 1.0f;
            hydraulics->widthCoefficient = values.widthCoefficient * std::pow(waterFactor, 0.18f);
            hydraulics->manningRoughness = values.roughness;
        }
        if (auto* carve = dynamic_cast<RiverBedCarveNode*>(nodeById(carveNodeId))) {
            carve->maximumDepth = 0.65f * std::pow(waterFactor, 0.30f);
            carve->bankSoftness = preset == RiverLakePreset::AridCanyons ? 0.45f : 0.68f;
        }
        if (auto* spline = dynamic_cast<RiverSplineOutputNode*>(nodeById(splineOutputNodeId))) {
            spline->maximumRivers = values.maximumRivers;
            spline->generateWaterMeshes = generateWaterMeshes;
        }
        if (auto* lakeOutput = dynamic_cast<LakeSurfaceOutputNode*>(nodeById(lakeOutputNodeId))) {
            lakeOutput->maximumGeneratedLakes = values.maximumLakes;
            lakeOutput->generateWaterMeshes = generateWaterMeshes;
        }
        return NodeSystem::PinValue{height};
    }

    void RiverLakeEasyNode::drawContent() {
        bool edited = false;
        if (ImGui::BeginCombo("Preset", getPresetName(preset))) {
            for (int i = 0; i <= static_cast<int>(RiverLakePreset::BroadLowlands); ++i) {
                const auto candidate = static_cast<RiverLakePreset>(i);
                const bool selected = candidate == preset;
                if (ImGui::Selectable(getPresetName(candidate), selected)) {
                    preset = candidate;
                    edited = true;
                }
                if (selected) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        edited |= ImGui::SliderFloat("Water Amount", &waterAmount, 0.0f, 1.0f, "%.2f");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Jointly controls storm discharge, source catchment size, lake acceptance and channel scale");
        }
        edited |= ImGui::Checkbox("Generate Water Meshes", &generateWaterMeshes);
        edited |= ImGui::Checkbox("Expert Overrides", &expertOverrides);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Stop preset writes so detailed River/Lake values can be edited independently");
        }
        if (expertOverrides) ImGui::TextDisabled("Preset writes paused; detailed controls are authoritative");
        ImGui::TextDisabled("Expand this layer for full expert controls");
        ImGui::TextDisabled("Physical area + Manning + lake spill workflow");
        if (edited) dirty = true;
    }

    NodeSystem::PinValue TerrainFieldsOutputNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        (void)outputIndex;
        auto* tctx = getTerrainContext(ctx);
        if (!tctx || !tctx->terrain) {
            ctx.addError(id, "Terrain Fields Output requires terrain context");
            return NodeSystem::PinValue{};
        }
        static const std::array<const char*, 36> names = {
            "terrain.slope", "terrain.concavity", "terrain.convexity", "terrain.valley", "terrain.wetness",
            "biome.forest", "biome.grass", "biome.rock", "biome.alpine",
            "hydrology.accumulation", "hydrology.direction", "hydrology.basins",
            "hydrology.channels", "hydrology.stream_order", "hydrology.sources", "hydrology.river_bed",
            "hydrology.lake_mask", "hydrology.lake_depth", "hydrology.lake_level",
            "hydrology.lake_shoreline", "hydrology.lake_spill", "hydrology.lake_id",
            "hydrology.catchment_area", "hydrology.river_discharge", "hydrology.river_width",
            "hydrology.river_depth", "hydrology.river_speed", "hydrology.river_level",
            "hydrology.river_froude", "hydrology.river_foam",
            "erosion.wear", "erosion.deposits",
            "geology.hardness", "geology.permeability", "geology.fracture", "geology.id"
        };
        const size_t expected = static_cast<size_t>(tctx->terrain->heightmap.width) *
            tctx->terrain->heightmap.height;
        for (int inputIndex = 0; inputIndex < static_cast<int>(names.size()); ++inputIndex) {
            const auto field = getHeightInput(inputIndex, ctx);
            if (field.isValid() && field.data && field.data->size() == expected) {
                tctx->terrain->analysisFields[names[static_cast<size_t>(inputIndex)]] = field.data;
            }
        }
        return NodeSystem::PinValue{};
    }

    bool PublishFieldNode::isReservedFieldName(const std::string& candidate) {
        // Mirrors the canonical Terrain Fields and Road Fields publishers.
        // These are measurements with a fixed meaning; an authored composition
        // must not be able to take one over.
        static const std::array<const char*, 42> reserved = {
            "terrain.slope", "terrain.concavity", "terrain.convexity", "terrain.valley", "terrain.wetness",
            "biome.forest", "biome.grass", "biome.rock", "biome.alpine",
            "hydrology.accumulation", "hydrology.direction", "hydrology.basins",
            "hydrology.channels", "hydrology.stream_order", "hydrology.sources", "hydrology.river_bed",
            "hydrology.lake_mask", "hydrology.lake_depth", "hydrology.lake_level",
            "hydrology.lake_shoreline", "hydrology.lake_spill", "hydrology.lake_id",
            "hydrology.catchment_area", "hydrology.river_discharge", "hydrology.river_width",
            "hydrology.river_depth", "hydrology.river_speed", "hydrology.river_level",
            "hydrology.river_froude", "hydrology.river_foam",
            "erosion.wear", "erosion.deposits",
            "geology.hardness", "geology.permeability", "geology.fracture", "geology.id",
            "infrastructure.road_core", "infrastructure.shoulder",
            "infrastructure.cut", "infrastructure.fill",
            "infrastructure.foliage_exclusion", "infrastructure.ditch"
        };
        return std::find_if(reserved.begin(), reserved.end(),
            [&](const char* name) { return candidate == name; }) != reserved.end();
    }

    std::string PublishFieldNode::effectiveFieldName() const {
        std::string normalized;
        normalized.reserve(fieldName.size() + 5);
        for (const char raw : fieldName) {
            const unsigned char c = static_cast<unsigned char>(raw);
            if (std::isalnum(c)) normalized += static_cast<char>(std::tolower(c));
            else if (raw == '.' || raw == '_') normalized += raw;
            else if (!normalized.empty() && normalized.back() != '_') normalized += '_';
        }
        while (!normalized.empty() && (normalized.back() == '_' || normalized.back() == '.'))
            normalized.pop_back();
        while (!normalized.empty() && (normalized.front() == '_' || normalized.front() == '.'))
            normalized.erase(normalized.begin());
        if (normalized.empty()) return {};
        // A namespace keeps authored masks visibly separate from measured fields
        // in every list that shows both.
        if (normalized.find('.') == std::string::npos) normalized = "mask." + normalized;
        return normalized;
    }

    NodeSystem::PinValue PublishFieldNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        (void)outputIndex;
        lastPublishedName.clear();
        lastPublishSucceeded = false;
        lastPublishError.clear();

        auto* tctx = getTerrainContext(ctx);
        if (!tctx || !tctx->terrain) {
            lastPublishError = "no terrain context";
            ctx.addError(id, "Publish Field requires terrain context");
            return NodeSystem::PinValue{};
        }

        const std::string target = effectiveFieldName();
        if (target.empty()) {
            lastPublishError = "field name is empty";
            ctx.addError(id, "Publish Field needs a name");
            return NodeSystem::PinValue{};
        }
        if (isReservedFieldName(target)) {
            lastPublishError = "'" + target + "' is a measured field";
            ctx.addError(id, "Publish Field cannot overwrite the measured field '" + target +
                             "' - choose another name");
            return NodeSystem::PinValue{};
        }

        const size_t expected = static_cast<size_t>(tctx->terrain->heightmap.width) *
                                static_cast<size_t>(tctx->terrain->heightmap.height);
        const auto field = getHeightInput(0, ctx);
        if (!field.isValid() || !field.data) {
            lastPublishError = "input not connected";
            ctx.addError(id, "Publish Field has no input field");
            return NodeSystem::PinValue{};
        }
        if (field.data->size() != expected) {
            // Size mismatch is not a warning to swallow: the scatter shader falls
            // back to its neutral value for a field of the wrong length, which
            // reads as "mask off" rather than as an error.
            lastPublishError = "input is " + std::to_string(field.data->size()) +
                               " samples, terrain field grid is " + std::to_string(expected);
            ctx.addError(id, "Publish Field input does not match the terrain field grid");
            return NodeSystem::PinValue{};
        }

        tctx->terrain->analysisFields[target] = field.data;
        lastPublishedName = target;
        lastPublishSucceeded = true;
        return NodeSystem::PinValue{};
    }

    void PublishFieldNode::drawContent() {
        char nameBuffer[128] = {};
        std::strncpy(nameBuffer, fieldName.c_str(), sizeof(nameBuffer) - 1);
        if (ImGui::InputText("Field Name", nameBuffer, sizeof(nameBuffer))) {
            fieldName = nameBuffer;
            dirty = true;
        }
        const std::string effective = effectiveFieldName();
        if (effective.empty()) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "Name is empty");
        } else if (effective != fieldName) {
            ImGui::TextDisabled("Publishes as: %s", effective.c_str());
        }
        if (lastPublishSucceeded) {
            ImGui::TextColored(ImVec4(0.42f, 0.82f, 0.60f, 1.0f), "Published %s",
                               lastPublishedName.c_str());
        } else if (!lastPublishError.empty()) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "Not published: %s",
                               lastPublishError.c_str());
        } else {
            ImGui::TextDisabled("Not evaluated yet");
        }
        ImGui::TextDisabled("Usable as a scatter density/exclusion mask");
    }

    void PublishFieldNode::serializeToJson(nlohmann::json& j) const {
        TerrainNodeBase::serializeToJson(j);
        j["fieldName"] = fieldName;
    }

    void PublishFieldNode::deserializeFromJson(const nlohmann::json& j) {
        TerrainNodeBase::deserializeFromJson(j);
        fieldName = j.value("fieldName", fieldName);
    }

    NodeSystem::PinValue BiomeComposerNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        // getMaskInput, not getHeightInput. All four of these pins declare
        // acceptImageSemantic(PhysicalScalar) with the note "normalize at
        // getMaskInput()" -- but this consumer read them raw and clamped to
        // 0-1, so the promised normalization never ran.
        //
        // It matters for Wetness above all, because the standard setup wires
        // Flow.Discharge into it: drainage area in m2, or m3/s when Hydraulic
        // Erosion is connected. Heavy tailed by construction -- a hillslope
        // sits near 1 while a trunk channel reaches six figures -- so clamping
        // it put 98% of the terrain at 0.0 and every channel at a saturated
        // 1.0. moistureSuitability is a smoothstep across forestMoisture +-
        // transition, and a field with no midrange turns that smoothstep into
        // a STEP at the channel edge: the forest mask broke along the river
        // line instead of grading away from it (user report, 2026-08-30).
        //
        // asMaskField() already handles exactly this: it detects the heavy tail
        // (by unit, or max/mean > 32) and normalizes logarithmically, which is
        // what gives moisture a usable gradient out of the drainage network.
        // For a field that is already Mask-semantic it returns the input
        // untouched, so Slope/Valley/Exposure from Terrain Analysis are
        // unchanged.
        const auto slopeInput = getMaskInput(1, ctx);
        const auto valleyInput = getMaskInput(2, ctx);
        const auto wetnessInput = getMaskInput(3, ctx);
        const auto exposureInput = getMaskInput(4, ctx);
        if (!height.isValid() || height.width < 2 || height.height < 2) {
            ctx.addError(id, "Biome Composer requires a valid height input");
            return NodeSystem::PinValue{};
        }
        const auto matches = [&](const NodeSystem::Image2DData& image) {
            return !image.isValid() || (image.channels == 1 && image.width == height.width && image.height == height.height);
        };
        if (!matches(slopeInput) || !matches(valleyInput) || !matches(wetnessInput) || !matches(exposureInput)) {
            ctx.addError(id, "Biome Composer inputs must have matching resolutions");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const size_t pixelCount = static_cast<size_t>(w) * h;
        std::array<NodeSystem::Image2DData, 5> result = {
            createMaskOutput(w, h), createMaskOutput(w, h), createMaskOutput(w, h), createMaskOutput(w, h),
            NodeSystem::Image2DData{}
        };
        result[4].data = std::make_shared<std::vector<float>>(pixelCount * 4u, 0.0f);
        result[4].width = w;
        result[4].height = h;
        result[4].channels = 4;
        result[4].semantic = NodeSystem::ImageSemantic::Mask;

        float minimumHeight = (std::numeric_limits<float>::max)();
        float maximumHeight = (std::numeric_limits<float>::lowest)();
        for (float value : *height.data) {
            minimumHeight = (std::min)(minimumHeight, value);
            maximumHeight = (std::max)(maximumHeight, value);
        }
        const float heightRange = (std::max)(maximumHeight - minimumHeight, 1e-6f);
        auto* tctx = getTerrainContext(ctx);
        const float heightScale = tctx ? (std::max)(tctx->scale_y, 0.1f) : 1.0f;
        const auto biomeMetric = tctx
            ? TerrainFieldMath::makeFieldMetric(tctx->scale_xz, heightScale, w)
            : TerrainFieldMath::makeFieldMetric(static_cast<float>((std::max)(w - 1, 1)), 1.0f, w);
        const auto smoothRange = [](float edge, float width, float value) {
            const float lo = edge - width;
            const float hi = edge + width;
            const float t = clampValue((value - lo) / (std::max)(hi - lo, 1e-6f), 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
        };

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t index = static_cast<size_t>(y) * w + x;
                const float elevation = clampValue(((*height.data)[index] - minimumHeight) / heightRange, 0.0f, 1.0f);

                // A wired Slope pin and the local fallback must classify the
                // same pixel identically, or connecting Terrain Analysis would
                // silently restyle the biome.
                const float slope = slopeInput.isValid()
                    ? clampValue((*slopeInput.data)[index], 0.0f, 1.0f)
                    : TerrainFieldMath::slope01(TerrainFieldMath::gradientAt(
                        *height.data, w, h, x, y, biomeMetric));
                const float valley = valleyInput.isValid()
                    ? clampValue((*valleyInput.data)[index], 0.0f, 1.0f) : 0.0f;
                const float wetness = wetnessInput.isValid()
                    ? clampValue((*wetnessInput.data)[index], 0.0f, 1.0f)
                    : clampValue(0.20f + valley * 0.60f + (1.0f - slope) * 0.20f, 0.0f, 1.0f);
                const float exposure = exposureInput.isValid()
                    ? clampValue((*exposureInput.data)[index], 0.0f, 1.0f) : 0.5f;

                const float rockMask = smoothRange(rockSlope, transition, slope);
                const float alpineMask = smoothRange(alpineLine, transition, elevation);
                const float belowForestCeiling = 1.0f - smoothRange(forestCeiling, transition, elevation);
                const float moistureSuitability = smoothRange(forestMoisture, transition, wetness);
                const float sunRetention = 1.0f - exposureDrying * exposure;

                float forest = belowForestCeiling * moistureSuitability * sunRetention *
                    (0.70f + valley * 0.55f) * (1.0f - rockMask) * (1.0f - alpineMask) * 1.45f;
                float grass = (0.45f + (1.0f - moistureSuitability) * 0.60f) *
                    (0.75f + (1.0f - valley) * 0.25f) * (1.0f - rockMask) * (1.0f - alpineMask);
                float rock = (0.015f + rockMask * 2.8f) * (1.0f - alpineMask * 0.25f);
                float alpine = alpineMask * (1.15f + elevation) * (1.0f - rockMask * 0.35f);

                const float total = (std::max)(forest + grass + rock + alpine, 1e-6f);
                forest /= total; grass /= total; rock /= total; alpine /= total;
                (*result[0].data)[index] = forest;
                (*result[1].data)[index] = grass;
                (*result[2].data)[index] = rock;
                (*result[3].data)[index] = alpine;
                const size_t packed = index * 4u;
                (*result[4].data)[packed + 0u] = forest;
                (*result[4].data)[packed + 1u] = grass;
                (*result[4].data)[packed + 2u] = rock;
                (*result[4].data)[packed + 3u] = alpine;
            }
        }

        for (int i = 0; i < 5; ++i) ctx.setCachedValue(id, i, result[static_cast<size_t>(i)]);
        return (outputIndex >= 0 && outputIndex < 5)
            ? NodeSystem::PinValue{result[static_cast<size_t>(outputIndex)]}
            : NodeSystem::PinValue{};
    }

    const char* BiomeComposerNode::getPresetName(BiomeClimatePreset value) {
        switch (value) {
            case BiomeClimatePreset::Custom: return "Custom";
            case BiomeClimatePreset::TemperateMixed: return "Temperate Mixed";
            case BiomeClimatePreset::LushValleys: return "Lush Valleys";
            case BiomeClimatePreset::AlpineTundra: return "Alpine Tundra";
            case BiomeClimatePreset::AridHighlands: return "Arid Highlands";
            case BiomeClimatePreset::BorealMountains: return "Boreal Mountains";
            default: return "Custom";
        }
    }

    void BiomeComposerNode::applyPreset(BiomeClimatePreset value) {
        preset = value;
        switch (value) {
            case BiomeClimatePreset::TemperateMixed:
                forestCeiling = 0.72f; alpineLine = 0.68f; forestMoisture = 0.32f;
                rockSlope = 0.48f; transition = 0.10f; exposureDrying = 0.30f;
                break;
            case BiomeClimatePreset::LushValleys:
                forestCeiling = 0.84f; alpineLine = 0.86f; forestMoisture = 0.20f;
                rockSlope = 0.58f; transition = 0.14f; exposureDrying = 0.10f;
                break;
            case BiomeClimatePreset::AlpineTundra:
                forestCeiling = 0.52f; alpineLine = 0.58f; forestMoisture = 0.38f;
                rockSlope = 0.42f; transition = 0.08f; exposureDrying = 0.42f;
                break;
            case BiomeClimatePreset::AridHighlands:
                forestCeiling = 0.48f; alpineLine = 0.88f; forestMoisture = 0.72f;
                rockSlope = 0.34f; transition = 0.11f; exposureDrying = 0.88f;
                break;
            case BiomeClimatePreset::BorealMountains:
                forestCeiling = 0.67f; alpineLine = 0.64f; forestMoisture = 0.27f;
                rockSlope = 0.45f; transition = 0.09f; exposureDrying = 0.22f;
                break;
            case BiomeClimatePreset::Custom:
            default:
                break;
        }
        dirty = true;
    }

    void BiomeComposerNode::drawContent() {
        bool edited = false;
        if (ImGui::BeginCombo("Preset", getPresetName(preset))) {
            for (int i = 0; i <= static_cast<int>(BiomeClimatePreset::BorealMountains); ++i) {
                const auto value = static_cast<BiomeClimatePreset>(i);
                const bool selected = value == preset;
                if (ImGui::Selectable(getPresetName(value), selected)) {
                    applyPreset(value);
                }
                if (selected) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        edited |= ImGui::SliderFloat("Forest Ceiling", &forestCeiling, 0.0f, 1.0f, "%.2f");
        edited |= ImGui::SliderFloat("Alpine Line", &alpineLine, 0.0f, 1.0f, "%.2f");
        edited |= ImGui::SliderFloat("Forest Moisture", &forestMoisture, 0.0f, 1.0f, "%.2f");
        edited |= ImGui::SliderFloat("Rock Slope", &rockSlope, 0.0f, 1.0f, "%.2f");
        edited |= ImGui::SliderFloat("Transition", &transition, 0.01f, 0.35f, "%.2f");
        edited |= ImGui::SliderFloat("Exposure Drying", &exposureDrying, 0.0f, 1.0f, "%.2f");
        ImGui::TextDisabled("RGBA: Forest / Grass / Rock / Alpine");
        ImGui::TextDisabled("Outputs always sum to 1.0");
        if (edited) {
            preset = BiomeClimatePreset::Custom;
            dirty = true;
        }
    }

    namespace {
        // Offered when no terrain has published anything yet, so the picker is
        // not empty before the first graph evaluation. These are the fields a
        // stock terrain graph tends to publish -- a suggestion, not the truth.
        const std::array<const char*, 14> kFoliageFieldFallback = {
            "biome.forest", "biome.grass", "biome.rock", "biome.alpine",
            "terrain.slope", "terrain.concavity", "terrain.convexity", "terrain.valley",
            "terrain.wetness", "hydrology.channels", "hydrology.lake_mask",
            "hydrology.lake_shoreline", "hydrology.river_foam",
            "infrastructure.foliage_exclusion"
        };

        // What the live terrains ACTUALLY publish, merged across them and sorted.
        //
        // This used to be a fixed 13-name list, which had two failures pulling in
        // opposite directions: it offered names the terrain does not carry (the
        // mask then resolves to the shader's neutral fallback and silently does
        // nothing), and it could not offer a name a Publish Field node created,
        // so an authored mask was unselectable from the panel that needs it.
        std::vector<std::string> availableFoliageFields() {
            std::vector<std::string> fields;
            for (const auto& terrain : TerrainManager::getInstance().getTerrains()) {
                const size_t expected = static_cast<size_t>(terrain.heightmap.width) *
                                        static_cast<size_t>(terrain.heightmap.height);
                for (const auto& [name, data] : terrain.analysisFields) {
                    // Wrong-sized data is what resolveField rejects at scatter
                    // time, so offering it would name a mask that cannot work.
                    if (name.empty() || !data || data->size() != expected) continue;
                    fields.push_back(name);
                }
            }
            std::sort(fields.begin(), fields.end());
            fields.erase(std::unique(fields.begin(), fields.end()), fields.end());
            if (fields.empty()) {
                for (const char* name : kFoliageFieldFallback) fields.emplace_back(name);
            }
            return fields;
        }

        bool drawFoliageFieldPicker(const char* label, std::string& value) {
            const char* preview = value.empty() ? "<none>" : value.c_str();
            bool changed = false;
            if (ImGui::BeginCombo(label, preview)) {
                if (ImGui::Selectable("<none>", value.empty())) {
                    value.clear();
                    changed = true;
                }
                if (value.empty()) ImGui::SetItemDefaultFocus();

                const auto fields = availableFoliageFields();
                bool valueIsLive = value.empty();
                for (const auto& field : fields) {
                    const bool selected = value == field;
                    valueIsLive = valueIsLive || selected;
                    if (ImGui::Selectable(field.c_str(), selected)) {
                        value = field;
                        changed = true;
                    }
                    if (selected) ImGui::SetItemDefaultFocus();
                }
                // An authored name that no terrain publishes stays selectable so
                // it is not silently dropped on the next edit -- but it is marked,
                // because as it stands it masks nothing.
                if (!valueIsLive) {
                    ImGui::Separator();
                    ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f),
                                       "%s - not published", value.c_str());
                    ImGui::TextDisabled("Publish it from the terrain graph, or pick another");
                }
                ImGui::EndCombo();
            }
            return changed;
        }

        float defaultFoliageAssetHeight(const std::string& densityField) {
            return FoliageAssets::defaultTargetHeight(densityField);
        }

        void applyFoliageAssetRefSettings(const FoliageLayerNode::AssetRef& ref,
                                          ScatterSource& source) {
            FoliageAssets::configurePlacement(source, ref.targetHeight, ref.heightVariation,
                                              ref.alignToNormal, ref.normalInfluence,
                                              ref.yOffsetMin, ref.yOffsetMax);
            source.weight = (std::max)(0.0f, ref.weight);
        }

        void captureFoliageLibrarySources(FoliageLayerNode& layer, const InstanceGroup& group) {
            std::vector<FoliageLayerNode::AssetRef> captured;
            for (const auto& source : group.sources) {
                if (source.asset_relative_path.empty()) continue;
                FoliageLayerNode::AssetRef ref;
                ref.id = source.asset_id;
                ref.name = source.name;
                ref.relativeEntryPath = source.asset_relative_path;
                ref.weight = source.weight;
                ref.alignToNormal = source.settings.align_to_normal;
                ref.normalInfluence = source.settings.normal_influence;
                ref.yOffsetMin = source.settings.y_offset_min;
                ref.yOffsetMax = source.settings.y_offset_max;
                if (source.has_local_bbox) {
                    const float sourceHeight = source.local_bbox.max.y - source.local_bbox.min.y;
                    const float scaleMin = source.settings.scale_min;
                    const float scaleMax = source.settings.scale_max;
                    const float centerScale = (scaleMin + scaleMax) * 0.5f;
                    if (sourceHeight > 1e-5f && centerScale > 0.0f) {
                        ref.targetHeight = sourceHeight * centerScale;
                        ref.heightVariation = clampValue(
                            (scaleMax - scaleMin) / (scaleMax + scaleMin), 0.0f, 0.95f);
                    }
                }
                captured.push_back(std::move(ref));
            }
            layer.assetSources = std::move(captured);
        }

        bool synchronizeFoliageLibrarySources(
            const std::vector<FoliageLayerNode::AssetRef>& assetSources,
            InstanceGroup& group) {
            std::vector<ScatterSource> synchronized;
            synchronized.reserve(group.sources.size() + assetSources.size());
            // Scene-object sources are owned by the same group but are outside
            // the Asset Library picker. Preserve them byte-for-byte.
            for (auto& source : group.sources) {
                if (source.asset_relative_path.empty()) synchronized.push_back(std::move(source));
            }

            bool allLoaded = true;
            for (const auto& ref : assetSources) {
                if (ref.relativeEntryPath.empty()) continue;
                auto existing = std::find_if(group.sources.begin(), group.sources.end(),
                    [&](const ScatterSource& source) {
                        return source.asset_relative_path == ref.relativeEntryPath;
                    });
                ScatterSource source;
                if (existing != group.sources.end()) {
                    source = std::move(*existing);
                } else {
                    std::string error;
                    if (!FoliageAssets::loadScatterSource(ref.relativeEntryPath, ref.name,
                                                          ref.weight, source, &error)) {
                        allLoaded = false;
                        continue;
                    }
                }
                source.asset_id = ref.id.empty() ? source.asset_id : ref.id;
                source.name = ref.name.empty() ? source.name : ref.name;
                applyFoliageAssetRefSettings(ref, source);
                synchronized.push_back(std::move(source));
            }

            group.sources = std::move(synchronized);
            group.brush_settings.use_global_settings = false;
            group.source_bvh.reset();
            group.source_triangles_ptr.reset();
            group.blas_id = -1;
            group.gpu_dirty = true;
            return allLoaded;
        }

        // adoptSourceMode: the node is BINDING to this group for the first time and
        // has no authored Source mode of its own, so infer one from what the group
        // actually holds. Every other caller is a per-frame mirror of the live
        // group and must leave the mode alone.
        //
        // It used to be inferred unconditionally, which made a measurement ("does
        // this group hold asset sources right now?") outrank a user decision
        // ("author this layer from the Asset Library"). Emptying a layer then
        // flipped Source back to Scene Layer on the next frame and took the asset
        // picker with it -- and the picker is the only way to put assets back, so
        // the layer was stuck with scene objects as its only option.
        void captureFoliageGroupSettings(FoliageLayerNode& layer, const InstanceGroup& group,
                                         bool adoptSourceMode = false) {
            const auto& settings = group.brush_settings;
            layer.instanceGroupId = group.id;
            layer.instanceGroupName = group.name;
            layer.densityMultiplier = settings.density;
            layer.targetCount = settings.target_count;
            layer.seed = settings.seed;
            layer.minimumDistance = settings.min_distance;
            layer.maximumSlopeDegrees = settings.slope_max;
            layer.minimumHeight = settings.height_min;
            layer.maximumHeight = settings.height_max;
            layer.edgeMargin = settings.edge_margin;
            layer.densityField = settings.density_mask_attribute;
            layer.exclusionField = settings.exclusion_mask_attribute;
            layer.exclusionThreshold = settings.exclusion_threshold;
            layer.scaleField = settings.scale_mask_attribute;
            layer.scaleFieldInfluence = settings.scale_mask_influence;
            layer.settingsCaptured = true;
            
            if (adoptSourceMode) {
                layer.useAssetLibrary = false;
                for (const auto& src : group.sources) {
                    if (!src.asset_relative_path.empty()) {
                        layer.useAssetLibrary = true;
                        break;
                    }
                }
            }
        }

        void applyFoliageGroupSettings(const FoliageLayerNode& layer, InstanceGroup& group) {
            auto& settings = group.brush_settings;
            settings.density = clampValue(layer.densityMultiplier, 0.0f, 10000.0f);
            settings.target_count = clampValue(layer.targetCount, 0, 10000000);
            settings.seed = layer.seed;
            settings.min_distance = clampValue(layer.minimumDistance, 0.0f, 1000.0f);
            settings.slope_max = clampValue(layer.maximumSlopeDegrees, 0.0f, 90.0f);
            settings.height_min = (std::min)(layer.minimumHeight, layer.maximumHeight);
            settings.height_max = (std::max)(layer.minimumHeight, layer.maximumHeight);
            settings.edge_margin = clampValue(layer.edgeMargin, -1.0f, 100000.0f);
            settings.density_mask_attribute = layer.densityField;
            settings.exclusion_mask_attribute = layer.exclusionField;
            settings.exclusion_threshold = clampValue(layer.exclusionThreshold, 0.0f, 1.0f);
            settings.scale_mask_attribute = layer.scaleField;
            settings.scale_mask_influence = clampValue(layer.scaleFieldInfluence, 0.0f, 1.0f);
            group.gpu_dirty = true;
        }
    }

    NodeSystem::PinValue FoliageLayerNode::compute(
        int outputIndex, NodeSystem::EvaluationContext& ctx) {
        (void)outputIndex;
        const InstanceGroup* liveGroup = instanceGroupId >= 0
            ? InstanceManager::getInstance().getGroup(instanceGroupId) : nullptr;
        if (!liveGroup && !instanceGroupName.empty()) {
            liveGroup = InstanceManager::getInstance().findGroupByName(instanceGroupName);
        }
        if (liveGroup && !liveGroup->transient) {
            captureFoliageGroupSettings(*this, *liveGroup);
            if (useAssetLibrary) captureFoliageLibrarySources(*this, *liveGroup);
        }
        std::string resolvedBiome = assetBiome;
        if (resolvedBiome.empty() || resolvedBiome == "Auto") {
            if (auto* graph = ctx.getGraph()) {
                for (const auto& graphNode : graph->nodes) {
                    if (const auto* composer = dynamic_cast<const BiomeComposerNode*>(graphNode.get())) {
                        resolvedBiome = BiomeComposerNode::getPresetName(composer->preset);
                        break;
                    }
                }
            }
        }
        nlohmann::json assets = nlohmann::json::array();
        for (const auto& asset : assetSources) {
            if (asset.relativeEntryPath.empty()) continue;
            assets.push_back({
                {"id", asset.id}, {"name", asset.name},
                {"relativeEntryPath", asset.relativeEntryPath},
                {"weight", (std::max)(0.0f, asset.weight)},
                {"targetHeight", (std::max)(0.0f, asset.targetHeight)},
                {"heightVariation", clampValue(asset.heightVariation, 0.0f, 0.95f)},
                {"alignToNormal", asset.alignToNormal},
                {"normalInfluence", clampValue(asset.normalInfluence, 0.0f, 1.0f)},
                {"yOffsetMin", asset.yOffsetMin},
                {"yOffsetMax", asset.yOffsetMax}
            });
        }
        const std::string resolvedGroupName = instanceGroupName.empty()
            ? (name + " Assets") : instanceGroupName;
        nlohmann::json recipe = {
            {"kind", "foliage_layer"},
            {"version", 2},
            {"group", resolvedGroupName},
            {"groupId", instanceGroupId},
            {"useAssetLibrary", useAssetLibrary},
            {"assetBiome", resolvedBiome},
            {"assets", std::move(assets)},
            {"settingsCaptured", settingsCaptured},
            {"enabled", layerEnabled},
            {"density", densityMultiplier},
            {"targetCount", targetCount},
            {"seed", seed},
            {"minimumDistance", minimumDistance},
            {"maximumSlopeDegrees", maximumSlopeDegrees},
            {"minimumHeight", minimumHeight},
            {"maximumHeight", maximumHeight},
            {"edgeMargin", edgeMargin},
            {"densityField", densityField},
            {"exclusionField", exclusionField},
            {"exclusionThreshold", exclusionThreshold},
            {"scaleField", scaleField},
            {"scaleFieldInfluence", scaleFieldInfluence}
        };
        return recipe.dump();
    }

    void FoliageLayerNode::drawContent() {
        bool edited = false;
        const char* sourceModes[] = {"Scene Layer", "Asset Library"};
        int sourceMode = useAssetLibrary ? 1 : 0;
        if (ImGui::Combo("Source", &sourceMode, sourceModes, 2)) {
            useAssetLibrary = sourceMode == 1;
            edited = true;
        }
        const InstanceGroup* boundGroup = instanceGroupId >= 0
            ? InstanceManager::getInstance().getGroup(instanceGroupId) : nullptr;
        if (!boundGroup && !instanceGroupName.empty()) {
            boundGroup = InstanceManager::getInstance().findGroupByName(instanceGroupName);
        }
        if (useAssetLibrary && boundGroup && !boundGroup->transient) {
            captureFoliageLibrarySources(*this, *boundGroup);
        }
        if (boundGroup) {
            if (!settingsCaptured) {
                const std::string authoredDensityField = densityField;
                const std::string authoredExclusionField = exclusionField;
                const std::string authoredScaleField = scaleField;
                captureFoliageGroupSettings(*this, *boundGroup, /*adoptSourceMode=*/true);
                if (!authoredDensityField.empty()) densityField = authoredDensityField;
                if (!authoredExclusionField.empty()) exclusionField = authoredExclusionField;
                if (!authoredScaleField.empty()) scaleField = authoredScaleField;
                edited = true;
            } else {
                // InstanceGroup is the source of truth. Terrain UI edits become
                // visible in the node on the very next frame.
                captureFoliageGroupSettings(*this, *boundGroup);
            }
        }
        if (!useAssetLibrary) {
            const char* groupPreview = boundGroup ? boundGroup->name.c_str()
                : (instanceGroupName.empty() ? "<select layer>" : instanceGroupName.c_str());
            if (ImGui::BeginCombo("Foliage Layer", groupPreview)) {
                for (const auto& group : InstanceManager::getInstance().getGroups()) {
                    if (group.transient) continue;
                    const bool selected = instanceGroupId == group.id ||
                        (instanceGroupId < 0 && instanceGroupName == group.name);
                    if (ImGui::Selectable(group.name.c_str(), selected)) {
                        captureFoliageGroupSettings(*this, group, /*adoptSourceMode=*/true);
                        edited = true;
                    }
                    if (selected) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
        } else {
            static const char* biomeNames[] = {
                "Auto", "Temperate Mixed", "Lush Valleys", "Alpine Tundra",
                "Arid Highlands", "Boreal Mountains"
            };
            int biomeIndex = 0;
            for (int i = 0; i < 6; ++i) if (assetBiome == biomeNames[i]) biomeIndex = i;
            if (ImGui::Combo("Biome", &biomeIndex, biomeNames, 6)) {
                assetBiome = biomeNames[biomeIndex];
                edited = true;
            }

            char searchBuffer[96] = {};
            std::strncpy(searchBuffer, assetSearch.c_str(), sizeof(searchBuffer) - 1);
            if (ImGui::InputTextWithHint("##AssetSearch", "Search recommended assets", searchBuffer,
                                         sizeof(searchBuffer))) {
                assetSearch = searchBuffer;
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("Refresh")) FoliageAssets::catalog(true);

            const auto candidates = FoliageAssets::recommendedAssets(densityField, assetBiome, assetSearch);
            const std::string addPreview = candidates.empty()
                ? "No matching assets" : "Add recommended asset...";
            if (ImGui::BeginCombo("Assets", addPreview.c_str())) {
                const size_t visibleCount = (std::min)(candidates.size(), size_t{200});
                for (size_t i = 0; i < visibleCount; ++i) {
                    const AssetRecord* asset = candidates[i];
                    if (!asset) continue;
                    const std::string path = asset->relative_entry_path.generic_string();
                    const bool selected = std::any_of(assetSources.begin(), assetSources.end(),
                        [&](const AssetRef& ref) { return ref.relativeEntryPath == path; });
                    const std::string label = asset->name + "  [" + asset->subcategory + "]";
                    if (ImGui::Selectable(label.c_str(), selected) && !selected) {
                        AssetRef ref;
                        ref.id = asset->id;
                        ref.name = asset->name;
                        ref.relativeEntryPath = path;
                        ref.targetHeight = defaultFoliageAssetHeight(densityField);
                        assetSources.push_back(std::move(ref));
                        if (instanceGroupName.empty()) instanceGroupName = name + " Assets";
                        settingsCaptured = true;
                        edited = true;
                    }
                }
                ImGui::EndCombo();
            }

            int removeAsset = -1;
            const std::string sourcesHeader = "Added Sources (" +
                std::to_string(assetSources.size()) + ")";
            const bool showSources = !assetSources.empty() &&
                ImGui::CollapsingHeader(sourcesHeader.c_str(), ImGuiTreeNodeFlags_DefaultOpen);
            if (showSources) for (int i = 0; i < static_cast<int>(assetSources.size()); ++i) {
                auto& asset = assetSources[static_cast<size_t>(i)];
                ImGui::PushID(i);
                ImGui::BeginGroup();
                int previewWidth = 0;
                int previewHeight = 0;
                const ImTextureID preview = propertyThumbnailProvider
                    ? propertyThumbnailProvider(asset.relativeEntryPath, previewWidth, previewHeight)
                    : ImTextureID{};
                const ImVec2 thumbnailSize(44.0f, 44.0f);
                if (preview) ImGui::Image(preview, thumbnailSize);
                else ImGui::Button("No\nPreview", thumbnailSize);
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                    ImGui::BeginTooltip();
                    ImGui::TextUnformatted(asset.name.c_str());
                    if (preview && previewWidth > 0 && previewHeight > 0) {
                        const float maxPreview = 240.0f;
                        const float previewScale = (std::min)(maxPreview / previewWidth,
                                                               maxPreview / previewHeight);
                        ImGui::Image(preview, ImVec2(previewWidth * previewScale,
                                                    previewHeight * previewScale));
                    } else {
                        ImGui::TextDisabled("No preview image");
                    }
                    ImGui::EndTooltip();
                }
                ImGui::SameLine();
                ImGui::BeginGroup();
                ImGui::TextUnformatted(asset.name.c_str());
                ImGui::TextDisabled("W %.2f  |  H %.2f m  |  %s",
                    asset.weight, asset.targetHeight,
                    asset.alignToNormal ? "Follow Slope" : "World Y-Up");
                if (ImGui::SmallButton("Edit")) ImGui::OpenPopup("AssetSourceEdit");
                ImGui::SameLine();
                if (ImGui::SmallButton("Remove")) removeAsset = i;
                ImGui::EndGroup();
                ImGui::EndGroup();

                if (ImGui::BeginPopup("AssetSourceEdit")) {
                    ImGui::TextUnformatted(asset.name.c_str());
                    ImGui::Separator();
                    ImGui::SetNextItemWidth(95.0f);
                    edited |= ImGui::DragFloat("Weight", &asset.weight, 0.05f, 0.0f, 100.0f, "%.2f");
                    ImGui::SetNextItemWidth(115.0f);
                    edited |= ImGui::DragFloat("Height", &asset.targetHeight,
                                               0.1f, 0.01f, 10000.0f, "%.2f m");
                    int variationPercent = static_cast<int>(std::round(asset.heightVariation * 100.0f));
                    ImGui::SetNextItemWidth(105.0f);
                    if (ImGui::SliderInt("Variation", &variationPercent, 0, 95, "%d%%")) {
                        asset.heightVariation = static_cast<float>(variationPercent) * 0.01f;
                        edited = true;
                    }
                    ImGui::SetNextItemWidth(135.0f);
                    edited |= ImGui::DragFloatRange2("Y-Off", &asset.yOffsetMin, &asset.yOffsetMax,
                                                     0.01f, -10000.0f, 10000.0f,
                                                     "Min %.2f m", "Max %.2f m");
                    if (ImGui::Checkbox("Follow Slope", &asset.alignToNormal)) {
                        if (asset.alignToNormal && asset.normalInfluence <= 0.0f) {
                            asset.normalInfluence = 1.0f;
                        }
                        edited = true;
                    }
                    if (asset.alignToNormal) {
                        ImGui::SetNextItemWidth(110.0f);
                        edited |= ImGui::SliderFloat("Influence", &asset.normalInfluence,
                                                    0.0f, 1.0f, "%.2f");
                    } else {
                        asset.normalInfluence = 0.0f;
                        ImGui::TextDisabled("Orientation: World Y-Up");
                    }
                    ImGui::EndPopup();
                }
                ImGui::Separator();
                ImGui::PopID();
            }
            if (removeAsset >= 0) {
                assetSources.erase(assetSources.begin() + removeAsset);
                edited = true;
            }
            if (assetSources.empty()) ImGui::TextDisabled("Choose one or more library assets");
        }
        edited |= ImGui::Checkbox("Enabled", &layerEnabled);
        edited |= ImGui::DragFloat("Density", &densityMultiplier, 0.05f, 0.0f, 100.0f, "%.2f");
        edited |= ImGui::DragInt("Target Count", &targetCount, 10.0f, 0, 10000000);
        edited |= ImGui::InputInt("Seed", &seed);
        edited |= ImGui::DragFloat("Min Distance", &minimumDistance, 0.05f, 0.0f, 1000.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Max Slope", &maximumSlopeDegrees, 0.0f, 90.0f, "%.1f deg");
        edited |= ImGui::DragFloatRange2("Height", &minimumHeight, &maximumHeight,
                                        0.25f, -100000.0f, 100000.0f, "Min %.2f", "Max %.2f");
        edited |= ImGui::DragFloat("Edge Margin", &edgeMargin, 0.25f, -1.0f, 100000.0f,
                                   edgeMargin < 0.0f ? "Auto (2 cells)" : "%.2f m");
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
            ImGui::SetTooltip("Keep-out band from the terrain border.\n"
                              "-1 = Auto (two heightmap cells), 0 = off.\n"
                              "Prevents instances lining the edge-falloff rim at y=0.");
        }
        ImGui::SeparatorText("Named Fields");
        edited |= drawFoliageFieldPicker("Density Field", densityField);
        edited |= drawFoliageFieldPicker("Exclusion Field", exclusionField);
        if (!exclusionField.empty()) {
            edited |= ImGui::SliderFloat("Reject At", &exclusionThreshold, 0.0f, 1.0f, "%.2f");
        }
        edited |= drawFoliageFieldPicker("Scale Field", scaleField);
        if (!scaleField.empty()) {
            edited |= ImGui::SliderFloat("Scale Influence", &scaleFieldInfluence, 0.0f, 1.0f, "%.2f");
        }
        ImGui::TextDisabled(useAssetLibrary
            ? "Assets load lazily; no scene object is created"
            : "Sources and transforms stay in InstanceGroup");
        if (edited) {
            if (useAssetLibrary && !assetSources.empty()) {
                auto& manager = InstanceManager::getInstance();
                InstanceGroup* mutableGroup = instanceGroupId >= 0
                    ? manager.getGroup(instanceGroupId) : nullptr;
                if (!mutableGroup && !instanceGroupName.empty()) {
                    mutableGroup = manager.findGroupByName(instanceGroupName);
                }
                if (!mutableGroup) {
                    if (instanceGroupName.empty()) instanceGroupName = name + " Assets";
                    instanceGroupId = manager.createGroup(instanceGroupName, std::string{}, {});
                    mutableGroup = manager.getGroup(instanceGroupId);
                }
                if (mutableGroup && !mutableGroup->transient) {
                    synchronizeFoliageLibrarySources(assetSources, *mutableGroup);
                }
            } else if (useAssetLibrary && assetSources.empty() && boundGroup) {
                // Removing the final library item from the node must remove it
                // from the shared group as well, while retaining scene sources.
                auto* mutableGroup = InstanceManager::getInstance().getGroup(boundGroup->id);
                if (mutableGroup) synchronizeFoliageLibrarySources(assetSources, *mutableGroup);
            }
            auto& manager = InstanceManager::getInstance();
            InstanceGroup* mutableGroup = instanceGroupId >= 0
                ? manager.getGroup(instanceGroupId) : nullptr;
            if (!mutableGroup && !instanceGroupName.empty()) {
                mutableGroup = manager.findGroupByName(instanceGroupName);
            }
            if (mutableGroup && !mutableGroup->transient) {
                applyFoliageGroupSettings(*this, *mutableGroup);
            }
            dirty = true;
        }
    }

    void FoliageLayerNode::serializeToJson(nlohmann::json& j) const {
        TerrainNodeBase::serializeToJson(j);
        j["instanceGroupName"] = instanceGroupName;
        j["instanceGroupId"] = instanceGroupId;
        j["useAssetLibrary"] = useAssetLibrary;
        j["assetBiome"] = assetBiome;
        j["assetSources"] = nlohmann::json::array();
        for (const auto& asset : assetSources) {
            j["assetSources"].push_back({
                {"id", asset.id}, {"name", asset.name},
                {"relativeEntryPath", asset.relativeEntryPath}, {"weight", asset.weight},
                {"targetHeight", asset.targetHeight},
                {"heightVariation", asset.heightVariation},
                {"alignToNormal", asset.alignToNormal},
                {"normalInfluence", asset.normalInfluence},
                {"yOffsetMin", asset.yOffsetMin},
                {"yOffsetMax", asset.yOffsetMax}
            });
        }
        j["settingsCaptured"] = settingsCaptured;
        j["enabled"] = layerEnabled;
        j["densityMultiplier"] = densityMultiplier;
        j["targetCount"] = targetCount;
        j["seed"] = seed;
        j["minimumDistance"] = minimumDistance;
        j["maximumSlopeDegrees"] = maximumSlopeDegrees;
        j["minimumHeight"] = minimumHeight;
        j["maximumHeight"] = maximumHeight;
        j["edgeMargin"] = edgeMargin;
        j["densityField"] = densityField;
        j["exclusionField"] = exclusionField;
        j["exclusionThreshold"] = exclusionThreshold;
        j["scaleField"] = scaleField;
        j["scaleFieldInfluence"] = scaleFieldInfluence;
    }

    void FoliageLayerNode::deserializeFromJson(const nlohmann::json& j) {
        TerrainNodeBase::deserializeFromJson(j);
        instanceGroupName = j.value("instanceGroupName", std::string{});
        instanceGroupId = j.value("instanceGroupId", -1);
        useAssetLibrary = j.value("useAssetLibrary", false);
        assetBiome = j.value("assetBiome", std::string{"Auto"});
        assetSources.clear();
        if (j.contains("assetSources") && j["assetSources"].is_array()) {
            for (const auto& item : j["assetSources"]) {
                if (!item.is_object()) continue;
                AssetRef ref;
                ref.id = item.value("id", std::string{});
                ref.name = item.value("name", ref.id);
                ref.relativeEntryPath = item.value("relativeEntryPath", std::string{});
                ref.weight = clampValue(item.value("weight", 1.0f), 0.0f, 100.0f);
                ref.targetHeight = clampValue(item.value("targetHeight", 0.0f), 0.0f, 10000.0f);
                ref.heightVariation = clampValue(item.value("heightVariation", 0.15f), 0.0f, 0.95f);
                ref.alignToNormal = item.value("alignToNormal", false);
                ref.normalInfluence = clampValue(item.value("normalInfluence", 0.0f), 0.0f, 1.0f);
                ref.yOffsetMin = clampValue(item.value("yOffsetMin", 0.0f), -10000.0f, 10000.0f);
                ref.yOffsetMax = clampValue(item.value("yOffsetMax", 0.0f), -10000.0f, 10000.0f);
                if (!ref.relativeEntryPath.empty()) assetSources.push_back(std::move(ref));
            }
        }
        settingsCaptured = j.value("settingsCaptured", false);
        layerEnabled = j.value("enabled", layerEnabled);
        densityMultiplier = clampValue(j.value("densityMultiplier", densityMultiplier), 0.0f, 100.0f);
        targetCount = clampValue(j.value("targetCount", targetCount), 0, 10000000);
        seed = j.value("seed", seed);
        minimumDistance = clampValue(j.value("minimumDistance", minimumDistance), 0.0f, 1000.0f);
        maximumSlopeDegrees = clampValue(j.value("maximumSlopeDegrees", maximumSlopeDegrees), 0.0f, 90.0f);
        minimumHeight = j.value("minimumHeight", minimumHeight);
        maximumHeight = j.value("maximumHeight", maximumHeight);
        if (minimumHeight > maximumHeight) std::swap(minimumHeight, maximumHeight);
        edgeMargin = clampValue(j.value("edgeMargin", edgeMargin), -1.0f, 100000.0f);
        densityField = j.value("densityField", std::string{});
        exclusionField = j.value("exclusionField", std::string{});
        exclusionThreshold = clampValue(j.value("exclusionThreshold", exclusionThreshold), 0.0f, 1.0f);
        scaleField = j.value("scaleField", std::string{});
        scaleFieldInfluence = clampValue(j.value("scaleFieldInfluence", scaleFieldInfluence), 0.0f, 1.0f);
    }

    NodeSystem::PinValue FoliageSetNode::compute(
        int outputIndex, NodeSystem::EvaluationContext& ctx) {
        (void)outputIndex;
        nlohmann::json layers = nlohmann::json::array();
        for (int inputIndex = 0; inputIndex < static_cast<int>(inputs.size()); ++inputIndex) {
            const auto value = getInputValue(inputIndex, ctx);
            const auto* serialized = std::get_if<std::string>(&value);
            if (!serialized || serialized->empty()) continue;
            const auto layer = nlohmann::json::parse(*serialized, nullptr, false);
            if (!layer.is_discarded() && layer.is_object() &&
                layer.value("kind", std::string{}) == "foliage_layer") {
                layers.push_back(layer);
            }
        }
        nlohmann::json recipe = {
            {"kind", "foliage_set"},
            {"version", 1},
            {"name", setName},
            {"enabled", setEnabled},
            {"densityMultiplier", densityMultiplier},
            {"seedOffset", seedOffset},
            {"layers", std::move(layers)}
        };
        return recipe.dump();
    }

    void FoliageSetNode::drawContent() {
        bool edited = false;
        char setNameBuffer[128] = {};
        std::strncpy(setNameBuffer, setName.c_str(), sizeof(setNameBuffer) - 1);
        if (ImGui::InputText("Set Name", setNameBuffer, sizeof(setNameBuffer))) {
            setName = setNameBuffer;
            edited = true;
        }
        edited |= ImGui::Checkbox("Enabled", &setEnabled);
        edited |= ImGui::DragFloat("Density Multiplier", &densityMultiplier,
                                   0.05f, 0.0f, 100.0f, "%.2fx");
        edited |= ImGui::InputInt("Seed Offset", &seedOffset);
        ImGui::TextDisabled("Each input keeps its own placement rules");
        if (edited) dirty = true;
    }

    void FoliageSetNode::serializeToJson(nlohmann::json& j) const {
        TerrainNodeBase::serializeToJson(j);
        j["setName"] = setName;
        j["enabled"] = setEnabled;
        j["densityMultiplier"] = densityMultiplier;
        j["seedOffset"] = seedOffset;
    }

    void FoliageSetNode::deserializeFromJson(const nlohmann::json& j) {
        TerrainNodeBase::deserializeFromJson(j);
        setName = j.value("setName", setName);
        setEnabled = j.value("enabled", setEnabled);
        densityMultiplier = clampValue(j.value("densityMultiplier", densityMultiplier), 0.0f, 100.0f);
        seedOffset = j.value("seedOffset", seedOffset);
    }

    NodeSystem::PinValue FoliageOutputNode::compute(
        int outputIndex, NodeSystem::EvaluationContext& ctx) {
        (void)outputIndex;
        lastAppliedLayerCount = 0;
        lastMissingLayerCount = 0;
        lastMissingAssetCount = 0;
        lastSpawnedInstanceCount = 0;
        lastScatteredGroupIds.clear();
        TerrainContext* terrainContext = getTerrainContext(ctx);
        const auto value = getInputValue(0, ctx);
        const auto* serialized = std::get_if<std::string>(&value);
        if (!serialized || serialized->empty()) return NodeSystem::PinValue{};
        const auto set = nlohmann::json::parse(*serialized, nullptr, false);
        if (set.is_discarded() || !set.is_object() ||
            set.value("kind", std::string{}) != "foliage_set") {
            ctx.addError(id, "Foliage Output requires a Foliage Set input");
            return NodeSystem::PinValue{};
        }
        if (!set.value("enabled", true)) return NodeSystem::PinValue{};

        const float setDensity = clampValue(set.value("densityMultiplier", 1.0f), 0.0f, 100.0f);
        const int seedOffsetValue = set.value("seedOffset", 0);
        const auto layersIt = set.find("layers");
        if (layersIt == set.end() || !layersIt->is_array()) return NodeSystem::PinValue{};

        auto& manager = InstanceManager::getInstance();
        for (const auto& layer : *layersIt) {
            if (!layer.is_object()) continue;
            if (!layer.value("enabled", true)) continue;
            const std::string groupName = layer.value("group", std::string{});
            const int groupId = layer.value("groupId", -1);
            const bool useLibrary = layer.value("useAssetLibrary", false);
            const auto assetsIt = layer.find("assets");
            const bool hasLibraryAssets = useLibrary && assetsIt != layer.end() && assetsIt->is_array() &&
                !assetsIt->empty();
            InstanceGroup* group = groupId >= 0 ? manager.getGroup(groupId) : nullptr;
            if (!group && !groupName.empty()) group = manager.findGroupByName(groupName);
            bool groupWasCreated = false;
            if (!group && hasLibraryAssets && !groupName.empty()) {
                const int createdId = manager.createGroup(groupName, std::string{}, {});
                group = manager.getGroup(createdId);
                groupWasCreated = group != nullptr;
            }
            if (!group || group->transient) {
                ++lastMissingLayerCount;
                continue;
            }
            // Existing groups are authoritative: Terrain UI may have removed or
            // edited a source after this recipe was cached. Only bootstrap from
            // the graph recipe when the shared group genuinely did not exist.
            if (hasLibraryAssets && groupWasCreated) {
                std::vector<FoliageLayerNode::AssetRef> sharedBinding;
                for (const auto& asset : *assetsIt) {
                    FoliageLayerNode::AssetRef ref;
                    ref.id = asset.value("id", std::string{});
                    ref.name = asset.value("name", ref.id);
                    ref.relativeEntryPath = asset.value("relativeEntryPath", std::string{});
                    ref.weight = clampValue(asset.value("weight", 1.0f), 0.0f, 100.0f);
                    ref.targetHeight = clampValue(asset.value("targetHeight", 0.0f), 0.0f, 10000.0f);
                    ref.heightVariation = clampValue(asset.value("heightVariation", 0.15f), 0.0f, 0.95f);
                    ref.alignToNormal = asset.value("alignToNormal", false);
                    ref.normalInfluence = clampValue(asset.value("normalInfluence", 0.0f), 0.0f, 1.0f);
                    ref.yOffsetMin = clampValue(asset.value("yOffsetMin", 0.0f), -10000.0f, 10000.0f);
                    ref.yOffsetMax = clampValue(asset.value("yOffsetMax", 0.0f), -10000.0f, 10000.0f);
                    if (!ref.relativeEntryPath.empty()) sharedBinding.push_back(std::move(ref));
                }
                if (!synchronizeFoliageLibrarySources(sharedBinding, *group)) ++lastMissingAssetCount;
                if (sharedBinding.empty()) {
                    ++lastMissingLayerCount;
                    continue;
                }
            }
            auto& settings = group->brush_settings;
            const bool captured = layer.value("settingsCaptured", false);
            if (captured && groupWasCreated) {
                settings.density = clampValue(layer.value("density", 1.0f), 0.0f, 10000.0f);
                settings.target_count = clampValue(layer.value("targetCount", settings.target_count), 0, 10000000);
                settings.seed = layer.value("seed", settings.seed);
                settings.min_distance = clampValue(layer.value("minimumDistance", settings.min_distance), 0.0f, 1000.0f);
                settings.slope_max = clampValue(layer.value("maximumSlopeDegrees", settings.slope_max), 0.0f, 90.0f);
                settings.height_min = layer.value("minimumHeight", settings.height_min);
                settings.height_max = layer.value("maximumHeight", settings.height_max);
                if (settings.height_min > settings.height_max) std::swap(settings.height_min, settings.height_max);
                settings.edge_margin = clampValue(layer.value("edgeMargin", settings.edge_margin), -1.0f, 100000.0f);
                settings.density_mask_attribute = layer.value("densityField", std::string{});
                settings.exclusion_mask_attribute = layer.value("exclusionField", std::string{});
                settings.exclusion_threshold = clampValue(layer.value("exclusionThreshold", settings.exclusion_threshold), 0.0f, 1.0f);
                settings.scale_mask_attribute = layer.value("scaleField", std::string{});
                settings.scale_mask_influence = clampValue(layer.value("scaleFieldInfluence", settings.scale_mask_influence), 0.0f, 1.0f);
            } else if (!captured && groupWasCreated) {
                // Migration path for foliage nodes created before group settings
                // were captured: preserve the proven legacy Scatter settings and
                // only add explicit non-empty named-field bindings.
                const std::string densityFieldValue = layer.value("densityField", std::string{});
                const std::string exclusionFieldValue = layer.value("exclusionField", std::string{});
                const std::string scaleFieldValue = layer.value("scaleField", std::string{});
                if (!densityFieldValue.empty()) settings.density_mask_attribute = densityFieldValue;
                if (!exclusionFieldValue.empty()) settings.exclusion_mask_attribute = exclusionFieldValue;
                if (!scaleFieldValue.empty()) settings.scale_mask_attribute = scaleFieldValue;
            }
            ++lastAppliedLayerCount;
            if (scatterOnApply && terrainContext && terrainContext->terrain &&
                group->target_type == InstanceGroup::TargetType::TERRAIN) {
                const float authoredDensity = settings.density;
                const int authoredSeed = settings.seed;
                settings.density = clampValue(authoredDensity * setDensity, 0.0f, 10000.0f);
                settings.seed = authoredSeed + seedOffsetValue;
                group->clearInstances();
                const int spawned = group->scatterFillTerrain(terrainContext->terrain);
                // Set-level controls affect this batch without corrupting the
                // shared authoring values shown identically in UI and node.
                settings.density = authoredDensity;
                settings.seed = authoredSeed;
                group->gpu_dirty = true;
                lastSpawnedInstanceCount += spawned;
                lastScatteredGroupIds.push_back(group->id);
            }
        }
        return NodeSystem::PinValue{};
    }

    void FoliageOutputNode::drawContent() {
        if (ImGui::Checkbox("Scatter on Apply", &scatterOnApply)) dirty = true;
        ImGui::Text("Applied layers: %d", lastAppliedLayerCount);
        ImGui::Text("Spawned instances: %d", lastSpawnedInstanceCount);
        if (lastMissingLayerCount > 0) {
            ImGui::TextColored(ImVec4(1.0f, 0.67f, 0.22f, 1.0f),
                               "Missing layers: %d", lastMissingLayerCount);
        }
        if (lastMissingAssetCount > 0) {
            ImGui::TextColored(ImVec4(1.0f, 0.52f, 0.22f, 1.0f),
                               "Missing assets: %d", lastMissingAssetCount);
        }
        ImGui::TextDisabled("Runtime instances remain backend-owned");
    }

    void FoliageOutputNode::serializeToJson(nlohmann::json& j) const {
        TerrainNodeBase::serializeToJson(j);
        j["scatterOnApply"] = scatterOnApply;
    }

    void FoliageOutputNode::deserializeFromJson(const nlohmann::json& j) {
        TerrainNodeBase::deserializeFromJson(j);
        scatterOnApply = j.value("scatterOnApply", true);
    }

    // ============================================================================
    // NEW OPERATOR NODE IMPLEMENTATIONS
    // ============================================================================
    
    // SMOOTH NODE
    NodeSystem::PinValue SmoothNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto input = getHeightInput(0, ctx);
        if (!input.isValid()) {
            ctx.addError(id, "No valid input");
            return NodeSystem::PinValue{};
        }
        
        int w = input.width;
        int h = input.height;
        auto result = createHeightOutput(w, h);
        *result.data = *input.data;
        
        // Get optional mask
        auto maskInput = getHeightInput(1, ctx);
        bool hasMask = maskInput.isValid() && maskInput.data->size() == input.data->size();
        
        std::vector<float> temp = *result.data;
        int halfKernel = kernelSize / 2;
        
        for (int iter = 0; iter < iterations; iter++) {
            for (int y = halfKernel; y < h - halfKernel; y++) {
                for (int x = halfKernel; x < w - halfKernel; x++) {
                    int idx = y * w + x;
                    
                    float sum = 0.0f;
                    int count = 0;
                    
                    for (int ky = -halfKernel; ky <= halfKernel; ky++) {
                        for (int kx = -halfKernel; kx <= halfKernel; kx++) {
                            int nIdx = (y + ky) * w + (x + kx);
                            sum += temp[nIdx];
                            count++;
                        }
                    }
                    
                    float avg = sum / count;
                    float maskVal = hasMask ? (*maskInput.data)[idx] : 1.0f;
                    float blendedStrength = strength * maskVal;
                    
                    (*result.data)[idx] = temp[idx] * (1.0f - blendedStrength) + avg * blendedStrength;
                }
            }
            if (iter < iterations - 1) temp = *result.data;
        }
        
        return result;
    }
    
    void SmoothNode::drawContent() {
        if (ImGui::DragInt("Iterations", &iterations, 1, 1, 50)) dirty = true;
        if (ImGui::DragFloat("Strength", &strength, 0.01f, 0.0f, 1.0f)) dirty = true;
        
        const char* sizes[] = { "3x3", "5x5", "7x7" };
        int sizeIdx = (kernelSize == 3) ? 0 : ((kernelSize == 5) ? 1 : 2);
        if (ImGui::Combo("Kernel", &sizeIdx, sizes, 3)) {
            kernelSize = (sizeIdx == 0) ? 3 : ((sizeIdx == 1) ? 5 : 7);
            dirty = true;
        }
    }
    
    // NORMALIZE NODE
    NodeSystem::PinValue NormalizeNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto input = getHeightInput(0, ctx);
        if (!input.isValid()) {
            ctx.addError(id, "No valid input");
            return NodeSystem::PinValue{};
        }
        
        auto result = createHeightOutput(input.width, input.height);
        
        // Auto mode derives the input range. Manual mode treats the input as an
        // already-normalized 0..1 signal and only remaps the output range.
        float minH = 0.0f, maxH = 1.0f;
        if (autoRange) {
            minH = FLT_MAX;
            maxH = -FLT_MAX;
            for (float h : *input.data) {
                minH = (std::min)(minH, h);
                maxH = (std::max)(maxH, h);
            }
        }
        
        float range = maxH - minH;
        if (range < 0.0001f) range = 1.0f;
        
        float outRange = maxOutput - minOutput;
        
        for (size_t i = 0; i < input.data->size(); i++) {
            float normalized = ((*input.data)[i] - minH) / range;
            (*result.data)[i] = minOutput + normalized * outRange;
        }
        
        return result;
    }
    
    void NormalizeNode::drawContent() {
        if (ImGui::Checkbox("Auto Range", &autoRange)) dirty = true;
        if (!autoRange) {
            if (ImGui::DragFloat("Min Out", &minOutput, 1.0f)) dirty = true;
            if (ImGui::DragFloat("Max Out", &maxOutput, 1.0f)) dirty = true;
        } else {
            ImGui::TextDisabled("Input: Auto");
            if (ImGui::DragFloat("Max Out", &maxOutput, 1.0f, 0.0f, 10000.0f)) dirty = true;
            minOutput = 0.0f;
        }
    }
    
    // TERRACE NODE
    NodeSystem::PinValue TerraceNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto input = getHeightInput(0, ctx);
        if (!input.isValid()) {
            ctx.addError(id, "No valid input");
            return NodeSystem::PinValue{};
        }
        
        int w = input.width;
        int h = input.height;
        auto result = createHeightOutput(w, h);
        
        // Get optional mask
        auto maskInput = getHeightInput(1, ctx);
        bool hasMask = maskInput.isValid() && maskInput.data->size() == input.data->size();
        
        // Find min/max
        float minH = FLT_MAX, maxH = -FLT_MAX;
        for (float hVal : *input.data) {
            minH = (std::min)(minH, hVal);
            maxH = (std::max)(maxH, hVal);
        }
        float range = maxH - minH;
        if (range < 0.0001f) range = 1.0f;
        
        float stepSize = range / levels;
        
        for (size_t i = 0; i < input.data->size(); i++) {
            float h = (*input.data)[i];
            float normalized = (h - minH) / range + offset / range;
            
            // Calculate terrace level
            float level = std::floor(normalized * levels) / levels;
            float fraction = (normalized * levels) - std::floor(normalized * levels);
            
            // Blend between hard step and smooth ramp based on sharpness
            float terraced;
            if (sharpness >= 1.0f) {
                terraced = level;
            } else {
                float smooth = level + fraction / levels;
                float step = level + (fraction > 0.5f ? 1.0f / levels : 0.0f);
                terraced = smooth * (1.0f - sharpness) + step * sharpness;
            }
            
            float newH = minH + terraced * range;
            
            // Apply mask
            float maskVal = hasMask ? (*maskInput.data)[i] : 1.0f;
            (*result.data)[i] = h * (1.0f - maskVal) + newH * maskVal;
        }
        
        return result;
    }
    
    void TerraceNode::drawContent() {
        if (ImGui::DragInt("Levels", &levels, 1, 2, 64)) dirty = true;
        if (ImGui::DragFloat("Sharpness", &sharpness, 0.01f, 0.0f, 1.0f)) dirty = true;
        if (ImGui::DragFloat("Offset", &offset, 0.1f, -100.0f, 100.0f)) dirty = true;
    }
    
    // EDGE FALLOFF NODE
    NodeSystem::PinValue EdgeFalloffNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto input = getHeightInput(0, ctx);
        if (!input.isValid()) {
            ctx.addError(id, "No valid input");
            return NodeSystem::PinValue{};
        }
        
        int w = input.width;
        int h = input.height;
        auto result = createHeightOutput(w, h);
        
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = y * w + x;
                float height = (*input.data)[idx];
                
                // Calculate normalized distance from nearest edge (0 to 0.5)
                float dx = (float)x / (std::max(1, w - 1));
                float dy = (float)y / (std::max(1, h - 1));
                
                float distX = std::min(dx, 1.0f - dx);
                float distY = std::min(dy, 1.0f - dy);
                
                // IMPROVED MATH:
                // Instead of min(distX, distY) which creates a diagonal ridge (box distance),
                // we use a smooth combination that rounds the corners.
                float tx = std::clamp(distX / (std::max(0.001f, fadeWidth)), 0.0f, 1.0f);
                float ty = std::clamp(distY / (std::max(0.001f, fadeWidth)), 0.0f, 1.0f);
                
                // Multiplicative falloff eliminates the diagonal "crease"
                float t = tx * ty; 
                
                // Apply optional extra smoothing to the mask itself
                switch (mode) {
                    case FalloffMode::Linear:
                        break;
                    case FalloffMode::Smoothstep:
                        t = t * t * (3.0f - 2.0f * t);
                        break;
                    case FalloffMode::Cosine:
                        t = 0.5f * (1.0f - std::cos(t * 3.14159f));
                        break;
                }
                
                (*result.data)[idx] = fadeValue * (1.0f - t) + height * t;
            }
        }
        
        return result;
    }
    
    void EdgeFalloffNode::drawContent() {
        if (ImGui::SliderFloat("Fade Width", &fadeWidth, 0.001f, 0.5f, "%.3f")) dirty = true;
        if (ImGui::DragFloat("Fade Value", &fadeValue, 0.1f)) dirty = true;
        
        const char* modeNames[] = { "Linear", "Smoothstep", "Cosine" };
        int modeIdx = (int)mode;
        if (ImGui::Combo("Fade Mode", &modeIdx, modeNames, 3)) {
            mode = (FalloffMode)modeIdx;
            dirty = true;
        }
    }
    
    // MASK COMBINE NODE
    NodeSystem::PinValue MaskCombineNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto inputA = getHeightInput(0, ctx);
        auto inputB = getHeightInput(1, ctx);
        
        if (!inputA.isValid() || !inputB.isValid()) {
            ctx.addError(id, "Both mask inputs required");
            return NodeSystem::PinValue{};
        }
        
        if (inputA.data->size() != inputB.data->size()) {
            ctx.addError(id, "Mask size mismatch");
            return NodeSystem::PinValue{};
        }
        
        auto result = createMaskOutput(inputA.width, inputA.height);
        
        for (size_t i = 0; i < inputA.data->size(); i++) {
            float a = (*inputA.data)[i];
            float b = (*inputB.data)[i];
            float out = 0.0f;
            
            switch (operation) {
                case MaskCombineOp::AND:
                    out = (std::min)(a, b);
                    break;
                case MaskCombineOp::OR:
                    out = (std::max)(a, b);
                    break;
                case MaskCombineOp::XOR:
                case MaskCombineOp::Difference:
                    out = std::abs(a - b);
                    break;
                case MaskCombineOp::Multiply:
                    out = a * b;
                    break;
                case MaskCombineOp::Add:
                    out = clampValue(a + b, 0.0f, 1.0f);
                    break;
                case MaskCombineOp::Subtract:
                    out = clampValue(a - b, 0.0f, 1.0f);
                    break;
            }
            
            (*result.data)[i] = out;
        }
        
        return result;
    }
    
    void MaskCombineNode::drawContent() {
        const char* opNames[] = { "AND (Min)", "OR (Max)", "XOR", "Multiply", "Add", "Subtract", "Difference" };
        int opIdx = (int)operation;
        if (ImGui::Combo("Operation", &opIdx, opNames, 7)) {
            operation = (MaskCombineOp)opIdx;
            dirty = true;
        }
    }
    
    // OVERLAY NODE
    NodeSystem::PinValue OverlayNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto inputBase = getHeightInput(0, ctx);
        auto inputBlend = getHeightInput(1, ctx);
        
        if (!inputBase.isValid() || !inputBlend.isValid()) {
            ctx.addError(id, "Both inputs required");
            return NodeSystem::PinValue{};
        }
        if (inputBase.width != inputBlend.width || inputBase.height != inputBlend.height) {
            ctx.addError(id, "Input resolution mismatch; insert a Resample node");
            return NodeSystem::PinValue{};
        }
        
        int w = inputBase.width;
        int h = inputBase.height;
        auto result = createHeightOutput(w, h);
        
        // Get optional mask
        auto maskInput = getHeightInput(2, ctx);
        bool hasMask = maskInput.isValid() && maskInput.data->size() == inputBase.data->size();
        
        // Need to normalize to 0-1 for overlay blend
        float minB = FLT_MAX, maxB = -FLT_MAX;
        float minL = FLT_MAX, maxL = -FLT_MAX;
        for (size_t i = 0; i < inputBase.data->size(); i++) {
            minB = (std::min)(minB, (*inputBase.data)[i]);
            maxB = (std::max)(maxB, (*inputBase.data)[i]);
            minL = (std::min)(minL, (*inputBlend.data)[i]);
            maxL = (std::max)(maxL, (*inputBlend.data)[i]);
        }
        float rangeB = (maxB - minB > 0.0001f) ? maxB - minB : 1.0f;
        float rangeL = (maxL - minL > 0.0001f) ? maxL - minL : 1.0f;
        
        for (size_t i = 0; i < inputBase.data->size(); i++) {
            float base = ((*inputBase.data)[i] - minB) / rangeB;
            float blend = ((*inputBlend.data)[i] - minL) / rangeL;
            
            // Overlay formula: a < 0.5 ? 2*a*b : 1 - 2*(1-a)*(1-b)
            float overlay;
            if (base < 0.5f) {
                overlay = 2.0f * base * blend;
            } else {
                overlay = 1.0f - 2.0f * (1.0f - base) * (1.0f - blend);
            }
            
            // Convert back to original scale
            float outValue = minB + overlay * rangeB;
            
            // Apply strength and mask
            float maskVal = hasMask ? (*maskInput.data)[i] : 1.0f;
            float blendAmount = strength * maskVal;
            
            (*result.data)[i] = (*inputBase.data)[i] * (1.0f - blendAmount) + outValue * blendAmount;
        }
        
        return result;
    }
    
    void OverlayNode::drawContent() {
        if (ImGui::DragFloat("Strength", &strength, 0.01f, 0.0f, 1.0f)) dirty = true;
    }
    
    // SCREEN NODE
    NodeSystem::PinValue ScreenNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto inputBase = getHeightInput(0, ctx);
        auto inputBlend = getHeightInput(1, ctx);
        
        if (!inputBase.isValid() || !inputBlend.isValid()) {
            ctx.addError(id, "Both inputs required");
            return NodeSystem::PinValue{};
        }
        if (inputBase.width != inputBlend.width || inputBase.height != inputBlend.height) {
            ctx.addError(id, "Input resolution mismatch; insert a Resample node");
            return NodeSystem::PinValue{};
        }
        
        int w = inputBase.width;
        int h = inputBase.height;
        auto result = createHeightOutput(w, h);
        
        // Get optional mask
        auto maskInput = getHeightInput(2, ctx);
        bool hasMask = maskInput.isValid() && maskInput.data->size() == inputBase.data->size();
        
        // Normalize to 0-1
        float minB = FLT_MAX, maxB = -FLT_MAX;
        float minL = FLT_MAX, maxL = -FLT_MAX;
        for (size_t i = 0; i < inputBase.data->size(); i++) {
            minB = (std::min)(minB, (*inputBase.data)[i]);
            maxB = (std::max)(maxB, (*inputBase.data)[i]);
            minL = (std::min)(minL, (*inputBlend.data)[i]);
            maxL = (std::max)(maxL, (*inputBlend.data)[i]);
        }
        float rangeB = (maxB - minB > 0.0001f) ? maxB - minB : 1.0f;
        float rangeL = (maxL - minL > 0.0001f) ? maxL - minL : 1.0f;
        
        for (size_t i = 0; i < inputBase.data->size(); i++) {
            float base = ((*inputBase.data)[i] - minB) / rangeB;
            float blend = ((*inputBlend.data)[i] - minL) / rangeL;
            
            // Screen formula: 1 - (1-a)*(1-b)
            float screen = 1.0f - (1.0f - base) * (1.0f - blend);
            
            // Convert back to original scale
            float outValue = minB + screen * rangeB;
            
            // Apply strength and mask
            float maskVal = hasMask ? (*maskInput.data)[i] : 1.0f;
            float blendAmount = strength * maskVal;
            
            (*result.data)[i] = (*inputBase.data)[i] * (1.0f - blendAmount) + outValue * blendAmount;
        }
        
        return result;
    }
    
    void ScreenNode::drawContent() {
        if (ImGui::DragFloat("Strength", &strength, 0.01f, 0.0f, 1.0f)) dirty = true;
    }

    // ============================================================================
    // PROCEDURAL TEXTURE NODE IMPLEMENTATIONS
    // ============================================================================
    
    // Helper: Simple hash-based noise
    static float simpleNoise(int x, int y, int seed) {
        int n = x + y * 57 + seed * 131;
        n = (n << 13) ^ n;
        return (1.0f - ((n * (n * n * 15731 + 789221) + 1376312589) & 0x7fffffff) / 1073741824.0f) * 0.5f + 0.5f;
    }
    
    // Helper: Smoothstep
    static float smoothstepLocal(float edge0, float edge1, float x) {
        float t = clampValue((x - edge0) / (edge1 - edge0 + 0.0001f), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }
    
    NodeSystem::PinValue AutoSplatNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        const auto input = getHeightInput(0, ctx);
        const auto flow = getMaskInput(1, ctx);
        // Appended pin: a graph saved before Slope existed still has two.
        const auto slope = inputs.size() > 2 ? getMaskInput(2, ctx) : NodeSystem::Image2DData{};
        if (!input.isValid() || input.width < 2 || input.height < 2) {
            ctx.addError(id, "Auto Splat requires at least a 2x2 height image");
            return NodeSystem::PinValue{};
        }

        TerrainPaintEvaluation::PaintDomain domain;
        domain.width = input.width;
        domain.height = input.height;
        domain.worldScale = static_cast<float>((std::max)(input.width - 1, 1));
        domain.heightScale = 100.0f;
        if (tctx && tctx->terrain) {
            domain.width = tctx->terrain->paintGridWidth();
            domain.height = tctx->terrain->paintGridHeight();
            domain.worldScale = tctx->terrain->heightmap.scale_xz;
            domain.heightScale = tctx->terrain->heightmap.scale_y;
        }

        TerrainPaintEvaluation::AutoSplatSettings settings;
        settings.normalizeOutput = normalizeOutput;
        settings.noiseSeed = noiseSeed;
        for (int i = 0; i < 4; ++i) {
            settings.rules[static_cast<size_t>(i)] = {
                rules[i].heightMin, rules[i].heightMax, rules[i].slopeMin, rules[i].slopeMax,
                rules[i].heightWeight, rules[i].slopeWeight, rules[i].falloff,
                rules[i].noiseAmount, rules[i].enabled
            };
        }
        if (outputIndex == 1) {
            // Appended pins: a graph saved before these existed has three.
            TerrainPaintEvaluation::SemanticInputs semantic;
            semantic.flow = flow;
            if (inputs.size() > 3) semantic.wetness = getMaskInput(3, ctx);
            if (inputs.size() > 4) semantic.ice = getMaskInput(4, ctx);
            if (inputs.size() > 5) semantic.hardness = getMaskInput(5, ctx);
            return TerrainPaintEvaluation::evaluateSemanticControls(semantic, domain);
        }
        return TerrainPaintEvaluation::evaluateAutoSplat(input, slope, domain, settings);
    }
    
    void AutoSplatNode::drawContent() {
        const char* layerNames[] = {
            "Grass (R)", "Rock / Gravel (G)", "Snow (B)", "Soil (A)"
        };
        
        for (int i = 0; i < 4; i++) {
            if (ImGui::TreeNode(layerNames[i])) {
                auto& rule = rules[i];
                
                if (ImGui::Checkbox("Enabled", &rule.enabled)) dirty = true;
                
                if (rule.enabled) {
                    ImGui::Text("Height Range:");
                    if (ImGui::DragFloat("H Min##h", &rule.heightMin, 1.0f, 0.0f, 1000.0f)) dirty = true;
                    if (ImGui::DragFloat("H Max##h", &rule.heightMax, 1.0f, 0.0f, 1000.0f)) dirty = true;
                    
                    ImGui::Text("Slope Range (deg):");
                    if (ImGui::DragFloat("S Min##s", &rule.slopeMin, 1.0f, 0.0f, 90.0f)) dirty = true;
                    if (ImGui::DragFloat("S Max##s", &rule.slopeMax, 1.0f, 0.0f, 90.0f)) dirty = true;
                    
                    ImGui::Text("Weights:");
                    if (ImGui::SliderFloat("Height W", &rule.heightWeight, 0.0f, 1.0f)) dirty = true;
                    if (ImGui::SliderFloat("Slope W", &rule.slopeWeight, 0.0f, 1.0f)) dirty = true;
                    
                    if (ImGui::DragFloat("Falloff", &rule.falloff, 0.5f, 0.0f, 50.0f)) dirty = true;
                    if (ImGui::DragFloat("Noise", &rule.noiseAmount, 0.01f, 0.0f, 0.5f)) dirty = true;
                }
                
                ImGui::TreePop();
            }
        }
        
        ImGui::Separator();
        if (ImGui::Checkbox("Normalize", &normalizeOutput)) dirty = true;
        if (ImGui::DragInt("Noise Seed", &noiseSeed)) dirty = true;
    }
    
    // MASK PAINT NODE
    void MaskPaintNode::initBuffer(int width, int height) {
        constexpr int kMaxPaintDimension = 8192;
        if (width <= 0 || height <= 0 || width > kMaxPaintDimension || height > kMaxPaintDimension) {
            paintBuffer.clear();
            bufferWidth = 0;
            bufferHeight = 0;
            needsInit = true;
            return;
        }
        if (bufferWidth != width || bufferHeight != height) {
            bufferWidth = width;
            bufferHeight = height;
            paintBuffer.assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0.0f);
            needsInit = false;
        }
    }
    
    void MaskPaintNode::paint(float u, float v, float strength) {
        if (paintBuffer.empty() || bufferWidth == 0 || bufferHeight == 0) return;
        
        int cx = (int)(u * (bufferWidth - 1));
        int cy = (int)(v * (bufferHeight - 1));
        int radiusPixels = (int)(brushRadius * bufferWidth / 100.0f);
        if (radiusPixels < 1) radiusPixels = 1;
        
        for (int dy = -radiusPixels; dy <= radiusPixels; dy++) {
            for (int dx = -radiusPixels; dx <= radiusPixels; dx++) {
                int px = cx + dx;
                int py = cy + dy;
                
                if (px < 0 || px >= bufferWidth || py < 0 || py >= bufferHeight) continue;
                
                float dist = std::sqrt((float)(dx * dx + dy * dy));
                if (dist > radiusPixels) continue;
                
                float falloff = 1.0f - (dist / radiusPixels);
                falloff = std::pow(falloff, 2.0f - brushFalloff * 2.0f);
                
                int idx = py * bufferWidth + px;
                paintBuffer[idx] += strength * brushStrength * falloff;
                paintBuffer[idx] = clampValue(paintBuffer[idx], 0.0f, 1.0f);
            }
        }
        
        dirty = true;
    }
    
    NodeSystem::PinValue MaskPaintNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        
        // Get resolution from reference input or terrain
        int w = 512, h = 512;
        auto refInput = getHeightInput(0, ctx);
        if (refInput.isValid()) {
            w = refInput.width;
            h = refInput.height;
        } else if (tctx && tctx->terrain) {
            w = tctx->terrain->heightmap.width;
            h = tctx->terrain->heightmap.height;
        }
        
        // Initialize buffer if needed
        if (needsInit || paintBuffer.empty() || bufferWidth != w || bufferHeight != h) {
            initBuffer(w, h);
        }
        if (paintBuffer.empty()) {
            ctx.addError(id, "Mask Paint resolution is invalid or exceeds 8192x8192");
            return NodeSystem::PinValue{};
        }
        
        auto result = createMaskOutput(bufferWidth, bufferHeight);
        *result.data = paintBuffer;
        
        return result;
    }
    
    void MaskPaintNode::drawContent() {
        ImGui::TextColored(ImVec4(0.8f, 0.8f, 0.3f, 1.0f), "Brush Settings");
        
        if (ImGui::DragFloat("Radius", &brushRadius, 0.5f, 1.0f, 100.0f)) dirty = true;
        if (ImGui::DragFloat("Strength", &brushStrength, 0.01f, 0.0f, 1.0f)) dirty = true;
        if (ImGui::DragFloat("Falloff", &brushFalloff, 0.01f, 0.0f, 1.0f)) dirty = true;
        
        ImGui::Spacing();
        
        if (ImGui::Button("Clear")) { clear(); dirty = true; }
        ImGui::SameLine();
        if (ImGui::Button("Fill")) { fill(1.0f); dirty = true; }
        
        ImGui::TextDisabled("Size: %dx%d", bufferWidth, bufferHeight);
        
        if (isPainting) {
            ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.3f, 1.0f), "PAINTING...");
        }
    }
    
    // MASK IMAGE NODE
    void MaskImageNode::loadMaskFromFile() {
        if (strlen(filePath) == 0) return;
        
        int w, h, channels;
        unsigned char* data = stbi_load(filePath, &w, &h, &channels, 1);  // Force grayscale
        
        if (!data) {
            fileLoaded = false;
            return;
        }
        
        loadedWidth = w;
        loadedHeight = h;
        loadedMask.resize(w * h);
        
        for (int i = 0; i < w * h; i++) {
            float val = data[i] / 255.0f;
            
            // Apply adjustments
            val = (val - 0.5f) * contrast + 0.5f + brightness;
            if (invert) val = 1.0f - val;
            
            loadedMask[i] = clampValue(val, 0.0f, 1.0f);
        }
        
        stbi_image_free(data);
        fileLoaded = true;
        dirty = true;
    }
    
    NodeSystem::PinValue MaskImageNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        if (!fileLoaded || loadedMask.empty()) {
            ctx.addError(id, "No mask loaded");
            return NodeSystem::PinValue{};
        }
        
        auto result = createMaskOutput(loadedWidth, loadedHeight);
        *result.data = loadedMask;
        
        return result;
    }
    
    void MaskImageNode::drawContent() {
        if (fileLoaded) {
            std::string shortPath = filePath;
            if (shortPath.length() > 25) {
                shortPath = "..." + shortPath.substr(shortPath.length() - 22);
            }
            ImGui::TextDisabled("%s", shortPath.c_str());
            ImGui::TextColored(ImVec4(0.3f, 0.8f, 0.3f, 1.0f), "Size: %dx%d", loadedWidth, loadedHeight);
        } else {
            ImGui::TextDisabled("No file loaded");
        }
        
        if (ImGui::Button("Browse...")) {
            browseForMask = true;
        }
        
        ImGui::Spacing();
        ImGui::Text("Adjustments:");
        if (ImGui::DragFloat("Contrast", &contrast, 0.01f, 0.0f, 3.0f)) {
            if (fileLoaded) loadMaskFromFile();
        }
        if (ImGui::DragFloat("Brightness", &brightness, 0.01f, -1.0f, 1.0f)) {
            if (fileLoaded) loadMaskFromFile();
        }
        if (ImGui::Checkbox("Invert", &invert)) {
            if (fileLoaded) loadMaskFromFile();
        }
    }

    // ============================================================================
    // GEOLOGICAL TRANSFORM NODES IMPLEMENTATION
    // ============================================================================
    
    // ------------------------------------------------------------------------
    // FAULT NODE - Strike-slip fault line
    // ------------------------------------------------------------------------
    NodeSystem::PinValue FaultNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        auto input = getHeightInput(0, ctx);
        
        if (!tctx || !input.isValid()) {
            ctx.addError(id, "Invalid input or context");
            return NodeSystem::PinValue{};
        }
        
        int w = input.width;
        int h = input.height;
        auto result = createHeightOutput(w, h);
        
        // Get optional mask (use getHeightInput for mask too)
        auto maskData = getHeightInput(1, ctx);
        if (maskData.isValid() && (maskData.width != w || maskData.height != h)) {
            ctx.addError(id, "Fault mask resolution mismatch; insert Resample");
            return NodeSystem::PinValue{};
        }
        bool hasMask = maskData.isValid() &&
                       maskData.width == w && maskData.height == h;
        
        float dirRad = direction * 3.14159f / 180.0f;
        float cosD = std::cos(dirRad);
        float sinD = std::sin(dirRad);
        
        // Fault line position in grid coordinates
        float faultPos = position * (std::max)(w, h);
        
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = y * w + x;
                
                // Project point onto fault line direction
                float px = x - w * 0.5f;
                float py = y - h * 0.5f;
                float perpDist = px * sinD - py * cosD + faultPos;
                
                // Calculate offset based on which side of fault
                float t = 0.0f;
                if (width > 0.01f) {
                    t = perpDist / width;
                    t = clampValue(t, -1.0f, 1.0f);
                    // Smooth transition using smoothstep
                    t = t * 0.5f + 0.5f; // Map to 0-1
                    t = t * t * (3.0f - 2.0f * t); // Smoothstep
                } else {
                    t = perpDist > 0 ? 1.0f : 0.0f;
                }
                
                // Calculate source coordinates with offset
                float offsetAmount = offset * (t - 0.5f) * 2.0f;
                int srcX = x + (int)(offsetAmount * cosD);
                int srcY = y + (int)(offsetAmount * sinD);
                
                // Clamp source coordinates
                srcX = clampValue(srcX, 0, w - 1);
                srcY = clampValue(srcY, 0, h - 1);
                
                float srcHeight = (*input.data)[srcY * w + srcX];
                float vOffset = verticalOffset * (t - 0.5f) * 2.0f;
                
                float finalHeight = srcHeight + vOffset;
                
                // Apply mask
                if (hasMask) {
                    float mask = (*maskData.data)[idx];
                    finalHeight = (*input.data)[idx] * (1.0f - mask) + finalHeight * mask;
                }
                
                (*result.data)[idx] = finalHeight;
            }
        }
        
        return result;
    }
    
    void FaultNode::drawContent() {
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Direction", &direction, 0.0f, 360.0f, "%.0f°")) dirty = true;
        ImGui::SetNextItemWidth(100);
        if (ImGui::DragFloat("Offset", &offset, 0.5f, -50.0f, 50.0f)) dirty = true;
        ImGui::SetNextItemWidth(100);
        if (ImGui::DragFloat("V.Offset", &verticalOffset, 0.1f, -10.0f, 10.0f)) dirty = true;
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Position", &position, 0.0f, 1.0f)) dirty = true;
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Width", &width, 0.1f, 20.0f)) dirty = true;
    }
    
    // ------------------------------------------------------------------------
    // MESA NODE - Flat-topped plateau
    // ------------------------------------------------------------------------
    NodeSystem::PinValue MesaNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        auto input = getHeightInput(0, ctx);
        
        if (!tctx || !input.isValid()) {
            ctx.addError(id, "Invalid input or context");
            return NodeSystem::PinValue{};
        }
        
        int w = input.width;
        int h = input.height;
        auto result = createHeightOutput(w, h);
        
        // Get optional mask (use getHeightInput for mask too)
        auto maskData = getHeightInput(1, ctx);
        if (maskData.isValid() && (maskData.width != w || maskData.height != h)) {
            ctx.addError(id, "Mesa mask resolution mismatch; insert Resample");
            return NodeSystem::PinValue{};
        }
        bool hasMask = maskData.isValid() &&
                       maskData.width == w && maskData.height == h;
        
        // Find height range for threshold calculation
        float minH = 1e9f, maxH = -1e9f;
        for (int i = 0; i < w * h; i++) {
            float v = (*input.data)[i];
            if (v < minH) minH = v;
            if (v > maxH) maxH = v;
        }
        float heightRange = maxH - minH;
        if (heightRange < 0.001f) heightRange = 1.0f;
        
        float absThreshold = minH + threshold * heightRange;
        
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = y * w + x;
                float srcHeight = (*input.data)[idx];
                
                float finalHeight = srcHeight;
                
                if (srcHeight > absThreshold) {
                    // Calculate distance from threshold
                    float above = (srcHeight - absThreshold) / heightRange;
                    
                    // Apply terrace levels
                    if (terraceCount > 1) {
                        float step = 1.0f / terraceCount;
                        above = std::floor(above / step) * step;
                    }
                    
                    // Smoothstep for cliff transition
                    float cliff = above / (1.0f - threshold + 0.001f);
                    cliff = clampValue(cliff, 0.0f, 1.0f);
                    
                    // Cliff steepness control
                    float steepCliff = std::pow(cliff, 1.0f / (1.0f - cliffSteepness * 0.9f + 0.1f));
                    
                    // Mesa top is flat at plateau height
                    float mesaTop = absThreshold + plateauHeight * heightRange * 0.3f;
                    
                    // Blend between original slope and flat top
                    finalHeight = absThreshold + (mesaTop - absThreshold) * steepCliff;
                }
                
                // Apply mask
                if (hasMask) {
                    float mask = (*maskData.data)[idx];
                    finalHeight = srcHeight * (1.0f - mask) + finalHeight * mask;
                }
                
                (*result.data)[idx] = finalHeight;
            }
        }
        
        return result;
    }
    
    void MesaNode::drawContent() {
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Threshold", &threshold, 0.0f, 1.0f)) dirty = true;
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Cliff", &cliffSteepness, 0.0f, 1.0f)) dirty = true;
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Height", &plateauHeight, 0.1f, 2.0f)) dirty = true;
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderInt("Terraces", &terraceCount, 1, 10)) dirty = true;
    }
    
    // ------------------------------------------------------------------------
    // SHEAR NODE - Diagonal deformation
    // ------------------------------------------------------------------------
    NodeSystem::PinValue ShearNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto* tctx = getTerrainContext(ctx);
        auto input = getHeightInput(0, ctx);
        
        if (!tctx || !input.isValid()) {
            ctx.addError(id, "Invalid input or context");
            return NodeSystem::PinValue{};
        }
        
        int w = input.width;
        int h = input.height;
        auto result = createHeightOutput(w, h);
        
        // Get optional mask (use getHeightInput for mask too)
        auto maskData = getHeightInput(1, ctx);
        if (maskData.isValid() && (maskData.width != w || maskData.height != h)) {
            ctx.addError(id, "Shear mask resolution mismatch; insert Resample");
            return NodeSystem::PinValue{};
        }
        bool hasMask = maskData.isValid() &&
                       maskData.width == w && maskData.height == h;
        
        float angleRad = angle * 3.14159f / 180.0f;
        float tanA = std::tan(angleRad);
        
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = y * w + x;
                
                // Normalize coordinates to 0-1
                float nx = (float)x / w;
                float ny = (float)y / h;
                
                // Determine which band this pixel is in
                float bandProgress = ny * bands;
                int bandIndex = (int)bandProgress;
                float bandLocal = bandProgress - bandIndex;
                
                // Shear direction alternates if bidirectional
                float shearDir = 1.0f;
                if (bidirectional && (bandIndex % 2 == 1)) {
                    shearDir = -1.0f;
                }
                
                // Calculate shear amount within band
                float shearAmount = 0.0f;
                if (bandLocal < bandWidth) {
                    // Inside shear zone
                    float t = bandLocal / bandWidth;
                    shearAmount = std::sin(t * 3.14159f) * strength * shearDir;
                }
                
                // Calculate source coordinates
                float srcX = x + shearAmount * w * tanA;
                
                // Bilinear interpolation for smooth sampling
                int x0 = (int)std::floor(srcX);
                int x1 = x0 + 1;
                float tx = srcX - x0;
                
                x0 = clampValue(x0, 0, w - 1);
                x1 = clampValue(x1, 0, w - 1);
                
                float h0 = (*input.data)[y * w + x0];
                float h1 = (*input.data)[y * w + x1];
                float finalHeight = h0 * (1.0f - tx) + h1 * tx;
                
                // Apply mask
                if (hasMask) {
                    float mask = (*maskData.data)[idx];
                    finalHeight = (*input.data)[idx] * (1.0f - mask) + finalHeight * mask;
                }
                
                (*result.data)[idx] = finalHeight;
            }
        }
        
        return result;
    }
    
    void ShearNode::drawContent() {
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Angle", &angle, -60.0f, 60.0f, "%.0f°")) dirty = true;
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Strength", &strength, 0.0f, 1.0f)) dirty = true;
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderInt("Bands", &bands, 1, 16)) dirty = true;
        ImGui::SetNextItemWidth(100);
        if (ImGui::SliderFloat("Width", &bandWidth, 0.05f, 0.5f)) dirty = true;
        if (ImGui::Checkbox("Bidirectional", &bidirectional)) dirty = true;
    }

    // ============================================================================
    // IMAGE CONTRACT / AUTHORING UTILITY NODE IMPLEMENTATIONS
    // ============================================================================

    NodeSystem::PinValue ResampleNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto source = getHeightInput(0, ctx);
        if (!source.isValid()) {
            ctx.addError(id, "Resample requires a single-channel source image");
            return NodeSystem::PinValue{};
        }

        int outW = clampValue(targetWidth, 2, 8192);
        int outH = clampValue(targetHeight, 2, 8192);
        if (matchReference) {
            auto reference = getHeightInput(1, ctx);
            if (reference.isValid()) {
                outW = reference.width;
                outH = reference.height;
            }
        }
        if (outW < 2 || outH < 2) {
            ctx.addError(id, "Resample target must be at least 2x2");
            return NodeSystem::PinValue{};
        }

        auto result = semanticMode == ResampleSemantic::Height
            ? createHeightOutput(outW, outH) : createMaskOutput(outW, outH);
        const int inW = source.width;
        const int inH = source.height;
        for (int y = 0; y < outH; ++y) {
            const float sy = (outH > 1) ? (static_cast<float>(y) * (inH - 1) / (outH - 1)) : 0.0f;
            const int y0 = clampValue(static_cast<int>(std::floor(sy)), 0, inH - 1);
            const int y1 = (std::min)(y0 + 1, inH - 1);
            const float ty = sy - y0;
            for (int x = 0; x < outW; ++x) {
                const float sx = (outW > 1) ? (static_cast<float>(x) * (inW - 1) / (outW - 1)) : 0.0f;
                float value = 0.0f;
                if (filter == ResampleFilter::Nearest) {
                    const int nx = clampValue(static_cast<int>(std::round(sx)), 0, inW - 1);
                    const int ny = clampValue(static_cast<int>(std::round(sy)), 0, inH - 1);
                    value = (*source.data)[ny * inW + nx];
                } else {
                    const int x0 = clampValue(static_cast<int>(std::floor(sx)), 0, inW - 1);
                    const int x1 = (std::min)(x0 + 1, inW - 1);
                    const float tx = sx - x0;
                    const float a = (*source.data)[y0 * inW + x0] * (1.0f - tx) + (*source.data)[y0 * inW + x1] * tx;
                    const float b = (*source.data)[y1 * inW + x0] * (1.0f - tx) + (*source.data)[y1 * inW + x1] * tx;
                    value = a * (1.0f - ty) + b * ty;
                }
                (*result.data)[y * outW + x] = value;
            }
        }
        return result;
    }

    void ResampleNode::drawContent() {
        int semantic = static_cast<int>(semanticMode);
        const char* semanticNames[] = { "Height", "Mask" };
        if (ImGui::Combo("Output", &semantic, semanticNames, 2)) {
            semanticMode = static_cast<ResampleSemantic>(semantic);
            syncSemantic();
            dirty = true;
        }
        if (ImGui::Checkbox("Match Reference", &matchReference)) dirty = true;
        ImGui::BeginDisabled(matchReference);
        if (ImGui::DragInt("Width", &targetWidth, 16, 2, 8192)) dirty = true;
        if (ImGui::DragInt("Height", &targetHeight, 16, 2, 8192)) dirty = true;
        ImGui::EndDisabled();
        int filterIndex = static_cast<int>(filter);
        const char* filterNames[] = { "Nearest", "Bilinear" };
        if (ImGui::Combo("Filter", &filterIndex, filterNames, 2)) {
            filter = static_cast<ResampleFilter>(filterIndex);
            dirty = true;
        }
    }

    NodeSystem::PinValue TransformNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto source = getHeightInput(0, ctx);
        if (!source.isValid()) {
            ctx.addError(id, "Transform requires a single-channel source image");
            return NodeSystem::PinValue{};
        }

        const int w = source.width;
        const int h = source.height;
        auto result = semanticMode == ResampleSemantic::Height
            ? createHeightOutput(w, h) : createMaskOutput(w, h);
        // 1.0 where this pixel's value came from real source data, 0.0 in the
        // padding a downscale/offset opens up - computed from the position
        // BEFORE Edge mode remaps it, so it stays correct regardless of which
        // Edge mode Out uses. Feed this into a downstream Blend's Mask input
        // to composite onto a base field without the base being summed/
        // overwritten in the area this content no longer covers.
        auto coverage = createMaskOutput(w, h);

        // Offsets are authored in meters; convert to pixels via the same
        // cellSize every other terrain node uses for its world-space math.
        const auto metric = getFieldMetric(ctx, w);
        const float offsetXPx = offsetXMeters / metric.cellSize;
        const float offsetZPx = offsetZMeters / metric.cellSize;
        const float invScaleX = 1.0f / (std::max)(scaleX, 1e-4f);
        const float invScaleZ = 1.0f / (std::max)(scaleZ, 1e-4f);
        const float rad = -rotationDegrees * (TerrainFieldMath::kPi / 180.0f);
        const float cosR = std::cos(rad);
        const float sinR = std::sin(rad);
        const float cx = (w - 1) * 0.5f;
        const float cz = (h - 1) * 0.5f;
        const float fw = static_cast<float>(w);
        const float fh = static_cast<float>(h);

        const float* src = source.data->data();
        float* dst = result.data->data();
        float* cov = coverage.data->data();

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                // Undo translate, then rotate, then scale to find where this
                // output pixel's value came from in the source field.
                const float ox = static_cast<float>(x) - cx - offsetXPx;
                const float oz = static_cast<float>(y) - cz - offsetZPx;
                const float rx = ox * cosR - oz * sinR;
                const float rz = ox * sinR + oz * cosR;
                float sx = rx * invScaleX + cx;
                float sz = rz * invScaleZ + cz;

                const bool inSource = sx >= 0.0f && sx <= fw - 1.0f && sz >= 0.0f && sz <= fh - 1.0f;
                cov[y * w + x] = inSource ? 1.0f : 0.0f;

                float value = 0.0f;
                bool skip = false;
                switch (edgeMode) {
                    case TransformEdgeMode::Wrap:
                        sx = std::fmod(std::fmod(sx, fw) + fw, fw);
                        sz = std::fmod(std::fmod(sz, fh) + fh, fh);
                        break;
                    case TransformEdgeMode::Zero:
                        if (!inSource) skip = true;
                        break;
                    case TransformEdgeMode::Clamp:
                    default:
                        sx = clampValue(sx, 0.0f, fw - 1.0f);
                        sz = clampValue(sz, 0.0f, fh - 1.0f);
                        break;
                }

                if (!skip) {
                    const int x0 = clampValue(static_cast<int>(std::floor(sx)), 0, w - 1);
                    const int x1 = (std::min)(x0 + 1, w - 1);
                    const int y0 = clampValue(static_cast<int>(std::floor(sz)), 0, h - 1);
                    const int y1 = (std::min)(y0 + 1, h - 1);
                    const float tx = sx - x0;
                    const float ty = sz - y0;
                    const float v00 = src[y0 * w + x0];
                    const float v10 = src[y0 * w + x1];
                    const float v01 = src[y1 * w + x0];
                    const float v11 = src[y1 * w + x1];
                    value = v00 * (1.0f - tx) * (1.0f - ty) + v10 * tx * (1.0f - ty)
                          + v01 * (1.0f - tx) * ty + v11 * tx * ty;
                }

                dst[y * w + x] = value;
            }
        }

        return outputIndex == 1 ? coverage : result;
    }

    void TransformNode::drawContent() {
        int semantic = static_cast<int>(semanticMode);
        const char* semanticNames[] = { "Height", "Mask" };
        if (ImGui::Combo("Type", &semantic, semanticNames, 2)) {
            semanticMode = static_cast<ResampleSemantic>(semantic);
            syncSemantic();
            dirty = true;
        }
        if (ImGui::DragFloat("Offset X (m)", &offsetXMeters, 0.5f)) dirty = true;
        if (ImGui::DragFloat("Offset Z (m)", &offsetZMeters, 0.5f)) dirty = true;
        if (ImGui::DragFloat("Scale X", &scaleX, 0.01f, 0.01f, 100.0f)) dirty = true;
        if (ImGui::DragFloat("Scale Z", &scaleZ, 0.01f, 0.01f, 100.0f)) dirty = true;
        if (ImGui::DragFloat("Rotation", &rotationDegrees, 0.5f, -360.0f, 360.0f)) dirty = true;
        int edge = static_cast<int>(edgeMode);
        const char* edgeNames[] = { "Clamp", "Wrap", "Zero" };
        if (ImGui::Combo("Edge", &edge, edgeNames, 3)) {
            edgeMode = static_cast<TransformEdgeMode>(edge);
            dirty = true;
        }
    }

    NodeSystem::PinValue ChannelExtractNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto input = getImageInput(0, ctx);
        if (!input.isValid() || input.channels < 1 || input.channels > 4) {
            ctx.addError(id, "Channel Extract requires a 1-4 channel image");
            return NodeSystem::PinValue{};
        }
        if (channel >= input.channels) {
            ctx.addError(id, "Requested channel does not exist in the input image");
            return NodeSystem::PinValue{};
        }
        auto result = createMaskOutput(input.width, input.height);
        const size_t pixels = input.pixelCount();
        for (size_t i = 0; i < pixels; ++i) {
            float value = (*input.data)[i * static_cast<size_t>(input.channels) + static_cast<size_t>(channel)];
            (*result.data)[i] = invert ? 1.0f - value : value;
        }
        return result;
    }

    void ChannelExtractNode::drawContent() {
        const char* names[] = { "R / Channel 0", "G / Channel 1", "B / Channel 2", "A / Channel 3" };
        if (ImGui::Combo("Channel", &channel, names, 4)) dirty = true;
        if (ImGui::Checkbox("Invert", &invert)) dirty = true;
    }

    NodeSystem::PinValue SplatComposeNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        NodeSystem::Image2DData channels[4];
        int w = 0, h = 0;
        for (int c = 0; c < 4; ++c) {
            // getMaskInput so an SI field (discharge, drainage area) is
            // brought into 0-1 instead of being clamped into a stencil.
            channels[c] = getMaskInput(c, ctx);
            if (!channels[c].isValid()) continue;
            if (w == 0) { w = channels[c].width; h = channels[c].height; }
            else if (channels[c].width != w || channels[c].height != h) {
                ctx.addError(id, "Splat channels must share a resolution; insert Resample");
                return NodeSystem::PinValue{};
            }
        }
        if (w < 1 || h < 1) {
            ctx.addError(id, "Splat Compose requires at least one mask input");
            return NodeSystem::PinValue{};
        }
        NodeSystem::Image2DData result;
        result.width = w; result.height = h; result.channels = 4;
        // The output pin declares PackedData; tagging the payload Mask made
        // the data disagree with its own pin, so any consumer reading the
        // semantic off the image saw a single-channel mask claim.
        result.semantic = NodeSystem::ImageSemantic::PackedData;
        result.data = std::make_shared<std::vector<float>>(static_cast<size_t>(w) * h * 4, 0.0f);
        const size_t pixels = static_cast<size_t>(w) * h;
        for (size_t i = 0; i < pixels; ++i) {
            float values[4] = {};
            float sum = 0.0f;
            for (int c = 0; c < 4; ++c) {
                if (channels[c].isValid()) values[c] = clampValue((*channels[c].data)[i], 0.0f, 1.0f);
                sum += values[c];
            }
            if (normalize) {
                if (sum > 1e-6f) for (float& value : values) value /= sum;
                else values[0] = 1.0f;
            }
            for (int c = 0; c < 4; ++c) (*result.data)[i * 4 + c] = values[c];
        }
        return result;
    }

    void SplatComposeNode::drawContent() {
        if (ImGui::Checkbox("Normalize Weights", &normalize)) dirty = true;
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(
                "On: the four channels are scaled to sum to 1 - correct for a\n"
                "SPLAT map, where they partition the surface.\n\n"
                "OFF is required when feeding Splat Output's Semantic input:\n"
                "Flow/Wetness/Ice/Hardness are independent measurements, and\n"
                "normalizing them makes each one depend on the other three.");
        }
        if (normalize) {
            ImGui::TextColored(ImVec4(0.72f, 0.72f, 0.78f, 1.0f),
                               "Splat mode - turn off for Semantic");
        }
    }

    NodeSystem::PinValue RemapNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto input = getHeightInput(0, ctx);
        if (!input.isValid()) {
            ctx.addError(id, "Remap requires a single-channel height input");
            return NodeSystem::PinValue{};
        }
        auto mask = getHeightInput(1, ctx);
        const bool hasMask = mask.isValid() && mask.width == input.width && mask.height == input.height;
        auto result = maskMode ? createMaskOutput(input.width, input.height)
                               : createHeightOutput(input.width, input.height);
        const float range = inputMax - inputMin;
        const float safeGamma = (std::max)(gamma, 0.01f);
        for (size_t i = 0; i < input.pixelCount(); ++i) {
            const float original = (*input.data)[i];
            float t = std::fabs(range) > 1e-8f ? (original - inputMin) / range : 0.0f;
            if (clampOutput) t = clampValue(t, 0.0f, 1.0f);
            t = std::pow((std::max)(t, 0.0f), 1.0f / safeGamma);
            float value = outputMin + t * (outputMax - outputMin);
            if (clampOutput) value = clampValue(value, (std::min)(outputMin, outputMax), (std::max)(outputMin, outputMax));
            const float amount = hasMask ? clampValue((*mask.data)[i], 0.0f, 1.0f) : 1.0f;
            (*result.data)[i] = original * (1.0f - amount) + value * amount;
        }
        return result;
    }

    void RemapNode::drawContent() {
        if (ImGui::Checkbox("Mask Output", &maskMode)) { syncSemantic(); dirty = true; }
        if (ImGui::DragFloat("Input Min", &inputMin, 0.01f)) dirty = true;
        if (ImGui::DragFloat("Input Max", &inputMax, 0.01f)) dirty = true;
        if (ImGui::DragFloat("Output Min", &outputMin, 0.01f)) dirty = true;
        if (ImGui::DragFloat("Output Max", &outputMax, 0.01f)) dirty = true;
        if (ImGui::DragFloat("Gamma", &gamma, 0.01f, 0.01f, 8.0f)) dirty = true;
        if (ImGui::Checkbox("Clamp", &clampOutput)) dirty = true;
    }

    NodeSystem::PinValue MaskAdjustNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto input = getHeightInput(0, ctx);
        const auto effectMask = getHeightInput(1, ctx);
        if (!input.isValid()) {
            ctx.addError(id, "Mask Adjust requires a single-channel mask input");
            return NodeSystem::PinValue{};
        }
        if (effectMask.isValid() &&
            (effectMask.width != input.width || effectMask.height != input.height)) {
            ctx.addError(id, "Mask Adjust Effect Mask must match the input resolution");
            return NodeSystem::PinValue{};
        }

        auto result = createMaskOutput(input.width, input.height);
        const float safeGamma = (std::max)(gamma, 0.05f);
        const float globalMix = clampValue(mix, 0.0f, 1.0f);
        for (size_t index = 0; index < input.pixelCount(); ++index) {
            const float original = (*input.data)[index];
            float adjusted = original * intensity + brightness;
            adjusted = (adjusted - 0.5f) * contrast + 0.5f;
            adjusted = std::pow((std::max)(adjusted, 0.0f), 1.0f / safeGamma);
            if (invert) adjusted = 1.0f - adjusted;
            if (clampOutput) adjusted = clampValue(adjusted, 0.0f, 1.0f);
            const float localMask = effectMask.isValid()
                ? clampValue((*effectMask.data)[index], 0.0f, 1.0f) : 1.0f;
            float value = original + (adjusted - original) * (globalMix * localMask);
            if (clampOutput) value = clampValue(value, 0.0f, 1.0f);
            (*result.data)[index] = value;
        }
        return result;
    }

    void MaskAdjustNode::drawContent() {
        bool edited = false;
        edited |= ImGui::SliderFloat("Intensity", &intensity, 0.0f, 4.0f);
        edited |= ImGui::SliderFloat("Brightness", &brightness, -1.0f, 1.0f);
        edited |= ImGui::SliderFloat("Contrast", &contrast, 0.0f, 4.0f);
        edited |= ImGui::SliderFloat("Gamma", &gamma, 0.05f, 4.0f);
        edited |= ImGui::SliderFloat("Mix", &mix, 0.0f, 1.0f);
        edited |= ImGui::Checkbox("Invert", &invert);
        edited |= ImGui::Checkbox("Clamp 0-1", &clampOutput);
        if (ImGui::Button("Reset")) {
            intensity = 1.0f; brightness = 0.0f; contrast = 1.0f;
            gamma = 1.0f; mix = 1.0f; invert = false; clampOutput = true;
            edited = true;
        }
        if (edited) dirty = true;
    }

    NodeSystem::PinValue MaskMorphologyNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        auto input = getHeightInput(0, ctx);
        if (!input.isValid()) {
            ctx.addError(id, "Mask Morphology requires a single-channel mask");
            return NodeSystem::PinValue{};
        }
        const int w = input.width, h = input.height;
        const int r = clampValue(radius, 1, 12);
        std::vector<float> current = *input.data;
        std::vector<float> horizontal(current.size());
        std::vector<float> vertical(current.size());
        for (int iteration = 0; iteration < clampValue(iterations, 1, 8); ++iteration) {
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    float value = operation == MaskMorphologyOp::Erode ? 1.0f : 0.0f;
                    float sum = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        const float sample = current[y * w + clampValue(x + k, 0, w - 1)];
                        if (operation == MaskMorphologyOp::Dilate) value = (std::max)(value, sample);
                        else if (operation == MaskMorphologyOp::Erode) value = (std::min)(value, sample);
                        else sum += sample;
                    }
                    horizontal[y * w + x] = operation == MaskMorphologyOp::Blur ? sum / (2 * r + 1) : value;
                }
            }
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    float value = operation == MaskMorphologyOp::Erode ? 1.0f : 0.0f;
                    float sum = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        const float sample = horizontal[clampValue(y + k, 0, h - 1) * w + x];
                        if (operation == MaskMorphologyOp::Dilate) value = (std::max)(value, sample);
                        else if (operation == MaskMorphologyOp::Erode) value = (std::min)(value, sample);
                        else sum += sample;
                    }
                    vertical[y * w + x] = operation == MaskMorphologyOp::Blur ? sum / (2 * r + 1) : value;
                }
            }
            current.swap(vertical);
        }
        auto result = createMaskOutput(w, h);
        *result.data = std::move(current);
        return result;
    }

    void MaskMorphologyNode::drawContent() {
        int operationIndex = static_cast<int>(operation);
        const char* names[] = { "Dilate", "Erode", "Blur" };
        if (ImGui::Combo("Operation", &operationIndex, names, 3)) {
            operation = static_cast<MaskMorphologyOp>(operationIndex);
            dirty = true;
        }
        if (ImGui::DragInt("Radius", &radius, 1, 1, 12)) dirty = true;
        if (ImGui::DragInt("Iterations", &iterations, 1, 1, 8)) dirty = true;
    }

    namespace {
        struct TerrainMetricScale {
            float cellSize = 1.0f;
            float heightScale = 1.0f;
            float worldScale = 1.0f;
        };

        TerrainMetricScale resolveTerrainMetricScale(NodeSystem::EvaluationContext& ctx, int width) {
            TerrainMetricScale scale;
            if (auto* terrainCtx = ctx.getDomainContext<TerrainContext>()) {
                scale.worldScale = (std::max)(terrainCtx->scale_xz, 1.0f);
                scale.heightScale = (std::max)(terrainCtx->scale_y, 0.1f);
                scale.cellSize = scale.worldScale / (std::max)(width - 1, 1);
            }
            return scale;
        }

        TerrainFieldMath::FieldMetric asFieldMetric(const TerrainMetricScale& scale) {
            TerrainFieldMath::FieldMetric metric;
            metric.worldScale = scale.worldScale;
            metric.heightScale = scale.heightScale;
            metric.cellSize = (std::max)(scale.cellSize, 1e-5f);
            return metric;
        }

        bool sameImageExtent(const NodeSystem::Image2DData& image, int width, int height) {
            return !image.isValid() || (image.width == width && image.height == height);
        }

        float normalizedFlowValue(const NodeSystem::Image2DData& flow, size_t index, float maximum) {
            if (!flow.isValid()) return 0.0f;
            const float value = (std::max)((*flow.data)[index], 0.0f);
            return maximum > 1e-6f ? clampValue(value / maximum, 0.0f, 1.0f) : 0.0f;
        }

        /**
         * @brief Slope in 0-1, on the one curve the whole graph now shares.
         *
         * This used to return degrees/60, which saturated every face steeper
         * than 60 degrees to a flat 1.0 and read a 45 degree slope as 0.75
         * while Terrain Analysis read the same pixel as 0.50. That single
         * disagreement is why Surface Composer and Auto Splat produced
         * different splat maps from the same terrain.
         */
        float surfaceSlope01(const NodeSystem::Image2DData& height, int x, int y,
                             const TerrainMetricScale& scale) {
            if (!height.isValid() || !height.data) return 0.0f;
            return TerrainFieldMath::slope01(TerrainFieldMath::gradientAt(
                *height.data, height.width, height.height, x, y, asFieldMetric(scale)));
        }

        float directionalExposure01(const NodeSystem::Image2DData& height, int x, int y,
                                    const TerrainMetricScale& scale, float azimuthDegrees,
                                    float elevationDegrees) {
            const int w = height.width;
            const int h = height.height;
            const int xl = clampValue(x - 1, 0, w - 1);
            const int xr = clampValue(x + 1, 0, w - 1);
            const int yu = clampValue(y - 1, 0, h - 1);
            const int yd = clampValue(y + 1, 0, h - 1);
            const float dx = ((*height.data)[y * w + xr] - (*height.data)[y * w + xl]) * scale.heightScale /
                ((std::max)(2.0f * scale.cellSize, 1e-6f));
            const float dz = ((*height.data)[yd * w + x] - (*height.data)[yu * w + x]) * scale.heightScale /
                ((std::max)(2.0f * scale.cellSize, 1e-6f));
            float nx = -dx, ny = 1.0f, nz = -dz;
            const float normalLength = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (normalLength > 1e-6f) { nx /= normalLength; ny /= normalLength; nz /= normalLength; }
            const float azimuth = azimuthDegrees * 0.0174532925f;
            const float elevation = elevationDegrees * 0.0174532925f;
            const float sx = std::sin(azimuth) * std::cos(elevation);
            const float sy = std::sin(elevation);
            const float sz = std::cos(azimuth) * std::cos(elevation);
            return clampValue(nx * sx + ny * sy + nz * sz, 0.0f, 1.0f);
        }

        float positiveConcavity(const NodeSystem::Image2DData& height, int x, int y) {
            const int w = height.width;
            const int h = height.height;
            const int xl = clampValue(x - 1, 0, w - 1);
            const int xr = clampValue(x + 1, 0, w - 1);
            const int yu = clampValue(y - 1, 0, h - 1);
            const int yd = clampValue(y + 1, 0, h - 1);
            const float center = (*height.data)[y * w + x];
            const float neighborAverage = ((*height.data)[y * w + xl] + (*height.data)[y * w + xr] +
                (*height.data)[yu * w + x] + (*height.data)[yd * w + x]) * 0.25f;
            return (std::max)(neighborAverage - center, 0.0f);
        }

        float interpolatedPatchNoise(float u, float v, float scale, int seed) {
            const float px = u * scale;
            const float py = v * scale;
            const int x0 = static_cast<int>(std::floor(px));
            const int y0 = static_cast<int>(std::floor(py));
            const float txRaw = px - static_cast<float>(x0);
            const float tyRaw = py - static_cast<float>(y0);
            const float tx = txRaw * txRaw * (3.0f - 2.0f * txRaw);
            const float ty = tyRaw * tyRaw * (3.0f - 2.0f * tyRaw);
            const float a = simpleNoise(x0, y0, seed);
            const float b = simpleNoise(x0 + 1, y0, seed);
            const float c = simpleNoise(x0, y0 + 1, seed);
            const float d = simpleNoise(x0 + 1, y0 + 1, seed);
            const float top = a + (b - a) * tx;
            const float bottom = c + (d - c) * tx;
            return top + (bottom - top) * ty;
        }

        float maximumImageValue(const NodeSystem::Image2DData& image) {
            if (!image.isValid()) return 0.0f;
            float maximum = 0.0f;
            for (float value : *image.data) maximum = (std::max)(maximum, (std::max)(value, 0.0f));
            return maximum;
        }
    }

    NodeSystem::PinValue WetnessMapNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto flow = getHeightInput(1, ctx);
        const auto soil = getHeightInput(2, ctx);
        if (!height.isValid() || height.width < 2 || height.height < 2) {
            ctx.addError(id, "Wetness Map requires at least a 2x2 height input");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(flow, height.width, height.height) || !sameImageExtent(soil, height.width, height.height)) {
            ctx.addError(id, "Wetness Map inputs must have matching resolutions");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, w);
        const float maxFlow = maximumImageValue(flow);
        float maxConcavity = 1e-6f;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                maxConcavity = (std::max)(maxConcavity, positiveConcavity(height, x, y));

        auto result = createMaskOutput(w, h);
        const float influenceSum = (std::max)(flowInfluence + concavityInfluence + flatnessInfluence, 1e-6f);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t index = static_cast<size_t>(y) * w + x;
                const float slope = surfaceSlope01(height, x, y, metric);
                const float flatness = 1.0f - slope;
                const float concavity = clampValue(positiveConcavity(height, x, y) / maxConcavity, 0.0f, 1.0f);
                const float flowValue = normalizedFlowValue(flow, index, maxFlow);
                const float retention = soil.isValid() ? (0.55f + 0.45f * clampValue((*soil.data)[index], 0.0f, 1.0f)) : 1.0f;
                float wetness = (flowValue * flowInfluence + concavity * concavityInfluence +
                    flatness * flatnessInfluence) / influenceSum;
                wetness *= retention * (1.0f - evaporation);
                (*result.data)[index] = clampValue(wetness, 0.0f, 1.0f);
            }
        }
        return result;
    }

    void WetnessMapNode::drawContent() {
        if (ImGui::SliderFloat("Flow", &flowInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Concavity", &concavityInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Flatness", &flatnessInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Evaporation", &evaporation, 0.0f, 1.0f)) dirty = true;
    }

    NodeSystem::PinValue SoilDepthNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto deposition = getHeightInput(1, ctx);
        const auto hardness = getHeightInput(2, ctx);
        const auto flow = inputs.size() > 3 ? getHeightInput(3, ctx) : NodeSystem::Image2DData{};
        if (!height.isValid() || height.width < 2 || height.height < 2) {
            ctx.addError(id, "Soil Depth requires at least a 2x2 height input");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(deposition, height.width, height.height) ||
            !sameImageExtent(hardness, height.width, height.height) ||
            !sameImageExtent(flow, height.width, height.height)) {
            ctx.addError(id, "Soil Depth inputs must have matching resolutions");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, w);
        const float maxDeposition = maximumImageValue(deposition);
        const float maxFlow = maximumImageValue(flow);
        float maxConcavity = 1e-6f;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                maxConcavity = (std::max)(maxConcavity, positiveConcavity(height, x, y));

        auto result = createMaskOutput(w, h);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t index = static_cast<size_t>(y) * w + x;
                const float slope = surfaceSlope01(height, x, y, metric);
                const float flatness = 1.0f - slope;
                const float rock = hardness.isValid() ? clampValue((*hardness.data)[index], 0.0f, 1.0f) : 0.35f;
                const float depositionValue = normalizedFlowValue(deposition, index, maxDeposition);
                const float flowValue = normalizedFlowValue(flow, index, maxFlow);
                const float concavity = clampValue(positiveConcavity(height, x, y) / maxConcavity, 0.0f, 1.0f);

                // Residual soil: weathered in place, so bedrock hardness gates
                // it - but only partly, see hardnessInfluence.
                float soilDepth = production * (1.0f - rock * hardnessInfluence) *
                                  (0.25f + 0.75f * flatness);
                // The erosion sim's own deposition field, when there is one.
                soilDepth += depositionInfluence * depositionValue * flatness;
                // Transport proxy from accumulation alone. Discharge that has
                // slowed drops its load; discharge still on a grade cuts. The
                // squared flatness keeps the deposit on valley floors and fans
                // rather than smearing it up the banks.
                soilDepth += transportInfluence * flowValue * flatness * flatness;
                soilDepth -= channelScour * flowValue * slope;
                soilDepth += concavityInfluence * concavity;
                soilDepth *= clampValue(1.0f - slope * slopeLoss, 0.0f, 1.0f);
                (*result.data)[index] = clampValue(soilDepth, 0.0f, 1.0f);
            }
        }
        return result;
    }

    void SoilDepthNode::drawContent() {
        if (ImGui::SliderFloat("Production", &production, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Deposition", &depositionInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Erosion sim's deposition field");
        if (ImGui::SliderFloat("Transport", &transportInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Soil left where discharge slows down");
        if (ImGui::SliderFloat("Channel Scour", &channelScour, 0.0f, 2.0f)) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Soil stripped where discharge is still on a grade");
        if (ImGui::SliderFloat("Concavity", &concavityInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Hardness", &hardnessInfluence, 0.0f, 1.0f)) dirty = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Bedrock suppression of soil production.\nStrata hardness is banded by elevation; at 1.0 those bands appear as contour rings.");
        if (ImGui::SliderFloat("Slope Loss", &slopeLoss, 0.0f, 2.0f)) dirty = true;
    }

    NodeSystem::PinValue CraterCalderaNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto placement = getHeightInput(1, ctx);
        if (!height.isValid() || height.width < 4 || height.height < 4) {
            ctx.addError(id, "Crater / Caldera requires at least a 4x4 height input");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(placement, height.width, height.height)) {
            ctx.addError(id, "Crater / Caldera inputs must have matching resolutions");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, w);
        const float heightScale = (std::max)(metric.heightScale, 1e-5f);
        const float cellSize = (std::max)(metric.cellSize, 1e-5f);

        std::vector<float> heightData = *height.data;
        std::vector<float> craterMask(static_cast<size_t>(w) * h, 0.0f);
        std::vector<float> rimMask(static_cast<size_t>(w) * h, 0.0f);
        std::vector<float> hardnessMask(static_cast<size_t>(w) * h, 0.0f);

        auto hash01 = [](uint32_t v) {
            v ^= v >> 15; v *= 0x2c1b3c6du; v ^= v >> 12; v *= 0x297a2d39u; v ^= v >> 15;
            return static_cast<float>(v & 0xFFFFFFu) / static_cast<float>(0x1000000);
        };

        const int craterCount = clampValue(count, 1, 64);
        for (int c = 0; c < craterCount; ++c) {
            const uint32_t base = static_cast<uint32_t>(seed) * 2654435761u +
                                  static_cast<uint32_t>(c) * 40503u;
            // Rejection sampling against the placement mask, with a bounded
            // number of tries: an all-zero mask must not spin forever, and it
            // must not silently place the crater anywhere either.
            int cx = -1, cy = -1;
            for (int attempt = 0; attempt < 64; ++attempt) {
                const int tx = static_cast<int>(hash01(base + attempt * 7919u) * (w - 1));
                const int ty = static_cast<int>(hash01(base + attempt * 7919u + 104729u) * (h - 1));
                if (!placement.isValid()) { cx = tx; cy = ty; break; }
                const float allow = clampValue(
                    (*placement.data)[static_cast<size_t>(ty) * w + tx], 0.0f, 1.0f);
                if (allow >= 0.5f) { cx = tx; cy = ty; break; }
            }
            if (cx < 0) continue; // mask left nowhere to put it; say nothing false

            const float variation = 1.0f + (hash01(base + 31u) * 2.0f - 1.0f) *
                                    clampValue(radiusVariation, 0.0f, 0.95f);
            const float radius = (std::max)(craterRadius * variation, cellSize);
            const float coneRadius = radius * clampValue(coneRadiusScale, 1.0f, 20.0f);
            const float outerRadius = (std::max)(coneRadius, radius * 3.0f);
            const int span = static_cast<int>(std::ceil(outerRadius / cellSize));
            const float floorR = clampValue(floorFraction, 0.0f, 0.9f);
            const float caldera = clampValue(calderaRatio, 0.0f, 0.95f);

            for (int oy = -span; oy <= span; ++oy) {
                const int py = cy + oy;
                if (py < 0 || py >= h) continue;
                for (int ox = -span; ox <= span; ++ox) {
                    const int px = cx + ox;
                    if (px < 0 || px >= w) continue;
                    const size_t idx = static_cast<size_t>(py) * w + px;
                    const float distance = std::sqrt(static_cast<float>(ox * ox + oy * oy)) * cellSize;

                    float delta = 0.0f;

                    // 1. The cone. Everything else is cut into it.
                    if (coneHeight > 0.0f && distance < coneRadius) {
                        const float t = 1.0f - distance / coneRadius;
                        delta += coneHeight * t * t;
                    }

                    const float r = distance / radius;
                    if (r <= 1.0f) {
                        // 2. Excavated bowl: flat floor, then a wall rising to
                        // the rim crest at r = 1.
                        float bowl;
                        if (r <= floorR) {
                            bowl = 1.0f;
                        } else {
                            const float wallT = (r - floorR) / (std::max)(1.0f - floorR, 1e-5f);
                            bowl = 1.0f - wallT * wallT;
                        }
                        delta -= craterDepth * bowl;
                        craterMask[idx] = (std::max)(craterMask[idx], bowl);

                        // 3. A collapsed summit is the same bowl cut deeper
                        // inside the caldera ring, with a terrace at its edge.
                        if (caldera > 0.0f && r <= caldera) {
                            const float ct = 1.0f - r / (std::max)(caldera, 1e-5f);
                            delta -= craterDepth * 0.55f * ct * ct;
                        }
                    }

                    // 4. Rim crest: a ring, not a step.
                    const float rimT = 1.0f - clampValue(std::abs(r - 1.0f) / 0.35f, 0.0f, 1.0f);
                    const float rim = rimT * rimT * (3.0f - 2.0f * rimT);
                    delta += rimHeight * rim;
                    rimMask[idx] = (std::max)(rimMask[idx], rim);

                    // 5. Ejecta blanket outside the rim.
                    if (r > 1.0f && ejectaStrength > 0.0f) {
                        const float blanket = std::pow(1.0f / r, ejectaFalloff);
                        delta += rimHeight * ejectaStrength * blanket;
                    }

                    // Fresh volcanic rock, strongest at the vent.
                    if (distance < coneRadius) {
                        hardnessMask[idx] = (std::max)(hardnessMask[idx],
                            clampValue(1.0f - distance / coneRadius, 0.0f, 1.0f));
                    }

                    heightData[idx] += delta / heightScale;
                }
            }
            if (ctx.isCancelled()) return NodeSystem::PinValue{};
        }

        NodeSystem::Image2DData result;
        switch (outputIndex) {
            case 1: result = createMaskOutput(w, h); *result.data = craterMask; break;
            case 2: result = createMaskOutput(w, h); *result.data = rimMask; break;
            case 3: result = createMaskOutput(w, h); *result.data = hardnessMask; break;
            default: result = createHeightOutput(w, h); *result.data = heightData; break;
        }
        return result;
    }

    void CraterCalderaNode::drawContent() {
        bool edited = false;
        edited |= ImGui::SliderInt("Count", &count, 1, 32);
        edited |= ImGui::DragInt("Seed", &seed);
        edited |= ImGui::DragFloat("Radius", &craterRadius, 5.0f, 1.0f, 100000.0f, "%.0f m");
        edited |= ImGui::SliderFloat("Radius Var", &radiusVariation, 0.0f, 0.95f);
        edited |= ImGui::DragFloat("Depth", &craterDepth, 2.0f, 0.0f, 20000.0f, "%.0f m");
        edited |= ImGui::DragFloat("Rim Height", &rimHeight, 1.0f, 0.0f, 20000.0f, "%.0f m");
        ImGui::Separator();
        edited |= ImGui::DragFloat("Cone Height", &coneHeight, 5.0f, 0.0f, 20000.0f, "%.0f m");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("0 gives a bare impact crater in flat ground");
        edited |= ImGui::SliderFloat("Cone Radius x", &coneRadiusScale, 1.0f, 12.0f, "%.2f");
        edited |= ImGui::SliderFloat("Floor", &floorFraction, 0.0f, 0.9f);
        edited |= ImGui::SliderFloat("Caldera", &calderaRatio, 0.0f, 0.95f);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("0 = simple crater. Above 0 the summit collapses.");
        edited |= ImGui::SliderFloat("Ejecta", &ejectaStrength, 0.0f, 2.0f);
        edited |= ImGui::SliderFloat("Ejecta Falloff", &ejectaFalloff, 0.5f, 8.0f);
        if (edited) dirty = true;
    }

    NodeSystem::PinValue PlateTectonicsNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto mask = getHeightInput(1, ctx);
        if (!height.isValid()) {
            ctx.addError(id, "Plate Tectonics requires a height input");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(mask, height.width, height.height)) {
            ctx.addError(id, "Plate Tectonics Mask must match the height resolution");
            return NodeSystem::PinValue{};
        }

        const int w = height.width, h = height.height;
        const int count = clampValue(plateCount, 2, 24);
        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, w);
        const float heightScale = (std::max)(std::abs(metric.heightScale), 0.001f);
        const float effectiveScale = (std::max)(plateScaleMeters, 10.0f);
        std::vector<ImVec2> centers(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            const float cx = simpleNoise(i * 13 + 7, seed, seed + 31) - 0.5f;
            const float cz = simpleNoise(i * 29 + 3, seed + 17, seed + 71) - 0.5f;
            centers[static_cast<size_t>(i)] = ImVec2(cx * metric.worldScale, cz * metric.worldScale);
        }
        std::array<NodeSystem::Image2DData, 4> result = {
            createHeightOutput(w, h), createMaskOutput(w, h),
            createMaskOutput(w, h), createMaskOutput(w, h)
        };
        const float requestedReliefMeters = (std::max)(upliftMeters + riftDepthMeters, 0.0f);
        const float slopeSafeWidth = requestedReliefMeters / std::tan(32.0f * 0.0174532925f);
        const float envelopeWidth = (std::max)(boundaryWidthMeters * 5.0f,
                                               (std::max)(slopeSafeWidth, 5.0f));
        for (int y = 0; y < h; ++y) {
            const float v = h > 1 ? static_cast<float>(y) / (h - 1) : 0.0f;
            for (int x = 0; x < w; ++x) {
                const float u = w > 1 ? static_cast<float>(x) / (w - 1) : 0.0f;
                const size_t index = static_cast<size_t>(y) * w + x;
                const float worldX = (u - 0.5f) * metric.worldScale;
                const float worldZ = (v - 0.5f) * metric.worldScale;
                // Domain warping prevents the straight Voronoi bisectors from
                // becoming artificial polygon walls in the displaced terrain.
                const float domainWarpScale = (std::max)(effectiveScale * 0.65f, 10.0f);
                const float warpX = (landformFbm(worldX / domainWarpScale,
                    worldZ / domainWarpScale, seed + 503, 3, 0.53f) - 0.5f) *
                    boundaryWidthMeters * 2.5f;
                const float warpZ = (landformFbm(worldX / domainWarpScale,
                    worldZ / domainWarpScale, seed + 907, 3, 0.53f) - 0.5f) *
                    boundaryWidthMeters * 2.5f;
                const float sampleX = worldX + warpX;
                const float sampleZ = worldZ + warpZ;
                float nearest = FLT_MAX, second = FLT_MAX;
                int nearestPlate = 0, secondPlate = 1;
                for (int p = 0; p < count; ++p) {
                    const ImVec2 c = centers[static_cast<size_t>(p)];
                    const float dx = sampleX - c.x, dz = sampleZ - c.y;
                    const float distance = std::sqrt(dx * dx + dz * dz);
                    if (distance < nearest) {
                        second = nearest; secondPlate = nearestPlate;
                        nearest = distance; nearestPlate = p;
                    } else if (distance < second) {
                        second = distance; secondPlate = p;
                    }
                }
                const float boundary = 1.0f - landformSmoothstep(
                    0.0f, (std::max)(boundaryWidthMeters, 1.0f), second - nearest);
                // Height deformation uses a much wider tectonic influence than
                // the diagnostic boundary mask. This creates mountain belts and
                // rift basins instead of extruded lines.
                // A heightfield cannot represent an overhang. Guarantee that a
                // requested vertical displacement is spread over enough world
                // distance to enter erosion as a broad slope, not a one-cell
                // wall. Boundary remains the sharp diagnostic/fracture field.
                const float tectonicEnvelope = 1.0f - landformSmoothstep(
                    0.0f, envelopeWidth, second - nearest);
                const int pairKey = (std::min)(nearestPlate, secondPlate) * 97 +
                                    (std::max)(nearestPlate, secondPlate) * 193;
                const float convergence = simpleNoise(pairKey, seed + 101, seed + 211);
                const float convergent = landformSmoothstep(0.46f, 0.62f, convergence);
                const float divergent = 1.0f - landformSmoothstep(0.32f, 0.48f, convergence);
                const float interior = (landformFbm(worldX / effectiveScale, worldZ / effectiveScale,
                    seed + nearestPlate * 37, 4, 0.52f) - 0.5f) * 2.0f;
                const float authoredMask = mask.isValid()
                    ? clampValue((*mask.data)[index], 0.0f, 1.0f) : 1.0f;
                const float uplift = clampValue(tectonicEnvelope * convergent +
                    (0.5f + 0.5f * interior) * interiorWarp * (1.0f - boundary), 0.0f, 1.0f);
                const float displacementMeters = uplift * upliftMeters -
                    tectonicEnvelope * divergent * riftDepthMeters;
                (*result[0].data)[index] = (*height.data)[index] +
                    displacementMeters / heightScale * authoredMask;
                (*result[1].data)[index] = uplift * authoredMask;
                (*result[2].data)[index] = boundary * authoredMask;
                (*result[3].data)[index] = count > 1
                    ? static_cast<float>(nearestPlate) / static_cast<float>(count - 1) : 0.0f;
            }
        }
        for (int i = 0; i < 4; ++i) ctx.setCachedValue(id, i, result[static_cast<size_t>(i)]);
        return outputIndex >= 0 && outputIndex < 4
            ? NodeSystem::PinValue{result[static_cast<size_t>(outputIndex)]} : NodeSystem::PinValue{};
    }

    void PlateTectonicsNode::drawContent() {
        if (ImGui::Button("Reset Gentle Tectonics")) {
            plateCount = 7; plateScaleMeters = 900.0f; upliftMeters = 18.0f;
            riftDepthMeters = 6.0f; boundaryWidthMeters = 90.0f;
            interiorWarp = 0.12f; seed = 271; dirty = true;
        }
        if (ImGui::DragInt("Plate Count", &plateCount, 1, 2, 24)) dirty = true;
        if (ImGui::DragFloat("Plate Scale", &plateScaleMeters, 10.0f, 10.0f, 100000.0f, "%.0f m")) dirty = true;
        if (ImGui::DragFloat("Uplift", &upliftMeters, 1.0f, 0.0f, 5000.0f, "%.0f m")) dirty = true;
        if (ImGui::DragFloat("Rift Depth", &riftDepthMeters, 1.0f, 0.0f, 5000.0f, "%.0f m")) dirty = true;
        if (ImGui::DragFloat("Boundary Width", &boundaryWidthMeters, 1.0f, 1.0f, 10000.0f, "%.0f m")) dirty = true;
        if (ImGui::SliderFloat("Interior Warp", &interiorWarp, 0.0f, 1.0f)) dirty = true;
        if (ImGui::DragInt("Seed", &seed)) dirty = true;
    }

    NodeSystem::PinValue FoldNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto compression = getHeightInput(1, ctx);
        if (!height.isValid()) {
            ctx.addError(id, "Fold requires a height input");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(compression, height.width, height.height)) {
            ctx.addError(id, "Fold Compression must match the height resolution");
            return NodeSystem::PinValue{};
        }
        const int w = height.width, h = height.height;
        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, w);
        const float heightScale = (std::max)(std::abs(metric.heightScale), 0.001f);
        const float wavelength = (std::max)(wavelengthMeters, 1.0f);
        const float angle = directionDegrees * 0.0174532925f;
        std::array<NodeSystem::Image2DData, 3> result = {
            createHeightOutput(w, h), createMaskOutput(w, h), createMaskOutput(w, h)
        };
        for (int y = 0; y < h; ++y) {
            const float v = h > 1 ? static_cast<float>(y) / (h - 1) : 0.0f;
            for (int x = 0; x < w; ++x) {
                const float u = w > 1 ? static_cast<float>(x) / (w - 1) : 0.0f;
                const size_t index = static_cast<size_t>(y) * w + x;
                const float worldX = (u - 0.5f) * metric.worldScale;
                const float worldZ = (v - 0.5f) * metric.worldScale;
                const float projected = worldX * std::cos(angle) + worldZ * std::sin(angle);
                const float warp = (landformFbm(worldX / (wavelength * 2.8f),
                    worldZ / (wavelength * 2.8f), seed, 3, 0.55f) - 0.5f) * wavelength * pinch;
                const float phase = (projected + warp) / wavelength * 6.283185307f;
                const float sine = std::sin(phase);
                const float shaped = clampValue(sine + asymmetry * (sine * sine - 0.5f), -1.0f, 1.0f);
                const float amount = compression.isValid()
                    ? clampValue((*compression.data)[index], 0.0f, 1.0f) : 1.0f;
                const float foldMask = clampValue(std::abs(shaped) * amount, 0.0f, 1.0f);
                const float hinge = std::pow(clampValue(1.0f - std::abs(std::cos(phase)), 0.0f, 1.0f), 2.0f);
                (*result[0].data)[index] = (*height.data)[index] +
                    shaped * amplitudeMeters / heightScale * amount;
                (*result[1].data)[index] = foldMask;
                (*result[2].data)[index] = clampValue(hinge * fractureStrength * amount, 0.0f, 1.0f);
            }
        }
        for (int i = 0; i < 3; ++i) ctx.setCachedValue(id, i, result[static_cast<size_t>(i)]);
        return outputIndex >= 0 && outputIndex < 3
            ? NodeSystem::PinValue{result[static_cast<size_t>(outputIndex)]} : NodeSystem::PinValue{};
    }

    void FoldNode::drawContent() {
        if (ImGui::Button("Reset Gentle Fold")) {
            wavelengthMeters = 180.0f; amplitudeMeters = 6.0f;
            directionDegrees = 35.0f; asymmetry = 0.25f; pinch = 0.35f;
            fractureStrength = 0.55f; seed = 419; dirty = true;
        }
        if (ImGui::DragFloat("Wavelength", &wavelengthMeters, 1.0f, 1.0f, 100000.0f, "%.0f m")) dirty = true;
        if (ImGui::DragFloat("Amplitude", &amplitudeMeters, 0.5f, 0.0f, 5000.0f, "%.1f m")) dirty = true;
        if (ImGui::DragFloat("Direction", &directionDegrees, 1.0f, 0.0f, 360.0f, "%.0f deg")) dirty = true;
        if (ImGui::SliderFloat("Asymmetry", &asymmetry, -0.95f, 0.95f)) dirty = true;
        if (ImGui::SliderFloat("Pinch / Warp", &pinch, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Fracture", &fractureStrength, 0.0f, 1.0f)) dirty = true;
        if (ImGui::DragInt("Seed", &seed)) dirty = true;
    }

    NodeSystem::PinValue LithologyNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto warp = getHeightInput(1, ctx);
        if (!height.isValid()) {
            ctx.addError(id, "Lithology requires a height input");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(warp, height.width, height.height)) {
            ctx.addError(id, "Lithology Warp must match the height resolution");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, w);
        const float azimuth = dipAzimuth * 0.0174532925f;
        const float dip = std::tan(dipDegrees * 0.0174532925f);
        const float thickness = (std::max)(layerThickness, 0.05f);
        const int count = clampValue(layerCount, 2, 32);
        std::array<NodeSystem::Image2DData, 4> result = {
            createMaskOutput(w, h), createMaskOutput(w, h),
            createMaskOutput(w, h), createMaskOutput(w, h)
        };

        for (int y = 0; y < h; ++y) {
            const float v = h > 1 ? static_cast<float>(y) / (h - 1) : 0.0f;
            for (int x = 0; x < w; ++x) {
                const float u = w > 1 ? static_cast<float>(x) / (w - 1) : 0.0f;
                const size_t index = static_cast<size_t>(y) * w + x;
                const float worldX = (u - 0.5f) * metric.worldScale;
                const float worldZ = (v - 0.5f) * metric.worldScale;
                const float projected = worldX * std::cos(azimuth) + worldZ * std::sin(azimuth);
                const float warpOffset = warp.isValid()
                    ? (clampValue((*warp.data)[index], 0.0f, 1.0f) - 0.5f) * thickness * warpStrength
                    : 0.0f;
                const float layerCoordinate = ((*height.data)[index] * metric.heightScale + projected * dip + warpOffset) / thickness;
                const int rawLayer = static_cast<int>(std::floor(layerCoordinate));
                const int layerIndex = ((rawLayer % count) + count) % count;
                const float geologyId = count > 1 ? static_cast<float>(layerIndex) / (count - 1) : 0.0f;
                const float alternating = (layerIndex & 1) ? 0.22f : 0.78f;
                const float randomLayer = simpleNoise(layerIndex, 0, seed);
                const float layerHardness = alternating * 0.72f + randomLayer * 0.28f;
                const float hardness = clampValue(baseHardness +
                    (layerHardness - 0.5f) * hardnessContrast * 1.6f, 0.0f, 1.0f);
                const float layerPermeability = clampValue(basePermeability +
                    ((1.0f - hardness) - 0.5f) * permeabilityContrast * 1.5f, 0.0f, 1.0f);
                const float phase = layerCoordinate - std::floor(layerCoordinate);
                const float boundaryDistance = (std::min)(phase, 1.0f - phase) * 2.0f;
                const float layerBoundary = 1.0f - landformSmoothstep(0.0f, 0.22f, boundaryDistance);
                const float fractureNoise = landformFbm(
                    worldX / (std::max)(fractureScaleMeters, 0.1f),
                    worldZ / (std::max)(fractureScaleMeters, 0.1f), seed + 811, 3, 0.55f);
                const float fracture = clampValue(layerBoundary * 0.65f +
                    clampValue((fractureNoise - (1.0f - fractureDensity)) * 3.0f, 0.0f, 1.0f), 0.0f, 1.0f);
                (*result[0].data)[index] = hardness;
                (*result[1].data)[index] = geologyId;
                (*result[2].data)[index] = clampValue(layerPermeability + fracture * 0.28f, 0.0f, 1.0f);
                (*result[3].data)[index] = fracture;
            }
        }
        for (int i = 0; i < 4; ++i) ctx.setCachedValue(id, i, result[static_cast<size_t>(i)]);
        return (outputIndex >= 0 && outputIndex < 4)
            ? NodeSystem::PinValue{result[static_cast<size_t>(outputIndex)]}
            : NodeSystem::PinValue{};
    }

    void LithologyNode::drawContent() {
        if (ImGui::DragInt("Layer Count", &layerCount, 1, 2, 32)) dirty = true;
        if (ImGui::DragFloat("Thickness", &layerThickness, 0.1f, 0.05f, 1000.0f)) dirty = true;
        if (ImGui::SliderFloat("Base Hardness", &baseHardness, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Contrast", &hardnessContrast, 0.0f, 1.0f)) dirty = true;
        if (ImGui::DragFloat("Dip", &dipDegrees, 0.25f, -75.0f, 75.0f, "%.1f deg")) dirty = true;
        if (ImGui::DragFloat("Azimuth", &dipAzimuth, 1.0f, 0.0f, 360.0f, "%.0f deg")) dirty = true;
        if (ImGui::SliderFloat("Warp", &warpStrength, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Base Permeability", &basePermeability, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Permeability Contrast", &permeabilityContrast, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Fracture Density", &fractureDensity, 0.0f, 1.0f)) dirty = true;
        if (ImGui::DragFloat("Fracture Scale", &fractureScaleMeters, 0.25f, 0.1f, 10000.0f, "%.1f m")) dirty = true;
        if (ImGui::DragInt("Seed", &seed)) dirty = true;
    }

    NodeSystem::PinValue StrataNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto hardnessInput = getHeightInput(1, ctx);
        const auto mask = getHeightInput(2, ctx);
        if (!height.isValid()) {
            ctx.addError(id, "Strata requires a height input");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(hardnessInput, height.width, height.height) || !sameImageExtent(mask, height.width, height.height)) {
            ctx.addError(id, "Strata inputs must have matching resolutions");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, w);
        const float azimuth = dipAzimuth * 0.0174532925f;
        const float dip = std::tan(dipDegrees * 0.0174532925f);
        const float thickness = (std::max)(layerThickness, 0.05f);
        std::array<NodeSystem::Image2DData, 4> result = {
            createHeightOutput(w, h), createMaskOutput(w, h),
            createMaskOutput(w, h), createMaskOutput(w, h)
        };

        for (int y = 0; y < h; ++y) {
            const float v = h > 1 ? static_cast<float>(y) / (h - 1) : 0.0f;
            for (int x = 0; x < w; ++x) {
                const float u = w > 1 ? static_cast<float>(x) / (w - 1) : 0.0f;
                const size_t index = static_cast<size_t>(y) * w + x;
                const float worldX = (u - 0.5f) * metric.worldScale;
                const float worldZ = (v - 0.5f) * metric.worldScale;
                const float projected = worldX * std::cos(azimuth) + worldZ * std::sin(azimuth);
                const float wave = wavinessMeters > 0.0f
                    ? (landformFbm(worldX / 260.0f, worldZ / 260.0f, 913, 4, 0.5f) - 0.5f) * 2.0f * wavinessMeters
                    : 0.0f;
                const float coordinate = ((*height.data)[index] * metric.heightScale + projected * dip + wave) / thickness;
                const float phase = coordinate - std::floor(coordinate);
                float generatedHardness = 0.5f + 0.5f * std::cos(phase * 6.283185307f);
                generatedHardness = std::pow(clampValue(generatedHardness, 0.0f, 1.0f), edgeSharpness);
                const float hardness = hardnessInput.isValid()
                    ? clampValue((*hardnessInput.data)[index], 0.0f, 1.0f) : generatedHardness;
                float amount = mask.isValid() ? clampValue((*mask.data)[index], 0.0f, 1.0f) : 1.0f;
                if (patchiness > 0.0f) {
                    const float outcrop = landformSmoothstep(0.42f, 0.62f,
                        landformFbm(worldX / 190.0f, worldZ / 190.0f, 2207, 3, 0.5f));
                    amount *= 1.0f - patchiness * (1.0f - outcrop);
                }
                const float relief = (hardness - 0.5f) * 2.0f * reliefStrength * amount;
                const float boundaryDistance = (std::min)(phase, 1.0f - phase) * 2.0f;
                const float fracture = (1.0f - landformSmoothstep(0.0f, 0.24f, boundaryDistance)) *
                    boundaryFracture * amount;
                // Height fields are not color masks. Plate uplift, imported
                // DEMs and earlier erosion stages may legitimately exceed the
                // normalized 0..1 interval; clamping here flattened all of that
                // authored relief before Height Output received it.
                (*result[0].data)[index] = (*height.data)[index] + relief;
                (*result[1].data)[index] = hardness;
                (*result[2].data)[index] = clampValue((1.0f - hardness) * 0.55f +
                    fracture * permeabilityBoost, 0.0f, 1.0f);
                (*result[3].data)[index] = clampValue(fracture, 0.0f, 1.0f);
            }
        }
        for (int i = 0; i < 4; ++i) ctx.setCachedValue(id, i, result[static_cast<size_t>(i)]);
        return (outputIndex >= 0 && outputIndex < 4)
            ? NodeSystem::PinValue{result[static_cast<size_t>(outputIndex)]}
            : NodeSystem::PinValue{};
    }

    void StrataNode::drawContent() {
        if (ImGui::DragFloat("Thickness", &layerThickness, 0.1f, 0.05f, 1000.0f)) dirty = true;
        if (ImGui::DragFloat("Dip", &dipDegrees, 0.25f, -75.0f, 75.0f, "%.1f deg")) dirty = true;
        if (ImGui::DragFloat("Azimuth", &dipAzimuth, 1.0f, 0.0f, 360.0f, "%.0f deg")) dirty = true;
        if (ImGui::SliderFloat("Relief", &reliefStrength, 0.0f, 0.25f)) dirty = true;
        if (ImGui::SliderFloat("Edge Sharpness", &edgeSharpness, 0.25f, 8.0f)) dirty = true;
        if (ImGui::SliderFloat("Boundary Fracture", &boundaryFracture, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Permeability Boost", &permeabilityBoost, 0.0f, 1.0f)) dirty = true;
        if (ImGui::DragFloat("Waviness", &wavinessMeters, 0.5f, 0.0f, 500.0f, "%.1f m")) dirty = true;
        if (ImGui::SliderFloat("Patchiness", &patchiness, 0.0f, 1.0f)) dirty = true;
    }

    NodeSystem::PinValue SurfaceComposerNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        TerrainPaintEvaluation::SurfaceComposerInputs inputs;
        inputs.height = getHeightInput(0, ctx);
        // getMaskInput normalizes an SI field (discharge, drainage area) into
        // 0-1. Reading these with getHeightInput let an unbounded field reach
        // a clamp01 and collapse into a binary stencil.
        inputs.soil = getMaskInput(1, ctx);
        inputs.flow = getMaskInput(2, ctx);
        inputs.wetness = getMaskInput(3, ctx);
        inputs.hardness = getMaskInput(4, ctx);
        inputs.snow = getMaskInput(5, ctx);
        inputs.ice = getMaskInput(6, ctx);
        inputs.meltwater = getMaskInput(7, ctx);
        inputs.grass = getMaskInput(8, ctx);
        inputs.rock = getMaskInput(9, ctx);
        // Slope was appended, so a graph deserialized before it existed still
        // has ten pins. Guard against the member vector, not the local struct.
        if (this->inputs.size() > 10) inputs.slope = getMaskInput(10, ctx);
        if (this->inputs.size() > 11) inputs.talus = getMaskInput(11, ctx);
        if (!inputs.height.isValid() || inputs.height.width < 2 || inputs.height.height < 2) {
            ctx.addError(id, "Surface Composer requires at least a 2x2 height input");
            return NodeSystem::PinValue{};
        }

        TerrainPaintEvaluation::PaintDomain domain;
        domain.width = inputs.height.width;
        domain.height = inputs.height.height;
        domain.worldScale = static_cast<float>((std::max)(inputs.height.width - 1, 1));
        domain.heightScale = 1.0f;
        if (auto* terrainCtx = getTerrainContext(ctx)) {
            domain.worldScale = terrainCtx->scale_xz;
            domain.heightScale = terrainCtx->scale_y;
            if (terrainCtx->terrain) {
                domain.width = terrainCtx->terrain->paintGridWidth();
                domain.height = terrainCtx->terrain->paintGridHeight();
            }
        }

        TerrainPaintEvaluation::SurfaceComposerSettings settings;
        settings.textureScale = textureScale;
        settings.patchiness = patchiness;
        settings.slopeInfluence = slopeInfluence;
        settings.soilInfluence = soilInfluence;
        settings.flowInfluence = flowInfluence;
        settings.wetnessInfluence = wetnessInfluence;
        settings.hardnessInfluence = hardnessInfluence;
        settings.grassInfluence = grassInfluence;
        settings.rockInfluence = rockInfluence;
        settings.snowInfluence = snowInfluence;
        settings.iceInfluence = iceInfluence;
        settings.contrast = contrast;
        settings.seed = seed;
        settings.soilFillsRemainder = soilFillsRemainder;
        return TerrainPaintEvaluation::evaluateSurfaceComposer(
            inputs, domain, settings, outputIndex);
    }

    void SurfaceComposerNode::drawContent() {
        ImGui::TextDisabled("Material: Grass / Rock / Snow / Soil");
        ImGui::TextDisabled("Semantic: Flow / Wetness / Ice / Hardness");
        ImGui::TextDisabled("Grass fallback is biome suitability, not Soil copy");
        if (ImGui::Checkbox("Soil Fills Remainder", &soilFillsRemainder)) dirty = true;
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Soil absorbs the budget no other layer claimed.\n"
                              "Off publishes the raw claims instead.");
        }
        if (ImGui::DragFloat("Texture Scale", &textureScale, 0.25f, 1.0f, 256.0f)) dirty = true;
        if (ImGui::SliderFloat("Patchiness", &patchiness, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Slope", &slopeInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Soil", &soilInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Flow", &flowInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Wetness", &wetnessInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Hardness", &hardnessInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Grass / Base", &grassInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Rock / Slope", &rockInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Snow", &snowInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Ice", &iceInfluence, 0.0f, 2.0f)) dirty = true;
        if (ImGui::SliderFloat("Contrast", &contrast, 0.1f, 4.0f)) dirty = true;
        if (ImGui::DragInt("Seed", &seed)) dirty = true;
    }

    const char* SnowClimateNode::getPresetName(SnowClimatePreset value) {
        switch (value) {
            case SnowClimatePreset::Custom: return "Custom";
            case SnowClimatePreset::AlpineBalanced: return "Alpine Balanced";
            case SnowClimatePreset::DeepWinter: return "Deep Winter";
            case SnowClimatePreset::SpringThaw: return "Spring Thaw";
            case SnowClimatePreset::WindblownPeaks: return "Windblown Peaks";
            case SnowClimatePreset::GlacierValley: return "Glacier Valley";
            default: return "Custom";
        }
    }

    void SnowClimateNode::applyPreset(SnowClimatePreset value) {
        if (value != SnowClimatePreset::Custom) {
            relativeSnowLine = true;
            affectGeometry = true;
            geometryAmount = 1.0f;
            coverageAmount = 1.0f;
        }
        switch (value) {
            case SnowClimatePreset::AlpineBalanced:
                snowfallMeters = 0.45f; maxDepthMeters = 1.8f; snowLineFraction = 0.58f; snowLineBlendFraction = 0.14f;
                baseTemperature = -3.0f; meltAmount = 0.18f; solarMelt = 0.30f;
                refreezeRate = 0.35f; valleyCapture = 0.75f; transportRate = 0.32f;
                slipAngle = 38.0f; settleIterations = 18; waterIterations = 10;
                windStrength = 0.08f;
                break;
            case SnowClimatePreset::DeepWinter:
                snowfallMeters = 1.25f; maxDepthMeters = 3.5f; snowLineFraction = 0.28f; snowLineBlendFraction = 0.22f;
                baseTemperature = -12.0f; meltAmount = 0.03f; solarMelt = 0.08f;
                refreezeRate = 0.55f; valleyCapture = 1.15f; transportRate = 0.38f;
                slipAngle = 36.0f; settleIterations = 28; waterIterations = 6;
                windStrength = 0.10f;
                break;
            case SnowClimatePreset::SpringThaw:
                snowfallMeters = 0.75f; maxDepthMeters = 2.5f; snowLineFraction = 0.52f; snowLineBlendFraction = 0.18f;
                baseTemperature = 3.0f; meltAmount = 0.58f; solarMelt = 0.65f;
                refreezeRate = 0.22f; valleyCapture = 0.85f; transportRate = 0.30f;
                slipAngle = 37.0f; settleIterations = 18; waterIterations = 22;
                windStrength = 0.04f;
                break;
            case SnowClimatePreset::WindblownPeaks:
                snowfallMeters = 0.35f; maxDepthMeters = 1.2f; snowLineFraction = 0.68f; snowLineBlendFraction = 0.10f;
                baseTemperature = -7.0f; meltAmount = 0.10f; solarMelt = 0.28f;
                refreezeRate = 0.40f; valleyCapture = 0.65f; transportRate = 0.40f;
                slipAngle = 39.0f; settleIterations = 24; waterIterations = 8;
                windStrength = 0.48f;
                break;
            case SnowClimatePreset::GlacierValley:
                snowfallMeters = 2.50f; maxDepthMeters = 8.0f; snowLineFraction = 0.22f; snowLineBlendFraction = 0.25f;
                baseTemperature = -14.0f; meltAmount = 0.05f; solarMelt = 0.10f;
                refreezeRate = 0.82f; valleyCapture = 1.65f; transportRate = 0.24f;
                slipAngle = 34.0f; settleIterations = 36; waterIterations = 14;
                windStrength = 0.06f;
                break;
            case SnowClimatePreset::Custom:
            default:
                break;
        }
    }

    NodeSystem::PinValue SnowClimateNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto exposureInput = getHeightInput(1, ctx);
        const auto authoredMask = getHeightInput(2, ctx);
        if (!height.isValid() || height.width < 2 || height.height < 2) {
            ctx.addError(id, "Snow Layer requires at least a 2x2 base height input");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(exposureInput, height.width, height.height) ||
            !sameImageExtent(authoredMask, height.width, height.height)) {
            ctx.addError(id, "Snow Layer inputs must have matching resolutions");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const size_t pixelCount = static_cast<size_t>(w) * h;
        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, w);
        const float safeHeightScale = (std::max)(metric.heightScale, 0.1f);
        const float safeMaxDepth = (std::max)(maxDepthMeters, 0.01f);
        float effectiveSunAzimuth = sunAzimuth;
        float effectiveSunElevation = sunElevation;
        if (useSceneSun) {
            if (const auto* terrainCtx = getTerrainContext(ctx); terrainCtx && terrainCtx->has_scene_sun) {
                const float sx = terrainCtx->scene_sun_x;
                const float sy = terrainCtx->scene_sun_y;
                const float sz = terrainCtx->scene_sun_z;
                const float length = std::sqrt(sx * sx + sy * sy + sz * sz);
                if (length > 1e-6f) {
                    effectiveSunAzimuth = std::atan2(sx / length, sz / length) * 57.2957795f;
                    if (effectiveSunAzimuth < 0.0f) effectiveSunAzimuth += 360.0f;
                    effectiveSunElevation = std::asin(clampValue(sy / length, -1.0f, 1.0f)) * 57.2957795f;
                }
            }
        }
        // These solvers are deterministic gather/scatter passes, not OpenMP
        // loops (parallel neighbor writes would race). Bound their total work
        // on large terrains so Evaluate cannot look like an infinite wait.
        // 128M cell-passes keeps full pass counts through 1024^2 and still
        // grants ~30 passes at 2048^2 — the old 32M budget collapsed file-
        // resolution terrains to 2-7 passes and visibly under-settled snow.
        constexpr size_t kTargetCellPasses = 128ull * 1024ull * 1024ull;
        const int resolutionPassBudget = static_cast<int>((std::max)(
            size_t{2}, kTargetCellPasses / (std::max)(pixelCount, size_t{1})));
        const int settlePasses = clampValue((std::min)(settleIterations, resolutionPassBudget), 2, 64);
        const int runoffPasses = clampValue((std::min)(waterIterations, resolutionPassBudget), 2, 64);
        SCENE_LOG_INFO("[Snow Layer] Starting " + std::to_string(w) + "x" + std::to_string(h) +
            " solve (settle=" + std::to_string(settlePasses) +
            ", runoff=" + std::to_string(runoffPasses) + ").");
        const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
        const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
        const float distance[8] = {1.41421356f, 1.0f, 1.41421356f, 1.0f,
            1.0f, 1.41421356f, 1.0f, 1.41421356f};

        // Reuse the eventual output allocations as solver fields. This keeps
        // peak memory at five result images plus five scratch images instead
        // of retaining a second full set of climate/trace buffers.
        auto finalHeight = createHeightOutput(w, h);
        auto snowMask = createMaskOutput(w, h);
        auto iceMask = createMaskOutput(w, h);
        auto meltwaterMask = createMaskOutput(w, h);
        auto avalancheMask = createMaskOutput(w, h);
        auto meltwaterDepth = createHeightOutput(w, h);
        meltwaterDepth.semantic = NodeSystem::ImageSemantic::PhysicalScalar;
        meltwaterDepth.unit = NodeSystem::ImageUnit::Meters;
        std::vector<float>& baseMeters = *finalHeight.data;
        std::vector<float>& coldness = *snowMask.data;
        std::vector<float>& solar = *iceMask.data;
        std::vector<float>& runoffTrace = *meltwaterMask.data;
        std::vector<float>& avalancheDeposit = *avalancheMask.data;
        std::vector<float> snowDepth(pixelCount, 0.0f);
        std::vector<float> nextDepth(pixelCount, 0.0f);
        std::vector<float> windExposure(pixelCount, 0.0f);

        float minimumBase = (std::numeric_limits<float>::max)();
        float maximumBase = (std::numeric_limits<float>::lowest)();
        for (size_t index = 0; index < pixelCount; ++index) {
            const float base = (*height.data)[index] * safeHeightScale;
            baseMeters[index] = base;
            minimumBase = (std::min)(minimumBase, base);
            maximumBase = (std::max)(maximumBase, base);
        }
        const float terrainRelief = (std::max)(maximumBase - minimumBase, 0.01f);
        const float effectiveSnowLine = relativeSnowLine
            ? minimumBase + clampValue(snowLineFraction, 0.0f, 1.0f) * terrainRelief
            : snowLine;
        const float effectiveLineBlend = relativeSnowLine
            ? (std::max)(snowLineBlendFraction * terrainRelief, 0.01f)
            : (std::max)(snowLineTransition, 0.01f);

        // Integral height field gives a broad terrain-position signal in O(N).
        // Unlike the old immediate-neighbour test, it recognizes wide valley
        // floors and bowls instead of reducing accumulation to a height mask.
        const size_t integralStride = static_cast<size_t>(w) + 1u;
        std::vector<float> heightIntegral(integralStride * (static_cast<size_t>(h) + 1u), 0.0f);
        for (int y = 0; y < h; ++y) {
            float rowSum = 0.0f;
            for (int x = 0; x < w; ++x) {
                rowSum += baseMeters[static_cast<size_t>(y) * w + x];
                heightIntegral[(static_cast<size_t>(y) + 1u) * integralStride + static_cast<size_t>(x) + 1u] =
                    heightIntegral[static_cast<size_t>(y) * integralStride + static_cast<size_t>(x) + 1u] + rowSum;
            }
        }
        const auto boxAverageMeters = [&](int centerX, int centerY, int radius) {
            const int x0 = (std::max)(centerX - radius, 0);
            const int y0 = (std::max)(centerY - radius, 0);
            const int x1 = (std::min)(centerX + radius, w - 1);
            const int y1 = (std::min)(centerY + radius, h - 1);
            const size_t ax = static_cast<size_t>(x0), ay = static_cast<size_t>(y0);
            const size_t bx = static_cast<size_t>(x1 + 1), by = static_cast<size_t>(y1 + 1);
            const float sum = heightIntegral[by * integralStride + bx] -
                heightIntegral[ay * integralStride + bx] -
                heightIntegral[by * integralStride + ax] +
                heightIntegral[ay * integralStride + ax];
            const float area = static_cast<float>((x1 - x0 + 1) * (y1 - y0 + 1));
            return sum / (std::max)(area, 1.0f);
        };
        const int minimumExtent = (std::min)(w, h);
        // Valley-pocket detection works in physical metres, not grid fractions:
        // resolution-relative radii shrank to a ~10-40 m window on a 1000 m
        // terrain and missed its hundreds-of-metres valleys entirely. Extent
        // caps keep toy terrains from classifying the whole map as one pocket.
        const float safeCellSize = (std::max)(metric.cellSize, 1e-4f);
        const int nearRadius = clampValue(static_cast<int>(30.0f / safeCellSize),
                                          2, (std::max)(minimumExtent / 32, 2));
        const int farRadius = clampValue(static_cast<int>(120.0f / safeCellSize),
                                         nearRadius + 1, (std::max)(minimumExtent / 8, 3));

        // Every write below targets the cell's own index, so the expensive
        // climate sweep (two directional-exposure probes per cell) is safe to
        // spread across all cores.
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t index = static_cast<size_t>(y) * w + x;
                const float base = baseMeters[index];
                const float sun = exposureInput.isValid()
                    ? clampValue((*exposureInput.data)[index], 0.0f, 1.0f)
                    : directionalExposure01(height, x, y, metric, effectiveSunAzimuth, effectiveSunElevation);
                solar[index] = sun;
                const float altitudeAboveBase = base - minimumBase;
                const float temperature = baseTemperature - lapseRate * (altitudeAboveBase / 1000.0f) + sun * 6.0f;
                const float thermalCold = clampValue((2.0f - temperature) / 8.0f, 0.0f, 1.0f);
                const float altitudeCold = smoothstepLocal(
                    effectiveSnowLine - effectiveLineBlend, effectiveSnowLine + effectiveLineBlend, base);
                // Snowline is the coverage gate; temperature shapes retention
                // above it. Using max() here made a cold preset bypass the
                // snowline entirely and coat every altitude.
                const float cold = altitudeCold * (0.35f + thermalCold * 0.65f);
                coldness[index] = cold;

                const float nearRise = boxAverageMeters(x, y, nearRadius) - base;
                const float farRise = boxAverageMeters(x, y, farRadius) - base;
                const float valleyRise = (std::max)(nearRise, farRise);
                const float pocket = clampValue(valleyRise /
                    (std::max)(terrainRelief * 0.08f, 0.05f), 0.0f, 1.0f);
                const float slope = surfaceSlope01(height, x, y, metric);
                const float retention = clampValue(1.0f - slope * 0.72f, 0.15f, 1.0f);
                const float valleyBoost = 1.0f + pocket * valleyCapture *
                    (1.5f + 2.0f * (1.0f - slope));
                // Directional wind scour: wind-facing slopes lose snow while
                // broad concave pockets remain sheltered accumulation zones.
                // Remove the flat-surface elevation baseline so azimuth, not a
                // constant upward component, selects the exposed face.
                constexpr float windElevationDegrees = 8.0f;
                constexpr float flatWindBaseline = 0.1391731f; // sin(8 deg)
                // windAzimuth is the transport direction; exposure faces the
                // incoming wind, which is the opposite horizontal direction.
                const float incomingWindAzimuth = std::fmod(windAzimuth + 180.0f, 360.0f);
                const float rawWindExposure = directionalExposure01(
                    height, x, y, metric, incomingWindAzimuth, windElevationDegrees);
                const float directionalWind = clampValue(
                    (rawWindExposure - flatWindBaseline) / (1.0f - flatWindBaseline), 0.0f, 1.0f);
                windExposure[index] = directionalWind * (1.0f - pocket * 0.88f);
                const float maskValue = authoredMask.isValid()
                    ? clampValue((*authoredMask.data)[index], 0.0f, 1.0f) : 1.0f;
                const float sunRetention = 1.0f - sun * solarMelt * 0.35f;
                snowDepth[index] = clampValue(
                    snowfallMeters * cold * retention * valleyBoost * sunRetention * maskValue,
                    0.0f, safeMaxDepth);
            }
        }
        ctx.reportNodeProgress(0.12f);
        std::vector<float>().swap(heightIntegral);

        const float windRadians = windAzimuth * 0.0174532925f;
        const int windDx = clampValue(static_cast<int>(std::round(std::sin(windRadians))), -1, 1);
        const int windDy = clampValue(static_cast<int>(std::round(std::cos(windRadians))), -1, 1);
        // A one-cell transport step makes iteration count secretly depend on
        // heightmap resolution: even 64 passes travel only 3.1 m on a 2K / 100 m
        // terrain. Start on a coarse footprint and converge to one-cell passes.
        // This extends downhill reach without multiplying the O(N) pass budget,
        // while the final local passes still settle the actual mesh grid.
        const int maximumTransportStride = clampValue(minimumExtent / 64, 1, 32);

        // Keep the integral-image climate initialization on the CPU, then move
        // every iterative Jacobi field to Vulkan compute. This is the useful
        // split for large terrains: the one-off O(N) sweep is cheap, while the
        // settle/creep/runoff/geometry passes account for almost all cell work.
        // Small maps stay on CPU to avoid transfer/dispatch overhead.
        if (useGPU && pixelCount >= 256ull * 256ull) {
            const float windRadians = windAzimuth * 0.0174532925f;
            const int gpuWindDx = clampValue(static_cast<int>(std::round(std::sin(windRadians))), -1, 1);
            const int gpuWindDy = clampValue(static_cast<int>(std::round(std::cos(windRadians))), -1, 1);
            const float authoredSlipRadians = clampValue(slipAngle, 5.0f, 80.0f) * 0.0174532925f;
            const float wetSlipRadians = (std::min)(slipAngle, 27.0f) * 0.0174532925f;
            const float effectiveSlipTangent = std::tan(authoredSlipRadians +
                (wetSlipRadians - authoredSlipRadians) * clampValue(meltAmount, 0.0f, 1.0f));
            const int softSnowPasses = clampValue(2 + settlePasses / 3, 3, 10);
            const float geometryScale = affectGeometry ? clampValue(geometryAmount, 0.0f, 2.0f) : 0.0f;
            // Deep drift mass remains available to masks/runoff, but geometry
            // represents the compacted visible pack. Without this saturation,
            // Valley Capture could raise an entire floor to Max Depth.
            const float geometryDepthCap = (std::min)(safeMaxDepth,
                (std::max)(snowfallMeters * 1.50f, 0.02f));
            const float safeGeometryScale = (std::max)(geometryScale, 0.05f);
            const float maximumAddedDepthStep = (std::max)(
                metric.cellSize * std::tan(32.0f * 0.0174532925f) / safeGeometryScale, 0.01f);
            const float geometrySurfaceWindow = (std::max)(
                metric.cellSize * 0.25f, geometryDepthCap * 0.75f);
            const int geometryRelaxPasses = geometryScale > 0.0f
                ? clampValue(static_cast<int>(std::ceil(geometryDepthCap / maximumAddedDepthStep)), 4, 16) : 0;

            SnowGpuParams gpuParams;
            gpuParams.width = w; gpuParams.height = h;
            gpuParams.settlePasses = settlePasses; gpuParams.runoffPasses = runoffPasses;
            gpuParams.softSnowPasses = softSnowPasses;
            gpuParams.geometryRelaxPasses = geometryRelaxPasses;
            gpuParams.maximumTransportStride = maximumTransportStride;
            gpuParams.windDx = gpuWindDx; gpuParams.windDy = gpuWindDy;
            gpuParams.cellSize = metric.cellSize; gpuParams.maxDepth = safeMaxDepth;
            gpuParams.transportRate = transportRate; gpuParams.slipAngleDegrees = slipAngle;
            gpuParams.windStrength = windStrength; gpuParams.meltAmount = meltAmount;
            gpuParams.solarMelt = solarMelt; gpuParams.refreezeRate = refreezeRate;
            gpuParams.effectiveSlipTangent = effectiveSlipTangent;
            gpuParams.geometryMaxStep = maximumAddedDepthStep;
            gpuParams.relaxationHeightLimit = (std::max)(
                metric.cellSize + safeMaxDepth * 0.35f, 0.05f);
            gpuParams.geometryDepthCap = geometryDepthCap;
            gpuParams.geometrySurfaceWindow = geometrySurfaceWindow;

            std::vector<float> gpuIce, gpuWater, gpuRunoff, gpuAvalanche, gpuGeometry;
            std::string gpuFailure;
            if (solveSnowOnGpu(gpuParams, baseMeters, coldness, solar, windExposure,
                               snowDepth, gpuIce, gpuWater, gpuRunoff, gpuAvalanche,
                               gpuGeometry, &gpuFailure)) {
                float maxRunoff = 1e-6f, maxAvalanche = 1e-6f;
                for (size_t index = 0; index < pixelCount; ++index) {
                    maxRunoff = (std::max)(maxRunoff, gpuRunoff[index] + gpuWater[index]);
                    maxAvalanche = (std::max)(maxAvalanche, gpuAvalanche[index]);
                }
                // Optical coverage saturates after a modest physical layer;
                // 10-20 cm already hides most terrain and should not require a
                // full authored Snowfall metre value to look white.
                const float maximumCoverageDepth = (std::max)(
                    (std::min)(safeMaxDepth, 0.35f), 0.01f);
                const float snowCoverageDepth = clampValue(snowfallMeters * 0.35f,
                    (std::min)(0.06f, maximumCoverageDepth), maximumCoverageDepth);
                const float visibleSnowThreshold = (std::max)(snowCoverageDepth * 0.02f, 0.002f);
                const float iceCoverageDepth = (std::max)(snowfallMeters * 0.12f, 0.02f);
                const float visibleIceThreshold = (std::max)(snowfallMeters * 0.03f, 0.003f);
                const float coverageScale = clampValue(coverageAmount, 0.0f, 2.0f);
                #pragma omp parallel for schedule(static)
                for (int cell = 0; cell < static_cast<int>(pixelCount); ++cell) {
                    const size_t index = static_cast<size_t>(cell);
                    (*finalHeight.data)[index] = (*height.data)[index] +
                        gpuGeometry[index] / safeHeightScale * geometryScale;
                    (*snowMask.data)[index] = clampValue(smoothstepLocal(
                        visibleSnowThreshold, snowCoverageDepth, snowDepth[index]) * coverageScale, 0.0f, 1.0f);
                    (*iceMask.data)[index] = clampValue(smoothstepLocal(
                        visibleIceThreshold, iceCoverageDepth, gpuIce[index]) * coverageScale, 0.0f, 1.0f);
                    (*meltwaterMask.data)[index] = clampValue(
                        (gpuRunoff[index] + gpuWater[index]) / maxRunoff, 0.0f, 1.0f);
                    // Physical storage uses the final liquid depth only. The
                    // runoff trace is intentionally visualization-only and
                    // counts water repeatedly as it crosses cells.
                    (*meltwaterDepth.data)[index] = (std::max)(gpuWater[index], 0.0f);
                    (*avalancheMask.data)[index] = clampValue(gpuAvalanche[index] / maxAvalanche, 0.0f, 1.0f);
                }
                ctx.reportNodeProgress(0.99f);
                SCENE_LOG_INFO("[Snow Layer] Vulkan compute solve complete.");
                ctx.setCachedValue(id, 0, finalHeight); ctx.setCachedValue(id, 1, snowMask);
                ctx.setCachedValue(id, 2, iceMask); ctx.setCachedValue(id, 3, meltwaterMask);
                ctx.setCachedValue(id, 4, avalancheMask);
                ctx.setCachedValue(id, 5, meltwaterDepth);
                switch (outputIndex) {
                    case 0: return finalHeight; case 1: return snowMask; case 2: return iceMask;
                    case 3: return meltwaterMask; case 4: return avalancheMask;
                    case 5: return meltwaterDepth;
                    default: return NodeSystem::PinValue{};
                }
            }
            SCENE_LOG_WARN("[Snow Layer] GPU compute unavailable (" + gpuFailure + "); using CPU fallback.");
        }
        // GATHER formulation: each destination cell recomputes its neighbours'
        // outbound distributions and collects its own share. This costs more
        // arithmetic than the old scatter sweep, but there are no cross-cell
        // writes, so every pass runs parallel across all cores with a fixed,
        // deterministic gather order — scatter "+= into neighbour" is what kept
        // this solver single-threaded.
        struct SnowOutflow {
            float weights[8];
            float weightSum = 0.0f;
            float moved = 0.0f;
            float remaining = 0.0f;
            float windMoved = 0.0f;
            bool avalanche = false;
        };
        for (int iteration = 0; iteration < settlePasses; ++iteration) {
            if (ctx.isCancelled()) return NodeSystem::PinValue{};
            const float coarseT = settlePasses > 1
                ? 1.0f - static_cast<float>(iteration) / static_cast<float>(settlePasses - 1)
                : 0.0f;
            const int transportStride = (std::max)(1, static_cast<int>(std::round(
                1.0f + (maximumTransportStride - 1) * coarseT * coarseT)));
            const auto evalOutflow = [&](int sx, int sy) {
                SnowOutflow out;
                for (int direction = 0; direction < 8; ++direction) out.weights[direction] = 0.0f;
                const size_t index = static_cast<size_t>(sy) * w + sx;
                const float sourceDepth = (std::max)(snowDepth[index], 0.0f);
                const float sourceSurface = baseMeters[index] + sourceDepth;
                float steepestDegrees = 0.0f;
                for (int direction = 0; direction < 8; ++direction) {
                    const int nx = sx + dx[direction] * transportStride;
                    const int ny = sy + dy[direction] * transportStride;
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    const size_t neighbor = static_cast<size_t>(ny) * w + nx;
                    const float drop = sourceSurface - (baseMeters[neighbor] + snowDepth[neighbor]);
                    if (drop <= 0.0f) continue;
                    const float run = (std::max)(
                        metric.cellSize * distance[direction] * transportStride, 1e-6f);
                    // Directional D8 slope: a different quantity from the
                    // central-difference gradient, but the same conversion.
                    const float degrees = TerrainFieldMath::slopeDegrees(drop / run);
                    out.weights[direction] = drop / run;
                    out.weightSum += out.weights[direction];
                    steepestDegrees = (std::max)(steepestDegrees, degrees);
                }
                const float avalancheExcess = steepestDegrees > slipAngle
                    ? clampValue((steepestDegrees - slipAngle) /
                        (std::max)(90.0f - slipAngle, 1.0f), 0.0f, 1.0f) : 0.0f;
                const float settling = out.weightSum > 0.0f
                    ? clampValue(out.weightSum * metric.cellSize * transportStride /
                        (safeMaxDepth * 8.0f + 1e-6f), 0.0f, 1.0f) : 0.0f;
                float movedFraction = transportRate * (avalancheExcess + settling * 0.16f);
                movedFraction = clampValue(movedFraction, 0.0f, 0.65f);
                out.moved = sourceDepth * movedFraction;
                out.remaining = sourceDepth - out.moved;
                out.avalanche = avalancheExcess > 0.0f;
                if (out.weightSum <= 0.0f || out.moved <= 0.0f) {
                    out.remaining += out.moved;
                    out.moved = 0.0f;
                }
                // Wind departs from whatever gravity leaves in place — same
                // coarse-to-fine footprint as gravity transport (a fixed
                // one-cell step capped drift reach at passes x cellSize).
                const int windTx = sx + windDx * transportStride;
                const int windTy = sy + windDy * transportStride;
                if ((windDx != 0 || windDy != 0) &&
                    windTx >= 0 && windTx < w && windTy >= 0 && windTy < h) {
                    out.windMoved = out.remaining * clampValue(
                        windStrength * (0.025f + windExposure[index] * 0.22f), 0.0f, 0.30f);
                    out.remaining -= out.windMoved;
                }
                return out;
            };
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t index = static_cast<size_t>(y) * w + x;
                    const SnowOutflow own = evalOutflow(x, y);
                    float depth = own.remaining;
                    float avalancheIn = 0.0f;
                    for (int direction = 0; direction < 8; ++direction) {
                        // The source scattering into this cell along `direction`
                        // sits at the mirrored offset and uses that same weight.
                        const int sx = x - dx[direction] * transportStride;
                        const int sy = y - dy[direction] * transportStride;
                        if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
                        const SnowOutflow source = evalOutflow(sx, sy);
                        if (source.weights[direction] <= 0.0f || source.moved <= 0.0f) continue;
                        const float transfer = source.moved *
                            (source.weights[direction] / source.weightSum);
                        depth += transfer;
                        if (source.avalanche) avalancheIn += transfer;
                    }
                    if (windDx != 0 || windDy != 0) {
                        const int ux = x - windDx * transportStride;
                        const int uy = y - windDy * transportStride;
                        if (ux >= 0 && ux < w && uy >= 0 && uy < h) {
                            depth += evalOutflow(ux, uy).windMoved;
                        }
                    }
                    if (avalancheIn > 0.0f) avalancheDeposit[index] += avalancheIn;
                    // Gather transport can converge many source cells into one
                    // sink. Enforce the authored physical capacity every pass
                    // so sinks cannot turn into vertex-height needles.
                    nextDepth[index] = std::isfinite(depth)
                        ? clampValue(depth, 0.0f, safeMaxDepth) : 0.0f;
                }
            }
            snowDepth.swap(nextDepth);
            ctx.reportNodeProgress(0.12f + 0.34f *
                (static_cast<float>(iteration + 1) / settlePasses));
        }

        // Two conservative, terrain-aware relaxation passes remove remaining
        // one-cell deposits without smearing snow across cliff discontinuities.
        const float relaxationHeightLimit = (std::max)(
            metric.cellSize + safeMaxDepth * 0.35f, 0.05f);
        for (int relaxationPass = 0; relaxationPass < 2; ++relaxationPass) {
            // Pure gather over the previous buffer: parallel-safe as-is.
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t index = static_cast<size_t>(y) * w + x;
                    float weightedDepth = snowDepth[index] * 4.0f;
                    float weightSum = 4.0f;
                    for (int direction = 0; direction < 8; ++direction) {
                        const int nx = x + dx[direction], ny = y + dy[direction];
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                        const size_t neighbor = static_cast<size_t>(ny) * w + nx;
                        if (std::abs(baseMeters[neighbor] - baseMeters[index]) > relaxationHeightLimit) continue;
                        const float weight = distance[direction] > 1.0f ? 0.70f : 1.0f;
                        weightedDepth += snowDepth[neighbor] * weight;
                        weightSum += weight;
                    }
                    const float average = weightedDepth / (std::max)(weightSum, 1e-6f);
                    nextDepth[index] = clampValue(
                        snowDepth[index] * 0.60f + average * 0.40f, 0.0f, safeMaxDepth);
                }
            }
            snowDepth.swap(nextDepth);
        }
        ctx.reportNodeProgress(0.50f);

        // Ice must own its storage. Recycling the settle ping-pong buffer here
        // aliased iceDepth onto the very scratch the soft-snow relaxation below
        // zero-fills and reuses: melt-produced ice was silently destroyed and
        // the final ice outputs read leftover snow scratch instead — roughly
        // doubling geometry depth and saturating the ice mask wherever snow
        // existed at all.
        std::vector<float> iceStorage(pixelCount, 0.0f);
        std::vector<float>& iceDepth = iceStorage;
        std::vector<float> water(pixelCount, 0.0f);
        std::vector<float> nextWater(pixelCount, 0.0f);
        const float solarClearStrength = clampValue(solarMelt + meltAmount * 0.70f, 0.0f, 1.0f);
        #pragma omp parallel for schedule(static)
        for (int cell = 0; cell < static_cast<int>(pixelCount); ++cell) {
            const size_t index = static_cast<size_t>(cell);
            const float warmth = 1.0f - coldness[index];
            // Melt=1 must not be defeated completely by the altitude/coldness
            // gate. It supplies a small global thaw and boosts directional sun
            // clearing; sheltered cold valleys can still retain their mass.
            const float thermalMelt = meltAmount * (0.10f + warmth * 0.90f);
            const float directionalSolarMelt = solar[index] * solarClearStrength;
            const float meltFraction = clampValue(
                1.0f - (1.0f - thermalMelt) * (1.0f - directionalSolarMelt), 0.0f, 1.0f);
            const float melted = snowDepth[index] * meltFraction;
            // Sun/wind-exposed meltwater should run off instead of immediately
            // becoming an ice mask that Surface Composer renders as snow again.
            const float exposedRefreezeSuppression = clampValue(
                solar[index] + windExposure[index] * windStrength, 0.0f, 1.0f);
            const float refrozen = melted * coldness[index] * refreezeRate *
                (1.0f - exposedRefreezeSuppression);
            snowDepth[index] -= melted;
            const float compacted = snowDepth[index] * coldness[index] * refreezeRate * 0.12f;
            snowDepth[index] -= compacted;
            iceDepth[index] = refrozen + compacted;
            water[index] = melted - refrozen;
        }

        // Melt can carve sharp one-vertex holes into an otherwise thick snow
        // field, while convergent transport can leave a cell at Max Depth next
        // to nearly empty neighbors. Re-stabilize the remaining snow as a soft,
        // mass-conserving layer using an angle-of-repose transfer. Wetter snow
        // slides at a lower angle, so increasing Melt also strengthens downhill
        // creep instead of only subtracting thickness in place.
        const float authoredSlipRadians = clampValue(slipAngle, 5.0f, 80.0f) * 0.0174532925f;
        const float wetSlipDegrees = (std::min)(slipAngle, 27.0f);
        const float wetSlipRadians = wetSlipDegrees * 0.0174532925f;
        const float effectiveSlipTangent = std::tan(
            authoredSlipRadians + (wetSlipRadians - authoredSlipRadians) * clampValue(meltAmount, 0.0f, 1.0f));
        const int softSnowPasses = clampValue(2 + settlePasses / 3, 3, 10);
        // Same gather/parallel treatment as the settle solver above.
        struct CreepOutflow {
            float excess[8];
            float excessSum = 0.0f;
            float moved = 0.0f;
            float keep = 0.0f;
        };
        for (int iteration = 0; iteration < softSnowPasses; ++iteration) {
            if (ctx.isCancelled()) return NodeSystem::PinValue{};
            const auto evalCreep = [&](int sx, int sy) {
                CreepOutflow out;
                for (int direction = 0; direction < 8; ++direction) out.excess[direction] = 0.0f;
                const size_t index = static_cast<size_t>(sy) * w + sx;
                const float sourceDepth = clampValue(snowDepth[index], 0.0f, safeMaxDepth);
                const float sourceSurface = baseMeters[index] + sourceDepth;
                float maximumExcess = 0.0f;
                for (int direction = 0; direction < 8; ++direction) {
                    const int nx = sx + dx[direction], ny = sy + dy[direction];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    const size_t neighbor = static_cast<size_t>(ny) * w + nx;
                    const float allowedDrop = effectiveSlipTangent * metric.cellSize * distance[direction];
                    const float actualDrop = sourceSurface - (baseMeters[neighbor] + snowDepth[neighbor]);
                    out.excess[direction] = (std::max)(actualDrop - allowedDrop, 0.0f);
                    out.excessSum += out.excess[direction];
                    maximumExcess = (std::max)(maximumExcess, out.excess[direction]);
                }
                const float stableStep = (std::max)(effectiveSlipTangent * metric.cellSize, 0.01f);
                const float instability = clampValue(maximumExcess / stableStep, 0.0f, 1.0f);
                const float mobility = clampValue(
                    0.16f + meltAmount * 0.34f + sourceDepth / safeMaxDepth * 0.16f,
                    0.16f, 0.66f);
                out.moved = out.excessSum > 1e-8f
                    ? sourceDepth * mobility * instability : 0.0f;
                out.keep = sourceDepth - out.moved;
                return out;
            };
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t index = static_cast<size_t>(y) * w + x;
                    float depth = evalCreep(x, y).keep;
                    for (int direction = 0; direction < 8; ++direction) {
                        const int sx = x - dx[direction], sy = y - dy[direction];
                        if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
                        const CreepOutflow source = evalCreep(sx, sy);
                        if (source.excess[direction] <= 0.0f || source.moved <= 0.0f) continue;
                        depth += source.moved * (source.excess[direction] / source.excessSum);
                    }
                    nextDepth[index] = std::isfinite(depth)
                        ? clampValue(depth, 0.0f, safeMaxDepth) : 0.0f;
                }
            }
            snowDepth.swap(nextDepth);
            ctx.reportNodeProgress(0.52f + 0.20f *
                (static_cast<float>(iteration + 1) / softSnowPasses));
        }

        // The soft-snow pass runs after the main melt and may carry snow back
        // onto a face that the sun/wind had just swept clean. Re-apply only the
        // directional clearing component (not the global thermal melt) and add
        // that released mass to runoff. This preserves valley accumulation but
        // keeps exposed slopes genuinely bare.
        #pragma omp parallel for schedule(static)
        for (int cell = 0; cell < static_cast<int>(pixelCount); ++cell) {
            const size_t index = static_cast<size_t>(cell);
            const float directionalClear = clampValue(
                solar[index] * solarClearStrength + windExposure[index] * windStrength,
                0.0f, 1.0f);
            // Full directional melt was already applied before creep. This is
            // only a corrective pass for snow creep put back on an exposed face.
            const float clearedSnow = snowDepth[index] * directionalClear * 0.35f;
            snowDepth[index] -= clearedSnow;
            water[index] += clearedSnow;
        }

        // Gather/parallel like the settle solver. One behavioural improvement
        // falls out for free: the scatter sweep mutated iceDepth mid-pass, so
        // cells later in the row order saw partially updated ice (a sweep-order
        // bias); the gather reads a per-pass ice snapshot instead.
        struct RunoffOutflow {
            float weights[8];
            float weightSum = 0.0f;
            float mobile = 0.0f;
            float keep = 0.0f;
        };
        std::vector<float> iceBefore(pixelCount, 0.0f);
        for (int iteration = 0; iteration < runoffPasses; ++iteration) {
            if (ctx.isCancelled()) return NodeSystem::PinValue{};
            iceBefore = iceDepth;
            const auto evalRunoff = [&](int sx, int sy) {
                RunoffOutflow out;
                for (int direction = 0; direction < 8; ++direction) out.weights[direction] = 0.0f;
                const size_t index = static_cast<size_t>(sy) * w + sx;
                const float sourceWater = (std::max)(water[index], 0.0f);
                const float sourceSurface = baseMeters[index] + iceBefore[index] + sourceWater * 0.10f;
                for (int direction = 0; direction < 8; ++direction) {
                    const int nx = sx + dx[direction], ny = sy + dy[direction];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    const size_t neighbor = static_cast<size_t>(ny) * w + nx;
                    const float drop = sourceSurface -
                        (baseMeters[neighbor] + iceBefore[neighbor] + water[neighbor] * 0.10f);
                    if (drop <= 0.0f) continue;
                    out.weights[direction] = drop / distance[direction];
                    out.weightSum += out.weights[direction];
                }
                out.mobile = out.weightSum > 0.0f ? sourceWater * 0.72f : 0.0f;
                out.keep = sourceWater - out.mobile;
                return out;
            };
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t index = static_cast<size_t>(y) * w + x;
                    float incomingSum = 0.0f;
                    float waterLevel = evalRunoff(x, y).keep;
                    for (int direction = 0; direction < 8; ++direction) {
                        const int sx = x - dx[direction], sy = y - dy[direction];
                        if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
                        const RunoffOutflow source = evalRunoff(sx, sy);
                        if (source.weights[direction] <= 0.0f || source.mobile <= 0.0f) continue;
                        incomingSum += source.mobile *
                            (source.weights[direction] / source.weightSum);
                    }
                    const float exposure = clampValue(
                        solar[index] + windExposure[index] * windStrength, 0.0f, 1.0f);
                    const float frozen = incomingSum * coldness[index] * refreezeRate * 0.08f *
                        (1.0f - exposure);
                    const float ice = iceBefore[index] + frozen;
                    iceDepth[index] = std::isfinite(ice) ? clampValue(ice, 0.0f, safeMaxDepth) : 0.0f;
                    if (incomingSum > 0.0f) runoffTrace[index] += incomingSum;
                    waterLevel += incomingSum - frozen;
                    nextWater[index] = std::isfinite(waterLevel) ? waterLevel : 0.0f;
                }
            }
            water.swap(nextWater);
            ctx.reportNodeProgress(0.72f + 0.23f *
                (static_cast<float>(iteration + 1) / runoffPasses));
        }

        float maxRunoff = 1e-6f;
        float maxAvalanche = 1e-6f;
        for (size_t index = 0; index < pixelCount; ++index) {
            maxRunoff = (std::max)(maxRunoff, runoffTrace[index] + water[index]);
            maxAvalanche = (std::max)(maxAvalanche, avalancheDeposit[index]);
        }
        // Material coverage follows surviving mass, but optical opacity is not
        // linear with authored storm depth: a modest 10-20 cm pack already
        // hides the substrate. Cap the saturation depth so Snowfall controls
        // mass/transport without making default material coverage disappear.
        const float maximumCoverageDepth = (std::max)(
            (std::min)(safeMaxDepth, 0.35f), 0.01f);
        const float snowCoverageDepth = clampValue(snowfallMeters * 0.35f,
            (std::min)(0.06f, maximumCoverageDepth), maximumCoverageDepth);
        const float visibleSnowThreshold = (std::max)(snowCoverageDepth * 0.02f, 0.002f);
        const float iceCoverageDepth = (std::max)(snowfallMeters * 0.12f, 0.02f);
        const float visibleIceThreshold = (std::max)(snowfallMeters * 0.03f, 0.003f);
        const float geometryScale = affectGeometry ? clampValue(geometryAmount, 0.0f, 2.0f) : 0.0f;
        const float coverageScale = clampValue(coverageAmount, 0.0f, 2.0f);

        // Geometry models a compacted snow surface, not an unlimited copy of
        // transported mass. Deep valley deposits still affect coverage and
        // runoff, but their visible displacement saturates near 1.5x Snowfall.
        std::vector<float> geometryDepth(pixelCount, 0.0f);
        std::vector<float> nextGeometryDepth(pixelCount, 0.0f);
        const float geometryDepthCap = (std::min)(safeMaxDepth,
            (std::max)(snowfallMeters * 1.50f, 0.02f));
        for (size_t index = 0; index < pixelCount; ++index) {
            const float combined = snowDepth[index] + iceDepth[index] * 0.92f;
            geometryDepth[index] = std::isfinite(combined)
                ? clampValue(combined, 0.0f, geometryDepthCap) : 0.0f;
        }
        const float safeGeometryScale = (std::max)(geometryScale, 0.05f);
        const float maximumAddedDepthStep = (std::max)(
            metric.cellSize * std::tan(32.0f * 0.0174532925f) / safeGeometryScale, 0.01f);
        const float geometrySurfaceWindow = (std::max)(
            metric.cellSize * 0.25f, geometryDepthCap * 0.75f);
        const int geometryRelaxPasses = geometryScale > 0.0f
            ? clampValue(static_cast<int>(std::ceil(
                geometryDepthCap / maximumAddedDepthStep)), 4, 16)
            : 0;
        for (int pass = 0; pass < geometryRelaxPasses; ++pass) {
            // Relax base+snow surface. A depth-only blur preserves every ground
            // bump as an identical bump in the snow; surface relaxation instead
            // fills sub-pack hollows and buries small terrain noise.
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t index = static_cast<size_t>(y) * w + x;
                    const float ownSurface = baseMeters[index] + geometryDepth[index];
                    float weightedSurface = ownSurface * 4.0f;
                    float weightSum = 4.0f;
                    float minimumSurface = baseMeters[index];
                    float maximumSurface = baseMeters[index] + geometryDepthCap;
                    for (int direction = 0; direction < 8; ++direction) {
                        const int nx = x + dx[direction], ny = y + dy[direction];
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                        const size_t neighbor = static_cast<size_t>(ny) * w + nx;
                        if (std::abs(baseMeters[neighbor] - baseMeters[index]) > geometrySurfaceWindow) continue;
                        const float neighborSurface = baseMeters[neighbor] + geometryDepth[neighbor];
                        const float allowedStep = maximumAddedDepthStep * distance[direction];
                        minimumSurface = (std::max)(minimumSurface, neighborSurface - allowedStep);
                        maximumSurface = (std::min)(maximumSurface, neighborSurface + allowedStep);
                        const float weight = distance[direction] > 1.0f ? 0.65f : 1.0f;
                        weightedSurface += neighborSurface * weight;
                        weightSum += weight;
                    }
                    if (minimumSurface > maximumSurface) {
                        const float midpoint = (minimumSurface + maximumSurface) * 0.5f;
                        minimumSurface = midpoint;
                        maximumSurface = midpoint;
                    }
                    const float localAverage = weightedSurface / (std::max)(weightSum, 1e-6f);
                    const float relaxedSurface = ownSurface * 0.35f + localAverage * 0.65f;
                    nextGeometryDepth[index] = clampValue(
                        clampValue(relaxedSurface, minimumSurface, maximumSurface) - baseMeters[index],
                        0.0f, geometryDepthCap);
                }
            }
            geometryDepth.swap(nextGeometryDepth);
        }
        for (size_t index = 0; index < pixelCount; ++index) {
            (*finalHeight.data)[index] = (*height.data)[index] +
                geometryDepth[index] / safeHeightScale * geometryScale;
            // A physically negligible residual should not become a visible
            // high-altitude material blanket merely because Coverage is high.
            (*snowMask.data)[index] = smoothstepLocal(
                visibleSnowThreshold, snowCoverageDepth, snowDepth[index]) * coverageScale;
            (*snowMask.data)[index] = clampValue((*snowMask.data)[index], 0.0f, 1.0f);
            // Thin refrozen runoff is not enough physical depth to justify a
            // full Snow/Ice material layer in Surface Composer.
            (*iceMask.data)[index] = smoothstepLocal(
                visibleIceThreshold, iceCoverageDepth, iceDepth[index]) * coverageScale;
            (*iceMask.data)[index] = clampValue((*iceMask.data)[index], 0.0f, 1.0f);
            (*meltwaterMask.data)[index] = clampValue((runoffTrace[index] + water[index]) / maxRunoff, 0.0f, 1.0f);
            (*meltwaterDepth.data)[index] = (std::max)(water[index], 0.0f);
            (*avalancheMask.data)[index] = clampValue(avalancheDeposit[index] / maxAvalanche, 0.0f, 1.0f);
        }
        ctx.reportNodeProgress(0.99f);
        SCENE_LOG_INFO("[Snow Layer] Solve complete.");

        // This node has one expensive coupled solve. Populate every output in
        // the evaluation cache now so downstream material/height branches do
        // not run the climate simulation again for each requested pin.
        ctx.setCachedValue(id, 0, finalHeight);
        ctx.setCachedValue(id, 1, snowMask);
        ctx.setCachedValue(id, 2, iceMask);
        ctx.setCachedValue(id, 3, meltwaterMask);
        ctx.setCachedValue(id, 4, avalancheMask);
        ctx.setCachedValue(id, 5, meltwaterDepth);
        switch (outputIndex) {
            case 0: return finalHeight;
            case 1: return snowMask;
            case 2: return iceMask;
            case 3: return meltwaterMask;
            case 4: return avalancheMask;
            case 5: return meltwaterDepth;
            default: return NodeSystem::PinValue{};
        }
    }

    void SnowClimateNode::drawContent() {
        ImGui::TextDisabled("Surface Height -> Height Output only");
        ImGui::TextDisabled("Snow / Ice / Meltwater -> matching Composer pins");
        if (ImGui::BeginCombo("Preset", getPresetName(preset))) {
            for (int i = 0; i <= static_cast<int>(SnowClimatePreset::GlacierValley); ++i) {
                const auto value = static_cast<SnowClimatePreset>(i);
                const bool selected = value == preset;
                if (ImGui::Selectable(getPresetName(value), selected)) {
                    preset = value;
                    if (value != SnowClimatePreset::Custom) applyPreset(value);
                    dirty = true;
                }
                if (selected) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }

        bool edited = false;
        ImGui::TextDisabled("Quick Controls");
        if (relativeSnowLine) {
            float snowLinePercent = snowLineFraction * 100.0f;
            if (ImGui::SliderFloat("Snow Line", &snowLinePercent, 0.0f, 100.0f, "%.0f%%")) {
                snowLineFraction = snowLinePercent * 0.01f;
                edited = true;
            }
        } else {
            edited |= ImGui::DragFloat("Snow Line", &snowLine, 0.25f, -1000.0f, 10000.0f, "%.2f m");
        }
        edited |= ImGui::DragFloat("Snowfall", &snowfallMeters, 0.05f, 0.0f, 1000.0f, "%.2f m");
        edited |= ImGui::DragFloat("Max Depth", &maxDepthMeters, 0.10f, 0.01f, 1000.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Coverage", &coverageAmount, 0.0f, 2.0f);
        edited |= ImGui::Checkbox("Affect Geometry", &affectGeometry);
        if (affectGeometry) edited |= ImGui::SliderFloat("Geometry Amount", &geometryAmount, 0.0f, 2.0f);
        edited |= ImGui::DragFloat("Temperature", &baseTemperature, 0.25f, -80.0f, 60.0f, "%.1f C");
        edited |= ImGui::SliderFloat("Melt", &meltAmount, 0.0f, 1.0f);
        edited |= ImGui::SliderFloat("Wind", &windStrength, 0.0f, 1.0f);
        if (ImGui::Checkbox("GPU Compute", &useGPU)) dirty = true;
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Uses Vulkan compute for 256x256 and larger maps. Falls back to the deterministic CPU solver if unavailable.");
        }

        if (ImGui::TreeNode("Advanced Climate & Flow")) {
            edited |= ImGui::Checkbox("Relative Snow Line", &relativeSnowLine);
            if (relativeSnowLine) {
                float blendPercent = snowLineBlendFraction * 100.0f;
                if (ImGui::SliderFloat("Line Blend", &blendPercent, 0.1f, 100.0f, "%.1f%%")) {
                    snowLineBlendFraction = blendPercent * 0.01f;
                    edited = true;
                }
            } else {
                edited |= ImGui::DragFloat("Line Blend", &snowLineTransition, 0.1f, 0.01f, 1000.0f, "%.2f m");
            }
            edited |= ImGui::DragFloat("Lapse / 1000", &lapseRate, 0.1f, 0.0f, 20.0f, "%.1f C");
            edited |= ImGui::SliderFloat("Solar Melt", &solarMelt, 0.0f, 1.0f);
            edited |= ImGui::SliderFloat("Refreeze", &refreezeRate, 0.0f, 1.0f);
            edited |= ImGui::SliderFloat("Valley Capture", &valleyCapture, 0.0f, 2.0f);
            edited |= ImGui::SliderFloat("Snow Transport", &transportRate, 0.0f, 1.0f);
            edited |= ImGui::DragFloat("Slip Angle", &slipAngle, 0.5f, 5.0f, 80.0f, "%.1f deg");
            edited |= ImGui::DragInt("Settle Passes", &settleIterations, 1.0f, 1, 64);
            edited |= ImGui::DragInt("Runoff Passes", &waterIterations, 1.0f, 1, 64);
            edited |= ImGui::DragFloat("Wind Azimuth", &windAzimuth, 1.0f, 0.0f, 360.0f, "%.0f deg");
            edited |= ImGui::Checkbox("Use Scene Sun", &useSceneSun);
            if (!useSceneSun) {
                edited |= ImGui::DragFloat("Sun Azimuth", &sunAzimuth, 1.0f, 0.0f, 360.0f, "%.0f deg");
                edited |= ImGui::DragFloat("Sun Elevation", &sunElevation, 0.5f, -89.0f, 89.0f, "%.1f deg");
            }
            ImGui::TreePop();
        }
        if (edited) {
            preset = SnowClimatePreset::Custom;
            dirty = true;
        }
    }

    NodeSystem::PinValue ClimateNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto exposure = getHeightInput(1, ctx);
        if (!height.isValid()) {
            ctx.addError(id, "Climate requires a height input");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(exposure, height.width, height.height)) {
            ctx.addError(id, "Climate Exposure must match the height resolution");
            return NodeSystem::PinValue{};
        }

        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, height.width);
        auto result = createMaskOutput(height.width, height.height);
        const float transition = (std::max)(temperatureTransition, 0.1f);
        const float altitudeTransition = (std::max)(snowLineTransition, 0.01f);
        for (int y = 0; y < height.height; ++y) {
            for (int x = 0; x < height.width; ++x) {
                const size_t index = static_cast<size_t>(y) * height.width + x;
                const float physicalHeight = (*height.data)[index] * metric.heightScale;
                const float solarExposure = exposure.isValid()
                    ? clampValue((*exposure.data)[index], 0.0f, 1.0f)
                    : directionalExposure01(height, x, y, metric, sunAzimuth, sunElevation);
                const float temperature = seaLevelTemperature - lapseRate * (physicalHeight / 1000.0f) +
                    solarExposure * solarHeating;
                const float thermalCold = clampValue(
                    (freezePoint + transition - temperature) / (2.0f * transition), 0.0f, 1.0f);
                const float altitudeCold = smoothstepLocal(
                    snowLine - altitudeTransition, snowLine + altitudeTransition, physicalHeight);
                const float coldness = (std::max)(thermalCold, altitudeCold);
                (*result.data)[index] = outputIndex == 0
                    ? coldness
                    : clampValue(solarExposure * (1.0f - coldness * 0.65f), 0.0f, 1.0f);
            }
        }
        return result;
    }

    void ClimateNode::drawContent() {
        if (ImGui::DragFloat("Base Temperature", &seaLevelTemperature, 0.25f, -50.0f, 50.0f, "%.1f C")) dirty = true;
        if (ImGui::DragFloat("Lapse / 1000", &lapseRate, 0.1f, 0.0f, 20.0f, "%.1f C")) dirty = true;
        if (ImGui::DragFloat("Freeze Point", &freezePoint, 0.1f, -20.0f, 10.0f, "%.1f C")) dirty = true;
        if (ImGui::DragFloat("Thermal Blend", &temperatureTransition, 0.1f, 0.1f, 20.0f)) dirty = true;
        if (ImGui::DragFloat("Snow Line", &snowLine, 0.25f)) dirty = true;
        if (ImGui::DragFloat("Line Blend", &snowLineTransition, 0.1f, 0.01f, 1000.0f)) dirty = true;
        if (ImGui::SliderFloat("Solar Heating", &solarHeating, 0.0f, 20.0f)) dirty = true;
        if (ImGui::DragFloat("Sun Azimuth", &sunAzimuth, 1.0f, 0.0f, 360.0f, "%.0f deg")) dirty = true;
        if (ImGui::DragFloat("Sun Elevation", &sunElevation, 0.5f, 1.0f, 89.0f, "%.1f deg")) dirty = true;
    }

    NodeSystem::PinValue SnowfallNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto coldnessInput = getHeightInput(1, ctx);
        const auto exposure = getHeightInput(2, ctx);
        const auto mask = getHeightInput(3, ctx);
        if (!height.isValid() || height.width < 2 || height.height < 2) {
            ctx.addError(id, "Snowfall requires at least a 2x2 height input");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(coldnessInput, height.width, height.height) ||
            !sameImageExtent(exposure, height.width, height.height) ||
            !sameImageExtent(mask, height.width, height.height)) {
            ctx.addError(id, "Snowfall inputs must have matching resolutions");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, w);
        auto result = createMaskOutput(w, h);
        for (int y = 0; y < h; ++y) {
            const float v = h > 1 ? static_cast<float>(y) / (h - 1) : 0.0f;
            for (int x = 0; x < w; ++x) {
                const float u = w > 1 ? static_cast<float>(x) / (w - 1) : 0.0f;
                const size_t index = static_cast<size_t>(y) * w + x;
                const float physicalHeight = (*height.data)[index] * metric.heightScale;
                const float coldness = coldnessInput.isValid()
                    ? clampValue((*coldnessInput.data)[index], 0.0f, 1.0f)
                    : smoothstepLocal(snowLine - snowLineTransition, snowLine + snowLineTransition, physicalHeight);
                const float sun = exposure.isValid() ? clampValue((*exposure.data)[index], 0.0f, 1.0f) : 0.5f;
                const float slope = surfaceSlope01(height, x, y, metric);
                const float slopeRetention = clampValue(1.0f - slope * (1.45f - slopeAdhesion), 0.0f, 1.0f);
                const float patch = interpolatedPatchNoise(u, v, patchScale, seed);
                const float scour = 1.0f - windScour * (0.35f + 0.65f * patch);
                const float authoredMask = mask.isValid() ? clampValue((*mask.data)[index], 0.0f, 1.0f) : 1.0f;
                const float snowMass = amount * coldness * slopeRetention *
                    (1.0f - sunLoss * sun) * scour * authoredMask;
                (*result.data)[index] = clampValue(snowMass, 0.0f, 1.0f);
            }
        }
        return result;
    }

    void SnowfallNode::drawContent() {
        if (ImGui::SliderFloat("Amount", &amount, 0.0f, 4.0f)) dirty = true;
        if (ImGui::DragFloat("Snow Line", &snowLine, 0.25f)) dirty = true;
        if (ImGui::DragFloat("Line Blend", &snowLineTransition, 0.1f, 0.01f, 1000.0f)) dirty = true;
        if (ImGui::SliderFloat("Slope Adhesion", &slopeAdhesion, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Sun Loss", &sunLoss, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Wind Scour", &windScour, 0.0f, 1.0f)) dirty = true;
        if (ImGui::DragFloat("Patch Scale", &patchScale, 0.25f, 1.0f, 256.0f)) dirty = true;
        if (ImGui::DragInt("Seed", &seed)) dirty = true;
    }

    NodeSystem::PinValue SnowSettleNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto snow = getHeightInput(1, ctx);
        const auto mask = getHeightInput(2, ctx);
        if (!height.isValid() || !snow.isValid()) {
            ctx.addError(id, "Snow Settle requires Height and Snow inputs");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(snow, height.width, height.height) || !sameImageExtent(mask, height.width, height.height)) {
            ctx.addError(id, "Snow Settle inputs must have matching resolutions");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const size_t pixelCount = static_cast<size_t>(w) * h;
        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, w);
        std::vector<float> current = *snow.data;
        std::vector<float> next(pixelCount, 0.0f);
        const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
        const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
        const float distance[8] = {1.41421356f, 1.0f, 1.41421356f, 1.0f, 1.0f, 1.41421356f, 1.0f, 1.41421356f};
        const float windRadians = windAzimuth * 0.0174532925f;
        const int windDx = clampValue(static_cast<int>(std::round(std::sin(windRadians))), -1, 1);
        const int windDy = clampValue(static_cast<int>(std::round(std::cos(windRadians))), -1, 1);

        for (int iteration = 0; iteration < clampValue(iterations, 1, 64); ++iteration) {
            std::fill(next.begin(), next.end(), 0.0f);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t index = static_cast<size_t>(y) * w + x;
                    float remaining = (std::max)(current[index], 0.0f);
                    const float moveMask = mask.isValid() ? clampValue((*mask.data)[index], 0.0f, 1.0f) : 1.0f;
                    int bestIndex = -1;
                    float bestSlopeDegrees = 0.0f;
                    const float centerSurface = ((*height.data)[index] + current[index] * depthScale) * metric.heightScale;
                    for (int direction = 0; direction < 8; ++direction) {
                        const int nx = x + dx[direction], ny = y + dy[direction];
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                        const size_t neighbor = static_cast<size_t>(ny) * w + nx;
                        const float neighborSurface = ((*height.data)[neighbor] + current[neighbor] * depthScale) * metric.heightScale;
                        const float drop = centerSurface - neighborSurface;
                        if (drop <= 0.0f) continue;
                        const float slopeDegrees = TerrainFieldMath::slopeDegrees(
                            drop / ((std::max)(metric.cellSize * distance[direction], 1e-6f)));
                        if (slopeDegrees > bestSlopeDegrees) { bestSlopeDegrees = slopeDegrees; bestIndex = static_cast<int>(neighbor); }
                    }

                    if (bestIndex >= 0 && bestSlopeDegrees > slipAngle) {
                        const float excess = clampValue((bestSlopeDegrees - slipAngle) / (90.0f - slipAngle), 0.0f, 1.0f);
                        const float moved = remaining * avalancheRate * excess * moveMask;
                        remaining -= moved;
                        next[bestIndex] += moved;
                    }

                    const int wx = x + windDx, wy = y + windDy;
                    if ((windDx != 0 || windDy != 0) && wx >= 0 && wx < w && wy >= 0 && wy < h) {
                        const float moved = remaining * windStrength * moveMask;
                        remaining -= moved;
                        next[static_cast<size_t>(wy) * w + wx] += moved;
                    }
                    next[index] += remaining;
                }
            }
            current.swap(next);
        }

        if (outputIndex == 0) {
            auto result = createMaskOutput(w, h);
            for (size_t index = 0; index < pixelCount; ++index)
                (*result.data)[index] = clampValue(current[index], 0.0f, 1.0f);
            return result;
        }
        auto result = createHeightOutput(w, h);
        for (size_t index = 0; index < pixelCount; ++index) {
            const float visibleDepth = current[index] * depthScale * (1.0f - compaction * 0.75f);
            (*result.data)[index] = clampValue((*height.data)[index] + visibleDepth, 0.0f, 1.0f);
        }
        return result;
    }

    void SnowSettleNode::drawContent() {
        if (ImGui::DragInt("Iterations", &iterations, 1, 1, 64)) dirty = true;
        if (ImGui::DragFloat("Slip Angle", &slipAngle, 0.5f, 5.0f, 80.0f, "%.1f deg")) dirty = true;
        if (ImGui::SliderFloat("Avalanche", &avalancheRate, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Compaction", &compaction, 0.0f, 1.0f)) dirty = true;
        if (ImGui::DragFloat("Wind Azimuth", &windAzimuth, 1.0f, 0.0f, 360.0f, "%.0f deg")) dirty = true;
        if (ImGui::SliderFloat("Wind Transport", &windStrength, 0.0f, 0.5f)) dirty = true;
        if (ImGui::SliderFloat("Depth", &depthScale, 0.0f, 0.25f)) dirty = true;
    }

    NodeSystem::PinValue SnowMeltFreezeNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto snow = getHeightInput(0, ctx);
        const auto coldness = getHeightInput(1, ctx);
        const auto solarHeat = getHeightInput(2, ctx);
        const auto wetness = getHeightInput(3, ctx);
        if (!snow.isValid()) {
            ctx.addError(id, "Snow Melt / Freeze requires a Snow input");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(coldness, snow.width, snow.height) ||
            !sameImageExtent(solarHeat, snow.width, snow.height) ||
            !sameImageExtent(wetness, snow.width, snow.height)) {
            ctx.addError(id, "Snow Melt / Freeze inputs must have matching resolutions");
            return NodeSystem::PinValue{};
        }

        auto result = createMaskOutput(snow.width, snow.height);
        for (size_t index = 0; index < snow.pixelCount(); ++index) {
            const float snowMass = clampValue((*snow.data)[index], 0.0f, 1.0f);
            const float cold = coldness.isValid() ? clampValue((*coldness.data)[index], 0.0f, 1.0f) : 0.5f;
            const float solar = solarHeat.isValid() ? clampValue((*solarHeat.data)[index], 0.0f, 1.0f) : 0.5f;
            const float water = wetness.isValid() ? clampValue((*wetness.data)[index], 0.0f, 1.0f) : 0.0f;
            const float meltFraction = clampValue((1.0f - cold) * meltRate + solar * solarMelt, 0.0f, 1.0f);
            const float melted = snowMass * meltFraction;
            const float compactedIce = snowMass * cold * iceCompaction;
            const float refrozen = clampValue((melted + water) * cold * freezeRate, 0.0f, 1.0f);
            const float remainingSnow = clampValue(snowMass - melted - compactedIce, 0.0f, 1.0f);
            const float meltwater = clampValue(melted - refrozen, 0.0f, 1.0f);
            const float ice = clampValue(compactedIce + refrozen, 0.0f, 1.0f);
            (*result.data)[index] = outputIndex == 0 ? remainingSnow : (outputIndex == 1 ? meltwater : ice);
        }
        return result;
    }

    void SnowMeltFreezeNode::drawContent() {
        if (ImGui::SliderFloat("Melt Rate", &meltRate, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Solar Melt", &solarMelt, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Freeze Rate", &freezeRate, 0.0f, 1.0f)) dirty = true;
        if (ImGui::SliderFloat("Ice Compaction", &iceCompaction, 0.0f, 1.0f)) dirty = true;
    }

    NodeSystem::PinValue GlacierFlowNode::compute(int outputIndex, NodeSystem::EvaluationContext& ctx) {
        const auto height = getHeightInput(0, ctx);
        const auto ice = getHeightInput(1, ctx);
        const auto mask = getHeightInput(2, ctx);
        if (!height.isValid() || !ice.isValid()) {
            ctx.addError(id, "Glacier Flow requires Height and Ice inputs");
            return NodeSystem::PinValue{};
        }
        if (!sameImageExtent(ice, height.width, height.height) || !sameImageExtent(mask, height.width, height.height)) {
            ctx.addError(id, "Glacier Flow inputs must have matching resolutions");
            return NodeSystem::PinValue{};
        }

        const int w = height.width;
        const int h = height.height;
        const size_t pixelCount = static_cast<size_t>(w) * h;
        const TerrainMetricScale metric = resolveTerrainMetricScale(ctx, w);
        std::vector<float> current = *ice.data;
        std::vector<float> next(pixelCount, 0.0f);
        std::vector<float> heightDelta(outputIndex == 0 ? pixelCount : 0, 0.0f);
        const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
        const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
        const float distance[8] = {1.41421356f, 1.0f, 1.41421356f, 1.0f, 1.0f, 1.41421356f, 1.0f, 1.41421356f};

        for (int iteration = 0; iteration < clampValue(iterations, 1, 64); ++iteration) {
            std::fill(next.begin(), next.end(), 0.0f);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t index = static_cast<size_t>(y) * w + x;
                    const float sourceIce = (std::max)(current[index], 0.0f);
                    const float sourceSurface = ((*height.data)[index] + sourceIce * iceDepthScale) * metric.heightScale;
                    int bestIndex = -1;
                    float bestGradient = 0.0f;
                    for (int direction = 0; direction < 8; ++direction) {
                        const int nx = x + dx[direction], ny = y + dy[direction];
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                        const size_t neighbor = static_cast<size_t>(ny) * w + nx;
                        const float neighborSurface = ((*height.data)[neighbor] + current[neighbor] * iceDepthScale) * metric.heightScale;
                        const float gradient = (sourceSurface - neighborSurface) /
                            ((std::max)(metric.cellSize * distance[direction], 1e-6f));
                        if (gradient > bestGradient) { bestGradient = gradient; bestIndex = static_cast<int>(neighbor); }
                    }

                    const float authoredMask = mask.isValid() ? clampValue((*mask.data)[index], 0.0f, 1.0f) : 1.0f;
                    const float moved = bestIndex >= 0
                        ? sourceIce * flowStrength * clampValue(bestGradient, 0.0f, 1.0f) * authoredMask : 0.0f;
                    next[index] += sourceIce - moved;
                    if (bestIndex >= 0) next[bestIndex] += moved;
                    if (outputIndex == 0 && moved > 0.0f) {
                        heightDelta[index] -= moved * carvingStrength;
                        const float lowGradient = 1.0f - clampValue(bestGradient * 4.0f, 0.0f, 1.0f);
                        heightDelta[bestIndex] += moved * depositionStrength * lowGradient;
                    }
                }
            }
            current.swap(next);
        }

        if (outputIndex == 1) {
            auto result = createMaskOutput(w, h);
            for (size_t index = 0; index < pixelCount; ++index)
                (*result.data)[index] = clampValue(current[index], 0.0f, 1.0f);
            return result;
        }
        auto result = createHeightOutput(w, h);
        for (size_t index = 0; index < pixelCount; ++index)
            (*result.data)[index] = clampValue((*height.data)[index] + heightDelta[index], 0.0f, 1.0f);
        return result;
    }

    void GlacierFlowNode::drawContent() {
        if (ImGui::DragInt("Iterations", &iterations, 1, 1, 64)) dirty = true;
        if (ImGui::SliderFloat("Flow", &flowStrength, 0.0f, 0.75f)) dirty = true;
        if (ImGui::SliderFloat("Ice Depth", &iceDepthScale, 0.0f, 0.25f)) dirty = true;
        if (ImGui::SliderFloat("Carving", &carvingStrength, 0.0f, 0.05f)) dirty = true;
        if (ImGui::SliderFloat("Deposition", &depositionStrength, 0.0f, 0.05f)) dirty = true;
    }

    // ============================================================================
    // NODE REGISTRY SELF-REGISTRATION
    // ============================================================================
    // Registers every terrain node type under its existing getTypeId() string
    // (already unique, already used for JSON serialization — see e.g. line
    // ~224 `j["typeId"] = getTypeId();`) with the domain-agnostic NodeRegistry.
    // This does NOT replace addTerrainNode()'s switch below (still the primary
    // path for the Terrain tab's "Add Node" menu / NodeType enum) — it adds a
    // second, generic creation path (NodeRegistry::instance().create(typeId))
    // that a future cross-domain node editor (Faz 8) can use without needing
    // to know about NodeType or link against TerrainNodesV2 directly. One
    // static per type, all in this single TU, so registration runs exactly
    // once per type regardless of how many other files include TerrainNodesV2.h.
    namespace {
        NodeSystem::AutoRegisterNode<HeightmapInputNode>     reg_HeightmapInput("TerrainV2.HeightmapInput");
        NodeSystem::AutoRegisterNode<HardnessInputNode>      reg_HardnessInput("TerrainV2.HardnessInput");
        NodeSystem::AutoRegisterNode<NoiseGeneratorNode>     reg_NoiseGenerator("TerrainV2.NoiseGenerator");
        NodeSystem::AutoRegisterNode<MountainRangeNode>      reg_MountainRange("TerrainV2.MountainRange");
        NodeSystem::AutoRegisterNode<BasinValleyNode>        reg_BasinValley("TerrainV2.BasinValley");
        NodeSystem::AutoRegisterNode<TerrainDetailNode>      reg_TerrainDetail("TerrainV2.TerrainDetail");
        NodeSystem::AutoRegisterNode<HydraulicErosionNode>   reg_HydraulicErosion("TerrainV2.HydraulicErosion");
        NodeSystem::AutoRegisterNode<ThermalErosionNode>     reg_ThermalErosion("TerrainV2.ThermalErosion");
        NodeSystem::AutoRegisterNode<FluvialErosionNode>     reg_FluvialErosion("TerrainV2.FluvialErosion");
        NodeSystem::AutoRegisterNode<WindErosionNode>        reg_WindErosion("TerrainV2.WindErosion");
        NodeSystem::AutoRegisterNode<HeightOutputNode>       reg_HeightOutput("TerrainV2.HeightOutput");
        NodeSystem::AutoRegisterNode<SplatOutputNode>        reg_SplatOutput("TerrainV2.SplatOutput");
        NodeSystem::AutoRegisterNode<HardnessOutputNode>     reg_HardnessOutput("TerrainV2.HardnessOutput");
        NodeSystem::AutoRegisterNode<MathNode>               reg_Math("TerrainV2.Math");
        NodeSystem::AutoRegisterNode<BlendNode>              reg_Blend("TerrainV2.Blend");
        NodeSystem::AutoRegisterNode<ClampNode>              reg_Clamp("TerrainV2.Clamp");
        NodeSystem::AutoRegisterNode<InvertNode>             reg_Invert("TerrainV2.Invert");
        NodeSystem::AutoRegisterNode<SlopeMaskNode>          reg_SlopeMask("TerrainV2.SlopeMask");
        NodeSystem::AutoRegisterNode<HeightMaskNode>         reg_HeightMask("TerrainV2.HeightMask");
        NodeSystem::AutoRegisterNode<CurvatureMaskNode>      reg_CurvatureMask("TerrainV2.CurvatureMask");
        NodeSystem::AutoRegisterNode<FlowMaskNode>           reg_FlowMask("TerrainV2.FlowMask");
        NodeSystem::AutoRegisterNode<ExposureMaskNode>       reg_ExposureMask("TerrainV2.ExposureMask");
        NodeSystem::AutoRegisterNode<TerrainAnalysisNode>    reg_TerrainAnalysis("TerrainV2.TerrainAnalysis");
        NodeSystem::AutoRegisterNode<TerrainFieldsOutputNode> reg_TerrainFieldsOutput("TerrainV2.TerrainFieldsOutput");
        NodeSystem::AutoRegisterNode<PublishFieldNode> reg_PublishField("TerrainV2.PublishField");
        NodeSystem::AutoRegisterNode<BiomeComposerNode>      reg_BiomeComposer("TerrainV2.BiomeComposer");
        NodeSystem::AutoRegisterNode<FoliageLayerNode>       reg_FoliageLayer("TerrainV2.FoliageLayer");
        NodeSystem::AutoRegisterNode<FoliageSetNode>         reg_FoliageSet("TerrainV2.FoliageSet");
        NodeSystem::AutoRegisterNode<FoliageOutputNode>      reg_FoliageOutput("TerrainV2.FoliageOutput");
        NodeSystem::AutoRegisterNode<WatershedAnalysisNode>  reg_WatershedAnalysis("TerrainV2.WatershedAnalysis");
        NodeSystem::AutoRegisterNode<LakeBasinNode>          reg_LakeBasin("TerrainV2.LakeBasin");
        NodeSystem::AutoRegisterNode<LakeSurfaceOutputNode>  reg_LakeSurfaceOutput("TerrainV2.LakeSurfaceOutput");
        NodeSystem::AutoRegisterNode<RiverNetworkNode>       reg_RiverNetwork("TerrainV2.RiverNetwork");
        NodeSystem::AutoRegisterNode<RiverHydraulicsNode>    reg_RiverHydraulics("TerrainV2.RiverHydraulics");
        NodeSystem::AutoRegisterNode<RiverSplineOutputNode>  reg_RiverSplineOutput("TerrainV2.RiverSplineOutput");
        NodeSystem::AutoRegisterNode<RiverBedCarveNode>      reg_RiverBedCarve("TerrainV2.RiverBedCarve");
        NodeSystem::AutoRegisterNode<RiverLakeEasyNode>      reg_RiverLakeEasy("TerrainV2.RiverLakeEasy");
        NodeSystem::AutoRegisterNode<SmoothNode>             reg_Smooth("TerrainV2.Smooth");
        NodeSystem::AutoRegisterNode<NormalizeNode>          reg_Normalize("TerrainV2.Normalize");
        NodeSystem::AutoRegisterNode<TerraceNode>            reg_Terrace("TerrainV2.Terrace");
        NodeSystem::AutoRegisterNode<EdgeFalloffNode>        reg_EdgeFalloff("TerrainV2.EdgeFalloff");
        NodeSystem::AutoRegisterNode<MaskCombineNode>        reg_MaskCombine("TerrainV2.MaskCombine");
        NodeSystem::AutoRegisterNode<OverlayNode>            reg_Overlay("TerrainV2.Overlay");
        NodeSystem::AutoRegisterNode<ScreenNode>             reg_Screen("TerrainV2.Screen");
        NodeSystem::AutoRegisterNode<AutoSplatNode>          reg_AutoSplat("TerrainV2.AutoSplat");
        NodeSystem::AutoRegisterNode<MaskPaintNode>          reg_MaskPaint("TerrainV2.MaskPaint");
        NodeSystem::AutoRegisterNode<MaskImageNode>          reg_MaskImage("TerrainV2.MaskImage");
        NodeSystem::AutoRegisterNode<FaultNode>              reg_Fault("TerrainV2.Fault");
        NodeSystem::AutoRegisterNode<MesaNode>               reg_Mesa("TerrainV2.Mesa");
        NodeSystem::AutoRegisterNode<ShearNode>              reg_Shear("TerrainV2.Shear");
        NodeSystem::AutoRegisterNode<ResampleNode>           reg_Resample("TerrainV2.Resample");
        NodeSystem::AutoRegisterNode<TransformNode>          reg_Transform("TerrainV2.Transform");
        NodeSystem::AutoRegisterNode<ChannelExtractNode>     reg_ChannelExtract("TerrainV2.ChannelExtract");
        NodeSystem::AutoRegisterNode<SplatComposeNode>       reg_SplatCompose("TerrainV2.SplatCompose");
        NodeSystem::AutoRegisterNode<RemapNode>              reg_Remap("TerrainV2.Remap");
        NodeSystem::AutoRegisterNode<MaskAdjustNode>         reg_MaskAdjust("TerrainV2.MaskAdjust");
        NodeSystem::AutoRegisterNode<MaskMorphologyNode>     reg_MaskMorphology("TerrainV2.MaskMorphology");
        NodeSystem::AutoRegisterNode<WetnessMapNode>         reg_WetnessMap("TerrainV2.WetnessMap");
        NodeSystem::AutoRegisterNode<SoilDepthNode>          reg_SoilDepth("TerrainV2.SoilDepth");
        NodeSystem::AutoRegisterNode<LithologyNode>          reg_Lithology("TerrainV2.Lithology");
        NodeSystem::AutoRegisterNode<StrataNode>             reg_Strata("TerrainV2.Strata");
        NodeSystem::AutoRegisterNode<CraterCalderaNode>      reg_CraterCaldera("TerrainV2.CraterCaldera");
        NodeSystem::AutoRegisterNode<PlateTectonicsNode>     reg_PlateTectonics("TerrainV2.PlateTectonics");
        NodeSystem::AutoRegisterNode<FoldNode>               reg_Fold("TerrainV2.Fold");
        NodeSystem::AutoRegisterNode<SurfaceComposerNode>    reg_SurfaceComposer("TerrainV2.SurfaceComposer");
        NodeSystem::AutoRegisterNode<SnowClimateNode>       reg_SnowClimate("TerrainV2.SnowClimate");
        NodeSystem::AutoRegisterNode<ClimateNode>            reg_Climate("TerrainV2.Climate");
        NodeSystem::AutoRegisterNode<SnowfallNode>           reg_Snowfall("TerrainV2.Snowfall");
        NodeSystem::AutoRegisterNode<SnowSettleNode>         reg_SnowSettle("TerrainV2.SnowSettle");
        NodeSystem::AutoRegisterNode<SnowMeltFreezeNode>     reg_SnowMeltFreeze("TerrainV2.SnowMeltFreeze");
        NodeSystem::AutoRegisterNode<GlacierFlowNode>        reg_GlacierFlow("TerrainV2.GlacierFlow");
    } // anonymous namespace

    // ============================================================================
    // TERRAIN GRAPH V2 IMPLEMENTATION
    // ============================================================================

    NodeSystem::NodeBase* TerrainNodeGraphV2::addTerrainNode(NodeType type, float x, float y) {
        NodeSystem::NodeBase* node = nullptr;

        switch (type) {
            case NodeType::HeightmapInput: node = addNode<HeightmapInputNode>(); break;
            case NodeType::NoiseGenerator: node = addNode<NoiseGeneratorNode>(); break;
            case NodeType::MountainRange: node = addNode<MountainRangeNode>(); break;
            case NodeType::BasinValley: node = addNode<BasinValleyNode>(); break;
            case NodeType::TerrainDetail: node = addNode<TerrainDetailNode>(); break;
            case NodeType::HydraulicErosion: node = addNode<HydraulicErosionNode>(); break;
            case NodeType::ThermalErosion: node = addNode<ThermalErosionNode>(); break;
            case NodeType::FluvialErosion: node = addNode<FluvialErosionNode>(); break;
            case NodeType::WindErosion: node = addNode<WindErosionNode>(); break;
            case NodeType::HeightOutput: node = addNode<HeightOutputNode>(); break;
            case NodeType::SplatOutput: node = addNode<SplatOutputNode>(); break;
            case NodeType::HardnessOutput: node = addNode<HardnessOutputNode>(); break;
            case NodeType::HardnessInput: node = addNode<HardnessInputNode>(); break;
            case NodeType::Add:
            case NodeType::Subtract:
            case NodeType::Multiply:
                node = addNode<MathNode>();
                if (auto* math = dynamic_cast<MathNode*>(node)) {
                    math->terrainNodeType = type;
                    math->operation = (type == NodeType::Subtract) ? MathOp::Subtract
                                    : (type == NodeType::Multiply) ? MathOp::Multiply
                                                                  : MathOp::Add;
                    math->name = (type == NodeType::Subtract) ? "Subtract"
                               : (type == NodeType::Multiply) ? "Multiply"
                                                             : "Add";
                }
                break;
            case NodeType::Blend: node = addNode<BlendNode>(); break;
            case NodeType::Clamp: node = addNode<ClampNode>(); break;
            case NodeType::Invert: node = addNode<InvertNode>(); break;
            case NodeType::SlopeMask: node = addNode<SlopeMaskNode>(); break;
            case NodeType::HeightMask: node = addNode<HeightMaskNode>(); break;
            case NodeType::CurvatureMask: node = addNode<CurvatureMaskNode>(); break;
            case NodeType::FlowMask: node = addNode<FlowMaskNode>(); break;
            case NodeType::ExposureMask: node = addNode<ExposureMaskNode>(); break;
            case NodeType::TerrainAnalysis: node = addNode<TerrainAnalysisNode>(); break;
            case NodeType::TerrainFieldsOutput: node = addNode<TerrainFieldsOutputNode>(); break;
            case NodeType::PublishField: node = addNode<PublishFieldNode>(); break;
            case NodeType::BiomeComposer: node = addNode<BiomeComposerNode>(); break;
            case NodeType::FoliageLayer: node = addNode<FoliageLayerNode>(); break;
            case NodeType::FoliageSet: node = addNode<FoliageSetNode>(); break;
            case NodeType::FoliageOutput: node = addNode<FoliageOutputNode>(); break;
            case NodeType::WatershedAnalysis: node = addNode<WatershedAnalysisNode>(); break;
            case NodeType::LakeBasin: node = addNode<LakeBasinNode>(); break;
            case NodeType::LakeSurfaceOutput: node = addNode<LakeSurfaceOutputNode>(); break;
            case NodeType::RiverNetwork: node = addNode<RiverNetworkNode>(); break;
            case NodeType::RiverHydraulics: node = addNode<RiverHydraulicsNode>(); break;
            case NodeType::RiverSplineOutput: node = addNode<RiverSplineOutputNode>(); break;
            case NodeType::RiverBedCarve: node = addNode<RiverBedCarveNode>(); break;
            case NodeType::RiverLakeEasy: node = addNode<RiverLakeEasyNode>(); break;
            // NEW OPERATORS
            case NodeType::Smooth: node = addNode<SmoothNode>(); break;
            case NodeType::Normalize: node = addNode<NormalizeNode>(); break;
            case NodeType::Terrace: node = addNode<TerraceNode>(); break;
            case NodeType::EdgeFalloff: node = addNode<EdgeFalloffNode>(); break;
            case NodeType::MaskCombine: node = addNode<MaskCombineNode>(); break;
            case NodeType::Overlay: node = addNode<OverlayNode>(); break;
            case NodeType::Screen: node = addNode<ScreenNode>(); break;
            // NEW: Procedural Texture Nodes
            case NodeType::AutoSplat: node = addNode<AutoSplatNode>(); break;
            case NodeType::MaskPaint: node = addNode<MaskPaintNode>(); break;
            case NodeType::MaskImage: node = addNode<MaskImageNode>(); break;
            // NEW: SatMap Nodes
            case NodeType::SatMapColorRamp: node = addNode<TerrainSatMapColorRampNode>(); break;
            case NodeType::SatMapOutput: node = addNode<TerrainSatMapOutputNode>(); break;
            case NodeType::SatMapBlend: node = addNode<TerrainSatMapBlendNode>(); break;
            case NodeType::GrassMask: node = addNode<TerrainGrassMaskNode>(); break;
            case NodeType::SurfaceMasks: node = addNode<TerrainSurfaceMasksNode>(); break;
            case NodeType::PaintMaskCombine: node = addNode<TerrainPaintMaskCombineNode>(); break;
            // NEW: Geological Transform Nodes
            case NodeType::Fault: node = addNode<FaultNode>(); break;
            case NodeType::Mesa: node = addNode<MesaNode>(); break;
            case NodeType::Shear: node = addNode<ShearNode>(); break;
            // Stacks and Anastomosing - TODO: implement later
            case NodeType::Stacks: break;
            case NodeType::Anastomosing: break;
            case NodeType::Resample: node = addNode<ResampleNode>(); break;
            case NodeType::Transform: node = addNode<TransformNode>(); break;
            case NodeType::ChannelExtract: node = addNode<ChannelExtractNode>(); break;
            case NodeType::SplatCompose: node = addNode<SplatComposeNode>(); break;
            case NodeType::Remap: node = addNode<RemapNode>(); break;
            case NodeType::MaskAdjust: node = addNode<MaskAdjustNode>(); break;
            case NodeType::MaskMorphology: node = addNode<MaskMorphologyNode>(); break;
            case NodeType::WetnessMap: node = addNode<WetnessMapNode>(); break;
            case NodeType::SoilDepth: node = addNode<SoilDepthNode>(); break;
            case NodeType::Lithology: node = addNode<LithologyNode>(); break;
            case NodeType::Strata: node = addNode<StrataNode>(); break;
            case NodeType::CraterCaldera: node = addNode<CraterCalderaNode>(); break;
            case NodeType::StructuralHardness: node = addNode<StructuralHardnessNode>(); break;
            case NodeType::SurfaceRelief: node = addNode<SurfaceReliefNode>(); break;
            case NodeType::CurveInput: node = addNode<TerrainCurveInputNode>(); break;
            case NodeType::CurveToMask: node = addNode<TerrainCurveToMaskNode>(); break;
            case NodeType::RoadCarve: node = addNode<TerrainRoadCarveNode>(); break;
            case NodeType::RoadNetwork: node = addNode<TerrainRoadNetworkNode>(); break;
            case NodeType::RoadFieldsOutput: node = addNode<TerrainRoadFieldsOutputNode>(); break;
            // Disabled legacy passthrough. It is kept creatable ONLY so that
            // projects saved with one still load - which is what its own
            // comment always claimed and what the missing factory case and
            // deserialize branch quietly prevented. Deliberately absent from
            // the add menu: nothing should place a new one.
            case NodeType::ErosionWizard: node = addNode<ErosionWizardNode>(); break;
            case NodeType::PlateTectonics: node = addNode<PlateTectonicsNode>(); break;
            case NodeType::Fold: node = addNode<FoldNode>(); break;
            case NodeType::SurfaceComposer: node = addNode<SurfaceComposerNode>(); break;
            case NodeType::SnowClimate: node = addNode<SnowClimateNode>(); break;
            case NodeType::Climate: node = addNode<ClimateNode>(); break;
            case NodeType::Snowfall: node = addNode<SnowfallNode>(); break;
            case NodeType::SnowSettle: node = addNode<SnowSettleNode>(); break;
            case NodeType::SnowMeltFreeze: node = addNode<SnowMeltFreezeNode>(); break;
            case NodeType::GlacierFlow: node = addNode<GlacierFlowNode>(); break;
        }

        if (node) {
            node->x = x;
            node->y = y;
        }

        return node;
    }

    // Phase A: pure CPU height-data compute. Safe to run on a worker thread —
    // touches only terrain->heightmap (a std::vector<float>) and the node graph's
    // own cached PinValues, never scene.world.objects / mesh_triangles / GPU
    // textures. `ctx` must already have its domain context set by the caller and
    // must be kept alive (and reused, unmodified) for the subsequent
    // evaluateTerrainAuxOutputs() call so cached upstream node results aren't
    // recomputed.
    namespace {
        void captureTerrainSceneSun(TerrainContext& terrainCtx, const SceneData& scene) {
            terrainCtx.has_scene_sun = false;
            captureTerrainCurveSnapshots(terrainCtx, scene);
            // SceneData::world is the renderable HittableList, not the
            // atmosphere World object. The renderer keeps Nishita synchronized
            // from the first directional light, so snapshot that same authored
            // source here. Light::direction is the ray travel direction; climate
            // exposure needs the opposite vector, pointing toward the sun.
            for (const auto& light : scene.lights) {
                if (!light || !light->visible || light->type() != LightType::Directional) continue;
                const float sx = -light->direction.x;
                const float sy = -light->direction.y;
                const float sz = -light->direction.z;
                const float length = std::sqrt(sx * sx + sy * sy + sz * sz);
                if (length <= 1e-6f) continue;
                terrainCtx.has_scene_sun = true;
                terrainCtx.scene_sun_x = sx / length;
                terrainCtx.scene_sun_y = sy / length;
                terrainCtx.scene_sun_z = sz / length;
                break;
            }
        }

        struct ScopedTerrainMeshUpdateDeferral {
            TerrainObject* terrain = nullptr;
            bool previous = false;

            explicit ScopedTerrainMeshUpdateDeferral(TerrainObject* value) : terrain(value) {
                previous = terrain->defer_mesh_updates;
                terrain->defer_mesh_updates = true;
            }

            ~ScopedTerrainMeshUpdateDeferral() {
                terrain->defer_mesh_updates = previous;
            }
        };
    }

    void TerrainNodeGraphV2::captureCommittedTerrainForPreview(TerrainObject* terrain) {
        if (!terrain || previewActive_) return;
        committedPreviewWidth_ = terrain->heightmap.width;
        committedPreviewHeight_ = terrain->heightmap.height;
        committedPreviewScaleXZ_ = terrain->heightmap.scale_xz;
        committedPreviewScaleY_ = terrain->heightmap.scale_y;
        committedPreviewHeightData_ = terrain->heightmap.data;
        committedPreviewFlowMap_ = terrain->flowMap;
        committedPreviewHardnessMap_ = terrain->hardnessMap;
        committedPreviewErosionMapRGBA_ = terrain->erosionMapRGBA;
        previewActive_ = true;
    }

    void TerrainNodeGraphV2::restoreCommittedTerrainData(TerrainObject* terrain) {
        if (!terrain || !previewActive_) return;
        terrain->heightmap.width = committedPreviewWidth_;
        terrain->heightmap.height = committedPreviewHeight_;
        terrain->heightmap.scale_xz = committedPreviewScaleXZ_;
        terrain->heightmap.scale_y = committedPreviewScaleY_;
        terrain->heightmap.data = committedPreviewHeightData_;
        terrain->flowMap = committedPreviewFlowMap_;
        terrain->hardnessMap = committedPreviewHardnessMap_;
        terrain->erosionMapRGBA = committedPreviewErosionMapRGBA_;
    }

    void TerrainNodeGraphV2::clearCommittedPreviewSnapshot() {
        previewActive_ = false;
        displayedPreviewNodeId_ = 0;
        committedPreviewWidth_ = 0;
        committedPreviewHeight_ = 0;
        committedPreviewHeightData_.clear();
        committedPreviewFlowMap_.clear();
        committedPreviewHardnessMap_.clear();
        committedPreviewErosionMapRGBA_.clear();
    }

    bool TerrainNodeGraphV2::evaluateTerrainHeightData(TerrainObject* terrain, NodeSystem::EvaluationContext& ctx,
                                                        uint32_t previewNodeId) {
        if (!terrain) return false;
        RTPERF_SCOPE("terrain.graph.height");

        // TerrainManager erosion functions also serve direct/non-node callers and
        // normally refresh the mesh themselves.  A node chain must defer those
        // side effects: on first evaluation they otherwise create flatMesh on the
        // worker without adding it to SceneData, and on a resolution-changing
        // input reload they replace the scene-owned mesh with an orphan.  Restore
        // the caller's state on every return (and during exception unwinding).
        ScopedTerrainMeshUpdateDeferral deferMeshUpdates(terrain);

        // CRITICAL FIX: Preserve AND RESTORE scale values at the START
        // If terrain is in a "broken" state from a previous failed evaluation,
        // we need to fix it immediately. Don't just preserve - actively repair.
        float preserved_scale_xz = terrain->heightmap.scale_xz;
        float preserved_scale_y = terrain->heightmap.scale_y;

        // Force valid scale values immediately - repair broken terrain state
        if (!std::isfinite(preserved_scale_xz) || preserved_scale_xz < 1.0f) preserved_scale_xz = 100.0f;
        if (!std::isfinite(preserved_scale_y) || preserved_scale_y < 0.1f) preserved_scale_y = 10.0f;

        // IMMEDIATELY apply valid scales to terrain (repair before evaluation)
        terrain->heightmap.scale_xz = preserved_scale_xz;
        terrain->heightmap.scale_y = preserved_scale_y;

        NodeSystem::Image2DData heightData;
        if (previewNodeId != 0) {
            NodeSystem::NodeBase* previewNode = getNode(previewNodeId);
            if (!previewNode) return false;

            // Output nodes have no output socket; preview their Height input.
            if (auto* heightOutput = dynamic_cast<HeightOutputNode*>(previewNode)) {
                ctx.beginNode(heightOutput->id);
                heightData = heightOutput->getHeightInput(0, ctx);
                ctx.endNode();
                heightOutput->dirty = false;
            } else {
                // Pulling a selected Height output naturally evaluates only its
                // upstream dependency DAG, which is the selected-node preview behavior.
                for (size_t outputIndex = 0; outputIndex < previewNode->outputs.size(); ++outputIndex) {
                    const auto& pin = previewNode->outputs[outputIndex];
                    if (pin.dataType != NodeSystem::DataType::Image2D ||
                        pin.imageSemantic != NodeSystem::ImageSemantic::Height) continue;
                    NodeSystem::PinValue value = previewNode->requestOutput(static_cast<int>(outputIndex), ctx);
                    if (const auto* image = std::get_if<NodeSystem::Image2DData>(&value)) heightData = *image;
                    break;
                }
            }
        } else {
            HeightOutputNode* heightOutputNode = nullptr;
            for (auto& node : nodes) {
                if (node->getTypeId() == "TerrainV2.HeightOutput") {
                    heightOutputNode = dynamic_cast<HeightOutputNode*>(node.get());
                    if (heightOutputNode) break;
                }
            }
            if (!heightOutputNode) return false;
            ctx.beginNode(heightOutputNode->id);
            heightData = heightOutputNode->getHeightInput(0, ctx);
            ctx.endNode();
            heightOutputNode->dirty = false;
        }

        // Check for errors in the evaluation chain
        if (ctx.hasErrors()) {
            for (const auto& err : ctx.getErrors()) {
                SCENE_LOG_ERROR("Terrain Graph Error (Node " + std::to_string(err.nodeId) + "): " + err.message);
            }
        }

        // CRITICAL CHECK: Verify input data integrity
        if (!heightData.isValid() || !heightData.data || heightData.width < 2 || heightData.height < 2) {
            // If data is invalid or too small (e.g. uninitialized), do not update terrain
            // This prevents "scrambled" artifacts during initialization
            return false;
        }

        // Compare against the dimensions captured before evaluation. Intermediate
        // nodes may already have assigned their input dimensions to TerrainObject,
        // which would hide a real topology change at this point.
        TerrainContext* evaluationTerrain = ctx.getDomainContext<TerrainContext>();
        bool resized = !evaluationTerrain ||
                       evaluationTerrain->width != heightData.width ||
                       evaluationTerrain->height != heightData.height;
        lastEvaluateResized_.store(resized);
        if (resized) {
            terrain->heightmap.width = heightData.width;
            terrain->heightmap.height = heightData.height;
            terrain->heightmap.data.resize(heightData.width * heightData.height);
        }

        // Never publish non-finite vertex heights. Even one NaN/Inf expands or
        // invalidates acceleration-structure bounds and appears as giant blocks
        // in front of the camera. Solver nodes perform stronger source-relative
        // validation; this is the final graph-boundary safety net.
        terrain->heightmap.data = *heightData.data;
        const size_t repairedSamples = repairNonFiniteHeightField(terrain->heightmap.data);
        if (repairedSamples != 0) {
            SCENE_LOG_WARN("[Terrain Graph] Repaired " + std::to_string(repairedSamples) +
                " non-finite output height samples before mesh/BVH publication.");
        }

        const size_t pixelCount = static_cast<size_t>(heightData.width) * heightData.height;
        if (terrain->flowMap.size() != pixelCount) terrain->flowMap.clear();
        if (terrain->hardnessMap.size() != pixelCount) terrain->hardnessMap.clear();
        if (terrain->erosionMapRGBA.size() != pixelCount * 4) terrain->erosionMapRGBA.clear();

        // CRITICAL FIX: Restore scale values after node graph evaluation
        // This ensures terrain physical dimensions remain constant regardless of node chain
        terrain->heightmap.scale_xz = preserved_scale_xz;
        terrain->heightmap.scale_y = preserved_scale_y;

        ctx.setProgress(1.0f);

        return true;
    }

    // Phase B: MAIN THREAD ONLY. SplatOutputNode::compute() calls
    // terrain->splatMap->updateGPU() — a GPU texture upload.
    bool TerrainNodeGraphV2::evaluateTerrainAuxOutputs(
        TerrainObject* terrain, SceneData& scene, NodeSystem::EvaluationContext& ctx) {
        if (!terrain) return false;
        RTPERF_SCOPE("terrain.graph.aux_outputs");

        // An auxiliary output can pull an erosion node that is not part of the
        // height-output chain (or pull it first in synchronous evaluation). Keep
        // the same single-finalize rule used by evaluateTerrainHeightData().
        ScopedTerrainMeshUpdateDeferral deferMeshUpdates(terrain);

        std::vector<SplatOutputNode*> splatOutputNodes;
        std::vector<TerrainSatMapOutputNode*> satMapOutputNodes;
        std::vector<HardnessOutputNode*> hardnessOutputNodes;
        std::vector<TerrainFieldsOutputNode*> fieldOutputNodes;
        std::vector<PublishFieldNode*> publishFieldNodes;
        std::vector<TerrainRoadFieldsOutputNode*> roadFieldOutputNodes;
        std::vector<FoliageOutputNode*> foliageOutputNodes;
        std::vector<RiverSplineOutputNode*> riverOutputNodes;
        std::vector<LakeBasinNode*> lakeBasinNodes;
        std::vector<LakeSurfaceOutputNode*> lakeSurfaceOutputNodes;
        const auto publicationAllowed = [this](const TerrainNodeBase* node) {
            if (!node || !node->publicationEnabled) return false;
            const NodeSystem::NodeGroup* group = node->groupId ? getGroup(node->groupId) : nullptr;
            return !group || group->publicationEnabled;
        };
        for (auto& node : nodes) {
            std::string typeId = node->getTypeId();
            if (typeId == "TerrainV2.SplatOutput") {
                if (auto* splat = dynamic_cast<SplatOutputNode*>(node.get())) {
                    splatOutputNodes.push_back(splat);
                }
            } else if (typeId == "TerrainV2.HardnessOutput") {
                if (auto* hardness = dynamic_cast<HardnessOutputNode*>(node.get())) {
                    hardnessOutputNodes.push_back(hardness);
                }
            } else if (typeId == "TerrainV2.TerrainFieldsOutput") {
                if (auto* fields = dynamic_cast<TerrainFieldsOutputNode*>(node.get())) {
                    fieldOutputNodes.push_back(fields);
                }
            } else if (typeId == "TerrainV2.PublishField") {
                if (auto* publish = dynamic_cast<PublishFieldNode*>(node.get())) {
                    publishFieldNodes.push_back(publish);
                }
            } else if (typeId == "TerrainV2.RoadFieldsOutput") {
                if (auto* roadFields = dynamic_cast<TerrainRoadFieldsOutputNode*>(node.get())) {
                    roadFieldOutputNodes.push_back(roadFields);
                }
            } else if (typeId == "TerrainV2.FoliageOutput") {
                if (auto* foliage = dynamic_cast<FoliageOutputNode*>(node.get())) {
                    foliage->lastScatteredGroupIds.clear();
                    foliage->lastSpawnedInstanceCount = 0;
                    foliageOutputNodes.push_back(foliage);
                }
            } else if (typeId == "TerrainV2.LakeBasin") {
                if (auto* lakeBasin = dynamic_cast<LakeBasinNode*>(node.get())) {
                    lakeBasinNodes.push_back(lakeBasin);
                }
            } else if (typeId == "TerrainV2.LakeSurfaceOutput") {
                if (auto* lakeOutput = dynamic_cast<LakeSurfaceOutputNode*>(node.get())) {
                    lakeSurfaceOutputNodes.push_back(lakeOutput);
                }
            } else if (typeId == "TerrainV2.RiverSplineOutput") {
                if (auto* riverOutput = dynamic_cast<RiverSplineOutputNode*>(node.get())) {
                    riverOutputNodes.push_back(riverOutput);
                }
            } else if (typeId == "Terrain.SatMapOutput") {
                if (auto* satMapOutput = dynamic_cast<TerrainSatMapOutputNode*>(node.get())) {
                    satMapOutputNodes.push_back(satMapOutput);
                }
            }
        }

        // Rebuild the publication set once per evaluation. Individual output
        // nodes only add their connected fields, so multiple publishers can be
        // used without erasing one another and disconnected pins cannot leave
        // stale mesh attributes behind.
        terrain->analysisFields.clear();
        terrain->waterBodies.erase(
            std::remove_if(terrain->waterBodies.begin(), terrain->waterBodies.end(),
                [](const WaterBodyData& body) { return body.sourceNodeId >= 0; }),
            terrain->waterBodies.end());

        // Pull-based evaluation through the connected graph. Any node shared with
        // the height chain already evaluated in phase A is served from ctx's cache.
        for (auto* splatNode : splatOutputNodes) {
            if (!publicationAllowed(splatNode)) continue;
            ctx.beginNode(splatNode->id);
            splatNode->compute(0, ctx);
            ctx.endNode();
            splatNode->dirty = false;
        }
        for (auto* satMapNode : satMapOutputNodes) {
            if (!publicationAllowed(satMapNode)) continue;
            ctx.beginNode(satMapNode->id);
            satMapNode->compute(0, ctx);
            ctx.endNode();
            satMapNode->dirty = false;
        }
        for (auto* hardNode : hardnessOutputNodes) {
            if (!publicationAllowed(hardNode)) continue;
            ctx.beginNode(hardNode->id);
            hardNode->compute(0, ctx);
            ctx.endNode();
            hardNode->dirty = false;
        }
        for (auto* lakeNode : lakeBasinNodes) {
            if (!publicationAllowed(lakeNode)) continue;
            ctx.beginNode(lakeNode->id);
            lakeNode->compute(0, ctx);
            ctx.endNode();
            lakeNode->dirty = false;
            if (!ctx.isCancelled()) lakeNode->publishWaterBodies(terrain);
        }
        for (auto* fieldNode : fieldOutputNodes) {
            if (!publicationAllowed(fieldNode)) continue;
            ctx.beginNode(fieldNode->id);
            fieldNode->compute(0, ctx);
            ctx.endNode();
            fieldNode->dirty = false;
        }
        // After Terrain Fields Output, so an authored mask can be built out of
        // the measured fields it just published, and before the foliage nodes,
        // which are the main consumers of what lands here.
        for (auto* publishNode : publishFieldNodes) {
            if (!publicationAllowed(publishNode)) continue;
            ctx.beginNode(publishNode->id);
            publishNode->compute(0, ctx);
            ctx.endNode();
            publishNode->dirty = false;
        }
        // Canonical road fields are committed as one validated snapshot. Keep
        // this before foliage so exclusion consumers see the current revision.
        for (auto* roadFieldNode : roadFieldOutputNodes) {
            if (!publicationAllowed(roadFieldNode)) continue;
            ctx.beginNode(roadFieldNode->id);
            roadFieldNode->compute(0, ctx);
            ctx.endNode();
            roadFieldNode->dirty = false;
        }
        // Foliage recipes consume the named-field contract published above but
        // only update InstanceGroup authoring settings. They never own or rebuild
        // the runtime instance arrays during terrain evaluation.
        for (auto* foliageNode : foliageOutputNodes) {
            if (!publicationAllowed(foliageNode)) continue;
            ctx.beginNode(foliageNode->id);
            foliageNode->compute(0, ctx);
            ctx.endNode();
            foliageNode->dirty = false;
        }
        bool sceneTopologyChanged = false;
        for (auto* lakeOutput : lakeSurfaceOutputNodes) {
            const bool enabled = publicationAllowed(lakeOutput);
            lakeOutput->sourceLakeNodeId = -1;
            if (enabled && !lakeOutput->inputs.empty()) {
                for (const auto& link : links) {
                    if (link.endPinId != lakeOutput->inputs[0].id) continue;
                    if (auto* sourceLake = dynamic_cast<LakeBasinNode*>(getPinOwner(link.startPinId))) {
                        lakeOutput->sourceLakeNodeId = static_cast<int>(sourceLake->id);
                    }
                    break;
                }
            }
            if (enabled) {
                ctx.beginNode(lakeOutput->id);
                lakeOutput->compute(0, ctx);
                ctx.endNode();
                lakeOutput->dirty = false;
            } else {
                lakeOutput->pendingFields = {};
            }
            if (!ctx.isCancelled()) {
                // applyGeneratedLakes removes surfaces owned by this sink before
                // publishing replacements; calling it while disabled prevents
                // stale lake geometry from surviving an output toggle.
                sceneTopologyChanged |= lakeOutput->applyGeneratedLakes(scene, terrain);
            }
        }
        for (auto* riverNode : riverOutputNodes) {
            const bool enabled = publicationAllowed(riverNode);
            if (enabled) {
                ctx.beginNode(riverNode->id);
                riverNode->compute(0, ctx);
                ctx.endNode();
                riverNode->dirty = false;
            } else {
                riverNode->pendingPaths.clear();
            }
            if (!ctx.isCancelled()) {
                // The apply pass also removes previously owned river objects.
                sceneTopologyChanged |= riverNode->applyGeneratedRivers(scene, terrain);
            }
        }
        if (!ctx.isCancelled()) {
            const std::string terrainTag = "_T" + std::to_string(terrain->id) + "_N";
            removeOrphanWaterBodies("AutoLake" + terrainTag, lakeSurfaceOutputNodes);
            removeOrphanWaterBodies("AutoRiver" + terrainTag, riverOutputNodes);
        }
        return sceneTopologyChanged;
    }

    TerrainNodeGraphV2::DirtyEvaluationImpact
    TerrainNodeGraphV2::classifyDirtyEvaluationImpact() {
        bool materialOnlySinkDirty = false;
        bool foliageOnlySinkDirty = false;
        const auto publicationAllowed = [this](const TerrainNodeBase* node) {
            if (!node || !node->publicationEnabled) return false;
            const NodeSystem::NodeGroup* group = node->groupId ? getGroup(node->groupId) : nullptr;
            return !group || group->publicationEnabled;
        };

        // Normally markDirtyDownstream() leaves every affected sink dirty.  A
        // selected-node preview, however, may evaluate and clean part of that
        // chain before the user presses Evaluate.  Classifying only the sink's
        // dirty bit then incorrectly reports that a still-connected edit has no
        // enabled consumer.  Walk the actual downstream graph from every dirty
        // root instead; this also keeps genuinely unconnected editor nodes cheap.
        std::queue<const NodeSystem::NodeBase*> pending;
        std::unordered_set<uint32_t> visited;
        for (const auto& graphNode : nodes) {
            if (graphNode && graphNode->dirty) pending.push(graphNode.get());
        }

        while (!pending.empty()) {
            const NodeSystem::NodeBase* graphNode = pending.front();
            pending.pop();
            if (!graphNode || !visited.insert(graphNode->id).second) continue;

            const auto* terrainNode = dynamic_cast<const TerrainNodeBase*>(graphNode);
            if (terrainNode && publicationAllowed(terrainNode)) {
                const std::string type = terrainNode->getTypeId();
                if (type == "TerrainV2.HeightOutput" ||
                    type == "TerrainV2.HardnessOutput" ||
                    type == "TerrainV2.TerrainFieldsOutput" ||
                    type == "TerrainV2.PublishField" ||
                    type == "TerrainV2.RoadFieldsOutput" ||
                    type == "TerrainV2.LakeBasin" ||
                    type == "TerrainV2.LakeSurfaceOutput" ||
                    type == "TerrainV2.RiverSplineOutput") {
                    return DirtyEvaluationImpact::GeometryOrScene;
                }
                if (type == "TerrainV2.SplatOutput" ||
                    type == "Terrain.SatMapOutput") materialOnlySinkDirty = true;
                if (type == "TerrainV2.FoliageOutput") foliageOnlySinkDirty = true;
            }

            for (const auto& output : graphNode->outputs) {
                for (const auto& link : links) {
                    if (link.startPinId != output.id) continue;
                    if (const NodeSystem::NodeBase* consumer = getPinOwner(link.endPinId);
                        consumer && !consumer->holdsStoredOutput()) {
                        pending.push(consumer);
                    }
                }
            }
        }
        if (materialOnlySinkDirty && foliageOnlySinkDirty) {
            return DirtyEvaluationImpact::GeometryOrScene;
        }
        return materialOnlySinkDirty ? DirtyEvaluationImpact::MaterialOnly
            : (foliageOnlySinkDirty ? DirtyEvaluationImpact::FoliageOnly
                                    : DirtyEvaluationImpact::None);
    }

    bool TerrainNodeGraphV2::evaluateDirtyMaterialOutputs(
        TerrainObject* terrain, SceneData& scene) {
        if (!terrain || isEvaluatingAsync() || previewActive_ || !cachedEvalContext_) return false;
        if (classifyDirtyEvaluationImpact() != DirtyEvaluationImpact::MaterialOnly) return false;

        if (!cachedTerrainCtx_) cachedTerrainCtx_ = std::make_unique<TerrainContext>(terrain);
        const TerrainContext previousTerrainContext = *cachedTerrainCtx_;
        cachedTerrainCtx_->terrain = terrain;
        cachedTerrainCtx_->width = terrain->heightmap.width;
        cachedTerrainCtx_->height = terrain->heightmap.height;
        cachedTerrainCtx_->scale_xz = terrain->heightmap.scale_xz;
        cachedTerrainCtx_->scale_y = terrain->heightmap.scale_y;
        captureTerrainSceneSun(*cachedTerrainCtx_, scene);

        NodeSystem::EvaluationContext& ctx = *cachedEvalContext_;
        if (!terrainCurveSnapshotsMatch(previousTerrainContext, *cachedTerrainCtx_)) {
            ctx.clearCache();
            markAllDirty();
        }
        ctx.setDomainContext(cachedTerrainCtx_.get());
        ctx.clearErrors();
        ctx.setTotalNodes(static_cast<int>(nodeCount()));
        ScopedTerrainMeshUpdateDeferral deferMeshUpdates(terrain);

        bool evaluatedAny = false;
        for (const auto& graphNode : nodes) {
            auto* terrainOutput = dynamic_cast<TerrainNodeBase*>(graphNode.get());
            if (!terrainOutput || !terrainOutput->dirty || !terrainOutput->publicationEnabled) continue;
            const std::string typeId = terrainOutput->getTypeId();
            if (typeId != "TerrainV2.SplatOutput" &&
                typeId != "Terrain.SatMapOutput") continue;
            const NodeSystem::NodeGroup* group = terrainOutput->groupId
                ? getGroup(terrainOutput->groupId) : nullptr;
            if (group && !group->publicationEnabled) continue;

            ctx.beginNode(terrainOutput->id);
            terrainOutput->compute(0, ctx);
            ctx.endNode();
            evaluatedAny = true;
            if (!ctx.hasErrors()) terrainOutput->dirty = false;
        }

        if (ctx.hasErrors()) {
            for (const auto& error : ctx.getErrors()) {
                SCENE_LOG_ERROR("Terrain material evaluation failed (Node " +
                                std::to_string(error.nodeId) + "): " + error.message);
            }
        }
        return evaluatedAny;
    }

    bool TerrainNodeGraphV2::evaluateInspectorImageOutput(
        uint32_t nodeId, int outputIndex, TerrainObject* terrain,
        NodeSystem::Image2DData& image) {
        if (!terrain || isEvaluatingAsync()) return false;
        NodeSystem::NodeBase* node = getNode(nodeId);
        if (!node || outputIndex < 0 || outputIndex >= static_cast<int>(node->outputs.size())) {
            return false;
        }

        TerrainObject scratchTerrain;
        scratchTerrain.id = terrain->id;
        scratchTerrain.name = terrain->name + "##FieldPreview";
        scratchTerrain.heightmap = terrain->heightmap;
        scratchTerrain.original_heightmap_data = terrain->original_heightmap_data;
        scratchTerrain.hardnessMap = terrain->hardnessMap;
        scratchTerrain.flowMap = terrain->flowMap;
        scratchTerrain.erosionMapRGBA = terrain->erosionMapRGBA;
        scratchTerrain.defer_mesh_updates = true;

        TerrainContext scratchContext(&scratchTerrain);
        scratchContext.publishTerrainState = false;
        if (cachedTerrainCtx_) {
            scratchContext.curveSnapshots = cachedTerrainCtx_->curveSnapshots;
            scratchContext.terrainWorldToLocal = cachedTerrainCtx_->terrainWorldToLocal;
        }
        NodeSystem::EvaluationContext localContext(this);
        NodeSystem::EvaluationContext* evaluation = cachedEvalContext_
            ? cachedEvalContext_.get() : &localContext;

        std::vector<std::pair<NodeSystem::NodeBase*, bool>> dirtySnapshot;
        dirtySnapshot.reserve(nodes.size());
        for (const auto& graphNode : nodes) {
            dirtySnapshot.emplace_back(graphNode.get(), graphNode->dirty);
        }

        evaluation->setDomainContext(&scratchContext);
        evaluation->clearErrors();
        NodeSystem::PinValue result = node->requestOutput(outputIndex, *evaluation);
        for (const auto& [graphNode, wasDirty] : dirtySnapshot) {
            graphNode->dirty = wasDirty;
        }
        if (evaluation == cachedEvalContext_.get()) {
            evaluation->setDomainContext(cachedTerrainCtx_.get());
        }

        const auto* computed = std::get_if<NodeSystem::Image2DData>(&result);
        if (!computed || !computed->isValid()) return false;
        image = *computed;
        return true;
    }

    bool TerrainNodeGraphV2::evaluateDirtyFoliageOutputs(TerrainObject* terrain) {
        if (!terrain || isEvaluatingAsync() || previewActive_ || !cachedEvalContext_) return false;
        if (classifyDirtyEvaluationImpact() != DirtyEvaluationImpact::FoliageOnly) return false;

        if (!cachedTerrainCtx_) cachedTerrainCtx_ = std::make_unique<TerrainContext>(terrain);
        cachedTerrainCtx_->terrain = terrain;
        cachedTerrainCtx_->width = terrain->heightmap.width;
        cachedTerrainCtx_->height = terrain->heightmap.height;
        cachedTerrainCtx_->scale_xz = terrain->heightmap.scale_xz;
        cachedTerrainCtx_->scale_y = terrain->heightmap.scale_y;
        NodeSystem::EvaluationContext& ctx = *cachedEvalContext_;
        ctx.setDomainContext(cachedTerrainCtx_.get());
        ctx.clearErrors();
        ctx.setTotalNodes(static_cast<int>(nodeCount()));
        bool evaluatedAny = false;
        for (const auto& graphNode : nodes) {
            auto* foliage = dynamic_cast<FoliageOutputNode*>(graphNode.get());
            if (!foliage || !foliage->dirty || !foliage->publicationEnabled) continue;
            const NodeSystem::NodeGroup* group = foliage->groupId ? getGroup(foliage->groupId) : nullptr;
            if (group && !group->publicationEnabled) continue;

            ctx.beginNode(foliage->id);
            foliage->compute(0, ctx);
            ctx.endNode();
            evaluatedAny = true;
            if (!ctx.hasErrors()) foliage->dirty = false;
        }
        if (ctx.hasErrors()) {
            for (const auto& error : ctx.getErrors()) {
                SCENE_LOG_ERROR("Terrain foliage evaluation failed (Node " +
                                std::to_string(error.nodeId) + "): " + error.message);
            }
        }
        return evaluatedAny;
    }

    std::vector<int> TerrainNodeGraphV2::getLastScatteredFoliageGroupIds() const {
        std::vector<int> result;
        for (const auto& node : nodes) {
            const auto* foliage = dynamic_cast<const FoliageOutputNode*>(node.get());
            if (!foliage) continue;
            for (int groupId : foliage->lastScatteredGroupIds) {
                if (std::find(result.begin(), result.end(), groupId) == result.end()) {
                    result.push_back(groupId);
                }
            }
        }
        return result;
    }

    // Phase C: MAIN THREAD ONLY. Touches scene.world.objects / mesh_triangles,
    // shared with the render/BVH thread.
    //
    // deferBackendSignal: when false (default — used by the synchronous
    // evaluateTerrain() wrapper for project load/deserialize), backend
    // rebuild flags are set exactly as before. When true (used by the async
    // "Evaluate" button path, pollEvaluateAsync()), the in-place-update branch
    // does NOT set the flags itself — the caller decides between a cheap
    // partial refit and the full-rebuild flags based on
    // lastFinalizeWasFullRebuild().
    void TerrainNodeGraphV2::finalizeTerrainMesh(SceneData& scene, TerrainObject* terrain, bool deferBackendSignal) {
        if (!terrain) return;
        RTPERF_SCOPE("terrain.graph.finalize_mesh");
        if (terrain->heightmap.width < 2 || terrain->heightmap.height < 2) return;

        size_t expectedTriCount = static_cast<size_t>(terrain->heightmap.width - 1) *
                                   static_cast<size_t>(terrain->heightmap.height - 1) * 2ull;
        // Important: some intermediate terrain nodes mutate terrain->heightmap dimensions before the
        // final Height Output is pulled. In that case `resized` can be false even though the mesh still
        // has the old triangle topology. Rebuild when triangle count does not match the current height
        // grid, otherwise the terrain collapses into a thin / corrupted strip on first evaluate.
        bool topologyMismatch = !terrain->flatMesh || terrain->flatMesh->num_triangles() != expectedTriCount;
        bool fullRebuild = lastEvaluateResized_.load() || topologyMismatch;
        lastFinalizeWasFullRebuild_.store(fullRebuild);

        if (fullRebuild) {
            TerrainManager::getInstance().resizeSplatMap(terrain);
            TerrainManager::getInstance().rebuildTerrainMesh(scene, terrain);
        } else {
            TerrainManager::getInstance().updateTerrainMesh(terrain, /*signalRebuild=*/!deferBackendSignal);
        }
    }

    // Keep as much of the evaluated graph as the machine can spare. A fixed 512 MB held 128
    // images of a 1K terrain but only 8 of a 4K one, so nearly every edit there ran the whole
    // graph again. Up to a sixteenth of the memory, and only while a third of it stays free:
    // scenes grow after the evaluation, and a paging machine is slower than a recompute.
    static void trimEvaluationCache(NodeSystem::EvaluationContext& cache, uint32_t protectedNodeId) {
        constexpr uint64_t kFloorBytes = 512ull * 1024ull * 1024ull;
        const uint64_t held = cache.approximateImageCacheBytes();
        const uint64_t total = Platform::systemTotalMemoryBytes();
        const uint64_t reserve = total / 3ull;
        const uint64_t reachable = held + Platform::systemAvailableMemoryBytes();
        const uint64_t spare = reachable > reserve ? reachable - reserve : 0ull;
        const uint64_t budget = (std::max)(kFloorBytes, (std::min)(total / 16ull, spare));
        if (held <= budget) return;
        cache.enforceImageCacheBudget(static_cast<size_t>(budget), protectedNodeId);
        SCENE_LOG_INFO("[Terrain Graph] Node cache trimmed from " + std::to_string(held >> 20) +
                       " MB to " + std::to_string(cache.approximateImageCacheBytes() >> 20) +
                       " MB (budget " + std::to_string(budget >> 20) + " MB)");
    }

    void TerrainNodeGraphV2::releaseCacheUnderPressure() {
        if (isEvaluatingAsync() || !cachedEvalContext_) return;
        if (Platform::systemAvailableMemoryBytes() >= Platform::systemTotalMemoryBytes() / 3ull) return;
        trimEvaluationCache(*cachedEvalContext_, previewActive_ ? displayedPreviewNodeId_ : 0u);
    }

    void TerrainNodeGraphV2::evaluateTerrain(TerrainObject* terrain, SceneData& scene) {
        evaluateTerrainAtResolution(terrain, scene, 0, 0);
    }

    bool TerrainNodeGraphV2::evaluateTerrainAtResolution(TerrainObject* terrain, SceneData& scene,
                                                          int targetWidth, int targetHeight) {
        if (!terrain) return false;
        RTPERF_SCOPE("terrain.graph.evaluate");
        if (isEvaluatingAsync()) return false;

        if (previewActive_) {
            restoreCommittedTerrainData(terrain);
            clearCommittedPreviewSnapshot();
        }

        TerrainContext tctx(terrain);
        if (targetWidth >= 2 && targetHeight >= 2) {
            tctx.width = targetWidth;
            tctx.height = targetHeight;
            Frozen::fieldResolutionChanged(*this, targetWidth, targetHeight);
        }
        captureTerrainSceneSun(tctx, scene);
        auto evaluation = std::make_shared<NodeSystem::EvaluationContext>(this);
        evaluation->setDomainContext(&tctx);

        // CRITICAL FIX: Clear cache and mark all nodes dirty before evaluation
        // Without this, intermediate nodes (deformation nodes) may be skipped
        // because their cached values would be reused instead of recomputing
        evaluation->clearCache();
        evaluation->clearErrors();
        markAllDirty();
        evaluation->setTotalNodes(static_cast<int>(nodeCount()));

        // Evaluate secondary outputs first (Splat, Hardness) — matches the
        // original synchronous order. Order doesn't affect correctness since any
        // node shared between chains is memoized in ctx regardless of which
        // chain visits it first; kept for behavioral parity with before.
        bool updated = evaluateTerrainHeightData(terrain, *evaluation);
        if (updated) {
            TerrainManager::getInstance().resizeSplatMap(terrain);
            evaluateTerrainAuxOutputs(terrain, scene, *evaluation);
            finalizeTerrainMesh(scene, terrain);

            // Project-load evaluation is also a valid committed cache baseline.
            // Retaining it prevents the first interactive edit after loading an
            // existing project from degenerating into an avoidable full graph run.
            cachedTerrainCtx_ = std::make_unique<TerrainContext>(terrain);
            captureTerrainSceneSun(*cachedTerrainCtx_, scene);
            evaluation->setDomainContext(cachedTerrainCtx_.get());
            cachedEvalContext_ = std::move(evaluation);
            trimEvaluationCache(*cachedEvalContext_, 0u);
        } else {
            cachedEvalContext_.reset();
            cachedTerrainCtx_.reset();
        }
        return updated;
    }

    void TerrainNodeGraphV2::evaluateTerrainAsync(TerrainObject* terrain, SceneData& scene) {
        if (!terrain) return;
        if (isEvaluating.exchange(true)) {
            // Already running — ignore re-entrant clicks.
            return;
        }
        lastAsyncEvaluationCancelled_ = false;
        lastAsyncEvaluationError_.clear();

        const uint32_t previewDirtyRoot = previewActive_ ? displayedPreviewNodeId_ : 0u;
        if (previewActive_) {
            restoreCommittedTerrainData(terrain);
            clearCommittedPreviewSnapshot();
            // A selected-node preview may have cleared the dirty bit of its
            // temporary terminal. Re-arm that exact downstream chain before
            // committing so stateful erosion side data is published again.
            if (previewDirtyRoot != 0) markDirtyDownstream(previewDirtyRoot);
        }

        activeTerrainCtx_ = std::make_unique<TerrainContext>(terrain);
        captureTerrainSceneSun(*activeTerrainCtx_, scene);
        const bool cacheMatchesTerrain = cachedEvalContext_ && cachedTerrainCtx_ &&
            cachedTerrainCtx_->width == activeTerrainCtx_->width &&
            cachedTerrainCtx_->height == activeTerrainCtx_->height &&
            std::abs(cachedTerrainCtx_->scale_xz - activeTerrainCtx_->scale_xz) < 1.0e-6f &&
            std::abs(cachedTerrainCtx_->scale_y - activeTerrainCtx_->scale_y) < 1.0e-6f &&
            terrainCurveSnapshotsMatch(*cachedTerrainCtx_, *activeTerrainCtx_);
        if (cacheMatchesTerrain) {
            activeEvalContext = std::move(cachedEvalContext_);
        } else {
            activeEvalContext = std::make_shared<NodeSystem::EvaluationContext>(this);
            activeEvalContext->clearCache();
            markAllDirty();
        }
        cachedTerrainCtx_.reset();
        activeEvalContext->setDomainContext(activeTerrainCtx_.get());
        activeEvalContext->clearErrors();
        const int dirtyNodeCount = static_cast<int>(std::count_if(
            nodes.begin(), nodes.end(), [](const auto& node) {
                return node && node->dirty;
            }));
        activeEvalContext->setTotalNodes((std::max)(1, dirtyNodeCount));

        pendingFinalizeTerrain_ = terrain;
        pendingFinalizeScene_ = &scene;
        lastHeightDataUpdated_.store(false);
        pendingEvaluationIsPreview_ = false;
        pendingPreviewNodeId_ = 0;
        // Worker thread only ever touches terrain->heightmap and the node graph's
        // cached PinValues (see evaluateTerrainHeightData's doc comment) — no
        // scene/world/GPU access here.
        std::shared_ptr<NodeSystem::EvaluationContext> ctxForWorker = activeEvalContext;
        evalFuture_ = std::async(std::launch::async, [this, terrain, ctxForWorker]() {
            try {
                lastHeightDataUpdated_.store(evaluateTerrainHeightData(terrain, *ctxForWorker));
                isEvaluating.store(false);
            } catch (...) {
                isEvaluating.store(false);
                throw;
            }
        });
    }

    void TerrainNodeGraphV2::evaluateTerrainPreviewAsync(uint32_t nodeId, TerrainObject* terrain, SceneData& scene) {
        if (!terrain || nodeId == 0) return;
        NodeSystem::NodeBase* targetNode = getNode(nodeId);
        if (displayedPreviewNodeId_ == nodeId && previewActive_ &&
            targetNode && !targetNode->dirty) return;
        if (isEvaluating.exchange(true)) return;

        captureCommittedTerrainForPreview(terrain);
        restoreCommittedTerrainData(terrain);

        activeTerrainCtx_ = std::make_unique<TerrainContext>(terrain);
        captureTerrainSceneSun(*activeTerrainCtx_, scene);
        const bool curveCacheMatches = cachedEvalContext_ && cachedTerrainCtx_ &&
            terrainCurveSnapshotsMatch(*cachedTerrainCtx_, *activeTerrainCtx_);
        if (curveCacheMatches) {
            activeEvalContext = std::move(cachedEvalContext_);
            cachedTerrainCtx_.reset();
        } else {
            activeEvalContext = std::make_shared<NodeSystem::EvaluationContext>(this);
            activeEvalContext->clearCache();
            markAllDirty();
            cachedEvalContext_.reset();
            cachedTerrainCtx_.reset();
        }
        activeEvalContext->setDomainContext(activeTerrainCtx_.get());
        activeEvalContext->clearErrors();
        // Keep cached PinValues: dirty dependencies recompute while unchanged
        // upstream nodes become zero-copy cache hits.
        activeEvalContext->setTotalNodes(static_cast<int>(nodeCount()));

        pendingFinalizeTerrain_ = terrain;
        pendingFinalizeScene_ = &scene;
        lastHeightDataUpdated_.store(false);
        pendingEvaluationIsPreview_ = true;
        pendingPreviewNodeId_ = nodeId;

        std::shared_ptr<NodeSystem::EvaluationContext> ctxForWorker = activeEvalContext;
        evalFuture_ = std::async(std::launch::async, [this, terrain, nodeId, ctxForWorker]() {
            try {
                lastHeightDataUpdated_.store(evaluateTerrainHeightData(terrain, *ctxForWorker, nodeId));
                isEvaluating.store(false);
            } catch (...) {
                ctxForWorker->markNodeFailed(nodeId);
                isEvaluating.store(false);
                throw;
            }
        });
    }

    bool TerrainNodeGraphV2::restoreTerrainPreview(TerrainObject* terrain, SceneData& scene) {
        if (!terrain || !previewActive_ || isEvaluating.load() || evalFuture_.valid()) return false;
        const int previewWidth = terrain->heightmap.width;
        const int previewHeight = terrain->heightmap.height;
        restoreCommittedTerrainData(terrain);
        lastEvaluateResized_.store(previewWidth != terrain->heightmap.width ||
                                   previewHeight != terrain->heightmap.height);
        finalizeTerrainMesh(scene, terrain, /*deferBackendSignal=*/true);
        clearCommittedPreviewSnapshot();
        return true;
    }

    bool TerrainNodeGraphV2::pollEvaluateAsync() {
        if (!evalFuture_.valid()) return false;
        if (evalFuture_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;

        try {
            evalFuture_.get(); // join worker
            lastAsyncEvaluationCancelled_ = activeEvalContext && activeEvalContext->isCancelled();
            if (activeEvalContext && activeEvalContext->hasErrors()) {
                const auto& errors = activeEvalContext->getErrors();
                if (!errors.empty()) lastAsyncEvaluationError_ = errors.front().message;
            }
        } catch (const std::exception& e) {
            lastAsyncEvaluationError_ = e.what();
            SCENE_LOG_ERROR(std::string("Terrain node evaluation failed: ") + e.what());
            pendingFinalizeTerrain_ = nullptr;
            pendingFinalizeScene_ = nullptr;
            pendingEvaluationIsPreview_ = false;
            pendingPreviewNodeId_ = 0;
            lastHeightDataUpdated_.store(false);
            isEvaluating.store(false);
            cachedEvalContext_ = std::move(activeEvalContext);
            cachedTerrainCtx_ = std::move(activeTerrainCtx_);
            return false;
        } catch (...) {
            lastAsyncEvaluationError_ = "unknown terrain node evaluation error";
            SCENE_LOG_ERROR("Terrain node evaluation failed with an unknown exception.");
            pendingFinalizeTerrain_ = nullptr;
            pendingFinalizeScene_ = nullptr;
            pendingEvaluationIsPreview_ = false;
            pendingPreviewNodeId_ = 0;
            lastHeightDataUpdated_.store(false);
            isEvaluating.store(false);
            cachedEvalContext_ = std::move(activeEvalContext);
            cachedTerrainCtx_ = std::move(activeTerrainCtx_);
            return false;
        }

        TerrainObject* terrain = pendingFinalizeTerrain_;
        SceneData* scene = pendingFinalizeScene_;
        pendingFinalizeTerrain_ = nullptr;
        pendingFinalizeScene_ = nullptr;

        const bool heightUpdated = lastHeightDataUpdated_.load();
        const bool wasPreview = pendingEvaluationIsPreview_;
        const uint32_t previewNode = pendingPreviewNodeId_;
        pendingEvaluationIsPreview_ = false;
        pendingPreviewNodeId_ = 0;
        bool auxiliaryTopologyChanged = false;
        if (heightUpdated && terrain && scene && activeEvalContext) {
            // Splat/hardness GPU upload + mesh/BVH rebuild — main thread only.
            if (!wasPreview) {
                TerrainManager::getInstance().resizeSplatMap(terrain);
                auxiliaryTopologyChanged =
                    evaluateTerrainAuxOutputs(terrain, *scene, *activeEvalContext);
            }
            if (terrain->heightmap.width >= 2 && terrain->heightmap.height >= 2) {
                // deferBackendSignal=true: let the toolbar (which has access to the
                // viewport/render backends) choose a cheap partial refit over a
                // full-scene rebuild when topology didn't change — see
                // lastFinalizeWasFullRebuild().
                finalizeTerrainMesh(*scene, terrain, /*deferBackendSignal=*/true);
                if (auxiliaryTopologyChanged) lastFinalizeWasFullRebuild_.store(true);
            }
            if (wasPreview) displayedPreviewNodeId_ = previewNode;
        }

        cachedEvalContext_ = std::move(activeEvalContext);
        cachedTerrainCtx_ = std::move(activeTerrainCtx_);
        if (cachedEvalContext_) {
            trimEvaluationCache(*cachedEvalContext_, wasPreview ? previewNode : 0u);
        }
        return heightUpdated;
    }
    
    
    uint32_t TerrainNodeGraphV2::addCheckedLink(uint32_t startPinId, uint32_t endPinId) {
        const uint32_t linkId = addLink(startPinId, endPinId);
        if (linkId != 0) return linkId;

        // Record enough to name both ends. A setup that quietly skipped a wire
        // used to leave no trace at all - the graph looked complete and the
        // consumer silently fell back to a synthesized value.
        SetupWiringFault fault;
        const NodeSystem::Pin* start = findPin(startPinId);
        const NodeSystem::Pin* end = findPin(endPinId);
        const NodeSystem::NodeBase* startOwner = start ? getPinOwner(startPinId) : nullptr;
        const NodeSystem::NodeBase* endOwner = end ? getPinOwner(endPinId) : nullptr;
        fault.fromNode = startOwner ? startOwner->name : "<missing node>";
        fault.fromPin = start ? start->name : "<missing pin>";
        fault.toNode = endOwner ? endOwner->name : "<missing node>";
        fault.toPin = end ? end->name : "<missing pin>";

        if (!start || !end) {
            fault.reason = "pin no longer exists";
        } else if (start->kind != NodeSystem::PinKind::Output ||
                   end->kind != NodeSystem::PinKind::Input) {
            fault.reason = "not an output-to-input pair";
        } else if (start->imageChannels > 0 && end->imageChannels > 0 &&
                   start->imageChannels != end->imageChannels) {
            fault.reason = "channel count mismatch (" +
                std::to_string(start->imageChannels) + " vs " +
                std::to_string(end->imageChannels) + ")";
        } else if (!end->acceptsImageSemantic(start->imageSemantic)) {
            fault.reason = "image semantic refused by the target pin";
        } else if (wouldCreateCycle(startPinId, endPinId)) {
            fault.reason = "would create a cycle";
        } else {
            fault.reason = "refused by link validation";
        }
        setupWiringFaults_.push_back(std::move(fault));
        return 0;
    }

    void TerrainNodeGraphV2::createDefaultGraph(TerrainObject* terrain) {
        if (previewActive_) restoreCommittedTerrainData(terrain);
        clearCommittedPreviewSnapshot();
        cachedEvalContext_.reset();
        cachedTerrainCtx_.reset();
        clear();
        
        // Create default nodes
        auto* inputNode = addTerrainNode(NodeType::HeightmapInput, 50, 100);
        auto* outputNode = addTerrainNode(NodeType::HeightOutput, 400, 100);
        
        // Connect them
        if (inputNode && outputNode && 
            !inputNode->outputs.empty() && !outputNode->inputs.empty()) {
            addLink(inputNode->outputs[0].id, outputNode->inputs[0].id);
        }
    }

    namespace {
        void ensureTerrainLayerGroup(TerrainNodeGraphV2& graph, const char* name, ImU32 color,
                                     std::initializer_list<NodeSystem::NodeBase*> members) {
            NodeSystem::NodeGroup* group = nullptr;
            for (auto& candidate : graph.groups) {
                if (candidate.name == name) { group = &candidate; break; }
            }
            if (!group) {
                group = graph.getGroup(graph.createGroup(name, ImVec2(0, 0), ImVec2(240, 160)));
            }
            if (!group) return;
            group->color = color;
            group->comment = "Auto-managed terrain layer";
            for (NodeSystem::NodeBase* member : members) {
                if (!member) continue;
                graph.removeNodeFromGroups(member->id);
                graph.addNodeToGroup(member->id, group->id);
            }

            // A named layer can receive members from several presets. Refit against ALL
            // current members so a later River/Snow/Biome setup cannot leave the old hard-
            // coded frame hundreds of pixels away from its nodes.
            float minX = FLT_MAX, minY = FLT_MAX, maxX = -FLT_MAX, maxY = -FLT_MAX;
            for (uint32_t nodeId : group->nodeIds) {
                NodeSystem::NodeBase* node = graph.getNode(nodeId);
                if (!node) continue;
                const float customWidth = node->getCustomWidth();
                const float width = node->uiWidth > 0.0f ? node->uiWidth
                    : (customWidth > 0.0f ? customWidth : 180.0f);
                int inputCount = 0, outputCount = 0;
                for (const auto& pin : node->inputs) if (!pin.hidden) ++inputCount;
                for (const auto& pin : node->outputs) if (!pin.hidden) ++outputCount;
                const float height = node->collapsed ? 34.0f
                    : 54.0f + 22.0f * static_cast<float>(std::max(inputCount, outputCount));
                minX = std::min(minX, node->x); minY = std::min(minY, node->y);
                maxX = std::max(maxX, node->x + width); maxY = std::max(maxY, node->y + height);
            }
            if (minX != FLT_MAX) {
                group->position = ImVec2(minX - 24.0f, minY - 44.0f);
                group->size = ImVec2(maxX - minX + 48.0f, maxY - minY + 68.0f);
            }
        }

        /**
         * @brief Find or build the graph's substrate-hardness source.
         *
         * Hardness was the one semantic channel with no production line. Only
         * the geology setup produced it, and only as far as Surface Composer;
         * erosion resistance, Soil Depth and terrain->hardnessMap never saw
         * it. Everywhere else Surface Composer's Hardness input sat
         * unconnected and fell back to a constant 0.45 - which is worse than
         * an empty channel, because a flat fill reports full coverage and
         * washes a bound material evenly over the whole terrain instead of
         * visibly doing nothing.
         *
         * Lithology is the node that owns this quantity: it turns a height
         * field into rock hardness, permeability and fracture density. Reuse
         * whatever the geology setup already published rather than building a
         * second, disagreeing source.
         *
         * @return the pin carrying hardness in 0-1, or 0 if none could be made.
         */
        /**
         * @brief Route every "how much water is here" consumer through Flow.
         *
         * Setups used to branch on `hasHydraulicFields ? hydraulic.Discharge :
         * flowMask.Channel` at four separate call sites. That is the plurality
         * itself written down: two fields with different units, different
         * ranges and different physics, chosen per pin, so one consumer could
         * be reading measured discharge while its neighbour read a geometric
         * proxy - and nothing in the render says which.
         *
         * Flow is now the authority. Measured discharge goes INTO it, and
         * every consumer reads out of it, so a graph has one answer.
         */
        /**
         * @brief Give the Flow mask a MEASURED discharge instead of letting it
         *        re-derive one from the height.
         *
         * ★★★★ The fallback is the point, and its absence was a silent defect.
         *
         * This used to be reachable from exactly one setup, with the Watershed
         * accumulation pin, and to `return` without a word when that pin was 0.
         * Every graph WITHOUT a river network - the mountain/valley presets,
         * anything an artist assembles by hand - therefore left
         * FlowMask.Discharge empty, and FlowMaskNode then ran its own priority
         * flood over the height it had just finished eroding. That fallback
         * charges a cardinal and a diagonal ladder step the same, so its
         * conditioned surface is a Chebyshev distance field whose level sets
         * are squares: straight, angular, 0/45-degree channels across every
         * flat and filled pit, and flow tips that flatten out as they enter one.
         * The landscape underneath was fine. The mask was answering a question
         * about geometry while the artist read it as a question about water.
         *
         * Nothing reported it, either: apply_preset's wiring_faults lists links
         * the setup ASKED FOR and did not get, and this link was never asked
         * for. wiring_fault_count = 0 was counting its own blind spot.
         *
         * Order of authority, highest first:
         *   1. Whatever the artist wired (authored always wins).
         *   2. Watershed accumulation, when a river network owns the topology.
         *   3. Hydraulic Erosion's Discharge - the solver's own m3/s.
         * Only if none exists does the geometric derivation stand, and in that
         * case FlowMaskNode::lastErosionUnwired says so.
         */
        void wireFlowAuthority(TerrainNodeGraphV2& graph, FlowMaskNode* flowMask,
                               uint32_t measuredFlowPin = 0) {
            if (!flowMask || flowMask->inputs.size() < 2) return;
            if (graph.getInputSource(flowMask->inputs[1].id)) return;   // authored wins

            if (!measuredFlowPin) {
                for (const auto& node : graph.nodes) {
                    auto* hydraulic = dynamic_cast<HydraulicErosionNode*>(node.get());
                    // Output 4 is Discharge. A node built before that pin
                    // existed has four outputs and output 3 is SEDIMENT, not
                    // flow - linking it here would make the authority report
                    // `measured` while measuring the wrong quantity, which is
                    // worse than reporting `unwired`. So the size check is a
                    // correctness guard, not defensive padding.
                    if (hydraulic && hydraulic->outputs.size() >= 5) {
                        measuredFlowPin = hydraulic->outputs[4].id;
                        break;
                    }
                }
            }
            if (measuredFlowPin)
                graph.addCheckedLink(measuredFlowPin, flowMask->inputs[1].id);
        }

        /**
         * @brief Give Thermal Erosion's Talus and Rock Exposure a consumer.
         *
         * Both have been published since the node was written and nothing read
         * them, so the composer synthesized its rock claim from
         * `slope * 0.75 + hardness * ...` while a measured rock-exposure field
         * sat unused two nodes away. That is the cheapest kind of gap: no
         * error, no missing feature in the menu, just a guess standing in for
         * a measurement.
         *
         * No new node is added. A second producer of "where is the rock" is
         * exactly what this graph does not need.
         */
        void wireThermalErosionProducts(TerrainNodeGraphV2& graph,
                                        SurfaceComposerNode* composer) {
            if (!composer) return;
            ThermalErosionNode* thermal = nullptr;
            for (const auto& node : graph.nodes) {
                if ((thermal = dynamic_cast<ThermalErosionNode*>(node.get()))) break;
            }
            if (!thermal || thermal->outputs.size() < 5) return;

            const auto fillEmpty = [&graph](NodeSystem::NodeBase* node, size_t index,
                                            uint32_t sourcePin) {
                if (!node || node->inputs.size() <= index) return;
                if (graph.getInputSource(node->inputs[index].id)) return; // authored wins
                graph.addCheckedLink(sourcePin, node->inputs[index].id);
            };
            fillEmpty(composer, 9, thermal->outputs[4].id);   // Rock Exposure -> Rock / Slope
            fillEmpty(composer, 11, thermal->outputs[3].id);  // Talus -> Talus
        }

        /**
         * @brief Let ice shape the valley cross-section it actually carved.
         *
         * Glacier Flow published an Ice mask that nothing read, so a glaciated
         * valley rendered with the same V-shaped bed as a young stream. The
         * shape is wired to its CAUSE rather than exposed as a V-or-U switch:
         * a dial like that would let the panel claim a glacier the graph does
         * not have, which is the failure this file keeps paying for.
         */
        void wireGlacialCrossSection(TerrainNodeGraphV2& graph) {
            GlacierFlowNode* glacier = nullptr;
            for (const auto& node : graph.nodes) {
                if ((glacier = dynamic_cast<GlacierFlowNode*>(node.get()))) break;
            }
            if (!glacier || glacier->outputs.size() < 2) return;
            for (const auto& node : graph.nodes) {
                auto* carve = dynamic_cast<RiverBedCarveNode*>(node.get());
                if (!carve || carve->inputs.size() < 8) continue;
                if (graph.getInputSource(carve->inputs[7].id)) continue;
                graph.addCheckedLink(glacier->outputs[1].id, carve->inputs[7].id);
            }
        }

        uint32_t ensureHardnessSource(TerrainNodeGraphV2& graph, uint32_t baseHeightPin,
                                      float x, float y) {
            for (const auto& node : graph.nodes) {
                if (auto* structural = dynamic_cast<StructuralHardnessNode*>(node.get())) {
                    if (!structural->outputs.empty()) return structural->outputs[0].id;
                }
            }

            // Strata refines Lithology, so preserve it as the intrinsic
            // substrate when the geology foundation is present. Structural
            // Hardness then adds exposed-rock resistance from the actual
            // slope/convexity instead of replacing authored geology.
            uint32_t substratePin = 0;
            for (const auto& node : graph.nodes) {
                if (auto* strata = dynamic_cast<StrataNode*>(node.get())) {
                    if (strata->outputs.size() > 1) substratePin = strata->outputs[1].id;
                    break;
                }
            }
            LithologyNode* lithology = nullptr;
            if (substratePin == 0) {
                for (const auto& node : graph.nodes) {
                    if ((lithology = dynamic_cast<LithologyNode*>(node.get()))) break;
                }
                if (!lithology) {
                    lithology = dynamic_cast<LithologyNode*>(
                        graph.addTerrainNode(NodeType::Lithology, x, y));
                    if (lithology && !lithology->inputs.empty() && baseHeightPin != 0) {
                        graph.addCheckedLink(baseHeightPin, lithology->inputs[0].id);
                    }
                }
                if (lithology && !lithology->outputs.empty())
                    substratePin = lithology->outputs[0].id;
            }

            auto* structural = dynamic_cast<StructuralHardnessNode*>(
                graph.addTerrainNode(NodeType::StructuralHardness, x + 220.0f, y));
            if (!structural) return substratePin;
            if (baseHeightPin != 0)
                graph.addCheckedLink(baseHeightPin, structural->inputs[0].id);
            if (substratePin != 0)
                graph.addCheckedLink(substratePin, structural->inputs[1].id);
            return structural->outputs[0].id;
        }

        /**
         * @brief Wire one hardness source into every consumer that wants it.
         *
         * Publishing to Hardness Output matters as much as the shading link:
         * terrain->hardnessMap is what erosion resistance and the SatMap soil
         * derivation read, so a hardness that stops at Surface Composer is
         * only a third connected.
         */
        void wireHardnessConsumers(TerrainNodeGraphV2& graph, uint32_t hardnessPin,
                                   float x, float y) {
            if (hardnessPin == 0) return;

            SurfaceComposerNode* composer = nullptr;
            SoilDepthNode* soilDepth = nullptr;
            HydraulicErosionNode* hydraulic = nullptr;
            HardnessOutputNode* hardnessOutput = nullptr;
            for (const auto& node : graph.nodes) {
                if (!composer) composer = dynamic_cast<SurfaceComposerNode*>(node.get());
                if (!soilDepth) soilDepth = dynamic_cast<SoilDepthNode*>(node.get());
                if (!hydraulic) hydraulic = dynamic_cast<HydraulicErosionNode*>(node.get());
                if (!hardnessOutput) hardnessOutput = dynamic_cast<HardnessOutputNode*>(node.get());
            }

            // Never overwrite an authored link; only fill an empty input.
            const auto fillEmpty = [&graph, hardnessPin](NodeSystem::NodeBase* node, size_t index) {
                if (!node || node->inputs.size() <= index) return;
                if (graph.getInputSource(node->inputs[index].id)) return;
                graph.addCheckedLink(hardnessPin, node->inputs[index].id);
            };
            fillEmpty(composer, 4);   // Surface Composer: Hardness -> semantic A
            fillEmpty(soilDepth, 2);  // Soil Depth: hard rock carries less soil
            if (hydraulic && hydraulic->inputs.size() > 2 &&
                !graph.getInputSource(hydraulic->inputs[2].id) &&
                !graph.wouldCreateCycle(hardnessPin, hydraulic->inputs[2].id)) {
                graph.addCheckedLink(hardnessPin, hydraulic->inputs[2].id);
            }

            if (!hardnessOutput) {
                hardnessOutput = dynamic_cast<HardnessOutputNode*>(
                    graph.addTerrainNode(NodeType::HardnessOutput, x, y));
            }
            fillEmpty(hardnessOutput, 0);
        }

        void layoutAutoManagedTerrainLayers(TerrainNodeGraphV2& graph) {
            static constexpr const char* kLayerOrder[] = {
                "01 Analysis", "02 Biome", "03 River", "04 Lakes",
                "05 Foliage", "05 Snow", "06 Outputs"
            };
            auto estimatedNodeSize = [](const NodeSystem::NodeBase& node) {
                int inputs = 0, outputs = 0;
                for (const auto& pin : node.inputs) if (!pin.hidden) ++inputs;
                for (const auto& pin : node.outputs) if (!pin.hidden) ++outputs;
                const float custom = node.getCustomWidth();
                const float width = node.uiWidth > 0.0f ? node.uiWidth
                    : (custom > 0.0f ? custom : 180.0f);
                float height = node.collapsed ? 34.0f
                    : 54.0f + 22.0f * static_cast<float>(std::max(inputs, outputs));
                // Pin count alone badly underestimates property-heavy preset
                // nodes. Reserve their real inspector footprint so generated
                // layers never place the next node inside an expanded panel.
                if (!node.collapsed) {
                    height = std::max(height, 260.0f);
                    if (dynamic_cast<const RiverHydraulicsNode*>(&node)) height = std::max(height, 560.0f);
                    else if (dynamic_cast<const SnowClimateNode*>(&node)) height = std::max(height, 620.0f);
                    else if (dynamic_cast<const SurfaceComposerNode*>(&node)) height = std::max(height, 430.0f);
                    else if (dynamic_cast<const BiomeComposerNode*>(&node)) height = std::max(height, 430.0f);
                    else if (dynamic_cast<const FoliageLayerNode*>(&node)) height = std::max(height, 520.0f);
                }
                return ImVec2(width, height);
            };

            // Easy controllers live outside the expert layers. Place them
            // after the artist-authored chain first; otherwise their fixed
            // preset coordinates can land directly on existing nodes.
            float authoredMaxX = 40.0f;
            float authoredMinY = FLT_MAX;
            for (const auto& node : graph.nodes) {
                if (dynamic_cast<RiverLakeEasyNode*>(node.get())) continue;
                const NodeSystem::NodeGroup* group = node->groupId ? graph.getGroup(node->groupId) : nullptr;
                if (group && group->comment == "Auto-managed terrain layer") continue;
                authoredMaxX = std::max(authoredMaxX, node->x + estimatedNodeSize(*node).x);
                authoredMinY = std::min(authoredMinY, node->y);
            }
            if (authoredMinY == FLT_MAX) authoredMinY = 80.0f;
            float controllerX = authoredMaxX + 90.0f;
            for (const auto& node : graph.nodes) {
                if (!dynamic_cast<RiverLakeEasyNode*>(node.get()) || node->groupId != 0) continue;
                node->x = controllerX;
                node->y = authoredMinY;
                controllerX += estimatedNodeSize(*node).x + 70.0f;
            }

            // Put generated stages after the authored/base chain, never on top of it.
            float stageX = 40.0f;
            float stageY = FLT_MAX;
            for (const auto& node : graph.nodes) {
                const NodeSystem::NodeGroup* group = node->groupId ? graph.getGroup(node->groupId) : nullptr;
                if (group && group->comment == "Auto-managed terrain layer") continue;
                stageX = std::max(stageX, node->x + estimatedNodeSize(*node).x + 120.0f);
                stageY = std::min(stageY, node->y);
            }
            if (stageY == FLT_MAX) stageY = 80.0f;

            constexpr float columnGap = 34.0f;
            constexpr float nodeGap = 28.0f;
            constexpr float layerGap = 90.0f;
            for (const char* layerName : kLayerOrder) {
                NodeSystem::NodeGroup* layer = nullptr;
                for (auto& group : graph.groups) {
                    if (group.name == layerName && group.comment == "Auto-managed terrain layer") {
                        layer = &group;
                        break;
                    }
                }
                if (!layer || layer->nodeIds.empty()) continue;

                float columnY[2] = {stageY + 48.0f, stageY + 48.0f};
                const int columnCount = layer->nodeIds.size() > 2 ? 2 : 1;
                float cellWidth = 180.0f;
                for (uint32_t nodeId : layer->nodeIds) {
                    if (NodeSystem::NodeBase* node = graph.getNode(nodeId)) {
                        cellWidth = std::max(cellWidth, estimatedNodeSize(*node).x);
                    }
                }
                for (uint32_t nodeId : layer->nodeIds) {
                    NodeSystem::NodeBase* node = graph.getNode(nodeId);
                    if (!node) continue;
                    const ImVec2 size = estimatedNodeSize(*node);
                    const int column = columnCount == 1 ? 0 : (columnY[0] <= columnY[1] ? 0 : 1);
                    const float x = stageX + 24.0f + column * (cellWidth + columnGap);
                    node->x = x;
                    node->y = columnY[column];
                    columnY[column] += size.y + nodeGap;
                }

                const float contentWidth = cellWidth * columnCount +
                    (columnCount == 2 ? columnGap : 0.0f);
                const float contentBottom = std::max(columnY[0], columnY[1]) - nodeGap;
                layer->position = ImVec2(stageX, stageY);
                layer->size = ImVec2(std::max(240.0f, contentWidth + 48.0f),
                                     std::max(150.0f, contentBottom - stageY + 24.0f));
                stageX += layer->size.x + layerGap;
            }
        }
    }

    bool TerrainNodeGraphV2::addSnowLayerSetup(float x, float y) {
        setupWiringFaults_.clear();
        HeightOutputNode* heightOutput = nullptr;
        for (const auto& node : nodes) {
            if (auto* output = dynamic_cast<HeightOutputNode*>(node.get())) {
                heightOutput = output;
                break;
            }
        }
        if (!heightOutput || heightOutput->inputs.empty()) return false;

        const uint32_t heightInputPin = heightOutput->inputs[0].id;
        uint32_t heightSourcePin = 0;
        for (const auto& link : links) {
            if (link.endPinId == heightInputPin) {
                heightSourcePin = link.startPinId;
                break;
            }
        }
        if (heightSourcePin == 0) return false;

        const auto sourcePinForInput = [&](uint32_t inputPin) -> uint32_t {
            for (const auto& link : links) {
                if (link.endPinId == inputPin) return link.startPinId;
            }
            return 0;
        };
        RiverLakeEasyNode* riverEasy = nullptr;
        for (const auto& node : nodes) {
            if ((riverEasy = dynamic_cast<RiverLakeEasyNode*>(node.get()))) break;
        }

        SnowClimateNode* snow = dynamic_cast<SnowClimateNode*>(getPinOwner(heightSourcePin));
        RiverBedCarveNode* terminalCarve = dynamic_cast<RiverBedCarveNode*>(getPinOwner(heightSourcePin));
        uint32_t baseHeightPin = heightSourcePin;
        if (snow && !snow->outputs.empty() && snow->outputs[0].id == heightSourcePin) {
            // Setup already has a snow geometry terminal. Recover its immutable
            // base-height branch and only repair the material-side wiring.
            baseHeightPin = 0;
            if (!snow->inputs.empty()) {
                for (const auto& link : links) {
                    if (link.endPinId == snow->inputs[0].id) {
                        baseHeightPin = link.startPinId;
                        break;
                    }
                }
            }
            if (baseHeightPin == 0) return false;

            // Migrate the legacy order ground -> river -> snow -> output into
            // ground -> snow -> river -> output. Snowmelt can then feed the
            // upstream hydrology controller without closing a DAG cycle.
            if (auto* upstreamCarve = dynamic_cast<RiverBedCarveNode*>(getPinOwner(baseHeightPin))) {
                if (!upstreamCarve->inputs.empty() && upstreamCarve->outputs.size() >= 1) {
                    const uint32_t groundPin = sourcePinForInput(upstreamCarve->inputs[0].id);
                    if (groundPin == 0) return false;
                    addLink(groundPin, snow->inputs[0].id);
                    addLink(snow->outputs[0].id, upstreamCarve->inputs[0].id);
                    addLink(upstreamCarve->outputs[0].id, heightInputPin);
                    baseHeightPin = groundPin;
                    terminalCarve = upstreamCarve;
                }
            }
        } else if (terminalCarve && !terminalCarve->inputs.empty()) {
            // River already owns Height Output. Insert snow before the carve so
            // visible snow is cut by the channel while its Meltwater output
            // remains upstream of every hydrology consumer.
            const uint32_t carveInputPin = sourcePinForInput(terminalCarve->inputs[0].id);
            if (carveInputPin == 0) return false;
            snow = dynamic_cast<SnowClimateNode*>(getPinOwner(carveInputPin));
            if (snow && !snow->outputs.empty() && snow->outputs[0].id == carveInputPin) {
                baseHeightPin = sourcePinForInput(snow->inputs[0].id);
                if (baseHeightPin == 0) return false;
            } else {
                baseHeightPin = carveInputPin;
                snow = dynamic_cast<SnowClimateNode*>(addTerrainNode(NodeType::SnowClimate, x, y));
                if (!snow || snow->inputs.empty() || snow->outputs.size() < 4) return false;
                addLink(baseHeightPin, snow->inputs[0].id);
                addLink(snow->outputs[0].id, terminalCarve->inputs[0].id);
            }
        } else {
            snow = dynamic_cast<SnowClimateNode*>(addTerrainNode(NodeType::SnowClimate, x, y));
            if (!snow || snow->inputs.empty() || snow->outputs.size() < 4) return false;
            addLink(baseHeightPin, snow->inputs[0].id);
            addLink(snow->outputs[0].id, heightInputPin);
        }

        if (riverEasy && riverEasy->inputs.size() >= 2 && snow && snow->outputs.size() >= 4) {
            const uint32_t existingWaterSource = sourcePinForInput(riverEasy->inputs[1].id);
            if (existingWaterSource == 0 ||
                dynamic_cast<SnowClimateNode*>(getPinOwner(existingWaterSource))) {
                addLink(snow->outputs[3].id, riverEasy->inputs[1].id);
            }
        }

        SurfaceComposerNode* composer = nullptr;
        SplatOutputNode* splatOutput = nullptr;
        TerrainAnalysisNode* analysis = nullptr;
        FlowMaskNode* flowMask = nullptr;
        SoilDepthNode* soilDepth = nullptr;
        HydraulicErosionNode* hydraulic = nullptr;
        for (const auto& node : nodes) {
            if (!splatOutput) splatOutput = dynamic_cast<SplatOutputNode*>(node.get());
            if (!analysis) analysis = dynamic_cast<TerrainAnalysisNode*>(node.get());
            if (!flowMask) flowMask = dynamic_cast<FlowMaskNode*>(node.get());
            if (!soilDepth) soilDepth = dynamic_cast<SoilDepthNode*>(node.get());
        }
        {
            std::vector<NodeSystem::NodeBase*> stack;
            std::unordered_set<uint32_t> visited;
            if (auto* owner = getPinOwner(baseHeightPin)) stack.push_back(owner);
            while (!stack.empty() && !hydraulic) {
                auto* current = stack.back(); stack.pop_back();
                if (!current || !visited.insert(current->id).second) continue;
                if ((hydraulic = dynamic_cast<HydraulicErosionNode*>(current))) break;
                for (const auto& input : current->inputs)
                    if (uint32_t source = sourcePinForInput(input.id))
                        if (auto* upstream = getPinOwner(source)) stack.push_back(upstream);
            }
        }
        // Prefer the composer that already owns the active splat branch.
        if (splatOutput && !splatOutput->inputs.empty()) {
            for (const auto& link : links) {
                if (link.endPinId != splatOutput->inputs[0].id) continue;
                composer = dynamic_cast<SurfaceComposerNode*>(getPinOwner(link.startPinId));
                if (composer) break;
            }
        }
        if (!composer) {
            for (const auto& node : nodes) {
                if ((composer = dynamic_cast<SurfaceComposerNode*>(node.get()))) break;
            }
        }
        if (!composer) {
            composer = dynamic_cast<SurfaceComposerNode*>(
                addTerrainNode(NodeType::SurfaceComposer, x + 300.0f, y + 220.0f));
        }
        if (!splatOutput) {
            splatOutput = dynamic_cast<SplatOutputNode*>(
                addTerrainNode(NodeType::SplatOutput, x + 560.0f, y + 220.0f));
        }
        if (!analysis) analysis = dynamic_cast<TerrainAnalysisNode*>(
            addTerrainNode(NodeType::TerrainAnalysis, x - 300.0f, y + 200.0f));
        if (!flowMask) flowMask = dynamic_cast<FlowMaskNode*>(
            addTerrainNode(NodeType::FlowMask, x - 300.0f, y + 500.0f));
        if (!soilDepth) soilDepth = dynamic_cast<SoilDepthNode*>(
            addTerrainNode(NodeType::SoilDepth, x - 40.0f, y + 500.0f));
        if (!composer || !splatOutput || composer->inputs.size() < 10 || composer->outputs.size() < 3 ||
            splatOutput->inputs.size() < 2 || !analysis || analysis->inputs.empty() || analysis->outputs.size() < 5 ||
            !flowMask || flowMask->inputs.empty() || flowMask->outputs.empty() ||
            !soilDepth || soilDepth->inputs.size() < 2 || soilDepth->outputs.empty()) return false;

        // Composer always sees the pre-snow surface. Explicit grass/rock/flow
        // links are separate inputs and remain untouched by these calls.
        addCheckedLink(baseHeightPin, composer->inputs[0].id);
        addCheckedLink(baseHeightPin, analysis->inputs[0].id);
        addCheckedLink(baseHeightPin, flowMask->inputs[0].id);
        // Height alone leaves the mask re-deriving drainage from the surface
        // the erosion sim just carved. Hand it the solver's measured
        // discharge when one exists - see wireFlowAuthority.
        wireFlowAuthority(*this, flowMask);
        addCheckedLink(baseHeightPin, soilDepth->inputs[0].id);
        const bool hasHydraulicFields = hydraulic && hydraulic->outputs.size() >= 3;
        // Deposition BUILDS soil, so it may only come from a real erosion
        // sim. The old fallback handed flow accumulation to this pin, making
        // river channels the thickest soil on the terrain - backwards, since
        // channels are scoured.
        //
        // Accumulation is still wanted, on its own pin: Soil Depth splits it
        // into deposition where the grade slackens and scour where it does
        // not. Leaving that unwired cost the map its beds and hollows and left
        // banded bedrock hardness as the loudest signal, which reads as
        // contour rings.
        // Authored wins: an upstream landform setup may already feed this pin
        // from Hydraulic's Sediment, which is acyclic where Flow's channel mask is
        // not. See addRiverNetworkSetup for the measured case.
        if (soilDepth->inputs.size() > 3 && !getInputSource(soilDepth->inputs[3].id)) {
            addCheckedLink(flowMask->outputs[0].id, soilDepth->inputs[3].id);
        }
        if (hasHydraulicFields) {
            addCheckedLink(hydraulic->outputs[2].id, soilDepth->inputs[1].id);
        }
        addCheckedLink(soilDepth->outputs[0].id, composer->inputs[1].id);
        // Flow is the authority: measured discharge goes INTO it above, so the
        // composer reads one field whichever source produced it. The old
        // ternary here let neighbouring pins read different water.
        addCheckedLink(flowMask->outputs[0].id, composer->inputs[2].id);
        // Wetness keeps the analysis field; discharge already drives Flow, and
        // handing the same output to both pins left them unable to disagree.
        addCheckedLink(analysis->outputs[4].id, composer->inputs[3].id);
        addCheckedLink(snow->outputs[1].id, composer->inputs[5].id);
        addCheckedLink(snow->outputs[2].id, composer->inputs[6].id);
        addCheckedLink(snow->outputs[3].id, composer->inputs[7].id);
        if (composer->inputs.size() > 10) {
            addCheckedLink(analysis->outputs[0].id, composer->inputs[10].id);
        }
        // Same substrate-hardness chain as the biome setup; without it the
        // composer's Hardness falls back to a flat 0.45.
        uint32_t hardnessBasePin = baseHeightPin;
        if (hydraulic && !hydraulic->inputs.empty()) {
            const uint32_t preErosionPin = sourcePinForInput(hydraulic->inputs[0].id);
            if (preErosionPin != 0) hardnessBasePin = preErosionPin;
        }
        wireHardnessConsumers(*this,
            ensureHardnessSource(*this, hardnessBasePin, x - 300.0f, y + 760.0f),
            x - 40.0f, y + 760.0f);
        // Thermal Erosion's Rock Exposure and Talus had no consumer at all.
        wireThermalErosionProducts(*this, composer);
        wireGlacialCrossSection(*this);
        addCheckedLink(composer->outputs[1].id, splatOutput->inputs[0].id);
        addCheckedLink(composer->outputs[2].id, splatOutput->inputs[1].id);
        ensureTerrainLayerGroup(*this, "01 Analysis", IM_COL32(70, 105, 135, 90),
                                {analysis, flowMask, soilDepth});
        ensureTerrainLayerGroup(*this, "05 Snow", IM_COL32(100, 165, 205, 90), {snow});
        ensureTerrainLayerGroup(*this, "06 Outputs", IM_COL32(105, 90, 130, 90),
                                {heightOutput, composer, splatOutput});
        layoutAutoManagedTerrainLayers(*this);
        markAllDirty();
        return true;
    }

    bool TerrainNodeGraphV2::addBiomeFieldsSetup(BiomeClimatePreset biomePreset, float x, float y) {
        setupWiringFaults_.clear();
        HeightOutputNode* heightOutput = nullptr;
        for (const auto& node : nodes) {
            if (auto* output = dynamic_cast<HeightOutputNode*>(node.get())) {
                heightOutput = output;
                break;
            }
        }
        if (!heightOutput || heightOutput->inputs.empty()) return false;

        auto sourcePinForInput = [&](uint32_t inputPin) -> uint32_t {
            for (const auto& link : links) {
                if (link.endPinId == inputPin) return link.startPinId;
            }
            return 0;
        };

        uint32_t baseHeightPin = sourcePinForInput(heightOutput->inputs[0].id);
        if (baseHeightPin == 0) return false;

        // Biomes describe the underlying landform. If snow owns the terminal
        // geometry branch, classify from its pre-snow height input instead.
        if (auto* snow = dynamic_cast<SnowClimateNode*>(getPinOwner(baseHeightPin))) {
            if (!snow->outputs.empty() && snow->outputs[0].id == baseHeightPin && !snow->inputs.empty()) {
                const uint32_t preSnowHeightPin = sourcePinForInput(snow->inputs[0].id);
                if (preSnowHeightPin != 0) baseHeightPin = preSnowHeightPin;
            }
        }

        BiomeComposerNode* biome = nullptr;
        TerrainFieldsOutputNode* fields = nullptr;
        for (const auto& node : nodes) {
            if (!biome) biome = dynamic_cast<BiomeComposerNode*>(node.get());
            if (!fields) fields = dynamic_cast<TerrainFieldsOutputNode*>(node.get());
        }

        TerrainAnalysisNode* analysis = nullptr;
        ExposureMaskNode* exposure = nullptr;
        FlowMaskNode* flowMask = nullptr;
        SoilDepthNode* soilDepth = nullptr;
        SurfaceComposerNode* surfaceComposer = nullptr;
        SplatOutputNode* splatOutput = nullptr;
        HydraulicErosionNode* hydraulic = nullptr;
        for (const auto& node : nodes) {
            if (!flowMask) flowMask = dynamic_cast<FlowMaskNode*>(node.get());
            if (!soilDepth) soilDepth = dynamic_cast<SoilDepthNode*>(node.get());
            if (!surfaceComposer) surfaceComposer = dynamic_cast<SurfaceComposerNode*>(node.get());
            if (!splatOutput) splatOutput = dynamic_cast<SplatOutputNode*>(node.get());
        }
        {
            std::vector<NodeSystem::NodeBase*> stack;
            std::unordered_set<uint32_t> visited;
            if (auto* owner = getPinOwner(baseHeightPin)) stack.push_back(owner);
            while (!stack.empty() && !hydraulic) {
                auto* current = stack.back(); stack.pop_back();
                if (!current || !visited.insert(current->id).second) continue;
                if ((hydraulic = dynamic_cast<HydraulicErosionNode*>(current))) break;
                for (const auto& input : current->inputs)
                    if (uint32_t source = sourcePinForInput(input.id))
                        if (auto* upstream = getPinOwner(source)) stack.push_back(upstream);
            }
        }
        if (biome && biome->inputs.size() >= 5) {
            analysis = dynamic_cast<TerrainAnalysisNode*>(getPinOwner(sourcePinForInput(biome->inputs[1].id)));
            exposure = dynamic_cast<ExposureMaskNode*>(getPinOwner(sourcePinForInput(biome->inputs[4].id)));
        }
        if (!analysis && fields && !fields->inputs.empty()) {
            analysis = dynamic_cast<TerrainAnalysisNode*>(getPinOwner(sourcePinForInput(fields->inputs[0].id)));
        }

        if (!analysis) analysis = dynamic_cast<TerrainAnalysisNode*>(
            addTerrainNode(NodeType::TerrainAnalysis, x, y));
        if (!exposure) exposure = dynamic_cast<ExposureMaskNode*>(
            addTerrainNode(NodeType::ExposureMask, x, y + 330.0f));
        if (!biome) biome = dynamic_cast<BiomeComposerNode*>(
            addTerrainNode(NodeType::BiomeComposer, x + 290.0f, y + 80.0f));
        if (!fields) fields = dynamic_cast<TerrainFieldsOutputNode*>(
            addTerrainNode(NodeType::TerrainFieldsOutput, x + 590.0f, y + 80.0f));
        if (!flowMask) flowMask = dynamic_cast<FlowMaskNode*>(
            addTerrainNode(NodeType::FlowMask, x, y + 500.0f));
        if (!soilDepth) soilDepth = dynamic_cast<SoilDepthNode*>(
            addTerrainNode(NodeType::SoilDepth, x + 270.0f, y + 500.0f));
        if (!surfaceComposer) surfaceComposer = dynamic_cast<SurfaceComposerNode*>(
            addTerrainNode(NodeType::SurfaceComposer, x + 590.0f, y + 430.0f));
        if (!splatOutput) splatOutput = dynamic_cast<SplatOutputNode*>(
            addTerrainNode(NodeType::SplatOutput, x + 850.0f, y + 430.0f));

        if (!analysis || !exposure || !biome || !fields ||
            analysis->inputs.empty() || analysis->outputs.size() < 5 ||
            exposure->inputs.empty() || exposure->outputs.empty() ||
            biome->inputs.size() < 5 || biome->outputs.size() < 4 ||
            fields->inputs.size() < 9 || !flowMask || flowMask->inputs.empty() || flowMask->outputs.empty() ||
            !soilDepth || soilDepth->inputs.size() < 2 || soilDepth->outputs.empty() ||
            !surfaceComposer || surfaceComposer->inputs.size() < 10 || surfaceComposer->outputs.size() < 3 ||
            !splatOutput || splatOutput->inputs.size() < 2) {
            return false;
        }

        biome->applyPreset(biomePreset);
        addCheckedLink(baseHeightPin, analysis->inputs[0].id);
        addCheckedLink(baseHeightPin, exposure->inputs[0].id);
        addCheckedLink(baseHeightPin, biome->inputs[0].id);
        addCheckedLink(analysis->outputs[0].id, biome->inputs[1].id); // slope
        addCheckedLink(analysis->outputs[3].id, biome->inputs[2].id); // valley
        const bool hasHydraulicFields = hydraulic && hydraulic->outputs.size() >= 3;
        // Biome wetness reads the authority's discharge, which is the measured
        // field when there is one and the derived drainage area otherwise -
        // one pin, one meaning, instead of a per-branch coin flip.
        addCheckedLink(flowMask->outputs.size() > 1 ? flowMask->outputs[1].id
                                                    : analysis->outputs[4].id,
                       biome->inputs[3].id);
        addCheckedLink(exposure->outputs[0].id, biome->inputs[4].id);
        addCheckedLink(baseHeightPin, flowMask->inputs[0].id);
        // Height alone leaves the mask re-deriving drainage from the surface
        // the erosion sim just carved. Hand it the solver's measured
        // discharge when one exists - see wireFlowAuthority.
        wireFlowAuthority(*this, flowMask);
        addCheckedLink(baseHeightPin, soilDepth->inputs[0].id);
        // Deposition BUILDS soil, so it may only come from a real erosion
        // sim. The old fallback handed flow accumulation to this pin, making
        // river channels the thickest soil on the terrain - backwards, since
        // channels are scoured.
        //
        // Accumulation is still wanted, on its own pin: Soil Depth splits it
        // into deposition where the grade slackens and scour where it does
        // not. Leaving that unwired cost the map its beds and hollows and left
        // banded bedrock hardness as the loudest signal, which reads as
        // contour rings.
        // Authored wins: an upstream landform setup may already feed this pin
        // from Hydraulic's Sediment, which is acyclic where Flow's channel mask is
        // not. See addRiverNetworkSetup for the measured case.
        if (soilDepth->inputs.size() > 3 && !getInputSource(soilDepth->inputs[3].id)) {
            addCheckedLink(flowMask->outputs[0].id, soilDepth->inputs[3].id);
        }
        if (hasHydraulicFields) {
            addCheckedLink(hydraulic->outputs[2].id, soilDepth->inputs[1].id);
        }
        addCheckedLink(baseHeightPin, surfaceComposer->inputs[0].id);
        addCheckedLink(soilDepth->outputs[0].id, surfaceComposer->inputs[1].id);
        // Flow is the authority; measured discharge is wired into it, not
        // around it.
        addCheckedLink(flowMask->outputs[0].id, surfaceComposer->inputs[2].id);
        // Wetness stays on the analysis field. Both pins used to receive the
        // same discharge output, so the composer was handed one field for two
        // roles and its Flow and Wetness terms could never disagree.
        addCheckedLink(analysis->outputs[4].id, surfaceComposer->inputs[3].id);
        addCheckedLink(biome->outputs[1].id, surfaceComposer->inputs[8].id);
        addCheckedLink(biome->outputs[2].id, surfaceComposer->inputs[9].id);
        // Feed the shared analysis slope so the composer classifies steepness
        // exactly as every other consumer of that solve does.
        if (surfaceComposer->inputs.size() > 10) {
            addCheckedLink(analysis->outputs[0].id, surfaceComposer->inputs[10].id);
        }
        // Substrate hardness drives semantic A, soil capacity and erosion
        // resistance. Left unwired, Surface Composer falls back to a constant
        // 0.45, which is a flat fill: it reports full coverage while carrying
        // no information, so a bound Hardness material washes the whole
        // terrain evenly instead of visibly doing nothing.
        uint32_t hardnessBasePin = baseHeightPin;
        if (hydraulic && !hydraulic->inputs.empty()) {
            const uint32_t preErosionPin = sourcePinForInput(hydraulic->inputs[0].id);
            if (preErosionPin != 0) hardnessBasePin = preErosionPin;
        }
        wireHardnessConsumers(*this,
            ensureHardnessSource(*this, hardnessBasePin, x, y + 660.0f),
            x + 270.0f, y + 660.0f);
        wireThermalErosionProducts(*this, surfaceComposer);
        wireGlacialCrossSection(*this);

        addCheckedLink(surfaceComposer->outputs[1].id, splatOutput->inputs[0].id);
        addCheckedLink(surfaceComposer->outputs[2].id, splatOutput->inputs[1].id);

        for (int i = 0; i < 5; ++i) {
            addCheckedLink(analysis->outputs[static_cast<size_t>(i)].id,
                           fields->inputs[static_cast<size_t>(i)].id);
        }
        for (int i = 0; i < 4; ++i) {
            addCheckedLink(biome->outputs[static_cast<size_t>(i)].id,
                           fields->inputs[static_cast<size_t>(i + 5)].id);
        }
        if (hasHydraulicFields && fields->inputs.size() >= 32) {
            for (int i = 0; i < 2; ++i)
                addCheckedLink(hydraulic->outputs[static_cast<size_t>(i + 1)].id,
                               fields->inputs[static_cast<size_t>(i + 30)].id);
        }
        ensureTerrainLayerGroup(*this, "01 Analysis", IM_COL32(70, 105, 135, 90),
                                {analysis, exposure, flowMask, soilDepth});
        ensureTerrainLayerGroup(*this, "02 Biome", IM_COL32(65, 135, 80, 90),
                                {biome});
        ensureTerrainLayerGroup(*this, "06 Outputs", IM_COL32(105, 90, 130, 90),
                                {heightOutput, fields, surfaceComposer, splatOutput});
        layoutAutoManagedTerrainLayers(*this);
        markAllDirty();
        return true;
    }

    bool TerrainNodeGraphV2::addBiomeFoliageSetup(float x, float y) {
        setupWiringFaults_.clear();
        bool hasBiomeComposer = false;
        bool hasFieldOutput = false;
        for (const auto& node : nodes) {
            hasBiomeComposer |= dynamic_cast<BiomeComposerNode*>(node.get()) != nullptr;
            hasFieldOutput |= dynamic_cast<TerrainFieldsOutputNode*>(node.get()) != nullptr;
        }
        if ((!hasBiomeComposer || !hasFieldOutput) &&
            !addBiomeFieldsSetup(BiomeClimatePreset::TemperateMixed, x - 600.0f, y)) {
            return false;
        }

        BiomeComposerNode* activeBiomeComposer = nullptr;
        for (const auto& node : nodes) {
            if (auto* composer = dynamic_cast<BiomeComposerNode*>(node.get())) {
                activeBiomeComposer = composer;
                break;
            }
        }

        FoliageSetNode* foliageSet = nullptr;
        FoliageOutputNode* foliageOutput = nullptr;
        std::array<FoliageLayerNode*, 4> foliageLayers = {};
        const std::array<const char*, 4> fields = {
            "biome.forest", "biome.grass", "biome.rock", "biome.alpine"
        };
        const std::array<const char*, 4> labels = {
            "Forest", "Grass", "Rock", "Alpine"
        };

        for (const auto& node : nodes) {
            if (!foliageSet) foliageSet = dynamic_cast<FoliageSetNode*>(node.get());
            if (!foliageOutput) foliageOutput = dynamic_cast<FoliageOutputNode*>(node.get());
            if (auto* layer = dynamic_cast<FoliageLayerNode*>(node.get())) {
                for (size_t i = 0; i < fields.size(); ++i) {
                    if (!foliageLayers[i] && layer->densityField == fields[i]) {
                        foliageLayers[i] = layer;
                    }
                }
            }
        }

        auto findExistingGroup = [](const std::array<const char*, 4>& tokens)
            -> std::pair<int, std::string> {
            for (const auto& group : InstanceManager::getInstance().getGroups()) {
                if (group.transient) continue;
                std::string lower = group.name;
                std::transform(lower.begin(), lower.end(), lower.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                for (const char* token : tokens) {
                    if (token[0] != '\0' && lower.find(token) != std::string::npos) {
                        return {group.id, group.name};
                    }
                }
            }
            return {-1, {}};
        };
        const std::array<std::array<const char*, 4>, 4> groupTokens = {{
            {{"forest", "tree", "agac", "orman"}},
            {{"grass", "meadow", "cim", "ot"}},
            {{"rock", "stone", "kaya", "tas"}},
            {{"alpine", "snow", "dag", "mountain"}}
        }};

        for (size_t i = 0; i < foliageLayers.size(); ++i) {
            if (!foliageLayers[i]) {
                foliageLayers[i] = dynamic_cast<FoliageLayerNode*>(
                    addTerrainNode(NodeType::FoliageLayer,
                                   x, y + static_cast<float>(i) * 265.0f));
            }
            if (!foliageLayers[i]) return false;
            foliageLayers[i]->name = std::string(labels[i]) + " Foliage";
            if (activeBiomeComposer && foliageLayers[i]->assetBiome == "Auto") {
                foliageLayers[i]->assetBiome = BiomeComposerNode::getPresetName(activeBiomeComposer->preset);
            }
            if (foliageLayers[i]->instanceGroupId < 0 &&
                foliageLayers[i]->instanceGroupName.empty()) {
                const auto match = findExistingGroup(groupTokens[i]);
                if (const InstanceGroup* group = InstanceManager::getInstance().getGroup(match.first)) {
                    captureFoliageGroupSettings(*foliageLayers[i], *group, /*adoptSourceMode=*/true);
                } else {
                    foliageLayers[i]->instanceGroupId = match.first;
                    foliageLayers[i]->instanceGroupName = match.second;
                    foliageLayers[i]->useAssetLibrary = true;
                }
            }
            foliageLayers[i]->densityField = fields[i];
            if (foliageLayers[i]->exclusionField.empty()) {
                foliageLayers[i]->exclusionField = "infrastructure.foliage_exclusion";
            }
        }
        if (!foliageSet) foliageSet = dynamic_cast<FoliageSetNode*>(
            addTerrainNode(NodeType::FoliageSet, x + 330.0f, y + 260.0f));
        if (!foliageOutput) foliageOutput = dynamic_cast<FoliageOutputNode*>(
            addTerrainNode(NodeType::FoliageOutput, x + 620.0f, y + 260.0f));
        if (!foliageSet || !foliageOutput || foliageSet->inputs.size() < foliageLayers.size() ||
            foliageSet->outputs.empty() || foliageOutput->inputs.empty()) return false;

        for (size_t i = 0; i < foliageLayers.size(); ++i) {
            addCheckedLink(foliageLayers[i]->outputs[0].id, foliageSet->inputs[i].id);
        }
        addCheckedLink(foliageSet->outputs[0].id, foliageOutput->inputs[0].id);
        ensureTerrainLayerGroup(*this, "05 Foliage", IM_COL32(55, 125, 70, 90),
                                {foliageLayers[0], foliageLayers[1], foliageLayers[2],
                                 foliageLayers[3], foliageSet});
        ensureTerrainLayerGroup(*this, "06 Outputs", IM_COL32(105, 90, 130, 90),
                                {foliageOutput});
        layoutAutoManagedTerrainLayers(*this);
        markAllDirty();
        return true;
    }

    bool TerrainNodeGraphV2::addGeologyFoundationSetup(float x, float y) {
        setupWiringFaults_.clear();
        bool migratedLegacyPlate = false;
        HeightOutputNode* heightOutput = nullptr;
        PlateTectonicsNode* plates = nullptr;
        FoldNode* fold = nullptr;
        LithologyNode* lithology = nullptr;
        StrataNode* strata = nullptr;
        TerrainFieldsOutputNode* fields = nullptr;
        SurfaceComposerNode* composer = nullptr;
        SplatOutputNode* splatOutput = nullptr;
        for (const auto& node : nodes) {
            if (!heightOutput) heightOutput = dynamic_cast<HeightOutputNode*>(node.get());
            if (!plates) plates = dynamic_cast<PlateTectonicsNode*>(node.get());
            if (!fold) fold = dynamic_cast<FoldNode*>(node.get());
            if (!lithology) lithology = dynamic_cast<LithologyNode*>(node.get());
            if (!strata) strata = dynamic_cast<StrataNode*>(node.get());
            if (!fields) fields = dynamic_cast<TerrainFieldsOutputNode*>(node.get());
            if (!composer) composer = dynamic_cast<SurfaceComposerNode*>(node.get());
            if (!splatOutput) splatOutput = dynamic_cast<SplatOutputNode*>(node.get());
        }
        if (!heightOutput || heightOutput->inputs.empty()) return false;
        const auto sourcePinForInput = [&](uint32_t inputPin) -> uint32_t {
            for (const auto& link : links)
                if (link.endPinId == inputPin) return link.startPinId;
            return 0;
        };
        uint32_t baseHeightPin = sourcePinForInput(heightOutput->inputs[0].id);
        if (baseHeightPin == 0) return false;

        // Re-running the setup repairs the authored branch instead of stacking
        // another geology solve on its own previous result. Older setup graphs
        // placed a Voronoi Plate node before Fold; recover its original source
        // while migrating that node out of the automatic geometry path.
        if (strata && !strata->outputs.empty() && strata->outputs[0].id == baseHeightPin && fold) {
            uint32_t existingBase = sourcePinForInput(fold->inputs[0].id);
            if (plates && !plates->outputs.empty() && existingBase == plates->outputs[0].id) {
                existingBase = sourcePinForInput(plates->inputs[0].id);
                migratedLegacyPlate = true;
            }
            if (existingBase != 0) baseHeightPin = existingBase;
        }
        if (!fold) fold = dynamic_cast<FoldNode*>(addTerrainNode(NodeType::Fold, x + 240.0f, y));
        if (!lithology) lithology = dynamic_cast<LithologyNode*>(
            addTerrainNode(NodeType::Lithology, x + 480.0f, y));
        if (!strata) strata = dynamic_cast<StrataNode*>(addTerrainNode(NodeType::Strata, x + 720.0f, y));
        if (!fields) fields = dynamic_cast<TerrainFieldsOutputNode*>(
            addTerrainNode(NodeType::TerrainFieldsOutput, x + 980.0f, y + 250.0f));
        if (!composer) composer = dynamic_cast<SurfaceComposerNode*>(
            addTerrainNode(NodeType::SurfaceComposer, x + 980.0f, y));
        if (!splatOutput) splatOutput = dynamic_cast<SplatOutputNode*>(
            addTerrainNode(NodeType::SplatOutput, x + 1220.0f, y));
        if (!fold || !lithology || !strata || !fields || !composer || !splatOutput ||
            fold->inputs.size() < 2 || fold->outputs.size() < 3 ||
            lithology->inputs.size() < 2 || lithology->outputs.size() < 4 ||
            strata->inputs.size() < 3 || strata->outputs.size() < 4 ||
            fields->inputs.size() < 38 || composer->inputs.size() < 5 || composer->outputs.size() < 3 ||
            splatOutput->inputs.size() < 2) return false;

        addCheckedLink(baseHeightPin, fold->inputs[0].id);
        // The automatic foundation is a continuous heightfield workflow. Do not
        // gate Fold by the legacy Voronoi plate cells: their discrete ownership
        // boundaries produced raised polygon blocks and erosion-hostile walls.
        removeLinkToInput(fold->inputs[1].id);
        addCheckedLink(fold->outputs[0].id, lithology->inputs[0].id);
        addCheckedLink(fold->outputs[1].id, lithology->inputs[1].id);
        addCheckedLink(fold->outputs[0].id, strata->inputs[0].id);
        addCheckedLink(lithology->outputs[0].id, strata->inputs[1].id);
        addCheckedLink(strata->outputs[0].id, heightOutput->inputs[0].id);

        // LookDev consumes the final geological surface and resistance. Existing
        // soil/flow/snow/biome authored inputs remain untouched.
        addCheckedLink(strata->outputs[0].id, composer->inputs[0].id);
        addCheckedLink(strata->outputs[1].id, composer->inputs[4].id);
        // Geology already produces the best hardness in the graph, but it
        // used to stop at the composer. Erosion resistance and the SatMap
        // soil derivation read terrain->hardnessMap, which nothing published.
        wireHardnessConsumers(*this, strata->outputs[1].id, x + 720.0f, y + 320.0f);
        addCheckedLink(composer->outputs[1].id, splatOutput->inputs[0].id);
        addCheckedLink(composer->outputs[2].id, splatOutput->inputs[1].id);

        // Stable shared geology contract: downstream erosion, biome and export
        // nodes can consume these fields without knowing this setup's topology.
        addCheckedLink(strata->outputs[1].id, fields->inputs[34].id);
        addCheckedLink(strata->outputs[2].id, fields->inputs[35].id);
        addCheckedLink(strata->outputs[3].id, fields->inputs[36].id);
        addCheckedLink(lithology->outputs[1].id, fields->inputs[37].id);

        if (migratedLegacyPlate && plates) removeNodeFromGroups(plates->id);
        ensureTerrainLayerGroup(*this, "02 Geology", IM_COL32(150, 95, 65, 90),
                                {fold, lithology, strata});
        ensureTerrainLayerGroup(*this, "06 Outputs", IM_COL32(105, 90, 130, 90),
                                {heightOutput, fields, composer, splatOutput});
        layoutAutoManagedTerrainLayers(*this);
        markAllDirty();
        return true;
    }

    bool TerrainNodeGraphV2::addRiverNetworkSetup(float x, float y) {
        setupWiringFaults_.clear();
        // The guide watershed is a separate instance dedicated to Fluvial
        // Erosion's Flow Guide; it must stay on the un-eroded base height to
        // remain acyclic. It is identified by name across setup re-runs.
        static constexpr const char* kGuideWatershedName = "Watershed (Erosion Guide)";
        HeightOutputNode* heightOutput = nullptr;
        WatershedAnalysisNode* watershed = nullptr;
        WatershedAnalysisNode* guideWatershed = nullptr;
        RiverLakeEasyNode* easy = nullptr;
        LakeBasinNode* lakeBasin = nullptr;
        LakeSurfaceOutputNode* lakeSurfaceOutput = nullptr;
        RiverNetworkNode* network = nullptr;
        RiverHydraulicsNode* hydraulics = nullptr;
        RiverSplineOutputNode* splineOutput = nullptr;
        RiverBedCarveNode* carve = nullptr;
        TerrainFieldsOutputNode* fields = nullptr;
        TerrainAnalysisNode* terrainAnalysis = nullptr;
        FlowMaskNode* flowMask = nullptr;
        SoilDepthNode* soilDepth = nullptr;
        SurfaceComposerNode* surfaceComposer = nullptr;
        SplatOutputNode* splatOutput = nullptr;
        HydraulicErosionNode* hydraulic = nullptr;
        for (const auto& node : nodes) {
            if (!heightOutput) heightOutput = dynamic_cast<HeightOutputNode*>(node.get());
            if (!easy) easy = dynamic_cast<RiverLakeEasyNode*>(node.get());
            if (auto* candidateWatershed = dynamic_cast<WatershedAnalysisNode*>(node.get())) {
                if (candidateWatershed->name == kGuideWatershedName) {
                    if (!guideWatershed) guideWatershed = candidateWatershed;
                } else if (!watershed) {
                    watershed = candidateWatershed;
                }
            }
            if (!lakeBasin) lakeBasin = dynamic_cast<LakeBasinNode*>(node.get());
            if (!lakeSurfaceOutput) lakeSurfaceOutput = dynamic_cast<LakeSurfaceOutputNode*>(node.get());
            if (!network) network = dynamic_cast<RiverNetworkNode*>(node.get());
            if (!hydraulics) hydraulics = dynamic_cast<RiverHydraulicsNode*>(node.get());
            if (!splineOutput) splineOutput = dynamic_cast<RiverSplineOutputNode*>(node.get());
            if (!carve) carve = dynamic_cast<RiverBedCarveNode*>(node.get());
            if (!fields) fields = dynamic_cast<TerrainFieldsOutputNode*>(node.get());
            if (!terrainAnalysis) terrainAnalysis = dynamic_cast<TerrainAnalysisNode*>(node.get());
            if (!flowMask) flowMask = dynamic_cast<FlowMaskNode*>(node.get());
            if (!soilDepth) soilDepth = dynamic_cast<SoilDepthNode*>(node.get());
            if (!surfaceComposer) surfaceComposer = dynamic_cast<SurfaceComposerNode*>(node.get());
            if (!splatOutput) splatOutput = dynamic_cast<SplatOutputNode*>(node.get());
        }
        if (!heightOutput || heightOutput->inputs.empty()) return false;

        uint32_t authoredHeightPin = 0;
        for (const auto& link : links) {
            if (link.endPinId == heightOutput->inputs[0].id) {
                authoredHeightPin = link.startPinId;
                break;
            }
        }
        if (authoredHeightPin == 0) return false;

        const auto riverSourcePinForInput = [&](uint32_t inputPin) -> uint32_t {
            for (const auto& link : links) {
                if (link.endPinId == inputPin) return link.startPinId;
            }
            return 0;
        };

        // Re-running the setup repairs/reuses the existing branch instead of
        // feeding its carved result back into watershed analysis.
        if (auto* existingCarve = dynamic_cast<RiverBedCarveNode*>(getPinOwner(authoredHeightPin))) {
            carve = existingCarve;
            if (!carve->inputs.empty()) {
                for (const auto& link : links) {
                    if (link.endPinId == carve->inputs[0].id) {
                        authoredHeightPin = link.startPinId;
                        break;
                    }
                }
            }
        }

        // Canonical snow/hydrology order:
        // ground -> Snow, ground + Meltwater -> hydrology, Snow surface +
        // hydrology fields -> River Bed Carve. This is acyclic and independent
        // of which preset the artist added first.
        SnowClimateNode* hydrologySnow = dynamic_cast<SnowClimateNode*>(getPinOwner(authoredHeightPin));
        uint32_t hydrologyGroundPin = authoredHeightPin;
        if (hydrologySnow && !hydrologySnow->inputs.empty() && hydrologySnow->outputs.size() >= 4 &&
            hydrologySnow->outputs[0].id == authoredHeightPin) {
            uint32_t snowInputPin = riverSourcePinForInput(hydrologySnow->inputs[0].id);
            if (auto* upstreamCarve = dynamic_cast<RiverBedCarveNode*>(getPinOwner(snowInputPin))) {
                if (!upstreamCarve->inputs.empty() && !upstreamCarve->outputs.empty()) {
                    const uint32_t groundPin = riverSourcePinForInput(upstreamCarve->inputs[0].id);
                    if (groundPin == 0) return false;
                    addCheckedLink(groundPin, hydrologySnow->inputs[0].id);
                    addCheckedLink(hydrologySnow->outputs[0].id, upstreamCarve->inputs[0].id);
                    addCheckedLink(upstreamCarve->outputs[0].id, heightOutput->inputs[0].id);
                    carve = upstreamCarve;
                    snowInputPin = groundPin;
                }
            }
            if (snowInputPin != 0) hydrologyGroundPin = snowInputPin;
        }

        // ...and peel Surface Relief off the same way, for the same reason.
        //
        // Surface Relief adds sub-cell rock, soil and rill geometry, and the
        // landform setup already states the rule: it READS the drainage fields
        // and must not feed back into the drainage solve, because geometry
        // below one cell cannot change where a macro river goes. But the
        // hydrology branch was reading its OUTPUT as the ground surface, which
        // put Relief upstream of Watershed while Relief also consumes Flow --
        // and Flow is what Watershed is supposed to feed. Two positions in the
        // DAG for one node, so the authoritative link came back
        // "would create a cycle" and Flow silently kept a derived field.
        //
        // Reading the macro surface instead is also the more physical answer:
        // the drainage network belongs to the landform, not to the rill
        // texture painted on top of it. The trunk stays
        // Erosion -> hydrology -> Flow -> Relief -> Snow -> Carve -> Height Output.
        //
        // Only the HYDROLOGY tap moves. Surface classification (slope,
        // wetness, concavity) still reads the detailed surface, because that
        // is the surface being shaded; moving it too would quietly restyle
        // every splat and biome mask, which is a different change than the one
        // being made here. Where there is no Surface Relief the two pins are
        // the same pin and nothing changes at all.
        const uint32_t surfaceDetailPin = hydrologyGroundPin;
        for (int peeled = 0; peeled < 4; ++peeled) {
            auto* relief = dynamic_cast<SurfaceReliefNode*>(getPinOwner(hydrologyGroundPin));
            if (!relief || relief->inputs.empty()) break;
            const uint32_t reliefGround = riverSourcePinForInput(relief->inputs[0].id);
            if (reliefGround == 0) break;
            hydrologyGroundPin = reliefGround;
        }

        {
            std::vector<NodeSystem::NodeBase*> stack;
            std::unordered_set<uint32_t> visited;
            if (auto* owner = getPinOwner(hydrologyGroundPin)) stack.push_back(owner);
            while (!stack.empty() && !hydraulic) {
                auto* current = stack.back(); stack.pop_back();
                if (!current || !visited.insert(current->id).second) continue;
                if ((hydraulic = dynamic_cast<HydraulicErosionNode*>(current))) break;
                for (const auto& input : current->inputs)
                    if (uint32_t source = riverSourcePinForInput(input.id))
                        if (auto* upstream = getPinOwner(source)) stack.push_back(upstream);
            }
        }

        // If the authored branch already contains Fluvial Erosion, solve the
        // watershed from its un-eroded input and feed that accumulation back as
        // a guide. This ordering is acyclic:
        // base height -> watershed -> fluvial -> river-bed carve -> Height Output.
        FluvialErosionNode* guidedFluvial = nullptr;
        std::vector<NodeSystem::NodeBase*> searchStack;
        std::unordered_set<uint32_t> visitedNodes;
        if (auto* owner = getPinOwner(hydrologyGroundPin)) searchStack.push_back(owner);
        while (!searchStack.empty() && !guidedFluvial) {
            NodeSystem::NodeBase* current = searchStack.back();
            searchStack.pop_back();
            if (!current || !visitedNodes.insert(current->id).second) continue;
            if (auto* fluvial = dynamic_cast<FluvialErosionNode*>(current)) {
                guidedFluvial = fluvial;
                break;
            }
            for (const auto& input : current->inputs) {
                for (const auto& link : links) {
                    if (link.endPinId == input.id) {
                        if (auto* upstream = getPinOwner(link.startPinId)) searchStack.push_back(upstream);
                    }
                }
            }
        }

        uint32_t hydrologyHeightPin = hydrologyGroundPin;
        if (guidedFluvial && !guidedFluvial->inputs.empty()) {
            for (const auto& link : links) {
                if (link.endPinId == guidedFluvial->inputs[0].id) {
                    hydrologyHeightPin = link.startPinId;
                    break;
                }
            }
        }

        if (!watershed) watershed = dynamic_cast<WatershedAnalysisNode*>(
            addTerrainNode(NodeType::WatershedAnalysis, x, y));
        if (!easy) easy = dynamic_cast<RiverLakeEasyNode*>(
            addTerrainNode(NodeType::RiverLakeEasy, x - 310.0f, y - 80.0f));
        if (!lakeBasin) lakeBasin = dynamic_cast<LakeBasinNode*>(
            addTerrainNode(NodeType::LakeBasin, x + 280.0f, y + 390.0f));
        if (!lakeSurfaceOutput) lakeSurfaceOutput = dynamic_cast<LakeSurfaceOutputNode*>(
            addTerrainNode(NodeType::LakeSurfaceOutput, x + 580.0f, y + 420.0f));
        if (!network) network = dynamic_cast<RiverNetworkNode*>(
            addTerrainNode(NodeType::RiverNetwork, x + 280.0f, y + 80.0f));
        if (!hydraulics) hydraulics = dynamic_cast<RiverHydraulicsNode*>(
            addTerrainNode(NodeType::RiverHydraulics, x + 560.0f, y + 210.0f));
        if (!splineOutput) splineOutput = dynamic_cast<RiverSplineOutputNode*>(
            addTerrainNode(NodeType::RiverSplineOutput, x + 570.0f, y + 50.0f));
        if (!carve) carve = dynamic_cast<RiverBedCarveNode*>(
            addTerrainNode(NodeType::RiverBedCarve, x + 560.0f, y - 180.0f));
        if (!fields) fields = dynamic_cast<TerrainFieldsOutputNode*>(
            addTerrainNode(NodeType::TerrainFieldsOutput, x + 850.0f, y + 270.0f));
        if (!terrainAnalysis) terrainAnalysis = dynamic_cast<TerrainAnalysisNode*>(
            addTerrainNode(NodeType::TerrainAnalysis, x - 310.0f, y + 180.0f));
        if (!flowMask) flowMask = dynamic_cast<FlowMaskNode*>(
            addTerrainNode(NodeType::FlowMask, x - 310.0f, y + 470.0f));
        if (!soilDepth) soilDepth = dynamic_cast<SoilDepthNode*>(
            addTerrainNode(NodeType::SoilDepth, x - 40.0f, y + 470.0f));
        if (!surfaceComposer) surfaceComposer = dynamic_cast<SurfaceComposerNode*>(
            addTerrainNode(NodeType::SurfaceComposer, x + 850.0f, y + 500.0f));
        if (!splatOutput) splatOutput = dynamic_cast<SplatOutputNode*>(
            addTerrainNode(NodeType::SplatOutput, x + 1120.0f, y + 500.0f));
        if (!easy || !watershed || !lakeBasin || !lakeSurfaceOutput || !network || !hydraulics || !splineOutput || !carve ||
            easy->inputs.size() < 2 || easy->outputs.size() < 2 ||
            watershed->inputs.size() < 3 || watershed->outputs.size() < 6 ||
            lakeBasin->inputs.size() < 4 || lakeBasin->outputs.size() < 6 ||
            lakeSurfaceOutput->inputs.size() < 4 ||
            network->inputs.size() < 4 || network->outputs.size() < 3 ||
            hydraulics->inputs.size() < 7 || hydraulics->outputs.size() < 7 ||
            splineOutput->inputs.size() < 13 || carve->inputs.size() < 7 || carve->outputs.size() < 2 ||
            !fields || fields->inputs.size() < 30 || !terrainAnalysis ||
            terrainAnalysis->inputs.empty() || terrainAnalysis->outputs.size() < 5 ||
            !flowMask || flowMask->inputs.empty() || flowMask->outputs.empty() ||
            !soilDepth || soilDepth->inputs.size() < 2 || soilDepth->outputs.empty() ||
            !surfaceComposer || surfaceComposer->inputs.size() < 10 || surfaceComposer->outputs.size() < 3 ||
            !splatOutput || splatOutput->inputs.size() < 2) return false;

        // Hydrology must analyze the terrain the rivers will actually inhabit.
        // The MAIN watershed and every downstream hydrology consumer read the
        // eroded ground surface before transient snow geometry. Fluvial's Flow
        // Guide instead comes from a dedicated GUIDE
        // watershed on the un-eroded base — the only wiring that is acyclic.
        // Previously the main watershed also ran pre-erosion, so the extracted
        // channels disagreed with the fluvially carved beds (flow-vs-carve
        // mismatch), and connecting erosion output to it was refused as a cycle.
        if (guidedFluvial && guidedFluvial->inputs.size() >= 4) {
            if (!guideWatershed) guideWatershed = dynamic_cast<WatershedAnalysisNode*>(
                addTerrainNode(NodeType::WatershedAnalysis, x - 310.0f, y - 140.0f));
            if (guideWatershed && !guideWatershed->inputs.empty() &&
                guideWatershed->outputs.size() >= 2) {
                guideWatershed->name = kGuideWatershedName;
                // Break the legacy main-watershed -> fluvial guide link first,
                // otherwise linking eroded height into the main watershed below
                // would be refused as a cycle.
                removeLinkToInput(guidedFluvial->inputs[3].id);
                addCheckedLink(hydrologyHeightPin, guideWatershed->inputs[0].id);
                addCheckedLink(guideWatershed->outputs[1].id, guidedFluvial->inputs[3].id);
            }
        }
        // The easy controller is deliberately a data pass-through. Keeping it
        // upstream makes preset edits invalidate the complete detailed branch
        // without duplicating any hydrology implementation.
        addCheckedLink(hydrologyGroundPin, easy->inputs[0].id);
        if (hydrologySnow && hydrologySnow->outputs.size() >= 4) {
            const uint32_t existingWaterSource = riverSourcePinForInput(easy->inputs[1].id);
            if (existingWaterSource == 0 ||
                dynamic_cast<SnowClimateNode*>(getPinOwner(existingWaterSource))) {
                addCheckedLink(hydrologySnow->outputs[3].id, easy->inputs[1].id);
            }
            if (hydrologySnow->outputs.size() >= 6) {
                addCheckedLink(hydrologySnow->outputs[5].id, watershed->inputs[2].id);
            }
        }
        addCheckedLink(easy->outputs[0].id, watershed->inputs[0].id);
        addCheckedLink(easy->outputs[1].id, watershed->inputs[1].id);
        addCheckedLink(easy->outputs[0].id, lakeBasin->inputs[0].id);
        addCheckedLink(watershed->outputs[0].id, lakeBasin->inputs[1].id);
        addCheckedLink(watershed->outputs[2].id, lakeBasin->inputs[2].id);
        addCheckedLink(watershed->outputs[5].id, lakeBasin->inputs[3].id);
        addCheckedLink(lakeBasin->outputs[0].id, lakeSurfaceOutput->inputs[0].id);
        addCheckedLink(lakeBasin->outputs[1].id, lakeSurfaceOutput->inputs[1].id);
        addCheckedLink(lakeBasin->outputs[2].id, lakeSurfaceOutput->inputs[2].id);
        addCheckedLink(lakeBasin->outputs[5].id, lakeSurfaceOutput->inputs[3].id);
        // Watershed owns drainage topology. Hydraulic Erosion only publishes
        // landform change and sediment transport, so area and direction can
        // never come from a second, disagreeing solver.
        const uint32_t riverAccumulationPin = watershed->outputs[1].id;
        const uint32_t riverDirectionPin = watershed->outputs[2].id;
        const uint32_t riverCatchmentPin = watershed->outputs[4].id;
        addCheckedLink(riverAccumulationPin, network->inputs[0].id);
        addCheckedLink(riverDirectionPin, network->inputs[1].id);
        addCheckedLink(riverCatchmentPin, network->inputs[2].id);
        addCheckedLink(lakeBasin->outputs[0].id, network->inputs[3].id);
        if (network->inputs.size() > 4 && lakeBasin->outputs.size() > 4)
            addCheckedLink(lakeBasin->outputs[4].id, network->inputs[4].id);
        const bool hasHydraulicFields = hydraulic && hydraulic->outputs.size() >= 3;
        addCheckedLink(surfaceDetailPin, terrainAnalysis->inputs[0].id);
        if (terrainAnalysis->inputs.size() >= 2) {
            // River watershed stays authoritative for the river SYSTEM - the
            // named rivers and their basins. Terrain Analysis.Flow is a 0-1
            // wetness classifier, so it consumes Flow.Channel; feeding the
            // physical Discharge sibling here is both a unit mismatch and an
            // immediate saturation of almost every real river cell.
            wireFlowAuthority(*this, flowMask, riverAccumulationPin);
            addCheckedLink(!flowMask->outputs.empty() ? flowMask->outputs[0].id
                                                      : watershed->outputs[1].id,
                    terrainAnalysis->inputs[1].id);
        }
        addCheckedLink(hydrologyGroundPin, flowMask->inputs[0].id);
        addCheckedLink(hydrologyGroundPin, soilDepth->inputs[0].id);
        // See addBiomeFieldsSetup: deposition comes only from an erosion sim,
        // while accumulation feeds the transport/scour split on its own pin.
        //
        // Authored wins, the same rule wireFlowAuthority uses one screen up.
        // The landform setup already feeds this pin from Hydraulic's Sediment --
        // sediment transport, 0..1, and acyclic because Hydraulic sits above
        // the whole hydrology branch. Soil Depth is upstream of hydrology here
        // (Soil -> Surface Relief -> Snow -> meltwater -> Watershed), so
        // repointing it at Flow's channel mask cannot succeed: measured, the
        // setup answered `Flow.Channel -> Soil Depth.Flow: would create a
        // cycle`. Filling the pin only when it is EMPTY keeps the graph honest
        // in both shapes instead of reporting a fault on a correctly wired one.
        if (soilDepth->inputs.size() > 3 && !getInputSource(soilDepth->inputs[3].id)) {
            addCheckedLink(flowMask->outputs[0].id, soilDepth->inputs[3].id);
        }
        if (hasHydraulicFields) {
            addCheckedLink(hydraulic->outputs[2].id, soilDepth->inputs[1].id);
        }
        // Material output follows the final carved/snow-aware surface. The
        // river-bed mask is the authoritative Flow layer, so river splats are
        // present even without a Hydraulic Erosion node. Existing Snow/Ice/
        // Meltwater connections (inputs 5..7) are deliberately preserved.
        addCheckedLink(carve->outputs[0].id, surfaceComposer->inputs[0].id);
        addCheckedLink(soilDepth->outputs[0].id, surfaceComposer->inputs[1].id);
        addCheckedLink(carve->outputs[1].id, surfaceComposer->inputs[2].id);
        // Wetness keeps the analysis field. The river bed mask already owns
        // Flow, so routing discharge here as well gave the composer one field
        // for two roles.
        addCheckedLink(terrainAnalysis->outputs[4].id, surfaceComposer->inputs[3].id);
        if (hydrologySnow && hydrologySnow->outputs.size() >= 4) {
            addCheckedLink(hydrologySnow->outputs[1].id, surfaceComposer->inputs[5].id);
            addCheckedLink(hydrologySnow->outputs[2].id, surfaceComposer->inputs[6].id);
            addCheckedLink(hydrologySnow->outputs[3].id, surfaceComposer->inputs[7].id);
        }
        if (surfaceComposer->inputs.size() > 10) {
            addCheckedLink(terrainAnalysis->outputs[0].id, surfaceComposer->inputs[10].id);
        }
        // Hydrology carves bedrock, so hardness matters here twice: it gates
        // erosion resistance and it drives semantic A.
        uint32_t hardnessBasePin = hydrologyGroundPin;
        if (hydraulic && !hydraulic->inputs.empty()) {
            const uint32_t preErosionPin = riverSourcePinForInput(hydraulic->inputs[0].id);
            if (preErosionPin != 0) hardnessBasePin = preErosionPin;
        }
        wireHardnessConsumers(*this,
            ensureHardnessSource(*this, hardnessBasePin, x, y + 900.0f),
            x + 270.0f, y + 900.0f);
        wireThermalErosionProducts(*this, surfaceComposer);
        wireGlacialCrossSection(*this);
        addCheckedLink(surfaceComposer->outputs[1].id, splatOutput->inputs[0].id);
        addCheckedLink(surfaceComposer->outputs[2].id, splatOutput->inputs[1].id);
        addCheckedLink(watershed->outputs[0].id, splineOutput->inputs[0].id);
        addCheckedLink(riverAccumulationPin, splineOutput->inputs[1].id);
        addCheckedLink(riverDirectionPin, splineOutput->inputs[2].id);
        addCheckedLink(network->outputs[0].id, splineOutput->inputs[3].id);
        addCheckedLink(lakeBasin->outputs[0].id, splineOutput->inputs[4].id);
        addCheckedLink(lakeBasin->outputs[2].id, splineOutput->inputs[5].id);
        addCheckedLink(authoredHeightPin, carve->inputs[0].id);
        addCheckedLink(network->outputs[0].id, carve->inputs[1].id);
        // Commit the breach cut to the terrain. Without this link the drainage
        // solve routes through a sill that is still standing in the rendered
        // mesh, and the extracted spline climbs the ridge it thinks it removed.
        if (carve->inputs.size() > 8 && watershed->outputs.size() > 6)
            addCheckedLink(watershed->outputs[6].id, carve->inputs[8].id);
        addCheckedLink(carve->outputs[0].id, heightOutput->inputs[0].id);
        addCheckedLink(easy->outputs[0].id, hydraulics->inputs[0].id);
        addCheckedLink(riverCatchmentPin, hydraulics->inputs[1].id);
        addCheckedLink(riverDirectionPin, hydraulics->inputs[2].id);
        addCheckedLink(network->outputs[0].id, hydraulics->inputs[3].id);
        addCheckedLink(lakeBasin->outputs[0].id, hydraulics->inputs[4].id);
        addCheckedLink(lakeBasin->outputs[2].id, hydraulics->inputs[5].id);
        addCheckedLink(hydrologyHeightPin, hydraulics->inputs[6].id);
        addCheckedLink(hydraulics->outputs[1].id, carve->inputs[2].id);
        addCheckedLink(hydraulics->outputs[2].id, carve->inputs[3].id);
        addCheckedLink(hydrologyHeightPin, carve->inputs[4].id);
        addCheckedLink(hydraulics->outputs[4].id, carve->inputs[5].id);
        addCheckedLink(lakeBasin->outputs[0].id, carve->inputs[6].id);
        addCheckedLink(hydraulics->outputs[1].id, splineOutput->inputs[6].id);
        addCheckedLink(hydraulics->outputs[2].id, splineOutput->inputs[7].id);
        addCheckedLink(hydraulics->outputs[3].id, splineOutput->inputs[8].id);
        addCheckedLink(hydraulics->outputs[0].id, splineOutput->inputs[9].id);
        addCheckedLink(hydraulics->outputs[5].id, splineOutput->inputs[10].id);
        addCheckedLink(hydraulics->outputs[6].id, splineOutput->inputs[11].id);
        addCheckedLink(hydraulics->outputs[4].id, splineOutput->inputs[12].id);
        // Persistent hydrology contract for wetness/material/foliage today and
        // the low-cost water/foam system that will consume these fields next.
        addCheckedLink(watershed->outputs[1].id, fields->inputs[9].id);
        addCheckedLink(watershed->outputs[2].id, fields->inputs[10].id);
        addCheckedLink(watershed->outputs[3].id, fields->inputs[11].id);
        addCheckedLink(network->outputs[0].id, fields->inputs[12].id);
        addCheckedLink(network->outputs[1].id, fields->inputs[13].id);
        addCheckedLink(network->outputs[2].id, fields->inputs[14].id);
        addCheckedLink(carve->outputs[1].id, fields->inputs[15].id);
        for (int i = 0; i < 6; ++i) {
            addCheckedLink(lakeBasin->outputs[static_cast<size_t>(i)].id,
                    fields->inputs[static_cast<size_t>(16 + i)].id);
        }
        addCheckedLink(watershed->outputs[4].id, fields->inputs[22].id);
        for (int i = 0; i < 7; ++i) {
            addCheckedLink(hydraulics->outputs[static_cast<size_t>(i)].id,
                    fields->inputs[static_cast<size_t>(23 + i)].id);
        }
        if (hasHydraulicFields && fields->inputs.size() >= 32) {
            for (int i = 0; i < 2; ++i)
                addCheckedLink(hydraulic->outputs[static_cast<size_t>(i + 1)].id,
                        fields->inputs[static_cast<size_t>(i + 30)].id);
        }

        easy->watershedNodeId = watershed->id;
        easy->lakeBasinNodeId = lakeBasin->id;
        easy->lakeOutputNodeId = lakeSurfaceOutput->id;
        easy->networkNodeId = network->id;
        easy->hydraulicsNodeId = hydraulics->id;
        easy->carveNodeId = carve->id;
        easy->splineOutputNodeId = splineOutput->id;

        ensureTerrainLayerGroup(*this, "01 Analysis", IM_COL32(70, 105, 135, 90),
                                {terrainAnalysis, flowMask, soilDepth});
        ensureTerrainLayerGroup(*this, "03 River", IM_COL32(32, 105, 175, 90),
                                {watershed, network, hydraulics, carve, splineOutput});
        ensureTerrainLayerGroup(*this, "04 Lakes", IM_COL32(25, 135, 185, 90),
                                {lakeBasin, lakeSurfaceOutput});
        ensureTerrainLayerGroup(*this, "06 Outputs", IM_COL32(105, 90, 130, 90),
                                {heightOutput, fields, surfaceComposer, splatOutput});
        // The controller stays visible while expert nodes start folded away.
        // Expanding either layer exposes every original detailed control.
        for (auto& group : groups) {
            if (group.name == "03 River" || group.name == "04 Lakes") group.collapsed = true;
        }
        layoutAutoManagedTerrainLayers(*this);
        markAllDirty();
        return true;
    }

    bool TerrainNodeGraphV2::removeRiverNetworkSetup(TerrainObject* terrain, SceneData& scene) {
        RiverLakeEasyNode* easy = nullptr;
        for (const auto& node : nodes) {
            if ((easy = dynamic_cast<RiverLakeEasyNode*>(node.get()))) break;
        }
        if (!easy) return false;

        auto* carve = dynamic_cast<RiverBedCarveNode*>(getNode(easy->carveNodeId));
        auto* splineOutput = dynamic_cast<RiverSplineOutputNode*>(getNode(easy->splineOutputNodeId));
        auto* lakeBasin = dynamic_cast<LakeBasinNode*>(getNode(easy->lakeBasinNodeId));
        auto* lakeOutput = dynamic_cast<LakeSurfaceOutputNode*>(getNode(easy->lakeOutputNodeId));
        const auto sourcePinForInput = [&](uint32_t inputPin) -> uint32_t {
            for (const auto& link : links)
                if (link.endPinId == inputPin) return link.startPinId;
            return 0;
        };

        // Restore every consumer currently owned by RiverBedCarve to its
        // pre-carve height source. This covers Height Output and a terminal Snow
        // arrangement without assuming one fixed setup ordering.
        if (carve && !carve->inputs.empty() && !carve->outputs.empty()) {
            const uint32_t originalHeightPin = sourcePinForInput(carve->inputs[0].id);
            if (originalHeightPin != 0) {
                std::vector<uint32_t> consumers;
                for (const auto& link : links)
                    if (link.startPinId == carve->outputs[0].id) consumers.push_back(link.endPinId);
                for (uint32_t inputPin : consumers) addLink(originalHeightPin, inputPin);
            }
        }

        // Remove scene-side objects before deleting the authoring sinks; after
        // node deletion there would be no owner left to perform this cleanup.
        bool sceneObjectsRemoved = false;
        if (splineOutput) {
            splineOutput->pendingPaths.clear();
            sceneObjectsRemoved |= splineOutput->applyGeneratedRivers(scene, terrain);
        }
        if (terrain && lakeBasin) {
            terrain->waterBodies.erase(
                std::remove_if(terrain->waterBodies.begin(), terrain->waterBodies.end(),
                    [&](const WaterBodyData& body) {
                        return body.sourceNodeId == static_cast<int>(lakeBasin->id);
                    }),
                terrain->waterBodies.end());
        }
        if (lakeOutput && terrain) {
            lakeOutput->pendingFields = {};
            sceneObjectsRemoved |= lakeOutput->applyGeneratedLakes(scene, terrain);
        }
        if (sceneObjectsRemoved) {
            using ::g_bvh_rebuild_pending; // block-scope extern would name the enclosing namespace on conforming compilers
            using ::g_optix_rebuild_pending; // block-scope extern would name the enclosing namespace on conforming compilers
            g_bvh_rebuild_pending = true;
            g_optix_rebuild_pending = true;
        }

        std::unordered_set<uint32_t> ownedIds = {
            easy->id, easy->watershedNodeId, easy->lakeBasinNodeId,
            easy->lakeOutputNodeId, easy->networkNodeId, easy->hydraulicsNodeId,
            easy->carveNodeId, easy->splineOutputNodeId
        };
        // The guide watershed is setup-private but intentionally not exposed by
        // the compact controller's serialized IDs.
        for (const auto& node : nodes) {
            if (node && node->name == "Watershed (Erosion Guide)") ownedIds.insert(node->id);
        }
        ownedIds.erase(0);
        for (uint32_t nodeId : ownedIds) removeNode(nodeId);

        // Delete only empty auto-managed River/Lake frames. Shared Analysis and
        // Outputs groups are deliberately retained for Snow/Biome/Geology.
        std::vector<uint32_t> emptyGroups;
        for (const auto& group : groups) {
            if ((group.name == "03 River" || group.name == "04 Lakes") && group.nodeIds.empty())
                emptyGroups.push_back(group.id);
        }
        for (uint32_t groupId : emptyGroups) deleteGroup(groupId);
        layoutAutoManagedTerrainLayers(*this);
        markAllDirty();
        return true;
    }

    bool TerrainNodeGraphV2::removeSnowLayerSetup() {
        SnowClimateNode* snow = nullptr;
        for (const auto& node : nodes) {
            if ((snow = dynamic_cast<SnowClimateNode*>(node.get()))) break;
        }
        if (!snow || snow->inputs.empty() || snow->outputs.empty()) return false;
        uint32_t baseHeightPin = 0;
        for (const auto& link : links)
            if (link.endPinId == snow->inputs[0].id) { baseHeightPin = link.startPinId; break; }
        if (baseHeightPin == 0) return false;

        std::vector<uint32_t> heightConsumers;
        for (const auto& link : links)
            if (link.startPinId == snow->outputs[0].id) heightConsumers.push_back(link.endPinId);
        for (uint32_t inputPin : heightConsumers) addLink(baseHeightPin, inputPin);
        removeNode(snow->id);
        std::vector<uint32_t> emptyGroups;
        for (const auto& group : groups)
            if (group.name == "05 Snow" && group.nodeIds.empty()) emptyGroups.push_back(group.id);
        for (uint32_t groupId : emptyGroups) deleteGroup(groupId);
        layoutAutoManagedTerrainLayers(*this);
        markAllDirty();
        return true;
    }

    bool TerrainNodeGraphV2::removeGeologyFoundationSetup() {
        FoldNode* fold = nullptr;
        LithologyNode* lithology = nullptr;
        StrataNode* strata = nullptr;
        for (const auto& node : nodes) {
            if (!fold) fold = dynamic_cast<FoldNode*>(node.get());
            if (!lithology) lithology = dynamic_cast<LithologyNode*>(node.get());
            if (!strata) strata = dynamic_cast<StrataNode*>(node.get());
        }
        if (!fold || !strata || fold->inputs.empty() || fold->outputs.empty() || strata->outputs.empty())
            return false;
        uint32_t baseHeightPin = 0;
        for (const auto& link : links)
            if (link.endPinId == fold->inputs[0].id) { baseHeightPin = link.startPinId; break; }
        if (baseHeightPin == 0) return false;

        std::vector<uint32_t> heightConsumers;
        for (const auto& link : links)
            if (link.startPinId == strata->outputs[0].id) heightConsumers.push_back(link.endPinId);
        for (uint32_t inputPin : heightConsumers) addLink(baseHeightPin, inputPin);
        const uint32_t foldId = fold->id;
        const uint32_t lithologyId = lithology ? lithology->id : 0;
        const uint32_t strataId = strata->id;
        removeNode(strataId);
        if (lithologyId) removeNode(lithologyId);
        removeNode(foldId);
        std::vector<uint32_t> emptyGroups;
        for (const auto& group : groups)
            if (group.name == "02 Geology" && group.nodeIds.empty()) emptyGroups.push_back(group.id);
        for (uint32_t groupId : emptyGroups) deleteGroup(groupId);
        layoutAutoManagedTerrainLayers(*this);
        markAllDirty();
        return true;
    }

    bool TerrainNodeGraphV2::removeBiomeFieldsSetup() {
        std::vector<uint32_t> biomeIds;
        for (const auto& node : nodes)
            if (dynamic_cast<BiomeComposerNode*>(node.get())) biomeIds.push_back(node->id);
        if (biomeIds.empty()) return false;
        for (uint32_t nodeId : biomeIds) removeNode(nodeId);
        std::vector<uint32_t> emptyGroups;
        for (const auto& group : groups)
            if (group.name == "02 Biome" && group.nodeIds.empty()) emptyGroups.push_back(group.id);
        for (uint32_t groupId : emptyGroups) deleteGroup(groupId);
        layoutAutoManagedTerrainLayers(*this);
        markAllDirty();
        return true;
    }

    void TerrainNodeGraphV2::createSnowyMountainValleyGraph(TerrainObject* terrain) {
        if (previewActive_) restoreCommittedTerrainData(terrain);
        clearCommittedPreviewSnapshot();
        cachedEvalContext_.reset();
        cachedTerrainCtx_.reset();
        clear();

        auto* noise = dynamic_cast<NoiseGeneratorNode*>(addTerrainNode(NodeType::NoiseGenerator, 40.0f, 170.0f));
        auto* structural = dynamic_cast<StructuralHardnessNode*>(
            addTerrainNode(NodeType::StructuralHardness, 40.0f, 520.0f));
        auto* erosion = dynamic_cast<HydraulicErosionNode*>(addTerrainNode(NodeType::HydraulicErosion, 270.0f, 170.0f));
        auto* snow = dynamic_cast<SnowClimateNode*>(addTerrainNode(NodeType::SnowClimate, 530.0f, 110.0f));
        auto* slope = dynamic_cast<SlopeMaskNode*>(addTerrainNode(NodeType::SlopeMask, 520.0f, 470.0f));
        auto* grass = dynamic_cast<InvertNode*>(addTerrainNode(NodeType::Invert, 720.0f, 500.0f));
        auto* flow = dynamic_cast<FlowMaskNode*>(addTerrainNode(NodeType::FlowMask, 520.0f, 650.0f));
        auto* soil = dynamic_cast<SoilDepthNode*>(addTerrainNode(NodeType::SoilDepth, 720.0f, 710.0f));
        auto* relief = dynamic_cast<SurfaceReliefNode*>(
            addTerrainNode(NodeType::SurfaceRelief, 760.0f, 170.0f));
        auto* composer = dynamic_cast<SurfaceComposerNode*>(addTerrainNode(NodeType::SurfaceComposer, 850.0f, 350.0f));
        auto* heightOutput = dynamic_cast<HeightOutputNode*>(addTerrainNode(NodeType::HeightOutput, 900.0f, 90.0f));
        auto* hardnessOutput = dynamic_cast<HardnessOutputNode*>(
            addTerrainNode(NodeType::HardnessOutput, 960.0f, 760.0f));
        auto* splatOutput = dynamic_cast<SplatOutputNode*>(addTerrainNode(NodeType::SplatOutput, 1100.0f, 370.0f));
        if (!noise || !structural || !erosion || !snow || !slope || !grass ||
            !flow || !soil || !relief || !composer || !heightOutput ||
            !hardnessOutput || !splatOutput) {
            createDefaultGraph(terrain);
            return;
        }

        // Alpine valley: one orogenic belt across the tile, authored in metres so
        // the erosion and snow stages below inherit real slopes and elevations.
        noise->terrainModel = TerrainNoiseModel::Orogenic;
        noise->seed = 1847;
        // Auto already resolves to about half the tile, which is what this
        // preset wanted. Leaving the metre assignment here as well would be a
        // second, silently ignored authority for the same number.
        noise->autoFeatureSize = true;
        // An alpine valley IS uplifted nearly edge to edge, so it keeps less
        // gentle country than the node default.
        noise->lowlandFraction = 0.22f;
        noise->baseElevationMeters = 0.0f;
        noise->reliefMeters = (std::max)(
            terrain ? terrain->heightmap.scale_xz * 0.18f : 180.0f, 20.0f);
        noise->octaves = 7;
        noise->terrainRoughness = 0.42f;
        noise->terrainDirection = 28.0f;
        noise->valleyStrength = 0.55f;
        noise->warp_strength = 0.40f;
        noise->slopeLimitDegrees = 62.0f;

        structural->baseHardness = 0.30f;
        structural->slopeStartDegrees = 24.0f;
        structural->slopeFullDegrees = 60.0f;
        structural->exposureHardening = 0.72f;
        structural->geologyScaleMeters = 46.0f;
        structural->fractureStrength = 0.42f;

        erosion->useGPU = true;
        erosion->multiPass = true;
        erosion->multiPassPreset = HydraulicMultiPassPreset::Alpine;
        erosion->params.iterations = 75000;
        erosion->params.dropletLifetime = 96;
        erosion->params.inertia = 0.12f;
        erosion->params.sedimentCapacity = 1.8f;
        erosion->params.erodeSpeed = 0.065f;
        erosion->params.depositSpeed = 0.12f;
        erosion->params.evaporateSpeed = 0.008f;
        erosion->params.erosionRadius = 3;
        erosion->params.initialWater = 1.15f;
        erosion->params.initialSpeed = 1.10f;
        erosion->params.uphillErosion = 0.24f;
        erosion->params.flatSettling = 0.82f;
        erosion->params.velocitySettling = 1.18f;
        erosion->params.minWater = 0.008f;
        erosion->params.minSpeed = 0.008f;

        snow->applyPreset(SnowClimatePreset::AlpineBalanced);
        snow->snowLineFraction = 0.52f;
        snow->snowfallMeters = 0.55f;
        snow->maxDepthMeters = 2.0f;
        snow->geometryAmount = 0.75f;
        snow->coverageAmount = 1.0f;
        snow->valleyCapture = 1.10f;

        slope->minSlope = 25.0f;
        slope->maxSlope = 72.0f;
        slope->falloff = 0.22f;
        flow->detailLevel = 7;
        flow->bankSpread = 1;
        flow->strength = 1.0f;
        flow->decay = 0.995f;
        flow->channelSoftness = 0.055f;
        relief->featureSizeMeters = 13.0f;
        relief->rockAmplitudeMeters = 0.85f;
        relief->soilAmplitudeMeters = 0.22f;
        relief->rillDepthMeters = 0.38f;
        relief->directionStretch = 5.5f;
        relief->flowInfluence = 0.90f;
        composer->patchiness = 0.25f;
        composer->snowInfluence = 1.0f;
        composer->iceInfluence = 0.85f;

        // Structural hardness is evaluated from the uneroded landform, then
        // consumed by the erosion solve and the post-erosion surface stage.
        // This ordering avoids the hardness <-> erosion graph cycle that a
        // "derive it from the final cliff" implementation would create.
        addCheckedLink(noise->outputs[0].id, structural->inputs[0].id);
        addCheckedLink(noise->outputs[0].id, erosion->inputs[0].id);
        addCheckedLink(structural->outputs[0].id, erosion->inputs[2].id);
        addCheckedLink(structural->outputs[0].id, hardnessOutput->inputs[0].id);

        // Physical analysis stays authoritative for the terrain erosion
        // produced. Surface Relief reads it but does not feed back into the
        // drainage solve; its sub-cell-scale geometry cannot invalidate the
        // macro river network.
        addLink(erosion->outputs[0].id, slope->inputs[0].id);
        addLink(erosion->outputs[0].id, flow->inputs[0].id);
        // ★★★★ The wait recorded further down is OVER: Hydraulic Erosion now
        // publishes a real Discharge pin (m3/s), so Flow can be handed a
        // measured quantity instead of re-deriving one from the height it was
        // just given. wireFlowAuthority finds it by pin index 4 and refuses to
        // settle for the four-output node whose slot 3 is sediment.
        wireFlowAuthority(*this, flow);
        addCheckedLink(erosion->outputs[0].id, soil->inputs[0].id);
        addCheckedLink(erosion->outputs[2].id, soil->inputs[1].id);
        addCheckedLink(structural->outputs[0].id, soil->inputs[2].id);
        addCheckedLink(erosion->outputs[3].id, soil->inputs[3].id);
        addCheckedLink(erosion->outputs[0].id, relief->inputs[0].id);
        addCheckedLink(slope->outputs[0].id, relief->inputs[1].id);
        // Rills read the EROSION's own transport field, not Flow's discharge
        // sibling. Two independent reasons, and either one alone is enough:
        //
        // Units. Surface Relief spends this input as
        // `clamp01(flowValue * flowInfluence * ...)`, so it wants 0..1. Flow's
        // Discharge output is the physical magnitude -- drainage area in square
        // metres, 1e4..1e6 -- so the rill claim saturated across the whole map.
        // The river setup warns about exactly this two nodes away: feeding the
        // physical Discharge sibling into a mask input "is both a unit mismatch
        // and an immediate saturation of almost every real river cell".
        // Hydraulic's Sediment is log-normalised to 0..1 by construction.
        //
        // Acyclicity. Flow is the hydrology authority and must sit BELOW
        // Watershed. Surface Relief sits above it: Relief feeds Snow, Snow's
        // meltwater feeds the watershed's water input. While Relief consumed
        // Flow, that closed a loop and Watershed could never reach Flow --
        // measured, the setup answered `Watershed.Accumulation -> Flow.Discharge:
        // would create a cycle` and Flow silently kept deriving from geometry.
        // Hydraulic sits above the whole hydrology branch, so reading it here
        // costs nothing and settles the ordering.
        //
        // And it is the more honest field anyway: rills ARE erosion features,
        // so they belong to sediment transport rather than to the macro
        // drainage network the rivers are cut from.
        // Key is "sediment": the pin was called Flow and always carried
        // sediment transport, and it has now been renamed to say so. The
        // link itself is unchanged - see the paragraph above, rills belong
        // to sediment, not to the macro drainage network.
        addCheckedLink(terrainPortId(erosion, NodeSystem::PinKind::Output, "sediment"),
                       relief->inputs[2].id);
        addCheckedLink(soil->outputs[0].id, relief->inputs[3].id);
        addCheckedLink(structural->outputs[0].id, relief->inputs[4].id);
        // Surface Relief's Flow Direction input is left unwired on purpose.
        // It wants a 2-channel VECTOR direction and Hydraulic Erosion's slot 5
        // was the only pin in the graph that published one; the compact port
        // contract removed it. This line used to read outputs[5] on a node
        // that now has four outputs -- past the end of the vector, and the
        // only reason it surfaced is that the garbage id failed pin lookup and
        // the setup fault reporter printed it. Watershed Analysis publishes a
        // 1-channel direction code, which this pin refuses (measured: the link
        // is rejected). Until an owner publishes a vector direction, Surface
        // Relief falls back to the downhill gradient, which its own drawContent
        // reports as "downhill" rather than "hydraulic".
        addCheckedLink(relief->outputs[0].id, snow->inputs[0].id);
        addCheckedLink(relief->outputs[0].id, composer->inputs[0].id);
        addLink(snow->outputs[0].id, heightOutput->inputs[0].id);
        addLink(slope->outputs[0].id, grass->inputs[0].id);
        addLink(grass->outputs[0].id, composer->inputs[8].id);
        addLink(slope->outputs[0].id, composer->inputs[9].id);
        addCheckedLink(structural->outputs[0].id, composer->inputs[4].id);
        // Flow owns the conversion from measured physical discharge to an
        // artist-facing 0-1 channel mask. Connecting m3/s directly to the
        // composer's mask inputs was a unit mismatch and could be silently
        // refused; even when coerced it saturated both Flow and Wetness.
        //
        // ★★★★ HISTORY, kept because the trap is easy to walk back into.
        //
        // This link used to carry Hydraulic slot 3, which was Discharge in
        // cubic metres per second. The compact port contract made slot 3 the
        // pin labelled "Flow", which is log-normalised SEDIMENT transport,
        // 0..1. FlowMask copies whatever arrives on that pin verbatim and
        // publishes it as the canonical flow magnitude, and it sets
        // discharge_measured from the pin being CONNECTED, not from what it
        // carries -- so the wire made terrain.flow_authority report
        // source="measured" over a field that is not discharge at all. An
        // authority that grades a cable instead of a quantity is worse than no
        // authority, so the pin was deliberately left EMPTY and the authority
        // was left telling the truth: "derived_erosion_unwired".
        //
        // The cost of leaving it empty was the other half of the lie: Flow then
        // re-derived drainage from the height with its own conditioning ladder,
        // which charges a cardinal and a diagonal step the same and therefore
        // draws straight, 0/45-degree channels across every flat and filled pit
        // - on a landscape the erosion sim had just finished carving properly.
        //
        // Both halves are closed now. The pin formerly called Flow is called
        // Sediment, a real Discharge pin exists next to it, and
        // wireFlowAuthority above connects it. The remaining sharp edge is
        // unchanged and worth remembering: discharge_measured still grades the
        // CABLE. It is only trustworthy because the thing on the other end is
        // now, by construction, the discharge.
        addLink(flow->outputs[0].id, composer->inputs[2].id);
        // This compact preset has no Terrain Analysis node. Reuse the graded
        // channel mask as its explicit wetness proxy rather than the physical
        // discharge; richer setups replace it with measured analysis wetness.
        addLink(flow->outputs[0].id, composer->inputs[3].id);
        addLink(snow->outputs[1].id, composer->inputs[5].id);
        addLink(snow->outputs[2].id, composer->inputs[6].id);
        addLink(snow->outputs[3].id, composer->inputs[7].id);
        addLink(composer->outputs[1].id, splatOutput->inputs[0].id);
        addLink(composer->outputs[2].id, splatOutput->inputs[1].id);
        markAllDirty();
    }

    
    // ============================================================================
    // TERRAIN NODE GRAPH SERIALIZATION
    // ============================================================================
    
    nlohmann::json TerrainNodeGraphV2::toJson() const {
        nlohmann::json j;
        
        // Save ID generators for proper restoration
        j["nextNodeId"] = nextNodeId;
        j["nextPinId"] = nextPinId;
        j["nextLinkId"] = nextLinkId;
        j["nextGroupId"] = nextGroupId;
        j["nextPortalId"] = nextPortalId;
        
        // Save nodes
        nlohmann::json nodesArray = nlohmann::json::array();
        for (const auto& nodePtr : nodes) {
            nlohmann::json nodeJson;
            
            // Save base node data
            nodeJson["id"] = nodePtr->id;
            
            // Save pin IDs for link restoration
            nlohmann::json inputPins = nlohmann::json::array();
            for (const auto& pin : nodePtr->inputs) {
                nlohmann::json pinJson;
                pinJson["id"] = pin.id;
                pinJson["name"] = pin.name;
                pinJson["key"] = pin.stableKey;
                pinJson["hidden"] = pin.hidden;
                pinJson["exposure"] = static_cast<int>(pin.exposure);
                inputPins.push_back(pinJson);
            }
            nodeJson["inputPins"] = inputPins;
            
            nlohmann::json outputPins = nlohmann::json::array();
            for (const auto& pin : nodePtr->outputs) {
                nlohmann::json pinJson;
                pinJson["id"] = pin.id;
                pinJson["name"] = pin.name;
                pinJson["key"] = pin.stableKey;
                pinJson["hidden"] = pin.hidden;
                pinJson["exposure"] = static_cast<int>(pin.exposure);
                outputPins.push_back(pinJson);
            }
            nodeJson["outputPins"] = outputPins;
            
            // Save node-specific data via virtual method
            if (auto* terrainNode = dynamic_cast<TerrainNodeBase*>(nodePtr.get())) {
                terrainNode->serializeToJson(nodeJson);
            }
            
            nodesArray.push_back(nodeJson);
        }
        j["nodes"] = nodesArray;
        
        // Save links
        nlohmann::json linksArray = nlohmann::json::array();
        for (const auto& link : links) {
            nlohmann::json linkJson;
            linkJson["id"] = link.id;
            linkJson["startPinId"] = link.startPinId;
            linkJson["endPinId"] = link.endPinId;
            linksArray.push_back(linkJson);
        }
        j["links"] = linksArray;
        
        // Save groups (optional)
        nlohmann::json groupsArray = nlohmann::json::array();
        for (const auto& group : groups) {
            nlohmann::json groupJson;
            groupJson["id"] = group.id;
            groupJson["name"] = group.name;
            groupJson["position"] = { group.position.x, group.position.y };
            groupJson["size"] = { group.size.x, group.size.y };
            groupJson["nodeIds"] = group.nodeIds;
            groupJson["color"] = group.color;
            groupJson["comment"] = group.comment;
            groupJson["collapsed"] = group.collapsed;
            groupJson["publicationEnabled"] = group.publicationEnabled;
            groupJson["nextInterfacePortId"] = group.nextInterfacePortId;
            nlohmann::json portsArray = nlohmann::json::array();
            for (const auto& port : group.interfacePorts) {
                portsArray.push_back({
                    {"id", port.id},
                    {"direction", static_cast<int>(port.direction)},
                    {"name", port.name},
                    {"internalPinId", port.internalPinId},
                    {"externalPinId", port.externalPinId},
                    {"dataType", static_cast<int>(port.dataType)},
                    {"imageSemantic", static_cast<int>(port.imageSemantic)},
                    {"imageChannels", port.imageChannels},
                    {"imageUnit", static_cast<int>(port.imageUnit)}
                });
            }
            groupJson["interfacePorts"] = std::move(portsArray);
            groupsArray.push_back(groupJson);
        }
        j["groups"] = groupsArray;

        // Editor-only cable junctions. They mirror a real output pin and do not
        // alter evaluation topology, so old projects remain fully compatible.
        nlohmann::json portalsArray = nlohmann::json::array();
        for (const auto& portal : portals) {
            portalsArray.push_back({
                {"id", portal.id},
                {"name", portal.name},
                {"linkedPinId", portal.linkedPinId},
                {"position", {portal.position.x, portal.position.y}},
                {"color", portal.color},
                {"kind", static_cast<int>(portal.kind)}
            });
        }
        j["wirePortals"] = std::move(portalsArray);
        
        return j;
    }
    
    void TerrainNodeGraphV2::fromJson(const nlohmann::json& j, TerrainObject* terrain) {
        // Clear existing graph
        if (previewActive_) restoreCommittedTerrainData(terrain);
        clearCommittedPreviewSnapshot();
        cachedEvalContext_.reset();
        cachedTerrainCtx_.reset();
        clear();
        
        // Restore ID generators
        if (j.contains("nextNodeId")) nextNodeId = j["nextNodeId"].get<uint32_t>();
        if (j.contains("nextPinId")) nextPinId = j["nextPinId"].get<uint32_t>();
        if (j.contains("nextLinkId")) nextLinkId = j["nextLinkId"].get<uint32_t>();
        if (j.contains("nextGroupId")) nextGroupId = j["nextGroupId"].get<uint32_t>();
        if (j.contains("nextPortalId")) nextPortalId = j["nextPortalId"].get<uint32_t>();
        
        // ID mapping for proper link restoration
        std::unordered_map<uint32_t, uint32_t> oldToNewPinId;
        // Ports that left a node's public contract cannot be restored, and the
        // link loop below drops such links without a word. Count them so a
        // project saved against the older contract says so out loud instead of
        // opening with quietly fewer connections than it was saved with.
        size_t droppedLegacyPorts = 0;
        std::unordered_map<uint32_t, uint32_t> oldToNewNodeId;
        
        // Nodes keep their saved ids: generated water, its surfaces and their
        // names refer to them across a save. Ids handed out while loading start
        // above every saved one, so the two never meet.
        std::unordered_set<uint32_t> keptNodeIds;
        if (j.contains("nodes") && j["nodes"].is_array()) {
            for (const auto& nodeJson : j["nodes"]) {
                nextNodeId = (std::max)(nextNodeId, nodeJson.value("id", 0u) + 1u);
            }
        }
        const uint32_t firstFreshNodeId = nextNodeId;

        // Load nodes
        if (j.contains("nodes") && j["nodes"].is_array()) {
            for (const auto& nodeJson : j["nodes"]) {
                std::string typeId = nodeJson.value("typeId", "");
                uint32_t oldNodeId = nodeJson.value("id", 0u);
                float x = nodeJson.value("x", 0.0f);
                float y = nodeJson.value("y", 0.0f);
                
                // Create node by type ID
                NodeSystem::NodeBase* newNode = nullptr;
                
                if (typeId == "TerrainV2.HeightmapInput") {
                    newNode = addTerrainNode(NodeType::HeightmapInput, x, y);
                } else if (typeId == "TerrainV2.NoiseGenerator") {
                    newNode = addTerrainNode(NodeType::NoiseGenerator, x, y);
                } else if (typeId == "TerrainV2.MountainRange") {
                    newNode = addTerrainNode(NodeType::MountainRange, x, y);
                } else if (typeId == "TerrainV2.BasinValley") {
                    newNode = addTerrainNode(NodeType::BasinValley, x, y);
                } else if (typeId == "TerrainV2.TerrainDetail") {
                    newNode = addTerrainNode(NodeType::TerrainDetail, x, y);
                } else if (typeId == "TerrainV2.HydraulicErosion") {
                    newNode = addTerrainNode(NodeType::HydraulicErosion, x, y);
                } else if (typeId == "TerrainV2.ThermalErosion") {
                    newNode = addTerrainNode(NodeType::ThermalErosion, x, y);
                } else if (typeId == "TerrainV2.FluvialErosion") {
                    newNode = addTerrainNode(NodeType::FluvialErosion, x, y);
                } else if (typeId == "TerrainV2.WindErosion") {
                    newNode = addTerrainNode(NodeType::WindErosion, x, y);
                } else if (typeId == "TerrainV2.HeightOutput") {
                    newNode = addTerrainNode(NodeType::HeightOutput, x, y);
                } else if (typeId == "TerrainV2.SplatOutput") {
                    newNode = addTerrainNode(NodeType::SplatOutput, x, y);
                } else if (typeId == "TerrainV2.HardnessInput") {
                    newNode = addTerrainNode(NodeType::HardnessInput, x, y);
                } else if (typeId == "TerrainV2.HardnessOutput") {
                    newNode = addTerrainNode(NodeType::HardnessOutput, x, y);
                } else if (typeId == "TerrainV2.Math") {
                    newNode = addTerrainNode(NodeType::Add, x, y);
                } else if (typeId == "TerrainV2.Blend") {
                    newNode = addTerrainNode(NodeType::Blend, x, y);
                } else if (typeId == "TerrainV2.Clamp") {
                    newNode = addTerrainNode(NodeType::Clamp, x, y);
                } else if (typeId == "TerrainV2.Invert") {
                    newNode = addTerrainNode(NodeType::Invert, x, y);
                } else if (typeId == "TerrainV2.SlopeMask") {
                    newNode = addTerrainNode(NodeType::SlopeMask, x, y);
                } else if (typeId == "TerrainV2.HeightMask") {
                    newNode = addTerrainNode(NodeType::HeightMask, x, y);
                } else if (typeId == "TerrainV2.CurvatureMask") {
                    newNode = addTerrainNode(NodeType::CurvatureMask, x, y);
                } else if (typeId == "TerrainV2.FlowMask") {
                    newNode = addTerrainNode(NodeType::FlowMask, x, y);
                } else if (typeId == "TerrainV2.ExposureMask") {
                    newNode = addTerrainNode(NodeType::ExposureMask, x, y);
                } else if (typeId == "TerrainV2.Smooth") {
                    newNode = addTerrainNode(NodeType::Smooth, x, y);
                } else if (typeId == "TerrainV2.Normalize") {
                    newNode = addTerrainNode(NodeType::Normalize, x, y);
                } else if (typeId == "TerrainV2.Terrace") {
                    newNode = addTerrainNode(NodeType::Terrace, x, y);
                } else if (typeId == "TerrainV2.EdgeFalloff") {
                    newNode = addTerrainNode(NodeType::EdgeFalloff, x, y);
                } else if (typeId == "TerrainV2.MaskCombine") {
                    newNode = addTerrainNode(NodeType::MaskCombine, x, y);
                } else if (typeId == "TerrainV2.Overlay") {
                    newNode = addTerrainNode(NodeType::Overlay, x, y);
                } else if (typeId == "TerrainV2.Screen") {
                    newNode = addTerrainNode(NodeType::Screen, x, y);
                } else if (typeId == "TerrainV2.AutoSplat") {
                    newNode = addTerrainNode(NodeType::AutoSplat, x, y);
                } else if (typeId == "TerrainV2.MaskPaint") {
                    newNode = addTerrainNode(NodeType::MaskPaint, x, y);
                } else if (typeId == "TerrainV2.MaskImage") {
                    newNode = addTerrainNode(NodeType::MaskImage, x, y);
                } else if (typeId == "TerrainV2.Fault") {
                    newNode = addTerrainNode(NodeType::Fault, x, y);
                } else if (typeId == "TerrainV2.Mesa") {
                    newNode = addTerrainNode(NodeType::Mesa, x, y);
                } else if (typeId == "TerrainV2.Shear") {
                    newNode = addTerrainNode(NodeType::Shear, x, y);
                } else if (typeId == "TerrainV2.Resample") {
                    newNode = addTerrainNode(NodeType::Resample, x, y);
                } else if (typeId == "TerrainV2.Transform") {
                    newNode = addTerrainNode(NodeType::Transform, x, y);
                } else if (typeId == "TerrainV2.ChannelExtract") {
                    newNode = addTerrainNode(NodeType::ChannelExtract, x, y);
                } else if (typeId == "TerrainV2.SplatCompose") {
                    newNode = addTerrainNode(NodeType::SplatCompose, x, y);
                } else if (typeId == "TerrainV2.Remap") {
                    newNode = addTerrainNode(NodeType::Remap, x, y);
                } else if (typeId == "TerrainV2.MaskAdjust") {
                    newNode = addTerrainNode(NodeType::MaskAdjust, x, y);
                } else if (typeId == "TerrainV2.MaskMorphology") {
                    newNode = addTerrainNode(NodeType::MaskMorphology, x, y);
                } else if (typeId == "TerrainV2.WetnessMap") {
                    newNode = addTerrainNode(NodeType::WetnessMap, x, y);
                } else if (typeId == "TerrainV2.SoilDepth") {
                    newNode = addTerrainNode(NodeType::SoilDepth, x, y);
                } else if (typeId == "TerrainV2.Lithology") {
                    newNode = addTerrainNode(NodeType::Lithology, x, y);
                } else if (typeId == "TerrainV2.Strata") {
                    newNode = addTerrainNode(NodeType::Strata, x, y);
                } else if (typeId == "TerrainV2.CraterCaldera") {
                    newNode = addTerrainNode(NodeType::CraterCaldera, x, y);
                } else if (typeId == "TerrainV2.StructuralHardness") {
                    newNode = addTerrainNode(NodeType::StructuralHardness, x, y);
                } else if (typeId == "TerrainV2.SurfaceRelief") {
                    newNode = addTerrainNode(NodeType::SurfaceRelief, x, y);
                } else if (typeId == "TerrainV2.CurveInput") {
                    newNode = addTerrainNode(NodeType::CurveInput, x, y);
                } else if (typeId == "TerrainV2.CurveToMask") {
                    newNode = addTerrainNode(NodeType::CurveToMask, x, y);
                } else if (typeId == "TerrainV2.RoadCarve") {
                    newNode = addTerrainNode(NodeType::RoadCarve, x, y);
                } else if (typeId == "TerrainV2.RoadNetwork") {
                    newNode = addTerrainNode(NodeType::RoadNetwork, x, y);
                } else if (typeId == "TerrainV2.RoadFieldsOutput") {
                    newNode = addTerrainNode(NodeType::RoadFieldsOutput, x, y);
                } else if (typeId == "TerrainV2.ErosionWizard") {
                    // Legacy passthrough: loading an old project must not
                    // silently drop the node and shift the graph around it.
                    newNode = addTerrainNode(NodeType::ErosionWizard, x, y);
                } else if (typeId == "TerrainV2.PlateTectonics") {
                    newNode = addTerrainNode(NodeType::PlateTectonics, x, y);
                } else if (typeId == "TerrainV2.Fold") {
                    newNode = addTerrainNode(NodeType::Fold, x, y);
                } else if (typeId == "TerrainV2.SurfaceComposer") {
                    newNode = addTerrainNode(NodeType::SurfaceComposer, x, y);
                } else if (typeId == "TerrainV2.SnowClimate") {
                    newNode = addTerrainNode(NodeType::SnowClimate, x, y);
                } else if (typeId == "TerrainV2.Climate") {
                    newNode = addTerrainNode(NodeType::Climate, x, y);
                } else if (typeId == "TerrainV2.Snowfall") {
                    newNode = addTerrainNode(NodeType::Snowfall, x, y);
                } else if (typeId == "TerrainV2.SnowSettle") {
                    newNode = addTerrainNode(NodeType::SnowSettle, x, y);
                } else if (typeId == "TerrainV2.SnowMeltFreeze") {
                    newNode = addTerrainNode(NodeType::SnowMeltFreeze, x, y);
                } else if (typeId == "TerrainV2.GlacierFlow") {
                    newNode = addTerrainNode(NodeType::GlacierFlow, x, y);
                } else if (typeId == "TerrainV2.TerrainAnalysis") {
                    newNode = addTerrainNode(NodeType::TerrainAnalysis, x, y);
                } else if (typeId == "TerrainV2.TerrainFieldsOutput") {
                    newNode = addTerrainNode(NodeType::TerrainFieldsOutput, x, y);
                } else if (typeId == "TerrainV2.PublishField") {
                    newNode = addTerrainNode(NodeType::PublishField, x, y);
                } else if (typeId == "TerrainV2.BiomeComposer") {
                    newNode = addTerrainNode(NodeType::BiomeComposer, x, y);
                } else if (typeId == "TerrainV2.FoliageLayer") {
                    newNode = addTerrainNode(NodeType::FoliageLayer, x, y);
                } else if (typeId == "TerrainV2.FoliageSet") {
                    newNode = addTerrainNode(NodeType::FoliageSet, x, y);
                } else if (typeId == "TerrainV2.FoliageOutput") {
                    newNode = addTerrainNode(NodeType::FoliageOutput, x, y);
                } else if (typeId == "TerrainV2.WatershedAnalysis") {
                    newNode = addTerrainNode(NodeType::WatershedAnalysis, x, y);
                } else if (typeId == "TerrainV2.LakeBasin") {
                    newNode = addTerrainNode(NodeType::LakeBasin, x, y);
                } else if (typeId == "TerrainV2.LakeSurfaceOutput") {
                    newNode = addTerrainNode(NodeType::LakeSurfaceOutput, x, y);
                } else if (typeId == "TerrainV2.RiverNetwork") {
                    newNode = addTerrainNode(NodeType::RiverNetwork, x, y);
                } else if (typeId == "TerrainV2.RiverHydraulics") {
                    newNode = addTerrainNode(NodeType::RiverHydraulics, x, y);
                } else if (typeId == "TerrainV2.RiverSplineOutput") {
                    newNode = addTerrainNode(NodeType::RiverSplineOutput, x, y);
                } else if (typeId == "TerrainV2.RiverBedCarve") {
                    newNode = addTerrainNode(NodeType::RiverBedCarve, x, y);
                } else if (typeId == "TerrainV2.RiverLakeEasy") {
                    newNode = addTerrainNode(NodeType::RiverLakeEasy, x, y);
                } else if (typeId == "Terrain.SatMapColorRamp") {
                    newNode = addTerrainNode(NodeType::SatMapColorRamp, x, y);
                } else if (typeId == "Terrain.SatMapBlend") {
                    newNode = addTerrainNode(NodeType::SatMapBlend, x, y);
                } else if (typeId == "Terrain.GrassMask") {
                    newNode = addTerrainNode(NodeType::GrassMask, x, y);
                } else if (typeId == "Terrain.SurfaceMasks") {
                    newNode = addTerrainNode(NodeType::SurfaceMasks, x, y);
                } else if (typeId == "Terrain.PaintMaskCombine") {
                    newNode = addTerrainNode(NodeType::PaintMaskCombine, x, y);
                } else if (typeId == "Terrain.SatMapOutput") {
                    newNode = addTerrainNode(NodeType::SatMapOutput, x, y);
                }
                
                if (newNode) {
                    if (oldNodeId != 0 && keptNodeIds.insert(oldNodeId).second) {
                        newNode->id = oldNodeId;
                        for (auto& pin : newNode->inputs) pin.nodeId = oldNodeId;
                        for (auto& pin : newNode->outputs) pin.nodeId = oldNodeId;
                    }
                    // Store ID mapping
                    oldToNewNodeId[oldNodeId] = newNode->id;
                    
                    // Stable keys survive port reordering/removal. Index is
                    // retained only as the fallback for graphs saved before
                    // the compact terrain-port contract existed.
                    const std::string savedTypeId = newNode->getTypeId();
                    const auto restorePins = [&](const char* jsonKey,
                                                 NodeSystem::PinKind kind,
                                                 std::vector<NodeSystem::Pin>& pins) {
                        if (!nodeJson.contains(jsonKey)) return;
                        // A saved list LONGER than the node's current one means
                        // the public contract was pruned, and from the first
                        // removed slot onwards the saved index no longer names
                        // the same measurement. Only then is the legacy slot
                        // table consulted; a contract that merely grew keeps
                        // resolving by index as before.
                        const bool prunedContract = nodeJson[jsonKey].size() > pins.size();
                        size_t fallbackIndex = 0;
                        for (const auto& pinJson : nodeJson[jsonKey]) {
                            NodeSystem::Pin* target = nullptr;
                            const std::string savedKey = pinJson.value("key", std::string{});
                            if (!savedKey.empty()) {
                                const auto it = std::find_if(pins.begin(), pins.end(),
                                    [&savedKey](const NodeSystem::Pin& pin) {
                                        return pin.stableKey == savedKey;
                                    });
                                if (it != pins.end()) target = &*it;
                            }
                            if (!target) {
                                const int mapped = prunedContract
                                    ? legacyTerrainPortSlot(savedTypeId, kind, fallbackIndex)
                                    : kTerrainPortSlotUnknown;
                                if (mapped == kTerrainPortSlotRemoved) {
                                    ++droppedLegacyPorts;
                                } else {
                                    const size_t slot = mapped >= 0
                                        ? static_cast<size_t>(mapped) : fallbackIndex;
                                    if (slot < pins.size()) target = &pins[slot];
                                    // A pruned contract with no legacy table
                                    // still loses its trailing slots, and those
                                    // links vanish just as quietly. Count them
                                    // too, or the warning below understates
                                    // what the load actually dropped.
                                    else if (prunedContract) ++droppedLegacyPorts;
                                }
                            }
                            if (target) {
                                oldToNewPinId[pinJson.value("id", 0u)] = target->id;
                                target->hidden = pinJson.value("hidden", target->hidden);
                            }
                            ++fallbackIndex;
                        }
                    };
                    restorePins("inputPins", NodeSystem::PinKind::Input, newNode->inputs);
                    restorePins("outputPins", NodeSystem::PinKind::Output, newNode->outputs);
                    
                    // Deserialize node-specific data
                    if (auto* terrainNode = dynamic_cast<TerrainNodeBase*>(newNode)) {
                        terrainNode->deserializeFromJson(nodeJson);
                    }
                }
            }
        }
        
        nextNodeId = firstFreshNodeId;
        for (const auto& node : nodes) nextNodeId = (std::max)(nextNodeId, node->id + 1u);

        // Controller references are serialized as node IDs, so remap them just
        // like links before the newly allocated graph IDs are used.
        const auto remapNodeId = [&](uint32_t oldId) -> uint32_t {
            const auto it = oldToNewNodeId.find(oldId);
            return it != oldToNewNodeId.end() ? it->second : 0u;
        };
        for (const auto& node : nodes) {
            if (auto* easy = dynamic_cast<RiverLakeEasyNode*>(node.get())) {
                easy->watershedNodeId = remapNodeId(easy->watershedNodeId);
                easy->lakeBasinNodeId = remapNodeId(easy->lakeBasinNodeId);
                easy->lakeOutputNodeId = remapNodeId(easy->lakeOutputNodeId);
                easy->networkNodeId = remapNodeId(easy->networkNodeId);
                easy->hydraulicsNodeId = remapNodeId(easy->hydraulicsNodeId);
                easy->carveNodeId = remapNodeId(easy->carveNodeId);
                easy->splineOutputNodeId = remapNodeId(easy->splineOutputNodeId);
            }
        }

        // Restore legacy graphs losslessly. Semantic/unit mismatches remain
        // visible as warning-colored wires, but cannot be newly authored.
        allowLegacyImageSemanticLinks = true;
        // Restore links using ID mappings
        if (j.contains("links") && j["links"].is_array()) {
            for (const auto& linkJson : j["links"]) {
                uint32_t oldStartPin = linkJson.value("startPinId", 0u);
                uint32_t oldEndPin = linkJson.value("endPinId", 0u);
                
                auto startIt = oldToNewPinId.find(oldStartPin);
                auto endIt = oldToNewPinId.find(oldEndPin);
                
                if (startIt != oldToNewPinId.end() && endIt != oldToNewPinId.end()) {
                    addLink(startIt->second, endIt->second);
                }
            }
        }
        if (droppedLegacyPorts != 0) {
            SCENE_LOG_WARN("[Terrain Graph] " + std::to_string(droppedLegacyPorts) +
                " saved port(s) no longer exist in the compact node contract; any "
                "links they carried were not restored. The measurements moved to "
                "their authoritative nodes (Watershed, River Hydraulics, Lake Basin).");
        }
        allowLegacyImageSemanticLinks = false;

        // River & Lake (Easy) owns this hydrology contract. Repair older or
        // partially edited setups on load so users never have to wire lake
        // exclusion manually: analytical flow may cross a basin, but visible
        // hydraulics, carving and spline ribbons must consume its lake fields.
        const auto ensureLink = [&](uint32_t startPin, uint32_t endPin) {
            if (startPin == 0 || endPin == 0 || getInputSource(endPin)) return;
            addLink(startPin, endPin);
        };

        // Schema migration: material and semantic fields are now separate
        // RGBA maps. Preserve authored material wiring and only add the new
        // semantic companion when its Splat Output input is still empty.
        std::vector<std::pair<uint32_t, uint32_t>> semanticLinks;
        for (const auto& node : nodes) {
            auto* output = dynamic_cast<SplatOutputNode*>(node.get());
            if (!output || output->inputs.size() < 2 || getInputSource(output->inputs[1].id)) continue;
            for (const auto& link : links) {
                if (link.endPinId != output->inputs[0].id) continue;
                if (auto* composer = dynamic_cast<SurfaceComposerNode*>(getPinOwner(link.startPinId))) {
                    if (composer->outputs.size() >= 3 && link.startPinId == composer->outputs[1].id)
                        semanticLinks.emplace_back(composer->outputs[2].id, output->inputs[1].id);
                } else if (auto* autoSplat = dynamic_cast<AutoSplatNode*>(getPinOwner(link.startPinId))) {
                    if (autoSplat->outputs.size() >= 2 && link.startPinId == autoSplat->outputs[0].id)
                        semanticLinks.emplace_back(autoSplat->outputs[1].id, output->inputs[1].id);
                }
                break;
            }
        }
        for (const auto& semanticLink : semanticLinks)
            ensureLink(semanticLink.first, semanticLink.second);

        // SatMap schema v8 appended Grass after every legacy input. Migrate an
        // existing authored biome/Surface Composer grass source without
        // touching SatMap ramps or any manually connected input.
        uint32_t authoredGrassPin = 0;
        for (const auto& node : nodes) {
            if (auto* composer = dynamic_cast<SurfaceComposerNode*>(node.get())) {
                if (composer->inputs.size() >= 9) {
                    for (const auto& link : links) {
                        if (link.endPinId == composer->inputs[8].id) {
                            authoredGrassPin = link.startPinId;
                            break;
                        }
                    }
                }
            }
            if (authoredGrassPin != 0) break;
        }
        if (authoredGrassPin == 0) {
            for (const auto& node : nodes) {
                if (auto* biome = dynamic_cast<BiomeComposerNode*>(node.get())) {
                    if (biome->outputs.size() >= 2) authoredGrassPin = biome->outputs[1].id;
                    break;
                }
            }
        }
        if (authoredGrassPin != 0) {
            for (const auto& node : nodes) {
                auto* satMap = dynamic_cast<TerrainSatMapColorRampNode*>(node.get());
                if (satMap && satMap->inputs.size() >= 9)
                    ensureLink(authoredGrassPin, satMap->inputs[8].id);
            }
        }

        for (const auto& node : nodes) {
            auto* easy = dynamic_cast<RiverLakeEasyNode*>(node.get());
            if (!easy) continue;
            auto* lake = dynamic_cast<LakeBasinNode*>(getNode(easy->lakeBasinNodeId));
            auto* network = dynamic_cast<RiverNetworkNode*>(getNode(easy->networkNodeId));
            auto* hydraulics = dynamic_cast<RiverHydraulicsNode*>(getNode(easy->hydraulicsNodeId));
            auto* carve = dynamic_cast<RiverBedCarveNode*>(getNode(easy->carveNodeId));
            auto* spline = dynamic_cast<RiverSplineOutputNode*>(getNode(easy->splineOutputNodeId));
            if (!lake || lake->outputs.size() < 3) continue;
            if (network && network->inputs.size() >= 4)
                ensureLink(lake->outputs[0].id, network->inputs[3].id);
            if (hydraulics && hydraulics->inputs.size() >= 6) {
                ensureLink(lake->outputs[0].id, hydraulics->inputs[4].id);
                ensureLink(lake->outputs[2].id, hydraulics->inputs[5].id);
            }
            if (carve && carve->inputs.size() >= 7)
                ensureLink(lake->outputs[0].id, carve->inputs[6].id);
            if (spline && spline->inputs.size() >= 6) {
                ensureLink(lake->outputs[0].id, spline->inputs[4].id);
                ensureLink(lake->outputs[2].id, spline->inputs[5].id);
            }
        }
        
        // Restore groups
        if (j.contains("groups") && j["groups"].is_array()) {
            for (const auto& groupJson : j["groups"]) {
                std::string name = groupJson.value("name", "Group");
                ImVec2 pos(0, 0), size(200, 150);
                if (groupJson.contains("position") && groupJson["position"].is_array()) {
                    pos.x = groupJson["position"][0].get<float>();
                    pos.y = groupJson["position"][1].get<float>();
                }
                if (groupJson.contains("size") && groupJson["size"].is_array()) {
                    size.x = groupJson["size"][0].get<float>();
                    size.y = groupJson["size"][1].get<float>();
                }
                
                uint32_t groupId = createGroup(name, pos, size);
                if (NodeSystem::NodeGroup* group = getGroup(groupId)) {
                    group->color = groupJson.value("color", group->color);
                    group->comment = groupJson.value("comment", std::string{});
                    group->collapsed = groupJson.value("collapsed", false);
                    group->publicationEnabled = groupJson.value("publicationEnabled", true);
                    group->nextInterfacePortId = groupJson.value("nextInterfacePortId", 1u);
                    if (groupJson.contains("interfacePorts") && groupJson["interfacePorts"].is_array()) {
                        for (const auto& portJson : groupJson["interfacePorts"]) {
                            NodeSystem::LayerInterfacePort port;
                            port.id = portJson.contains("id")
                                ? portJson["id"].get<uint32_t>() : group->nextInterfacePortId++;
                            port.direction = static_cast<NodeSystem::LayerPortDirection>(
                                portJson.value("direction", 0));
                            port.name = portJson.value("name", std::string{});
                            const uint32_t oldInternalPinId = portJson.value("internalPinId", 0u);
                            const uint32_t oldExternalPinId = portJson.value("externalPinId", 0u);
                            const auto internalIt = oldToNewPinId.find(oldInternalPinId);
                            const auto externalIt = oldToNewPinId.find(oldExternalPinId);
                            port.internalPinId = internalIt != oldToNewPinId.end() ? internalIt->second : 0u;
                            port.externalPinId = externalIt != oldToNewPinId.end() ? externalIt->second : 0u;
                            port.dataType = static_cast<NodeSystem::DataType>(
                                portJson.value("dataType", static_cast<int>(NodeSystem::DataType::None)));
                            port.imageSemantic = static_cast<NodeSystem::ImageSemantic>(
                                portJson.value("imageSemantic", static_cast<int>(NodeSystem::ImageSemantic::Generic)));
                            port.imageChannels = portJson.value("imageChannels", 1);
                            port.imageUnit = static_cast<NodeSystem::ImageUnit>(
                                portJson.value("imageUnit", static_cast<int>(NodeSystem::ImageUnit::Unknown)));
                            port.connected = false; // Reconciled against restored links on first editor frame.
                            group->nextInterfacePortId = (std::max)(group->nextInterfacePortId, port.id + 1u);
                            group->interfacePorts.push_back(std::move(port));
                        }
                    }
                }
                
                if (groupJson.contains("nodeIds")) {
                    for (uint32_t oldNodeId : groupJson["nodeIds"]) {
                        auto it = oldToNewNodeId.find(oldNodeId);
                        if (it != oldToNewNodeId.end()) {
                            addNodeToGroup(it->second, groupId);
                        }
                    }
                }
            }
        }

        // Restore cable junctions after pin ids have been remapped. Missing or
        // stale pin references are ignored instead of affecting graph loading.
        if (j.contains("wirePortals") && j["wirePortals"].is_array()) {
            for (const auto& portalJson : j["wirePortals"]) {
                const uint32_t oldLinkedPinId = portalJson.value("linkedPinId", 0u);
                const auto pinIt = oldToNewPinId.find(oldLinkedPinId);
                if (pinIt == oldToNewPinId.end()) continue;
                NodeSystem::Pin* linkedPin = findPin(pinIt->second);
                if (!linkedPin || linkedPin->kind != NodeSystem::PinKind::Output) continue;

                NodeSystem::WirePortal portal;
                portal.id = portalJson.contains("id")
                    ? portalJson["id"].get<uint32_t>() : nextPortalId++;
                portal.name = portalJson.value("name", "Junction " + std::to_string(portal.id));
                portal.linkedPinId = pinIt->second;
                if (portalJson.contains("position") && portalJson["position"].is_array() &&
                    portalJson["position"].size() >= 2) {
                    portal.position.x = portalJson["position"][0].get<float>();
                    portal.position.y = portalJson["position"][1].get<float>();
                }
                portal.color = portalJson.value("color", portal.color);
                portal.kind = NodeSystem::PinKind::Output;
                nextPortalId = (std::max)(nextPortalId, portal.id + 1u);
                portals.push_back(std::move(portal));
            }
        }
    }

} // namespace TerrainNodesV2
