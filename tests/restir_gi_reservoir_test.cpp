// Deterministic CPU contract test for the R1 ReSTIR GI reservoir math.
// No renderer state is required; this is deliberately suitable for an offline
// build, for example: cl /std:c++20 /O2 /EHsc tests/restir_gi_reservoir_test.cpp

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

constexpr float kMaxM = 20.0f;
constexpr float kMinJacobian = 0.1f;
constexpr float kMaxJacobian = 10.0f;
constexpr float kMaxAge = 20.0f;

struct Candidate {
    float luminance = 0.0f;
    float pdf = 0.0f;
    float m = 0.0f;
    float jacobian = 1.0f;
    float age = 0.0f;
    bool sky = false;
};

struct Reservoir {
    Candidate selected{};
    float sum = 0.0f;
    float m = 0.0f;
    bool hasSample = false;
};

bool finite(float value) {
    return std::isfinite(value) != 0;
}

float luminanceWeight(const Candidate& candidate) {
    // W is the candidate's inverse proposal density. M is the number of
    // samples represented by its source reservoir. Jacobian is the spatial
    // re-use correction from the source pixel to the current pixel.
    return candidate.luminance * (1.0f / candidate.pdf) * candidate.m *
        candidate.jacobian;
}

bool validJacobian(float cosNew, float cosOld, float oldDistance,
                   float newDistance, bool sky, float& result) {
    if (sky) {
        result = 1.0f;
        return true;
    }
    if (!finite(cosNew) || !finite(cosOld) || !finite(oldDistance) ||
        !finite(newDistance) || cosNew <= 0.0f || cosOld <= 0.0f ||
        oldDistance <= 0.0f || newDistance <= 0.0f) {
        return false;
    }
    result = (cosNew / cosOld) * (oldDistance * oldDistance) /
        (newDistance * newDistance);
    return finite(result) && result >= kMinJacobian && result <= kMaxJacobian;
}

bool validCandidate(const Candidate& candidate) {
    return finite(candidate.luminance) && candidate.luminance >= 0.0f &&
        finite(candidate.pdf) && candidate.pdf > 0.0f &&
        finite(candidate.m) && candidate.m > 0.0f && candidate.m <= kMaxM &&
        finite(candidate.jacobian) && candidate.jacobian >= kMinJacobian &&
        candidate.jacobian <= kMaxJacobian && finite(candidate.age) &&
        candidate.age >= 0.0f && candidate.age <= kMaxAge;
}

// xorshift is sufficient here: the test needs repeatability, not a statistical
// or cryptographic generator.
std::uint32_t next(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

float unit(std::uint32_t& state) {
    return static_cast<float>(next(state) >> 8) / 16777216.0f;
}

bool combine(Reservoir& reservoir, const Candidate& candidate,
             std::uint32_t& randomState) {
    if (!validCandidate(candidate)) {
        return false;
    }
    const float weight = luminanceWeight(candidate);
    if (!finite(weight) || weight < 0.0f) {
        return false;
    }
    const float oldSum = reservoir.sum;
    const float newSum = oldSum + weight;
    if (!finite(newSum)) {
        return false;
    }
    // Normalize using the full count. Scale the reconstructed sum with M
    // so the capped reservoir represents exactly the same estimate.
    const float count = reservoir.m + candidate.m;
    reservoir.m = std::min(kMaxM, count);
    reservoir.sum = newSum * (reservoir.m / count);
    if (!reservoir.hasSample || (newSum > 0.0f && unit(randomState) < weight / newSum)) {
        reservoir.selected = candidate;
        reservoir.hasSample = true;
    }
    return true;
}

float finalW(const Reservoir& reservoir) {
    if (!reservoir.hasSample || reservoir.m <= 0.0f ||
        reservoir.selected.luminance <= 0.0f) {
        return 0.0f;
    }
    return reservoir.sum / (reservoir.m * reservoir.selected.luminance);
}

int failures = 0;

#define CHECK(condition, ...) do { \
    const bool ok = (condition); \
    std::printf("%s ", ok ? "PASS" : "FAIL"); \
    std::printf(__VA_ARGS__); \
    std::printf("\n"); \
    if (!ok) { ++failures; } \
} while (false)

void testInitialInversePdf() {
    Candidate candidate{2.0f, 0.25f, 1.0f, 1.0f, 0.0f, false};
    Reservoir reservoir;
    std::uint32_t randomState = 1u;
    CHECK(combine(reservoir, candidate, randomState), "initial candidate accepted");
    CHECK(std::fabs(reservoir.sum - 8.0f) < 1e-6f,
          "initial W=1/pdf and weight=L*W: %.6f", reservoir.sum);
    CHECK(std::fabs(finalW(reservoir) - 4.0f) < 1e-6f,
          "single sample final W=1/pdf: %.6f", finalW(reservoir));
}

void testAnalyticUnbiasedCombine() {
    Candidate a{2.0f, 0.5f, 1.0f, 1.0f, 0.0f, false};
    Candidate b{1.0f, 0.25f, 1.0f, 1.0f, 0.0f, false};
    Reservoir reservoir;
    std::uint32_t randomState = 0x12345678u;
    combine(reservoir, a, randomState);
    combine(reservoir, b, randomState);
    // The selected sample changes, but L_selected * W_final is exactly
    // sum(weight)/M. This is the analytic unbiased-reservoir identity.
    const float estimate = reservoir.selected.luminance * finalW(reservoir);
    const float expected = (2.0f / 0.5f + 1.0f / 0.25f) / 2.0f;
    CHECK(std::fabs(estimate - expected) < 1e-5f,
          "analytic combine estimate %.6f == %.6f", estimate, expected);
    CHECK(reservoir.m == 2.0f, "two candidates represent M=2: %.1f", reservoir.m);
}

void testMCapDoesNotDimSum() {
    Candidate old{1.0f, 1.0f, 20.0f, 1.0f, 20.0f, false};
    Candidate fresh{3.0f, 0.5f, 4.0f, 1.0f, 0.0f, false};
    Reservoir reservoir;
    std::uint32_t randomState = 7u;
    combine(reservoir, old, randomState);
    combine(reservoir, fresh, randomState);
    CHECK(reservoir.m == kMaxM, "M is capped at 20: %.1f", reservoir.m);
    CHECK(std::fabs(reservoir.sum - 44.0f * (20.0f / 24.0f)) < 1e-5f,
          "cap preserves normalized estimate: %.6f", reservoir.sum);
    CHECK(std::fabs(reservoir.selected.luminance * finalW(reservoir) - 44.0f / 24.0f) <
              1e-5f,
          "capped estimate keeps sum/M: %.6f", reservoir.selected.luminance *
              finalW(reservoir));
}

void testSingleCandidateResolve() {
    constexpr float pi = 3.14159265359f;
    constexpr float cosine = 0.625f;
    constexpr float exposure = 2.5f;
    constexpr float albedo[] = {0.25f, 0.5f, 0.75f};
    constexpr float incoming[] = {1.0f, 0.25f, 0.125f};
    constexpr float direct[] = {0.25f, 0.375f, 0.5f};
    std::uint32_t seed = 33u;
    Reservoir r;
    const float pdf = cosine / pi;
    const Candidate sample{0.4f, pdf, 1.0f, 1.0f, 0.0f, false};
    CHECK(combine(r, sample, seed), "single visible sample accepted");
    for (int c = 0; c < 3; ++c) {
        const float input = exposure * (direct[c] + albedo[c] * incoming[c]);
        const float light = incoming[c] * exposure;
        const float factor = albedo[c] * (cosine / pi) * light;
        const float residual = input - factor / pdf;
        const float output = residual + factor * finalW(r);
        CHECK(std::fabs(residual - direct[c] * exposure) < 1e-5f,
              "direct remainder at channel %d", c);
        CHECK(std::fabs(output - input) < 1e-5f, "single resolve at channel %d", c);
    }
}

void testJacobianAndSky() {
    float jacobian = 0.0f;
    CHECK(validJacobian(0.5f, 0.5f, 2.0f, 2.0f, false, jacobian) &&
              std::fabs(jacobian - 1.0f) < 1e-6f,
          "equal geometry has Jacobian 1: %.6f", jacobian);
    CHECK(validJacobian(0.5f, 0.25f, 2.0f, 2.0f, false, jacobian) &&
              std::fabs(jacobian - 2.0f) < 1e-6f,
          "cosine ratio is included: %.6f", jacobian);
    CHECK(validJacobian(0.5f, 0.5f, 2.0f, 2.0f, true, jacobian) &&
              jacobian == 1.0f, "sky Jacobian is exactly 1: %.6f", jacobian);
    CHECK(!validJacobian(0.01f, 1.0f, 1.0f, 1.0f, false, jacobian),
          "Jacobian below .1 is rejected");
    CHECK(!validJacobian(1.0f, 0.01f, 1.0f, 1.0f, false, jacobian),
          "Jacobian above 10 is rejected");
    CHECK(!validJacobian(0.0f, 1.0f, 1.0f, 1.0f, false, jacobian),
          "back-facing new sample is rejected");
}

void testAgeAndInvalidCandidates() {
    std::uint32_t randomState = 3u;
    Reservoir reservoir;
    CHECK(!combine(reservoir, Candidate{1.0f, 1.0f, 1.0f, 1.0f, 21.0f, false},
                   randomState), "sample older than 20 frames is rejected");
    CHECK(!combine(reservoir, Candidate{1.0f, 0.0f, 1.0f, 1.0f, 0.0f, false},
                   randomState), "zero pdf is rejected");
    CHECK(!combine(reservoir, Candidate{1.0f, 1.0f, 0.0f, 1.0f, 0.0f, false},
                   randomState), "zero M is rejected");
    CHECK(!combine(reservoir,
                   Candidate{std::numeric_limits<float>::infinity(), 1.0f, 1.0f,
                             1.0f, 0.0f, false},
                   randomState), "non-finite luminance is rejected");
    CHECK(reservoir.sum == 0.0f && !reservoir.hasSample,
          "invalid candidates do not mutate reservoir");
}

} // namespace

int main() {
    testInitialInversePdf();
    testAnalyticUnbiasedCombine();
    testMCapDoesNotDimSum();
    testSingleCandidateResolve();
    testJacobianAndSky();
    testAgeAndInvalidCandidates();
    std::printf("%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
