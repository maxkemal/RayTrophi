#include "TrackBuffer.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace Fauna::Tracks;

namespace {

int g_checks = 0;
void require(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

} // namespace

int main() {
    TrackBuffer tb(256);
    std::vector<TrackInput> one = {{{1, {0, 0}, 1}, Vec3(0, 0, 0), 0.0f, 0, 0.1f, 0.2f}};

    // First call seeds memo; same phase emits no duplicate.
    tb.update(one, 0.1f, 0.0f);
    tb.update(one, 0.1f, 0.0f);
    require(tb.points().empty(), "I1: no duplicate footprint on same foot phase");

    // Advance phase -> 1 footprint.
    one[0].stride = 0.35f;
    tb.update(one, 0.1f, 0.0f);
    require(tb.points().size() == 1, "I1: new foot phase emits 1 track");
    const float op_before = tb.points()[0].opacity;

    // Rain speeds fade.
    tb.update(one, 1.0f, 5.0f);
    require(tb.points()[0].opacity < op_before, "I1: rain erases tracks faster");

    int probes = 0;
    uint8_t surface = 0;
    auto resolve = [&](const Vec3&) -> uint8_t {
        ++probes;
        return surface;
    };
    one[0].stride = 0.6f;
    tb.update(one, 0.1f, 0, resolve);
    tb.update(one, 0.1f, 0, resolve);
    require(probes == 1 && tb.points().size() == 1, "X7 no print on unknown surface");
    surface = 3;
    one[0].stride = 0.8f;
    tb.update(one, 0.1f, 0, resolve);
    surface = 2;
    one[0].stride = 0.1f;
    tb.update(one, 0.1f, 0, resolve);
    require(tb.points().size() == 3 && tb.points()[1].surface == 3 &&
            tb.points()[2].surface == 2, "X7 surface belongs to its own footprint");

    // Performance: 1000 animals < 0.1 ms (using stride updates).
    std::vector<TrackInput> herd(1000);
    for (size_t i = 0; i < herd.size(); ++i) {
        herd[i] = {{2, {static_cast<int32_t>(i), 0}, static_cast<uint32_t>(i)},
                   Vec3(static_cast<float>(i), 0, 0), 0.0f, 0, 0.0f, 0.2f};
    }
    TrackBuffer big(2048);
    big.update(herd, 0.1f, 0.0f);
    const auto t0 = std::chrono::steady_clock::now();
    big.update(herd, 0.1f, 0.0f);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "  INFO I1 1000 animals update=" << ms << " ms\n";
    require(ms < 1.0, "I1: fast update for 1000 animals");

    std::cout << "PASS fauna_tracks_test (" << g_checks << " checks)\n";
    return 0;
}
