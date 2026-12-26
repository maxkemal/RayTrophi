#include "FaunaSound.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

using namespace Fauna::Sound;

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

int main(int argc, char** argv) {
    std::vector<Emitter> emitters = {
        {Vec3(2.0f, 0.0f, 0.0f), Kind::Silent, 1.0f, 1.0f, 1},
        {Vec3(3.0f, 0.0f, 0.0f), Kind::Cricket, 0.9f, 1.0f, 2},
        {Vec3(4.0f, 0.0f, 0.0f), Kind::GnatBuzz, 0.8f, 1.05f, 3},
        {Vec3(6.0f, 0.0f, 0.0f), Kind::DeerBellow, 1.0f, 0.95f, 4},
        {Vec3(5.0f, 0.0f, 0.0f), Kind::HareRustle, 0.85f, 1.0f, 5},
        {Vec3(7.0f, 0.0f, 0.0f), Kind::Cricket, 0.7f, 1.1f, 6},
        {Vec3(8.0f, 0.0f, 0.0f), Kind::GnatBuzz, 0.6f, 0.9f, 7},
        {Vec3(9.0f, 0.0f, 0.0f), Kind::Cricket, 0.5f, 1.2f, 8},
        {Vec3(10.0f, 0.0f, 0.0f), Kind::HareRustle, 0.4f, 1.0f, 9},
        {Vec3(11.0f, 0.0f, 0.0f), Kind::DeerBellow, 0.3f, 1.0f, 10},
    };

    const auto voices = selectVoices(emitters, Vec3(0.0f, 0.0f, 0.0f), 60.0f);
    require(voices.size() == kMaxVoices, "S2#1: capped at 8 voices");
    for (const auto& v : voices) {
        require(v.kind != Kind::Silent, "S2#1: silent butterfly excluded");
    }

    // A clip file round trip, and files that must be refused.
    const auto wav = [](uint32_t rate, uint16_t channels, const std::vector<int16_t>& pcm) {
        std::vector<uint8_t> b;
        const auto put = [&](uint32_t v, int n) { while (n--) { b.push_back(uint8_t(v)); v >>= 8; } };
        const auto id = [&](const char* s) { b.insert(b.end(), s, s + 4); };
        const uint32_t size = uint32_t(pcm.size() * 2);
        id("RIFF"); put(36 + size, 4); id("WAVE");
        id("fmt "); put(16, 4); put(1, 2); put(channels, 2); put(rate, 4); put(rate * 2 * channels, 4);
        put(2u * channels, 2); put(16, 2);
        id("data"); put(size, 4);
        for (int16_t s : pcm) put(uint16_t(s), 2);
        return b;
    };
    std::vector<int16_t> tone(48000);
    for (size_t i = 0; i < tone.size(); ++i) tone[i] = int16_t(16000.0 * std::sin(double(i) * 0.6));
    const auto file = wav(48000, 1, tone);
    const auto clip = readWav(file);
    require(clip.size() == tone.size(), "read: length");
    require(std::fabs(clip[1001] - float(tone[1001]) / 32768.0f) < 1e-6f, "read: samples");
    require(readWav(wav(44100, 1, tone)).empty(), "read: other rates refused");
    require(readWav(wav(48000, 2, tone)).empty(), "read: stereo refused");
    require(readWav({}).empty(), "read: empty");
    for (size_t cut = 0; cut < 60; ++cut)
        require(readWav(std::span<const uint8_t>(file).first(cut)).empty(), "read: truncated refused");

    const auto rms = [](const std::vector<float>& s) {
        double sum = 0;
        for (float v : s) sum += double(v) * v;
        return std::sqrt(sum / double(s.size()));
    };
    const auto t0 = std::chrono::steady_clock::now();
    const auto near = renderClip(clip, Kind::CrowCaw, 1.0f, 1.0f, 0.0f);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto away = renderClip(clip, Kind::CrowCaw, 1.0f, 1.0f, 60.0f);
    const auto high = renderClip(clip, Kind::CrowCaw, 4.0f, 2.0f, 0.0f);
    require(near.size() == clip.size(), "render: length kept at pitch 1");
    require(high.size() == clip.size() / 2, "render: pitch 2 is half as long");
    require(rms(away) < 0.7 * rms(near), "render: distance dulls the high end");
    for (const auto* s : {&near, &away, &high}) {
        require(s->front() == 0.0f && s->back() == 0.0f, "render: silent ends");
        for (float v : *s) require(std::isfinite(v) && std::fabs(v) <= kPeakCeiling, "render: ceiling");
    }
    const auto bee = renderClip(clip, Kind::BeeBuzz, 1.0f, 1.0f, 0.0f);
    require(std::fabs(bee[2400]) < 0.1f, "render: a drone fades in slowly");
    require(renderClip({}, Kind::CrowCaw, 1.0f, 1.0f, 0.0f).empty(), "render: no clip");
    require(renderClip(clip, Kind::CrowCaw, 0.0f, 1.0f, 0.0f).empty(), "render: no gain");

    // Every shipped clip loads and is not silent.
    int files = 0;
    for (int k = 1; k <= int(Kind::StepStone); ++k) {
        int found = 0;
        for (int n = 1; n <= 8 && argc > 1; ++n) {
            std::ifstream in(std::string(argv[1]) + "/" + clipStem(Kind(k)) + "_" + std::to_string(n) + ".wav",
                             std::ios::binary);
            if (!in) break;
            const std::vector<char> raw((std::istreambuf_iterator<char>(in)), {});
            const auto pcm = readWav({reinterpret_cast<const uint8_t*>(raw.data()), raw.size()});
            require(!pcm.empty() && rms(pcm) > 0.005, clipStem(Kind(k)));
            ++found;
        }
        require(argc < 2 || found >= 2, (std::string("two variations: ") + clipStem(Kind(k))).c_str());
        files += found;
    }
    std::cout << "PASS fauna_sound_test (" << g_checks << " checks, " << files << " clips, 1 s clip "
              << ms << " ms)\n";
    return 0;
}
