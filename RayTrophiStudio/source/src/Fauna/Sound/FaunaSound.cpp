#include "FaunaSound.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace Fauna::Sound {

const char* clipStem(Kind kind) {
    switch (kind) {
        case Kind::Cricket: return "cricket";
        case Kind::GnatBuzz: return "gnat";
        case Kind::DeerBellow: return "deer";
        case Kind::HareRustle: return "hare_rustle";
        case Kind::SparrowChirp: return "sparrow";
        case Kind::CrowCaw: return "crow";
        case Kind::HawkCry: return "hawk";
        case Kind::OwlHoot: return "owl";
        case Kind::WolfHowl: return "wolf";
        case Kind::BeeBuzz: return "bee";
        case Kind::StepSnow: return "step_snow";
        case Kind::StepGrass: return "step_grass";
        case Kind::StepStone: return "step_stone";
        case Kind::Silent: break;
    }
    return nullptr;
}

Kind kindFromName(std::string_view name) {
    if (name == "cricket") return Kind::Cricket;
    if (name == "gnat" || name == "gnat_buzz") return Kind::GnatBuzz;
    if (name == "deer" || name == "deer_bellow") return Kind::DeerBellow;
    if (name == "hare_rustle") return Kind::HareRustle;
    if (name == "sparrow" || name == "sparrow_chirp") return Kind::SparrowChirp;
    if (name == "crow" || name == "crow_caw") return Kind::CrowCaw;
    if (name == "hawk" || name == "hawk_cry") return Kind::HawkCry;
    if (name == "owl" || name == "owl_hoot") return Kind::OwlHoot;
    if (name == "wolf" || name == "wolf_howl") return Kind::WolfHowl;
    if (name == "bee" || name == "bee_buzz") return Kind::BeeBuzz;
    if (name == "step_snow") return Kind::StepSnow;
    if (name == "step_grass") return Kind::StepGrass;
    if (name == "step_stone") return Kind::StepStone;
    return Kind::Silent;
}

std::vector<ActiveVoice> selectVoices(std::span<const Emitter> emitters, const Vec3& listener,
                                      float max_distance_m) {
    std::vector<ActiveVoice> out;
    out.reserve(kMaxVoices);
    const float max_d = std::max(1.0f, max_distance_m);

    for (const Emitter& e : emitters) {
        if (e.kind == Kind::Silent || e.intensity <= 0.0f) {
            continue;
        }
        const float dx = e.at.x - listener.x;
        const float dy = e.at.y - listener.y;
        const float dz = e.at.z - listener.z;
        const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (d >= max_d) {
            continue;
        }
        const float att = 1.0f - (d / max_d);
        const float gain = std::clamp(e.intensity * att * att, 0.0f, 1.0f);
        if (gain > 1e-4f) {
            out.push_back({e.at, e.kind, gain, e.pitch, e.seed});
        }
    }

    std::sort(out.begin(), out.end(), [](const ActiveVoice& a, const ActiveVoice& b) {
        if (a.gain != b.gain) {
            return a.gain > b.gain;
        }
        return a.seed < b.seed;
    });
    if (out.size() > kMaxVoices) {
        out.resize(kMaxVoices);
    }
    return out;
}

std::vector<float> readWav(std::span<const uint8_t> bytes) {
    const auto tag = [&](size_t at, const char* id) { return std::memcmp(bytes.data() + at, id, 4) == 0; };
    const auto u16 = [&](size_t at) { return uint32_t(bytes[at]) | uint32_t(bytes[at + 1]) << 8; };
    const auto u32 = [&](size_t at) { return u16(at) | u16(at + 2) << 16; };
    if (bytes.size() < 12 || !tag(0, "RIFF") || !tag(8, "WAVE")) return {};
    bool format = false;
    for (size_t at = 12; bytes.size() - at >= 8;) {
        const size_t body = at + 8;
        const size_t size = u32(at + 4);
        if (size > bytes.size() - body) return {};
        if (tag(at, "fmt ")) {
            format = size >= 16 && u16(body) == 1 && u16(body + 2) == 1 &&
                     u32(body + 4) == kSampleRate && u16(body + 14) == 16;
        } else if (tag(at, "data")) {
            if (!format) return {};
            std::vector<float> out(size / 2);
            for (size_t i = 0; i < out.size(); ++i)
                out[i] = float(static_cast<int16_t>(u16(body + i * 2))) / 32768.0f;
            return out;
        }
        const size_t step = size + (size & 1);
        if (step >= bytes.size() - body) return {};
        at = body + step;
    }
    return {};
}

std::vector<float> renderClip(std::span<const float> clip, Kind kind, float gain, float pitch,
                              float distance_m) {
    if (clip.size() < 2 || !(gain > 0.0f)) return {};
    const double rate = std::clamp(std::isfinite(pitch) ? double(pitch) : 1.0, 0.5, 2.0);
    std::vector<float> out(size_t(double(clip.size() - 1) / rate) + 1);
    // Air takes the high end first: about 16 kHz close by, 2.5 kHz at 60 m.
    const float far = std::clamp(distance_m / 60.0f, 0.0f, 1.0f);
    const float cutoff = 16000.0f * std::pow(2500.0f / 16000.0f, far);
    const float keep = std::exp(-6.2831853f * cutoff / float(kSampleRate));
    // A swarm passes by, a call starts at once.
    const bool drone = kind == Kind::BeeBuzz || kind == Kind::GnatBuzz || kind == Kind::Cricket;
    const float fade = std::min(drone ? 0.4f * kSampleRate : 0.005f * kSampleRate, float(out.size()) * 0.4f);
    float low = 0.0f;
    for (size_t i = 0; i < out.size(); ++i) {
        const double at = double(i) * rate;
        const size_t k = std::min(size_t(at), clip.size() - 2);
        const float s = clip[k] + (clip[k + 1] - clip[k]) * float(at - double(k));
        low = s + (low - s) * keep;
        const float edge = std::min(float(i), float(out.size() - 1 - i)) / std::max(1.0f, fade);
        const float env = edge < 1.0f ? edge * edge * (3.0f - 2.0f * edge) : 1.0f;
        out[i] = std::clamp(low * gain * env, -kPeakCeiling, kPeakCeiling);
    }
    return out;
}

} // namespace Fauna::Sound
