#pragma once

#include "json.hpp"
#include <filesystem>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace audio {
struct WaterVoiceTarget;
std::string pathUtf8(const std::filesystem::path& path);

// Main-thread authoring service. The device callback belongs exclusively to miniaudio.
// No scene geometry, renderer, UI or Python objects enter that callback.
class AudioService {
public:
    AudioService();
    ~AudioService();
    AudioService(const AudioService&) = delete;
    AudioService& operator=(const AudioService&) = delete;

    nlohmann::json invoke(const std::string& operation, const nlohmann::json& params);
    bool hasPreparedCue(std::string_view id) const noexcept;
    nlohmann::json snapshot() const;
    // Read-only view of the live document, for per-tick readers that would
    // otherwise deep-copy everything (snapshot()) to look at one section.
    // Valid only until the next invoke/restore/clear: do not hold it across
    // a call that may author the document.
    const nlohmann::json& document() const;
    void restore(const nlohmann::json& data, const std::filesystem::path& base = {});
    nlohmann::json save(const std::filesystem::path& project) const;
    void clear();
    void listener(float x, float y, float z, float dx, float dy, float dz,
                  float ux, float uy, float uz);
    void resolvedPose(const std::string& id, const nlohmann::json& position,
                      const nlohmann::json& direction, bool valid);
    void tickReactions(float windMps, float rain);
    // Falls and rapids (W6b, AudioWaterVoices.h): what should be heard now.
    // Silent while the transport is paused or an asset is being auditioned.
    bool generatedBusy(unsigned slot = 0) const;
    bool playGenerated(std::vector<float> mono48k, unsigned slot = 0);
    void stopGenerated();
    void tickWater(const std::vector<WaterVoiceTarget>& targets);
    void syncTransport(double seconds, bool playing);
    bool transportPaused() const;
    void acousticPreviewResult(const std::string& id, const nlohmann::json& report);
    void tickThunder();
    void resetThunder();
    void invalidateSignal(const std::string& key);
    std::uint64_t generation() const;
    // Bumped by every authoring operation (isAuthoring), restore and clear:
    // "the document may differ from what you last read". generation() only
    // moves on restore/clear and also keys bakes and history jobs, so per-tick
    // consumers that cache document content must watch this one instead.
    std::uint64_t documentRevision() const;
    static bool isAuthoring(const std::string& operation);
    static const std::vector<std::string>& operations();
    static std::vector<std::string> parameters(const std::string& operation);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace audio
