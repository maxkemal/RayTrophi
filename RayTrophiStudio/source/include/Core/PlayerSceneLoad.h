#pragma once

#include "Core/RuntimeProjectHost.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>
#include <utility>

namespace AppRuntime {

inline std::string playerScenePathKey(const std::filesystem::path& path) {
    std::error_code error;
    const auto resolved = std::filesystem::weakly_canonical(path, error);
    auto key = projectPathToUtf8(error ? path.lexically_normal() : resolved);
#ifdef _WIN32
    std::transform(key.begin(), key.end(), key.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
#endif
    return key;
}

// Thread-safe scene load telemetry shared between background worker and main UI loop.
class PlayerSceneLoad {
public:
    bool busy() const { return busy_.load(std::memory_order_acquire); }
    bool presenting() const { return presenting_.load(std::memory_order_acquire); }
    std::string stage() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return stage_;
    }
    void setDetail(std::string detail) {
        std::lock_guard<std::mutex> lock(mutex_);
        detail_ = std::move(detail);
    }
    void setPresenter(std::function<void()> presenter) {
        std::lock_guard<std::mutex> lock(mutex_);
        presenter_ = std::move(presenter);
    }

    void begin(const std::string& path) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++attempt_;
        path_ = path;
        key_ = playerScenePathKey(projectPathFromUtf8(path));
        progress_ = 0;
        state_ = "loading";
        stage_.clear();
        detail_.clear();
        error_.clear();
        stages_ = nlohmann::json::array();
        started_ = checkpoint_ = Clock::now();
        busy_.store(true, std::memory_order_release);
    }

    // Safe to call from a background worker thread: updates progress/stage under lock
    // without invoking the main-thread UI presenter.
    void checkpointAsync(int progress, std::string stage, std::string detail = {}) {
        std::lock_guard<std::mutex> lock(mutex_);
        recordStageLocked();
        progress_ = std::max(progress_, std::clamp(progress, 0, 99));
        stage_ = std::move(stage);
        detail_ = std::move(detail);
        checkpoint_ = Clock::now();
    }

    void checkpoint(int progress, std::string stage, std::string detail = {}) {
        std::function<void()> presenter;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            recordStageLocked();
            progress_ = std::max(progress_, std::clamp(progress, 0, 99));
            stage_ = std::move(stage);
            detail_ = std::move(detail);
            checkpoint_ = Clock::now();
            presenter = presenter_;
        }
        if (presenter) {
            presenting_.store(true, std::memory_order_release);
            try {
                presenter();
            } catch (...) {
                presenting_.store(false, std::memory_order_release);
                throw;
            }
            presenting_.store(false, std::memory_order_release);
        }
    }

    void finish(std::string error = {}) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != "loading") {
            return;
        }
        recordStageLocked();
        finished_ = Clock::now();
        error_ = std::move(error);
        state_ = error_.empty() ? "ready" : "failed";
        if (error_.empty()) {
            progress_ = 100;
        }
        busy_.store(false, std::memory_order_release);
    }

    nlohmann::json status() const {
        std::lock_guard<std::mutex> lock(mutex_);
        const bool is_busy = state_ == "loading";
        const double elapsed = state_ == "idle" ? 0.0 :
            milliseconds(started_, is_busy ? Clock::now() : finished_);
        return {{"attempt", attempt_}, {"state", state_}, {"path", path_}, {"key", key_},
                {"progress", progress_},
                {"stage", stage_}, {"detail", detail_}, {"elapsed_ms", elapsed},
                {"stages", stages_}, {"error", error_}};
    }

private:
    using Clock = std::chrono::steady_clock;

    static double milliseconds(Clock::time_point begin, Clock::time_point end) {
        return std::chrono::duration<double, std::milli>(end - begin).count();
    }

    void recordStageLocked() {
        if (!stage_.empty()) {
            stages_.push_back({{"stage", stage_}, {"detail", detail_},
                               {"ms", milliseconds(checkpoint_, Clock::now())}});
        }
    }

    mutable std::mutex mutex_;
    std::string path_;
    std::string key_;
    std::string state_ = "idle";
    std::string stage_;
    std::string detail_;
    std::string error_;
    nlohmann::json stages_ = nlohmann::json::array();
    int progress_ = 0;
    std::uint64_t attempt_ = 0;
    std::atomic<bool> busy_{false};
    std::atomic<bool> presenting_{false};
    Clock::time_point started_;
    Clock::time_point checkpoint_;
    Clock::time_point finished_;
    std::function<void()> presenter_;
};

inline PlayerSceneLoad& playerSceneLoad() {
    static PlayerSceneLoad load;
    return load;
}

} // namespace AppRuntime
