#pragma once

#include "AssetLibrary/AssetSource.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace AssetLibrary
{
    struct BridgeImportEvent
    {
        std::string id;
        std::string title;
        std::string type;
        std::string resolution;
        std::string lod;
        std::string meshPath;
        std::vector<std::string> meshPaths;
        AssetTextures textures;
        double lengthM = 0.0;
        double widthM = 0.0;
        double heightM = 0.0;
    };

    // Localhost-only receiver for Quixel Bridge Custom Socket Export JSON payloads.
    // Binds strictly to 127.0.0.1 and queues parsed events for main-thread consumption via poll().
    class BridgeReceiver
    {
    public:
        static constexpr std::uint16_t kDefaultPort = 24981;

        BridgeReceiver() = default;
        ~BridgeReceiver();

        BridgeReceiver(const BridgeReceiver&) = delete;
        BridgeReceiver& operator=(const BridgeReceiver&) = delete;

        bool start(std::uint16_t port, std::string& error);
        void stop();

        bool isRunning() const;
        std::uint16_t port() const;
        std::uint64_t receivedCount() const;
        std::string lastError() const;

        void poll(std::vector<BridgeImportEvent>& out);

        // Pure parser helper exposed for offline verification without opening sockets.
        static bool parseBridgePayload(
            const std::string& jsonText,
            std::vector<BridgeImportEvent>& out,
            std::string& error);

    private:
        void listenLoop(std::uint16_t listenPort);

        mutable std::mutex m_mutex;
        std::thread m_thread;
        std::atomic<bool> m_stopRequested{false};
        std::atomic<bool> m_running{false};
        std::atomic<std::uint16_t> m_port{kDefaultPort};
        std::atomic<std::uint64_t> m_receivedCount{0};
        std::string m_lastError;
        std::vector<BridgeImportEvent> m_pending;
    };
}
