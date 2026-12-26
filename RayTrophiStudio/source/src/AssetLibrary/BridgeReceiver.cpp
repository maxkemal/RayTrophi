#include "AssetLibrary/BridgeReceiver.h"

#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <string_view>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#endif

namespace AssetLibrary
{
    namespace
    {
        constexpr std::size_t kMaxBridgePayloadBytes = 4u * 1024u * 1024u;

        std::string toLowerAscii(std::string_view text)
        {
            std::string out;
            out.reserve(text.size());
            for (const char ch : text)
            {
                out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
            }
            return out;
        }

        std::string trimAscii(std::string_view text)
        {
            std::size_t begin = 0;
            while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])))
            {
                ++begin;
            }
            std::size_t end = text.size();
            while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])))
            {
                --end;
            }
            return std::string(text.substr(begin, end - begin));
        }

        bool parseDimMetres(const nlohmann::json& val, double& outMetres)
        {
            if (val.is_number())
            {
                const double v = val.get<double>();
                if (std::isfinite(v) && v > 0.0)
                {
                    outMetres = v;
                    return true;
                }
                return false;
            }
            if (!val.is_string())
            {
                return false;
            }
            const std::string trimmed = trimAscii(val.get<std::string>());
            if (trimmed.empty())
            {
                return false;
            }
            double num = 0.0;
            const char* first = trimmed.data();
            const char* last = first + trimmed.size();
            const auto [ptr, ec] = std::from_chars(first, last, num);
            if (ec != std::errc() || ptr == first || !std::isfinite(num) || num <= 0.0)
            {
                return false;
            }
            const std::string suffix = toLowerAscii(
                trimAscii(std::string_view(ptr, static_cast<std::size_t>(last - ptr))));
            double scale = 1.0;
            if (suffix == "mm")
            {
                scale = 0.001;
            }
            else if (suffix == "cm")
            {
                scale = 0.01;
            }
            else if (suffix == "km")
            {
                scale = 1000.0;
            }
            else if (!suffix.empty() && suffix != "m")
            {
                return false;
            }
            outMetres = num * scale;
            return true;
        }

        void assignComponentTexture(const std::string& typeRaw, const std::string& path, AssetTextures& tex)
        {
            if (path.empty())
            {
                return;
            }
            const std::string t = toLowerAscii(trimAscii(typeRaw));
            if (t == "albedo" || t == "diffuse" || t == "basecolor")
            {
                if (tex.albedo.empty())
                {
                    tex.albedo = path;
                }
            }
            else if (t == "normal" || t == "normalbump")
            {
                if (tex.normal.empty())
                {
                    tex.normal = path;
                }
            }
            else if (t == "roughness")
            {
                if (tex.roughness.empty())
                {
                    tex.roughness = path;
                }
            }
            else if (t == "ao" || t == "ambientocclusion")
            {
                if (tex.ao.empty())
                {
                    tex.ao = path;
                }
            }
            else if (t == "displacement" || t == "height")
            {
                if (tex.displacement.empty())
                {
                    tex.displacement = path;
                }
            }
            else if (t == "opacity" || t == "alpha")
            {
                if (tex.opacity.empty())
                {
                    tex.opacity = path;
                }
            }
        }

        bool parseSingleObject(const nlohmann::json& obj, BridgeImportEvent& out)
        {
            if (!obj.is_object())
            {
                return false;
            }
            BridgeImportEvent ev;
            if (obj.contains("id") && obj["id"].is_string())
            {
                ev.id = trimAscii(obj["id"].get<std::string>());
            }
            if (obj.contains("name") && obj["name"].is_string())
            {
                ev.title = trimAscii(obj["name"].get<std::string>());
            }
            if (ev.title.empty())
            {
                ev.title = ev.id;
            }
            if (ev.id.empty() && ev.title.empty())
            {
                return false;
            }
            if (ev.id.empty())
            {
                ev.id = ev.title;
            }
            if (obj.contains("type") && obj["type"].is_string())
            {
                ev.type = toLowerAscii(trimAscii(obj["type"].get<std::string>()));
            }
            if (obj.contains("resolution") && obj["resolution"].is_string())
            {
                ev.resolution = trimAscii(obj["resolution"].get<std::string>());
            }
            if (obj.contains("activeLOD") && obj["activeLOD"].is_string())
            {
                ev.lod = trimAscii(obj["activeLOD"].get<std::string>());
            }
            if (obj.contains("meshList") && obj["meshList"].is_array())
            {
                for (const auto& entry : obj["meshList"])
                {
                    if (entry.is_object() && entry.contains("path") && entry["path"].is_string())
                    {
                        const std::string p = trimAscii(entry["path"].get<std::string>());
                        if (p.empty())
                        {
                            continue;
                        }
                        if (std::find(ev.meshPaths.begin(), ev.meshPaths.end(), p) ==
                            ev.meshPaths.end())
                        {
                            ev.meshPaths.push_back(p);
                        }
                    }
                }
                if (!ev.meshPaths.empty())
                {
                    ev.meshPath = ev.meshPaths.front();
                }
            }
            if (obj.contains("components") && obj["components"].is_array())
            {
                for (const auto& comp : obj["components"])
                {
                    if (!comp.is_object())
                    {
                        continue;
                    }
                    const std::string cType = (comp.contains("type") && comp["type"].is_string())
                        ? comp["type"].get<std::string>()
                        : std::string();
                    const std::string cPath = (comp.contains("path") && comp["path"].is_string())
                        ? trimAscii(comp["path"].get<std::string>())
                        : std::string();
                    assignComponentTexture(cType, cPath, ev.textures);
                }
            }
            if (obj.contains("meta") && obj["meta"].is_array())
            {
                for (const auto& entry : obj["meta"])
                {
                    if (!entry.is_object() || !entry.contains("key") ||
                        !entry["key"].is_string() || !entry.contains("value"))
                    {
                        continue;
                    }
                    const std::string k = toLowerAscii(entry["key"].get<std::string>());
                    if (k == "length")
                    {
                        parseDimMetres(entry["value"], ev.lengthM);
                    }
                    else if (k == "width")
                    {
                        parseDimMetres(entry["value"], ev.widthM);
                    }
                    else if (k == "height")
                    {
                        parseDimMetres(entry["value"], ev.heightM);
                    }
                }
            }
            out = std::move(ev);
            return true;
        }
    } // namespace

    BridgeReceiver::~BridgeReceiver()
    {
        stop();
    }

    bool BridgeReceiver::parseBridgePayload(
        const std::string& jsonText,
        std::vector<BridgeImportEvent>& out,
        std::string& error)
    {
        out.clear();
        error.clear();
        if (jsonText.empty())
        {
            error = "Empty Bridge payload";
            return false;
        }
        if (jsonText.size() > kMaxBridgePayloadBytes)
        {
            error = "Bridge payload exceeds 4 MiB limit";
            return false;
        }

        const nlohmann::json doc = nlohmann::json::parse(jsonText, nullptr, false);
        if (doc.is_discarded())
        {
            error = "Malformed Bridge JSON payload";
            return false;
        }
        if (doc.is_array())
        {
            for (const auto& item : doc)
            {
                BridgeImportEvent ev;
                if (parseSingleObject(item, ev))
                {
                    out.push_back(std::move(ev));
                }
            }
        }
        else if (doc.is_object())
        {
            BridgeImportEvent ev;
            if (parseSingleObject(doc, ev))
            {
                out.push_back(std::move(ev));
            }
        }
        else
        {
            error = "Bridge JSON root must be an object or array";
            return false;
        }

        if (out.empty())
        {
            error = "Bridge payload contained no valid asset entries";
            return false;
        }
        return true;
    }

    bool BridgeReceiver::start(std::uint16_t port, std::string& error)
    {
        error.clear();
        stop();
#ifdef _WIN32
        if (port < 1024u)
        {
            error = "Bridge port must be in [1024, 65535]";
            return false;
        }
        m_port.store(port);
        m_stopRequested.store(false);
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_lastError.clear();
        }
        m_thread = std::thread([this, port]() { listenLoop(port); });

        for (int i = 0; i < 40; ++i)
        {
            if (m_running.load())
            {
                return true;
            }
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                if (!m_lastError.empty())
                {
                    error = m_lastError;
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!m_running.load())
        {
            stop();
            if (error.empty())
            {
                error = "Failed to start Bridge receiver";
            }
            return false;
        }
        return true;
#else
        (void)port;
        error = "Bridge receiver is only available on Windows";
        return false;
#endif
    }

    void BridgeReceiver::stop()
    {
        m_stopRequested.store(true);
        if (m_thread.joinable())
        {
            m_thread.join();
        }
        m_running.store(false);
    }

    bool BridgeReceiver::isRunning() const
    {
        return m_running.load();
    }

    std::uint16_t BridgeReceiver::port() const
    {
        return m_port.load();
    }

    std::uint64_t BridgeReceiver::receivedCount() const
    {
        return m_receivedCount.load();
    }

    std::string BridgeReceiver::lastError() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_lastError;
    }

    void BridgeReceiver::poll(std::vector<BridgeImportEvent>& out)
    {
        out.clear();
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_pending.empty())
        {
            return;
        }
        out.swap(m_pending);
    }

    void BridgeReceiver::listenLoop(std::uint16_t listenPort)
    {
#ifdef _WIN32
        WSADATA wsaData{};
        if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0)
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_lastError = "WSAStartup failed";
            return;
        }

        const SOCKET listenSock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listenSock == INVALID_SOCKET)
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_lastError = "Failed to create Bridge listen socket";
            WSACleanup();
            return;
        }

        const BOOL reuse = TRUE;
        setsockopt(
            listenSock,
            SOL_SOCKET,
            SO_REUSEADDR,
            reinterpret_cast<const char*>(&reuse),
            static_cast<int>(sizeof(reuse)));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(listenPort);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

        if (bind(listenSock, reinterpret_cast<const sockaddr*>(&addr), static_cast<int>(sizeof(addr))) == SOCKET_ERROR)
        {
            const int errCode = WSAGetLastError();
            std::lock_guard<std::mutex> lock(m_mutex);
            m_lastError = "Failed to bind 127.0.0.1:" + std::to_string(listenPort) +
                " (WSA error " + std::to_string(errCode) + ")";
            closesocket(listenSock);
            WSACleanup();
            return;
        }

        if (listen(listenSock, 4) == SOCKET_ERROR)
        {
            const int errCode = WSAGetLastError();
            std::lock_guard<std::mutex> lock(m_mutex);
            m_lastError = "Failed to listen on Bridge socket (WSA error " + std::to_string(errCode) + ")";
            closesocket(listenSock);
            WSACleanup();
            return;
        }

        u_long nonBlocking = 1;
        ioctlsocket(listenSock, FIONBIO, &nonBlocking);
        m_running.store(true);

        while (!m_stopRequested.load())
        {
            fd_set readSet;
            FD_ZERO(&readSet);
            FD_SET(listenSock, &readSet);
            timeval tv{};
            tv.tv_sec = 0;
            tv.tv_usec = 100000; // 100 ms tick for responsive shutdown

            const int sel = select(0, &readSet, nullptr, nullptr, &tv);
            if (sel <= 0 || !FD_ISSET(listenSock, &readSet))
            {
                continue;
            }

            sockaddr_in clientAddr{};
            int clientLen = static_cast<int>(sizeof(clientAddr));
            const SOCKET client = accept(
                listenSock,
                reinterpret_cast<sockaddr*>(&clientAddr),
                &clientLen);
            if (client == INVALID_SOCKET)
            {
                continue;
            }

            // Accepted sockets inherit non-blocking mode from listenSock on Windows.
            // Switch back to blocking mode so SO_RCVTIMEO governs reads cleanly.
            u_long blocking = 0;
            ioctlsocket(client, FIONBIO, &blocking);

            const DWORD recvTimeoutMs = 5000;
            setsockopt(
                client,
                SOL_SOCKET,
                SO_RCVTIMEO,
                reinterpret_cast<const char*>(&recvTimeoutMs),
                static_cast<int>(sizeof(recvTimeoutMs)));

            std::string payload;
            char buffer[8192];
            bool overflow = false;
            for (;;)
            {
                const int n = recv(client, buffer, static_cast<int>(sizeof(buffer)), 0);
                if (n <= 0)
                {
                    break;
                }
                if (payload.size() + static_cast<std::size_t>(n) > kMaxBridgePayloadBytes)
                {
                    overflow = true;
                    break;
                }
                payload.append(buffer, static_cast<std::size_t>(n));
            }
            closesocket(client);

            if (overflow || payload.empty())
            {
                continue;
            }

            std::vector<BridgeImportEvent> parsed;
            std::string parseErr;
            if (parseBridgePayload(payload, parsed, parseErr))
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                for (auto& ev : parsed)
                {
                    m_pending.push_back(std::move(ev));
                    m_receivedCount.fetch_add(1);
                }
            }
            else
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_lastError = parseErr;
            }
        }

        m_running.store(false);
        closesocket(listenSock);
        WSACleanup();
#else
        (void)listenPort;
#endif
    }
}
