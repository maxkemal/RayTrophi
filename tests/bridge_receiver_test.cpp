#include "AssetLibrary/BridgeReceiver.h"

#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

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

namespace
{
    int fail(const std::string& msg)
    {
        std::cerr << "[FAIL] " << msg << "\n";
        return 1;
    }

    int testParsePayloads()
    {
        const std::string payload3d = R"([
            {
                "id": "wcusci3dw",
                "name": "Modular Wooden Door",
                "type": "3d",
                "resolution": "4K",
                "activeLOD": "lod0",
                "meshList": [
                    {"path": "E:/bridgeKlasoru/Downloaded/3d/3d_interior_wcusci3dw/wcusci3dw_LOD0.fbx"}
                ],
                "components": [
                    {"type": "albedo", "path": "E:/bridge/albedo.jpg"},
                    {"type": "normal", "path": "E:/bridge/normal.jpg"},
                    {"type": "roughness", "path": "E:/bridge/roughness.jpg"},
                    {"type": "ao", "path": "E:/bridge/ao.jpg"},
                    {"type": "displacement", "path": "E:/bridge/disp.jpg"},
                    {"type": "opacity", "path": "E:/bridge/opac.jpg"}
                ],
                "meta": [
                    {"key": "length", "value": "2.72m"},
                    {"key": "width", "value": "28cm"},
                    {"key": "height", "value": "3.58m"}
                ]
            }
        ])";

        std::vector<AssetLibrary::BridgeImportEvent> events;
        std::string err;
        if (!AssetLibrary::BridgeReceiver::parseBridgePayload(payload3d, events, err))
        {
            return fail("parseBridgePayload(3d) failed: " + err);
        }
        if (events.size() != 1)
        {
            return fail("Expected 1 event for 3d payload");
        }
        const auto& ev = events[0];
        if (ev.id != "wcusci3dw" || ev.title != "Modular Wooden Door" || ev.type != "3d" ||
            ev.resolution != "4K" || ev.lod != "lod0" || ev.meshPath.empty())
        {
            return fail("Unexpected 3d event fields");
        }
        if (ev.textures.albedo.empty() || ev.textures.normal.empty() ||
            ev.textures.roughness.empty() || ev.textures.ao.empty() ||
            ev.textures.displacement.empty() || ev.textures.opacity.empty())
        {
            return fail("Expected all 6 texture slots mapped");
        }
        if (ev.lengthM < 2.71 || ev.lengthM > 2.73 ||
            ev.widthM < 0.27 || ev.widthM > 0.29 ||
            ev.heightM < 3.57 || ev.heightM > 3.59)
        {
            return fail("Unexpected parsed metre dimensions");
        }

        const std::string payloadSurface = R"({
            "id": "oi3ukfp0",
            "name": "Leather",
            "type": "surface",
            "resolution": "2K",
            "components": [
                {"type": "diffuse", "path": "E:/bridge/leather_d.jpg"},
                {"type": "normalbump", "path": "E:/bridge/leather_n.jpg"}
            ]
        })";
        if (!AssetLibrary::BridgeReceiver::parseBridgePayload(payloadSurface, events, err))
        {
            return fail("parseBridgePayload(surface) failed: " + err);
        }
        if (events.size() != 1 || !events[0].meshPath.empty() ||
            events[0].textures.albedo.empty() || events[0].textures.normal.empty())
        {
            return fail("Unexpected surface event fields");
        }

        if (AssetLibrary::BridgeReceiver::parseBridgePayload("{bad json", events, err))
        {
            return fail("Expected malformed JSON to fail");
        }
        if (AssetLibrary::BridgeReceiver::parseBridgePayload("[]", events, err))
        {
            return fail("Expected empty array to fail");
        }

        const std::string payloadMulti = R"({
            "id": "ti4efc3ia",
            "name": "White Ramping Fumitory",
            "type": "3dplant",
            "meshList": [
                {"path": "E:/bridge/Var1/Var1_LOD0.fbx"},
                {"path": "E:/bridge/Var2/Var2_LOD0.fbx"},
                {"path": "E:/bridge/Var3/Var3_LOD0.fbx"},
                {"path": "E:/bridge/Var2/Var2_LOD0.fbx"}
            ]
        })";
        if (!AssetLibrary::BridgeReceiver::parseBridgePayload(payloadMulti, events, err))
        {
            return fail("parseBridgePayload(multi) failed: " + err);
        }
        if (events.size() != 1 || events[0].meshPaths.size() != 3 ||
            events[0].meshPath != "E:/bridge/Var1/Var1_LOD0.fbx" ||
            events[0].meshPaths[2] != "E:/bridge/Var3/Var3_LOD0.fbx")
        {
            return fail("Expected 3 deduplicated meshPaths for multi-variant Bridge export");
        }

        std::cout << "[PASS] BridgeReceiver payload parse tests passed.\n";
        return 0;
    }

#ifdef _WIN32
    int testLoopbackSocket()
    {
        AssetLibrary::BridgeReceiver receiver;
        std::string err;
        std::uint16_t boundPort = 0;
        for (std::uint16_t candidate = 29481; candidate < 29500; ++candidate)
        {
            if (receiver.start(candidate, err))
            {
                boundPort = candidate;
                break;
            }
        }
        if (boundPort == 0 || !receiver.isRunning())
        {
            return fail("Could not start BridgeReceiver loopback socket: " + err);
        }

        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
        {
            receiver.stop();
            return fail("WSAStartup failed in test client");
        }

        const SOCKET sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (sock == INVALID_SOCKET)
        {
            WSACleanup();
            receiver.stop();
            return fail("Failed to create test client socket");
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(boundPort);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

        if (connect(sock, reinterpret_cast<const sockaddr*>(&addr), static_cast<int>(sizeof(addr))) != 0)
        {
            closesocket(sock);
            WSACleanup();
            receiver.stop();
            return fail("Failed to connect to BridgeReceiver loopback port");
        }

        const std::string body = R"([{"id":"loop01","name":"Loopback Rock","type":"3d","components":[{"type":"albedo","path":"C:/fake/a.jpg"}]}])";
        const int sent = send(sock, body.data(), static_cast<int>(body.size()), 0);
        closesocket(sock);
        WSACleanup();
        if (sent != static_cast<int>(body.size()))
        {
            receiver.stop();
            return fail("Short send on loopback socket");
        }

        std::vector<AssetLibrary::BridgeImportEvent> received;
        for (int i = 0; i < 40; ++i)
        {
            std::vector<AssetLibrary::BridgeImportEvent> batch;
            receiver.poll(batch);
            for (auto& ev : batch)
            {
                received.push_back(std::move(ev));
            }
            if (!received.empty())
            {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }

        receiver.stop();
        if (receiver.isRunning())
        {
            return fail("Receiver still running after stop()");
        }
        if (received.size() != 1 || receiver.receivedCount() != 1 || received[0].id != "loop01")
        {
            return fail("Expected 1 loopback event 'loop01', got " + std::to_string(received.size()));
        }

        std::cout << "[PASS] BridgeReceiver loopback TCP test passed (port " << boundPort << ").\n";
        return 0;
    }
#endif
} // namespace

int main()
{
    if (testParsePayloads() != 0)
    {
        return 1;
    }
#ifdef _WIN32
    if (testLoopbackSocket() != 0)
    {
        return 1;
    }
#endif
    return 0;
}
