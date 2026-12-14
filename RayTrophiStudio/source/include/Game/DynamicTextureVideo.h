#pragma once

#include "Game/DynamicTextureFrames.h"
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <shlwapi.h>
#include <wrl/client.h>
#pragma comment(lib, "shlwapi.lib")
#pragma comment(lib, "mfplat.lib")
#pragma comment(lib, "mf.lib")
#pragma comment(lib, "mfreadwrite.lib")
#pragma comment(lib, "mfuuid.lib")
#pragma comment(lib, "ole32.lib")
#endif

namespace Game {
#ifdef _WIN32
namespace VideoDetail {
using Microsoft::WRL::ComPtr;

struct Session {
    const HRESULT com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool ready = (SUCCEEDED(com) || com == RPC_E_CHANGED_MODE) &&
                       SUCCEEDED(MFStartup(MF_VERSION));

    ~Session() {
        if (ready) {
            MFShutdown();
        }
        if (SUCCEEDED(com)) {
            CoUninitialize();
        }
    }
};

// A decoder can expose a macroblock-aligned surface (e.g. 320 x 192)
// for a 320 x 180 movie. Keep the surface pitch separate from the visible area.
struct Region {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

inline Region visibleRegion(IMFMediaType* type, int width, int height) {
    for (const GUID* key : {&MF_MT_MINIMUM_DISPLAY_APERTURE, &MF_MT_GEOMETRIC_APERTURE}) {
        MFVideoArea area{};
        UINT32 bytes = 0;
        if (FAILED(type->GetBlob(*key, reinterpret_cast<UINT8*>(&area), sizeof(area), &bytes)) ||
            bytes != sizeof(area)) {
            continue;
        }
        const int x = area.OffsetX.value;
        const int y = area.OffsetY.value;
        const int w = area.Area.cx;
        const int h = area.Area.cy;
        if (x >= 0 && y >= 0 && w > 0 && h > 0 && w <= width - x && h <= height - y) {
            return {x, y, w, h};
        }
    }
    return {0, 0, width, height};
}

inline bool appendFrame(IMFSample* sample, DynamicTextureFrames& clip, LONG stride,
                        const Region& region, int surfaceWidth, int surfaceHeight) {
    ComPtr<IMFMediaBuffer> buffer;
    if (FAILED(sample->ConvertToContiguousBuffer(&buffer))) {
        return false;
    }
    const auto offset = clip.pixels.size();
    clip.pixels.resize(offset + clip.frameBytes());
    ComPtr<IMF2DBuffer> surface;
    BYTE* top = nullptr;
    if (SUCCEEDED(buffer.As(&surface))) {
        if (FAILED(surface->Lock2D(&top, &stride))) {
            return false;
        }
    } else {
        DWORD length = 0;
        if (FAILED(buffer->Lock(&top, nullptr, &length))) {
            return false;
        }
        const auto pitch = stride < 0 ? -static_cast<long long>(stride) : stride;
        if (pitch < surfaceWidth * 4 || pitch * surfaceHeight > length) {
            buffer->Unlock();
            return false;
        }
        if (stride < 0) {
            top += pitch * (surfaceHeight - 1);
        }
    }
    top += static_cast<std::ptrdiff_t>(region.y) * stride + region.x * 4;
    auto* dest = clip.pixels.data() + offset;
    for (int y = 0; y < clip.height; ++y) {
        const BYTE* src = top + static_cast<std::ptrdiff_t>(y) * stride;
        for (int x = 0; x < clip.width; ++x, src += 4, dest += 4) {
            dest[0] = src[2];
            dest[1] = src[1];
            dest[2] = src[0];
            dest[3] = 255;
        }
    }
    return SUCCEEDED(surface ? surface->Unlock2D() : buffer->Unlock());
}
} // namespace VideoDetail
#endif

inline bool decodeDynamicVideo(const std::vector<std::uint8_t>& data, std::size_t budget,
                               int maxFrames, int maxSide, DynamicTextureFrames& output,
                               std::string& error) {
#ifndef _WIN32
    error = "dynamic_texture_media_unsupported";
    return false;
#else
    using VideoDetail::ComPtr;
    error = "dynamic_texture_media_decode";
    VideoDetail::Session session;
    if (!session.ready) {
        return false;
    }
    // Decode the exact bytes checked by the scene-relative media loader.
    ComPtr<IStream> stream;
    stream.Attach(SHCreateMemStream(data.data(), static_cast<UINT>(data.size())));
    ComPtr<IMFByteStream> bytes;
    ComPtr<IMFAttributes> attrs;
    ComPtr<IMFSourceReader> reader;
    ComPtr<IMFMediaType> rgb;
    constexpr DWORD video = MF_SOURCE_READER_FIRST_VIDEO_STREAM;
    if (!stream || FAILED(MFCreateMFByteStreamOnStream(stream.Get(), &bytes))) {
        return false;
    }
    // An in-memory stream has no file extension for the source resolver.
    ComPtr<IMFAttributes> metadata;
    if (SUCCEEDED(bytes.As(&metadata))) {
        metadata->SetString(MF_BYTESTREAM_CONTENT_TYPE, L"video/mp4");
    }
    if (FAILED(MFCreateAttributes(&attrs, 1)) ||
        FAILED(attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE)) ||
        FAILED(MFCreateSourceReaderFromByteStream(bytes.Get(), attrs.Get(), &reader)) ||
        FAILED(reader->SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS, FALSE)) ||
        FAILED(reader->SetStreamSelection(video, TRUE)) ||
        FAILED(MFCreateMediaType(&rgb)) ||
        FAILED(rgb->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video)) ||
        FAILED(rgb->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32)) ||
        FAILED(reader->SetCurrentMediaType(video, nullptr, rgb.Get()))) {
        return false;
    }

    ComPtr<IMFMediaType> native;
    UINT32 nativeWidth = 0, nativeHeight = 0;
    VideoDetail::Region source;
    if (SUCCEEDED(reader->GetNativeMediaType(video, 0, &native)) &&
        SUCCEEDED(MFGetAttributeSize(native.Get(), MF_MT_FRAME_SIZE, &nativeWidth, &nativeHeight)) &&
        nativeWidth <= static_cast<UINT32>(maxSide) &&
        nativeHeight <= static_cast<UINT32>(maxSide)) {
        source = VideoDetail::visibleRegion(native.Get(), nativeWidth, nativeHeight);
    }
    DynamicTextureFrames clip;
    LONGLONG first = 0;
    double lastDuration = 0;
    for (int reads = 0; reads < maxFrames * 4; ++reads) {
        DWORD flags = 0;
        LONGLONG pts = 0;
        ComPtr<IMFSample> sample;
        if (FAILED(reader->ReadSample(video, 0, nullptr, &flags, &pts, &sample)) ||
            (flags & MF_SOURCE_READERF_ERROR)) {
            return false;
        }
        if (sample) {
            ComPtr<IMFMediaType> type;
            UINT32 w = 0, h = 0;
            GUID subtype{};
            if (FAILED(reader->GetCurrentMediaType(video, &type)) ||
                FAILED(type->GetGUID(MF_MT_SUBTYPE, &subtype)) || subtype != MFVideoFormat_RGB32 ||
                FAILED(MFGetAttributeSize(type.Get(), MF_MT_FRAME_SIZE, &w, &h))) {
                return false;
            }
            if (!w || !h || w > static_cast<UINT32>(maxSide) || h > static_cast<UINT32>(maxSide) ||
                clip.ends.size() >= static_cast<std::size_t>(maxFrames)) {
                error = "dynamic_texture_invalid_frames";
                return false;
            }
            const int width = static_cast<int>(w);
            const int height = static_cast<int>(h);
            auto region = VideoDetail::visibleRegion(type.Get(), width, height);
            if (region.width == width && region.height == height &&
                source.width > 0 && source.height > 0 &&
                source.x + source.width <= width && source.y + source.height <= height) {
                region = source;
            }
            if (clip.width && (clip.width != region.width || clip.height != region.height)) {
                error = "dynamic_texture_invalid_frames";
                return false;
            }
            clip.width = region.width;
            clip.height = region.height;
            if (clip.frameBytes() > budget - clip.pixels.size()) {
                error = "dynamic_texture_media_budget";
                return false;
            }
            const LONG stride = static_cast<LONG>(
                MFGetAttributeUINT32(type.Get(), MF_MT_DEFAULT_STRIDE, w * 4));
            if (!VideoDetail::appendFrame(sample.Get(), clip, stride, region, width, height)) {
                return false;
            }
            if (clip.ends.empty()) {
                first = pts;
            }
            const double start = (static_cast<double>(pts) - first) / 10000000.0;
            if (!clip.ends.empty()) {
                if (start <= clip.ends.back()) {
                    return false;
                }
                lastDuration = start - clip.ends.back();
            }
            // Store starts until EOF, then shift them to exclusive frame ends.
            clip.ends.push_back(start);
            LONGLONG duration = 0;
            if (SUCCEEDED(sample->GetSampleDuration(&duration)) && duration > 0) {
                lastDuration = duration / 10000000.0;
            }
        }
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) {
            if (clip.ends.empty()) {
                return false;
            }
            clip.ends.push_back(clip.ends.back() + (lastDuration > 0 ? lastDuration : 1.0 / 30));
            clip.ends.erase(clip.ends.begin());
            output = std::move(clip);
            error.clear();
            return true;
        }
    }
    return false;
#endif
}
} // namespace Game
