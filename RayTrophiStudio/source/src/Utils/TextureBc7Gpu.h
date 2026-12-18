#pragma once

// Windows cache writer only. The Vulkan reader and Android stay independent.
#include "TextureBc45Compute.h"
#include "globals.h"

#include <mutex>
#include <utility>

#ifdef _MSC_VER
#pragma comment(lib, "d3d11.lib")
#endif

namespace TextureBc7Gpu {

enum class Result { Complete, CpuFallback, KeepOriginal };

constexpr bool eligible(size_t width, size_t height) {
    // BC7 uses hardware BC views for comparison. Small levels use the CPU
    // encoder directly to avoid several readbacks for a handful of blocks.
    return width % 4 == 0 && height % 4 == 0 && width * height >= 128 * 128;
}

struct Encoder {
    std::mutex mutex;
    Microsoft::WRL::ComPtr<ID3D11Device> device;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> shader;
    bool attempted = false;
    bool reported[5]{};

    bool ready() {
        if (attempted) {
            return device && shader;
        }
        attempted = true;
        const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
        HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
                                      &level, 1, D3D11_SDK_VERSION, device.GetAddressOf(),
                                      nullptr, nullptr);
        if (SUCCEEDED(hr)) {
            hr = device->CreateComputeShader(kTextureBc45Shader, sizeof(kTextureBc45Shader),
                                              nullptr, shader.GetAddressOf());
        }
        if (FAILED(hr)) {
            SCENE_LOG_WARN("[Texture Bake] D3D11 unavailable, using CPU. HRESULT=" +
                           std::to_string(hr));
            device.Reset();
            return false;
        }
        return true;
    }

    Result failed(HRESULT hr) {
        const HRESULT status = device->GetDeviceRemovedReason();
        if (FAILED(status)) {
            shader.Reset();
            device.Reset();
        }
        SCENE_LOG_WARN("[Texture Bake] GPU failed, retrying chain on CPU. HRESULT=" +
                       std::to_string(FAILED(status) ? status : hr));
        return Result::CpuFallback;
    }

    Result color(const DirectX::Image& src, const DirectX::Image& dst, bool& retried) {
        using namespace TextureBcCompute;
        const size_t count = src.width * src.height;
        std::vector<Score> scores(count / 16);
        DirectX::ScratchImage candidates[2];
        for (UINT pass = 0; pass < 2; ++pass) {
            retried = pass != 0;
            HRESULT hr = DirectX::Compress(device.Get(), src, dst.format,
                DirectX::TEX_COMPRESS_BC7_USE_3SUBSETS, pass ? 19.0f : 1.0f, candidates[pass]);
            if (FAILED(hr)) {
                return failed(hr);
            }
            const auto* image = candidates[pass].GetImage(0, 0, 0);
            if (!image || image->format != dst.format || image->width != dst.width ||
                image->height != dst.height || image->rowPitch != dst.rowPitch ||
                image->slicePitch != scores.size() * sizeof(Score) ||
                image->slicePitch != dst.slicePitch) {
                return failed(E_FAIL);
            }
            const Parameters p{UINT(src.width), UINT(src.height), 4, pass};
            hr = run(device.Get(), shader.Get(), p, src, candidates[0].GetImages(),
                     pass ? image : nullptr, scores.data(), dst.slicePitch);
            if (FAILED(hr)) {
                return failed(hr);
            }
            uint64_t rgb = 0;
            uint64_t alpha = 0;
            bool peakOk = true;
            for (const auto& score : scores) {
                rgb += score.rgb;
                alpha += score.alpha;
                peakOk = peakOk && score.peak <= 32;
            }
            if (peakOk && rgb <= count * 3 * 10 * 10 && alpha <= count * 4 * 4) {
                std::memcpy(dst.pixels, candidates[0].GetPixels(), dst.slicePitch);
                if (pass) {
                    for (size_t i = 0; i < scores.size(); ++i) {
                        if (scores[i].alternate) {
                            std::memcpy(dst.pixels + i * 16, image->pixels + i * 16, 16);
                        }
                    }
                }
                return Result::Complete;
            }
        }
        // Never publish a lossy chain that still exceeds the quality limits.
        return Result::KeepOriginal;
    }

    Result encode(const DirectX::Image& src, const DirectX::Image& dst,
                  UINT channels, bool& retried) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!ready()) {
            return Result::CpuFallback;
        }
        if (channels == 4) {
            const auto result = color(src, dst, retried);
            if (result != Result::Complete) {
                return result;
            }
        } else {
            const TextureBcCompute::Parameters p{UINT(src.width), UINT(src.height), channels, 0};
            const HRESULT hr = TextureBcCompute::run(device.Get(), shader.Get(), p, src,
                nullptr, nullptr, dst.pixels, dst.slicePitch);
            if (FAILED(hr)) {
                return failed(hr);
            }
        }
        if (!reported[channels]) {
            reported[channels] = true;
            SCENE_LOG_INFO(std::string("[Texture Bake] D3D11 ") +
                (channels == 1 ? "BC4" : channels == 2 ? "BC5" : "BC7") + " active.");
        }
        return Result::Complete;
    }
};

inline Result tryChain(const DirectX::ScratchImage& source, DXGI_FORMAT format,
                       DirectX::ScratchImage& output) {
    const auto& meta = source.GetMetadata();
    const UINT channels = format == DXGI_FORMAT_BC4_UNORM ? 1 :
                          format == DXGI_FORMAT_BC5_UNORM ? 2 : 4;
    const bool compatible =
        (format == DXGI_FORMAT_BC4_UNORM && meta.format == DXGI_FORMAT_R8_UNORM) ||
        (format == DXGI_FORMAT_BC5_UNORM && meta.format == DXGI_FORMAT_R8G8_UNORM) ||
        (format == DXGI_FORMAT_BC7_UNORM && meta.format == DXGI_FORMAT_R8G8B8A8_UNORM) ||
        (format == DXGI_FORMAT_BC7_UNORM_SRGB && meta.format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    if (!compatible || meta.arraySize != 1 || meta.depth != 1 ||
        meta.mipLevels != source.GetImageCount()) {
        return Result::CpuFallback;
    }

    static Encoder encoder;
    DirectX::ScratchImage chain;
    if (FAILED(chain.Initialize2D(format, meta.width, meta.height, 1, meta.mipLevels))) {
        return Result::CpuFallback;
    }
    size_t gpuLevels = 0;
    size_t retries = 0;
    for (size_t i = 0; i < meta.mipLevels; ++i) {
        const auto& src = source.GetImages()[i];
        const auto& dst = chain.GetImages()[i];
        if (channels != 4 || eligible(src.width, src.height)) {
            bool retried = false;
            const auto result = encoder.encode(src, dst, channels, retried);
            if (result != Result::Complete) {
                return result;
            }
            ++gpuLevels;
            retries += retried ? 1 : 0;
            continue;
        }
        DirectX::ScratchImage scratch;
        const auto flags = src.width * src.height < 128 * 128
            ? DirectX::TEX_COMPRESS_DEFAULT : DirectX::TEX_COMPRESS_PARALLEL;
        HRESULT hr = DirectX::Compress(src, format, flags, 1.0f, scratch);
        if (hr == E_NOTIMPL) {
            hr = DirectX::Compress(src, format, DirectX::TEX_COMPRESS_DEFAULT, 1.0f, scratch);
        }
        const auto* level = scratch.GetImage(0, 0, 0);
        if (FAILED(hr) || !level || level->format != format || level->width != dst.width ||
            level->height != dst.height || level->rowPitch != dst.rowPitch ||
            level->slicePitch != dst.slicePitch) {
            return Result::CpuFallback;
        }
        std::memcpy(dst.pixels, level->pixels, dst.slicePitch);
    }
    SCENE_LOG_INFO("[Texture Bake] DXGI=" + std::to_string(format) +
                   " gpu_mips=" + std::to_string(gpuLevels) +
                   " cpu_mips=" + std::to_string(meta.mipLevels - gpuLevels) +
                   " gpu_retries=" + std::to_string(retries));
    output = std::move(chain);
    return Result::Complete;
}

} // namespace TextureBc7Gpu
