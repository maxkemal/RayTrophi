#pragma once

#include "TextureBc45Shader.h"

#include <d3d11.h>
#include <DirectXTex.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace TextureBcCompute {

using Microsoft::WRL::ComPtr;

struct Parameters {
    UINT width;
    UINT height;
    UINT channels;
    UINT retry;
};
static_assert(sizeof(Parameters) == 16);

struct Score {
    uint32_t rgb;
    uint32_t alpha;
    uint32_t peak;
    uint32_t alternate;
};
static_assert(sizeof(Score) == 16);

inline HRESULT view(ID3D11Device* device, const DirectX::Image& image, DXGI_FORMAT format,
                    ComPtr<ID3D11ShaderResourceView>& srv) {
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = static_cast<UINT>(image.width);
    desc.Height = static_cast<UINT>(image.height);
    desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1;
    desc.Format = format;
    desc.Usage = D3D11_USAGE_IMMUTABLE;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA data{image.pixels, static_cast<UINT>(image.rowPitch), 0};
    ComPtr<ID3D11Texture2D> texture;
    HRESULT hr = device->CreateTexture2D(&desc, &data, texture.GetAddressOf());
    if (FAILED(hr)) {
        return hr;
    }
    return device->CreateShaderResourceView(texture.Get(), nullptr, srv.GetAddressOf());
}

// Called under the encoder lock, on the same private immediate context as DirectXTex.
inline HRESULT run(ID3D11Device* device, ID3D11ComputeShader* shader, const Parameters& p,
                   const DirectX::Image& source, const DirectX::Image* first,
                   const DirectX::Image* second, void* destination, size_t bytes) {
    const UINT blocksX = (p.width + 3) / 4;
    const UINT blocksY = (p.height + 3) / 4;
    if (!destination || bytes != size_t(blocksX) * blocksY * (p.channels == 1 ? 8 : 16)) {
        return E_INVALIDARG;
    }
    std::array<ComPtr<ID3D11ShaderResourceView>, 4> views;
    HRESULT hr;
    if (first) {
        // Compare encoded bytes, with no automatic sRGB transfer function.
        hr = view(device, source, DXGI_FORMAT_R8G8B8A8_UNORM, views[1]);
        if (SUCCEEDED(hr)) {
            hr = view(device, *first, DXGI_FORMAT_BC7_UNORM, views[2]);
        }
        if (SUCCEEDED(hr) && second) {
            hr = view(device, *second, DXGI_FORMAT_BC7_UNORM, views[3]);
        }
    } else {
        hr = view(device, source, p.channels == 1 ? DXGI_FORMAT_R8_UINT : DXGI_FORMAT_R8G8_UINT,
                  views[0]);
    }
    if (FAILED(hr)) {
        return hr;
    }

    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = sizeof(Parameters);
    desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    desc.Usage = D3D11_USAGE_IMMUTABLE;
    D3D11_SUBRESOURCE_DATA init{&p, 0, 0};
    ComPtr<ID3D11Buffer> constants;
    hr = device->CreateBuffer(&desc, &init, constants.GetAddressOf());
    if (FAILED(hr)) {
        return hr;
    }
    desc.ByteWidth = static_cast<UINT>(bytes);
    desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    ComPtr<ID3D11Buffer> output;
    hr = device->CreateBuffer(&desc, nullptr, output.GetAddressOf());
    if (FAILED(hr)) {
        return hr;
    }
    D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
    uavDesc.Format = DXGI_FORMAT_R32_TYPELESS;
    uavDesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    uavDesc.Buffer.NumElements = desc.ByteWidth / 4;
    uavDesc.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
    ComPtr<ID3D11UnorderedAccessView> uav;
    hr = device->CreateUnorderedAccessView(output.Get(), &uavDesc, uav.GetAddressOf());
    if (FAILED(hr)) {
        return hr;
    }
    desc.Usage = D3D11_USAGE_STAGING;
    desc.BindFlags = desc.MiscFlags = 0;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Buffer> staging;
    hr = device->CreateBuffer(&desc, nullptr, staging.GetAddressOf());
    if (FAILED(hr)) {
        return hr;
    }

    ComPtr<ID3D11DeviceContext> context;
    device->GetImmediateContext(context.GetAddressOf());
    ID3D11ShaderResourceView* inputs[] = {
        views[0].Get(), views[1].Get(), views[2].Get(), views[3].Get()
    };
    context->CSSetShader(shader, nullptr, 0);
    context->CSSetConstantBuffers(0, 1, constants.GetAddressOf());
    context->CSSetShaderResources(0, 4, inputs);
    context->CSSetUnorderedAccessViews(0, 1, uav.GetAddressOf(), nullptr);
    context->Dispatch((blocksX + 7) / 8, (blocksY + 7) / 8, 1);
    context->ClearState();
    context->CopyResource(staging.Get(), output.Get());
    D3D11_MAPPED_SUBRESOURCE mapped{};
    hr = context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped);
    if (SUCCEEDED(hr)) {
        std::memcpy(destination, mapped.pData, bytes);
        context->Unmap(staging.Get(), 0);
        hr = device->GetDeviceRemovedReason();
    }
    return hr;
}

} // namespace TextureBcCompute
