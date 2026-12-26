#include "TextureCompressionCache.h"
#include "ProjectManager.h"
#include "TextureBcMip.h"

#include "TextureBc7Gpu.h"
#include "TextureCacheStore.h"
#include "PlayerTextureBin.h"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace {
    namespace fs = std::filesystem;

    const char* targetSuffix(TextureCompressionTarget target) {
        switch (target) {
            case TextureCompressionTarget::BC4: return "bc4";
            case TextureCompressionTarget::BC5: return "bc5";
            case TextureCompressionTarget::BC7: return "bc7";
            default: return "raw";
        }
    }

    uint64_t hashTextureCacheIdentity(
        const Texture& tex,
        TextureType type,
        bool srgb,
        TextureCompressionTarget target,
        uint8_t sourceChannel = 0)
    {
        std::ostringstream oss;
        oss << tex.name << '|'
            << tex.width << 'x' << tex.height << '|'
            << static_cast<int>(type) << '|'
            << static_cast<int>(target) << '|'
            << static_cast<int>(sourceChannel) << '|'
            << (srgb ? 1 : 0) << '|'
            << (tex.has_alpha ? 1 : 0) << '|'
            << (tex.is_gray_scale ? 1 : 0) << '|'
            << (tex.is_hdr ? 1 : 0);

        // Managed cache entries contain a complete mip chain.
        oss << "|mip_chain_v2";

        if (!tex.name.empty()) {
            try {
                const auto mod = fs::last_write_time(tex.name).time_since_epoch().count();
                oss << '|' << mod;
            } catch (...) {
            }
        }

        return std::hash<std::string>{}(oss.str());
    }

    std::optional<fs::path> getManagedProjectTextureCacheDirectory(
        const std::string& currentProjectPath = ProjectManager::getInstance().getCurrentFilePath()) {
        if (currentProjectPath.empty()) return std::nullopt;

        fs::path projectPath(currentProjectPath);
        fs::path projectDir = projectPath.has_parent_path() ? projectPath.parent_path() : fs::current_path();
        const std::string projectKey = projectPath.lexically_normal().string();
        const uint64_t projectHash = std::hash<std::string>{}(projectKey);

        std::ostringstream projectFolder;
        projectFolder << projectPath.stem().string() << '_' << std::hex << projectHash;

        return projectDir / ".raytrophi_cache" / projectFolder.str() / "textures";
    }

    std::optional<TextureCompressedCacheCandidate> makeManagedCacheCandidate(
        const Texture& tex,
        TextureType type,
        bool srgb,
        TextureCompressionTarget target,
        uint8_t sourceChannel,
        const std::string& project = ProjectManager::getInstance().getCurrentFilePath())
    {
        if (tex.name.empty() || target == TextureCompressionTarget::None) return std::nullopt;

        const auto cacheDir = getManagedProjectTextureCacheDirectory(project);
        if (!cacheDir) return std::nullopt;

        const uint64_t identity = hashTextureCacheIdentity(tex, type, srgb, target, sourceChannel);
        std::ostringstream filename;
        filename << fs::path(tex.name).stem().string()
                 << '.'
                 << targetSuffix(target)
                 << '.'
                 << (srgb ? "srgb" : "linear")
                 << '.'
                 << std::hex << identity
                 << ".dds";

        TextureCompressedCacheCandidate candidate;
        candidate.ddsPath = *cacheDir / filename.str();
        candidate.target = target;
        candidate.srgb = srgb;
        return candidate;
    }

    DXGI_FORMAT dxgiFormatForTarget(TextureCompressionTarget target, bool srgb) {
        switch (target) {
            case TextureCompressionTarget::BC4:
                return DXGI_FORMAT_BC4_UNORM;
            case TextureCompressionTarget::BC5:
                return DXGI_FORMAT_BC5_UNORM;
            case TextureCompressionTarget::BC7:
                return srgb ? DXGI_FORMAT_BC7_UNORM_SRGB : DXGI_FORMAT_BC7_UNORM;
            default:
                return DXGI_FORMAT_UNKNOWN;
        }
    }

    std::optional<TextureCompressedCacheCandidate> findAdjacentDDSCandidate(
        const Texture& tex,
        TextureCompressionTarget target,
        bool srgb)
    {
        if (tex.name.empty() || target == TextureCompressionTarget::None) return std::nullopt;

        fs::path sourcePath(tex.name);
        fs::path ddsPath = sourcePath;
        ddsPath.replace_extension(".dds");
        if (!fs::exists(ddsPath)) return std::nullopt;

        // Validate that the adjacent DDS was actually compressed with the expected format.
        // Without this, a BC4 roughness.dds sitting next to roughness.png would be consumed
        // as a BC7 roughness texture, making the shader read .g/.b = 0.
        const DXGI_FORMAT expectedFmt = dxgiFormatForTarget(target, srgb);
        if (!TextureBcMip::validFile(ddsPath, tex.width, tex.height, expectedFmt)) {
            return std::nullopt;
        }

        TextureCompressedCacheCandidate candidate;
        candidate.ddsPath = ddsPath;
        candidate.target = target;
        candidate.srgb = srgb;
        return candidate;
    }

    // channel: 0=R, 1=G, 2=B, 3=A — must match pbr_texture_policy.glsl
    bool buildScalarSourceImage(const Texture& tex, std::vector<uint8_t>& bytes, DirectX::Image& image, uint8_t channel = 0) {
        if (tex.width <= 0 || tex.height <= 0 || tex.pixels.empty()) return false;
        const size_t pixelCount = static_cast<size_t>(tex.width) * static_cast<size_t>(tex.height);
        if (tex.pixels.size() < pixelCount) return false;
        bytes.resize(pixelCount);
        for (size_t i = 0; i < pixelCount; ++i) {
            switch (channel) {
                case 1:  bytes[i] = tex.pixels[i].g; break;
                case 2:  bytes[i] = tex.pixels[i].b; break;
                case 3:  bytes[i] = tex.pixels[i].a; break;
                default: bytes[i] = tex.pixels[i].r; break;
            }
        }

        image.width = static_cast<size_t>(tex.width);
        image.height = static_cast<size_t>(tex.height);
        image.format = DXGI_FORMAT_R8_UNORM;
        image.rowPitch = static_cast<size_t>(tex.width);
        image.slicePitch = bytes.size();
        image.pixels = bytes.data();
        return true;
    }

    // BC5: extract only RG channels (normal map XY — Z reconstructed in shader)
    bool buildNormalSourceImage(const Texture& tex, std::vector<uint8_t>& bytes, DirectX::Image& image) {
        if (tex.width <= 0 || tex.height <= 0 || tex.pixels.empty()) return false;
        const size_t pixelCount = static_cast<size_t>(tex.width) * static_cast<size_t>(tex.height);
        if (tex.pixels.size() < pixelCount) return false;
        bytes.resize(pixelCount * 2ull);
        for (size_t i = 0; i < pixelCount; ++i) {
            bytes[i * 2 + 0] = tex.pixels[i].r;
            bytes[i * 2 + 1] = tex.pixels[i].g;
        }
        image.width      = static_cast<size_t>(tex.width);
        image.height     = static_cast<size_t>(tex.height);
        image.format     = DXGI_FORMAT_R8G8_UNORM;
        image.rowPitch   = static_cast<size_t>(tex.width) * 2ull;
        image.slicePitch = bytes.size();
        image.pixels     = bytes.data();
        return true;
    }

    // srgb=true: tells DirectXTex the source data is sRGB-encoded, keeping it
    // consistent with BC7_UNORM_SRGB on the Vulkan side (prevents double-gamma shift).
    bool buildColorSourceImage(const Texture& tex, std::vector<uint8_t>& bytes, DirectX::Image& image, bool srgb) {
        if (tex.width <= 0 || tex.height <= 0 || tex.pixels.empty()) return false;
        const size_t pixelCount = static_cast<size_t>(tex.width) * static_cast<size_t>(tex.height);
        if (tex.pixels.size() < pixelCount) return false;
        bytes.resize(pixelCount * 4ull);
        for (size_t i = 0; i < pixelCount; ++i) {
            bytes[i * 4 + 0] = tex.pixels[i].r;
            bytes[i * 4 + 1] = tex.pixels[i].g;
            bytes[i * 4 + 2] = tex.pixels[i].b;
            bytes[i * 4 + 3] = tex.pixels[i].a;
        }

        image.width      = static_cast<size_t>(tex.width);
        image.height     = static_cast<size_t>(tex.height);
        image.format     = srgb ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM;
        image.rowPitch   = static_cast<size_t>(tex.width) * 4ull;
        image.slicePitch = bytes.size();
        image.pixels     = bytes.data();
        return true;
    }

    bool buildCompressedCacheFile(
        const Texture& tex,
        TextureCompressionTarget target,
        bool srgb,
        uint8_t sourceChannel,
        const fs::path& outputPath,
        std::string* outReason)
    {
        const DXGI_FORMAT targetFormat = dxgiFormatForTarget(target, srgb);
        if (targetFormat == DXGI_FORMAT_UNKNOWN || tex.is_hdr ||
            (srgb && target != TextureCompressionTarget::BC7) ||
            !TextureBcMip::layout(tex.width, tex.height, targetFormat).count) {
            if (outReason) *outReason = "Unsupported compression target.";
            return false;
        }

        std::vector<uint8_t> sourceBytes;
        DirectX::Image sourceImage{};
        bool builtSourceImage = false;
        if (target == TextureCompressionTarget::BC4) {
            builtSourceImage = buildScalarSourceImage(tex, sourceBytes, sourceImage, sourceChannel);
        } else if (target == TextureCompressionTarget::BC5) {
            builtSourceImage = buildNormalSourceImage(tex, sourceBytes, sourceImage);
        } else {
            builtSourceImage = buildColorSourceImage(tex, sourceBytes, sourceImage, srgb);
        }
        if (!builtSourceImage) {
            if (outReason) *outReason = "Texture pixels are not available for cache generation.";
            return false;
        }

        DirectX::ScratchImage mipImage;
        // Use the CPU filter for consistent linear-light colour and separate alpha.
        const auto mipFilter = static_cast<DirectX::TEX_FILTER_FLAGS>(
            DirectX::TEX_FILTER_FORCE_NON_WIC | DirectX::TEX_FILTER_SEPARATE_ALPHA |
            (srgb ? DirectX::TEX_FILTER_SRGB : DirectX::TEX_FILTER_DEFAULT));
        const HRESULT mipHr = sourceImage.width == 1 && sourceImage.height == 1
            ? mipImage.InitializeFromImage(sourceImage)
            : DirectX::GenerateMipMaps(sourceImage, mipFilter, 0, mipImage);
        if (FAILED(mipHr)) {
            if (outReason) {
                *outReason = "DirectXTex mip generation failed (HRESULT=" +
                    std::to_string(static_cast<unsigned long>(mipHr)) + ").";
            }
            return false;
        }

        // Publish only a complete chain. A failed GPU attempt leaves this empty.
        DirectX::ScratchImage compressedImage;
        const auto compress = [&](DirectX::TEX_COMPRESS_FLAGS flags) {
            return DirectX::Compress(mipImage.GetImages(), mipImage.GetImageCount(),
                                     mipImage.GetMetadata(), targetFormat, flags,
                                     1.0f, compressedImage);
        };
        HRESULT hr = S_OK;
        const auto result = TextureBc7Gpu::tryChain(mipImage, targetFormat, compressedImage);
        if (result == TextureBc7Gpu::Result::KeepOriginal) {
            const std::string reason = "BC7 quality limit after GPU retry, keeping source: " +
                                       tex.name;
            SCENE_LOG_WARN("[Texture Bake] " + reason);
            if (outReason) {
                *outReason = reason;
            }
            return false;
        }
        if (result == TextureBc7Gpu::Result::CpuFallback) {
            hr = compress(DirectX::TEX_COMPRESS_PARALLEL);
        }
        if (hr == E_NOTIMPL) {
            // DirectXTex builds without OpenMP still support the serial encoder.
            hr = compress(DirectX::TEX_COMPRESS_DEFAULT);
        }
        if (FAILED(hr)) {
            if (outReason) {
                *outReason = "DirectXTex compression failed (HRESULT=" + std::to_string(static_cast<unsigned long>(hr)) + ").";
            }
            return false;
        }

        try {
            fs::create_directories(outputPath.parent_path());
        } catch (const std::exception& e) {
            if (outReason) *outReason = "Failed to create cache directory: " + std::string(e.what());
            return false;
        }

        const HRESULT saveHr = DirectX::SaveToDDSFile(
            compressedImage.GetImages(),
            compressedImage.GetImageCount(),
            compressedImage.GetMetadata(),
            DirectX::DDS_FLAGS_NONE,
            outputPath.wstring().c_str());
        if (FAILED(saveHr)) {
            if (outReason) {
                *outReason = "Failed to save DDS cache (HRESULT=" + std::to_string(static_cast<unsigned long>(saveHr)) + ").";
            }
            return false;
        }

        if (!TextureBcMip::validFile(outputPath, tex.width, tex.height, targetFormat)) {
            if (outReason) {
                *outReason = "DDS format, size or mip chain validation failed.";
            }
            return false;
        }
        return true;
    }
}

std::optional<std::filesystem::path> getProjectTextureCacheDirectory() {
    try {
        return TextureCacheStore::root();
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

bool clearProjectTextureCache(std::string* outReason) {
    const auto cacheDir = getManagedProjectTextureCacheDirectory();
    if (!cacheDir) {
        if (outReason) *outReason = "No active saved project path is available.";
        return false;
    }

    try {
        if (!fs::exists(*cacheDir)) {
            if (outReason) *outReason = "Project cache folder does not exist yet.";
            return true;
        }
        fs::remove_all(*cacheDir);
        return true;
    } catch (const std::exception& e) {
        if (outReason) *outReason = std::string("Failed to clear project cache: ") + e.what();
        return false;
    }
}

namespace {
    namespace Store = TextureCacheStore;

    // A legacy name is eligible for adoption only once. In particular, after a
    // paint/save edit the old name must never satisfy a different pixel digest.
    fs::path adoptionRecord(fs::path legacy) {
        // The legacy DDS may already use 259 characters. The record and its
        // atomic writer's temporary suffix must both use extended Win32 paths.
        legacy += L".v3";
        const auto absolute = fs::absolute(legacy).lexically_normal().make_preferred().wstring();
        if (absolute.rfind(L"\\\\?\\", 0) == 0) {
            return absolute;
        }
        if (absolute.rfind(L"\\\\", 0) == 0) {
            return L"\\\\?\\UNC\\" + absolute.substr(2);
        }
        return L"\\\\?\\" + absolute;
    }

    bool canAdopt(const fs::path& path, const std::string& id) {
        const auto record = adoptionRecord(path);
        if (!fs::exists(record)) {
            return true;
        }
        // A moved project or a cleared shared store may still have the original DDS.
        std::ifstream input(record, std::ios::binary);
        std::string previous(64, '\0');
        return input.read(previous.data(), 64) && input.peek() == EOF && previous == id;
    }

    std::optional<TextureCompressedCacheCandidate> lookup(
        const Texture& tex, TextureType type, bool srgb, bool allowAdjacent)
    {
        const auto plan = buildTextureCompressionPlan(&tex, type);
        const auto target = plan.preferredTarget;
        const auto format = dxgiFormatForTarget(target, srgb);
        const auto id = Store::key(tex, type, srgb, plan, format);
        if (id.empty()) {
            return std::nullopt;
        }
        const auto file = Store::object(id);
        if (Store::validSeen(file, id, tex, format)) {
            return TextureCompressedCacheCandidate{file, target, srgb};
        }
        if (tex.isSaveDirty() || fs::exists(file) || fs::exists(Store::receipt(file))) {
            return std::nullopt;
        }
        auto legacy = makeManagedCacheCandidate(tex, type, srgb, target, plan.sourceChannel);
        if (legacy && fs::exists(legacy->ddsPath)) {
            if (!canAdopt(legacy->ddsPath, id)) {
                return std::nullopt;
            }
            if (Store::matchesLegacy(legacy->ddsPath, tex, format, plan.sourceChannel)) {
                return legacy;
            }
        }
        if (allowAdjacent && (target != TextureCompressionTarget::BC4 || tex.is_gray_scale)) {
            return findAdjacentDDSCandidate(tex, target, srgb);
        }
        return std::nullopt;
    }
}

std::optional<TextureCompressedCacheCandidate> findCompressedTextureCacheCandidate(
    const Texture& tex, TextureType type, bool srgb)
{
    try {
#ifdef RT_PLAYER
        std::optional<TextureCompressedCacheCandidate> embedded;
        if (PlayerTextureBin::resolve(tex, type, srgb, embedded)) {
            return embedded;
        }
#endif
        return lookup(tex, type, srgb, true);
    } catch (const std::exception&) {
        // Unavailable user profile, permissions or a concurrent cleanup: upload source.
        return std::nullopt;
    }
}

bool tryBuildProjectTextureCache(
    const std::string& project,
    const Texture& tex,
    TextureType type,
    bool srgb,
    TextureCompressedCacheCandidate& outCandidate,
    std::string* outReason)
{
    try {
        const auto plan = buildTextureCompressionPlan(&tex, type);
        const auto target = plan.preferredTarget;
        const auto format = dxgiFormatForTarget(target, srgb);
        const auto id = Store::key(tex, type, srgb, plan, format);
        if (id.empty()) {
            if (outReason) {
                *outReason = "Unsupported texture or unavailable source pixels.";
            }
            return false;
        }
        const auto file = Store::object(id);
        auto legacy = makeManagedCacheCandidate(tex, type, srgb, target, plan.sourceChannel, project);
        const bool unclaimed = legacy && fs::exists(legacy->ddsPath) &&
                               !fs::exists(adoptionRecord(legacy->ddsPath));
        // A published, verified object is immutable. Duplicate material slots
        // must not queue behind a writer when the payload is already available.
        bool hit = Store::valid(file, id, tex, format);
        std::optional<Store::WriterLock> writer;
        if (!hit) {
            writer.emplace(id);
            writer->acquireUnlessPublished(file, id, tex, format);
            // Another process or the other worker may have finished meanwhile.
            hit = !writer->ownsLock() || Store::valid(file, id, tex, format);
        }
        bool migrated = false;
        if (!hit) {
            fs::create_directories(file.parent_path());
            Store::Temporary tmp(file);
            if (legacy && !tex.isSaveDirty() && !fs::exists(file) &&
                !fs::exists(Store::receipt(file)) && fs::exists(legacy->ddsPath) &&
                canAdopt(legacy->ddsPath, id) &&
                Store::matchesLegacy(legacy->ddsPath, tex, format, plan.sourceChannel)) {
                // Keep older players working. Same-volume links consume no extra payload.
                std::error_code ec;
                fs::create_hard_link(legacy->ddsPath, tmp.path, ec);
                if (ec) {
                    fs::copy_file(legacy->ddsPath, tmp.path);
                }
                migrated = true;
            } else if (!buildCompressedCacheFile(tex, target, srgb, plan.sourceChannel,
                                                 tmp.path, outReason)) {
                return false;
            }
            if (!TextureBcMip::validFile(tmp.path, tex.width, tex.height, format) ||
                Store::key(tex, type, srgb, plan, format) != id) {
                throw std::runtime_error("Texture changed during bake or invalid DDS output.");
            }
            const auto digest = Store::checksum(tmp.path, id);
            if (digest.empty()) {
                throw std::runtime_error("Could not checksum texture cache object.");
            }
            tmp.publish(file);
            Store::writeRecord(Store::receipt(file), digest);
        }
        writer.reset();
        if (unclaimed) {
            Store::writeRecord(adoptionRecord(legacy->ddsPath), id);
        }
        outCandidate = {file, target, srgb};
        if (outReason) {
            *outReason = hit ? "reused" : migrated ? "migrated" : "built";
        }
        return true;
    } catch (const std::exception& e) {
        if (outReason) {
            *outReason = e.what();
        }
        return false;
    }
}

bool tryBuildCompressedTextureCache(
    const Texture& tex, TextureType type, bool srgb,
    TextureCompressedCacheCandidate& outCandidate, std::string* outReason)
{
    return tryBuildProjectTextureCache(ProjectManager::getInstance().getCurrentFilePath(),
                                       tex, type, srgb, outCandidate, outReason);
}

std::string queryManagedCacheTag(const Texture& tex, TextureType type) {
    try {
        const bool srgb = (type == TextureType::Albedo || type == TextureType::Emission) &&
                          tex.is_srgb;
        if (const auto candidate = lookup(tex, type, srgb, false)) {
            switch (candidate->target) {
                case TextureCompressionTarget::BC7: return "BC7";
                case TextureCompressionTarget::BC5: return "BC5";
                case TextureCompressionTarget::BC4: return "BC4";
                default: break;
            }
        }
    } catch (const std::exception&) {
        return {};
    }
    return {};
}

size_t invalidateManagedTextureCacheForTexture(const Texture& tex) {
    if (tex.name.empty()) return 0;

    const auto cacheDir = getManagedProjectTextureCacheDirectory();
    if (!cacheDir) return 0;

    std::error_code ec;
    if (!fs::exists(*cacheDir, ec) || ec) return 0;

    // Cache filenames are written as `<stem>.<bc4|bc5|bc7>.<srgb|linear>.<hex>.dds`.
    // Only legacy objects need invalidation. Their key omits pixels, so after a
    // paint stroke the same hash would still resolve to the stale on-disk DDS.
    // Match by stem prefix so we cover BC4/BC5/BC7 + sRGB/linear variants the
    // texture may have spawned at different upload sites.
    const std::string stem = fs::path(tex.name).stem().string();
    if (stem.empty()) return 0;
    const std::string prefix = stem + ".";

    size_t removed = 0;
    for (auto it = fs::directory_iterator(*cacheDir, ec);
         !ec && it != fs::directory_iterator();
         it.increment(ec)) {
        const fs::directory_entry& entry = *it;
        std::error_code regularEc;
        if (!entry.is_regular_file(regularEc) || regularEc) continue;

        const std::string filename = entry.path().filename().string();
        if (filename.rfind(prefix, 0) != 0) continue;

        std::string extension = entry.path().extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (extension != ".dds") continue;

        std::error_code rmEc;
        if (fs::remove(entry.path(), rmEc) && !rmEc) {
            ++removed;
        }
    }
    return removed;
}
