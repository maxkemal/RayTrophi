#pragma once

#include "TextureCompressionCache.h"
#include "json.hpp"
#include <set>

namespace PlayerTextureBin {

bool matches(const char* data, size_t size);
bool validate(const nlohmann::json& shared, const char* bin, size_t length);
std::shared_ptr<Texture> decode(const char* data, size_t size, TextureType type,
                                const std::string& name);
bool resolve(const Texture& tex, TextureType type, bool srgb,
             std::optional<TextureCompressedCacheCandidate>& candidate);

// An empty result keeps the original source for all roles.
std::vector<uint8_t> pack(const Texture& source, const std::set<TextureType>& roles);

} // namespace PlayerTextureBin
