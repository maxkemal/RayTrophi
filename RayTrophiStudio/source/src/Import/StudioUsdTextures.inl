// Decoded maps belong to this import. Different swizzles of the same ORM
// image are cached separately because Studio samples fixed scalar channels.
struct TextureCache {
    using Key = std::tuple<int, TextureType, int, bool, std::array<float, 4>, std::array<float, 4>>;
    std::map<Key, std::shared_ptr<Texture>> maps;
    uint64_t texels = 0;

    static uint8_t encode(float value, bool srgb) {
        value = std::clamp(value, 0.f, 1.f);
        if (srgb) {
            value = value <= .0031308f ? 12.92f * value
                                       : 1.055f * std::pow(value, 1.f / 2.4f) - .055f;
        }
        return uint8_t(value * 255.f + .5f);
    }

    std::shared_ptr<Texture> get(const Model& model, const TextureInput& input, TextureType type) {
        if (input.image < 0) {
            return {};
        }
        Key key{input.image, type, input.channel, input.srgb, input.scale, input.bias};
        if (auto it = maps.find(key); it != maps.end()) {
            return it->second;
        }
        const auto& bytes = model.images.at(input.image).bytes;
        int w = 0, h = 0, channels = 0;
        int size = int(bytes.size());
        if (!stbi_info_from_memory(bytes.data(), size, &w, &h, &channels) ||
            w <= 0 || h <= 0 || w > 16384 || h > 16384 ||
            uint64_t(w) * h > (64ull << 20) ||
            texels + uint64_t(w) * h > (256ull << 20)) {
            throw std::runtime_error("Unsupported USD image or texture budget exceeded: " +
                                     std::to_string(input.image));
        }
        int width = 0, height = 0;
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
            stbi_load_from_memory(bytes.data(), size, &width, &height, &channels, 4),
            &stbi_image_free);
        if (!pixels || width != w || height != h) {
            throw std::runtime_error("Corrupt USD image: " + std::to_string(input.image));
        }
        texels += uint64_t(w) * h;
        auto tex = std::make_shared<Texture>("USD", w, h, type);
        tex->name = "USD_" + std::to_string(tex->m_uid) + ".png";
        tex->has_alpha = type == TextureType::Opacity;
        tex->is_aces = false;
        tex->is_srgb = type == TextureType::Albedo;
        const auto* linear = SRGBToLinearFloatLUT::instance().table;
        const bool normal = type == TextureType::Normal;
        const bool signedNormal = normal && (input.bias[0] < 0 || input.bias[1] < 0);
        const bool scalar = type == TextureType::Roughness || type == TextureType::Metallic ||
                            type == TextureType::Opacity;
        tex->is_gray_scale = scalar;
        for (size_t i = 0; i < tex->pixels.size(); ++i) {
            const auto* rgba = pixels.get() + 4 * i;
            auto component = [&](int c) {
                c = input.channel < 0 ? c : input.channel;
                float v = input.srgb && c != 3 ? linear[rgba[c]] : rgba[c] / 255.f;
                v = v * input.scale[c] + input.bias[c];
                if (signedNormal) {
                    v = .5f * v + .5f;
                }
                return encode(v, tex->is_srgb);
            };
            const auto r = component(0);
            if (scalar) {
                tex->pixels[i] = CompactVec4(r, r, r, tex->has_alpha ? r : 255);
            } else {
                tex->pixels[i] = CompactVec4(r, component(1), component(2), 255);
            }
        }
        maps.emplace(key, tex);
        return tex;
    }

    void prepare(const Model& model) {
        // Reject corrupt images before registering a single material.
        for (const auto& mesh : model.meshes) {
            for (const auto& src : mesh.materials) {
                get(model, src.albedo, TextureType::Albedo);
                get(model, src.rough, TextureType::Roughness);
                get(model, src.metal, TextureType::Metallic);
                get(model, src.alpha, TextureType::Opacity);
                get(model, src.normal, TextureType::Normal);
                get(model, src.emissive, TextureType::Emission);
            }
        }
    }
};

void applyTextures(PrincipledBSDF& mat, const Surface& src, const Model& model,
                   TextureCache& cache) {
    // Texture scale and bias are already baked. Do not apply scalar fallback
    // values a second time on CPU, GPU or subsequent USD export.
    if (auto map = cache.get(model, src.albedo, TextureType::Albedo)) {
        mat.albedoProperty = MaterialProperty(Vec3(1.f), 1.f, map);
    }
    if (auto map = cache.get(model, src.rough, TextureType::Roughness)) {
        mat.roughnessProperty = MaterialProperty(Vec3(1.f), 1.f, map);
    }
    if (auto map = cache.get(model, src.metal, TextureType::Metallic)) {
        mat.metallicProperty = MaterialProperty(Vec3(1.f), 1.f, map);
    }
    if (auto map = cache.get(model, src.alpha, TextureType::Opacity)) {
        mat.opacityProperty = MaterialProperty(Vec3(1.f), 1.f, map, 1.f);
    }
    mat.coverage.alphaCutout = src.cutoff > 0.f;
    mat.normalProperty.texture = cache.get(model, src.normal, TextureType::Normal);
    if (auto map = cache.get(model, src.emissive, TextureType::Emission)) {
        mat.emissionProperty = MaterialProperty(Vec3(1.f), 1.f, map);
    } else if (src.emission != std::array<float, 3>{}) {
        mat.emissionProperty = MaterialProperty(vec(src.emission), 1.f);
    }
    if (src.uvTransform.has) {
        const float sx = src.uvTransform.scale[0];
        const float sy = src.uvTransform.scale[1];
        const float rotDeg = src.uvTransform.rotationDeg;
        const float tx = src.uvTransform.translation[0];
        const float ty = src.uvTransform.translation[1];
        if (std::abs(rotDeg) <= 1e-4f && std::abs(tx) <= 1e-4f && std::abs(ty) <= 1e-4f) {
            // Pure scale: tilingFactor matches UsdTransform2d with zero pivot phase shift.
            mat.textureTransform.tilingFactor = Vec2(sx, sy);
            mat.setTilingFactor(mat.textureTransform.tilingFactor);
        } else {
            // Convert UsdTransform2d (origin 0,0) into PrincipledBSDF's (0.5,0.5) pivot.
            const float rad = rotDeg * 3.14159265358979323846f / 180.0f;
            const float c = std::cos(rad);
            const float s = std::sin(rad);
            mat.textureTransform.scale = Vec2(sx, sy);
            mat.textureTransform.rotation_degrees = rotDeg;
            mat.textureTransform.translation = Vec2(
                tx + 0.5f * sx * c - 0.5f * sy * s - 0.5f,
                ty + 0.5f * sx * s + 0.5f * sy * c - 0.5f);
            mat.textureTransform.tilingFactor = Vec2(1.f, 1.f);
            mat.setTilingFactor(mat.textureTransform.tilingFactor);
        }
    }
}
