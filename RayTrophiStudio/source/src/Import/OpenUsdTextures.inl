// Resolve against the authoring layer, including files inside a USDZ package.
// The OpenUSD worker carries encoded bytes across the thread boundary, not handles.
int imageIndex(const SdfAssetPath& file, Model& model) {
    const std::string& path = file.GetResolvedPath();
    if (path.empty()) {
        return -1;
    }
    auto known = model.imageIndex.find(path);
    if (known != model.imageIndex.end()) {
        return known->second;
    }
    check(model.images.size() < 4096, "USD texture count exceeds 4096");
    auto asset = ArGetResolver().OpenAsset(ArResolvedPath(path));
    if (!asset) {
        return -1;
    }
    const size_t size = asset->GetSize();
    check(size && size <= (128ull << 20) && model.imageBytes + size <= (512ull << 20),
          "USD texture budget exceeded (128 MiB per image, 512 MiB per import)");
    ImageData data;
    data.bytes.resize(size);
    check(asset->Read(data.bytes.data(), size, 0) == size, "Incomplete USD image: " + path);
    int index = int(model.images.size());
    model.images.push_back(std::move(data));
    model.imageIndex.emplace(path, index);
    model.imageBytes += size;
    return index;
}

template<class T>
bool textureValue(const UsdShadeShader& shader, const char* name, T& dst) {
    auto input = shader.GetInput(TfToken(name));
    if (!input) {
        return false;
    }
    for (const auto& attr : input.GetValueProducingAttributes()) {
        if (attr.Get(&dst)) {
            return true;
        }
    }
    return input.Get(&dst);
}

void readTextures(const UsdShadeShader& shader, Surface& dst, Model& model) {
    textureValue(shader, "opacityThreshold", dst.cutoff);
    GfVec3f emission;
    if (textureValue(shader, "emissiveColor", emission)) {
        dst.emission = {emission[0], emission[1], emission[2]};
    }
    auto connect = [&](const char* name, TextureInput& slot, bool color) {
        auto input = shader.GetInput(TfToken(name));
        if (!input) {
            return;
        }
        auto attrs = input.GetValueProducingAttributes(true);
        if (attrs.empty()) {
            return;
        }
        const auto& attr = attrs.front();
        UsdShadeShader source(attr.GetPrim());
        TfToken id;
        SdfAssetPath file;
        if (!source || !source.GetIdAttr().Get(&id) || id != TfToken("UsdUVTexture") ||
            !textureValue(source, "file", file)) {
            ++model.textureWarnings;
            return;
        }
        auto output = attr.GetBaseName().GetString();
        if (output != "rgb") {
            auto pos = std::string("rgba").find(output);
            if (output.size() != 1 || pos == std::string::npos) {
                ++model.textureWarnings;
                return;
            }
            slot.channel = int(pos);
        }
        TfToken space;
        textureValue(source, "sourceColorSpace", space);
        slot.srgb = space == TfToken("sRGB") ||
                    (color && (space.IsEmpty() || space == TfToken("auto")));
        GfVec4f scale(1), bias(0);
        textureValue(source, "scale", scale);
        textureValue(source, "bias", bias);
        for (int i = 0; i < 4; ++i) {
            check(std::isfinite(scale[i]) && std::isfinite(bias[i]),
                  "Non-finite USD texture adjustment");
            slot.scale[i] = scale[i];
            slot.bias[i] = bias[i];
        }
        slot.image = imageIndex(file, model);
        if (slot.image < 0) {
            ++model.textureWarnings;
            return;
        }
        // Read optional UsdTransform2d feeding the texture's `st` coordinate input.
        if (auto stInput = source.GetInput(TfToken("st"))) {
            auto stAttrs = stInput.GetValueProducingAttributes(true);
            if (!stAttrs.empty()) {
                UsdShadeShader xform(stAttrs.front().GetPrim());
                TfToken xformId;
                if (xform && xform.GetIdAttr().Get(&xformId) &&
                    xformId == TfToken("UsdTransform2d")) {
                    GfVec2f uvScale(1.f, 1.f);
                    float uvRot = 0.f;
                    GfVec2f uvTrans(0.f, 0.f);
                    textureValue(xform, "scale", uvScale);
                    textureValue(xform, "rotation", uvRot);
                    textureValue(xform, "translation", uvTrans);
                    check(std::isfinite(uvScale[0]) && std::isfinite(uvScale[1]) &&
                              std::isfinite(uvRot) &&
                              std::isfinite(uvTrans[0]) && std::isfinite(uvTrans[1]),
                          "Non-finite USD UsdTransform2d");
                    slot.uvTransform.has = true;
                    slot.uvTransform.scale = {uvScale[0], uvScale[1]};
                    slot.uvTransform.rotationDeg = uvRot;
                    slot.uvTransform.translation = {uvTrans[0], uvTrans[1]};
                }
            }
        }
    };
    connect("diffuseColor", dst.albedo, true);
    connect("roughness", dst.rough, false);
    connect("metallic", dst.metal, false);
    connect("opacity", dst.alpha, false);
    connect("normal", dst.normal, false);
    connect("emissiveColor", dst.emissive, true);

    // Reconcile UV transforms across all bound texture slots on this material.
    auto sameUvTransform = [](const UvTransform& a, const UvTransform& b) {
        constexpr float eps = 1e-4f;
        return std::abs(a.scale[0] - b.scale[0]) <= eps &&
               std::abs(a.scale[1] - b.scale[1]) <= eps &&
               std::abs(a.rotationDeg - b.rotationDeg) <= eps &&
               std::abs(a.translation[0] - b.translation[0]) <= eps &&
               std::abs(a.translation[1] - b.translation[1]) <= eps;
    };
    const TextureInput* slots[] = {
        &dst.albedo, &dst.rough, &dst.metal, &dst.alpha, &dst.normal, &dst.emissive
    };
    bool hasFirst = false;
    bool mismatch = false;
    UvTransform chosen;
    for (const auto* s : slots) {
        if (s->image < 0) {
            continue;
        }
        if (!hasFirst) {
            chosen = s->uvTransform;
            hasFirst = true;
        } else if (!sameUvTransform(chosen, s->uvTransform)) {
            mismatch = true;
            if (!chosen.has && s->uvTransform.has) {
                chosen = s->uvTransform;
            }
        }
    }
    if (mismatch) {
        ++model.textureWarnings;
    }
    if (hasFirst && chosen.has) {
        dst.uvTransform = chosen;
    }
}
