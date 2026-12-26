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
        }
    };
    connect("diffuseColor", dst.albedo, true);
    connect("roughness", dst.rough, false);
    connect("metallic", dst.metal, false);
    connect("opacity", dst.alpha, false);
    connect("normal", dst.normal, false);
    connect("emissiveColor", dst.emissive, true);
}
