// Studio's Vulkan upload uses a uniform guide size per groom. It skips fewer
// than four points and hair_expand.comp caps guides at 16 control points.
Hair::HairStrand usdGuide(const HairCurves& src, size_t base, int count, int size, uint32_t id) {
    Hair::HairStrand guide{};
    guide.strandID = id;
    guide.type = Hair::StrandType::GUIDE;
    guide.randomSeed = float((id * 2654435761u) >> 8) / 16777216.f;
    guide.points.reserve(size);
    guide.groomedPositions.reserve(size);
    for (int p = 0; p < size; ++p) {
        const double v = double(p) / (size - 1);
        const double index = count == size ? double(p) : v * (count - 1);
        const size_t lo = base + size_t(index);
        const size_t hi = std::min(lo + 1, base + size_t(count) - 1);
        const float f = float(index - double(lo - base));
        auto xyz = [&](size_t i) {
            const auto& a = src.points[i];
            return Vec3(a[0], a[1], a[2]);
        };
        Vec3 point = xyz(lo) * (1.f - f) + xyz(hi) * f;
        float radius = .5f * (src.widths[lo] * (1.f - f) + src.widths[hi] * f);
        guide.points.push_back({point, radius, float(v)});
        guide.groomedPositions.push_back(point);
    }
    guide.restGroomedPositions = guide.groomedPositions;
    guide.baseRootPos = guide.rootPosition();
    guide.rootRadius = guide.points.front().radius;
    guide.tipRadius = guide.points.back().radius;
    guide.baseLength = guide.length();
    Vec3 direction = guide.points[1].position - guide.rootPosition();
    guide.rootNormal = direction.length_squared() > 1.e-16f ? direction.normalize() : Vec3(0, 1, 0);
    return guide;
}

std::vector<std::string> importHair(UIContext& ctx, const Model& model,
                                    const std::string& prefix) {
    if (model.hair.empty()) {
        return {};
    }
    auto& system = ctx.renderer.getHairSystem();
    std::vector<Hair::HairGroom> staged;
    std::vector<std::string> names;
    size_t points = 0;
    size_t strands = 0;
    for (const auto& src : model.hair) {
        if (src.points.size() != src.widths.size()) {
            throw std::runtime_error("USD hair width count mismatch");
        }
        std::map<int, size_t> groups;
        size_t base = 0;
        for (int n : src.counts) {
            if (n < 2 || size_t(n) > src.points.size() - base) {
                throw std::runtime_error("Invalid USD hair strand size");
            }
            // Five samples preserve the middle control point on a three-point curve.
            int size = n == 3 ? 5 : std::clamp(n, 4, 16);
            points += size;
            if (++strands > 2000000 || points > 16000000) {
                throw std::runtime_error("USD hair exceeds 2M strands or 16M guide points");
            }
            auto [it, fresh] = groups.emplace(size, staged.size());
            if (fresh) {
                auto& groom = staged.emplace_back();
                std::string stem = prefix + "_Hair_" + std::to_string(it->second) + "_" + src.name;
                groom.name = stem;
                for (int suffix = 1; system.exists(groom.name); ++suffix) {
                    groom.name = stem + "_" + std::to_string(suffix);
                }
                names.push_back(groom.name);
                groom.transform = groom.initialMeshTransform = Matrix4x4::identity();
                groom.material.color = Vec3(src.color[0], src.color[1], src.color[2]);
                groom.params.interpolatedPerGuide = 0;
                groom.params.lengthVariation = 0;
                groom.params.pointsPerStrand = uint32_t(size);
                groom.params.useBSpline = true;
                groom.params.subdivisions = 0;
            }
            auto& groom = staged[it->second];
            auto guide = usdGuide(src, base, n, size, uint32_t(groom.guides.size()));
            if (groom.guides.empty()) {
                groom.params.rootRadius = guide.rootRadius;
                groom.params.tipRadius = guide.tipRadius;
                groom.params.length = guide.baseLength;
            }
            groom.guides.push_back(std::move(guide));
            groom.params.guideCount = uint32_t(groom.guides.size());
            base += size_t(n);
        }
        if (base != src.points.size()) {
            throw std::runtime_error("Extra USD hair points");
        }
    }

    size_t added = 0;
    try {
        for (auto& groom : staged) {
            if (!system.appendGroom(std::move(groom))) {
                throw std::runtime_error("Cannot register imported USD hair");
            }
            ++added;
        }
        system.buildBVH(!ctx.renderer.hideInterpolatedHair);
        ctx.renderer.uploadHairToGPU();
        ctx.renderer.resetCPUAccumulation();
    } catch (...) {
        while (added) {
            system.removeGroom(names[--added]);
        }
        throw;
    }
    return names;
}
