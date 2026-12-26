// Match the viewport's display color for a groom without exporting its shader graph.
std::array<float, 3> usdHairColor(const Hair::HairMaterialParams& mat) {
    using Mode = Hair::HairMaterialParams::ColorMode;
    auto color = mat.color;
    if (mat.colorMode == Mode::MELANIN) {
        const float eu = mat.melanin * (1.f - mat.melaninRedness);
        const float ph = mat.melanin * mat.melaninRedness;
        color = Vec3(std::exp(-.5f * (eu * .506f + ph * .343f)),
                     std::exp(-.5f * (eu * .841f + ph * .733f)),
                     std::exp(-.5f * (eu * 1.653f + ph * 1.924f)));
    } else if (mat.colorMode == Mode::ABSORPTION) {
        const auto& a = mat.absorptionCoefficient;
        color = Vec3(std::exp(-.5f * a.x), std::exp(-.5f * a.y), std::exp(-.5f * a.z));
    }
    const float tint = std::clamp(mat.tint, 0.f, 1.f);
    color = color * (1.f - tint) + mat.tintColor * tint;
    return {color.x, color.y, color.z};
}

void exportHair(UIContext& ctx, ExportScene& scene) {
    auto& system = ctx.renderer.getHairSystem();
    auto names = system.getGroomNames();
    std::sort(names.begin(), names.end());
    size_t points = 0;
    size_t strands = 0;
    for (const auto& name : names) {
        const auto* groom = system.getGroom(name);
        if (!groom || !groom->isVisible || groom->guides.empty()) {
            continue;
        }
        HairCurves batch;
        batch.name = name;
        batch.color = usdHairColor(groom->material);
        const auto& xf = groom->transform;
        float scale = 0;
        for (int c = 0; c < 3; ++c) {
            scale += Vec3(xf.m[0][c], xf.m[1][c], xf.m[2][c]).length() / 3.f;
        }
        auto emit = [&](const Hair::HairStrand& strand) {
            if (strand.points.size() < 2) {
                return;
            }
            if (++strands > 2000000 || strand.points.size() > 16000000 - points) {
                throw std::runtime_error("USD hair exceeds 2M strands or 16M points");
            }
            points += strand.points.size();
            batch.counts.push_back(int(strand.points.size()));
            for (const auto& pt : strand.points) {
                auto world = xf.transform_point(pt.position);
                float width = 2.f * pt.radius * scale;
                if (!std::isfinite(world.x) || !std::isfinite(world.y) ||
                    !std::isfinite(world.z) || !std::isfinite(width) || width < 0) {
                    throw std::runtime_error("Invalid hair position or radius in " + name);
                }
                batch.points.push_back({world.x, world.y, world.z});
                batch.widths.push_back(width);
            }
        };

        // Draw children OR guides as in the Vulkan and viewport upload paths.
        const auto kids = ctx.renderer.hideInterpolatedHair ? 0u : groom->params.interpolatedPerGuide;
        if (!kids) {
            for (const auto& guide : groom->guides) {
                emit(guide);
            }
        } else if (!system.proceduralChildren() && !groom->interpolated.empty()) {
            for (const auto& child : groom->interpolated) {
                emit(child);
            }
        } else {
            const auto seed = 54321u + uint32_t(name.size());
            Hair::HairStrand scratch{};
            for (size_t i = 0; i < groom->guides.size(); ++i) {
                const auto& guide = groom->guides[i];
                if (guide.points.size() < 2) {
                    continue;
                }
                for (uint32_t c = 0; c < kids; ++c) {
                    Hair::generateChildStrand(scratch, guide, uint32_t(i), c, groom->params, seed);
                    emit(scratch);
                }
            }
        }
        if (!batch.counts.empty()) {
            scene.strands = strands;
            scene.hairPoints = points;
            scene.hair.push_back(std::move(batch));
        }
    }
}
