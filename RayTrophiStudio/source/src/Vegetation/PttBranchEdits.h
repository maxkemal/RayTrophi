#pragma once

// Only recover valid production slots. Bad paths, cycles and arbitrary IDs
// must still fail validation rather than being silently mapped to the trunk.
bool recoverableAxis(const GrowthTopology& tree, const std::string& id) {
    const auto number = [](const std::string& text, int limit) {
        if (text.empty() || text.size() > 2 || (text.size() > 1 && text[0] == '0')) {
            return false;
        }
        int value = 0;
        for (char c : text) {
            if (c < '0' || c > '9') {
                return false;
            }
            value = value * 10 + c - '0';
        }
        return value < limit;
    };
    const auto fork = id.find("/f", 2);
    const auto base = id.substr(0, fork);
    if (base.rfind("t/b", 0) == 0) {
        return number(base.substr(3), 56) &&
               (fork == std::string::npos || number(id.substr(fork + 2), 10));
    }
    return base.rfind("t/manual", 0) == 0 && fork != std::string::npos &&
           number(id.substr(fork + 2), 16) &&
           std::any_of(tree.limbs.begin(), tree.limbs.end(),
                       [&](const auto& limb) { return limb.id == base; });
}

// Included in PttGrow.cpp. Apply after every species and stroke has consumed its
// stream. Child IDs need not share a prefix with the parent (grafted strokes).
bool applyBranchEdits(const Recipe& recipe, GrowthTopology& tree) {
    const auto count = tree.limbs.size();
    std::vector<bool> cut(count, false);
    std::vector<std::vector<const BranchEdit*>> bends(count);
    for (const auto& edit : recipe.branchEdits) {
        const auto it = std::find_if(tree.limbs.begin(), tree.limbs.end(),
            [&](const GrowthLimb& limb) { return limb.id == edit.axis; });
        if (it == tree.limbs.end() && recoverableAxis(tree, edit.axis)) {
            // Leave the edit in the recipe. Never redirect a cut to its ancestor.
            tree.inactiveEdits.push_back(edit.axis);
            continue;
        }
        if (it == tree.limbs.end() ||
            (it->kind != LimbKind::Branch && it->kind != LimbKind::Fork)) {
            return false;
        }
        const auto i = size_t(it - tree.limbs.begin());
        if (edit.prune) {
            if (edit.at > 0 && edit.at < 1) {
                tree.limbs[i].end = edit.at;
            } else {
                cut[i] = true;
            }
        } else {
            bends[i].push_back(&edit);
        }
    }

    // Propagate the displacement at each socket, not the displacement at the
    // host tip. A stroke uses the visible LOD rows, native forks use growth rows.
    std::vector<Vec3> shift(tree.points.size());
    for (size_t i = 0; i < count; ++i) {
        const auto& limb = tree.limbs[i];
        Vec3 translation{};
        if (limb.parent >= 0) {
            const auto parent = size_t(limb.parent);
            const double end = tree.limbs[parent].end;
            cut[i] = cut[i] || cut[parent] || (end < 1 && limb.attach >= end);
            if (cut[i]) {
                continue;
            }
            const auto& host = tree.limbs[parent];
            const auto* offsets = shift.data() + host.firstPoint;
            const auto sample = [&](double t) {
                return samplePath(offsets, host.segments + 1, t);
            };
            if (limb.id.rfind("t/manual", 0) == 0 && limb.id.find('/', 2) == std::string::npos) {
                const int rows = woodSegments(recipe, host);
                const double x = limb.attach * rows;
                const int k = (std::min)(int(x), rows - 1);
                translation = sample(double(k) / rows).lerp(sample(double(k + 1) / rows), x - k);
            } else {
                translation = sample(limb.attach);
            }
        }
        for (int k = 0; k <= limb.segments; ++k) {
            Vec3 delta = translation;
            for (const auto* bend : bends[i]) {
                const double u = clamp(double(k) / limb.segments / bend->at, 0, 1);
                const auto& d = bend->delta;
                delta.addScaledVector({d[0], d[1], d[2]}, u * u * (3 - 2 * u));
            }
            if (delta.lengthSq() > 10000) {
                return false;
            }
            shift[limb.firstPoint + k] = delta;
            tree.points[limb.firstPoint + k].addScaledVector(delta, 1);
        }
    }

    std::vector<int> remap(count, -1);
    int next = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!cut[i]) {
            remap[i] = next++;
        }
    }
    for (auto& site : tree.shoots) {
        const auto& limb = tree.limbs[site.limb];
        if (!cut[site.limb]) {
            const auto& cluster = limb.kind == LimbKind::Shoot && limb.parent >= 0 &&
                                  limb.id.rfind("t/manual", 0) != 0
                ? tree.limbs[limb.parent] : limb;
            const auto offset = samplePath(shift.data() + cluster.firstPoint,
                                           cluster.segments + 1, &cluster == &limb ? 0.5 : 0.59);
            site.cluster.addScaledVector(offset, 1);
        }
        // -1 consumes the same leaf random stream but emits no vertices.
        site.limb = remap[site.limb];
    }
    size_t write = 0;
    for (size_t i = 0; i < count; ++i) {
        if (cut[i]) {
            continue;
        }
        auto& limb = tree.limbs[i];
        if (limb.parent >= 0) {
            limb.parent = remap[limb.parent];
        }
        const auto first = limb.firstPoint;
        limb.firstPoint = static_cast<uint32_t>(write);
        for (int j = 0; j <= limb.segments; ++j) {
            tree.points[write++] = tree.points[first + j];
        }
        if (size_t(remap[i]) != i) {
            tree.limbs[remap[i]] = std::move(limb);
        }
    }
    tree.limbs.resize(next);
    tree.points.resize(write);
    return true;
}
