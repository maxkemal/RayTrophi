// Hair::buildHairCards. Build with HairCards.cpp, Vec2.cpp and Vec3.cpp. An argument writes raw data for a preview.
#include "Hair/HairCards.h"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>

using namespace Hair;
namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cout << "FAIL " << what << "\n";
    }
}
// A cap of hair on a 10 cm ball: standing on top, hanging at the sides.
std::vector<CardStrand> cap(uint32_t count) {
    std::vector<CardStrand> out;
    for (uint32_t i = 0; i < count; ++i) {
        const float y = 1 - (i + 0.5f) / count, a = i * 2.39996323f, r = std::sqrt(1 - y * y);
        CardStrand s;
        s.normal = Vec3(r * std::cos(a), y, r * std::sin(a));
        s.owner = i;
        Vec3 p = s.normal * 0.1f, d = s.normal;
        for (int k = 0; k < 10; ++k) {
            s.points.push_back(p);
            d = d + Vec3(0.f, -0.35f, 0.f);
            d = d / d.length();
            p = p + d * 0.018f;
        }
        out.push_back(s);
    }
    return out;
}
} // namespace

int main(int argc, char** argv) {
    const auto strands = cap(24000);
    CardSettings s;
    s.cards = 700;
    CardMesh m, again;
    std::string error;
    const auto start = std::chrono::steady_clock::now();
    check(buildHairCards(strands, s, m, error), error);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << ms << " ms, " << m.cards << " cards, " << m.indices.size() / 3 << " triangles from "
              << strands.size() * 9 << " segments, coverage " << m.coverage << "\n";
    check(m.cards > 690 && m.cards <= 700, "card count");
    check(m.indices.size() == size_t(m.cards) * s.segments * 6, "triangle count");
    check(m.positions.size() == size_t(m.cards) * (s.segments + 1) * 2 && m.normals.size() == m.positions.size() &&
          m.uvs.size() == m.positions.size() && m.owners.size() == m.positions.size(), "array sizes");
    check(m.rgba.size() == size_t(512) * 256 * 4 && m.coverage > 0.25f && m.coverage < 0.95f, "picture");
    std::set<uint32_t> used;
    for (size_t i = 0; i < m.positions.size(); ++i) {
        const auto& p = m.positions[i];
        check(std::isfinite(p.x + p.y + p.z) && std::abs(m.normals[i].length() - 1) < 1e-3f, "vertex");
        check(m.uvs[i].u >= 0 && m.uvs[i].u <= 1 && m.uvs[i].v >= 0 && m.uvs[i].v <= 1, "uv");
        used.insert(m.owners[i]);
        const size_t card = i / ((s.segments + 1) * 2);
        check(m.owners[i] == m.owners[card * (s.segments + 1) * 2], "one owner per card");
        if (i % ((s.segments + 1) * 2) < 2) { // the owner's root is under the card's root
            check((p - strands[m.owners[i]].points[0]).length() < 0.02f, "owner is near");
        }
    }
    check(used.size() == m.cards, "every card has its own owner");
    // Every strand root must lie under some card root: bald spots would show skin.
    float worst = 0;
    for (size_t i = 0; i < strands.size(); i += 7) {
        float best = 9;
        for (size_t k = 0; k < m.positions.size(); k += (s.segments + 1) * 2) {
            const Vec3 a = m.positions[k], b = m.positions[k + 1], p = strands[i].points[0];
            const float t = std::fmax(0.f, std::fmin(1.f, Vec3::dot(p - a, b - a) / Vec3::dot(b - a, b - a)));
            best = std::fmin(best, (p - (a + (b - a) * t)).length());
        }
        worst = std::fmax(worst, best);
    }
    std::cout << "furthest root from a card " << worst * 1000 << " mm\n";
    check(worst < 0.008f, "no bald spot");
    check(buildHairCards(strands, s, again, error) && again.rgba == m.rgba && again.indices == m.indices &&
          again.owners == m.owners, "repeatable");
    for (size_t i = 0; i < m.positions.size() && i < again.positions.size(); ++i) {
        check(again.positions[i].x == m.positions[i].x && again.positions[i].z == m.positions[i].z, "repeatable points");
    }
    s.cards = 90; // the far version covers the same skin with wider cards
    check(buildHairCards(strands, s, again, error), error);
    const auto width = [](const CardMesh& c, uint32_t step) {
        double sum = 0;
        for (size_t k = 0; k < c.positions.size(); k += step) sum += (c.positions[k] - c.positions[k + 1]).length();
        return sum;
    };
    const double near = width(m, 14) / m.cards, far = width(again, 14) / again.cards;
    std::cout << "root width near " << near * 1000 << " mm, far " << far * 1000 << " mm\n";
    check(far > near * 2, "far cards are wider");
    CardMesh untouched;
    s.cards = 0;
    check(!buildHairCards(strands, s, untouched, error) && error.starts_with("cards") && untouched.positions.empty(), "refuse 0 cards");
    s.cards = 700;
    check(!buildHairCards({}, s, untouched, error) && error.starts_with("strands"), "refuse no strands");
    check(buildHairCards(cap(3), s, untouched, error) && untouched.cards == 3, "three strands");
    auto thin = cap(3);
    for (auto& strand : thin) strand.rootRadius = strand.tipRadius = 0;
    check(buildHairCards(thin, s, untouched, error) && untouched.coverage > 0 &&
              (untouched.positions[0] - untouched.positions[1]).length() > 1e-5f, "strands without a radius");
    if (argc > 1) {
        std::ofstream out(argv[1], std::ios::binary);
        const uint32_t head[] = {uint32_t(m.positions.size()), uint32_t(m.indices.size()), m.imageWidth, m.imageHeight};
        out.write(reinterpret_cast<const char*>(head), sizeof(head));
        for (size_t i = 0; i < m.positions.size(); ++i) {
            const float v[8] = {m.positions[i].x, m.positions[i].y, m.positions[i].z, m.normals[i].x, m.normals[i].y,
                                m.normals[i].z, m.uvs[i].u, m.uvs[i].v};
            out.write(reinterpret_cast<const char*>(v), sizeof(v));
        }
        out.write(reinterpret_cast<const char*>(m.indices.data()), m.indices.size() * 4);
        out.write(reinterpret_cast<const char*>(m.rgba.data()), m.rgba.size());
    }
    std::cout << (failures ? "FAILED " : "PASS ") << failures << "\n";
    return failures != 0;
}
