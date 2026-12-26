#include "Hair/HairCards.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace Hair {
namespace {
using Line = std::vector<Vec3>;

Vec3 unit(const Vec3& v, const Vec3& fallback) {
    const float length = v.length();
    return length > 1e-12f ? v / length : fallback;
}

// Equal steps along the strand, so point j of every strand means the same share of its length.
Line resample(const std::vector<Vec3>& points, uint32_t segments) {
    std::vector<float> along(points.size());
    for (size_t i = 1; i < points.size(); ++i) {
        along[i] = along[i - 1] + (points[i] - points[i - 1]).length();
    }
    Line out(segments + 1);
    size_t k = 1;
    for (uint32_t j = 0; j <= segments; ++j) {
        const float want = along.back() * j / segments;
        while (k + 1 < points.size() && along[k] < want) ++k;
        const float span = along[k] - along[k - 1];
        const float t = span > 0 ? std::clamp((want - along[k - 1]) / span, 0.f, 1.f) : 0.f;
        out[j] = points[k - 1] + (points[k] - points[k - 1]) * t;
    }
    return out;
}

uint32_t spread3(uint32_t v) { // 10 bits to every third bit
    v = (v | v << 16) & 0x030000FF;
    v = (v | v << 8) & 0x0300F00F;
    v = (v | v << 4) & 0x030C30C3;
    return (v | v << 2) & 0x09249249;
}

float hash01(uint32_t v) {
    v = (v ^ 61) ^ (v >> 16);
    v *= 9;
    v ^= v >> 4;
    v *= 0x27d4eb2d;
    v ^= v >> 15;
    return float(v >> 8) / 16777216.f;
}

// Groups strands that start together and point the same way. Every group keeps one member.
std::vector<uint32_t> group(const std::vector<Line>& lines, uint32_t count) {
    struct Key { Vec3 root, tip; };
    std::vector<Key> keys(lines.size());
    Vec3 low = lines[0][0], high = low;
    for (size_t i = 0; i < lines.size(); ++i) {
        // Half weight for the tip: neighbours that part in opposite ways need separate cards.
        keys[i] = {lines[i].front(), (lines[i].back() - lines[i].front()) * 0.5f};
        const Vec3& p = keys[i].root;
        low = Vec3(std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z));
        high = Vec3(std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z));
    }
    const float extent = std::max({high.x - low.x, high.y - low.y, high.z - low.z, 1e-9f});
    std::vector<std::pair<uint32_t, uint32_t>> order;
    for (uint32_t i = 0; i < lines.size(); ++i) {
        const Vec3 q = (keys[i].root - low) * (1023.f / extent);
        order.push_back({spread3(uint32_t(q.x)) | spread3(uint32_t(q.y)) << 1 | spread3(uint32_t(q.z)) << 2, i});
    }
    std::sort(order.begin(), order.end());

    std::vector<Key> centres(count);
    for (uint32_t c = 0; c < count; ++c) {
        centres[c] = keys[order[(uint64_t(c) * 2 + 1) * order.size() / (uint64_t(count) * 2)].second];
    }
    // Centres stay sorted along the curve closely enough, but near is not guaranteed there:
    // look them up in a grid of the roots instead.
    std::vector<uint32_t> of(lines.size());
    const int side = std::clamp(int(std::sqrt(float(count))), 1, 64);
    const auto cell = [&](float v, float base) {
        return std::clamp(int((v - base) / extent * side), 0, side - 1);
    };
    for (int pass = 0; pass < 6; ++pass) {
        std::vector<std::vector<uint32_t>> grid(size_t(side) * side * side);
        for (uint32_t c = 0; c < count; ++c) {
            const Vec3& p = centres[c].root;
            grid[cell(p.x, low.x) + side * (cell(p.y, low.y) + side * cell(p.z, low.z))].push_back(c);
        }
        for (uint32_t i = 0; i < lines.size(); ++i) {
            const int x = cell(keys[i].root.x, low.x), y = cell(keys[i].root.y, low.y), z = cell(keys[i].root.z, low.z);
            float best = std::numeric_limits<float>::max();
            for (int ring = 0; ring < side; ++ring) {
                if (ring > 1) { // everything further out is at least this far away
                    const float gap = (ring - 1) * extent / side;
                    if (best < gap * gap) break;
                }
                for (int dz = -ring; dz <= ring; ++dz)
                for (int dy = -ring; dy <= ring; ++dy)
                for (int dx = -ring; dx <= ring; ++dx) {
                    if (std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) != ring) continue;
                    if (x + dx < 0 || y + dy < 0 || z + dz < 0 || x + dx >= side || y + dy >= side || z + dz >= side) continue;
                    for (const auto c : grid[x + dx + side * (y + dy + side * (z + dz))]) {
                        const Vec3 a = keys[i].root - centres[c].root, b = keys[i].tip - centres[c].tip;
                        const float d = Vec3::dot(a, a) + Vec3::dot(b, b);
                        if (d < best || (d == best && c < of[i])) {
                            best = d;
                            of[i] = c;
                        }
                    }
                }
            }
        }
        std::vector<Key> sum(count, Key{Vec3(0.f, 0.f, 0.f), Vec3(0.f, 0.f, 0.f)});
        std::vector<uint32_t> members(count);
        for (uint32_t i = 0; i < lines.size(); ++i) {
            sum[of[i]].root = sum[of[i]].root + keys[i].root;
            sum[of[i]].tip = sum[of[i]].tip + keys[i].tip;
            ++members[of[i]];
        }
        for (uint32_t c = 0; c < count; ++c) {
            if (members[c]) centres[c] = {sum[c].root / float(members[c]), sum[c].tip / float(members[c])};
        }
    }
    return of;
}

struct Card {
    std::vector<uint32_t> strands;
    uint32_t middle = 0;
    Line centre, side;        // side is a unit vector
    std::vector<float> half;  // metres
    Vec3 normal;
};

Card shape(std::vector<uint32_t> members, const std::vector<Line>& lines,
           const std::vector<CardStrand>& strands, float scale, float spacing) {
    Card card;
    card.strands = std::move(members);
    const size_t n = lines[0].size();
    card.centre.assign(n, Vec3(0.f, 0.f, 0.f));
    Vec3 normal(0.f, 0.f, 0.f);
    for (const auto i : card.strands) {
        for (size_t j = 0; j < n; ++j) card.centre[j] = card.centre[j] + lines[i][j];
        normal = normal + strands[i].normal;
    }
    for (auto& p : card.centre) p = p / float(card.strands.size());
    card.normal = unit(normal, Vec3(0.f, 1.f, 0.f));
    float best = std::numeric_limits<float>::max();
    for (const auto i : card.strands) {
        const float d = (lines[i][0] - card.centre[0]).length();
        if (d < best) {
            best = d;
            card.middle = i;
        }
    }
    const Vec3 overall = unit(card.centre.back() - card.centre.front(), card.normal);
    // Lying hair: the card faces away from the skin. Standing hair: turned by a fixed amount per
    // card, so a coat seen from any side has cards that face the viewer.
    Vec3 side = Vec3::cross(overall, card.normal);
    if (side.length() < 0.35f) {
        const Vec3 helper = std::abs(overall.y) < 0.8f ? Vec3(0.f, 1.f, 0.f) : Vec3(1.f, 0.f, 0.f);
        const Vec3 u = unit(Vec3::cross(overall, helper), Vec3(1.f, 0.f, 0.f)), v = Vec3::cross(overall, u);
        const float turn = 3.14159265f * hash01(card.middle);
        side = u * std::cos(turn) + v * std::sin(turn);
    }
    side = unit(side, Vec3(1.f, 0.f, 0.f));
    card.side.resize(n);
    card.half.resize(n);
    for (size_t j = 0; j < n; ++j) {
        const Vec3 tangent = unit(card.centre[std::min(j + 1, n - 1)] - card.centre[j ? j - 1 : 0], overall);
        side = unit(side - tangent * Vec3::dot(side, tangent), side);
        card.side[j] = side;
        float wide = 0;
        for (const auto i : card.strands) {
            wide = std::max(wide, std::abs(Vec3::dot(lines[i][j] - card.centre[j], side)));
        }
        // Tips may close to a clump, roots must cover the skin up to the next card.
        const float t = float(j) / float(n - 1);
        card.half[j] = scale * std::max(wide, spacing * (0.5f - 0.35f * t));
    }
    return card;
}
} // namespace

bool buildHairCards(const std::vector<CardStrand>& strands, const CardSettings& s,
                    CardMesh& out, std::string& error) {
    const auto fail = [&](const char* message) {
        error = message;
        return false;
    };
    if (strands.empty() || strands.size() > 2'000'000) return fail("strands: 1..2000000 are needed");
    if (s.cards < 1 || s.cards > 20000) return fail("cards: 1..20000");
    if (s.segments < 1 || s.segments > 32) return fail("segments: 1..32");
    if (s.tiles < 1 || s.tiles > 16) return fail("tiles: 1..16");
    if (s.tileWidth < 16 || s.tileWidth > 256) return fail("tileWidth: 16..256");
    if (!(s.widthScale >= 0.25f && s.widthScale <= 4.f)) return fail("widthScale: 0.25..4");
    if (!(s.variation >= 0.f && s.variation <= 1.f)) return fail("variation: 0..1");
    std::vector<Line> lines;
    lines.reserve(strands.size());
    for (const auto& strand : strands) {
        if (strand.points.size() < 2) return fail("strands: a strand has fewer than 2 points");
        for (const auto& p : strand.points) {
            if (!std::isfinite(p.x + p.y + p.z)) return fail("strands: a point is not finite");
        }
        lines.push_back(resample(strand.points, s.segments));
    }
    const uint32_t wanted = std::min<uint32_t>(s.cards, uint32_t(strands.size()));
    const auto of = group(lines, wanted);
    std::vector<std::vector<uint32_t>> members(wanted);
    for (uint32_t i = 0; i < of.size(); ++i) members[of[i]].push_back(i);
    std::erase_if(members, [](const auto& m) { return m.empty(); });

    // Typical distance between neighbouring cards on the skin.
    std::vector<float> reach;
    for (const auto& m : members) {
        Vec3 middle(0.f, 0.f, 0.f);
        for (const auto i : m) middle = middle + lines[i][0];
        middle = middle / float(m.size());
        float r = 0;
        for (const auto i : m) r = std::max(r, (lines[i][0] - middle).length());
        reach.push_back(r);
    }
    std::nth_element(reach.begin(), reach.begin() + reach.size() / 2, reach.end());
    const float spacing = std::max(2 * reach[reach.size() / 2], std::max(4 * strands[0].rootRadius, 1e-4f));

    std::vector<Card> cards;
    cards.reserve(members.size());
    for (auto& m : members) cards.push_back(shape(std::move(m), lines, strands, s.widthScale, spacing));

    CardMesh made;
    made.cards = uint32_t(cards.size());

    // The pictures: real bundles of this groom, from the fullest half of the cards.
    std::vector<uint32_t> full(cards.size());
    std::iota(full.begin(), full.end(), 0u);
    std::stable_sort(full.begin(), full.end(), [&](uint32_t a, uint32_t b) {
        return cards[a].strands.size() > cards[b].strands.size();
    });
    const uint32_t tiles = s.tiles, tw = s.tileWidth, th = tw * 4;
    made.imageWidth = tiles * tw;
    made.imageHeight = th;
    made.rgba.assign(size_t(made.imageWidth) * th * 4, 0);
    size_t opaque = 0;
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        const Card& card = cards[full[size_t(tile) * std::max<size_t>(1, full.size() / 2) / tiles]];
        std::vector<float> alpha(size_t(tw) * th), tone(alpha.size(), 1.f);
        // A sparse bundle would vanish in the distance: fill up with shifted copies.
        const uint32_t draws = std::max<uint32_t>(uint32_t(card.strands.size()), tw / 3);
        for (uint32_t d = 0; d < draws; ++d) {
            const uint32_t i = card.strands[d % card.strands.size()];
            const uint32_t seed = (tile + 1) * 7919u + d;
            const float shift = d < card.strands.size() ? 0.f : (hash01(seed) - 0.5f) * 1.2f;
            const float reachV = d < card.strands.size() ? 1.f : 0.75f + 0.25f * hash01(seed + 101);
            const float bright = 1 - s.variation * hash01(i * 31u + d);
            for (uint32_t y = 0; y < th; ++y) {
                const float t = (y + 0.5f) / th;
                if (t > reachV) break;
                const float at = t * s.segments;
                const uint32_t j = std::min(uint32_t(at), s.segments - 1);
                const float f = at - j;
                const auto lateral = [&](uint32_t k) {
                    return Vec3::dot(lines[i][k] - card.centre[k], card.side[k]) / card.half[k];
                };
                const float x = (std::clamp((lateral(j) * (1 - f) + lateral(j + 1) * f + shift) * 0.92f, -0.92f, 0.92f) * 0.5f + 0.5f) * tw;
                const float half = card.half[j] * (1 - f) + card.half[j + 1] * f;
                const float radius = strands[i].rootRadius * (1 - t) + strands[i].tipRadius * t;
                const float thick = std::max(radius / half * 0.5f * tw, 0.75f - 0.3f * t);
                for (int px = std::max(0, int(x - thick - 1)); px <= std::min(int(tw) - 1, int(x + thick + 1)); ++px) {
                    const float a = std::clamp(thick + 0.5f - std::abs(px + 0.5f - x), 0.f, 1.f);
                    float& have = alpha[size_t(y) * tw + px];
                    if (a > have) {
                        have = a;
                        tone[size_t(y) * tw + px] = bright;
                    }
                }
            }
        }
        for (uint32_t y = 0; y < th; ++y) {
            const float t = (y + 0.5f) / th;
            const Vec3 colour = s.rootColour * (1 - t) + s.tipColour * t;
            for (uint32_t x = 0; x < tw; ++x) {
                const size_t from = size_t(y) * tw + x, to = (size_t(y) * made.imageWidth + tile * tw + x) * 4;
                // Empty texels carry the hair colour too, so smaller mips get no dark rim.
                const float b = alpha[from] > 0 ? tone[from] : 1 - 0.5f * s.variation;
                const float rgb[3] = {colour.x * b, colour.y * b, colour.z * b};
                for (int k = 0; k < 3; ++k) made.rgba[to + k] = uint8_t(std::lround(std::clamp(rgb[k], 0.f, 1.f) * 255));
                made.rgba[to + 3] = uint8_t(std::lround(alpha[from] * 255));
                opaque += alpha[from] >= 0.5f;
            }
        }
    }
    made.coverage = float(opaque) / float(size_t(made.imageWidth) * th);

    for (const Card& card : cards) {
        const uint32_t base = uint32_t(made.positions.size());
        const uint32_t tile = std::min(uint32_t(hash01(card.middle * 17u + 3u) * tiles), tiles - 1);
        const bool mirrored = hash01(card.middle * 23u + 11u) < 0.5f;
        for (uint32_t j = 0; j <= s.segments; ++j) {
            const float t = float(j) / s.segments;
            for (int k = 0; k < 2; ++k) {
                const float sign = k ? 1.f : -1.f;
                made.positions.push_back(card.centre[j] + card.side[j] * (sign * card.half[j]));
                // Skin normals light a coat as one soft surface; bent outwards at the card's edges.
                made.normals.push_back(unit(card.normal + card.side[j] * (0.35f * sign), card.normal));
                const float across = (k != 0) != mirrored ? 1.f : 0.f;
                made.uvs.push_back(Vec2((tile + 0.01f + 0.98f * across) / tiles, 0.002f + 0.996f * t));
                made.owners.push_back(strands[card.middle].owner);
            }
            if (j) {
                const uint32_t a = base + 2 * j - 2;
                // Counter-clockwise seen from the normal's side.
                const Vec3 face = Vec3::cross(made.positions[a + 1] - made.positions[a], made.positions[a + 2] - made.positions[a]);
                if (Vec3::dot(face, card.normal) >= 0) {
                    made.indices.insert(made.indices.end(), {a, a + 1, a + 2, a + 1, a + 3, a + 2});
                } else {
                    made.indices.insert(made.indices.end(), {a, a + 2, a + 1, a + 1, a + 2, a + 3});
                }
            }
        }
    }
    out = std::move(made);
    error.clear();
    return true;
}
} // namespace Hair
