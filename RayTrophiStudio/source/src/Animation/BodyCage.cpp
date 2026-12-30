#include "Animation/BodyCage.h"
#include "BodyHeadBinding.h"
#include "Animation/BirdBody.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace RigBody {
namespace {
using json = nlohmann::json;
using V = RigMotion::V3;
using Weights = std::map<int, double>;
using Faces = std::vector<std::vector<int>>;

constexpr double Pi = 3.14159265358979323846;
constexpr int Half = 8;            // Quads from the top midline to the bottom midline.
constexpr int Lip = 5;             // Row of the mouth line.
constexpr int Top = 5, Low = 7;    // Rows of trunk faces replaced by a leg.

V operator+(const V &a, const V &b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V operator-(const V &a, const V &b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V operator*(const V &a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(const V &a, const V &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V cross(const V &a, const V &b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double norm(const V &a) { return std::sqrt(dot(a, a)); }
V unit(const V &a) { return a * (1 / norm(a)); }
double clamp01(double v) { return (std::min)((std::max)(v, 0.0), 1.0); }
double smooth(double u) { u = clamp01(u); return u * u * (3 - 2 * u); }

// The file is data on disk: check the shape before every read, a wrong type must not abort.
[[noreturn]] void bad(const std::string &what) { throw std::invalid_argument("invalid_body_definition: " + what); }
const json &get(const json &o, const char *key) {
    const auto it = o.is_object() ? o.find(key) : o.end();
    if (!o.is_object() || it == o.end()) bad(key);
    return *it;
}
double number(const json &v, const char *what) {
    if (!v.is_number() || !std::isfinite(v.get<double>())) bad(what);
    return v.get<double>();
}
std::vector<double> numbers(const json &v, size_t count, const char *what) {
    if (!v.is_array() || v.size() != count) bad(what);
    std::vector<double> out;
    for (const auto &e : v) out.push_back(number(e, what));
    return out;
}
std::vector<std::vector<double>> table(const json &v, size_t width, size_t least, const char *what) {
    if (!v.is_array() || v.size() < least || v.size() > 256) bad(what);
    std::vector<std::vector<double>> out;
    for (const auto &row : v) out.push_back(numbers(row, width, what));
    return out;
}
V point(const json &v, const char *what) {
    const auto p = numbers(v, 3, what);
    return {p[0], p[1], p[2]};
}
int whole(double v, int low, int high, const char *what) {
    if (v != std::floor(v) || v < low || v > high) bad(what);
    return static_cast<int>(v);
}

Weights blend(const Weights &a, const Weights &b, double u) {
    Weights out;
    for (const auto &[k, v] : a) out[k] = v * (1 - u);
    for (const auto &[k, v] : b) out[k] += v * u;
    for (auto it = out.begin(); it != out.end();) it = it->second > 1e-6 ? std::next(it) : out.erase(it);
    return out;
}

struct Cage {
    std::vector<V> points;
    std::vector<Weights> weights;
    Faces faces;
    std::vector<int> groups; // Part of the skin each face belongs to: body, mouth, nose.
    int group = 0;
    std::set<int> soft; // Skin around shoulders and hips, whose weights are averaged.

    int add(const V &p, const Weights &w) {
        points.push_back(p);
        weights.push_back(w);
        return static_cast<int>(points.size()) - 1;
    }
    void face(const std::vector<int> &ids) {
        std::vector<int> f;
        for (size_t k = 0; k < ids.size(); ++k)
            if (ids[k] != ids[(k + ids.size() - 1) % ids.size()]) f.push_back(ids[k]);
        if (f.size() > 2) faces.push_back(f), groups.push_back(group);
    }
    void bridge(const std::vector<int> &a, const std::vector<int> &b) {
        for (size_t k = 0; k < a.size(); ++k) {
            const size_t n = (k + 1) % a.size();
            face({a[k], a[n], b[n], b[k]});
        }
    }
};

// Section row: top z, top y, bottom z, bottom y, half width, widest height, roundness above, below.
V section(const std::vector<double> &r, int j) {
    const double a = Pi * j / Half, c = std::cos(a), s = (std::max)(std::sin(a), 0.0);
    const bool upper = 2 * j <= Half;
    const double e = upper ? r[6] : r[7];
    const double t = upper ? r[5] * (1 - std::pow((std::max)(c, 0.0), e))
                           : r[5] + (1 - r[5]) * std::pow((std::max)(-c, 0.0), e);
    const double x = j == 0 || j == Half ? 0.0 : r[4] * std::pow(s, e);
    return {x, r[1] + (r[3] - r[1]) * t, r[0] + (r[2] - r[0]) * t};
}

// Smooth weights along a run of joints.
class Chain {
  public:
    Chain(const RigMotion::Rig &rig, const std::vector<std::string> &names) {
        for (const auto &name : names) {
            const int i = rig.index(name);
            if (i < 0) throw std::invalid_argument("body_rig_missing_joint: " + name);
            joints_.push_back(i);
            points_.push_back({0, rig.rest[i].y, rig.rest[i].z});
        }
        arc_.push_back(0);
        for (size_t k = 1; k < points_.size(); ++k) {
            const double length = norm(points_[k] - points_[k - 1]);
            if (length < 1e-9) throw std::invalid_argument("body_rig_zero_length_bone: " + names[k]);
            arc_.push_back(arc_.back() + length);
        }
    }
    // blend: half width of the change-over; below: moves it past the joint, in half widths.
    Weights at(const V &position, double blend = .45, double below = 0) const {
        const V q{0, position.y, position.z};
        const int count = static_cast<int>(points_.size()) - 1;
        double best = 1e9, s = 0;
        for (int k = 0; k < count; ++k) {
            const V d = points_[k + 1] - points_[k];
            const double t = clamp01(dot(q - points_[k], d) / dot(d, d));
            const double gap = norm(q - points_[k] - d * t);
            if (gap < best) best = gap, s = arc_[k] + t * norm(d);
        }
        const int bone = (std::min)(static_cast<int>(std::upper_bound(arc_.begin(), arc_.end(), s) - arc_.begin()) - 1, count - 1);
        Weights w{{joints_[bone], 1.0}};
        for (const auto &[joint, a, b] : {std::array<int, 3>{bone, bone - 1, bone}, std::array<int, 3>{bone + 1, bone, bone + 1}}) {
            if (a < 0 || b >= count) continue;
            const double r = blend * (std::min)(arc_[a + 1] - arc_[a], arc_[b + 1] - arc_[b]);
            const double u = smooth((s - arc_[joint] + r * (1 - below)) / (2 * r));
            if (u <= 0 && joint == bone) w = {{joints_[a], 1.0}};
            else if (u > 0 && u < 1) w = {{joints_[a], 1 - u}, {joints_[b], u}};
        }
        return w;
    }

  private:
    std::vector<int> joints_;
    std::vector<V> points_;
    std::vector<double> arc_;
};

struct Builder {
    const RigMotion::Rig &rig;
    const json &body;
    Cage c;
    std::vector<std::vector<int>> grid;
    int first = 0, skull = 0, last = 0;

    int joint(const std::string &name) const {
        const int i = rig.index(name);
        if (i < 0) throw std::invalid_argument("body_rig_missing_joint: " + name);
        return i;
    }
    Weights bone(const std::string &name) const { return {{joint(name), 1.0}}; }
    std::pair<int, int> span(const json &limb) const {
        const auto f = numbers(get(limb, "faces"), 2, "leg faces");
        const int a = first + whole(f[0], 1, 255, "leg faces");
        return {a, a + whole(f[1] - f[0], 4, 4, "leg faces cover four sections")};
    }

    void build() {
        const json &trunk = get(body, "trunk");
        const Chain spine(rig, {"pelvis", "spine.1", "spine.2", "spine.3", "chest", "neck.1", "neck.2", "neck.3", "head", "head.tip"});
        const Chain tail(rig, {"pelvis", "tail.1", "tail.2", "tail.3", "tail.4", "tail.tip"});
        auto rows = table(get(trunk, "tail"), 8, 2, "trunk tail");
        const auto bodies = table(get(trunk, "body"), 8, 6, "trunk body");
        const auto heads = table(get(trunk, "head"), 8, 6, "trunk head");
        std::reverse(rows.begin(), rows.end());
        first = static_cast<int>(rows.size());
        skull = first + static_cast<int>(bodies.size());
        rows.insert(rows.end(), bodies.begin(), bodies.end());
        rows.insert(rows.end(), heads.begin(), heads.end());
        last = static_cast<int>(rows.size()) - 1;
        for (int i = 0; i <= last; ++i) {
            const V middle = (section(rows[i], 0) + section(rows[i], Half)) * .5;
            const Weights w = i < first ? tail.at(middle) : i == first ? bone("pelvis") : spine.at(middle);
            std::vector<int> ring;
            for (int j = 0; j <= Half; ++j) {
                const auto bound = BodyHeadBinding::ringWeights(w, i - skull, j,
                                                                rig.index("head"), body);
                ring.push_back(c.add(section(rows[i], j), bound));
            }
            grid.push_back(ring);
        }
        const json &legs = get(body, "legs");
        for (const char *name : {"front", "hind"}) limbRoot(name, get(legs, name));
        for (int i = first + 1; i < skull - 2; ++i) c.soft.insert(grid[i].begin(), grid[i].end());

        std::set<std::pair<int, int>> skip;
        for (const char *name : {"front", "hind"}) {
            const auto [a, b] = span(get(legs, name));
            for (int i = a; i < b; ++i)
                for (int j = Top; j < Low; ++j) skip.insert({i, j});
        }
        const json &ear = get(body, "ear");
        const auto earFaces = numbers(get(ear, "faces"), 3, "ear faces");
        const int row0 = skull + whole(earFaces[0], 0, last - skull - 1, "ear faces");
        const int j0 = whole(earFaces[1], 1, Half - 3, "ear faces");
        whole(earFaces[2] - earFaces[1], 2, 2, "ear covers two faces");
        for (int j = j0; j < j0 + 2; ++j) skip.insert({row0, j});
        const auto eyeFace = numbers(get(get(body, "eye"), "face"), 2, "eye face");
        const int ei = skull + whole(eyeFace[0], 0, last - skull - 2, "eye face"), ej = whole(eyeFace[1], 1, Lip - 2, "eye face");
        for (int p = 0; p < 2; ++p)
            for (int q = 0; q < 2; ++q) skip.insert({ei + p, ej + q});

        head(trunk, skip);
        const auto tip = numbers(get(trunk, "tail_tip"), 2, "tail_tip");
        const int t = c.add({0, tip[1], tip[0]}, bone("tail.4"));
        for (int j = 0; j < Half; j += 2) c.face({grid[0][j], grid[0][j + 1], grid[0][j + 2], t});
        earCup(ear, row0, j0);
        eyelids(get(body, "eye"), ei, ej);
        for (const char *name : {"front", "hind"}) leg(name, get(legs, name));
        mirror();
    }

    // Trunk skin near a limb root follows the limb: the shoulder blade above, the upper arm below it.
    void limbRoot(const std::string &name, const json &limb) {
        const auto [a, b] = span(limb);
        if (a < 3 || b >= skull - 1) bad("leg faces");
        // ONB-1B: twelve shared coarse trunk/limb vertices are authored
        // prior to weighting, smoothing and subdivision, never post-clipped.
        if (limb.contains("seam_m")) {
            std::vector<int> loop={grid[b][Top+1]};
            for(int i=b;i>=a;--i)loop.push_back(grid[i][Top]);
            loop.push_back(grid[a][Top+1]);
            for(int i=a;i<=b;++i)loop.push_back(grid[i][Low]);
            const auto seam=table(limb["seam_m"],3,loop.size(),"leg seam_m");
            if(seam.size()!=loop.size())bad("leg seam_m size");
            for(size_t i=0;i<loop.size();++i){const auto &p=seam[i];if(p[0]<=0)bad("leg seam_m x");c.points[loop[i]]=V{p[0],p[1],p[2]};}
        }
        const bool front = name == "front";
        const std::string side = "left_" + name + ".";
        const Chain chain(rig, front ? std::vector<std::string>{side + "scapula", side + "upper", side + "lower"}
                                     : std::vector<std::string>{side + "upper", side + "lower"});
        const double back = front ? 1.2 : 2.0, ahead = front ? 3.5 : 2.0;   // a long reach back folds the flank
        static const double share[2][Half] = {{0, 0, .08, .25, .45, .6, .5, .2}, {0, .35, .65, .85, .9, .9, .75, .35}};
        for (int i = a - 3; i < b + 4; ++i) {
            const double along = smooth(1 - (std::max)({0.0, (a - i) / back, (i - b) / ahead}));
            for (int j = 1; j < Half; ++j) {
                auto &w = c.weights[grid[i][j]];
                w = blend(w, chain.at(c.points[grid[i][j]]), share[front][j] * along);
            }
        }
    }

    // From the corner forward the lip row splits into an upper and a lower lip with a pocket inside;
    // the jaw bone carries everything under the mouth line.
    void head(const json &trunk, const std::set<std::pair<int, int>> &skip) {
        const json &mouth = get(trunk, "mouth");
        const int corner = skull + whole(number(get(mouth, "corner"), "mouth corner"), 1, last - skull - 1, "mouth corner");
        const auto line = table(get(mouth, "line"), 2, 2, "mouth line");
        const double rise = number(get(mouth, "rise"), "mouth rise");
        const double fine = rise / .006; // Millimetre details of lips and nose, 1 on the wolf.
        const double deep = (std::min)(fine, (line.back()[0] - line.front()[0]) / .074); // Their depth, less in a short mouth.
        // 0: the lower lip is tucked straight up behind the upper one, 1: closed across a sloping mouth.
        const double steep = (line.front()[1] - line.back()[1]) / (line.back()[0] - line.front()[0]);
        const double seal = mouth.contains("seal") ? std::clamp(number(mouth["seal"], "mouth seal"), 0.0, 1.5) : 0.0;
        const int count = static_cast<int>(line.size());
        if (corner + count - 1 != last) bad("mouth line needs one point per section from the corner to the nose");
        // How far the lower lip rises behind the upper one, corner to front.
        static const double tuck[5] = {.0280, .0120, .0095, .0090, .0160};
        const Weights skullBone = bone("head"), jaw = bone("jaw");
        std::vector<int> upper(last + 1), lower(last + 1), palate(last + 1), floor(last + 1);
        for (int k = 0; k < count; ++k) {
            const int i = corner + k, v = grid[i][Lip];
            const double z = line[k][0], y = line[k][1], x = c.points[v].x * (k ? 1.0 : .98);
            c.points[v] = {x, y, z};
            upper[i] = lower[i] = v;
            if (k) {
                const double up = tuck[k == count - 1 ? 4 : (std::min)(k - 1, 3)] * fine;
                lower[i] = c.add({x * (.86 + .1 * seal), y + up, z + up * steep * seal - (k == count - 1 ? .009 : .003) * deep * (1 - seal)}, jaw);
                palate[i] = c.add({0, y + (k < count - 1 ? rise : -.002 * fine), z - .002 * deep}, skullBone);
                floor[i] = c.add({0, y - .004 * fine, z - .006 * deep}, jaw);
            } else {
                palate[i] = c.add({0, y + .004 * fine, z}, skullBone);
                floor[i] = c.add({0, y - .003 * fine, z}, blend(skullBone, jaw, .5));
            }
        }
        for (int i = skull + 1; i <= last; ++i)
            for (int j = Lip; j <= Half; ++j) {
                auto &w = c.weights[grid[i][j]];
                if (i == corner && j == Lip) {
                    w = blend(skullBone, jaw, .45);
                } else if (j > Lip) {
                    const double share = smooth(double(i - skull) / (corner + 1 - skull)) * (j == Lip + 1 && i <= corner ? .7 : 1);
                    w = blend(w, jaw, share);
                } else if (i > corner) {
                    w = skullBone;
                }
            }
        for (int i = 0; i < last; ++i)
            for (int j = 0; j < Half; ++j) {
                if (skip.count({i, j})) continue;
                const bool lip = i >= corner && j == Lip;
                c.face({lip ? lower[i] : grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], lip ? lower[i + 1] : grid[i + 1][j]});
            }
        for (int i = corner; i < last; ++i) {
            c.group = i > corner ? 1 : 2; // Dark skin where the lips meet.
            c.face({upper[i], palate[i], palate[i + 1], upper[i + 1]});
            c.face({floor[i], lower[i], lower[i + 1], floor[i + 1]});
        }
        c.group = 2;
        c.face({upper[corner], floor[corner], palate[corner]});
        c.group = 0;

        // Snout end: a nose pad ring with a nostril on the upper jaw, a plain cap on the chin.
        const auto nose = numbers(get(trunk, "nose"), 5, "nose");
        const double tz = nose[0], ty = nose[1], bz = nose[2], by = nose[3], w = nose[4];
        const auto &g = grid[last];
        const int n0 = c.add({0, ty, tz - .003 * fine}, skullBone), n1 = c.add({w * .85, ty - .001 * fine, tz - .003 * fine}, skullBone);
        const int n2 = c.add({w, (ty + by) / 2 + .002 * fine, (tz + bz) / 2 + .001 * fine}, skullBone), n3 = c.add({w * .55, by + .001 * fine, bz}, skullBone);
        const int n4 = c.add({0, by, bz + .001 * fine}, skullBone), m = c.add({0, (ty + by) / 2 + .001 * fine, tz + .004 * fine}, skullBone);
        const json &nostril = get(trunk, "nostril");
        const V o = point(get(nostril, "center"), "nostril");
        const auto size = numbers(get(nostril, "size"), 2, "nostril");
        // The opening turns outward, then upward (degrees).
        const auto turn = nostril.contains("turn") ? numbers(nostril["turn"], 2, "nostril turn") : std::vector<double>{0, 0};
        const double yaw = turn[0] * Pi / 180, lift = turn[1] * Pi / 180;
        const V side{std::cos(yaw), 0, -std::sin(yaw)}, raise{-std::sin(yaw) * std::sin(lift), std::cos(lift), -std::cos(yaw) * std::sin(lift)};
        const V inward{-std::sin(yaw) * std::cos(lift), -std::sin(lift), -std::cos(yaw) * std::cos(lift)};
        // The wing of the nose follows an opening on the side.
        if (nostril.contains("turn")) {
            c.points[n1] = o + side * (size[0] * 2.2) + raise * (size[1] * 1.7);
            c.points[n2] = o + side * (size[0] * 2.2) + raise * (size[1] * -1.7);
        }
        c.face({g[0], g[1], n1, n0});
        c.face({g[1], g[2], n2, n1});
        c.face({g[2], g[3], n3, n2});
        c.face({g[3], g[4], n4, n3});
        c.face({g[4], upper[last], palate[last], n4});
        // Without a pad only the nostrils are dark.
        const int pad = !trunk.contains("nose_pad") || trunk["nose_pad"] != false ? 2 : 0;
        c.group = pad;
        c.face({m, n2, n3, n4});
        std::vector<int> base = {n0, n1, n2, m};
        for (const auto &[scale, depth] : {std::pair<double, double>{1.5, 0}, {1.0, .0005 * fine}, {.8, number(get(nostril, "depth"), "nostril")}}) {
            std::vector<int> ring;
            for (const auto &[a, b] : {std::pair<int, int>{-1, 1}, {1, 1}, {1, -1}, {-1, -1}})
                ring.push_back(c.add(o + side * (size[0] * a * scale) + raise * (size[1] * b * scale) + inward * depth, skullBone));
            c.group = scale == .8 ? 2 : pad;
            c.bridge(base, ring);
            base = ring;
        }
        c.face(base);
        c.group = 0;
        const int d = c.add({0, (c.points[floor[last]].y + c.points[g[Half]].y) / 2, c.points[lower[last]].z + .004 * fine}, jaw);
        c.face({lower[last], g[6], d, floor[last]});
        c.face({g[6], g[7], g[8], d});
    }

    // A flattened cup; the middle front vertex is pushed back to hollow it.
    void earCup(const json &ear, int row0, int j0) {
        std::vector<int> rim;
        for (int j = j0; j <= j0 + 2; ++j) rim.push_back(grid[row0][j]);
        for (int j = j0 + 2; j >= j0; --j) rim.push_back(grid[row0 + 1][j]);
        const auto rings = table(get(ear, "rings"), 6, 1, "ear rings");
        const double yaw = number(get(ear, "yaw"), "ear yaw") * Pi / 180;
        const V across{std::cos(yaw), -.25, -std::sin(yaw)}, front{std::sin(yaw), 0, std::cos(yaw)};
        const Weights root = bone("left_ear"), mid = bone("left_ear.mid");
        auto loop = rim;
        static const double side[6] = {-1, 0, 1, 1, 0, -1}, depth[6] = {-.5, -1, -.5, .55, 0, .55};
        for (size_t k = 0; k < rings.size(); ++k) {
            const auto &r = rings[k];
            std::vector<int> ring;
            for (int q = 0; q < 6; ++q) {
                const double push = q == 4 ? r[4] * .55 - r[5] : r[4] * depth[q];
                ring.push_back(c.add(V{r[0], r[1], r[2]} + across * (r[3] * side[q] * (q < 3 ? 1 : .92)) + front * push,
                                     k == 0 ? root : k == 1 ? blend(root, mid, .5) : mid));
            }
            c.bridge(loop, ring);
            loop = ring;
        }
        const int t = c.add(point(get(ear, "tip"), "ear tip"), mid);
        for (int k = 0; k < 6; k += 2) c.face({loop[k], loop[(k + 1) % 6], loop[(k + 2) % 6], t});
        for (int v : rim) c.weights[v] = blend(c.weights[v], root, .3);
    }

    // Four skin quads become rings of eight; the lids lie on the eyeball, a pocket sits behind it.
    void eyelids(const json &eye, int ei, int ej) {
        const V o = point(get(eye, "center"), "eye center");
        const double width = number(get(eye, "width"), "eye width"), height = number(get(eye, "height"), "eye height");
        const double radius = number(get(eye, "radius"), "eye radius"), slant = number(get(eye, "slant"), "eye slant") * Pi / 180;
        const V out = unit({1, .10, number(get(eye, "forward"), "eye forward")});
        V ahead = unit(cross(out, {0, 1, 0}));
        if (ahead.z < 0) ahead = ahead * -1;
        V up = cross(ahead, out);
        if (up.y < 0) up = up * -1;
        const V ax = ahead * std::cos(slant) - up * std::sin(slant), ay = up * std::cos(slant) + ahead * std::sin(slant);
        const Weights skullBone = bone("head");
        std::vector<int> base;
        for (const auto &[p, q] : {std::pair<int, int>{0, 0}, {1, 0}, {2, 0}, {2, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}})
            base.push_back(grid[ei + p][ej + q]);
        // GOZ-1 (A): capture original head cage triangles before expanding the 8 eye-frame vertices.
        struct Tri { V a, b, c; };
        std::vector<Tri> headTris;
        for (int iG = skull; iG < static_cast<int>(grid.size()) - 1; ++iG) {
            const auto &rowA = grid[iG], &rowB = grid[iG + 1];
            for (size_t jG = 0; jG + 1 < rowA.size(); ++jG) {
                const V p00 = c.points[rowA[jG]], p10 = c.points[rowB[jG]];
                const V p11 = c.points[rowB[jG + 1]], p01 = c.points[rowA[jG + 1]];
                headTris.push_back({p00, p10, p11});
                headTris.push_back({p00, p11, p01});
            }
        }
        auto projectAlongOut = [&](const V &ptPlane, double fallbackDepth, bool &hit) -> V {
            bool found = false;
            double bestT = fallbackDepth, bestErr = 1e9;
            for (const auto &t : headTris) {
                const V e1 = t.b - t.a, e2 = t.c - t.a;
                const V h = cross(out, e2);
                const double det = dot(e1, h);
                if (std::fabs(det) < 1e-10) continue;
                const double inv = 1.0 / det;
                const V s = ptPlane - t.a;
                const double uB = dot(s, h) * inv;
                if (uB < -1e-4 || uB > 1.0 + 1e-4) continue;
                const V q = cross(s, e1);
                const double vB = dot(out, q) * inv;
                if (vB < -1e-4 || uB + vB > 1.0 + 1e-4) continue;
                const double tHit = dot(e2, q) * inv;
                const double err = std::fabs(tHit - fallbackDepth);
                if (err < bestErr) {
                    bestErr = err;
                    bestT = tHit;
                    found = true;
                }
            }
            hit = found;
            return ptPlane + out * bestT;
        };
        const std::array<int, 8> angles{135, 90, 45, 0, -45, -90, -135, 180};
        const double r1W = width * 1.22, r1H = height * 1.50;
        const double minW = r1W * 1.36, minH = r1H * 1.36;
        for (size_t k = 0; k < 8; ++k) {
            const double a = angles[k] * Pi / 180;
            const double u = std::cos(a), v = std::sin(a);
            const V rel = c.points[base[k]] - o;
            const double px0 = dot(rel, ax), py0 = dot(rel, ay), pd = dot(rel, out);
            double px = px0, py = py0;
            const double proj = (px / minW) * u + (py / minH) * v;
            bool moved = false;
            if (proj < 1.0) {
                px += (1.0 - proj) * u * minW;
                py += (1.0 - proj) * v * minH;
                moved = true;
            }
            const double eNorm = std::hypot(px / minW, py / minH);
            if (eNorm < 1.0 && eNorm > 1e-9) {
                px /= eNorm;
                py /= eNorm;
                moved = true;
            }
            if (moved) {
                bool hit = false;
                V projPt = projectAlongOut(o + ax * px + ay * py, pd, hit);
                if (!hit || projPt.x < 0.004) {
                    double loS = 0.0, hiS = 1.0;
                    V bestPt = c.points[base[k]];
                    for (int it = 0; it < 8; ++it) {
                        const double ms = 0.5 * (loS + hiS);
                        bool ok = false;
                        const V cand = projectAlongOut(o + ax * (px0 + (px - px0) * ms) + ay * (py0 + (py - py0) * ms), pd, ok);
                        if (ok && cand.x >= 0.004) {
                            bestPt = cand;
                            loS = ms;
                        } else {
                            hiS = ms;
                        }
                    }
                    projPt = bestPt;
                }
                c.points[base[k]] = projPt;
            }
        }
        std::array<V, 8> basePts, r1Pts, r0Pts;
        std::array<double, 8> baseDepths, r2Depths;
        for (size_t k = 0; k < 8; ++k) {
            basePts[k] = c.points[base[k]];
            baseDepths[k] = dot(basePts[k] - o, out);
            const double a = angles[k] * Pi / 180;
            const V f2 = ax * (width * std::cos(a)) + ay * (height * std::sin(a));
            const double reach2 = radius * 1.25;
            r2Depths[k] = std::sqrt((std::max)(reach2 * reach2 - dot(f2, f2), radius * .38 * radius * .38));
            const V flat1 = ax * (r1W * std::cos(a)) + ay * (r1H * std::sin(a));
            const double d1 = 0.45 * baseDepths[k] + 0.55 * r2Depths[k];
            r1Pts[k] = o + flat1 + out * d1;
            r0Pts[k] = (basePts[k] + r1Pts[k]) * 0.5;
        }
        const bool lids = rig.index("left_lid.upper") >= 0 && rig.index("left_lid.lower") >= 0;
        // Width, height, lift over the eyeball in radii, share of the lid bones; the last ring is the pocket.
        const std::array<std::array<double, 4>, 4> rings{
            {{1.75, 2.3, .30, 0}, {1.22, 1.5, .40, .45}, {1.0, 1.0, .25, 1}, {.96, .92, -1, 1}}};
        for (size_t ringIdx = 0; ringIdx < rings.size(); ++ringIdx) {
            const auto &r = rings[ringIdx];
            c.group = r[2] < 0 ? 2 : 0;
            std::vector<int> ring;
            for (size_t k = 0; k < 8; ++k) {
                const double a = angles[k] * Pi / 180;
                V pt;
                if (ringIdx == 0) {
                    pt = r0Pts[k];
                } else if (ringIdx == 1) {
                    pt = r1Pts[k];
                } else {
                    const V flat = ax * (width * r[0] * std::cos(a)) + ay * (height * r[1] * std::sin(a));
                    const double reach = radius * (1 + r[2]);
                    const double depth = r[2] < 0 ? -.004 : std::sqrt((std::max)(reach * reach - dot(flat, flat), radius * .38 * radius * .38));
                    pt = o + flat + out * depth;
                }
                // The margins follow the lid bones, the two corners stay on the skull.
                const double lid = lids ? r[3] * (std::min)(1.0, std::abs(std::sin(a)) * 1.8) : 0;
                ring.push_back(c.add(pt,
                                     lid > 0 ? blend(skullBone, bone(std::sin(a) > 0 ? "left_lid.upper" : "left_lid.lower"), lid) : skullBone));
            }
            c.bridge(base, ring);
            base = ring;
        }
        const int m = c.add(o - out * .005, skullBone);
        for (int k = 0; k < 8; k += 2) c.face({base[k], base[k + 1], base[(k + 2) % 8], m});
        c.group = 0;
    }

    void leg(const std::string &name, const json &limb) {
        const std::string side = "left_" + name + ".";
        const bool front = name == "front";
        const auto [a, b] = span(limb);
        std::vector<std::string> names;
        for (const char *part : {"scapula", "upper", "lower", "wrist", "toe", "tip"})
            if (front || std::string(part) != "scapula") names.push_back(side + part);
        const Chain chain(rig, names);
        // Front, lateral side front to back, back, medial side back to front.
        std::vector<int> loop = {grid[b][Top + 1]};
        for (int i = b; i >= a; --i) loop.push_back(grid[i][Top]);
        loop.push_back(grid[a][Top + 1]);
        for (int i = a; i <= b; ++i) loop.push_back(grid[i][Low]);
        const Weights trunk = bone(front ? "chest" : "pelvis");
        const auto rings = table(get(limb, "rings"), 6, 4, "leg rings");
        const auto frontX=limb.contains("ring_front_x_m")?numbers(limb["ring_front_x_m"],rings.size(),"ring_front_x_m"):std::vector<double>(rings.size(),0.);
        for(double v:frontX)if(std::abs(v)>.15)bad("ring_front_x_m range");
        for (size_t k = 0; k < rings.size(); ++k) {
            const auto &r = rings[k];
            const V f{r[4]+frontX[k], r[1], r[0]}, back{r[4], r[3], r[2]}, mid = (f + back) * .5, half = (f - back) * .5;
            Weights w = chain.at(mid, .12, 1.2);   // a ring shared half and half goes flat when the wrist folds
            if (k < 2) w = blend(w, trunk, front ? (k ? 0 : .05) : (k ? .06 : .22));
            std::vector<int> ring;
            for (int q = 0; q < 12; ++q) {
                const double t = q * 30 * Pi / 180;
                ring.push_back(c.add(mid + half * std::cos(t) + V{r[5] * std::sin(t), 0, 0}, w));
            }
            c.bridge(loop, ring);
            loop = ring;
            if (k < 3) c.soft.insert(ring.begin(), ring.end());
        }
        const json &toes = get(limb, "toes");
        const auto length = numbers(get(toes, "length"), 4, "toe length");
        const double spread = number(get(toes, "spread"), "toe spread"), tallness = number(get(toes, "height"), "toe height");
        const Weights tip = bone(side + "tip"), toe = blend(tip, bone(side + "toe"), .35);
        if (toes.contains("hoof")) {              // one horny wall from the coronet to the ground: front z, back z, half width
            const auto hoof = numbers(toes["hoof"], 3, "hoof");
            std::vector<V> start;
            for (int v : loop) start.push_back(c.points[v]);
            const double centre = start[0].x;
            c.group = 2;
            for (int s = 0; s < 3; ++s) {
                static const double out[3] = {.30, .97, .96}, down[3] = {.12, .90, 1.0};
                std::vector<int> ring;
                for (int q = 0; q < 12; ++q) {
                    const double t = q * 30 * Pi / 180;
                    const V p = start[q], g{centre + hoof[2] * std::sin(t), .002, (hoof[0] + hoof[1]) / 2 + (hoof[0] - hoof[1]) / 2 * std::cos(t)};
                    ring.push_back(c.add(V{p.x + (g.x - p.x) * out[s], p.y + (g.y - p.y) * down[s], p.z + (g.z - p.z) * out[s]}, tip));
                }
                c.bridge(loop, ring);
                loop = ring;
            }
            c.face(loop);
            c.group = 0;
            return;
        }
        static const std::vector<int> starts[4] = {{1, 2, 3, 4, 5}, {0, 1, 5, 6}, {11, 0, 6, 7}, {11, 7, 8, 9, 10}};
        for (int k = 0; k < 4; ++k) {
            std::vector<int> base;
            for (int q : starts[k]) base.push_back(loop[q]);
            std::vector<V> start;
            V o;
            for (int v : base) start.push_back(c.points[v]), o = o + c.points[v];
            o = o * (1.0 / start.size());
            double low = 1e9, high = -1e9;
            for (const V &p : start) low = (std::min)(low, p.y), high = (std::max)(high, p.y);
            if (length[k] <= 0 || high - low < 1e-6) bad("toe size");
            const V forward{spread * (1.5 - k) / length[k] * 2, 0, 1};
            for (int s = 0; s < 3; ++s) {
                static const double step[3] = {.30, .78, 1.0}, wide[3] = {1.10, 1.10, .86}, tall[3] = {1.12, .92, .62}, lift[3] = {.004, 0, -.001};
                std::vector<int> ring;
                for (const V &p : start) {
                    V q = o + forward * (length[k] * step[s]);
                    q.x += (p.x - o.x) * wide[s];
                    q.y = .002 + (tallness + lift[s]) * tall[s] * ((p.y - low) / (high - low)) + (s == 2 ? .004 : 0);
                    ring.push_back(c.add(q, s == 0 ? toe : tip));
                }
                c.bridge(base, ring);
                base = ring;
            }
            c.face(base);
        }
    }

    int opposite(int i) const {
        const auto &name = rig.names[i];
        return name.compare(0, 5, "left_") == 0 ? joint("right_" + name.substr(5)) : i;
    }

    // Drops skin replaced by limbs, orients the half and adds the other side; midline points are shared.
    void mirror() {
        std::set<int> used;
        for (const auto &f : c.faces) used.insert(f.begin(), f.end());
        std::unordered_map<int, int> at;
        Cage out;
        for (int v : used) at[v] = out.add(c.points[v], c.weights[v]);
        for (auto &f : c.faces)
            for (int &v : f) v = at[v];
        out.faces = c.faces;
        out.groups = c.groups;
        out.groups.insert(out.groups.end(), c.groups.begin(), c.groups.end());
        orient(out.faces);
        const int n = static_cast<int>(out.points.size());
        std::vector<int> other(n);
        for (int v = 0; v < n; ++v) {
            const V p = out.points[v];
            if (std::abs(p.x) < 1e-9) {
                other[v] = v;
                continue;
            }
            Weights w;
            for (const auto &[k, value] : out.weights[v]) w[opposite(k)] += value;
            other[v] = out.add({-p.x, p.y, p.z}, w);
        }
        const size_t half = out.faces.size();
        for (size_t k = 0; k < half; ++k) {
            std::vector<int> f(out.faces[k].rbegin(), out.faces[k].rend());
            for (int &v : f) v = other[v];
            out.faces.push_back(f);
        }
        for (int v : c.soft)
            if (at.count(v)) out.soft.insert(at[v]), out.soft.insert(other[at[v]]);
        c = std::move(out);
    }

    static void orient(Faces &faces) {
        std::map<std::pair<int, int>, std::vector<int>> edges;
        for (size_t k = 0; k < faces.size(); ++k)
            for (size_t q = 0; q < faces[k].size(); ++q)
                edges[std::minmax({faces[k][q], faces[k][(q + 1) % faces[k].size()]})].push_back(static_cast<int>(k));
        std::vector<char> done(faces.size(), 0);
        std::vector<int> todo = {0};
        size_t reached = 1;
        done[0] = 1;
        while (!todo.empty()) {
            const auto f = faces[todo.back()];
            todo.pop_back();
            for (size_t q = 0; q < f.size(); ++q) {
                const int a = f[q], b = f[(q + 1) % f.size()];
                for (int o : edges[std::minmax({a, b})]) {
                    if (done[o]) continue;
                    auto &g = faces[o];
                    for (size_t e = 0; e < g.size(); ++e)
                        if (g[e] == a && g[(e + 1) % g.size()] == b) {
                            std::reverse(g.begin(), g.end());
                            break;
                        }
                    done[o] = 1;
                    ++reached;
                    todo.push_back(o);
                }
            }
        }
        if (reached != faces.size()) throw std::invalid_argument("body_cage_not_one_piece");
    }
};

double volume(const std::vector<V> &points, const Faces &faces, const V &origin = {}) {
    double sum = 0;
    for (const auto &f : faces)
        for (size_t k = 1; k + 1 < f.size(); ++k)
            sum += dot(points[f[0]] - origin, cross(points[f[k]] - origin, points[f[k + 1]] - origin));
    return sum / 6;
}

std::vector<V> pointNormals(const std::vector<V> &points, const Faces &faces) {
    std::vector<V> out(points.size());
    for (const auto &f : faces) {
        const V d = f.size() == 4 ? cross(points[f[2]] - points[f[0]], points[f[3]] - points[f[1]])
                                  : cross(points[f[1]] - points[f[0]], points[f[2]] - points[f[0]]);
        for (int v : f) out[v] = out[v] + d;
    }
    for (V &n : out) n = n * (1 / (std::max)(norm(n), 1e-30));
    return out;
}

struct Surface {
    std::vector<V> points;
    std::vector<double> weights; // points x joints
    Faces faces;
    std::vector<int> groups; // One per face, see Cage.
    size_t joints = 0;
};

// KAVAL-1. Rest-local bands are expressed in adjacent bone lengths, so
// the same schema applies to differently sized animals and subdivision levels.
void tightJoints(Surface &s, const RigMotion::Rig &rig, const json &body) {
    if (!body.contains("joint_band")) return;
    const auto &cfg = body["joint_band"];
    if (!cfg.is_object()) bad("joint_band");
    if (cfg.contains("enabled")) {
        if (!cfg["enabled"].is_boolean()) bad("joint_band enabled");
        if (!cfg["enabled"].get<bool>()) return;
    }
    for (const char *limb : {"left_hind", "left_front", "right_hind", "right_front"}) {
        const bool hind = std::string(limb).find("hind") != std::string::npos;
        const auto band = numbers(get(cfg, hind ? "hind" : "front"), 5, "joint_band");
        for (size_t n = 0; n < 4; ++n) {
            if (band[n] <= 0 || band[n] > 1) bad("joint_band fraction");
        }
        if (band[4] < 0 || band[4] > 4) bad("joint_band hock bias");
        std::array<int, 4> ids;
        std::array<V, 4> rest;
        size_t k = 0;
        for (const char *key : {"lower", "wrist", "toe", "tip"}) {
            ids[k] = rig.index(std::string(limb) + "." + key);
            if (ids[k] < 0) bad("joint_band missing joint");
            rest[k] = rig.rest[ids[k]];
            ++k;
        }
        std::array<double, 3> length;
        for (size_t n = 0; n < length.size(); ++n) {
            length[n] = norm(rest[n + 1] - rest[n]);
            if (length[n] < 1e-9) bad("joint_band zero length");
        }
        const V axis = (rest[2] - rest[1]) * (1 / length[1]);
        const double pr = band[0] * length[0], di = band[1] * length[1];
        const double fr = band[2] * length[1], ft = band[3] * length[2];
        for (size_t n = 0; n < s.points.size(); ++n) {
            double *w = s.weights.data() + n * s.joints;
            double own = 0;
            for (int id : ids) own += w[id];
            if (own <= .98) continue;
            const V &q = s.points[n];
            double a = dot(q - rest[1], axis);
            const double b = dot(q - rest[2], axis);
            if (hind) {
                a += band[4] * (std::max)(0., rest[1].z - q.z - .04 * length[1]);
            }
            const double u = smooth((a + pr) / (pr + di));
            const double v = smooth((b + fr) / (fr + ft));
            const double foot = w[ids[2]] + w[ids[3]];
            const double hoof = foot > 1e-12 ? w[ids[3]] / foot : 0.;
            std::fill(w, w + s.joints, 0.);
            w[ids[0]] = 1 - u;
            w[ids[1]] = u * (1 - v);
            w[ids[2]] = u * v * (1 - hoof);
            w[ids[3]] = u * v * hoof;
        }
    }
}

// Values per point pass through the same Catmull-Clark rule, whether positions or weights.
std::vector<double> refine(const std::vector<double> &v, size_t width, const Faces &faces,
                           const std::vector<std::pair<int, int>> &edges, const std::vector<std::array<int, 2>> &sides) {
    const size_t n = v.size() / width, f0 = n * width, e0 = f0 + faces.size() * width;
    std::vector<double> out(e0 + edges.size() * width, 0.0), mids(f0, 0.0), around(f0, 0.0);
    std::vector<int> valence(n, 0);
    for (size_t k = 0; k < faces.size(); ++k) {
        double *f = &out[f0 + k * width];
        for (int p : faces[k])
            for (size_t w = 0; w < width; ++w) f[w] += v[p * width + w] / faces[k].size();
        for (int p : faces[k])
            for (size_t w = 0; w < width; ++w) around[p * width + w] += f[w];
    }
    for (size_t k = 0; k < edges.size(); ++k) {
        const size_t a = edges[k].first, b = edges[k].second;
        ++valence[a], ++valence[b];
        const double *f = &out[f0 + sides[k][0] * width], *g = &out[f0 + sides[k][1] * width];
        for (size_t w = 0; w < width; ++w) {
            const double sum = v[a * width + w] + v[b * width + w];
            mids[a * width + w] += sum / 2;
            mids[b * width + w] += sum / 2;
            out[e0 + k * width + w] = (sum + f[w] + g[w]) / 4;
        }
    }
    for (size_t p = 0; p < n; ++p)
        for (size_t w = 0; w < width; ++w) {
            const size_t i = p * width + w;
            const double m = valence[p];
            out[i] = (around[i] / m + 2 * mids[i] / m + (m - 3) * v[i]) / m;
        }
    return out;
}

void subdivide(Surface &s) {
    std::unordered_map<uint64_t, int> index;
    std::vector<std::pair<int, int>> edges;
    std::vector<std::array<int, 2>> sides;
    std::vector<int> uses;
    std::vector<std::vector<int>> own(s.faces.size());
    for (size_t k = 0; k < s.faces.size(); ++k) {
        const auto &f = s.faces[k];
        for (size_t q = 0; q < f.size(); ++q) {
            const auto [a, b] = std::minmax({f[q], f[(q + 1) % f.size()]});
            const auto found = index.emplace((uint64_t(a) << 32) | uint32_t(b), static_cast<int>(edges.size()));
            const int e = found.first->second;
            if (found.second) edges.push_back({a, b}), sides.push_back({-1, -1}), uses.push_back(0);
            if (uses[e] == 2) throw std::invalid_argument("body_cage_not_closed");
            sides[e][uses[e]++] = static_cast<int>(k);
            own[k].push_back(e);
        }
    }
    for (int count : uses)
        if (count != 2) throw std::invalid_argument("body_cage_not_closed");
    std::vector<double> flat;
    for (const V &p : s.points) flat.insert(flat.end(), {p.x, p.y, p.z});
    flat = refine(flat, 3, s.faces, edges, sides);
    s.weights = refine(s.weights, s.joints, s.faces, edges, sides);
    const int n = static_cast<int>(s.points.size()), base = n + static_cast<int>(s.faces.size());
    Faces faces;
    std::vector<int> groups;
    for (size_t k = 0; k < s.faces.size(); ++k) {
        const auto &f = s.faces[k];
        groups.insert(groups.end(), f.size(), s.groups[k]);
        for (size_t q = 0; q < f.size(); ++q)
            faces.push_back({f[q], base + own[k][q], n + static_cast<int>(k), base + own[k][(q + f.size() - 1) % f.size()]});
    }
    s.faces = std::move(faces);
    s.groups = std::move(groups);
    s.points.clear();
    for (size_t i = 0; i < flat.size(); i += 3) s.points.push_back({flat[i], flat[i + 1], flat[i + 2]});
}

// Muscle and bone forms: a spindle between two points raises (or sinks) the skin along its normal.
void sculpt(Surface &s, const json &body) {
    const json &muscles = get(body, "muscles");
    if (!muscles.is_array() || muscles.size() > 512) bad("muscles");
    const auto normals = pointNormals(s.points, s.faces);
    std::vector<double> push(s.points.size(), 0.0);
    for (const auto &m : muscles) {
        const V from = point(get(m, "from"), "muscle from"), to = point(get(m, "to"), "muscle to");
        const double radius = number(get(m, "radius"), "muscle radius"), height = number(get(m, "height"), "muscle height");
        const bool spindle = !m.contains("spindle") || !m["spindle"].is_boolean() || m["spindle"].get<bool>();
        if (radius <= 0 || dot(to - from, to - from) < 1e-12) bad("muscle size");
        for (int flip : {1, -1}) {
            const V a{from.x * flip, from.y, from.z}, d = V{to.x * flip, to.y, to.z} - a;
            for (size_t i = 0; i < s.points.size(); ++i) {
                const V &p = s.points[i];
                const double t = clamp01(dot(p - a, d) / dot(d, d)), r = norm(p - a - d * t) / radius;
                if (r >= 1) continue;
                const double side = clamp01(p.x * flip / .012 + .5);
                const double belly = spindle ? .35 + .65 * std::sin(Pi * (std::min)((std::max)(t, .04), .96)) : 1.0;
                push[i] += height * belly * (1 - r * r) * (1 - r * r) * side;
            }
        }
    }
    for (size_t i = 0; i < s.points.size(); ++i) s.points[i] = s.points[i] + normals[i] * push[i];
}

void append(Part &part, const std::vector<V> &points, Faces faces, const std::vector<std::vector<std::pair<int, float>>> &weights) {
    V centre;
    for (const V &p : points) centre = centre + p * (1.0 / points.size());
    if (volume(points, faces, centre) < 0)
        for (auto &f : faces) std::reverse(f.begin(), f.end());
    const auto normals = pointNormals(points, faces);
    const unsigned base = static_cast<unsigned>(part.points.size());
    part.points.insert(part.points.end(), points.begin(), points.end());
    part.normals.insert(part.normals.end(), normals.begin(), normals.end());
    part.weights.insert(part.weights.end(), weights.begin(), weights.end());
    for (const auto &f : faces)
        for (size_t k = 1; k + 1 < f.size(); ++k)
            for (int v : {f[0], f[k], f[k + 1]}) part.triangles.push_back(base + v);
}

Part eyes(const RigMotion::Rig &rig, const json &body) {
    Part part{"Eyes"};
    const V o = point(get(get(body, "eye"), "center"), "eye center");
    const double radius = number(get(get(body, "eye"), "radius"), "eye radius");
    constexpr int Rings = 12, Segments = 20;
    for (int flip : {1, -1}) {
        int eye = rig.index(flip > 0 ? "left_eye" : "right_eye"); // Turns with the gaze.
        if (eye < 0) eye = rig.index("head");
        const V centre{o.x * flip, o.y, o.z};
        std::vector<V> v = {centre + V{0, radius, 0}};
        for (int i = 1; i < Rings; ++i)
            for (int s = 0; s < Segments; ++s) {
                const double a = Pi * i / Rings, b = 2 * Pi * s / Segments;
                v.push_back(centre + V{std::sin(a) * std::cos(b), std::cos(a), std::sin(a) * std::sin(b)} * radius);
            }
        v.push_back(centre - V{0, radius, 0});
        Faces f;
        const int end = static_cast<int>(v.size()) - 1, q = 1 + (Rings - 2) * Segments;
        for (int s = 0; s < Segments; ++s) {
            const int n = (s + 1) % Segments;
            f.push_back({0, 1 + n, 1 + s});
            f.push_back({q + s, q + n, end});
            for (int i = 0; i < Rings - 2; ++i) {
                const int a = 1 + i * Segments;
                f.push_back({a + s, a + n, a + Segments + n, a + Segments + s});
            }
        }
        append(part, v, f, std::vector<std::vector<std::pair<int, float>>>(v.size(), {{eye, 1.f}}));
    }
    return part;
}

// A dark lens on each eyeball, looking where the lids open; "pupil" is its half width and height in eyeball radii.
Part pupils(const RigMotion::Rig &rig, const json &body) {
    Part part{"Pupils"};
    const json &def = get(body, "eye");
    const V centre = point(get(def, "center"), "eye center");
    const double r = number(get(def, "radius"), "eye radius"), forward = number(get(def, "forward"), "eye forward");
    const auto size = def.contains("pupil") ? numbers(def["pupil"], 2, "pupil") : std::vector<double>{.36, .36};
    if ((std::min)(size[0], size[1]) <= 0 || (std::max)(size[0], size[1]) > 1) bad("pupil");
    for (int flip : {1, -1}) {
        int eye = rig.index(flip > 0 ? "left_eye" : "right_eye");
        if (eye < 0) eye = rig.index("head");
        const V o{centre.x * flip, centre.y, centre.z}, look = unit({double(flip), .10, forward});
        const V up = unit(V{0, 1, 0} - look * look.y), across = cross(up, look);
        std::vector<V> v = {o + look * (r * 1.02)};
        for (double q : {.5, 1.0})
            for (int k = 0; k < 20; ++k) {
                const double a = k * Pi / 10;
                v.push_back(o + unit(look + across * (size[0] * q * std::cos(a)) + up * (size[1] * q * std::sin(a))) * (r * (q < 1 ? 1.02 : 1.005)));
            }
        v.push_back(o + look * (r * .8));
        Faces f;
        for (int k = 0; k < 20; ++k) {
            const int n = (k + 1) % 20;
            f.push_back({0, 1 + k, 1 + n});
            f.push_back({1 + k, 21 + k, 21 + n, 1 + n});
            f.push_back({21 + n, 21 + k, 41});
        }
        append(part, v, f, std::vector<std::vector<std::pair<int, float>>>(v.size(), {{eye, 1.f}}));
    }
    return part;
}

// Separate curved cones on the toe tips, with their own material.
Part claws(const RigMotion::Rig &rig, const json &body) {
    Part part{"Claws"};
    for (const std::string name : {"front", "hind"}) {
        const json &limb = get(get(body, "legs"), name.c_str()), &toes = get(limb, "toes");
        const auto ring = table(get(limb, "rings"), 6, 4, "leg rings").back();
        const auto claw = numbers(get(toes, "claw"), 2, "claw"), length = numbers(get(toes, "length"), 4, "toe length");
        const double z = ring[0] * .6 + ring[2] * .4, height = number(get(toes, "height"), "toe height");
        static const double across[4] = {.74, .25, -.25, -.74};
        for (int k = 0; k < 4; ++k)
            for (int flip : {1, -1}) {
                const V base{ring[4] + ring[5] * across[k], height * .36, z + length[k] * .86};
                std::vector<V> v;
                Faces f;
                for (int i = 0; i < 5; ++i)
                    for (int s = 0; s < 8; ++s) {
                        const double u = i / 4.0, r = claw[1] * std::pow(1 - u, .7) + 1e-5, a = s * Pi / 4;
                        const V p = base + V{r * std::cos(a) * .8, -.0075 * u * u + r * std::sin(a) * 1.2, claw[0] * u};
                        v.push_back({p.x * flip, p.y, p.z});
                        if (i < 4) f.push_back({i * 8 + s, i * 8 + (s + 1) % 8, i * 8 + 8 + (s + 1) % 8, i * 8 + 8 + s});
                    }
                const int joint = rig.index((flip > 0 ? "left_" : "right_") + name + ".tip");
                append(part, v, f, std::vector<std::vector<std::pair<int, float>>>(v.size(), {{joint, 1.f}}));
            }
    }
    return part;
}

// Four influences: taking the fifth off all of them fades a bone out, cutting it off would leave a step.
std::vector<std::vector<std::pair<int, float>>> strongest(const Surface &s) {
    std::vector<std::vector<std::pair<int, float>>> out;
    for (size_t i = 0; i < s.points.size(); ++i) {
        std::vector<std::pair<double, int>> row;
        for (size_t k = 0; k < s.joints; ++k)
            if (s.weights[i * s.joints + k] > 0) row.push_back({-s.weights[i * s.joints + k], static_cast<int>(k)});
        std::sort(row.begin(), row.end());
        const double fifth = row.size() > 4 ? -row[4].first : 0;
        double sum = 0;
        if (row.size() > 4) row.resize(4);
        for (auto &e : row) sum += e.first = -e.first - fifth;
        std::vector<std::pair<int, float>> kept;
        // A share below one in a million is rounding, not skin.
        for (const auto &e : row)
            if (e.first > sum * 1e-6) kept.push_back({e.second, static_cast<float>(e.first / sum)});
        out.push_back(std::move(kept));
    }
    return out;
}

bool starts(const std::string &text, const char *with) { return text.rfind(with, 0) == 0; }
std::string withoutSide(const std::string &name) {
    return starts(name, "left_") ? name.substr(5) : starts(name, "right_") ? name.substr(6) : name;
}
V mix(const V &a, const V &b, double u) { return a + (b - a) * smooth(u); }

// Hair length, direction and coat colour per point of the whole skin, from the bones it follows.
struct Fur {
    std::vector<double> length;
    std::vector<V> direction, color;
};
Fur fur(const Surface &s, const std::vector<V> &normals, const RigMotion::Rig &rig, const json &body) {
    // Metres on a wolf-sized animal (hips at 0.645 m), by the start of the joint name after its side.
    static const std::pair<const char *, double> table[] = {
        {"lid", .002}, {"ear", .010}, {"eye", .002}, {"head", .013}, {"jaw", .014}, {"neck", .060}, {"chest", .050}, {"spine", .045},
        {"pelvis", .045}, {"tail", .060}, {"front.scapula", .050}, {"front.upper", .035}, {"front.lower", .016}, {"hind.upper", .035},
        {"hind.lower", .018}, {"front", .007}, {"hind", .007}};
    const json coat = body.contains("coat") ? body["coat"] : json::object();
    if (!coat.is_object()) bad("coat");
    const auto color = [&](const char *key, const V &fallback) { return coat.contains(key) ? point(coat[key], "coat") : fallback; };
    const V back = color("back", {.16, .14, .12}), side = color("side", {.34, .29, .23});
    const V belly = color("belly", {.62, .56, .47}), leg = color("leg", {.45, .37, .27});
    const bool hasMuzzle = coat.contains("muzzle");
    const V muzzle = hasMuzzle ? point(coat["muzzle"], "coat muzzle") : V{};
    const bool hasLegTop = coat.contains("leg_top");
    const double legTop = hasLegTop ? number(coat["leg_top"], "coat leg_top") : 0.0;
    const bool hasThroat = coat.contains("throat");
    const V throatCol = hasThroat ? point(coat["throat"], "coat throat") : V{};
    const bool hasEyeLine = coat.contains("eye_line");
    const V eyeLineCol = hasEyeLine ? point(coat["eye_line"], "coat eye_line") : V{};
    const bool hasEarBack = coat.contains("ear_back");
    const V earBackCol = hasEarBack ? point(coat["ear_back"], "coat ear_back") : V{};
    const bool hasEarInside = coat.contains("ear_inside");
    const V earInsideCol = hasEarInside ? point(coat["ear_inside"], "coat ear_inside") : V{};
    const bool hasSock = coat.contains("sock");
    const V sockCol = hasSock ? point(coat["sock"], "coat sock") : V{};
    const bool hasTailTip = coat.contains("tail_tip");
    const V tailTipCol = hasTailTip ? point(coat["tail_tip"], "coat tail_tip") : V{};
    const double size = rig.rest[rig.index("pelvis")].y / .645 * (coat.contains("length") ? number(coat["length"], "coat length") : 1.0);
    std::vector<double> length(s.joints, 0), limb(s.joints, 0), neckChest(s.joints, 0),
        earW(s.joints, 0), frontW(s.joints, 0), hindW(s.joints, 0), tailTipW(s.joints, 0);
    double earMinY = 1e9, earMaxY = -1e9;
    std::vector<V> flow(s.joints);
    for (size_t k = 0; k < s.joints; ++k) {
        const auto name = withoutSide(rig.names[k]);
        for (const auto &[key, value] : table)
            if (starts(name, key)) {
                length[k] = value * size;
                break;
            }
        // Away from the nose, down the limbs, out along tail and ears.
        const bool onLimb = starts(name, "front") || starts(name, "hind");
        limb[k] = onLimb && name.find("scapula") == std::string::npos;
        neckChest[k] = starts(name, "neck") || starts(name, "chest");
        if (starts(name, "ear")) {
            earW[k] = 1.0;
            earMinY = (std::min)(earMinY, rig.rest[k].y);
            earMaxY = (std::max)(earMaxY, rig.rest[k].y);
        }
        frontW[k] = starts(name, "front") && name.find("scapula") == std::string::npos;
        hindW[k] = starts(name, "hind");
        if (rig.names[k] == "tail.tip") tailTipW[k] = 1.0;
        else if (rig.names[k] == "tail.4") tailTipW[k] = 0.5;
        V d{0, -.35, -1};
        if (onLimb || starts(name, "tail") || starts(name, "ear")) {
            int child = -1;
            for (size_t c = 0; c < s.joints && child < 0; ++c)
                if (rig.parent[c] == static_cast<int>(k)) child = static_cast<int>(c);
            d = child >= 0 ? rig.rest[child] - rig.rest[k] : rig.rest[k] - rig.rest[rig.parent[k]];
            if (onLimb) d = d + V{0, 0, -.35 * norm(d)};
        }
        flow[k] = unit(d);
    }
    const V eyeC = point(get(get(body, "eye"), "center"), "eye center");
    const double eyeR = number(get(get(body, "eye"), "radius"), "eye radius");
    const double eye = eyeC.z, tip = numbers(get(get(body, "trunk"), "nose"), 5, "nose")[0];
    const double noseY = numbers(get(get(body, "trunk"), "nose"), 5, "nose")[1];
    const double earSpanY = (earMaxY > earMinY) ? (std::max)(0.02, earMaxY - earMinY) : 0.05;
    if (earMinY > 1e8) earMinY = 0.0;
    const int frontLowerIdx = rig.index("left_front.lower");
    const int hindWristIdx = rig.index("left_hind.wrist");
    const double frontElbowY = frontLowerIdx >= 0 ? rig.rest[frontLowerIdx].y : 0.25;
    const double hindHockY = hindWristIdx >= 0 ? rig.rest[hindWristIdx].y : 0.15;
    Fur out;
    for (size_t i = 0; i < s.points.size(); ++i) {
        double hair = 0, onLimb = 0, wNC = 0, wEar = 0, wFront = 0, wHind = 0, wTT = 0;
        V d;
        for (size_t k = 0; k < s.joints; ++k) {
            const double w = s.weights[i * s.joints + k];
            hair += w * length[k];
            onLimb += w * limb[k];
            wNC += w * neckChest[k];
            wEar += w * earW[k];
            wFront += w * frontW[k];
            wHind += w * hindW[k];
            wTT += w * tailTipW[k];
            d = d + flow[k] * w;
        }
        const V &n = normals[i];
        d = d - n * dot(d, n);
        const double along = norm(d);
        const double snout = clamp01((s.points[i].z - eye) / (tip - eye));
        out.length.push_back(hair * (1 - .75 * snout));
        out.direction.push_back(along > 1e-6 ? d * (1 / along) : V{});
        V c = mix(side, back, (n.y - .25) / .6);
        c = mix(c, belly, (-n.y - .05) / .5);
        double limbW = onLimb;
        if (hasLegTop && legTop > 1e-6) {
            limbW *= smooth(1.0 - (s.points[i].y - legTop) / (0.25 * legTop));
        }
        c = mix(c, leg, limbW);
        if (hasMuzzle) {
            c = mix(c, muzzle, (snout - 0.55) / 0.30);
        }
        if (hasThroat) {
            const double wMb = smooth((s.points[i].z - (eyeC.z - 2.0 * eyeR)) / (2.0 * eyeR)) *
                               smooth((eyeC.y - 0.2 * eyeR - s.points[i].y) / (1.8 * eyeR)) *
                               smooth((0.25 - n.y) / 0.45);
            const double wNc = wNC * smooth((-n.y + 0.15) / 0.45) * smooth((n.z + 0.55) / 0.65);
            c = mix(c, throatCol, (std::max)(wMb, wNc));
        }
        if (hasEyeLine) {
            const double ax = std::abs(s.points[i].x);
            const double dEye = std::sqrt(std::pow((ax - eyeC.x) * 0.65, 2.0) +
                                          std::pow(s.points[i].y - eyeC.y, 2.0) +
                                          std::pow((s.points[i].z - eyeC.z) * 0.85, 2.0));
            const double wRing = smooth(1.0 - (dEye - eyeR * 1.15) / (eyeR * 0.85));
            const double z0 = eyeC.z + eyeR * 0.7, z1 = eyeC.z + eyeR * 3.8;
            const double tt = clamp01((s.points[i].z - z0) / (std::max)(1e-6, z1 - z0));
            const double xt = eyeC.x * (0.82 * (1.0 - tt) + 0.38 * tt);
            const double yt = (eyeC.y - eyeR * 0.25) * (1.0 - tt) + (noseY + eyeR * 0.25) * tt;
            const double wt = eyeR * (0.65 * (1.0 - tt) + 0.25 * tt);
            const double dt = std::hypot(ax - xt, s.points[i].y - yt);
            const double wTear = smooth(1.0 - dt / wt) * smooth(tt / 0.15) * smooth((1.0 - tt) / 0.25);
            const double wEL = (std::max)(wRing, wTear);
            c = c + (eyeLineCol - c) * wEL;
        }
        if (hasEarBack) {
            const double wEb = wEar * smooth((-n.z + 0.15) / 0.45) *
                               smooth((s.points[i].y - earMinY) / (0.6 * earSpanY));
            c = c + (earBackCol - c) * wEb;
        }
        if (hasEarInside) {
            const double wEi = wEar * smooth((n.z - 0.15) / 0.45);
            c = c + (earInsideCol - c) * wEi;
        }
        if (hasSock) {
            const double wFs = wFront * smooth(1.0 - (s.points[i].y - frontElbowY * 0.72) / (frontElbowY * 0.45));
            const double wHs = wHind * smooth(1.0 - (s.points[i].y - hindHockY * 0.45) / (hindHockY * 0.65)) *
                               (s.points[i].y < hindHockY * 0.35 ? 1.0 : smooth((n.z + 0.3) / 0.6));
            c = c + (sockCol - c) * (std::max)(wFs, wHs);
        }
        if (hasTailTip) {
            c = mix(c, tailTipCol, (wTT - 0.25) / 0.45);
        }
        out.color.push_back(c);
    }
    return out;
}

// The skin comes apart into furred body, mouth lining and bare nose; normals stay those of the whole skin.
std::vector<Part> skinParts(const Surface &s, const RigMotion::Rig &rig, const json &body) {
    const auto normals = pointNormals(s.points, s.faces);
    const auto weights = strongest(s);
    Surface kept = s; // Fur reads the four weights that remain.
    std::fill(kept.weights.begin(), kept.weights.end(), 0.0);
    for (size_t i = 0; i < weights.size(); ++i)
        for (const auto &[k, w] : weights[i]) kept.weights[i * s.joints + k] = w;
    const Fur hair = fur(kept, normals, rig, body);
    std::vector<Part> out;
    for (int group = 0; group < 3; ++group) {
        static const char *names[] = {"Body", "Mouth", "Nose"};
        Part part{names[group]};
        std::vector<int> at(s.points.size(), -1);
        for (size_t k = 0; k < s.faces.size(); ++k)
            if (s.groups[k] == group)
                for (int v : s.faces[k]) at[v] = 0;
        int count = 0;
        for (size_t v = 0; v < at.size(); ++v) {
            if (at[v] < 0) continue;
            at[v] = count++;
            part.points.push_back(s.points[v]);
            part.normals.push_back(normals[v]);
            part.weights.push_back(weights[v]);
            if (group) continue;
            part.furLength.push_back(static_cast<float>(hair.length[v]));
            part.furDirection.push_back(hair.direction[v]);
            part.coatColor.push_back(hair.color[v]);
        }
        for (size_t k = 0; k < s.faces.size(); ++k)
            if (s.groups[k] == group)
                for (int q : {0, 1, 2, 0, 2, 3}) part.triangles.push_back(at[s.faces[k][q]]);
        out.push_back(std::move(part));
    }
    return out;
}

// Where the lips run; teeth and tongue are placed from it.
struct Lips {
    std::vector<double> x, y, z;
    double length = 0;

    explicit Lips(const json &body) {
        const json &trunk = get(body, "trunk"), &mouth = get(trunk, "mouth");
        const auto heads = table(get(trunk, "head"), 8, 6, "trunk head"), line = table(get(mouth, "line"), 2, 2, "mouth line");
        const size_t corner = whole(number(get(mouth, "corner"), "mouth corner"), 0, 255, "mouth corner");
        if (corner + line.size() != heads.size()) bad("mouth line");
        for (size_t k = 0; k < line.size(); ++k) {
            if (k && line[k][0] <= line[k - 1][0]) bad("mouth line runs forward");
            z.push_back(line[k][0]);
            y.push_back(line[k][1]);
            x.push_back(section(heads[corner + k], Lip).x);
        }
        length = z.back() - z.front();
    }
    V at(double u) const {
        const double q = z.front() + length * u;
        size_t k = 1;
        while (k + 1 < z.size() && z[k] < q) ++k;
        const double t = clamp01((q - z[k - 1]) / (z[k] - z[k - 1]));
        return {x[k - 1] + (x[k] - x[k - 1]) * t, y[k - 1] + (y[k] - y[k - 1]) * t, q};
    }
};

// Upper teeth follow the skull, lower teeth the jaw; all sizes come from the canine.
Part teeth(const RigMotion::Rig &rig, const json &body) {
    // Place along the mouth 0..1, share of the lip width, length, thickness and width in canine lengths.
    static const double rows[2][9][5] = {
        {{0.88, 0.14, 0.26, 0.1, 0.1}, {0.88, 0.31, 0.28, 0.1, 0.1}, {0.87, 0.46, 0.36, 0.12, 0.12}, {0.77, 0.5, 0.8, 0.15, 0.19}, {0.64, 0.6, 0.26, 0.09, 0.15}, {0.52, 0.62, 0.32, 0.09, 0.22}, {0.39, 0.63, 0.38, 0.1, 0.27}, {0.24, 0.6, 0.5, 0.12, 0.36}, {0.13, 0.52, 0.24, 0.12, 0.2}},
        {{0.81, 0.11, 0.24, 0.09, 0.09}, {0.81, 0.25, 0.26, 0.09, 0.09}, {0.8, 0.38, 0.3, 0.1, 0.1}, {0.79, 0.42, 0.74, 0.14, 0.17}, {0.63, 0.5, 0.22, 0.08, 0.14}, {0.51, 0.51, 0.3, 0.09, 0.22}, {0.38, 0.52, 0.36, 0.09, 0.26}, {0.23, 0.5, 0.46, 0.11, 0.34}, {0.12, 0.44, 0.22, 0.11, 0.19}}};
    const Lips lips(body);
    const double canine = body.contains("teeth") ? number(get(body["teeth"], "canine"), "canine") : .23 * lips.length;
    Part part{"Teeth"};
    for (int row = 0; row < 2; ++row)
        for (const auto &r : rows[row]) {
            const V p = lips.at(r[0]), axis{0, row ? 1.0 : -1.0, 0}, curve{0, 0, r[2] > .8 ? -.22 : -.08};
            const double size = canine * r[2], thick = canine * r[3], wide = canine * r[4];
            for (int flip : {1, -1}) {
                const V root{p.x * r[1] * flip, p.y + (row ? .0015 : .0045) * lips.length / .1, p.z};
                std::vector<V> v;
                Faces f;
                for (int i = 0; i < 5; ++i) {
                    const double u = i / 4.0, narrow = std::pow(1 - u, .75) + .02;
                    const V o = root + axis * (size * u) + curve * (size * u * u);
                    for (int k = 0; k < 8; ++k) {
                        const double a = k * Pi / 4;
                        v.push_back(o + V{1, 0, 0} * (thick * narrow * std::cos(a)) + cross(axis, {1, 0, 0}) * (wide * narrow * std::sin(a)));
                        if (i < 4) f.push_back({i * 8 + k, i * 8 + (k + 1) % 8, i * 8 + 8 + (k + 1) % 8, i * 8 + 8 + k});
                    }
                }
                f.push_back({7, 6, 5, 4, 3, 2, 1, 0});
                f.push_back({32, 33, 34, 35, 36, 37, 38, 39});
                append(part, v, f, std::vector<std::vector<std::pair<int, float>>>(v.size(), {{rig.index(row ? "jaw" : "head"), 1.f}}));
            }
        }
    return part;
}

// A flat strip from the mouth corner to the front teeth, grooved along the middle.
Part tongue(const RigMotion::Rig &rig, const json &body) {
    Part part{"Tongue"};
    const int bones[3] = {rig.index("tongue.1"), rig.index("tongue.2"), rig.index("tongue.tip")};
    if (bones[0] < 0 || bones[1] < 0 || bones[2] < 0) return part;
    const Lips lips(body);
    const double scale = lips.length / .1, za = rig.rest[bones[0]].z, zb = rig.rest[bones[1]].z, zc = rig.rest[bones[2]].z;
    std::vector<V> v;
    Faces f;
    std::vector<std::vector<std::pair<int, float>>> weights;
    for (int i = 0; i < 12; ++i) {
        const double u = i / 11.0;
        const V p = lips.at(.02 + .78 * u);
        const double wide = p.x * (.50 - .06 * u) * (1 - std::pow((std::max)(0.0, (u - .72) / .28), 2.4) * .8);
        const double tall = .0032 * scale * (1 - .45 * u);
        const double s = smooth((p.z - zb) / (std::max)(zb - za, 1e-6) + .5), t = smooth((p.z - zc) / (std::max)(zc - zb, 1e-6) + .5);
        std::vector<std::pair<double, int>> row = {{(1 - s) * (1 - t), bones[0]}, {s * (1 - t), bones[1]}, {t, bones[2]}};
        std::sort(row.rbegin(), row.rend());
        std::vector<std::pair<int, float>> w;
        for (const auto &[share, bone] : row)
            if (share > 1e-6) w.push_back({bone, static_cast<float>(share)});
        for (int k = 0; k < 10; ++k) {
            const double a = k * Pi / 5, flat = 1 - std::abs(std::cos(a));
            const double groove = .35 * tall * (std::max)(0.0, std::sin(a)) * flat * flat;
            v.push_back({wide * std::cos(a), p.y - .0005 * scale + tall * std::sin(a) - groove, p.z});
            weights.push_back(w);
            const int b = 10 * (i - 1);
            if (i) f.push_back({b + k, b + (k + 1) % 10, b + 10 + (k + 1) % 10, b + 10 + k});
        }
    }
    f.push_back({9, 8, 7, 6, 5, 4, 3, 2, 1, 0});
    f.push_back({110, 111, 112, 113, 114, 115, 116, 117, 118, 119});
    append(part, v, f, weights);
    return part;
}
} // namespace

const std::vector<json> &definitions() {
    static const auto documents = [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path root = "assets/characters/bodies";
        if (!fs::is_directory(root, ec)) root = fs::path("RayTrophiStudio") / root;
        std::vector<fs::path> files;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec))
            if (it->path().extension() == ".json") files.push_back(it->path());
        std::sort(files.begin(), files.end());
        std::vector<json> out;
        for (const auto &file : files) {
            std::ifstream stream(file, std::ios::binary);
            json doc = json::parse(stream, nullptr, false);
            const auto text = [&](const char *key) { return doc.contains(key) && doc[key].is_string(); };
            if (doc.is_object() && text("format") && doc["format"] == "raytrophi.body" && text("id") && text("rig") &&
                doc.contains("version") && doc["version"] == 1)
                out.push_back(std::move(doc));
        }
        return out;
    }();
    return documents;
}

bool build(const json &body, const RigMotion::Rig &rig, int levels, std::vector<Part> &output, std::string &error) {
    output.clear();
    error.clear();
    if (rig.isBird || (body.is_object() && body.contains("plan") && body["plan"] == "bird")) {
        return BirdBody::build(body, rig, output, error);
    }
    if (levels < 1 || levels > 3) {
        error = "body_levels_out_of_range";
        return false;
    }
    try {
        Builder b{rig, body};
        b.build();
        Surface s;
        s.points = b.c.points;
        s.faces = b.c.faces;
        s.groups = b.c.groups;
        s.joints = rig.names.size();
        if (volume(s.points, s.faces) < 0)
            for (auto &f : s.faces) std::reverse(f.begin(), f.end());
        s.weights.assign(s.points.size() * s.joints, 0.0);
        for (size_t i = 0; i < s.points.size(); ++i) {
            double sum = 0;
            for (const auto &e : b.c.weights[i]) sum += e.second;
            for (const auto &e : b.c.weights[i]) s.weights[i * s.joints + e.first] = e.second / sum;
        }
        // Shoulders and hips share the bend with the skin around them.
        std::map<int, std::set<int>> close;
        for (const auto &f : s.faces)
            for (size_t q = 0; q < f.size(); ++q) {
                const int v = f[q], o = f[(q + 1) % f.size()];
                if (b.c.soft.count(v)) close[v].insert(o);
                if (b.c.soft.count(o)) close[o].insert(v);
            }
        const int passes = body.contains("weight_smoothing") ? whole(number(body["weight_smoothing"], "weight_smoothing"), 0, 64, "weight_smoothing") : 0;
        for (int pass = 0; pass < passes; ++pass) {
            const auto old = s.weights;
            for (const auto &[v, around] : close)
                for (size_t k = 0; k < s.joints; ++k) {
                    double mean = 0;
                    for (int o : around) mean += old[o * s.joints + k];
                    s.weights[v * s.joints + k] = .5 * old[v * s.joints + k] + .5 * mean / around.size();
                }
        }
        for (int k = 0; k < levels; ++k) {
            subdivide(s);
            if (k == (std::max)(levels - 2, 0)) sculpt(s, body); // Before the last step, so the forms stay smooth.
        }
        tightJoints(s, rig, body); // After refinement, before the four-influence limit.
        for (const V &p : s.points)
            if (!std::isfinite(p.x + p.y + p.z)) throw std::invalid_argument("body_not_finite");
        for (auto &part : skinParts(s, rig, body)) output.push_back(std::move(part));
        output.push_back(eyes(rig, body));
        output.push_back(pupils(rig, body));
        output.push_back(claws(rig, body));
        output.push_back(teeth(rig, body));
        output.push_back(tongue(rig, body));
        return true;
    } catch (const std::exception &e) {
        output.clear();
        error = e.what();
        return false;
    }
}
} // namespace RigBody
