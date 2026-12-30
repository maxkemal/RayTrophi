#include "Animation/RigMotionSolver.h"
#include "Animation/BirdBody.h"
#include "RigFrontSwing.h"
#include <algorithm>
#include <cmath>
#include <set>

namespace RigMotion {
namespace {
using json = nlohmann::json;
constexpr double kPi = 3.14159265358979323846;
constexpr double kGravity = 9.81;
constexpr int kGaitFrames = 48;
constexpr int kActionFps = 60;
constexpr double kEarLimit = 9.0; // Degrees either way; cartilage stiffens before it folds.
const V3 kX{1, 0, 0}, kY{0, 1, 0}, kZ{0, 0, 1};

V3 operator+(const V3 &a, const V3 &b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator-(const V3 &a, const V3 &b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator*(const V3 &a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(const V3 &a, const V3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(const V3 &a, const V3 &b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double norm(const V3 &a) { return std::sqrt(dot(a, a)); }
V3 unit(const V3 &a) { return a * (1.0 / norm(a)); }
V3 level(const V3 &a) { return {a.x, 0, a.z}; }
V3 operator*(const M3 &a, const V3 &v) {
    return {a.m[0][0] * v.x + a.m[0][1] * v.y + a.m[0][2] * v.z,
            a.m[1][0] * v.x + a.m[1][1] * v.y + a.m[1][2] * v.z,
            a.m[2][0] * v.x + a.m[2][1] * v.y + a.m[2][2] * v.z};
}
M3 operator*(const M3 &a, const M3 &b) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
    return r;
}
M3 transpose(const M3 &a) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = a.m[j][i];
    return r;
}
double radians(double d) { return d * kPi / 180; }
double degrees(double r) { return r * 180 / kPi; }
double clip(double v, double lo, double hi) { return (std::max)(lo, (std::min)(hi, v)); }
double smoothstep(double x) {
    const double u = clip(x, 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
}
double smootherstep(double x) {
    const double u = clip(x, 0.0, 1.0);
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u);
}
double positive(double angle) { // Into 0..360.
    angle = std::fmod(angle, 360.0);
    return angle < 0 ? angle + 360 : angle;
}
M3 turn(const V3 &direction, double angle) {
    const V3 a = unit(direction);
    const double s = std::sin(radians(angle)), c = std::cos(radians(angle)), k = 1 - c;
    M3 r;
    r.m[0][0] = c + k * a.x * a.x, r.m[0][1] = k * a.x * a.y - s * a.z, r.m[0][2] = k * a.x * a.z + s * a.y;
    r.m[1][0] = k * a.x * a.y + s * a.z, r.m[1][1] = c + k * a.y * a.y, r.m[1][2] = k * a.y * a.z - s * a.x;
    r.m[2][0] = k * a.x * a.z - s * a.y, r.m[2][1] = k * a.y * a.z + s * a.x, r.m[2][2] = c + k * a.z * a.z;
    return r;
}
M3 pitch(double angle) { return turn(kX, angle); } // Positive tips the front end down.
M3 frameOf(const V3 &direction, const V3 &hinge) {
    const V3 y = unit(direction), z = unit(cross(hinge, y)), x = cross(y, z);
    M3 r;
    r.m[0][0] = x.x, r.m[0][1] = y.x, r.m[0][2] = z.x;
    r.m[1][0] = x.y, r.m[1][1] = y.y, r.m[1][2] = z.y;
    r.m[2][0] = x.z, r.m[2][1] = y.z, r.m[2][2] = z.z;
    return r;
}
M3 mix(const M3 &a, const M3 &b, double w) {
    const M3 q = transpose(a) * b;
    const double angle = degrees(std::acos(clip((q.m[0][0] + q.m[1][1] + q.m[2][2] - 1) / 2, -1, 1)));
    const V3 axis{q.m[2][1] - q.m[1][2], q.m[0][2] - q.m[2][0], q.m[1][0] - q.m[0][1]};
    return angle < 1e-6 || norm(axis) < 1e-9 ? a : a * turn(axis, angle * w);
}
// Smallest rotation that takes one direction onto another.
M3 aim(const V3 &from, const V3 &to) {
    const V3 axis = cross(from, to);
    const double s = norm(axis);
    return s > 1e-9 ? turn(axis, degrees(std::atan2(s, dot(from, to)))) : M3{};
}

enum Bone { Scapula, Upper, Lower, Wrist, Toe, Tip, BoneCount };
const char *const kLegs[4] = {"left_hind", "left_front", "right_hind", "right_front"};
const char *const kBones[BoneCount] = {"scapula", "upper", "lower", "wrist", "toe", "tip"};
bool isFront(int leg) { return leg % 2 == 1; }
double sideOf(int leg) { return leg < 2 ? 1 : -1; }

struct Joints {
    int pelvis, spine[3], chest, neck[3], head, headTip, tail[5], ear[2][3];
    int leg[4][BoneCount];
};

bool findJoints(const Rig &rig, Joints &j, std::string &error) {
    auto find = [&](const std::string &name, int parent) {
        const int i = rig.index(name);
        if (error.empty() && i < 0)
            error = "rig_motion_missing_role:" + name;
        else if (error.empty() && parent >= 0 && rig.parent[i] != parent)
            error = "rig_motion_broken_chain:" + name;
        return i;
    };
    error.clear();
    j.pelvis = find("pelvis", -1);
    int last = j.pelvis;
    for (int i = 0; i < 3; ++i)
        last = j.spine[i] = find("spine." + std::to_string(i + 1), last);
    last = j.chest = find("chest", last);
    for (int i = 0; i < 3; ++i)
        last = j.neck[i] = find("neck." + std::to_string(i + 1), last);
    j.head = find("head", last);
    j.headTip = find("head.tip", j.head);
    last = j.pelvis;
    for (int i = 0; i < 5; ++i)
        last = j.tail[i] = find(i < 4 ? "tail." + std::to_string(i + 1) : "tail.tip", last);
    for (int s = 0; s < 2; ++s) {
        const std::string ear = s == 0 ? "left_ear" : "right_ear";
        last = j.ear[s][0] = find(ear, j.head);
        last = j.ear[s][1] = find(ear + ".mid", last);
        j.ear[s][2] = find(ear + ".tip", last);
    }
    for (int leg = 0; leg < 4; ++leg) {
        last = isFront(leg) ? j.chest : j.pelvis;
        j.leg[leg][Scapula] = -1;
        for (int b = isFront(leg) ? Scapula : Upper; b < BoneCount; ++b)
            last = j.leg[leg][b] = find(std::string(kLegs[leg]) + "." + kBones[b], last);
    }
    return error.empty();
}

using Locals = std::vector<M3>;
Frame forward(const Rig &rig, const Locals &local, const V3 &root) {
    Frame f;
    f.position.resize(rig.names.size());
    f.rotation.resize(rig.names.size());
    for (size_t i = 0; i < rig.names.size(); ++i) {
        const int p = rig.parent[i];
        f.position[i] = p < 0 ? root : f.position[p] + f.rotation[p] * (rig.rest[i] - rig.rest[p]);
        f.rotation[i] = p < 0 ? local[i] : f.rotation[p] * local[i];
    }
    return f;
}

// ---- keyed curves -------------------------------------------------------------------------
double hermite(double h, double u, double y0, double y1, double s0, double s1) {
    return (1 + 2 * u) * (1 - u) * (1 - u) * y0 + u * u * (3 - 2 * u) * y1 +
           h * (u * (1 - u) * (1 - u) * s0 + u * u * (u - 1) * s1);
}
double harmonic(double a, double b) { return a * b <= 0 ? 0.0 : 2 * a * b / (a + b); }

double periodic(std::vector<std::pair<double, double>> keys, double t) {
    std::sort(keys.begin(), keys.end());
    const int n = static_cast<int>(keys.size());
    int base = -1;
    for (int i = 0; i < n; ++i)
        if (keys[i].first <= t)
            base = i;
    auto at = [&](int j) {
        const int wrapped = ((j % n) + n) % n, lap = (j - wrapped) / n;
        return std::pair<double, double>(keys[wrapped].first + lap, keys[wrapped].second);
    };
    auto slope = [&](int j) {
        const auto a = at(j - 1), b = at(j), c = at(j + 1);
        return harmonic((b.second - a.second) / (b.first - a.first),
                        (c.second - b.second) / (c.first - b.first));
    };
    const auto a = at(base), b = at(base + 1);
    const double h = b.first - a.first;
    return hermite(h, (t - a.first) / h, a.second, b.second, slope(base), slope(base + 1));
}

// Keys are [time, value] or [time, [x, y, z]]; flat at both ends, no overshoot between keys.
struct Track {
    std::vector<double> t;
    std::vector<std::array<double, 3>> v;

    std::array<double, 3> at(double time) const {
        const size_t n = t.size();
        if (time <= t.front())
            return v.front();
        if (time >= t.back())
            return v.back();
        size_t i = 0;
        while (i + 1 < n && t[i + 1] <= time)
            ++i;
        const double h = t[i + 1] - t[i];
        std::array<double, 3> out{};
        for (int c = 0; c < 3; ++c) {
            auto slope = [&](size_t j) {
                return j == 0 || j == n - 1 ? 0.0
                                            : harmonic((v[j][c] - v[j - 1][c]) / (t[j] - t[j - 1]),
                                                       (v[j + 1][c] - v[j][c]) / (t[j + 1] - t[j]));
            };
            out[c] = hermite(h, (time - t[i]) / h, v[i][c], v[i + 1][c], slope(i), slope(i + 1));
        }
        return out;
    }
};
using Tracks = std::map<std::string, Track>;

bool readTracks(const json &rows, Tracks &out) {
    if (!rows.is_object())
        return false;
    for (auto it = rows.begin(); it != rows.end(); ++it) {
        Track track;
        if (!it.value().is_array() || it.value().empty())
            return false;
        for (const auto &key : it.value()) {
            if (!key.is_array() || key.size() != 2 || !key[0].is_number())
                return false;
            std::array<double, 3> value{};
            if (key[1].is_number())
                value[0] = key[1].get<double>();
            else if (key[1].is_array() && key[1].size() == 3 && key[1][0].is_number() &&
                     key[1][1].is_number() && key[1][2].is_number())
                value = {key[1][0].get<double>(), key[1][1].get<double>(), key[1][2].get<double>()};
            else
                return false;
            const double time = key[0].get<double>();
            if (!track.t.empty() && time <= track.t.back())
                return false;
            track.t.push_back(time);
            track.v.push_back(value);
        }
        out[it.key()] = std::move(track);
    }
    return true;
}

// ---- legs ---------------------------------------------------------------------------------
struct FootFrame {
    M3 rotation;
    double hold = 0;
};

// target: toe tip minus its rest position. With a foot frame the knee bends in the trunk's own
// frame, or along the paw while it is planted, and the joint limits hold even if the paw must miss.
// Returns the leg extension, 1 being straight.
double solveLeg(const Rig &rig, const Joints &j, int leg, Frame &f, const V3 &target, double lean,
                double heel, Locals &local, const FootFrame *foot) {
    const bool front = isFront(leg);
    const int *J = j.leg[leg];
    const auto &R = rig.rest;
    const int trunk = front ? j.chest : j.pelvis;
    const M3 F = foot ? foot->rotation : M3{};
    const V3 tip = R[J[Tip]] + target;
    const V3 ball = tip + (F * pitch(heel)) * (R[J[Toe]] - R[J[Tip]]); // Rises around the planted tip.
    const V3 restMeta = R[J[Wrist]] - R[J[Toe]];
    const double restLean = degrees(std::atan2(restMeta.z, restMeta.y));
    const V3 wrist = ball + (F * pitch(lean - restLean)) * restMeta;
    V3 hip;
    M3 up;
    if (front) { // The shoulder blade swings and glides on the rib cage with the paw.
        double swing;
        if (!foot) {
            swing = clip(target.z * 62, -17, 17);
        } else {
            const V3 inside = transpose(f.rotation[trunk]) * (tip - f.position[trunk]) - (R[J[Tip]] - R[trunk]);
            swing = 20 * std::tanh(inside.z * 3.1);
        }
        local[J[Scapula]] = pitch(-swing);
        up = f.rotation[J[Scapula]] = f.rotation[trunk] * local[J[Scapula]];
        const V3 base = f.position[trunk] + f.rotation[trunk] * (R[J[Scapula]] - R[trunk]);
        hip = base + up * (R[J[Upper]] - R[J[Scapula]]);
    } else {
        hip = f.position[trunk] + f.rotation[trunk] * (R[J[Upper]] - R[trunk]);
        up = f.rotation[trunk];
    }
    const double a = norm(R[J[Lower]] - R[J[Upper]]), b = norm(R[J[Wrist]] - R[J[Lower]]);
    const double sideSign = sideOf(leg);
    // H-4B: smoothly blend metapodial upright rotation with smoothstep(hold) so planted paws
    // stay locked without snapping across hold == 0.999.
    double effLean = lean;
    V3 effWrist = wrist;
    if (foot && foot->hold > 1e-6) {
        const double hW = smoothstep(foot->hold);
        const auto &range = rig.limits.at(front ? "front.elbow" : "hind.stifle");
        const double dMax = std::sqrt(a * a + b * b - 2 * a * b * std::cos(radians(range.second - .5)));
        if (norm(effWrist - hip) > dMax) {
            const V3 toHip = transpose(F) * (hip - ball);
            if (std::fabs(toHip.y) > 1e-6 || std::fabs(toHip.z) > 1e-6) {
                const double hipLean = degrees(std::atan2(toHip.z, toHip.y));
                const double metaLen = norm(restMeta);
                double diff = std::fmod(hipLean - lean + 180.0, 360.0);
                if (diff < 0.0)
                    diff += 360.0;
                diff -= 180.0;
                double tLo = 0.0, tHi = 1.0;
                for (int it = 0; it < 10; ++it) {
                    const double tm = 0.5 * (tLo + tHi);
                    const double candLean = lean + diff * tm;
                    const V3 candWrist = ball + (F * pitch(candLean - restLean)) * restMeta;
                    if (norm(candWrist - hip) <= dMax)
                        tHi = tm;
                    else
                        tLo = tm;
                }
                if (metaLen > 1e-6) {
                    effLean = lean + diff * tHi * hW;
                    effWrist = ball + (F * pitch(effLean - restLean)) * restMeta;
                }
            }
        }
    }
    const V3 delta = effWrist - hip;
    const double distance = norm(delta);
    double d = (std::min)(distance, .9995 * (a + b));
    if (foot) {
        const auto &range = rig.limits.at(front ? "front.elbow" : "hind.stifle");
        auto span = [&](double angle) {
            return std::sqrt(a * a + b * b - 2 * a * b * std::cos(radians(angle)));
        };
        d = clip(distance, span(range.first + .5), span(range.second - .5));
    }
    V3 axis = distance > 1e-9 ? delta * (1 / distance) : V3{0, -1, 0};
    // H-4B: keep carried/rolling distal limb contact spheres (wrist, toe, tip) above ground
    // with smoothstep(1 - hold) blend and a smooth horizontal fallback near vertical.
    const double airW = foot ? (1.0 - smoothstep(foot->hold)) : 0.0;
    if (foot && airW > 1e-6 && d > 1e-6) {
        auto sphereRadius = [&](int joint) {
            double r = 0.0;
            for (const auto &c : rig.limb)
                if (c.joint == joint && c.offset.x == 0 && c.offset.y == 0 && c.offset.z == 0)
                    r = (std::max)(r, c.radius);
            return r;
        };
        const double rWrist = sphereRadius(J[Wrist]);
        const double rToe = sphereRadius(J[Toe]);
        const double rTip = sphereRadius(J[Tip]);
        const V3 metaDown = (F * pitch(effLean - restLean)) * (R[J[Toe]] - R[J[Wrist]]);
        const V3 tipDown = (F * pitch(heel)) * (R[J[Tip]] - R[J[Toe]]);
        const double minEndY = (std::max)({rWrist, rToe - metaDown.y, rTip - (metaDown.y + tipDown.y)});
        if (hip.y + axis.y * d < minEndY) {
            const double wantY = clip((minEndY - hip.y) / d, -1.0, 1.0);
            const double newY = axis.y + (wantY - axis.y) * airW;
            const double pushW = smoothstep((newY - axis.y) / 0.15);
            const double hx = axis.x, hz = axis.z;
            const double hLen = std::hypot(hx, hz);
            const double hScale = std::sqrt((std::max)(0.0, 1.0 - newY * newY));
            V3 refV = f.rotation[trunk] * V3{sideSign, 0.0, front ? 0.35 : -0.35};
            double rx = refV.x, rz = refV.z;
            double rLen = std::hypot(rx, rz);
            if (rLen < 1e-6) {
                refV = f.rotation[trunk] * V3{0.0, 0.0, front ? 1.0 : -1.0};
                rx = refV.x;
                rz = refV.z;
                rLen = std::hypot(rx, rz);
            }
            if (rLen > 1e-6) {
                rx /= rLen;
                rz /= rLen;
            } else {
                rx = sideSign;
                rz = 0.0;
            }
            const double refScale = 0.45;
            const double wRef = (1.0 - smoothstep(hLen / refScale)) * pushW;
            const double px = -rz * sideSign, pz = rx * sideSign;
            const double opp = clip(-(hx * rx + hz * rz) / (std::max)(hLen, 1e-6), 0.0, 1.0);
            double bx = hx + rx * (refScale * wRef) + px * (0.20 * refScale * wRef * opp);
            double bz = hz + rz * (refScale * wRef) + pz * (0.20 * refScale * wRef * opp);
            const double bLen = std::hypot(bx, bz);
            if (bLen > 1e-6) {
                bx /= bLen;
                bz /= bLen;
            } else {
                bx = rx;
                bz = rz;
            }
            axis = V3{bx * hScale, newY, bz * hScale};
        }
    }
    const V3 restPole{0, 0, front ? -1.0 : 1.0};
    V3 pole = restPole;
    if (foot)
        pole = unit((f.rotation[trunk] * pole) * (1.05 - foot->hold) + (F * pole) * foot->hold);
    V3 bendRaw = pole - axis * dot(pole, axis);
    if (foot) {
        const double bn = norm(bendRaw);
        if (bn < 0.35) {
            // Near pole||axis singularity, blend smoothly toward world +Y (never flips during roll).
            const V3 upFb = V3{0.0, 1.0, 0.0} - axis * axis.y;
            const double un = norm(upFb);
            if (un > 1e-6)
                bendRaw = bendRaw + upFb * ((0.35 * (1.0 - smoothstep(bn / 0.35))) / un);
        }
    }
    V3 bend = unit(bendRaw);
    const double along = (a * a - b * b + d * d) / (2 * d);
    const double rad = std::sqrt((std::max)(0.0, a * a - along * along));
    if (foot) {
        double rKnee = 0.0;
        for (const auto &c : rig.limb) {
            if (c.joint == J[Lower] && c.offset.x == 0 && c.offset.y == 0 && c.offset.z == 0)
                rKnee = (std::max)(rKnee, c.radius);
        }
        const V3 center = hip + axis * along;
        if (rKnee > 0.0 && rad > 1e-6 && center.y + bend.y * rad < rKnee) {
            const V3 upPerp = V3{0.0, 1.0, 0.0} - axis * axis.y;
            const double amp = norm(upPerp);
            if (amp > 1e-9) {
                const V3 upHat = upPerp * (1.0 / amp);
                const double need = (rKnee - center.y) / rad;
                if (need >= amp * 0.999) {
                    bend = upHat;
                } else {
                    // Continuous closed-form lift from bend toward upHat (no atan2/branch flip).
                    const double c = clip(dot(bend, upHat), -0.9999, 0.9999);
                    const double s = clip(need / amp, -0.9999, 0.9999);
                    if (s > c) {
                        const double k = -c + s * std::sqrt((std::max)(0.0, (1.0 - c * c) / (std::max)(1e-6, 1.0 - s * s)));
                        const V3 cand = bend + upHat * (std::max)(0.0, k);
                        const double cn = norm(cand);
                        bend = cn > 1e-6 ? cand * (1.0 / cn) : upHat;
                    }
                }
            }
        }
    }
    const V3 knee = hip + axis * along + bend * rad;
    const V3 end = hip + axis * d;
    const double side = front ? 1 : -1;
    const V3 hinge = unit(cross(axis, bend)) * side;
    const V3 restAxis = unit(R[J[Wrist]] - R[J[Upper]]);
    const V3 restBend = unit(restPole - restAxis * dot(restPole, restAxis));
    const V3 restHinge = unit(cross(restAxis, restBend)) * side;
    auto place = [&](int joint, const V3 &now, const V3 &was) {
        f.rotation[joint] = frameOf(now, hinge) * transpose(frameOf(was, restHinge));
        local[joint] = transpose(up) * f.rotation[joint];
        up = f.rotation[joint];
    };
    place(J[Upper], knee - hip, R[J[Lower]] - R[J[Upper]]);
    place(J[Lower], end - knee, R[J[Wrist]] - R[J[Lower]]);
    local[J[Wrist]] = transpose(up) * F * pitch(effLean - restLean);
    local[J[Toe]] = transpose(pitch(effLean - restLean)) * pitch(heel);
    return distance / (a + b);
}

// ---- gaits --------------------------------------------------------------------------------
struct Gait {
    double seconds, stride, duty, lift, drop, bob, yaw, roll, flex, tail, neck, nose, ears, fold;
    double hindSwingLean = 22, hindReachLean = -24;
    RigFrontSwing::Profile frontSwing;
    double touchdown[4], tailPose[4] = {};
    double variation = 0;
    int seed = 0;
    int cycles = 1;

    double signal(double t, int channel) const {
        const double phase = std::fmod(seed * .61803398875 + channel * .38196601125, 1.);
        return variation * std::sin(2 * kPi * (phase + t / cycles));
    }
};
bool readGait(const json &g, Gait &out) {
    const std::pair<const char *, double *> fields[] = {
        {"seconds", &out.seconds}, {"stride", &out.stride}, {"duty", &out.duty}, {"lift", &out.lift},
        {"drop", &out.drop},       {"bob", &out.bob},       {"yaw", &out.yaw},   {"roll", &out.roll},
        {"flex", &out.flex},       {"tail", &out.tail},     {"neck", &out.neck}, {"nose", &out.nose},
        {"ears", &out.ears}};
    for (const auto &field : fields) {
        if (!g.contains(field.first) || !g[field.first].is_number())
            return false;
        *field.second = g[field.first].get<double>();
    }
    if (!RigFrontSwing::read(g, out.frontSwing))
        return false;
    out.variation = g.value("variation", 0.);
    out.seed = g.value("seed", 0);
    out.cycles = g.value("cycles", 1);
    out.fold = 86;
    if (g.contains("fold")) {
        if (!g["fold"].is_number())
            return false;
        out.fold = g["fold"].get<double>();
    }
    out.hindSwingLean = 22;
    if (g.contains("hind_swing_lean")) {
        if (!g["hind_swing_lean"].is_number())
            return false;
        out.hindSwingLean = g["hind_swing_lean"].get<double>();
    }
    out.hindReachLean = -24;
    if (g.contains("hind_reach_lean")) {
        if (!g["hind_reach_lean"].is_number())
            return false;
        out.hindReachLean = g["hind_reach_lean"].get<double>();
    }
    if (g.contains("tail_pose")) { // How the species carries its tail.
        const auto &row = g["tail_pose"];
        if (!row.is_array() || row.size() != 4)
            return false;
        for (int i = 0; i < 4; ++i) {
            if (!row[i].is_number())
                return false;
            out.tailPose[i] = row[i].get<double>();
        }
    }
    if (!g.contains("touchdown") || !g["touchdown"].is_object())
        return false;
    for (int leg = 0; leg < 4; ++leg) {
        const auto &rows = g["touchdown"];
        if (!rows.contains(kLegs[leg]) || !rows[kLegs[leg]].is_number())
            return false;
        out.touchdown[leg] = rows[kLegs[leg]].get<double>();
    }
    return out.seconds > .05 && out.seconds < 60 && out.duty > .05 && out.duty < .95;
}

struct Paw {
    V3 offset;
    double lean, heel;
};
Paw pawAt(const Gait &g, bool front, double t) {
    const double d = g.duty, s = g.stride, w = 1 - d, f = (t - d) / w;
    double z = s * (d / 2 - t), y = 0;
    if (f > 0) { // Leaves and meets the ground at ground speed.
        const double settle = (std::min)(w, .26);
        auto fade = [](double u) { return u < 1 ? u * std::pow(1 - u, 3) : 0.0; };
        z = s * d * (f * f * f * (10 - 15 * f + 6 * f * f) - .5);
        z += s * settle * (fade((1 - f) * w / settle) - fade(f * w / settle));
        y = g.lift * 64 * std::pow(f * (1 - f), 3);
    }
    Paw paw;
    paw.offset = {0, y, z};
    paw.lean = front ? periodic({{0, -20}, {d * .5, -9}, {d, 30}, {d + w * .38, g.fold}, {d + w * .78, 5}}, t)
                     : periodic({{0, -24}, {d * .5, -6}, {d, 30}, {d + w * .35, g.hindSwingLean},
                                 {d + w * .80, g.hindReachLean}}, t);
    paw.heel = periodic({{0, 0}, {d * .68, 0}, {d, 34}, {d + w * .35, 48}, {d + w * .85, -4}}, t);
    return paw;
}

double trunkLine(const std::vector<V3> &p, const Joints &j) {
    return degrees(std::atan2(p[j.chest].y - p[j.pelvis].y, p[j.chest].z - p[j.pelvis].z));
}
V3 trunkCentre(const std::vector<V3> &p, const Joints &j) { return (p[j.chest] + p[j.pelvis]) * .5; }

struct GaitPose {
    Locals local;
    V3 root;
    Frame frame;
    bool down[4];
    double reach = 0;
};

GaitPose gaitPose(const Rig &rig, const Joints &j, const Gait &g, double t) {
    GaitPose out;
    auto &local = out.local;
    local.resize(rig.names.size());
    auto wave = [](double phase) { return std::sin(2 * kPi * phase); };
    const double flex = g.flex * wave(t + .18), yaw = g.yaw * wave(t + .12), roll = g.roll * wave(t + .02);
    const int beat = g.flex > 5 ? 1 : 2;
    V3 root{0, g.bob * wave(beat * t + .1) - g.drop, 0};
    if (g.variation > 0) root.y += .001 * g.signal(t, 10);
    local[j.pelvis] = turn(kY, yaw) * turn(kZ, roll) * pitch(-1.4 * flex);
    const double share[4] = {1.1, 1.1, .4, .1};
    for (int i = 0; i < 4; ++i)
        local[i < 3 ? j.spine[i] : j.chest] =
            turn(kY, -yaw * .44) * turn(kZ, -roll * .42) * pitch(flex * share[i]);
    const double lift = g.flex > 5 ? 18 : g.duty < .5 ? 6 : 0;
    for (int i = 0; i < 4; ++i)
        local[j.tail[i]] = turn(kY, g.tail * wave(t - .13 * i)) * pitch(lift + g.tailPose[i] - .35 * flex);
    // Bending the back must not throw the shoulders up and down: keep the hip-shoulder line level.
    Frame f = forward(rig, local, root);
    local[j.pelvis] =
        pitch(trunkLine(f.position, j) - trunkLine(rig.rest, j) + .25 * flex) * local[j.pelvis];
    f = forward(rig, local, root);
    const V3 shift = trunkCentre(rig.rest, j) - trunkCentre(f.position, j) + root;
    root = root + V3{0, shift.y, shift.z};
    f = forward(rig, local, root);
    // Neck base carries the reach, the middle keeps its curve, the skull joint keeps the gaze level.
    const M3 &chest = f.rotation[j.chest];
    const double lean = degrees(std::asin(clip(-chest.m[1][2], -1, 1)));
    const double pump = 2.0 * wave(beat * t + .35);
    local[j.neck[0]] = transpose(chest) * pitch(lean * .15) * pitch(g.neck * .75 + pump);
    local[j.neck[1]] = pitch(g.neck * .15 - .2 * pump);
    local[j.neck[2]] = pitch(-g.neck * .25 - .3 * pump);
    const M3 up = chest * local[j.neck[0]] * local[j.neck[1]] * local[j.neck[2]];
    local[j.head] = transpose(up) * pitch(g.nose + .1 * lean);
    f = forward(rig, local, root);
    for (int leg = 0; leg < 4; ++leg) {
        double phase = std::fmod(t - g.touchdown[leg], 1.0);
        phase = phase < 0 ? phase + 1 : phase;
        const double swing = (phase - g.duty) / (1 - g.duty);
        double change = 0;
        if (swing > 0 && g.variation > 0) {
            change = g.signal(t, leg) * std::pow(4 * swing * (1 - swing), 3);
            phase += .005 * (1 - g.duty) * change;
        }
        Paw paw = pawAt(g, isFront(leg), phase);
        if (isFront(leg) && g.frontSwing.enabled && phase > g.duty && phase < 1.0) {
            const int *J = j.leg[leg];
            const V3 meta = rig.rest[J[Wrist]] - rig.rest[J[Toe]];
            RigFrontSwing::apply(g.frontSwing, (phase-g.duty)/(1-g.duty),
                                 degrees(std::atan2(meta.z, meta.y)), paw.lean, paw.heel);
        }
        if (change != 0) {
            paw.offset.y *= 1 + .025 * change;
            paw.offset.z += .002 * change;
        }
        out.down[leg] = phase < g.duty;
        out.reach = (std::max)(out.reach, solveLeg(rig, j, leg, f, paw.offset, paw.lean, paw.heel,
                                                   local, nullptr));
    }
    out.frame = forward(rig, local, root);
    out.root = root;
    return out;
}

void setEars(const Joints &j, const Gait &g, double base, double mid, Locals &local) {
    for (int s = 0; s < 2; ++s) {
        local[j.ear[s][0]] = turn(kZ, (s == 0 ? -10 : 10) * (std::max)(g.ears / 90, 0.0)) *
                             pitch(-(g.ears * .85 + base));
        local[j.ear[s][1]] = pitch(-(g.ears * .15 + mid));
    }
}

// Damped springs driven by the head's own acceleration, run until the cycle repeats.
std::array<std::vector<double>, 2> earSprings(const Rig &rig, const Joints &j, const Gait &g,
                                              const std::vector<GaitPose> &poses) {
    const int n = static_cast<int>(poses.size()), steps = 16;
    const double dt = g.seconds * g.cycles / n, h = dt / steps;
    const double length = norm(rig.rest[j.ear[0][2]] - rig.rest[j.ear[0][0]]);
    const double hz[2] = {8.0, 5.5}, damping[2] = {.60, .40};
    std::array<std::vector<double>, 2> swing;
    for (int part = 0; part < 2; ++part) {
        const double w = 2 * kPi * hz[part], back = radians(g.ears * (part == 0 ? .85 : 1.0));
        double x = 0, v = 0;
        swing[part].assign(n, 0.0);
        for (int lap = 0; lap < 14; ++lap)
            for (int i = 0; i < n; ++i) {
                auto head = [&](int k) { return poses[(k + n) % n].frame.position[j.head]; };
                const V3 a = (head(i + 1) - head(i) * 2 + head(i - 1)) * (1 / (dt * dt));
                // Inertia pushes the ear against the head's acceleration, across its own direction.
                const double push = (a.z * std::cos(back) + a.y * std::sin(back)) / length;
                for (int k = 0; k < steps; ++k) {
                    v += (push - w * w * x - 2 * damping[part] * w * v) * h;
                    x += v * h;
                }
                swing[part][(i + 1) % n] = kEarLimit * std::tanh(degrees(x) / kEarLimit);
            }
    }
    return swing;
}

// ---- measurement --------------------------------------------------------------------------
// Joint angles seen across the leg's own hinge, so they stay valid when the body rolls over.
std::map<std::string, double> legAngles(const Joints &j, const Frame &f, int leg) {
    const int *J = j.leg[leg];
    const auto &p = f.position;
    auto angle = [&](int a, int b, int c, int bone) {
        const V3 u = p[J[a]] - p[J[b]], v = p[J[c]] - p[J[b]];
        return positive(degrees(std::atan2(dot(cross(v, u), f.rotation[J[bone]] * kX), dot(u, v))));
    };
    const bool front = isFront(leg);
    const V3 thigh = transpose(f.rotation[front ? j.chest : j.pelvis]) * unit(p[J[Lower]] - p[J[Upper]]);
    const double spread = degrees(std::asin(clip(thigh.x, -1, 1))) * sideOf(leg);
    if (front)
        return {{"front.spread", spread},
                {"front.shoulder", angle(Scapula, Upper, Lower, Upper)},
                {"front.elbow", 360 - angle(Upper, Lower, Wrist, Lower)},
                {"front.wrist", angle(Lower, Wrist, Toe, Lower)}};
    return {{"hind.spread", spread},
            {"hind.stifle", angle(Upper, Lower, Wrist, Lower)},
            {"hind.hock", 360 - angle(Lower, Wrist, Toe, Lower)}};
}

class Limits {
    std::map<std::string, json> worst;

  public:
    void add(const Rig &rig, const Joints &j, const Frame &f, double seconds) {
        for (int leg = 0; leg < 4; ++leg)
            for (const auto &row : legAngles(j, f, leg)) {
                const auto &range = rig.limits.at(row.first);
                const double over = (std::max)(range.first - row.second, row.second - range.second);
                auto &entry = worst[row.first];
                if (over > (entry.is_null() ? 0.0 : entry["degrees"].get<double>()))
                    entry = {{"degrees", over}, {"leg", kLegs[leg]}, {"seconds", seconds}};
            }
    }
    json result() const {
        json out = json::object();
        for (const auto &row : worst)
            if (!row.second.is_null())
                out[row.first] = row.second;
        return out;
    }
};

// ---- actions ------------------------------------------------------------------------------
struct Action {
    double seconds = 0, gravity = kGravity;
    Tracks channels, legs[4];
    bool flies = false;
    double t0, t1, y0, y1, z0, z1, crouch, settle;

    double get(const char *name, double t) const {
        const auto found = channels.find(name);
        return found == channels.end() ? 0.0 : found->second.at(t)[0];
    }
    std::array<double, 3> foot(int leg, const char *name, double t, double fallback = 0) const {
        const auto found = legs[leg].find(name);
        return found == legs[leg].end() ? std::array<double, 3>{fallback, 0, 0} : found->second.at(t);
    }
    V3 centre(double t) const {
        V3 c{channels.count("x") ? get("x", t) : 0., get("y", t), get("z", t)};
        if (!flies)
            return c;
        const double span = t1 - t0, vy = (y1 - y0) / span + gravity * span / 2, vz = (z1 - z0) / span;
        if (t0 <= t && t <= t1) {
            const double u = t - t0;
            return {0, y0 + vy * u - gravity * u * u / 2, z0 + vz * u};
        }
        // Meet the flight with its own velocity on both sides.
        auto join = [&](double near_, double far_, double ey, double ez, double v) {
            if (t <= (std::min)(near_, far_) || t >= (std::max)(near_, far_))
                return;
            const double h = near_ - far_, u = (t - far_) / h;
            c.y = hermite(h, u, get("y", far_), ey, 0, v);
            c.z = hermite(h, u, get("z", far_), ez, 0, vz);
        };
        join(t0, crouch, y0, z0, vy);
        join(t1, settle, y1, z1, vy - gravity * span);
        return c;
    }
};

bool readAction(const json &a, Action &out) {
    if (!a.contains("seconds") || !a["seconds"].is_number() || !a.contains("channels") ||
        !a.contains("legs") || !a["legs"].is_object() || !readTracks(a["channels"], out.channels))
        return false;
    out.seconds = a["seconds"].get<double>();
    for (int leg = 0; leg < 4; ++leg)
        for (const char *key : {isFront(leg) ? "front" : "hind", kLegs[leg]}) // Own keys win.
            if (a["legs"].contains(key) && !readTracks(a["legs"][key], out.legs[leg]))
                return false;
    if (a.contains("flight")) {
        const auto &f = a["flight"];
        const std::pair<const char *, double *> fields[] = {
            {"start", &out.t0}, {"end", &out.t1}, {"y0", &out.y0},         {"y1", &out.y1},
            {"z0", &out.z0},    {"z1", &out.z1},  {"crouch", &out.crouch}, {"settle", &out.settle}};
        for (const auto &field : fields) {
            if (!f.contains(field.first) || !f[field.first].is_number())
                return false;
            *field.second = f[field.first].get<double>();
        }
        out.flies = out.crouch < out.t0 && out.t0 < out.t1 && out.t1 < out.settle;
        if (!out.flies)
            return false;
    }
    return out.seconds > .05 && out.seconds <= 120;
}

struct Touch {
    double height = 1e30;
    int joint = -1;
    V3 point; // The lowest skin point, in the joint's frame.
};
Touch lowest(const Frame &f, const std::vector<Contact> &spheres, const std::set<int> *only = nullptr) {
    Touch best;
    for (const auto &s : spheres) {
        if (only && !only->count(s.joint))
            continue;
        const V3 offset = f.rotation[s.joint] * s.offset;
        const double height = f.position[s.joint].y + offset.y - s.radius;
        if (height < best.height)
            best = {height, s.joint, transpose(f.rotation[s.joint]) * (offset - V3{0, s.radius, 0})};
    }
    return best;
}

Locals actionTrunk(const Rig &rig, const Joints &j, const Action &act, double t) {
    Locals local(rig.names.size());
    const double flex = act.get("flex", t), twist = act.get("twist", t), bend = act.get("bend", t);
    const double share[4] = {1.1, 1.1, .5, .2};
    for (int i = 0; i < 4; ++i)
        local[i < 3 ? j.spine[i] : j.chest] =
            turn(kZ, twist * share[i] / 2.9) * turn(kY, bend * share[i] / 2.9) * pitch(flex * share[i]);
    const Frame f = forward(rig, local, {});
    local[j.pelvis] = turn(kY, act.get("yaw", t)) * turn(kZ, act.get("roll", t)) * pitch(act.get("pitch", t)) *
                      turn(kZ, -twist * .5) * pitch(trunkLine(f.position, j) - trunkLine(rig.rest, j));
    const double neck = act.get("neck", t), look = act.get("look", t);
    local[j.neck[0]] = turn(kY, look * .4) * pitch(neck * .7);
    local[j.neck[1]] = turn(kY, look * .15) * pitch(neck * .15);
    local[j.neck[2]] = turn(kY, look * .2) * pitch(neck * .15);
    local[j.head] = turn(kY, look * .25) * pitch(act.get("nod", t));
    const int jaw = rig.index("jaw");
    if (jaw >= 0 && act.channels.count("jaw")) {
        local[jaw] = pitch(clip(act.get("jaw", t), 0., 35.));
    }
    if (jaw >= 0 && act.channels.count("jaw_yaw"))
        local[jaw] = turn(kY, clip(act.get("jaw_yaw", t), -12., 12.)) * local[jaw];
    if (act.channels.count("blink")) {
        const V3 axis{act.get("blink_axis_x", t), act.get("blink_axis_y", t), act.get("blink_axis_z", t)};
        const double blink = clip(act.get("blink", t), 0., 1.);
        if (norm(axis) > 1e-6) {
            for (int s = 0; s < 2; ++s) {
                const std::string prefix = s == 0 ? "left_" : "right_";
                const V3 hinge = s == 0 ? axis : V3{axis.x, -axis.y, -axis.z};
                for (const auto &lid : {std::pair<const char*, double>{"lid.upper", act.get("blink_upper", t)},
                                       {"lid.lower", -act.get("blink_lower", t)}}) {
                    const int joint = rig.index(prefix + lid.first);
                    if (joint >= 0) local[joint] = turn(hinge, blink * lid.second);
                }
            }
        }
    }
    for (int i = 0; i < 4; ++i) { // Each tail joint follows a little later.
        const double late = (std::max)(0.0, t - .05 * (i + 1));
        local[j.tail[i]] = turn(kY, act.get("wag", late) / 4) * pitch(act.get("tail", late) / 4 + (i > 1 ? act.get("curl", late) / 2 : 0));
    }
    if (act.channels.count("tail_base")) {
        local[j.tail[0]] = local[j.tail[0]] * pitch(act.get("tail_base", t));
    }
    for (int s = 0; s < 2; ++s) {
        local[j.ear[s][0]] = pitch(-act.get("ears", t) * .85);
        local[j.ear[s][1]] = pitch(-act.get("ears", t) * .15);
        const char *ear = s == 0 ? "ear_left" : "ear_right";
        const char *yaw = s == 0 ? "ear_yaw_left" : "ear_yaw_right";
        if (act.channels.count(ear) || act.channels.count(yaw)) {
            const double own = act.channels.count(ear) ? act.get(ear, t) : act.get("ears", t);
            local[j.ear[s][0]] = turn(kY, act.get(yaw, t)) * pitch(-own * .85);
            local[j.ear[s][1]] = pitch(-own * .15);
        }
    }
    return local;
}

struct Soft {
    std::vector<int> chain;
    double radius;
};
std::vector<Soft> softChains(const Joints &j) {
    return {{std::vector<int>(j.tail, j.tail + 5), .018},
            {std::vector<int>(j.ear[0], j.ear[0] + 3), .006},
            {std::vector<int>(j.ear[1], j.ear[1] + 3), .006}};
}

// Tail and ears lie on the ground instead of passing through it.
void drape(const Rig &rig, const Joints &j, Frame &f) {
    const V3 back = level(f.rotation[j.pelvis] * V3{0, 0, -1});
    for (const auto &soft : softChains(j))
        for (size_t i = 0; i + 1 < soft.chain.size(); ++i) {
            const V3 from = f.position[soft.chain[i]], d = f.position[soft.chain[i + 1]] - from;
            double radius = soft.radius;
            for (const auto& contact : rig.limb) {
                if (contact.joint == soft.chain[i + 1] && norm(contact.offset) == 0) {
                    radius = (std::max)(radius, contact.radius);
                }
            }
            if (from.y + d.y >= radius) {
                continue;
            }
            const double size = norm(d), y = clip(radius - from.y, -size, size);
            V3 flat = level(d);
            flat = flat - back * (std::min)(0.0, dot(flat, back)) + back * (.4 * size);
            if (norm(flat) < 1e-9)
                continue;
            const M3 r = aim(d, unit(flat) * std::sqrt(size * size - y * y) + V3{0, y, 0});
            for (size_t k = i; k < soft.chain.size(); ++k)
                f.rotation[soft.chain[k]] = r * f.rotation[soft.chain[k]];
            for (size_t k = i + 1; k < soft.chain.size(); ++k) {
                const int a = soft.chain[k - 1], b = soft.chain[k];
                f.position[b] = f.position[a] + f.rotation[a] * (rig.rest[b] - rig.rest[a]);
            }
        }
}

// Tail and ears cannot snap: average each segment's direction over about a tenth of a second.
void soften(const Rig &rig, const Joints &j, std::vector<Frame> &frames) {
    constexpr int half = 7;
    double weight[2 * half + 1], total = 0;
    for (int k = -half; k <= half; ++k)
        total += weight[k + half] = std::exp(-.5 * (k / 2.8) * (k / 2.8));
    const int n = static_cast<int>(frames.size());
    for (const auto &soft : softChains(j)) {
        std::vector<std::vector<V3>> direction(soft.chain.size() - 1, std::vector<V3>(n));
        for (size_t s = 0; s < direction.size(); ++s)
            for (int i = 0; i < n; ++i) {
                V3 sum;
                for (int k = -half; k <= half; ++k) {
                    const auto &p = frames[static_cast<size_t>(clip(i + k, 0, n - 1))].position;
                    sum = sum + (p[soft.chain[s + 1]] - p[soft.chain[s]]) * (weight[k + half] / total);
                }
                direction[s][i] = unit(sum);
            }
        for (int i = 0; i < n; ++i)
            for (size_t s = 0; s < direction.size(); ++s) {
                const int a = soft.chain[s], b = soft.chain[s + 1];
                const V3 rest = rig.rest[b] - rig.rest[a];
                auto &f = frames[i];
                double rB = 0.0;
                for (const auto &contact : rig.limb) {
                    if (contact.joint == b && norm(contact.offset) == 0.0)
                        rB = (std::max)(rB, contact.radius);
                }
                V3 dir = direction[s][i];
                const double len = norm(rest);
                if (rB > 0.0 && len > 1e-9 && f.position[a].y + dir.y * len < rB) {
                    const double nxtY = f.position[a].y + dir.y * len;
                    const double dy = clip(rB - f.position[a].y, -len, len);
                    const V3 flat = level(dir) * len;
                    const double fn = norm(flat);
                    const double horiz = std::sqrt((std::max)(0.0, len * len - dy * dy));
                    V3 ref = level(f.rotation[j.pelvis] * V3{0.0, 0.0, -1.0});
                    const double rn = norm(ref);
                    ref = rn > 1e-6 ? ref * (1.0 / rn) : V3{0.0, 0.0, -1.0};
                    const double refScale = 0.25 * len;
                    const double wH = smoothstep(fn / (std::max)(refScale, 1e-9));
                    const double pushW = smoothstep((rB - nxtY) / (std::max)(0.15 * len, 1e-9));
                    const V3 blend = flat + ref * (refScale * (1.0 - wH) * pushW);
                    const double bn = norm(blend);
                    const V3 hDir = bn > 1e-6 ? blend * (1.0 / bn) : ref;
                    const V3 want = hDir * horiz + V3{0, dy, 0};
                    dir = unit(want);
                }
                f.rotation[a] = aim(f.rotation[a] * rest, dir) * f.rotation[a];
                f.position[b] = f.position[a] + f.rotation[a] * rest;
            }
    }
}

// H-4D: Whittaker-Henderson C2 smoother over [lo..hi] with fixed boundary values outside [lo..hi].
// Exact banded pentadiagonal Cholesky solve (1:1 parity with Python _whittaker_smooth).
void whittakerSmooth(std::vector<V3> &y, int lo, int hi, double lam) {
    const int n = static_cast<int>(y.size());
    const int m = hi - lo + 1;
    if (m <= 0 || lam <= 0.0)
        return;
    std::vector<double> d0(static_cast<size_t>(m), 1.0);
    std::vector<double> d1(static_cast<size_t>((std::max)(0, m - 1)), 0.0);
    std::vector<double> d2(static_cast<size_t>((std::max)(0, m - 2)), 0.0);
    std::vector<V3> b(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i)
        b[static_cast<size_t>(i)] = y[static_cast<size_t>(lo + i)];

    const int cStart = (std::max)(1, lo - 1);
    const int cEnd = (std::min)(n - 2, hi + 1);
    for (int c = cStart; c <= cEnd; ++c) {
        const int idx[3] = {c - 1, c, c + 1};
        const double w[3] = {1.0, -2.0, 1.0};
        V3 fixed{};
        for (int k = 0; k < 3; ++k) {
            if (idx[k] < lo || idx[k] > hi)
                fixed = fixed + y[static_cast<size_t>(idx[k])] * w[k];
        }
        for (int k = 0; k < 3; ++k) {
            if (idx[k] < lo || idx[k] > hi)
                continue;
            const int r = idx[k] - lo;
            b[static_cast<size_t>(r)] = b[static_cast<size_t>(r)] - fixed * (lam * w[k]);
            for (int k2 = 0; k2 < 3; ++k2) {
                if (idx[k2] < lo || idx[k2] > hi || idx[k2] < idx[k])
                    continue;
                const int diff = idx[k2] - idx[k];
                const double val = lam * w[k] * w[k2];
                if (diff == 0)
                    d0[static_cast<size_t>(r)] += val;
                else if (diff == 1)
                    d1[static_cast<size_t>(r)] += val;
                else if (diff == 2)
                    d2[static_cast<size_t>(r)] += val;
            }
        }
    }

    std::vector<double> l0(static_cast<size_t>(m), 0.0);
    std::vector<double> l1(static_cast<size_t>((std::max)(0, m - 1)), 0.0);
    std::vector<double> l2(static_cast<size_t>((std::max)(0, m - 2)), 0.0);
    for (int i = 0; i < m; ++i) {
        const size_t ui = static_cast<size_t>(i);
        double s = d0[ui];
        if (i >= 1)
            s -= l1[ui - 1] * l1[ui - 1];
        if (i >= 2)
            s -= l2[ui - 2] * l2[ui - 2];
        l0[ui] = std::sqrt((std::max)(s, 1e-12));
        if (i + 1 < m) {
            double s1 = d1[ui];
            if (i >= 1)
                s1 -= l1[ui - 1] * l2[ui - 1];
            l1[ui] = s1 / l0[ui];
        }
        if (i + 2 < m)
            l2[ui] = d2[ui] / l0[ui];
    }

    std::vector<V3> z(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i) {
        const size_t ui = static_cast<size_t>(i);
        V3 s = b[ui];
        if (i >= 1)
            s = s - z[ui - 1] * l1[ui - 1];
        if (i >= 2)
            s = s - z[ui - 2] * l2[ui - 2];
        z[ui] = s * (1.0 / l0[ui]);
    }
    std::vector<V3> x(static_cast<size_t>(m));
    for (int i = m - 1; i >= 0; --i) {
        const size_t ui = static_cast<size_t>(i);
        V3 s = z[ui];
        if (i + 1 < m)
            s = s - x[ui + 1] * l1[ui];
        if (i + 2 < m)
            s = s - x[ui + 2] * l2[ui];
        x[ui] = s * (1.0 / l0[ui]);
    }
    for (int i = 0; i < m; ++i)
        y[static_cast<size_t>(lo + i)] = x[static_cast<size_t>(i)];
}

// H-4D: Whittaker-Henderson C2 smoothing of non-planted leg joints with fixed planted frames,
// preserving bone lengths, limb sphere ground clearance, and bit-exact planted paws.
void softenLegs(const Rig &rig, const Joints &j, const Action &act, std::vector<Frame> &frames) {
    const int n = static_cast<int>(frames.size());
    if (n < 5)
        return;
    constexpr double kLambdas[2] = {120.0, 40.0};
    for (int leg = 0; leg < 4; ++leg) {
        std::vector<char> airMask(static_cast<size_t>(n), 0);
        bool anyAir = false;
        for (int i = 0; i < n; ++i) {
            const double hold = act.foot(leg, "hold", static_cast<double>(i) / kActionFps, 1.0)[0];
            if (hold < 0.999) {
                airMask[static_cast<size_t>(i)] = 1;
                anyAir = true;
            }
        }
        if (!anyAir)
            continue;

        struct Interval {
            int lo;
            int hi;
        };
        std::vector<Interval> intervals;
        for (int i = 0; i < n;) {
            if (airMask[static_cast<size_t>(i)]) {
                int end = i;
                while (end + 1 < n && airMask[static_cast<size_t>(end + 1)])
                    ++end;
                intervals.push_back({i, end});
                i = end + 1;
            } else {
                ++i;
            }
        }

        const int chain[5] = {
            j.leg[leg][Upper], j.leg[leg][Lower], j.leg[leg][Wrist],
            j.leg[leg][Toe], j.leg[leg][Tip]
        };
        std::vector<double> lens[4];
        for (int s = 0; s < 4; ++s) {
            lens[s].resize(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                const auto &p = frames[static_cast<size_t>(i)].position;
                lens[s][static_cast<size_t>(i)] = norm(p[chain[s + 1]] - p[chain[s]]);
            }
        }
        const double tipFloor = (std::min)(0.010, rig.rest[chain[4]].y);
        // Freeze collision offsets before the two passes, just like Python.
        // Updating render rotations must not change the next floor decision.
        std::vector<std::array<M3, 4>> collisionRotation(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            for (int s = 0; s < 4; ++s)
                collisionRotation[i][s] = frames[i].rotation[chain[s + 1]];

        std::vector<V3> pts(static_cast<size_t>(n));
        for (double lam : kLambdas) {
            for (int s = 0; s < 4; ++s) {
                const int a = chain[s];
                const int b = chain[s + 1];
                const V3 rest = rig.rest[b] - rig.rest[a];
                for (int i = 0; i < n; ++i)
                    pts[static_cast<size_t>(i)] = frames[static_cast<size_t>(i)].position[b];
                for (const auto &iv : intervals)
                    whittakerSmooth(pts, iv.lo, iv.hi, lam);
                for (int i = 0; i < n; ++i) {
                    if (!airMask[static_cast<size_t>(i)])
                        continue;
                    auto &f = frames[static_cast<size_t>(i)];
                    double rB = (s == 3) ? tipFloor : 0.0;
                    for (const auto &contact : rig.limb) {
                        if (contact.joint != b)
                            continue;
                        const bool hasOff = (contact.offset.x != 0.0 ||
                                             contact.offset.y != 0.0 ||
                                             contact.offset.z != 0.0);
                        const double wy = hasOff ? (collisionRotation[i][s] * contact.offset).y : 0.0;
                        rB = (std::max)(rB, contact.radius - wy);
                    }
                    const double size = lens[s][static_cast<size_t>(i)];
                    V3 v = pts[static_cast<size_t>(i)] - f.position[a];
                    const double vn = norm(v);
                    v = (vn > 1e-9) ? v * (size / vn) : (f.position[b] - f.position[a]);
                    V3 nxt = f.position[a] + v;
                    if (rB > 0.0 && nxt.y < rB) {
                        const double dy = clip(rB - f.position[a].y, -size, size);
                        const V3 flat = level(v);
                        const double fn = norm(flat);
                        const double horiz = std::sqrt((std::max)(0.0, size * size - dy * dy));
                        const V3 hDir = (fn > 1e-6) ? flat * (1.0 / fn) : V3{0.0, 0.0, 1.0};
                        nxt = f.position[a] + hDir * horiz + V3{0.0, dy, 0.0};
                    }
                    const V3 newDir = nxt - f.position[a];
                    if (norm(newDir) > 1e-9 && norm(rest) > 1e-9)
                        f.rotation[a] = aim(f.rotation[a] * rest, unit(newDir)) * f.rotation[a];
                    f.position[b] = nxt;
                }
            }
        }
    }
}

// H-4C: body-attached joint angles for rolling (tucked near ground, relaxed in air, within limits).
void fkRollLeg(const Rig &rig, const Joints &j, int leg, const std::map<std::string, double> &restAng,
               double rollDeg, double tNorm, double extraTuck, double wTuck, Locals &out) {
    const bool front = isFront(leg);
    const double sideSign = sideOf(leg);
    const double rRad = radians(rollDeg);
    const double upPhase = 0.5 * (1.0 - std::cos(rRad));
    const double sidePhase = std::sin(rRad) * sideSign;
    const double wave =
        std::sin(2.0 * kPi * tNorm * 2.0 + (front ? 0.0 : 1.2) + (sideSign > 0.0 ? 0.0 : 0.7));
    const double rawTuck =
        (0.68 + 0.16 * (1.0 - upPhase) - 0.08 * sidePhase + 0.04 * wave) * wTuck + extraTuck;
    const double tuck = 0.5 * (1.0 + std::tanh(2.0 * (rawTuck - 0.5))) * wTuck;
    const double spread = sideSign * (5.0 + 7.0 * upPhase) * wTuck * (1.0 - 0.5 * extraTuck);
    const auto &J = j.leg[leg];
    if (front) {
        const double elSpan = (std::max)(0.0, restAng.at("front.elbow") - (rig.limits.at("front.elbow").first + 4.0));
        const double wrSpan = (std::max)(0.0, restAng.at("front.wrist") - (rig.limits.at("front.wrist").first + 4.0));
        const double dSh = (16.0 + 38.0 * tuck) * wTuck;
        const double dEl = (std::min)(elSpan, 74.0) * (0.25 + 0.75 * tuck) * wTuck;
        const double dWr = (std::min)(wrSpan, 78.0) * (0.25 + 0.75 * tuck) * wTuck;
        out[J[Scapula]] = pitch(-6.0 * tuck * wTuck);
        out[J[Upper]] = turn(kZ, spread) * pitch(dSh);
        out[J[Lower]] = pitch(-dEl);
        out[J[Wrist]] = pitch(dWr);
        out[J[Toe]] = pitch(12.0 * tuck * wTuck);
    } else {
        const double stSpan = (std::max)(0.0, restAng.at("hind.stifle") - (rig.limits.at("hind.stifle").first + 4.0));
        const double hkSpan = (std::max)(0.0, restAng.at("hind.hock") - (rig.limits.at("hind.hock").first + 4.0));
        const double dHip = (20.0 + 40.0 * tuck) * wTuck;
        const double dSt = (std::min)(stSpan, 74.0) * (0.25 + 0.75 * tuck) * wTuck;
        const double dHk = (std::min)(hkSpan, 72.0) * (0.25 + 0.75 * tuck) * wTuck;
        out[J[Upper]] = turn(kZ, spread) * pitch(-dHip);
        out[J[Lower]] = pitch(dSt);
        out[J[Wrist]] = pitch(-dHk);
        out[J[Toe]] = pitch(-12.0 * tuck * wTuck);
    }
}

double limbSignedPen(const Rig &rig, const Joints &j, const Frame &f, int leg) {
    const auto &J = j.leg[leg];
    double pen = -(f.position[J[Tip]].y - (std::min)(.010, rig.rest[J[Tip]].y));
    auto isLegJoint = [&](int joint) {
        for (int b = Scapula; b < BoneCount; ++b)
            if (J[b] == joint)
                return true;
        return false;
    };
    auto checkList = [&](const std::vector<Contact> &list) {
        for (const auto &c : list) {
            if (isLegJoint(c.joint)) {
                const double y = (f.position[c.joint] + f.rotation[c.joint] * c.offset).y - c.radius;
                if (-y > pen)
                    pen = -y;
            }
        }
    };
    checkList(rig.body);
    checkList(rig.limb);
    return pen;
}

struct Contacts {
    bool planted[4];
    V3 wanted[4];
};

void solveAction(const Rig &rig, const Joints &j, const Action &act, std::vector<Frame> &frames,
                 std::vector<Contacts> &contacts) {
    const V3 mean = trunkCentre(rig.rest, j);
    std::set<int> foreGroup{j.chest}, rearGroup{j.pelvis, j.spine[0]};
    for (int leg = 0; leg < 4; ++leg)
        for (int b = Scapula; b < BoneCount; ++b)
            if (j.leg[leg][b] >= 0)
                (isFront(leg) ? foreGroup : rearGroup).insert(j.leg[leg][b]);
    bool rollFk = false;
    if (const auto it = act.channels.find("roll"); it != act.channels.end()) {
        for (const auto &kv : it->second.v)
            if (std::fabs(kv[0]) > 120.0)
                rollFk = true;
    }
    std::map<std::string, double> restAng[4];
    double legLen[4] = {};
    double minLegLen = 1e9;
    Locals standIk(rig.names.size());
    if (rollFk) {
        const Frame restFrame = forward(rig, Locals(rig.names.size()), {});
        for (int leg = 0; leg < 4; ++leg) {
            restAng[leg] = legAngles(j, restFrame, leg);
            const auto &J = j.leg[leg];
            legLen[leg] = norm(rig.rest[J[Lower]] - rig.rest[J[Upper]])
                        + norm(rig.rest[J[Wrist]] - rig.rest[J[Lower]])
                        + norm(rig.rest[J[Toe]] - rig.rest[J[Wrist]])
                        + norm(rig.rest[J[Tip]] - rig.rest[J[Toe]]);
            minLegLen = (std::min)(minLegLen, legLen[leg]);
        }
        // Precompute calm standing IK leg locals at t=0 (including settle and ground clearance).
        standIk = actionTrunk(rig, j, act, 0.0);
        const double sSettle = act.get("settle", 0.0);
        for (int k = 0; sSettle > 0 && k < 4; ++k) {
            const Frame sf0 = forward(rig, standIk, {});
            const double sDrop = lowest(sf0, rig.body, &foreGroup).height - lowest(sf0, rig.body, &rearGroup).height;
            const V3 sAlong = level(sf0.position[j.chest] - sf0.position[j.pelvis]);
            const double sTilt = degrees(std::atan2(sDrop, norm(sAlong)));
            standIk[j.pelvis] = turn(cross(kY, sAlong), sSettle * sTilt) * standIk[j.pelvis];
        }
        Frame sf = forward(rig, standIk, {});
        V3 sRoot = act.centre(0.0) + mean - trunkCentre(sf.position, j);
        sf = forward(rig, standIk, sRoot);
        sRoot.y -= (std::min)(lowest(sf, rig.body).height, 0.0);
        sf = forward(rig, standIk, sRoot);
        for (int leg = 0; leg < 4; ++leg) {
            const double side = sideOf(leg);
            const V3 rest = rig.rest[j.leg[leg][Tip]];
            const auto pl = act.foot(leg, "plant", 0.0);
            V3 tip = rest + V3{pl[0] * side, pl[1], pl[2]};
            tip.y = (std::max)(tip.y, (std::min)(.010, rest.y));
            const FootFrame foot{turn(kY, act.foot(leg, "toe", 0.0)[0] * side), 1.0};
            solveLeg(rig, j, leg, sf, tip - rest, act.foot(leg, "lean", 0.0, -8)[0],
                     act.foot(leg, "heel", 0.0)[0], standIk, &foot);
        }
    }
    V3 slide, gripPoint, gripWorld;
    int gripJoint = -1;
    const int count = static_cast<int>(std::lround(act.seconds * kActionFps)) + 1;
    for (int i = 0; i < count; ++i) {
        const double t = double(i) / kActionFps;
        Locals local = actionTrunk(rig, j, act, t);
        const double settle = act.get("settle", t);
        for (int k = 0; settle > 0 && k < 4; ++k) { // Weight goes to shoulders and hips, not one point.
            const Frame f = forward(rig, local, {});
            const double drop = lowest(f, rig.body, &foreGroup).height - lowest(f, rig.body, &rearGroup).height;
            const V3 along = level(f.position[j.chest] - f.position[j.pelvis]);
            const double tilt = degrees(std::atan2(drop, norm(along)));
            local[j.pelvis] = turn(cross(kY, along), settle * tilt) * local[j.pelvis];
        }
        Frame f = forward(rig, local, {});
        V3 root = act.centre(t) + mean - trunkCentre(f.position, j);
        f = forward(rig, local, root + slide);
        const double low = lowest(f, rig.body).height;
        const bool carried = low < 0;
        root.y -= (std::min)(low, 0.0);
        if (carried && gripJoint >= 0 && act.get("grip", t) > .5) // The touching skin point stays put.
            slide.x -= (f.position[gripJoint] + f.rotation[gripJoint] * gripPoint).x - gripWorld.x;
        f = forward(rig, local, root + slide);
        const Touch touch = lowest(f, rig.body);
        gripJoint = carried ? touch.joint : -1;
        if (carried) {
            gripPoint = touch.point;
            gripWorld = f.position[touch.joint] + f.rotation[touch.joint] * touch.point;
        }
        Contacts c;
        const bool inFlight = act.flies && t >= act.t0 && t <= act.t1;
        if (rollFk) {
            const double rollDeg = act.get("roll", t);
            const double tNorm = t / (std::max)(act.seconds, 1e-6);
            const double ramp = clip(act.seconds * 0.18, 0.55, 0.85);
            const double tuckRamp = clip(act.seconds * 0.25, 0.80, 1.15);
            const double wFkFrame = (std::min)(smootherstep(t / ramp), smootherstep((act.seconds - t) / ramp));
            const double wTuck = (std::min)(smootherstep(t / tuckRamp), smootherstep((act.seconds - t) / tuckRamp));
            auto applyLeg = [&](int leg, double extraTuck) {
                const auto &J = j.leg[leg];
                const int startBone = isFront(leg) ? Scapula : Upper;
                if (wFkFrame <= 1e-6) {
                    for (int b = startBone; b <= Toe; ++b)
                        local[J[b]] = standIk[J[b]];
                    return;
                }
                Locals fkLoc(rig.names.size());
                fkRollLeg(rig, j, leg, restAng[leg], rollDeg, tNorm, extraTuck, wTuck, fkLoc);
                if (wFkFrame >= 1.0 - 1e-6) {
                    for (int b = startBone; b <= Toe; ++b)
                        local[J[b]] = fkLoc[J[b]];
                } else {
                    for (int b = startBone; b <= Toe; ++b)
                        local[J[b]] = mix(standIk[J[b]], fkLoc[J[b]], wFkFrame);
                }
            };
            for (int leg = 0; leg < 4; ++leg) {
                const double side = sideOf(leg);
                const V3 rest = rig.rest[j.leg[leg][Tip]];
                const auto pl = act.foot(leg, "plant", t);
                const V3 ground = rest + V3{pl[0] * side, pl[1], pl[2]}
                                + V3{slide.x * act.foot(leg, "follow", t)[0], 0, 0};
                const double hold = act.foot(leg, "hold", t, 1)[0];
                c.planted[leg] = (wFkFrame <= 1e-6) && hold > .999 && ground.y < rest.y + 1e-6;
                c.wanted[leg] = V3{ground.x, (std::max)(ground.y, (std::min)(.010, rest.y)), ground.z};
                applyLeg(leg, 0.0);
            }
            f = forward(rig, local, root + slide);
            // Step 1: smoothly increase flexion of any leg touching ground (within joint limits).
            bool changed = false;
            for (int leg = 0; leg < 4; ++leg) {
                const double pen = (std::max)(0.0, limbSignedPen(rig, j, f, leg)) * wFkFrame;
                if (pen > 0.0) {
                    const double ex = smootherstep(pen / (0.35 * legLen[leg]));
                    applyLeg(leg, ex);
                    changed = true;
                }
            }
            if (changed)
                f = forward(rig, local, root + slide);
            // Step 2: if flexion alone is not enough, lift the body smoothly (softplus floor).
            double signedLift = limbSignedPen(rig, j, f, 0);
            for (int leg = 1; leg < 4; ++leg)
                signedLift = (std::max)(signedLift, limbSignedPen(rig, j, f, leg));
            const double epsLift = 0.045 * minLegLen;
            const double softLift = 0.5 * (signedLift + std::sqrt(signedLift * signedLift + epsLift * epsLift)) * wFkFrame;
            const double lift = (std::max)((std::max)(0.0, signedLift), softLift);
            if (lift > 0.0) {
                root.y += lift;
                f = forward(rig, local, root + slide);
            }
        } else {
            for (int attempt = 0; attempt < 6; ++attempt) { // A leg folded to its limit props the body up.
                double holdW[4] = {};
                for (int leg = 0; leg < 4; ++leg) {
                    const double side = sideOf(leg);
                    const int trunk = isFront(leg) ? j.chest : j.pelvis;
                    const V3 rest = rig.rest[j.leg[leg][Tip]];
                    auto vector = [&](const char *name) {
                        const auto v = act.foot(leg, name, t);
                        return V3{v[0] * side, v[1], v[2]};
                    };
                    const double hold = act.foot(leg, "hold", t, 1)[0];
                    const double sHold = smoothstep(hold);
                    const V3 ground = rest + vector("plant") + V3{slide.x * act.foot(leg, "follow", t)[0], 0, 0};
                    const V3 air = f.position[trunk] + f.rotation[trunk] * (rest + vector("carry") - rig.rest[trunk]);
                    const FootFrame foot{
                        mix(f.rotation[trunk], turn(kY, act.foot(leg, "toe", t)[0] * side), hold), hold};
                    V3 tip = air * (1 - hold) + ground * hold;
                    tip.y = (std::max)(tip.y, (std::min)(.010, rest.y)); // A small paw rests lower than a centimetre.
                    const double lean = act.foot(leg, "lean", t, -8)[0];
                    const double heel = act.foot(leg, "heel", t)[0];
                    const M3 footRotation = foot.rotation * pitch(heel);
                    const V3 restMeta = rig.rest[j.leg[leg][Wrist]] - rig.rest[j.leg[leg][Toe]];
                    const double restLean = degrees(std::atan2(restMeta.z, restMeta.y));
                    const M3 wristRotation = foot.rotation * pitch(lean - restLean);
                    for (const auto& contact : rig.limb) {
                        if (contact.joint == j.leg[leg][Tip] || contact.joint == j.leg[leg][Toe]) {
                            const V3 pad = rig.rest[contact.joint] - rest + contact.offset;
                            tip.y = (std::max)(tip.y, contact.radius - (footRotation * pad).y);
                        } else if (contact.joint == j.leg[leg][Wrist]) {
                            const V3 ballOff = footRotation * (rig.rest[j.leg[leg][Toe]] - rest);
                            const V3 wristOff = wristRotation * (restMeta + contact.offset);
                            tip.y = (std::max)(tip.y, contact.radius - (ballOff.y + wristOff.y));
                        }
                    }
                    solveLeg(rig, j, leg, f, tip - rest, lean, heel, local, &foot);
                    const bool onGround = ground.y < rest.y + 1e-6;
                    c.planted[leg] = hold > .999 && onGround;
                    c.wanted[leg] = tip;
                    holdW[leg] = inFlight ? 0.0 : (onGround ? sHold : 0.0);
                }
                f = forward(rig, local, root + slide);
                double lift = 0;
                for (int leg = 0; leg < 4; ++leg) {
                    const double floorY = (std::min)(.010, rig.rest[j.leg[leg][Tip]].y) * (1.0 - holdW[leg])
                                          + c.wanted[leg].y * holdW[leg];
                    lift = (std::max)(lift, floorY - f.position[j.leg[leg][Tip]].y);
                }
                if (lift >= 2e-4) {
                    root.y += lift;
                    f = forward(rig, local, root + slide);
                    continue;
                }
                // H-4B: smoothly lower root within body ground clearance using smoothstep(hold).
                const double bodyLow = lowest(f, rig.body).height;
                double drop = 0.0;
                for (int leg = 0; leg < 4; ++leg) {
                    drop = (std::max)(drop, (std::max)(0.0, f.position[j.leg[leg][Tip]].y - c.wanted[leg].y) * holdW[leg]);
                }
                drop = (std::min)(drop, (std::max)(0.0, bodyLow));
                if (drop < 2e-4)
                    break;
                root.y -= drop;
                f = forward(rig, local, root + slide);
            }
        }
        drape(rig, j, f);
        frames.push_back(std::move(f));
        contacts.push_back(c);
    }
    soften(rig, j, frames);
    if (!rollFk)
        softenLegs(rig, j, act, frames);
}

json measureAction(const Rig &rig, const Joints &j, const Action &act, const std::vector<Frame> &frames,
                   const std::vector<Contacts> &contacts) {
    Limits limits;
    double slip = 0, miss = 0, deepest = 0;
    json where;
    for (size_t i = 0; i < frames.size(); ++i) {
        limits.add(rig, j, frames[i], double(i) / kActionFps);
        for (int leg = 0; leg < 4; ++leg) {
            if (!contacts[i].planted[leg])
                continue;
            const int tip = j.leg[leg][Tip];
            miss = (std::max)(miss, norm(frames[i].position[tip] - contacts[i].wanted[leg]));
            if (i > 0 && contacts[i - 1].planted[leg] &&
                norm(contacts[i].wanted[leg] - contacts[i - 1].wanted[leg]) < 1e-6)
                slip = (std::max)(slip, norm(frames[i].position[tip] - frames[i - 1].position[tip]));
        }
        for (const auto *group : {&rig.body, &rig.limb}) {
            const Touch touch = lowest(frames[i], *group);
            if (touch.height < deepest) {
                deepest = touch.height;
                where = {{"joint", rig.names[touch.joint]}, {"seconds", double(i) / kActionFps}};
            }
        }
    }
    json out = {{"slip_per_frame", slip}, {"paw_miss", miss}, {"deepest", deepest},
                {"deepest_at", where},    {"outside_limits", limits.result()}};
    if (act.flies) {
        const int first = static_cast<int>(std::ceil(act.t0 * kActionFps)) + 1;
        const int last = static_cast<int>(act.t1 * kActionFps) - 1;
        double sum = 0;
        auto height = [&](int i) { return trunkCentre(frames[i].position, j).y; };
        for (int i = first; i + 2 <= last; ++i)
            sum += height(i + 2) - 2 * height(i + 1) + height(i);
        if (last - first > 1)
            out["flight_gravity"] = -sum / (last - first - 1) * kActionFps * kActionFps;
    }
    return out;
}

bool finite(const std::vector<Frame> &frames) {
    for (const auto &f : frames)
        for (size_t i = 0; i < f.position.size(); ++i)
            if (!std::isfinite(dot(f.position[i], f.position[i])) || !std::isfinite(f.rotation[i].m[0][0]))
                return false;
    return true;
}
} // namespace

int Rig::index(const std::string &name) const {
    const auto found = std::find(names.begin(), names.end(), name);
    return found == names.end() ? -1 : static_cast<int>(found - names.begin());
}

bool readRig(const json &doc, Rig &output, std::string &error) {
    error = "invalid_rig_definition";
    try {
        if (!doc.is_object() || doc.value("format", "") != "raytrophi.rig" || (doc.value("version", 0) != 1 && doc.value("version", 0) != 2))
            return false;
        if (doc.value("plan", std::string()) == "bird") {
            BirdBody::Species spec;
            if (!BirdBody::parseSpecies(doc, spec, error))
                return false;
            Rig rig;
            BirdBody::names(spec, rig.names, rig.parent);
            const auto frames = BirdBody::worldFrames(spec, BirdBody::standPose(spec));
            rig.rest.reserve(frames.size());
            for (const auto &f : frames)
                rig.rest.push_back(f.o);
            rig.isBird = true;
            rig.birdSpec = doc.contains("bird") ? doc["bird"] : doc;
            output = std::move(rig);
            error.clear();
            return true;
        }
        auto point = [](const json &v) { return V3{v.at(0).get<double>(), v.at(1).get<double>(), v.at(2).get<double>()}; };
        const std::string left = "left_", right = "right_";
        auto mirrored = [&](std::string name) {
            return name.compare(0, left.size(), left) == 0 ? right + name.substr(left.size()) : name;
        };
        Rig rig;
        for (int side = 0; side < 2; ++side)
            for (const auto &row : doc.at("joints")) {
                std::string name = row.at(0).get<std::string>();
                std::string parent = row.at(1).is_null() ? "" : row.at(1).get<std::string>();
                V3 p = point(row.at(2));
                if (side == 1) {
                    if (mirrored(name) == name)
                        continue;
                    name = mirrored(name), parent = mirrored(parent), p.x = -p.x;
                }
                const int index = parent.empty() ? -1 : rig.index(parent);
                if (rig.index(name) >= 0 || (index < 0) != rig.names.empty())
                    return false;
                rig.names.push_back(name);
                rig.parent.push_back(index);
                rig.rest.push_back(p);
            }
        for (const auto &row : doc.at("limits_deg").items())
            rig.limits[row.key()] = {row.value().at(0).get<double>(), row.value().at(1).get<double>()};
        for (const char *key : {"front.shoulder", "front.elbow", "front.wrist", "front.spread",
                                "hind.stifle", "hind.hock", "hind.spread"})
            if (!rig.limits.count(key))
                return false;
        for (int group = 0; group < 2; ++group)
            for (const auto &row : doc.at(group == 0 ? "body_contacts" : "limb_contacts")) {
                const Contact c{rig.index(row.at(0).get<std::string>()), point(row.at(1)), row.at(2).get<double>()};
                if (c.joint < 0)
                    return false;
                (group == 0 ? rig.body : rig.limb).push_back(c);
            }
        Joints joints;
        if (!findJoints(rig, joints, error))
            return false;
        output = std::move(rig);
        error.clear();
        return true;
    } catch (const json::exception &) {
        return false;
    }
}

static Frame reflectFrame(const Rig& rig, const Frame& frame) {
    Frame out = frame;
    for (size_t i = 0; i < rig.names.size(); ++i) {
        std::string name = rig.names[i];
        if (name.rfind("left_", 0) == 0) {
            name = "right_" + name.substr(5);
        } else if (name.rfind("right_", 0) == 0) {
            name = "left_" + name.substr(6);
        }
        const int other = rig.index(name);
        if (other < 0) continue;
        out.position[i] = frame.position[other];
        out.position[i].x *= -1;
        auto& r = out.rotation[i];
        r = frame.rotation[other];
        for (int k = 1; k < 3; ++k) {
            r.m[0][k] *= -1;
            r.m[k][0] *= -1;
        }
    }
    return out;
}

// Half-open intervals in normalized clip time. Keep the two sides of a loop seam separate.
template<class Samples>
static json supportIntervals(const Samples& samples, bool mirror) {
    json result = json::object();
    for (int leg = 0; leg < 4; ++leg) {
        auto& ranges = result[kLegs[mirror ? (leg ^ 2) : leg]];
        ranges = json::array();
        size_t start = 0;
        bool down = false;
        const double count = static_cast<double>(samples.size());
        for (size_t i = 0; i <= samples.size(); ++i) {
            const bool next = i < samples.size() && [&] {
                if constexpr (requires { samples[i].down[leg]; }) {
                    return samples[i].down[leg];
                } else {
                    return samples[i].planted[leg];
                }
            }();
            if (next && !down) {
                start = i;
            } else if (!next && down) {
                ranges.push_back({static_cast<double>(start) / count,
                                  static_cast<double>(i) / count});
            }
            down = next;
        }
    }
    return result;
}

bool Motion::prepare(const Rig &source, const json &library, const std::string &name,
                     double gravityScale, std::string &error, double variation,
                     int seed, bool mirror, int cycles) {
    if (!std::isfinite(variation) || variation < 0 || variation > 1 ||
        seed < 0 || cycles < 1 || cycles > 64) {
        error = "invalid_rig_motion_settings";
        return false;
    }
    reflected = false;
    bird = false;
    period = variation > 0 ? cycles : 1;
    if (source.isBird) {
        rig = source;
        solved.clear();
        error = "unknown_rig_motion";
        const bool isGait = library.contains("gaits") && library["gaits"].contains(name);
        const bool isAction = library.contains("actions") && library["actions"].contains(name);
        if (!isGait && !isAction)
            return false;
        recipe = library[isGait ? "gaits" : "actions"][name];
        gait = isGait;
        bird = true;
        BirdBody::Species spec;
        if (!BirdBody::parseSpecies(rig.birdSpec, spec, error))
            return false;
        const auto restF = BirdBody::worldFrames(spec, BirdBody::standPose(spec));
        birdRestRot.resize(restF.size());
        for (size_t i = 0; i < restF.size(); ++i)
            birdRestRot[i] = restF[i].R;
        length = (std::max)(1e-4, recipe.value("seconds", 1.0));
        if (isGait) {
            travel = recipe.value("stride", 6.0) * length;
            birdKind = "fly";
            birdPower = recipe.value("power", 1.0);
            birdPitch = recipe.value("pitch", 4.0);
            birdBank = recipe.value("bank", 0.0);
            solved.reserve(kGaitFrames);
            for (int i = 0; i < kGaitFrames; ++i)
                solved.push_back(sample(length * double(i) / double(kGaitFrames)));
        } else {
            travel = 0.0;
            birdKind = recipe.value("kind", name);
            birdFrom = recipe.value("from", 0.0);
            birdTo = recipe.value("to", 1.0);
            const int nFrames = (std::max)(1, static_cast<int>(std::lround(length * kActionFps)));
            solved.reserve(static_cast<size_t>(nFrames) + 1u);
            for (int i = 0; i <= nFrames; ++i)
                solved.push_back(sample(length * double(i) / double(nFrames)));
        }
        measured = {{"motion", name}, {"seconds", length}, {"frames", solved.size()}};
        error.clear();
        return true;
    }
    Joints j;
    rig = source;
    solved.clear();
    if (!findJoints(rig, j, error))
        return false;
    error = "unknown_rig_motion";
    const bool isGait = library.contains("gaits") && library["gaits"].contains(name);
    const bool isAction = library.contains("actions") && library["actions"].contains(name);
    if (!isGait && !isAction)
        return false;
    recipe = library[isGait ? "gaits" : "actions"][name];
    gait = isGait;
    error = "invalid_rig_motion";
    const double refHip = library.contains("reference_hip_height") &&
                                  library["reference_hip_height"].is_number()
                              ? library["reference_hip_height"].get<double>()
                              : 0.645;
    const double speciesScale = refHip > 1e-6 ? rig.rest[j.pelvis].y / refHip : 1.0;
    if (std::abs(speciesScale - 1.0) >= 1e-12) {
        const double ts = std::sqrt(speciesScale);
        auto scaleNumber = [](json &obj, const char *key, double factor) {
            if (obj.contains(key) && obj[key].is_number())
                obj[key] = obj[key].get<double>() * factor;
        };
        if (gait) {
            scaleNumber(recipe, "seconds", ts);
            for (const char *k : {"stride", "lift", "drop", "bob"})
                scaleNumber(recipe, k, speciesScale);
        } else {
            scaleNumber(recipe, "seconds", ts);
            if (recipe.contains("phases") && recipe["phases"].is_array()) {
                for (auto &p : recipe["phases"])
                    if (p.is_array() && !p.empty() && p[0].is_number())
                        p[0] = p[0].get<double>() * ts;
            }
            if (recipe.contains("channels") && recipe["channels"].is_object()) {
                for (auto it = recipe["channels"].begin(); it != recipe["channels"].end(); ++it) {
                    if (!it.value().is_array())
                        continue;
                    const double ls = (it.key() == "x" || it.key() == "y" || it.key() == "z") ? speciesScale : 1.0;
                    for (auto &key : it.value()) {
                        if (key.is_array() && key.size() == 2 && key[0].is_number() &&
                            key[1].is_number()) {
                            key[0] = key[0].get<double>() * ts;
                            key[1] = key[1].get<double>() * ls;
                        }
                    }
                }
            }
            if (recipe.contains("legs") && recipe["legs"].is_object()) {
                for (auto legIt = recipe["legs"].begin(); legIt != recipe["legs"].end(); ++legIt) {
                    if (!legIt.value().is_object())
                        continue;
                    for (auto chIt = legIt.value().begin(); chIt != legIt.value().end(); ++chIt) {
                        if (!chIt.value().is_array())
                            continue;
                        const bool isVec = chIt.key() == "plant" || chIt.key() == "carry";
                        for (auto &key : chIt.value()) {
                            if (!key.is_array() || key.size() != 2 || !key[0].is_number())
                                continue;
                            key[0] = key[0].get<double>() * ts;
                            if (isVec && key[1].is_array() && key[1].size() == 3) {
                                for (int c = 0; c < 3; ++c)
                                    if (key[1][c].is_number())
                                        key[1][c] = key[1][c].get<double>() * speciesScale;
                            }
                        }
                    }
                }
            }
            if (recipe.contains("flight") && recipe["flight"].is_object()) {
                auto &fl = recipe["flight"];
                for (const char *k : {"start", "end", "crouch", "settle"})
                    scaleNumber(fl, k, ts);
                for (const char *k : {"y0", "y1", "z0", "z1"})
                    scaleNumber(fl, k, speciesScale);
            }
            if (recipe.contains("events") && recipe["events"].is_array()) {
                for (auto &ev : recipe["events"])
                    if (ev.is_object())
                        scaleNumber(ev, "time", ts);
            }
        }
    }
    if (gait) {
        recipe["variation"] = variation;
        recipe["seed"] = seed;
        recipe["cycles"] = period;
        const int samples = period * kGaitFrames;
        Gait g;
        if (!readGait(recipe, g))
            return false;
        length = g.seconds, travel = g.stride;
        std::vector<GaitPose> poses;
        for (int i = 0; i < samples; ++i)
            poses.push_back(gaitPose(rig, j, g, double(i) / kGaitFrames));
        earSwing = earSprings(rig, j, g, poses);
        Limits limits;
        double reach = 0, slip = 0, deepest = 0;
        for (int i = 0; i < samples; ++i) {
            solved.push_back(sample(length * i / kGaitFrames));
            reach = (std::max)(reach, poses[i].reach);
            limits.add(rig, j, solved.back(), length * i / kGaitFrames);
        }
        for (int i = 0; i < samples; ++i)
            for (int leg = 0; leg < 4; ++leg) {
                const int next = (i + 1) % samples, tip = j.leg[leg][Tip];
                deepest = (std::min)({deepest, solved[i].position[tip].y,
                                      solved[i].position[j.leg[leg][Toe]].y - (rig.rest[j.leg[leg][Toe]].y - rig.rest[j.leg[leg][Tip]].y)});
                if (poses[i].down[leg] && poses[next].down[leg])
                    slip = (std::max)(slip, norm(solved[next].position[tip] - solved[i].position[tip] +
                                                 V3{0, 0, travel / kGaitFrames}));
            }
        measured = {{"slip_per_frame", slip}, {"deepest", deepest}, {"max_reach", reach},
                    {"outside_limits", limits.result()}};
        measured["contacts"] = supportIntervals(poses, mirror);
    } else {
        Action act;
        if (!readAction(recipe, act))
            return false;
        act.gravity = kGravity * gravityScale;
        length = act.seconds, travel = 0;
        std::vector<Contacts> contacts;
        solveAction(rig, j, act, solved, contacts);
        measured = measureAction(rig, j, act, solved, contacts);
        measured["contacts"] = supportIntervals(contacts, mirror);
        if (recipe.contains("events")) {
            measured["events"] = recipe["events"];
        }
    }
    reflected = mirror;
    if (reflected) {
        for (auto& frame : solved) {
            frame = reflectFrame(rig, frame);
        }
    }
    if (!finite(solved)) {
        solved.clear();
        error = "rig_motion_not_finite";
        return false;
    }
    error.clear();
    return true;
}

Frame Motion::sample(double time) const {
    if (bird) {
        BirdBody::Species spec;
        std::string ignored;
        BirdBody::parseSpecies(rig.birdSpec, spec, ignored);
        BirdBody::PoseParams pose = BirdBody::standPose(spec);
        if (birdKind == "fly") {
            const double phase = std::fmod(time / (std::max)(1e-6, length), 1.0);
            pose = BirdBody::flyPose(spec, phase < 0.0 ? phase + 1.0 : phase,
                                     birdPower, birdPitch, birdBank);
        } else if (birdKind == "settle") {
            const double t = clip(time / (std::max)(1e-6, length), 0.0, 1.0);
            const double u = birdFrom + (birdTo - birdFrom) * t;
            pose = BirdBody::settlePose(spec, u, pose);
        }
        const auto wf = BirdBody::worldFrames(spec, pose);
        Frame out;
        out.position.resize(wf.size());
        out.rotation.resize(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            out.position[i] = wf[i].o;
            M3 rel;
            const M3 &r0 = birdRestRot[i];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    rel.m[r][c] = wf[i].R.m[r][0] * r0.m[c][0] +
                                  wf[i].R.m[r][1] * r0.m[c][1] +
                                  wf[i].R.m[r][2] * r0.m[c][2];
            out.rotation[i] = rel;
        }
        return out;
    }
    if (gait) {
        Joints j;
        Gait g;
        std::string ignored;
        findJoints(rig, j, ignored);
        readGait(recipe, g);
        double phase = std::fmod(time / length, double(period));
        phase = phase < 0 ? phase + period : phase;
        GaitPose pose = gaitPose(rig, j, g, phase);
        const double at = phase * kGaitFrames;
        const int samples = period * kGaitFrames;
        const int i = static_cast<int>(at + 1e-9) % samples;
        const int next = (i + 1) % samples;
        const double u = clip(at - i, 0, 1);
        auto swing = [&](int part) { return earSwing[part][i] * (1 - u) + earSwing[part][next] * u; };
        setEars(j, g, swing(0), swing(1), pose.local);
        auto frame = forward(rig, pose.local, pose.root);
        return reflected ? reflectFrame(rig, frame) : frame;
    }
    const double at = clip(time * kActionFps, 0, double(solved.size() - 1));
    const size_t i = (std::min)(static_cast<size_t>(at + 1e-9), solved.size() - 1);
    const size_t next = (std::min)(i + 1, solved.size() - 1);
    const double u = clip(at - double(i), 0, 1);
    Frame out = solved[i];
    if (u < 1e-6)
        return out;
    // Blend the joint rotations, then rebuild positions so bone lengths stay exact.
    Locals local(rig.names.size());
    for (size_t k = 0; k < local.size(); ++k) {
        const int p = rig.parent[k];
        auto relative = [&](const Frame &f) {
            return p < 0 ? f.rotation[k] : transpose(f.rotation[p]) * f.rotation[k];
        };
        local[k] = mix(relative(solved[i]), relative(solved[next]), u);
    }
    return forward(rig, local, solved[i].position[0] * (1 - u) + solved[next].position[0] * u);
}
namespace {
// Rotate a two-link chain about its existing bend plane. Preserve the authored foot
// orientation and the lengths of both segments when correcting the toe contact.
void anchorTip(Frame& f, const int* leg, V3 target) {
    const int hip = leg[Upper], knee = leg[Lower], wrist = leg[Wrist];
    const V3 upper = f.position[knee] - f.position[hip];
    const V3 lower = f.position[wrist] - f.position[knee];
    const V3 offset = target - f.position[leg[Tip]];
    if (norm(offset) < 1e-10) return;
    const V3 span = upper + lower + offset;
    const double a = norm(upper), b = norm(lower);
    if (norm(span) < 1e-8 || a < 1e-8 || b < 1e-8) return;
    const V3 axis = unit(span);
    const double d = clip(norm(span), std::abs(a - b) + 1e-9, a + b - 1e-9);
    const V3 pole = upper - axis * dot(upper, axis);
    if (norm(pole) < 1e-10) return;
    const double along = (d * d + a * a - b * b) / (2 * d);
    const V3 bent = axis * along + unit(pole) * std::sqrt((std::max)(0., a * a - along * along));
    const V3 shift = axis * d - (upper + lower);
    f.rotation[hip] = aim(unit(upper), unit(bent)) * f.rotation[hip];
    f.rotation[knee] = aim(unit(lower), unit(axis * d - bent)) * f.rotation[knee];
    f.position[knee] = f.position[hip] + bent;
    for (int k = Wrist; k <= Tip; ++k) {
        f.position[leg[k]] = f.position[leg[k]] + shift;
    }
}

struct GroundPath {
    double slope, radius;
    double height(double z) const {
        return z * std::tan(radians(slope));
    }
    V3 centre(double distance) const {
        const double angle = radius ? distance / radius : 0;
        const double z = (radius ? radius * std::sin(angle) : distance) * std::cos(radians(slope));
        return {radius * (1 - std::cos(angle)), height(z), z};
    }
    M3 basis(double distance) const {
        return pitch(-slope) * turn(kY, radius ? degrees(distance / radius) : 0);
    }
    void place(Frame& frame, const Rig& rig, const Joints& joints, double distance) const {
        if (radius) {
            for (const auto& chain : joints.leg) {
                const int tip = chain[Tip];
                const V3 p = frame.position[tip];
                // While planted, forward displacement cancels travel exactly.
                const double step = p.z - rig.rest[tip].z;
                const V3 goal = centre(step) + basis(step) * V3{p.x, p.y, rig.rest[tip].z};
                anchorTip(frame, chain, transpose(pitch(-slope)) * goal);
            }
        }
        const auto rotation = basis(distance);
        const auto origin = centre(distance);
        for (size_t i = 0; i < frame.position.size(); ++i) {
            frame.position[i] = origin + rotation * frame.position[i];
            frame.rotation[i] = rotation * frame.rotation[i];
        }
    }
};

Frame bridge(const Rig& rig, const Joints& j, const Frame& a, const Frame& b, double t) {
    const double w = t * t * (3 - 2 * t);
    Locals locals(rig.names.size());
    for (size_t i = 0; i < locals.size(); ++i) {
        const int parent = rig.parent[i];
        auto local = [&](const Frame& f) {
            return parent < 0 ? f.rotation[i] : transpose(f.rotation[parent]) * f.rotation[i];
        };
        locals[i] = mix(local(a), local(b), w);
    }
    Frame out = forward(rig, locals, a.position[0] * (1 - w) + b.position[0] * w);
    for (int leg = 0; leg < 4; ++leg) {
        const int tip = j.leg[leg][Tip];
        const auto start = a.position[tip], finish = b.position[tip];
        const bool early = (leg == 0 || leg == 3);
        const double phase = clip(2 * t - (early ? 0. : 1.), 0, 1);
        const double u = phase * phase * (3 - 2 * phase);
        V3 goal = start * (1 - u) + finish * u;
        goal.y += (std::min)(.04, norm(finish - start)) * 16 * u * u * (1 - u) * (1 - u);
        anchorTip(out, j.leg[leg], goal);
    }
    return out;
}
} // namespace

bool Motion::route(double slope, double radius, int cycles, const Motion* next, std::string& error) {
    if (!gait || !std::isfinite(slope) || std::abs(slope) > 30 || !std::isfinite(radius) ||
        (radius && std::abs(radius) < 1.) || cycles < 1 || cycles > 64) {
        error = "invalid_rig_motion_path";
        return false;
    }
    Joints j;
    if (!findJoints(rig, j, error)) return false;
    const GroundPath path{slope, radius};
    const double duration = length * cycles;
    const double distance = travel * cycles;
    const int count = static_cast<int>(std::round(duration * kActionFps));
    if (count < 1 || count > 24000) {
        error = "rig_motion_path_duration";
        return false;
    }
    std::vector<Frame> result;
    double phase = 0;
    double bridgeSlip = 0;
    // Match support patterns first, then minimise the toe travel at the join.
    if (next) {
        if (next->frames().empty() || next->rig.names != rig.names) {
            error = "rig_motion_transition_mismatch";
            return false;
        }
        const Frame destination = next->sample(0);
        double best = 1.e30;
        for (int i = 0; i < kGaitFrames; ++i) {
            const Frame pose = sample(length * i / kGaitFrames);
            double cost = 0;
            for (const auto& chain : j.leg) {
                const int tip = chain[Tip];
                const auto p = pose.position[tip], q = destination.position[tip];
                cost += norm(p - q) + ((p.y < .012) != (q.y < .012) ? 1. : 0.);
            }
            if (cost < best) {
                best = cost;
                phase = length * i / kGaitFrames;
            }
        }
    }
    double slip = 0;
    std::array<bool, 4> previous{};
    for (int k = 0; k <= count; ++k) {
        const double t = double(k) / count;
        auto frame = sample(phase + t * duration);
        std::array<bool, 4> down{};
        for (int leg = 0; leg < 4; ++leg) {
            const int source = reflected ? (leg + 2) % 4 : leg;
            const double start = recipe["touchdown"][kLegs[source]].get<double>();
            const double at = phase / length + t * cycles - start;
            down[leg] = at - std::floor(at) < recipe["duty"].get<double>();
        }
        path.place(frame, rig, j, t * distance);
        for (int leg = 0; leg < 4; ++leg) {
            if (!down[leg] || !previous[leg]) continue;
            const int tip = j.leg[leg][Tip];
            slip = (std::max)(slip, norm(frame.position[tip] - result.back().position[tip]));
        }
        previous = down;
        result.push_back(std::move(frame));
    }
    if (next) {
        auto first = next->sample(0);
        path.place(first, rig, j, distance);
        const auto last = result.back();
        constexpr int steps = kActionFps / 3;
        for (int k = 1; k < steps; ++k) {
            auto frame = bridge(rig, j, last, first, double(k) / steps);
            for (int leg = 0; leg < 4; ++leg) {
                const bool early = leg == 0 || leg == 3;
                if (early ? k <= steps / 2 : k > steps / 2) continue;
                const int tip = j.leg[leg][Tip];
                bridgeSlip = (std::max)(bridgeSlip,
                    norm(frame.position[tip] - result.back().position[tip]));
            }
            result.push_back(std::move(frame));
        }
        const int frames = (std::max)(1, static_cast<int>(std::round(next->seconds() * kActionFps)));
        for (int k = 0; k <= frames; ++k) {
            const double time = next->seconds() * k / frames;
            auto frame = next->sample(time);
            const double progress = next->loops() ? next->stride() * k / frames : 0;
            path.place(frame, rig, j, distance + progress);
            result.push_back(std::move(frame));
        }
    }
    if (!finite(result)) {
        error = "rig_motion_not_finite";
        return false;
    }
    Limits routeLimits;
    for (size_t i = 0; i < result.size(); ++i) {
        routeLimits.add(rig, j, result[i], double(i) / kActionFps);
    }
    measured["outside_limits"] = routeLimits.result();
    solved = std::move(result);
    gait = false;
    length = double(solved.size() - 1) / kActionFps;
    measured["slip_per_frame"] = slip;
    measured["transition_hold_slip"] = bridgeSlip;
    measured["phase_offset_seconds"] = phase;
    measured["route_frames"] = solved.size();
    return true;
}
} // namespace RigMotion
