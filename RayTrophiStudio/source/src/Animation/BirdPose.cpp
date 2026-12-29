#include "Animation/BirdBody.h"
#include "BirdMathInternal.h"
#include <cstdio>

namespace BirdBody {
using namespace Detail;

namespace {

constexpr double kVN[5] = {0.0, 0.26, 0.61, 0.80, 1.0};
constexpr double kRN[3] = {0.0, 3.5, 7.0};
constexpr double kCUM[8] = {0.0, 0.0045, 0.0100, 0.0165, 0.0240, 0.0325, 0.0415, 0.0505};
constexpr double kLEN[8] = {0.0125, 0.0150, 0.0180, 0.0212, 0.0245, 0.0280, 0.0315, 0.0350};
constexpr double kIdx8[8] = {0, 1, 2, 3, 4, 5, 6, 7};

V3 readV3(const nlohmann::json& a) {
    return {a.at(0).get<double>(), a.at(1).get<double>(), a.at(2).get<double>()};
}

std::vector<double> readVec(const nlohmann::json& a) {
    std::vector<double> out;
    out.reserve(a.size());
    for (const auto& v : a) out.push_back(v.get<double>());
    return out;
}

std::vector<std::array<double, 2>> readPairs(const nlohmann::json& a) {
    std::vector<std::array<double, 2>> out;
    out.reserve(a.size());
    for (const auto& r : a) out.push_back({r.at(0).get<double>(), r.at(1).get<double>()});
    return out;
}

} // namespace

namespace Detail {

double birdFrontZ(const Species& S, double k) {
    const double t = 2.0 * k - 0.75;
    return S.shoulderFolded.z + 0.026 - 0.040 * t * t;
}

V3 birdSide(const Species& S, double z, double k) {
    std::vector<double> tz, tc, tu, td, tw;
    tz.push_back(-0.300); tc.push_back(0.010); tu.push_back(0.010); td.push_back(0.010); tw.push_back(0.012);
    tz.push_back(-0.200); tc.push_back(0.009); tu.push_back(0.016); td.push_back(0.016); tw.push_back(0.026);
    for (const auto& row : S.trunk) {
        if (row[0] > -0.080) {
            tz.push_back(row[0]);
            tc.push_back(row[1]);
            tu.push_back(row[2]);
            td.push_back(row[3]);
            tw.push_back(row[4]);
        }
    }
    const double c = interp1D(z, tz.data(), tc.data(), tz.size());
    const double u = interp1D(z, tz.data(), tu.data(), tz.size());
    const double d = interp1D(z, tz.data(), td.data(), tz.size());
    const double w = interp1D(z, tz.data(), tw.data(), tz.size());

    static constexpr double kQz[5] = {-0.26, -0.12, -0.03, 0.03, 0.085};
    static constexpr double kQv[5] = {0.10, -0.30, -0.56, -0.64, -0.56};
    const double q = lerpD(0.80, interp1D(z, kQz, kQv, 5), k);
    const double e = (q > 0.0) ? u : d;
    const double y = c + q * e;
    double f = clip01((birdFrontZ(S, clip01(k)) - z) / 0.034);
    f = std::pow(std::sin(f * kPi * 0.5), 0.8);

    static constexpr double kHz[3] = {-0.20, -0.10, 0.0};
    static constexpr double kHv[3] = {0.12, 0.45, 1.0};
    const double arch = (std::max)(1.0 - std::pow(std::abs(2.0 * k - 0.96), 3.2), 0.0);
    const double h = 0.0025 + 0.0150 * std::sqrt(S.width) * f * arch * interp1D(z, kHz, kHv, 3);
    const double x = w * std::sqrt((std::max)(0.0, 1.0 - q * q));
    const V3 n = unitV({x / (w * w), q / e, 0.0}, 0.0);
    return V3{x, y, z} + n * h;
}

Frame birdLay(const Species& S, double k0, double z0, double k1, double L, double l0, double l1) {
    auto at = [&](double z, double k, V3& outN) -> V3 {
        const double eps = 0.002;
        const V3 p = birdSide(S, z, k);
        V3 n = crossV(birdSide(S, z + eps, k) - p, birdSide(S, z, k + eps) - p);
        n = unitV(n, 0.0);
        if (n.x <= 0.0) n = -n;
        outN = n;
        return p;
    };
    V3 na, nb, nm;
    V3 a = at(z0, k0, na);
    V3 b = at(z0 - L * 0.97, k1, nb);
    const V3 m = at(z0 - L * 0.5, (k0 + k1) * 0.5, nm);
    a = a + na * l0;
    b = b + nb * (l1 + 0.075 * L);
    const double sag = (std::max)(dotV(m - (a + b) * 0.5, nm), 0.0);
    const V3 z = unitV(b - a, 0.0);
    const V3 y = unitV(nm - z * dotV(nm, z), 0.0);
    return {fromCols(crossV(y, z), y, z), a + y * (sag * 0.55)};
}

Frame birdBlend(const V3& o, const M3& R, const V3& o2, const M3& R2, double t) {
    if (t <= 0.0) return {R, o};
    if (t >= 1.0) return {R2, o2};
    const V3 Z = unitV(lerpV(colM(R, 2), colM(R2, 2), t), 0.0);
    const V3 yMix = lerpV(colM(R, 1), colM(R2, 1), t);
    const V3 Y = unitV(yMix - Z * dotV(yMix, Z), 0.0);
    return {fromCols(crossV(Y, Z), Y, Z), lerpV(o, o2, t)};
}

std::array<ChainNode, 5> birdChain(const Species& S, const std::array<double, 3>& neck,
                                   double head, double pull) {
    std::array<ChainNode, 5> fr;
    fr[0] = {M3{}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    V3 o{0.0, 0.004, S.neck[0]};
    M3 R;
    for (int k = 0; k < 4; ++k) {
        const double ang = (k < 3) ? neck[static_cast<size_t>(k)] : head;
        R = mulM(R, rxM(-ang));
        const V3 rest{0.0, 0.004 + 0.006 * k / 3.0, S.neck[static_cast<size_t>(k)]};
        fr[static_cast<size_t>(k + 1)] = {R, rest, o};
        if (k < 3) {
            const V3 nextRest{0.0, 0.004 + 0.006 * (k + 1) / 3.0, S.neck[static_cast<size_t>(k + 1)]};
            o = o + mulMV(R, (nextRest - rest) * (1.0 - pull));
        }
    }
    return fr;
}

WingBuild birdWing(const Species& S, const WingPose& wp) {
    WingBuild w;
    const double f = wp.fold;
    const double roll = wp.roll;
    w.elev = wp.elev;

    M3 A = mulM(axisM({0.0, 0.0, 1.0}, wp.elev * (1.0 - roll) - 72.0 * roll),
                axisM({0.0, 1.0, 0.0}, -wp.sweep * (1.0 - roll)));
    A = mulM(axisM({0.0, 1.0, 0.0}, 7.5 * roll),
             mulM(axisM({1.0, 0.0, 0.0}, 6.0 * roll),
                  mulM(A, axisM({1.0, 0.0, 0.0}, wp.twist * (1.0 - roll)))));
    const M3 H = mulM(A, mulM(axisM({0.0, 0.0, 1.0}, wp.hand * (1.0 - roll)),
                              axisM({1.0, 0.0, 0.0}, wp.twist * 0.8 * (1.0 - roll))));
    w.A = A;
    w.H = H;

    auto dirOf = [](const M3& R, double deg) -> V3 {
        const double a = rad(deg);
        return mulMV(R, {std::cos(a), 0.0, std::sin(a)});
    };
    w.p[0] = lerpV(S.shoulder, S.shoulderFolded, roll);
    for (int k = 0; k < 4; ++k) {
        const double ang = lerpD(S.spread[static_cast<size_t>(k)],
                                 S.folded[static_cast<size_t>(k)], f);
        w.p[static_cast<size_t>(k + 1)] =
            w.p[static_cast<size_t>(k)] + dirOf(k < 2 ? A : H, ang) * S.arm[static_cast<size_t>(k)];
    }
    const V3 aY = colM(A, 1);
    w.p[3] = w.p[3] - aY * (0.0075 * roll);
    w.p[4] = w.p[4] - aY * (0.0075 * roll);

    struct RawF {
        char kind;
        int i;
        V3 o;
        M3 R;
        double a;
        double L;
        double W;
        double slot;
        double vane;
    };
    std::vector<RawF> F;
    const int nP = static_cast<int>(S.primaries.size());
    const int nS = static_cast<int>(S.secondaries.size());
    const int nT = static_cast<int>(S.tertials.size());

    for (int i = 0; i < nT; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(nT);
        const double L = S.tertials[static_cast<size_t>(nT - 1 - i)];
        const V3 o = w.p[1] + (w.p[0] - w.p[1]) * ((0.30 + 0.35 * (nT > 3 ? 1.0 : 0.0)) * (1.0 - u));
        F.push_back({'T', i, o, A, lerpD(-101.0 + 5.0 * u, -90.0, f), L, 0.040 * S.width, 0.0, 0.45});
    }
    for (int i = 0; i < nS; ++i) {
        const double u = (static_cast<double>(i) + 0.3) / static_cast<double>(nS);
        const int j = nS - 1 - i;
        const M3 R = (wp.hand == 0.0)
                         ? A
                         : mulM(A, axisM({0.0, 0.0, 1.0}, wp.hand * 0.35 * u * u * (1.0 - roll)));
        F.push_back({'S', i, lerpV(w.p[1], w.p[2], u), R, lerpD(-95.0 + 15.0 * u, -90.5, f),
                     S.secondaries[static_cast<size_t>(j)], 0.0360 * std::pow(S.width, 0.7), 0.0, 0.42});
    }
    for (int i = 0; i < nP; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(nP - 1);
        const V3 q = (u <= 0.62)
                         ? lerpV(w.p[2] - aY * (0.0075 * roll), w.p[3], (std::min)(u / 0.62, 1.0))
                         : lerpV(w.p[3], w.p[4], (u - 0.62) / 0.38);
        const double a = lerpD(-79.0 + (61.0 + wp.spreadp) * std::pow(u, 1.05), -91.0 + 1.6 * u, f);
        const double sl = (i < 9) ? S.slot * clip01((static_cast<double>(i) - 4.0) / 1.5) : 0.0;
        F.push_back({'P', i, q, H, a, S.primaries[static_cast<size_t>(i)],
                     (0.0345 - 0.0075 * u) * S.width, sl, 0.40 - 0.16 * u});
    }

    const double tot = static_cast<double>(F.size());
    w.feathers.reserve(F.size());
    for (size_t k = 0; k < F.size(); ++k) {
        const auto& rf = F[k];
        V3 z = dirOf(rf.R, rf.a);
        V3 y = colM(rf.R, 1);
        V3 x = crossV(y, z);
        const M3 r = axisM(z, 5.0 * (1.0 - f) + 1.0 * f);
        y = mulMV(r, y);
        x = mulMV(r, x);
        V3 o = rf.o + colM(rf.R, 1) * ((0.0030 - 0.0115 * static_cast<double>(k) / tot) * (0.35 + 0.65 * f));
        if (wp.lift != 0.0) {
            const V3 z2 = mulMV(axisM(x, -wp.lift * (0.4 + 0.6 * (static_cast<double>(k) / tot))), z);
            y = crossV(z2, x);
            z = z2;
        }
        M3 Rf = fromCols(x, y, z);
        if (roll > 0.0) {
            Frame tg;
            if (rf.kind != 'P') {
                const double m = static_cast<double>(rf.kind == 'T' ? rf.i : nT + rf.i) /
                                 static_cast<double>(nT + nS - 1);
                const double k0 = 0.10 + 0.74 * m;
                tg = birdLay(S, k0, birdFrontZ(S, k0) - 0.078 - 0.012 * (1.0 - m),
                             0.10 + 0.66 * m, rf.L, 0.0040 - 0.0044 * m, 0.0066 - 0.0060 * m);
            } else {
                const double m = static_cast<double>(rf.i) / static_cast<double>(nP - 1);
                const double k0 = 0.62 + 0.34 * m;
                tg = birdLay(S, k0, birdFrontZ(S, 0.8) - 0.086 - 0.010 * m,
                             0.42 + 0.40 * m, rf.L, -0.0010 - 0.0022 * m, 0.0004 - 0.0026 * m);
            }
            const Frame bl = birdBlend(o, Rf, tg.o, tg.R, roll * roll * (3.0 - 2.0 * roll));
            o = bl.o;
            Rf = bl.R;
        }
        w.feathers.push_back({rf.kind, rf.i, o, Rf, rf.L, rf.W, rf.slot, rf.vane});
    }
    return w;
}

Frame birdCovert(const Species& S, const WingBuild& w, double f, double r, double v, double& outT) {
    auto lead = [&](double t) -> V3 {
        if (t < 0.62) {
            return lerpV(w.p[0], w.p[2], t / 0.62) +
                   colM(w.A, 2) * (0.012 * std::sin(kPi * t / 0.62) * (1.0 - 1.2 * f));
        }
        return lerpV(w.p[2], w.p[4], (t - 0.62) / 0.38);
    };
    auto arm = [&](double t) -> V3 {
        if (t < 0.28) return lerpV(w.p[0], w.p[1], t / 0.28);
        if (t < 0.62) return lerpV(w.p[1], w.p[2], (t - 0.28) / 0.34);
        return lerpV(w.p[2], w.p[4], (t - 0.62) / 0.38);
    };
    const double t = (std::min)(v * 0.96 + 0.03, 0.99);
    outT = t;
    const M3& R = (t < 0.62) ? w.A : w.H;
    const V3 rY = colM(R, 1);
    const V3 rZ = colM(R, 2);
    const V3 o = lerpV(lead(t), arm(t) - rZ * 0.008, 0.135 * r) +
                 rZ * (0.0065 * (std::max)(1.0 - r / 2.0, 0.0) * (1.0 - 0.4 * t));
    const double a = rad(lerpD(-96.0 + 60.0 * (std::max)(t - 0.62, 0.0) / 0.38, -91.0, f));
    V3 z = mulMV(R, {std::cos(a), 0.0, std::sin(a)});
    const V3 x = crossV(rY, z);
    z = mulMV(axisM(x, 4.0), z);
    const V3 y = crossV(z, x);
    static constexpr double kRx[4] = {0.0, 1.0, 2.0, 7.0};
    static constexpr double kRf[4] = {0.35, 0.95, 1.20, 1.25};
    const V3 outO = o + rY * (0.0085 * (1.0 - 0.62 * t) * interp1D(r, kRx, kRf, 4) + 0.0016);
    return {fromCols(x, y, z), outO};
}

Frame birdShield(const Species& S, double r, double v, double L, double odd, double dk) {
    const double k = 0.01 + 0.98 * v;
    return birdLay(S, k, birdFrontZ(S, k) - interp1D(r, kIdx8, kCUM, 8) * (1.12 - 0.25 * k),
                   k + (0.45 - k) * 0.07 + dk, L, 0.0050 + 0.0003 * odd, 0.0074);
}

V3 birdGape(const Species& S, double t) {
    std::vector<double> tz, tc, tu, td, tw;
    tz.reserve(S.trunk.size());
    for (const auto& row : S.trunk) {
        tz.push_back(row[0]); tc.push_back(row[1]); tu.push_back(row[2]);
        td.push_back(row[3]); tw.push_back(row[4]);
    }
    const double z = S.bill.z + 0.0030 - 0.0330 * t;
    const double y = S.bill.y + 0.0004 + 0.0052 * std::pow(t, 1.4);
    const double c = interp1D(z, tz.data(), tc.data(), tz.size());
    const double u = interp1D(z, tz.data(), tu.data(), tz.size());
    const double d = interp1D(z, tz.data(), td.data(), tz.size());
    const double w = interp1D(z, tz.data(), tw.data(), tz.size());
    const double e = (y > c) ? u : d;
    const double radTerm = (std::max)(1.0 - ((y - c) / e) * ((y - c) / e), 0.05);
    return {(std::max)(w * std::sqrt(radTerm), 0.0088) + 0.0002, y, z};
}

} // namespace Detail

bool parseSpecies(const nlohmann::json& doc, Species& out, std::string& error) {
    try {
        const auto& b = doc.contains("bird") && doc["bird"].is_object() ? doc["bird"] : doc;
        Species s;
        for (const auto& r : b.at("trunk")) {
            s.trunk.push_back({r.at(0).get<double>(), r.at(1).get<double>(), r.at(2).get<double>(),
                               r.at(3).get<double>(), r.at(4).get<double>()});
        }
        const auto nk = readVec(b.at("neck"));
        for (size_t i = 0; i < 4; ++i) s.neck[i] = nk.at(i);
        s.headY = b.value("head_y", 0.010);

        const auto& bl = b.at("bill");
        s.bill.z = bl.at("z").get<double>();
        s.bill.y = bl.at("y").get<double>();
        s.bill.size = bl.at("size").get<double>();
        s.bill.top = readPairs(bl.at("top"));
        s.bill.cut = readPairs(bl.at("cut"));
        s.bill.under = readPairs(bl.at("under"));
        s.bill.w = readVec(bl.at("w"));
        s.bill.uw = readVec(bl.at("uw"));

        s.eyePos = readV3(b.at("eye").at(0));
        s.eyeRadius = b.at("eye").at(1).get<double>();
        if (b.contains("eye_aim") && b.at("eye_aim").is_array() && b.at("eye_aim").size() == 3) {
            s.eyeAim = readV3(b.at("eye_aim"));
        }
        s.facialDisc = b.value("facial_disc", 0.0);
        s.gonysSpot = b.value("gonys_spot", 0.0);
        s.neckRing = b.value("neck_ring", 0.0);
        s.wingtipBlack = b.value("wingtip_black", 0);
        s.shoulder = readV3(b.at("shoulder"));
        s.shoulderFolded = readV3(b.at("shoulder_folded"));
        for (size_t i = 0; i < 4; ++i) {
            s.arm[i] = b.at("arm").at(i).get<double>();
            s.spread[i] = b.at("spread").at(i).get<double>();
            s.folded[i] = b.at("folded").at(i).get<double>();
        }
        s.primaries = readVec(b.at("primaries"));
        s.secondaries = readVec(b.at("secondaries"));
        s.tertials = readVec(b.at("tertials"));
        s.tail = readVec(b.at("tail"));
        s.tailRoot = readV3(b.at("tail_root"));

        const auto& lg = b.at("leg");
        s.leg.hip = readV3(lg.at("hip"));
        s.leg.femur = lg.at("femur").get<double>();
        s.leg.tibia = lg.at("tibia").get<double>();
        s.leg.tarsus = lg.at("tarsus").get<double>();
        s.leg.toes = readVec(lg.at("toes"));
        s.leg.thick = lg.at("thick").get<double>();
        s.leg.claw = lg.at("claw").get<double>();
        s.leg.thigh = lg.at("thigh").get<double>();
        s.leg.splay = lg.at("splay").get<double>();
        s.leg.boot = lg.at("boot").get<double>();
        s.leg.sole = lg.at("sole").get<double>();
        s.leg.toe = lg.at("toe").get<double>();
        s.leg.talon = lg.at("talon").get<double>();
        s.leg.web = lg.value("web", 0.0);
        s.leg.spread = readVec(lg.at("spread"));

        s.width = b.at("width").get<double>();
        s.slot = b.at("slot").get<double>();
        s.cere = b.at("cere").get<double>();
        s.feathersTo = b.at("feathers_to").get<double>();
        s.brow = b.at("brow").get<double>();
        s.tailWidth = b.at("tail_width").get<double>();
        s.scale = b.at("scale").get<double>();

        const auto& st = b.at("stand");
        s.standPitch = st.at("pitch").get<double>();
        for (size_t i = 0; i < 3; ++i) s.standNeck[i] = st.at("neck").at(i).get<double>();
        s.standHead = st.at("head").get<double>();
        const auto& sl = st.at("legs");
        s.standLegs = {sl.at("hip").get<double>(), sl.at("knee").get<double>(),
                       sl.at("ankle").get<double>(), sl.value("foot", 0.0), sl.value("curl", 0.0)};

        const auto& fl = b.at("fly");
        s.flyAmp = fl.at("amp").get<double>();
        s.flyFan = fl.at("fan").get<double>();
        s.flyGlideFan = fl.at("glide_fan").get<double>();
        s.flyDihedral = fl.at("dihedral").get<double>();
        s.flyTips = fl.at("tips").get<double>();

        const auto& col = b.at("color");
        s.colorLine = col.value("line", 0.0);
        if (col.contains("back")) s.colorBack = readV3(col.at("back"));
        if (col.contains("belly")) s.colorBelly = readV3(col.at("belly"));
        if (col.contains("head")) s.colorHead = readV3(col.at("head"));
        if (col.contains("covert")) s.colorCovert = readV3(col.at("covert"));
        if (col.contains("flight")) s.colorFlight = readV3(col.at("flight"));
        if (col.contains("leg")) s.colorLeg = readV3(col.at("leg"));
        if (col.contains("bill")) s.colorBill = readV3(col.at("bill"));
        if (col.contains("iris")) s.colorIris = readV3(col.at("iris"));
        if (col.contains("mark")) s.colorMark = readV3(col.at("mark"));

        if (b.contains("head_rect")) {
            const auto& hr = b.at("head_rect");
            s.z0 = hr.at("z0").get<double>();
            s.z1 = hr.at("z1").get<double>();
            s.y0 = hr.at("y0").get<double>();
            s.y1 = hr.at("y1").get<double>();
        }
        // The builder and the bone list index these tables directly.
        const char* bad = nullptr;
        if (s.trunk.size() < 4) bad = "trunk";
        for (size_t i = 1; i < s.trunk.size(); ++i)
            if (s.trunk[i][0] == s.trunk[i - 1][0]) bad = "trunk";
        if (s.bill.top.size() < 2 || s.bill.cut.size() != s.bill.top.size() || s.bill.w.size() != s.bill.top.size() ||
            s.bill.under.size() < 2 || s.bill.uw.size() != s.bill.under.size())
            bad = "bill";
        if (s.primaries.size() < 2 || s.primaries.size() > 16) bad = "primaries";
        if (s.secondaries.empty() || s.secondaries.size() > 32) bad = "secondaries";
        if (s.tertials.empty() || s.tertials.size() > 16) bad = "tertials";
        if (s.tail.size() != 6) bad = "tail";
        if (s.leg.toes.size() != 4 || s.leg.spread.size() != 4) bad = "leg";
        if (!(s.scale > 0.0) || !(s.width > 0.0) || !(s.eyeRadius > 0.0)) bad = "size";
        if (bad) {
            error = std::string("invalid_bird_species: ") + bad;
            return false;
        }
        out = std::move(s);
        error.clear();
        return true;
    } catch (const std::exception& e) {
        error = std::string("invalid_bird_species: ") + e.what();
        return false;
    }
}

void names(const Species& spec, std::vector<std::string>& outNames, std::vector<int>& outParents) {
    outNames = {"root", "body", "neck.1", "neck.2", "neck.3", "head", "jaw"};
    outParents = {-1, 0, 1, 2, 3, 4, 5};
    const int nf = static_cast<int>(spec.primaries.size() + spec.secondaries.size() + spec.tertials.size());
    const int nT = static_cast<int>(spec.tertials.size());
    const int nS = static_cast<int>(spec.secondaries.size());

    auto findIdx = [&](const std::string& p) -> int {
        for (size_t i = 0; i < outNames.size(); ++i) {
            if (outNames[i] == p) return static_cast<int>(i);
        }
        return -1;
    };
    auto add = [&](const std::string& x, const std::string& p) {
        outNames.push_back(x);
        outParents.push_back(findIdx(p));
    };

    const char* armNames[4] = {"arm", "forearm", "hand", "finger"};
    const char* legNames[3] = {"thigh", "shin", "tarsus"};
    const char* covParents[5] = {"arm", "forearm", "hand", "finger", "finger"};
    char buf[64];

    for (const char* d : {"left_", "right_"}) {
        add(std::string(d) + "lid.upper", "head");
        add(std::string(d) + "lid.lower", "head");
        for (int i = 0; i < 4; ++i) {
            add(std::string(d) + "wing." + armNames[i],
                i == 0 ? "body" : (std::string(d) + "wing." + armNames[i - 1]));
        }
        add(std::string(d) + "scapular", "body");
        for (int i = 0; i < nf; ++i) {
            std::snprintf(buf, sizeof(buf), "%sfeather.%02d", d, i);
            const char* wp = (i < nT) ? "wing.arm" : (i < nT + nS ? "wing.forearm" : "wing.hand");
            add(buf, std::string(d) + wp);
        }
        for (int i = 0; i < 15; ++i) {
            std::snprintf(buf, sizeof(buf), "%scovert.%02d", d, i);
            add(buf, std::string(d) + "wing." + covParents[i % 5]);
        }
        for (int i = 0; i < 6; ++i) {
            std::snprintf(buf, sizeof(buf), "%stail.%d", d, i);
            add(buf, "body");
        }
        for (int i = 0; i < 3; ++i) {
            add(std::string(d) + "leg." + legNames[i],
                i == 0 ? "body" : (std::string(d) + "leg." + legNames[i - 1]));
        }
        for (int i = 0; i < 4; ++i) {
            std::snprintf(buf, sizeof(buf), "%stoe.%d.1", d, i);
            add(buf, std::string(d) + "leg.tarsus");
            std::snprintf(buf, sizeof(buf), "%stoe.%d.2", d, i);
            add(buf, std::string(d) + "toe." + std::to_string(i) + ".1");
        }
    }
}

namespace {
std::vector<Frame> legFrames(const Species& S, const LegPose& q, double sd, const M3& B,
                             V3* outFt = nullptr) {
    const auto& G = S.leg;
    auto dirn = [&](double a) -> V3 {
        const double ar = rad(a);
        return mulMV(B, {0.0, -std::cos(ar), std::sin(ar)});
    };
    const V3 sp{G.splay * sd, 0.0, 0.0};
    const V3 side = mulMV(B, {1.0, 0.0, 0.0});
    const V3 h{G.hip.x * sd, G.hip.y, G.hip.z};
    const V3 kn = h + dirn(q.hip) * G.femur + V3{0.002 * sd, 0.0, 0.0};
    const V3 an = kn + dirn(q.knee) * G.tibia + sp * 0.65;
    const V3 ft = an + dirn(q.ankle) * G.tarsus + sp * 0.35;
    if (outFt) *outFt = ft;

    std::vector<Frame> out;
    out.reserve(11);
    const V3 pts[4] = {h, kn, an, ft};
    for (int i = 0; i < 3; ++i) {
        const V3 seg = pts[i + 1] - pts[i];
        out.push_back({basisM(crossV(unitV(seg), side), seg), pts[i]});
    }
    const double so = G.sole;
    const double tr = G.toe;
    const double pl = q.foot;
    const double cu = q.curl;
    for (size_t ti = 0; ti < G.toes.size(); ++ti) {
        const double az = rad(G.spread[ti] * sd);
        M3 Y;
        Y.m[0][0] = std::cos(az);  Y.m[0][1] = 0.0; Y.m[0][2] = std::sin(az);
        Y.m[1][0] = 0.0;           Y.m[1][1] = 1.0; Y.m[1][2] = 0.0;
        Y.m[2][0] = -std::sin(az); Y.m[2][1] = 0.0; Y.m[2][2] = std::cos(az);
        const double L = G.toes[ti];
        const double h2z = 0.40 * L;
        const double h2y = tr * 1.18 - so;
        const M3 R1 = mulM(B, mulM(Y, rxM(-(pl - cu * 0.9))));
        const M3 R2 = mulM(B, mulM(Y, rxM(-(pl - cu * 2.4))));
        const V3 m = ft + mulMV(R1, {0.0, h2y, h2z});
        out.push_back({R1, ft});
        out.push_back({R2, m});
    }
    return out;
}
} // namespace

std::vector<Frame> bodyFrames(const Species& S, const PoseParams& q) {
    const auto fr = birdChain(S, q.neck, q.head, q.pull);
    const M3& R = q.R;
    const M3 B = transposeM(R);
    std::vector<Frame> out;
    out.push_back({B, -mulMV(B, q.at) * (1.0 / S.scale)});
    out.push_back({M3{}, {0.0, 0.0, 0.0}});
    for (size_t k = 1; k < 5; ++k) {
        out.push_back({fr[k].R, fr[k].o});
    }
    const M3 turn = axisM({0.0, 1.0, 0.0}, q.yaw);
    const M3 Rh = mulM(fr[4].R, turn);
    const V3 rh = fr[4].rest;
    const V3 oh = fr[4].o;
    out.back() = {Rh, oh};

    auto hd = [&](const V3& x) -> V3 { return mulMV(Rh, x - rh) + oh; };
    out.push_back({mulM(Rh, rxM(q.gape)), hd({0.0, S.bill.y, S.bill.z - 0.012})});

    const M3 T = rxM(-q.tail);
    const double wk = std::sqrt(S.width);
    for (int sideIdx = 0; sideIdx < 2; ++sideIdx) {
        const double sd = sideIdx == 0 ? 1.0 : -1.0;
        auto mirF = [&](const Frame& f) -> Frame {
            M3 mR = f.R;
            for (int c = 0; c < 3; ++c) mR.m[0][c] = -mR.m[0][c];
            for (int r = 0; r < 3; ++r) mR.m[r][0] = -mR.m[r][0];
            return {mR, {f.o.x * sd, f.o.y, f.o.z}};
        };
        const V3 ax = unitV({0.36 * sd, 0.0, -0.93 * sd});
        const V3 eyeSd{S.eyePos.x * sd, S.eyePos.y, S.eyePos.z};
        out.push_back({mulM(Rh, axisM(ax, -52.0 * q.blink * sd)), hd(eyeSd)});
        out.push_back({mulM(Rh, axisM(ax, 30.0 * q.blink * sd)), hd(eyeSd)});

        const WingPose& wp = (sd < 0.0 && q.hasRightWing) ? q.wingRight : q.wing;
        const WingBuild w = birdWing(S, wp);
        const double tb = sm(wp.roll);

        for (int i = 0; i < 4; ++i) {
            const M3& Q = (i < 2) ? w.A : w.H;
            const Frame wf{basisM(colM(Q, 1), w.p[static_cast<size_t>(i + 1)] - w.p[static_cast<size_t>(i)]),
                           w.p[static_cast<size_t>(i)] - colM(w.A, 1) * (0.0065 * tb)};
            out.push_back(sd > 0.0 ? wf : mirF(wf));
        }
        const Frame scap{axisM({0.0, 0.0, 1.0}, lerpD(w.elev * 0.8, -72.0, tb)), S.shoulder};
        out.push_back(sd > 0.0 ? scap : mirF(scap));

        for (const auto& wf : w.feathers) {
            const Frame ff{wf.R, wf.o};
            out.push_back(sd > 0.0 ? ff : mirF(ff));
        }
        for (double r : kRN) {
            for (double v : kVN) {
                double dummyT = 0.0;
                const Frame cf = birdCovert(S, w, wp.fold, r, v, dummyT);
                const double L = interp1D(r, kIdx8, kLEN, 8) * wk;
                const Frame sf = birdShield(S, r, v, L);
                const Frame bf = birdBlend(cf.o, cf.R, sf.o, sf.R, tb);
                out.push_back(sd > 0.0 ? bf : mirF(bf));
            }
        }
        for (int i = 0; i < 6; ++i) {
            const double a = rad(180.0 - (1.0 + i * (1.1 + 9.0 * q.fan)));
            const V3 z = mulMV(T, {std::sin(a), 0.0, std::cos(a)});
            const V3 y = mulMV(axisM(z, -4.0), colM(T, 1));
            const Frame tf{fromCols(crossV(y, z), y, z),
                           S.tailRoot + V3{0.0022 * (i + 0.5), -0.0009 * i, 0.0}};
            out.push_back(sd > 0.0 ? tf : mirF(tf));
        }
        const auto lf = legFrames(S, q.leg[static_cast<size_t>(sideIdx)], sd, B);
        for (const auto& f : lf) out.push_back(f);
    }
    return out;
}

std::vector<Frame> worldFrames(const Species& S, const PoseParams& q) {
    const auto bf = bodyFrames(S, q);
    std::vector<Frame> out;
    out.reserve(bf.size());
    for (const auto& f : bf) {
        out.push_back({mulM(q.R, f.R), mulMV(q.R, f.o) * S.scale + q.at});
    }
    return out;
}

PoseParams standPose(const Species& S) {
    PoseParams p;
    p.R = rxM(-S.standPitch);
    p.neck = S.standNeck;
    p.head = S.standHead;
    p.pull = 0.22;
    p.wing.fold = 1.0;
    p.wing.roll = 1.0;
    p.leg = {S.standLegs, S.standLegs};
    p.tail = -3.0;
    p.fan = 0.0;
    V3 ft;
    legFrames(S, p.leg[0], 1.0, transposeM(p.R), &ft);
    p.at = {0.0, (S.leg.sole - mulMV(p.R, ft).y) * S.scale, 0.0};
    return p;
}

PoseParams flyPose(const Species& S, double phase, double power, double pitch, double bank) {
    double ph = std::fmod(phase, 1.0);
    if (ph < 0.0) ph += 1.0;
    const double w = 2.0 * kPi * ph;
    const double amp = S.flyAmp * power;
    const double up = std::pow(std::sin(kPi * clip01((ph - 0.46) / 0.50)), 1.6);
    const double dn = (ph < 0.5) ? std::sin(kPi * clip01((ph + 0.02) / 0.50)) : 0.0;

    WingPose g;
    g.fold = 0.05;
    g.elev = S.flyDihedral;
    g.hand = -3.0 + S.flyTips * 0.8;
    g.lift = S.flyTips;
    g.spreadp = S.flyTips * 0.6;

    WingPose f;
    f.fold = 0.50 * up * (0.6 + 0.4 * amp) + 0.03;
    f.elev = 12.0 + 40.0 * std::cos(w - 0.10) * amp;
    f.sweep = (-6.0 - 13.0 * std::cos(w)) * amp;
    f.twist = (9.0 * dn - 14.0 * up) * amp;
    f.hand = (15.0 * dn - 44.0 * up) * amp;
    f.lift = (9.0 * dn - 6.0 * up) * amp;
    f.spreadp = 5.0 * dn;

    PoseParams p;
    p.R = mulM(axisM({0.0, 0.0, 1.0}, bank), rxM(-pitch));
    const double bob = 0.010 * std::cos(w + kPi * 0.15) * amp;
    p.at = {0.0, 0.5 - bob, 0.0};
    p.neck = {-2.0, 0.0, 0.0};
    p.head = 2.0 - pitch;
    p.wing.fold = lerpD(g.fold, f.fold, power);
    p.wing.elev = lerpD(g.elev, f.elev, power);
    p.wing.sweep = lerpD(g.sweep, f.sweep, power);
    p.wing.twist = lerpD(g.twist, f.twist, power);
    p.wing.hand = lerpD(g.hand, f.hand, power);
    p.wing.lift = lerpD(g.lift, f.lift, power);
    p.wing.spreadp = lerpD(g.spreadp, f.spreadp, power);
    p.leg = {LegPose{88.0, -97.0, -97.0, -172.0, -25.0},
             LegPose{88.0, -97.0, -97.0, -172.0, -25.0}};
    p.tail = 2.0 + 3.0 * std::sin(w) * power;
    p.fan = lerpD(S.flyGlideFan, S.flyFan, power);
    return p;
}

PoseParams settlePose(const Species& S, double u, const PoseParams& base) {
    (void)S;
    PoseParams p = base;
    p.wing.fold = sm(u / 0.75);
    p.wing.roll = sm((u - 0.22) / 0.78);
    p.wing.elev = 34.0 * (1.0 - sm(u / 0.8));
    p.wing.hand = -10.0 * std::sin(kPi * clip01(u));
    p.fan = 0.5 * (1.0 - sm(u));
    return p;
}

} // namespace BirdBody
