#include "Terrain/GroundTrackField.h"
#include "Terrain/GroundTrackService.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

int main() {
    Terrain::GroundTrackField dry(Terrain::soilDry());
    Terrain::GroundTrackField damp(Terrain::soilDamp());
    Terrain::GroundTrackField mud(Terrain::soilWetMud());
    Terrain::GroundTrackField rock(Terrain::soilRock());
    Terrain::GroundTrackField snow(Terrain::soilSnow());

    // 1. Calibration check at ~65 kPa (4.5 kN wheel, b = 0.28 m).
    const float p = 65000.0f;
    const float zDry = dry.bekkerSinkage(p, 0.28f);
    const float zDamp = damp.bekkerSinkage(p, 0.28f);
    const float zSnow = snow.bekkerSinkage(p, 0.28f);
    const float zMud = mud.bekkerSinkage(p, 0.28f);
    const float zRock = rock.bekkerSinkage(p, 0.28f);
    assert(zDry >= 0.005f && zDry <= 0.015f);   // 0.5 - 1.5 cm
    assert(zDamp >= 0.030f && zDamp <= 0.060f); // 3.0 - 6.0 cm
    assert(zSnow > zDamp && zSnow < zMud);
    assert(zMud >= 0.120f && zMud <= 0.250f);   // 12.0 - 25.0 cm
    assert(zRock == 0.0f);

    // 2. Explicit soil names & validation.
    Terrain::SoilParams resolved;
    assert(Terrain::isValidSoilName("auto"));
    assert(Terrain::isValidSoilName("dry_soil"));
    assert(Terrain::isValidSoilName("damp_soil"));
    assert(Terrain::isValidSoilName("wet_mud"));
    assert(Terrain::isValidSoilName("rock"));
    assert(Terrain::isValidSoilName("snow"));
    assert(!Terrain::isValidSoilName("lava"));
    assert(Terrain::soilFromName("snow", resolved) && std::string(resolved.name) == "snow");
    assert(!Terrain::soilFromName("auto", resolved));

    // 3. Terrain layer name heuristic resolution & unknown reporting.
    assert(Terrain::soilFromLayerName("forest_floor", resolved) && std::string(resolved.name) == "damp_soil");
    assert(Terrain::soilFromLayerName("dirt_road", resolved) && std::string(resolved.name) == "dry_soil");
    assert(Terrain::soilFromLayerName("wet_mud", resolved) && std::string(resolved.name) == "wet_mud");
    assert(Terrain::soilFromLayerName("granite_rock", resolved) && std::string(resolved.name) == "rock");
    assert(Terrain::soilFromLayerName("alpine_snow", resolved) && std::string(resolved.name) == "snow");
    assert(!Terrain::soilFromLayerName("mystery_layer", resolved));

    // 4. Physical sinkage cap: never exceeds 0.5 * radiusM even under extreme load & high slip.
    Terrain::WheelContact extreme;
    extreme.worldX = 2.0f;
    extreme.worldZ = 2.0f;
    extreme.loadN = 25000.0f;
    extreme.widthM = 0.28f;
    extreme.radiusM = 0.40f;
    extreme.slipRatio = 1.0f;
    extreme.dt = 0.05f;
    for (int i = 0; i < 60; ++i) {
        const auto fb = mud.stampWheel(extreme);
        assert(fb.sinkageM <= extreme.radiusM * 0.5f + 1e-5f);
    }
    assert(mud.sample(2.0f, 2.0f).sinkage <= extreme.radiusM * 0.5f + 1e-5f);

    // 5. Multi-pass: second pass deepens with diminishing increment and converges.
    Terrain::WheelContact w;
    w.worldX = 0.0f;
    w.worldZ = 0.0f;
    w.loadN = 4500.0f;
    w.widthM = 0.28f;
    w.radiusM = 0.40f;
    w.slipRatio = 0.15f;
    w.dt = 0.05f;
    mud.stampWheel(w);
    const float pass1 = mud.sample(0.0f, 0.0f).sinkage;
    mud.stampWheel(w);
    const float pass2 = mud.sample(0.0f, 0.0f).sinkage;
    assert(pass2 > pass1);
    assert((pass2 - pass1) < pass1);
    for (int i = 0; i < 40; ++i) mud.stampWheel(w);
    const float converged = mud.sample(0.0f, 0.0f).sinkage;
    assert(converged <= 0.20f + 1e-5f);

    // 6. Continuity across a two-layer boundary (dry_soil <-> wet_mud, dry_soil <-> rock).
    {
        Terrain::GroundTrackField blendField;
        float prevTraction = 0.0f;
        for (int step = 0; step <= 20; ++step) {
            const float t = static_cast<float>(step) / 20.0f;
            const auto blended = Terrain::blendSoil(Terrain::soilDry(), Terrain::soilWetMud(), t);
            const auto fb = blendField.stampWheel(w, blended);
            if (step > 0) {
                assert(fb.tractionN <= prevTraction + 1e-2f); // monotonic decrease toward mud
                const float jump = std::fabs(fb.tractionN - prevTraction) /
                                   std::max(1.0f, prevTraction);
                assert(jump < 0.15f); // smooth boundary transition
            }
            prevTraction = fb.tractionN;
            blendField.clear();
        }
        // dry_soil <-> rock must not spike or NaN.
        const auto midRock = Terrain::blendSoil(Terrain::soilDry(), Terrain::soilRock(), 0.5f);
        const auto midFb = blendField.stampWheel(w, midRock);
        assert(std::isfinite(midFb.tractionN) && std::isfinite(midFb.sinkageM));
    }

    // 7. 60 Hz vs 120 Hz consistency (< 5%).
    Terrain::GroundTrackField f60(Terrain::soilWetMud());
    Terrain::GroundTrackField f120(Terrain::soilWetMud());
    Terrain::WheelContact w60 = w, w120 = w;
    w60.dt = 1.0f / 60.0f;
    w120.dt = 1.0f / 120.0f;
    for (int i = 0; i < 6; ++i) f60.stampWheel(w60);
    for (int i = 0; i < 12; ++i) f120.stampWheel(w120);
    const float s60 = f60.sample(0.0f, 0.0f).sinkage;
    const float s120 = f120.sample(0.0f, 0.0f).sinkage;
    const float diffPct = std::fabs(s60 - s120) / std::max(1e-5f, s60) * 100.0f;
    assert(diffPct < 5.0f);

    // 8. D3-E peak net traction coeff table (1.5t 4x4 => 3679 N/wheel, b=0.28m, R=0.40m).
    const float w15t = 1500.0f * 9.81f * 0.25f; // 3678.75 N
    const float slips[] = {0.05f, 0.10f, 0.20f, 0.50f, 1.00f};
    struct SoilTarget {
        Terrain::SoilParams soil;
        float minPeak;
        float maxPeak;
    };
    const SoilTarget targets[] = {
        {Terrain::soilDry(), 0.65f, 0.80f},
        {Terrain::soilDamp(), 0.45f, 0.55f},
        {Terrain::soilWetMud(), 0.25f, 0.35f},
        {Terrain::soilRock(), 0.80f, 1.50f},
    };
    std::cout << "D3-E Traction table (slip: 0.05 / 0.10 / 0.20 / 0.50 / 1.00, 1.5t 4x4):\n";
    for (const auto& t : targets) {
        Terrain::GroundTrackField f(t.soil);
        float peakNet = 0.0f;
        float slip1Net = 0.0f;
        std::cout << "  " << t.soil.name << ":";
        for (float s : slips) {
            Terrain::WheelContact c = w;
            c.loadN = w15t;
            c.slipRatio = s;
            c.dt = 1.0f / 60.0f;
            const auto fb = f.stampWheel(c);
            const float netMu = (fb.tractionN - fb.rollingDragN) / w15t;
            if (netMu > peakNet) peakNet = netMu;
            if (s >= 0.99f) slip1Net = netMu;
            std::cout << " " << netMu;
            f.clear();
        }
        std::cout << "  [peak=" << peakNet << ", slip1/peak=" << (slip1Net / std::max(1e-4f, peakNet)) << "]\n";
        assert(peakNet >= t.minPeak && peakNet <= t.maxPeak);
        assert(slip1Net >= 0.60f * peakNet);
    }

    // 8b. 1.5t 4x4 flat damp_soil acceleration: > 8 km/h after 2 s.
    {
        Terrain::GroundTrackField f(Terrain::soilDamp());
        float vMps = 0.0f;
        const float dt = 1.0f / 60.0f;
        for (int step = 0; step < 120; ++step) {
            Terrain::WheelContact c = w;
            c.loadN = w15t;
            c.slipRatio = 0.20f;
            c.dt = dt;
            const auto fb = f.stampWheel(c);
            const float totalForce = 4.0f * (fb.peakTractionN - fb.rollingDragN);
            const float a = totalForce / 1500.0f;
            vMps += a * dt;
        }
        const float kmh = vMps * 3.6f;
        std::cout << "  flat damp_soil 2s speed: " << kmh << " km/h\n";
        assert(kmh > 8.0f);
    }

    // 8c. Damp in-place spin (2 s): sinkage stays in 4-6 cm, does not slam into cap.
    {
        Terrain::GroundTrackField f(Terrain::soilDamp());
        Terrain::WheelContact c = w;
        c.loadN = w15t;
        c.slipRatio = 1.0f;
        c.dt = 1.0f / 60.0f;
        for (int step = 0; step < 120; ++step) {
            f.stampWheel(c);
        }
        const float dampSpinSinkCm = f.sample(0.0f, 0.0f).sinkage * 100.0f;
        std::cout << "  damp_soil 2s spin sink: " << dampSpinSinkCm << " cm\n";
        assert(dampSpinSinkCm >= 3.5f && dampSpinSinkCm <= 6.0f);
    }

    // 8d. 15-degree slope: dry and damp climb (net > grade); wet mud slows/stalls vs dry.
    const float slopeRad = 15.0f * 3.14159265359f / 180.0f;
    const float wheelWeightN = w15t;
    const float gradeForceN = wheelWeightN * std::sin(slopeRad);
    const float normalForceN = wheelWeightN * std::cos(slopeRad);
    Terrain::WheelContact slopeContact = w;
    slopeContact.loadN = normalForceN;
    slopeContact.slipRatio = 0.25f;
    slopeContact.dt = 0.05f;
    Terrain::GroundTrackField drySlope(Terrain::soilDry());
    Terrain::GroundTrackField dampSlope(Terrain::soilDamp());
    Terrain::GroundTrackField mudSlope(Terrain::soilWetMud());
    const auto dryFb = drySlope.stampWheel(slopeContact);
    const auto dampFb = dampSlope.stampWheel(slopeContact);
    const auto mudFb = mudSlope.stampWheel(slopeContact);
    const float dryNetN = dryFb.tractionN - dryFb.rollingDragN;
    const float dampNetN = dampFb.tractionN - dampFb.rollingDragN;
    const float mudNetN = mudFb.tractionN - mudFb.rollingDragN;
    assert(dryNetN > gradeForceN);   // dry soil climbs 15 deg
    assert(dampNetN > gradeForceN);  // damp soil climbs 15 deg
    assert(mudNetN < dryNetN * 0.5f); // wet mud net traction < half of dry
    assert(mudFb.rollingDragN > dryFb.rollingDragN);

    // 9. GroundTrackService source tracking (explicit vs name vs unknown).
    {
        auto& svc = Terrain::GroundTrackService::instance();
        svc.clear();
        Terrain::GroundTrackConfig cfg;
        cfg.enabled = true;
        cfg.soilMode = "auto";
        svc.setConfig(cfg);
        svc.setLayerSampler([](float x, float, Terrain::LayerSampleResult& out) {
            if (x < 0.0f) {
                out.dominantLayer = "Terrain_1_Rock";
                out.soil = Terrain::soilWetMud();
                out.source = "explicit";
                out.valid = true;
                return true;
            }
            return false;
        });
        Terrain::WheelContact cExplicit = w;
        cExplicit.worldX = -1.0f;
        svc.stampWheel(cExplicit, nullptr, false, 0);
        auto st = svc.stats();
        assert(st.lastSource == "explicit" && st.lastSoil == "wet_mud");
        assert(st.wheels.size() >= 1 && st.wheels[0].source == "explicit");

        Terrain::WheelContact cUnknown = w;
        cUnknown.worldX = 5.0f;
        svc.stampWheel(cUnknown, nullptr, false, 1);
        st = svc.stats();
        assert(st.lastSource == "unknown" && st.unknownCount == 1);

        cfg.soilMode = "snow";
        svc.setConfig(cfg);
        svc.stampWheel(cUnknown, nullptr, false, 2);
        st = svc.stats();
        assert(st.lastSoil == "snow" && st.lastSource == "explicit");

        svc.setLayerSampler(nullptr);
        svc.clear();
    }

    // 10. Invalid/NaN input safety.
    Terrain::WheelContact bad = w;
    bad.loadN = std::nanf("");
    assert(mud.stampWheel(bad).sinkageM == 0.0f);

    std::cout << "ground_track_field_test PASS (dry=" << zDry * 100.0f
              << "cm damp=" << zDamp * 100.0f << "cm snow=" << zSnow * 100.0f
              << "cm mud=" << zMud * 100.0f << "cm cap=" << extreme.radiusM * 50.0f
              << "cm p1=" << pass1 * 100.0f << "cm p2=" << pass2 * 100.0f
              << "cm conv=" << converged * 100.0f << "cm hzDiff=" << diffPct
              << "% slope15 grade=" << gradeForceN << "N dryNet=" << dryNetN
              << "N mudNet=" << mudNetN << "N)\n";
    return 0;
}
