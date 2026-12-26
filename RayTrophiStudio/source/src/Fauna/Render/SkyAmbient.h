#pragma once
#include "Atmosphere/AtmosphereClimate.h"
#include "Vec3.h"
#include "World.h"
#include <algorithm>
#include <cmath>

namespace Fauna::Render {
inline Vec3 airTransmittance(const NishitaSkyParams& n, float dust, float rayleighH, float mieH,
                             float height, float sunUp, int steps) {
    // Closed distance to the top of the atmosphere; written without radius^2 differences.
    const float r = n.planet_radius + height;
    const float b = r * sunUp;
    const float top = n.atmosphere_height - height;
    const float step = (-b + std::sqrt(b * b + top * (2.f * r + top))) / steps;
    float rayleigh = 0.f, mie = 0.f;
    for (int i = 0; i < steps; ++i) {
        const float t = step * (i + 0.5f);
        const float rise = t * (t + 2.f * b);
        const float h = (std::max)(0.f, height + rise / (r + std::sqrt((std::max)(0.f, r * r + rise))));
        rayleigh += std::exp(-h / rayleighH) * step;
        mie += std::exp(-h / mieH) * step;
    }
    const float ozone = n.ozone_density * n.ozone_absorption_scale * rayleigh;
    const float air = n.air_density * rayleigh, haze = dust * 1.1f * mie;
    return Vec3(std::exp(-(n.rayleigh_scattering.x * air + n.mie_scattering.x * haze + 6.50e-7f * ozone)),
                std::exp(-(n.rayleigh_scattering.y * air + n.mie_scattering.y * haze + 1.881e-6f * ozone)),
                std::exp(-(n.rayleigh_scattering.z * air + n.mie_scattering.z * haze + 8.5e-8f * ozone)));
}

/// Cosine-weighted sky irradiance / pi on level ground, sun disc excluded.
/// Integrated here because on Vulkan the sky table lives on the GPU: the CPU
/// AtmosphereLUT keeps the sun it had when the project was loaded.
inline Vec3 skyAmbient(const NishitaSkyParams& n) {
    constexpr int directions = 8, viewSteps = 24, sunSteps = 40;
    const float warm = (n.derived_temperature_c + 273.15f) / 288.15f;
    const float rayleighH = n.rayleigh_density * warm, mieH = n.mie_density * warm;
    const float dust = n.dust_density * atmosphere::hygroscopicMieScale(n.derived_relative_humidity);
    const Vec3 sun(n.sun_direction.x, n.sun_direction.y, n.sun_direction.z);
    const float g = n.mie_anisotropy, base = (std::max)(n.altitude, 10.f);
    const Vec3 rayleigh(n.rayleigh_scattering.x, n.rayleigh_scattering.y, n.rayleigh_scattering.z);
    const Vec3 mie(n.mie_scattering.x, n.mie_scattering.y, n.mie_scattering.z);
    const float r = n.planet_radius + base, top = n.atmosphere_height - base;
    if (!(top > 0.f)) return Vec3(0.f);
    Vec3 sky(0.f);
    for (int d = 0; d < directions; ++d) {
        const float y = std::sqrt((d + 0.5f) / directions), ring = std::sqrt(1.f - y * y);
        const float az = d * 2.39996323f;
        const Vec3 dir(ring * std::cos(az), y, ring * std::sin(az));
        const float mu = dir.dot(sun), b = r * y;
        const float step = (-b + std::sqrt(b * b + top * (2.f * r + top))) / viewSteps;
        const float phaseR = 3.f / (16.f * 3.14159265f) * (1.f + mu * mu);
        const float phaseM = (std::min)(2.f, (1.f - g * g) /
            (4.f * 3.14159265f * std::pow(1.f + g * g - 2.f * g * mu, 1.5f)));
        Vec3 depth(0.f);
        for (int i = 0; i < viewSteps; ++i) {
            const float t = step * (i + 0.5f), rise = t * (t + 2.f * b);
            const float h = base + rise / (r + std::sqrt(r * r + rise));
            const float sunUp = (r * sun.y + t * mu) / (n.planet_radius + h);
            const Vec3 scatR = rayleigh * (n.air_density * std::exp(-h / rayleighH) * step);
            const Vec3 scatM = mie * (dust * std::exp(-h / mieH) * step);
            const Vec3 half = depth + (scatR + scatM) * 0.5f;
            const Vec3 lit = airTransmittance(n, dust, rayleighH, mieH, h, sunUp, sunSteps);
            sky += (scatR * phaseR + scatM * phaseM) * lit *
                   Vec3(std::exp(-half.x), std::exp(-half.y), std::exp(-half.z));
            depth += scatR + scatM;
        }
    }
    return sky * (n.atmosphere_intensity / directions);
}
} // namespace Fauna::Render
