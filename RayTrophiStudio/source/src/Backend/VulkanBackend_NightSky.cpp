// Sun and moon as one directional light, resolved at upload. The scene light
// stays authored: m_authoredLights is what the caller gave, m_cachedLights is
// what every pass of this adapter draws with. Notes: docs/dev/NIGHT_SKY.md
#include "Backend/VulkanBackend.h"
#include "DirectionalLight.h"

namespace Backend {

void VulkanBackendAdapter::updateNight() {
    m_nightInputs = atmosphere::publishedNight();
    m_night = resolveNight(m_cachedWorld, m_nightInputs);
}

// The first visible directional light that shines along the sky's sun, or -1.
int VulkanBackendAdapter::celestialLightIndex() const {
    if (!m_night.enabled) return -1;
    for (size_t i = 0; i < m_authoredLights.size(); ++i) {
        const auto& light = m_authoredLights[i];
        if (light && light->visible && light->type() == LightType::Directional &&
            atmosphere::followsSun(light->direction, m_night.sun)) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

VulkanBackendAdapter::CelestialOverride VulkanBackendAdapter::resolveCelestial() const {
    CelestialOverride o;
    const int index = celestialLightIndex();
    if (index < 0 || (m_night.active == atmosphere::CelestialLight::Sun && m_night.light_strength >= 1.0f)) {
        return o; // by day the authored light passes through untouched
    }
    const Light& light = *m_authoredLights[index];
    o.index = index;
    o.travel = m_night.light_direction * -1.0f;
    if (m_night.active == atmosphere::CelestialLight::Moon) {
        const float peak = (std::max)({light.color.x, light.color.y, light.color.z, 0.0f});
        const float reference = m_nightInputs.sun_reference > 0.0f ? m_nightInputs.sun_reference
                                                                   : light.intensity * peak;
        o.color = m_night.moon_tint;
        o.intensity = (std::max)(reference, 0.0f) * m_night.light_strength;
    } else {
        o.color = light.color;
        o.intensity = light.intensity * m_night.light_strength;
    }
    return o;
}

std::vector<std::shared_ptr<Light>> VulkanBackendAdapter::effectiveLights() {
    std::vector<std::shared_ptr<Light>> lights = m_authoredLights;
    m_celestial = resolveCelestial();
    if (m_celestial.index < 0) return lights;
    const auto source = std::dynamic_pointer_cast<DirectionalLight>(lights[m_celestial.index]);
    if (!source) {
        m_celestial = {};
        return lights;
    }
    // One clone for the adapter's life: shadow caches key on the address.
    if (!m_celestialLight) m_celestialLight = std::make_shared<DirectionalLight>(*source);
    else *m_celestialLight = *source;
    m_celestialLight->direction = m_celestial.travel;
    m_celestialLight->color = m_celestial.color;
    m_celestialLight->intensity = m_celestial.intensity;
    lights[m_celestial.index] = m_celestialLight;
    return lights;
}

void VulkanBackendAdapter::refreshCelestialLight() {
    if (m_authoredLights.empty() || resolveCelestial() == m_celestial) return;
    const auto lights = m_authoredLights; // setLights assigns the member
    setLights(lights);
}

// Direction and irradiance of the body that lights clouds and volumes.
Vec3 VulkanBackendAdapter::mediaSun(float& irradiance) const {
    const auto& n = m_cachedWorld.nishita;
    irradiance = n.sun_intensity;
    if (!m_night.enabled || !(m_night.night > 0.0f)) {
        return Vec3(n.sun_direction.x, n.sun_direction.y, n.sun_direction.z);
    }
    irradiance = m_night.active == atmosphere::CelestialLight::Moon
                     ? nightReference(m_cachedWorld, m_nightInputs) * m_night.media_strength
                     : n.sun_intensity * m_night.media_strength;
    return m_night.light_direction;
}

} // namespace Backend
