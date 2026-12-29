#include "PrincipledBSDF.h"
#include "PBRTextureChannelPolicy.h"
#include <cmath>
#include <algorithm>
#include "Matrix4x4.h"
#include "HittableList.h"
#include <globals.h>
#include <Dielectric.h>

// ── Procedural detail helpers (CPU, mirrors procedural_detail.glsl) ──────────
namespace {

static inline float pd_frac(float x) { return x - std::floor(x); }

static inline float pd_cpu_h3(float px, float py, float pz) {
    // fract(p * vec3(443.897, 441.423, 437.195)) — matches GLSL pd_hash3
    float qx = pd_frac(px * 443.897f);
    float qy = pd_frac(py * 441.423f);
    float qz = pd_frac(pz * 437.195f);
    // p += dot(p, p.yzx + 19.19) — scalar broadcast
    float d = qx*(qy + 19.19f) + qy*(qz + 19.19f) + qz*(qx + 19.19f);
    qx += d; qy += d; qz += d;
    return pd_frac((qx + qy) * qz);
}

static inline float pd_cpu_vnoise3(float px, float py, float pz) {
    float ix = std::floor(px), iy = std::floor(py), iz = std::floor(pz);
    float fx = px - ix, fy = py - iy, fz = pz - iz;
    // quintic: eliminates block-edge C1/C2 discontinuities
    fx = fx * fx * fx * (fx * (fx * 6.f - 15.f) + 10.f);
    fy = fy * fy * fy * (fy * (fy * 6.f - 15.f) + 10.f);
    fz = fz * fz * fz * (fz * (fz * 6.f - 15.f) + 10.f);

    float n000 = pd_cpu_h3(ix,   iy,   iz  );
    float n100 = pd_cpu_h3(ix+1, iy,   iz  );
    float n010 = pd_cpu_h3(ix,   iy+1, iz  );
    float n110 = pd_cpu_h3(ix+1, iy+1, iz  );
    float n001 = pd_cpu_h3(ix,   iy,   iz+1);
    float n101 = pd_cpu_h3(ix+1, iy,   iz+1);
    float n011 = pd_cpu_h3(ix,   iy+1, iz+1);
    float n111 = pd_cpu_h3(ix+1, iy+1, iz+1);

    float x00 = n000*(1-fx) + n100*fx;
    float x10 = n010*(1-fx) + n110*fx;
    float x01 = n001*(1-fx) + n101*fx;
    float x11 = n011*(1-fx) + n111*fx;
    float y0  = x00*(1-fy)  + x10*fy;
    float y1  = x01*(1-fy)  + x11*fy;
    return y0*(1-fz) + y1*fz;
}

static inline float pd_cpu_fbm(float px, float py, float pz) {
    // Domain-rotated fBm — XZ plane rotated ~0.5 rad between octaves
    // to break grid alignment and remove blocky value-noise artifacts.
    // cos(0.5)≈0.8776, sin(0.5)≈0.4794
    float v = pd_cpu_vnoise3(px, py, pz) * 0.500f;
    // Octave 2
    float p2x = (px*0.8776f - pz*0.4794f)*2.0f + 1.7f;
    float p2y = py*2.0f + 9.2f;
    float p2z = (px*0.4794f + pz*0.8776f)*2.0f + 3.5f;
    v += pd_cpu_vnoise3(p2x, p2y, p2z) * 0.250f;
    // Octave 3
    float p3x = (p2x*0.8776f - p2z*0.4794f)*2.0f + 8.3f;
    float p3y = p2y*2.0f + 2.8f;
    float p3z = (p2x*0.4794f + p2z*0.8776f)*2.0f + 5.1f;
    v += pd_cpu_vnoise3(p3x, p3y, p3z) * 0.125f;
    return v;
}

// Returns [0,1]: dirt accumulation factor
static inline float pd_cpu_dirt(float px, float py, float pz, float scale) {
    float n = pd_cpu_fbm(px*scale, py*scale, pz*scale);
    float t = (n - 0.62f) / (0.28f - 0.62f);
    t = std::max(0.f, std::min(1.f, t));
    return t * t * (3.f - 2.f * t);
}

// Returns [-0.5, +0.5]: roughness delta
static inline float pd_cpu_roughnessVar(float px, float py, float pz, float scale) {
    return pd_cpu_vnoise3(px*scale*2.5f+5.5f,
                          py*scale*2.5f+3.1f,
                          pz*scale*2.5f+8.9f) - 0.5f;
}

} // namespace
float PrincipledBSDF::getIndexOfRefraction() const {
    return ior;
}
bool PrincipledBSDF::hasTexture() const {
    return albedoProperty.texture != nullptr ||
        roughnessProperty.texture != nullptr ||
        metallicProperty.texture != nullptr ||
        opacityProperty.texture != nullptr ||
        normalProperty.texture != nullptr;
}
void PrincipledBSDF::set_normal_map(std::shared_ptr<Texture> normalMap, float normalStrength) {
    normalProperty.texture = normalMap;
    normalProperty.intensity = normalStrength;
}
Vec3 PrincipledBSDF::get_normal_from_map(float u, float v) const {
    if (normalProperty.texture) {
        Vec2 Transform = applyTextureTransform(u, v);

        // std::cout << "Normal Map: (" << Normalmap.x << ", " << Normalmap.y << ", " << Normalmap.z << ")" << std::endl;
        return normalProperty.texture->get_color_bilinear(Transform.u, Transform.v);
    }
    return Vec3(0, 0, 1);
}
void PrincipledBSDF::setSpecular(const Vec3& specular, float intensity) {
    specularProperty = MaterialProperty(specular, intensity);
}
void PrincipledBSDF::setMetallic(float metallic, float intensity) {
    metallicProperty.color = Vec3(metallic, metallic, metallic);
    metallicProperty.intensity = intensity;
    metallicProperty.texture = nullptr;
}

void PrincipledBSDF::setMetallicTexture(const std::shared_ptr<Texture>& tex, float intensity) {
    metallicProperty.texture = tex;
    metallicProperty.intensity = intensity;
}
void PrincipledBSDF::setSpecularTexture(const std::shared_ptr<Texture>& tex, float intensity) {
    specularProperty = MaterialProperty(Vec3(1, 1, 1), intensity, tex);
}

void PrincipledBSDF::setEmission(const Vec3& emission, float intensity) {
    // Keep the texture: a lamp that switches on must not lose its emission map.
    emissionProperty.color = emission;
    emissionProperty.intensity = intensity;
}

void PrincipledBSDF::setEmissionTexture(const std::shared_ptr<Texture>& tex, float intensity = 0.0f) {
    emissionProperty = MaterialProperty(Vec3(0, 0, 0), intensity, tex);
}

void PrincipledBSDF::setClearcoat(float cc, float roughness) {
    if (cc > 0.001f || roughness != 0.03f) {
        if (!clearcoat_ext) clearcoat_ext = std::make_unique<ClearcoatExtension>();
        clearcoat_ext->clearcoat = cc;
        clearcoat_ext->clearcoatRoughness = roughness;
    } else {
        if (clearcoat_ext) {
            clearcoat_ext->clearcoat = cc;
            clearcoat_ext->clearcoatRoughness = roughness;
        }
    }
}



void PrincipledBSDF::setAnisotropic(float anisotropic = 0.0f, const Vec3& anisotropicDirection = Vec3(0, 0, 0)) {
    this->anisotropic = anisotropic;
    this->anisotropicDirection = anisotropicDirection.normalize();
}
float PrincipledBSDF::getTransmission(const Vec2& uv) const {
    Vec2 sampleUv = applyTextureTransform(uv.u, uv.v);
    if (transmissionProperty.texture) {
        return transmissionProperty.evaluate(sampleUv).x;
    }
    return transmission;
}

void PrincipledBSDF::setSubsurfaceScattering(const Vec3& sssColor, Vec3 sssRadius) {
    if (!sss_ext) sss_ext = std::make_unique<SubsurfaceExtension>();
    sss_ext->subsurfaceColor = sssColor;
    sss_ext->subsurfaceRadius = sssRadius;
}
std::shared_ptr<Texture> PrincipledBSDF::getTexture() const {
    if (albedoProperty.texture) return albedoProperty.texture;
    if (roughnessProperty.texture) return roughnessProperty.texture;
    if (metallicProperty.texture) return metallicProperty.texture;
    if (specularProperty.texture) return specularProperty.texture;
    if (normalProperty.texture) return normalProperty.texture;
    return nullptr;
}

Vec3 PrincipledBSDF::getTextureColor(float u, float v) const {
    std::cout << "Original UV: (" << u << ", " << v << ")" << std::endl;
    UVData uvData = transformUV(u, v);
    std::cout << "Transformed UV: (" << uvData.transformed.u << ", " << uvData.transformed.v << ")" << std::endl;
    Vec2 finalUV = applyWrapMode(uvData);
    std::cout << "Final UV: (" << finalUV.u << ", " << finalUV.v << ")" << std::endl;
    if (albedoProperty.texture) {
        return albedoProperty.texture->get_color_bilinear(finalUV.u, finalUV.v);
    }
    return albedoProperty.color;
}

bool PrincipledBSDF::hasOpacityTexture() const {
    return opacityProperty.texture != nullptr;
}

void PrincipledBSDF::setOpacityTexture(const std::shared_ptr<Texture>& tex, float intensity) {
    opacityProperty.texture = tex;
    opacityProperty.intensity = intensity;
}

float PrincipledBSDF::get_opacity(const Vec2& uv) const {
    Vec2 sampleUv = applyTextureTransform(uv.u, uv.v);
    return coverage.opacity(opacityProperty.evaluateOpacity(sampleUv));
}

float PrincipledBSDF::get_roughness(float u, float v) const {
    return getRoughnessValue(Vec2(u, v));
}

float PrincipledBSDF::getRoughnessValue(const Vec2& uv) const {
    Vec2 sampleUv = applyTextureTransform(uv.u, uv.v);
    if (roughnessProperty.texture) {
        const Vec3 sample = roughnessProperty.texture->get_color_bilinear(sampleUv.u, sampleUv.v);
        return PBRTextureChannelPolicy::sampleScalar(sample, PBRTextureChannelPolicy::RoughnessChannel) *
               roughnessProperty.intensity;
    }
    return roughnessProperty.color.x * roughnessProperty.intensity;
}

float PrincipledBSDF::getMetallicValue(const Vec2& uv) const {
    Vec2 sampleUv = applyTextureTransform(uv.u, uv.v);
    if (metallicProperty.texture) {
        const Vec3 sample = metallicProperty.texture->get_color_bilinear(sampleUv.u, sampleUv.v);
        return PBRTextureChannelPolicy::sampleScalar(sample, PBRTextureChannelPolicy::MetallicChannel) *
               metallicProperty.intensity;
    }
    return metallicProperty.intensity;
}

float PrincipledBSDF::getSpecularValue(const Vec2& uv) const {
    Vec2 sampleUv = applyTextureTransform(uv.u, uv.v);
    if (specularProperty.texture) {
        const Vec3 sample = specularProperty.texture->get_color_bilinear(sampleUv.u, sampleUv.v);
        return PBRTextureChannelPolicy::sampleScalar(sample, PBRTextureChannelPolicy::SpecularChannel) *
               specularProperty.intensity;
    }
    return specularProperty.intensity;
}

float PrincipledBSDF::getScalarRoughness() const {
    return roughnessProperty.color.x * roughnessProperty.intensity;
}

float PrincipledBSDF::getScalarMetallic() const {
    return metallicProperty.intensity;
}

void PrincipledBSDF::setTransmission(float transmission, float ior) {
    this->transmission = transmission;
    this->ior = ior;
}

float PrincipledBSDF::getIOR() const {
    return ior;
}
bool PrincipledBSDF::isEmissive() const {
    // Check if emission color is non-zero (matches getEmission behavior)
    return emissionProperty.color.length_squared() > 0.0001f || emissionProperty.texture != nullptr;
}
bool refract(const Vec3& uv, const Vec3& n, float etai_over_etat, Vec3& refracted) {
    float cos_theta = std::clamp(-Vec3::dot(uv, n), -1.0f, 1.0f);
    Vec3 r_out_perp = etai_over_etat * (uv + cos_theta * n);
    float k = 1.0f - r_out_perp.length_squared();

    if (k < 0) {
        return false;  // Total internal reflection oldu, kırılma yok.
    }

    Vec3 r_out_parallel = -sqrt(k) * n;
    refracted = r_out_perp + r_out_parallel;
    return true;
}
Vec3 applyDisneyMultiScattering(const Vec3& specular, const Vec3& F0,
    float roughness, float metallic) {
    // 1. Ortalama Fresnel yansımasını hesapla (RGB-aware)
    Vec3 F_avg = F0 + (Vec3(1.0f) - F0) / 21.0;

    // 2. Enerji kaybını roughness'a bağlı olarak tahmin et
    Vec3 energyLoss = (Vec3(1.0f) - F_avg) * (Vec3(1.0f) - F_avg) * roughness;

    // 3. Metalik malzemelerde tazminatı devre dışı bırak (F0 ≈ 1 olduğu için)
    Vec3 compensation = Vec3(1.0f) + energyLoss * (1.0f - metallic);

    // 4. Enerji oranı hesapla (Fresnel bazlı)
    float E = std::max(1.0f - (F0.x * 0.9f), 0.01f);  // Enerji korunumu için  

    // 5. Speküler enerjiyi artır ve enerji oranıyla dengele
    return Vec3::min(specular * compensation / E, specular * 2.0f);
}


void PrincipledBSDF::applyProgramSurface(const HitRecord& rec,
                                         Vec3* albedo, float* roughness, float* metallic,
                                         float* specular, float* transmission) const {
    if (!proceduralProgram || !proceduralProgram->active) return;

    const float pp[3] = { static_cast<float>(rec.point.x), static_cast<float>(rec.point.y), static_cast<float>(rec.point.z) };
    const float pn[3] = { static_cast<float>(rec.normal.x), static_cast<float>(rec.normal.y), static_cast<float>(rec.normal.z) };
    const float po3[3] = { rec.object_origin.x, rec.object_origin.y, rec.object_origin.z };
    const float pobj[3] = { rec.object_position.x, rec.object_position.y, rec.object_position.z };
    // A zero view vector means the producer had no ray to give; hand the VM null rather
    // than (0,0,0), so it falls back to the normal (head-on) instead of computing a
    // cosine against a degenerate vector.
    const float pview[3] = { rec.view_dir.x, rec.view_dir.y, rec.view_dir.z };
    const bool hasView = (rec.view_dir.length_squared() > 1e-8f);
    const MaterialNodesV2::MatProgramOutputs po =
        MaterialNodesV2::evalMaterialProgram(*proceduralProgram,
                                             static_cast<float>(rec.u), static_cast<float>(rec.v), pp, pn,
                                             rec.pointiness, po3, rec.mat_attrib, pobj,
                                             hasView ? pview : nullptr);
    using MaterialNodesV2::MatSlot;
    if (albedo       && po.has(MatSlot::BaseColor))    *albedo       = Vec3(po.baseColor[0], po.baseColor[1], po.baseColor[2]);
    if (roughness    && po.has(MatSlot::Roughness))    *roughness    = po.roughness;
    if (metallic     && po.has(MatSlot::Metallic))     *metallic     = po.metallic;
    if (specular     && po.has(MatSlot::Specular))     *specular     = po.specular;
    if (transmission && po.has(MatSlot::Transmission)) *transmission = po.transmission;
}

bool PrincipledBSDF::scatter(
    const Ray& r_in,
    const HitRecord& rec,
    Vec3& attenuation,
    Ray& scattered,
    bool& is_specular
) const {
    is_specular = false; // Default: non-specular or importance sampled
    // Albedo, roughness, metallic gibi değerlerin önceden hesaplanmış (Terrain) olup olmadığını kontrol et
    Vec3 albedo;
    float roughness;
    float metallic;
    float specular;
    float transmissionValue;

    if (rec.surface_override.valid) {
        albedo = rec.surface_override.albedo;
        roughness = rec.surface_override.roughness;
        metallic = rec.surface_override.metallic;
        specular = specularProperty.intensity;
        transmissionValue = rec.surface_override.transmission;
    } else {
        albedo = getPropertyValue(albedoProperty, Vec2(rec.u, rec.v));
        roughness = getRoughnessValue(Vec2(rec.u, rec.v));
        metallic = getMetallicValue(Vec2(rec.u, rec.v));
        specular = getSpecularValue(Vec2(rec.u, rec.v));
        transmissionValue = getTransmission(Vec2(rec.u, rec.v));

        // ── Faz 2a per-pixel material program ────────────────────────────────
        // Overrides the driven slots point-by-point (texture/Noise/Voronoi/Checker/Ramp
        // chains). Null / inactive = folded constants above stand (zero cost).
        applyProgramSurface(rec, &albedo, &roughness, &metallic, &specular, &transmissionValue);
    }

    // ── Procedural surface detail ────────────────────────────────────────────
    // Mirrors the GPU path in material_scatter.cuh / closesthit.rchit.
    // micro_detail_strength == 0 skips entirely (default behaviour unchanged).
    // tile_break_strength is a shader-level UV warp — no equivalent in CPU scatter.
    if (micro_detail_strength > 0.0f) {
        float sc  = std::max(micro_detail_scale, 0.5f);
        float str = micro_detail_strength;
        float px  = static_cast<float>(rec.point.x);
        float py  = static_cast<float>(rec.point.y);
        float pz  = static_cast<float>(rec.point.z);

        // Subtle world-space luminance variation — ±8% max, independent seed
        float colorVar   = pd_cpu_vnoise3(px*sc*0.7f + 31.4f,
                                          py*sc*0.7f + 17.2f,
                                          pz*sc*0.7f + 42.9f);
        float colorDelta = (colorVar - 0.5f) * 0.16f * str;
        float cm = 1.0f + colorDelta;
        albedo = Vec3(std::max(0.0f, std::min(1.0f, (float)albedo.x * cm)),
                      std::max(0.0f, std::min(1.0f, (float)albedo.y * cm)),
                      std::max(0.0f, std::min(1.0f, (float)albedo.z * cm)));

        // Dirt: darken albedo in fBm "valleys"
        float dirt = pd_cpu_dirt(px, py, pz, sc) * str;
        const Vec3 dirtColor(0.14f, 0.10f, 0.08f);
        albedo = albedo * (Vec3(1.0f) - dirt * (Vec3(1.0f) - dirtColor));

        // Roughness micro-variation
        float roughDelta = pd_cpu_roughnessVar(px, py, pz, sc) * str * 0.5f;
        roughness = std::max(0.0f, std::min(1.0f, roughness + roughDelta));
    }

    // Emission is computed separately in the render loop (Renderer.cpp / ray_color.cuh),
    // NOT in scatter. Vulkan closesthit sets payload.radiance = emColor * emStrength
    // independently from scatter decision. Emissive surfaces still scatter normally.

    float translucentValue = translucent; 
    float sssValue = getSubsurface(); 
    float clearcoatValue = getClearcoat();

    if (rec.surface_override.valid) {
        translucentValue = rec.surface_override.translucent;
        sssValue = rec.surface_override.subsurface;
        clearcoatValue = rec.surface_override.clearcoat;
    }
    
    float ior = rec.surface_override.valid ? rec.surface_override.ior : getIOR();

    Vec3 N = rec.normal;                  // Oriented normal (points against ray)
    Vec3 V = -r_in.direction.normalize(); // View vector
    // 1. CLEAR COAT (Top layer - ONLY on front face)
    if (rec.front_face && clearcoatValue > 0.01f) {
        // Fresnel for clear coat decides reflection probability
        const float cc_ior = 1.5f;
        float cc_f0 = ((cc_ior - 1.0f) / (cc_ior + 1.0f));
        cc_f0 *= cc_f0; // ≈ 0.04
        float cc_fresnel = cc_f0 + (1.0f - cc_f0) * std::pow(1.0f - std::max(Vec3::dot(V, N), 0.0f), 5.0f);
        float cc_prob = clearcoatValue * cc_fresnel;
        
        if (Vec3::random_float() < cc_prob) {
            is_specular = true; // Clearcoat is specular on GPU
            bool ok = clearcoat_scatter(r_in, rec, attenuation, scattered);
            if (ok) {
                attenuation = attenuation * (1.0f / std::max(cc_prob, 0.01f));
                return true;
            }
            return false;
        }
    }

    // 2. TRANSMISSION (Glass/Water - typically front-face to enter, but Dielectric handles both)
    if (transmissionValue >= 0.01f && Vec3::random_float() < transmissionValue) {
        Dielectric dielectricMat(
            ior, albedo, 0.1f, 1.0f, roughness, 0
        );
        // Spectral dispersion is applied INSIDE Dielectric::scatter, and only on the
        // refracted lobe (GPU parity) — the mirror lobe must stay white, otherwise
        // reflections splash mono-channel colour onto other surfaces.
        dielectricMat.dispersion = dispersion;
        is_specular = true; // Transmission is specular
        return dielectricMat.scatter(r_in, rec, attenuation, scattered, is_specular);
    }

    // 3. SUBSURFACE SCATTERING (Random Walk)
    if (sssValue > 0.01f && Vec3::random_float() < sssValue) {
        return sss_random_walk_scatter(r_in, rec, attenuation, scattered);
    }

    // 4. TRANSLUCENT (Thin surface light pass-through)
    if (translucentValue > 0.01f && Vec3::random_float() < translucentValue) {
        return translucent_scatter(r_in, rec, attenuation, scattered);
    }

    // 5. STANDARD DIFFUSE + SPECULAR (Base layer)
    const float dielectricF0 = std::clamp(0.08f * specular, 0.0f, 0.08f);
    Vec3 F0 = Vec3::lerp(Vec3(dielectricF0), albedo, metallic);
    float cosThetaN = std::max(Vec3::dot(V, N), 0.0f);
    float fresnelAtN = F0.x + (1.0f - F0.x) * std::pow(1.0f - cosThetaN, 5.0f);

    // Match GPU base-layer lobe selection more closely.
    float specular_prob = std::clamp(fresnelAtN * (1.0f - metallic) + metallic, 0.001f, 0.999f);
    
    if (Vec3::random_float() > specular_prob) {
        // DIFFUSE LOBE (Lambertian)
        Vec3 L = Vec3::random_cosine_direction(N);
        scattered = Ray(rec.point + N * 0.001f, L);
        
        // PDF = cosTheta / PI. Weight = (albedo / PI * cosTheta) / (cosTheta / PI) = albedo
        // Account for lobe selection probability
        attenuation = albedo * (1.0f - metallic) / (1.0f - specular_prob);
    } else {
        // SPECULAR LOBE (GGX)
        Vec3 L = sampleGGXVNDF(N, V, roughness, Vec3::random_float(), Vec3::random_float());
        if (Vec3::dot(N, L) < 0.0f) L = (L - 2.0f * Vec3::dot(N, L) * N).normalize(); // Reflect back if below horizon
        Vec3 H = (V + L).normalize();

        float VdotH = std::max(Vec3::dot(V, H), 0.001f);
        float NdotL = std::max(Vec3::dot(N, L), 0.001f);
        float NdotV = std::max(Vec3::dot(N, V), 0.001f);
        Vec3 weight;
        if (metallic > 0.001f) {
            // Match GPU metallic scatter more closely: VNDF + Fresnel * G1(L)
            Vec3 F_spec = fresnelSchlick(VdotH, F0);
            float alpha = std::max(roughness * roughness, 0.001f);
            float k = alpha * 0.5f;
            float G1L = NdotL / std::max(NdotL * (1.0f - k) + k, 0.0001f);
            weight = F_spec * G1L;
        } else {
            Vec3 F_spec = fresnelSchlickRoughness(VdotH, F0, roughness);
            float G = GeometrySmith(N, V, L, roughness);
            float NdotH = std::max(Vec3::dot(N, H), 0.001f);
            weight = F_spec * G * VdotH / (NdotV * NdotH + 0.0001f);
        }
        
        // Account for lobe selection probability
        attenuation = weight / specular_prob;
        scattered = Ray(rec.point + N * 0.001f, L);
    }

    // Sanity check
    if (std::isnan(attenuation.x) || std::isinf(attenuation.x)) attenuation = Vec3(0.0f);
    
    return true;
}
float PrincipledBSDF::pdf(const HitRecord& rec, const Vec3& incoming, const Vec3& outgoing) const  {
    float metallic;
    float roughness;
    if (rec.surface_override.valid) {
        metallic = rec.surface_override.metallic;
        roughness = rec.surface_override.roughness;
    } else {
        metallic = getMetallicValue(Vec2(rec.u, rec.v));
        roughness = getRoughnessValue(Vec2(rec.u, rec.v));
        // Faz 2a: keep the PDF's roughness/metallic in lockstep with scatter's
        // per-pixel program, or importance-sampling MIS weights would drift.
        applyProgramSurface(rec, nullptr, &roughness, &metallic, nullptr, nullptr);
    }
    float cos_theta = std::fmax(Vec3::dot(rec.normal, outgoing), 0.0f);
    Vec3 emission = getPropertyValue(emissionProperty, Vec2(rec.u, rec.v));
    if (emission.length_squared() > 0.0001f) {
        return 0.0f; // Emissive materyaller için PDF yok
    }
    // GGX sample: assume isotropic
    // GPU ile uyumlu D terimi
    float alpha = std::max(roughness * roughness, 0.001f);
    float alpha2 = alpha * alpha;
    
    Vec3 H = (outgoing + incoming).normalize();
    float NdotH = std::max(Vec3::dot(rec.normal, H), 0.001f);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (alpha2 - 1.0f) + 1.0f);
    float D = alpha2 / (M_PI * denom * denom);

    float VdotH = std::max(Vec3::dot(outgoing, H), 0.001f);
    float pdf_specular = D * NdotH / (4.0f * VdotH);
    float pdf_diffuse = cos_theta / M_PI;

    float fresnel_weight = metallic; // çok basit: sadece metal oranı
    return fresnel_weight * pdf_specular + (1.0f - fresnel_weight) * pdf_diffuse;
}

float PrincipledBSDF::GeometrySchlickGGX(float NdotV, float roughness) const {
    float r = roughness + 1.0f;
    float k = (r * r) / 8.0f;
    float denom = NdotV * (1.0f - k) + k;
    return NdotV / std::max(denom, 0.0001f);
}

float PrincipledBSDF::DistributionGGX(const Vec3& N, const Vec3& H, float roughness) const {
    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha;
    float NdotH = std::fmax(Vec3::dot(N, H), 0.0f);
    float NdotH2 = NdotH * NdotH;
    
    float denom = (NdotH2 * (alpha2 - 1.0f) + 1.0f);
    // Optimization: Avoid double PI division later if possible, but here return D.
    // Safety: max(denom, epsilon)
    return alpha2 / (M_PI * std::max(denom * denom, 0.0001f));
}

float PrincipledBSDF::GeometrySmith(const Vec3& N, const Vec3& V, const Vec3& L, float roughness) const {
    float NdotV = std::fmax(Vec3::dot(N, V), 0.0f);
    float NdotL = std::fmax(Vec3::dot(N, L), 0.0f);
    // Optimized: Inline GeometrySchlickGGX to avoid repetitive k calc?
    // Let's keep it separate for readability but ensure k is consistent.
    
    // Note: Smith G is often G1(V) * G1(L)
    // If we want high perf, we can combine:
    // G = 0.5 / (lerp(2*NdotL*NdotV, NdotL+NdotV, alpha)) ?? (Visibility term)
    // But sticking to separate G1 calls for now to match previous logic logic.
    return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
}

// Optimization 5: Use importance sampling for more efficient Monte Carlo integration
Vec3 PrincipledBSDF::importanceSampleGGX(float u1, float u2, float roughness, const Vec3& N) const {
    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha; // GGX usually uses alpha = roughness^2
    
    float phi = 2.0f * M_PI * u1;
    // Optimization: fast cos/sin if available? Standard is fine.
    
    // GGX importance sampling formula:
    // cosTheta = sqrt( (1 - u2) / (1 + (alpha2 - 1) * u2) )
    float denom = (1.0f - u2) / (1.0f + (alpha2 - 1.0f) * u2);
    float cosTheta = std::sqrt(std::max(denom, 0.0f));
    float sinTheta = std::sqrt(std::max(1.0f - cosTheta * cosTheta, 0.0f));

    // Spherical to Cartesian
    float x = sinTheta * std::cos(phi);
    float y = sinTheta * std::sin(phi);
    float z = cosTheta;
    
    // Tangent Space to World Space
    Vec3 up = std::abs(N.z) < 0.999f ? Vec3(0.0f, 0.0f, 1.0f) : Vec3(1.0f, 0.0f, 0.0f);
    Vec3 tangentX = Vec3::cross(up, N).normalize();
    Vec3 tangentY = Vec3::cross(N, tangentX);
    
    return (tangentX * x + tangentY * y + N * z).normalize();
}

Vec3 PrincipledBSDF::sampleGGXVNDF(const Vec3& N, const Vec3& V, float roughness, float u1, float u2) const {
    float safeRoughness = std::clamp(roughness, 0.02f, 1.0f);
    float alpha = safeRoughness * safeRoughness;

    // 1. Build ONB from surface normal — Duff et al. 2017, matches Vulkan buildONB
    float sign_ = ((float)N.z >= 0.0f) ? 1.0f : -1.0f;
    float a     = -1.0f / (sign_ + (float)N.z);
    float b     = (float)N.x * (float)N.y * a;
    Vec3 tangent((1.0f + sign_ * (float)N.x * (float)N.x * a), sign_ * b, -sign_ * (float)N.x);
    Vec3 bitangent(b, sign_ + (float)N.y * (float)N.y * a, -(float)N.y);

    // 2. Transform V to tangent space
    Vec3 Ve(Vec3::dot(V, tangent), Vec3::dot(V, bitangent), Vec3::dot(V, N));

    // 3. Scale by alpha → stretched hemisphere
    Vec3 Vh(alpha * (float)Ve.x, alpha * (float)Ve.y, (float)Ve.z);
    Vh = Vh.normalize();

    // 4. ONB perpendicular to Vh
    float lensq = (float)Vh.x * (float)Vh.x + (float)Vh.y * (float)Vh.y;
    Vec3 T1;
    if (lensq > 1e-7f) {
        T1 = Vec3(-(float)Vh.y, (float)Vh.x, 0.0f) * (1.0f / std::sqrt(lensq));
    } else {
        T1 = Vec3(1.0f, 0.0f, 0.0f);
    }
    Vec3 T2 = Vec3::cross(Vh, T1);

    // 5. Sample unit disk
    float r = std::sqrt(u1);
    float phi = 2.0f * (float)M_PI * u2;
    float t1 = r * std::cos(phi);
    float t2 = r * std::sin(phi);

    // 6. Hemisphere reprojection (Heitz 2018 — critical for correct roughness spread)
    float s = 0.5f * (1.0f + (float)Vh.z);
    t2 = (1.0f - s) * std::sqrt(std::max(0.0f, 1.0f - t1 * t1)) + s * t2;

    // 7. Microfacet normal in local space
    Vec3 Nh = T1 * t1 + T2 * t2 + Vh * std::sqrt(std::max(0.0f, 1.0f - t1 * t1 - t2 * t2));

    // 8. Unstretch and transform back to world space
    Vec3 Ne(alpha * (float)Nh.x, alpha * (float)Nh.y, std::max(0.0f, (float)Nh.z));
    Ne = Ne.normalize();
    Vec3 H = (tangent * (float)Ne.x + bitangent * (float)Ne.y + N * (float)Ne.z).normalize();

    // 9. Reflect view around half-vector
    Vec3 L = Vec3::reflect(-V, H).normalize();
    if (Vec3::dot(N, L) <= 0.0f) {
        L = Vec3::reflect(-V, N).normalize();
    }
    return L;
}

Vec3 PrincipledBSDF::evalSpecular(const Vec3& N, const Vec3& V, const Vec3& L, const Vec3& F0, float roughness) const {
    // Note: This method is largely superseded by the algebraic optimization in scatter,
    // but kept for other lobes or fallbacks.
    Vec3 H = (V + L).normalize();
    float D = DistributionGGX(N, H, roughness);
    float G = GeometrySmith(N, V, L, roughness);
    Vec3 F = fresnelSchlickRoughness(std::max(Vec3::dot(H, V), 0.0f), F0, roughness);
    
    float NdotV = std::fmax(Vec3::dot(N, V), 0.001f);
    float NdotL = std::fmax(Vec3::dot(N, L), 0.001f);
    
    return (F * D * G) / (4.0f * NdotV * NdotL);
}

Vec3 PrincipledBSDF::fresnelSchlickRoughness(float cosTheta, const Vec3& F0, float roughness) const {
    // Optimization: Replace pow(x, 5) with explicit multiplication
    float x = std::clamp(1.0f - cosTheta, 0.0f, 1.0f);
    float x2 = x * x;
    float x5 = x2 * x2 * x; // Faster than std::pow(x, 5)
    
    Vec3 F90 = Vec3::max(Vec3(1.0f - roughness), F0);
    return F0 + (F90 - F0) * x5;
}


Vec3 PrincipledBSDF::fresnelSchlick(float cosTheta, const Vec3& F0) const {
    return F0 + (Vec3(1.0f) - F0) * std::pow(1.0f - cosTheta, 5.0f);
}
// LUT dizilerinin başlangıçta boş olması gerekiyor.
float PrincipledBSDF::sqrtTable[256];
float PrincipledBSDF::cosTable[256];
float PrincipledBSDF::sinTable[256];
bool PrincipledBSDF::lutInitialized = false;
// LUT Hesaplama Metodu
void PrincipledBSDF::precomputeLUT() {
    if (lutInitialized) return;  // Zaten hesaplandıysa tekrar yapma

    for (int i = 0; i < 256; ++i) {
        float u = i / 255.0f;
        sqrtTable[i] = std::sqrt(u);
        cosTable[i] = std::cos(2.0f * M_PI * u);
        sinTable[i] = std::sin(2.0f * M_PI * u);
    }
    lutInitialized = true;
}
Vec3 PrincipledBSDF::computeAnisotropicDirection(const Vec3& N, const Vec3& T, const Vec3& B, float roughness, float anisotropy) const {
    float r1 = Vec3::random_float();
    float r2 = Vec3::random_float();

    float phi = 2 * M_PI * r1;
    float cosTheta = std::sqrt((1 - r2) / (1 + (anisotropy * anisotropy - 1) * r2));
    float sinTheta = std::sqrt(1 - cosTheta * cosTheta);

    float x = sinTheta * std::cos(phi);
    float y = sinTheta * std::sin(phi);
    float z = cosTheta;

    return (x * T + y * B + z * N);
}


void PrincipledBSDF::createCoordinateSystem(const Vec3& N, Vec3& T, Vec3& B) const {
    if (std::fabs(N.x) > std::fabs(N.y)) {
        T = Vec3(N.z, 0, -N.x);
    }
    else {
        T = Vec3(0, -N.z, N.y);
    }
    B = Vec3::cross(N, T);
}

Vec3 PrincipledBSDF::computeFresnel(const Vec3& F0, float cosTheta) const {
    float p = std::pow(1.0f - cosTheta, 5.0f);
    return F0 + (Vec3(1.0f, 1.0f, 1.0f) - F0) * p;
}
Vec3 PrincipledBSDF::computeClearcoat(const Vec3& V, const Vec3& L, const Vec3& N) const {
    Vec3 clearcoatColor = Vec3(1.0f);
    float clearcoatRough = getClearcoatRoughness();

    Vec3 H = (V + L).normalize();  // H vektörü yansıyan ışık değil, göz ve ışık yönü olmalı
    float clearcoatNDF = DistributionGGX(N, H, clearcoatRough);
    float clearcoatG = GeometrySmith(N, V, L, clearcoatRough);
    Vec3 clearcoatF = fresnelSchlick(std::fmax(Vec3::dot(H, V), 0.0f), clearcoatColor);

    float clearcoatDenom = 4.0f * std::fmax(Vec3::dot(N, V), 0.0f) * max(Vec3::dot(N, L), 0.0f) + 0.0001f;

    return (clearcoatNDF * clearcoatG * clearcoatF) / clearcoatDenom;
}


Vec3 PrincipledBSDF::computeSubsurfaceScattering(const Vec3& N, const Vec3& V, const Vec3& subsurfaceRadius, float thickness) const {
    Vec3 scatteredLight(0.0f);

    int numSamples = 5; // Ne kadar çok olursa o kadar yumuşak
    for (int i = 0; i < numSamples; i++) {
        // Işığın içte ne kadar ilerlediğini rastgele belirle
        Vec3 randomOffset = Vec3(
            Vec3::random_float() * subsurfaceRadius.x,
            Vec3::random_float() * subsurfaceRadius.y,
            Vec3::random_float() * subsurfaceRadius.z
        );

        // Yeni bir yön belirle (Henyey-Greenstein kullanabiliriz)
        Vec3 newDirection = sample_henyey_greenstein(V, 0.5f);

        // Yeni ışık vektörünü hesapla
        Vec3 lightContribution = Vec3::exp(-randomOffset / thickness);

        scatteredLight += lightContribution;
    }

    scatteredLight /= static_cast<float>(numSamples);
    return getSubsurfaceColor() * scatteredLight;
}


Vec3 PrincipledBSDF::sample_henyey_greenstein(const Vec3& wi, float g) const {
    float rand1 = Vec3::random_float();
    float rand2 = Vec3::random_float();

    // HG (Henyey-Greenstein) phase function için cos(theta) hesapla
    float cos_theta;
    if (std::abs(g) < 1e-3) {
        cos_theta = 1.0f - 2.0f * rand1;  // g  0 için isotropik dağılım
    }
    else {
        float square = (1.0f - g * g) / (1.0f + g - 2.0f * g * rand1);
        cos_theta = (1.0f + g * g - square * square) / (2.0f * g);
    }

    // Sin(θ) hesapla
    float sin_theta = sqrt(std::fmax(0.0f, 1.0f - cos_theta * cos_theta));

    // (phi) rastgele bir açı seç
    float phi = 2.0f * static_cast<float>(M_PI) * rand2;

    // Başlangıç vektörü w olarak al
    Vec3 w = wi.normalize();

    // w'den ortogonal bir u vektörü oluştur
    Vec3 u = (fabs(w.x) > 0.9f) ? Vec3(0, 1, 0) : Vec3(1, 0, 0);
    u = (u.cross(w)).normalize();

    // v vektörünü hesapla (u ve w'nin çapraz çarpımı)
    Vec3 v = w.cross(u);

    // Saçılım yönünü oluştur
    Vec3 scatter_direction =
        u * (sin_theta * cos(phi)) +
        v * (sin_theta * sin(phi)) +
        w * cos_theta;

    return scatter_direction.normalize();
}


Vec3 PrincipledBSDF::getPropertyValue(const MaterialProperty& prop, const Vec2& uv) const {
    Vec2 sampleUv = applyTextureTransform(uv.u, uv.v);
    if (prop.texture) {
        return prop.texture->get_color_bilinear(sampleUv.u, sampleUv.v) * prop.intensity;
    }
    return prop.color * prop.intensity;
}

Vec2 PrincipledBSDF::applyTiling(float u, float v) const {
    return Vec2(fmod(u * tilingFactor.u, 1.0f),
        fmod(v * tilingFactor.v, 1.0f));
}

Vec2 PrincipledBSDF::applyTextureTransform(float u, float v) const {
    // CPU path stores raw mesh UVs, but Texture sampling flips V internally.
    // To match GPU behavior we transform in the same "GPU-facing" UV space first,
    // then convert back to CPU sampler space at the end.
    v = 1.0f - v;
    const Vec2 originalUv(u, v);
    // Merkezi (0.5, 0.5f) olarak kabul edelim
    u -= 0.5f;
    v -= 0.5f;
    // Ölçeklendirme
    u *= textureTransform.scale.u;
    v *= textureTransform.scale.v;
    // Döndürme (dereceyi radyana çevir)
    float rotation_radians = textureTransform.rotation_degrees * M_PI / 180.0f;
    float cosTheta = std::cos(rotation_radians);
    float sinTheta = std::sin(rotation_radians);
    float newU = u * cosTheta - v * sinTheta;
    float newV = u * sinTheta + v * cosTheta;
    u = newU;
    v = newV;
    // Merkezi geri taşı
    u += 0.5f;
    v += 0.5f;
    // Öteleme uygula
    u += textureTransform.translation.u;
    v += textureTransform.translation.v;
    // Tiling uygula
    u *= textureTransform.tilingFactor.u;
    v *= textureTransform.tilingFactor.v;
    // Sarma modunu uygula
    UVData uvData;
    uvData.original = originalUv;
    uvData.transformed = Vec2(u, v);
    Vec2 wrappedUv = applyWrapMode(uvData);
    return Vec2(wrappedUv.u, 1.0f - wrappedUv.v);
}

UVData PrincipledBSDF::transformUV(float u, float v) const {
    UVData uvData;
    uvData.original = Vec2(u, v);

    // Tüm dönüşümleri uygula
    u -= 0.5f;
    v -= 0.5f;

    u *= textureTransform.scale.u;
    v *= textureTransform.scale.v;

    float rotation_radians = textureTransform.rotation_degrees * M_PI / 180.0f;
    float cosTheta = std::cos(rotation_radians);
    float sinTheta = std::sin(rotation_radians);
    float newU = u * cosTheta - v * sinTheta;
    float newV = u * sinTheta + v * cosTheta;
    u = newU;
    v = newV;

    u += 0.5f;
    v += 0.5f;

    u += textureTransform.translation.u;
    v += textureTransform.translation.v;

    u *= textureTransform.tilingFactor.u;
    v *= textureTransform.tilingFactor.v;

    uvData.transformed = Vec2(u, v);
    return uvData;
}


Vec2 PrincipledBSDF::applyWrapMode(const UVData& uvData) const {
    switch (textureTransform.wrapMode) {
    case WrapMode::Repeat:
        return applyRepeatWrapping(uvData.transformed);
    case WrapMode::Mirror:
        return applyMirrorWrapping(uvData.transformed);
    case WrapMode::Clamp:
        return applyClampWrapping(uvData.transformed);
    case WrapMode::Planar:
        return applyPlanarWrapping(uvData.original);
    case WrapMode::Cubic:
        return applyCubicWrapping(uvData.transformed);
    }
    return uvData.transformed;
}
Vec2 PrincipledBSDF::applyRepeatWrapping(const Vec2& uv) const {
    float u = std::fmod(uv.u, 1.0f);
    float v = std::fmod(uv.v, 1.0f);
    if (u < 0) u += 1.0f;
    if (v < 0) v += 1.0f;
    return Vec2(u, v);
}

Vec2 PrincipledBSDF::applyMirrorWrapping(const Vec2& uv) const {
    float u = std::fmod(uv.u, 2.0f);
    float v = std::fmod(uv.v, 2.0f);
    if (u < 0) u += 2.0f;
    if (v < 0) v += 2.0f;
    if (u > 1.0f) u = 2.0f - u;
    if (v > 1.0f) v = 2.0f - v;
    return Vec2(u, v);
}

Vec2 PrincipledBSDF::applyClampWrapping(const Vec2& uv) const {
    float u = (uv.u < 0.0f) ? 0.0f : ((uv.u > 1.0f) ? 1.0f : uv.u);
    float v = (uv.v < 0.0f) ? 0.0f : ((uv.v > 1.0f) ? 1.0f : uv.v);
    return Vec2(u, v);
}

Vec2 PrincipledBSDF::applyPlanarWrapping(const Vec2& uv) const {
    // Planer sarma için orijinal UV'leri kullan
    return uv;
}

Vec2 PrincipledBSDF::applyCubicWrapping(const Vec2& uv) const {
    // UV koordinatlarını 0-3 aralığına genişlet
    float u_scaled = uv.u * 3.0f;
    float v_scaled = uv.v * 3.0f;

    // Hangi yüzeyde olduğumuzu belirle
    int face = static_cast<int>(u_scaled) + 3 * static_cast<int>(v_scaled);

    // Yüzey içindeki lokal koordinatları hesapla
    float u_local = std::fmod(u_scaled, 1.0f);
    float v_local = std::fmod(v_scaled, 1.0f);

    // Yüzeye göre koordinatları ayarla
    switch (face % 6) {  // 6'ya göre mod alarak taşmaları önlüyoruz
    case 0: // Ön yüz
        return Vec2(u_local, v_local);
    case 1: // Sağ yüz
        return Vec2(v_local, 1.0f - u_local);
    case 2: // Arka yüz
        return Vec2(1.0f - u_local, v_local);
    case 3: // Sol yüz
        return Vec2(1.0f - v_local, 1.0f - u_local);
    case 4: // Üst yüz
        return Vec2(u_local, 1.0f - v_local);
    case 5: // Alt yüz
        return Vec2(u_local, v_local);
    }

    // Bu noktaya asla ulaşılmamalı, ama güvenlik için ekliyoruz
    return uv;
}
void PrincipledBSDF::setTextureTransform(const TextureTransform& transform) {
    textureTransform = transform;
}

bool PrincipledBSDF::clearcoat_scatter(const Ray& r_in, const HitRecord& rec, Vec3& attenuation, Ray& scattered) const {
    Vec3 N = rec.normal;
    Vec3 V = -r_in.direction.normalize();
    
    const float cc_ior = 1.5f;
    float cc_f0 = ((cc_ior - 1.0f) / (cc_ior + 1.0f));
    cc_f0 *= cc_f0;
    
    // Use VNDF sampling to match Vulkan closesthit.rchit behavior
    float cc_rough = rec.surface_override.valid
        ? std::max(rec.surface_override.clearcoat_roughness, 0.001f)
        : std::max(getClearcoatRoughness(), 0.001f);
    float alpha = std::max(cc_rough * cc_rough, 1e-4f);

    // Sample VNDF using Heitz method
    float r1 = Vec3::random_float();
    float r2 = Vec3::random_float();
    // Transform view vector
    Vec3 Vh = Vec3(alpha * V.x, alpha * V.y, V.z).normalize();
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    Vec3 T1;
    if (lensq > 1e-7f) T1 = Vec3(-Vh.y, Vh.x, 0.0f) * (1.0f / std::sqrt(lensq));
    else T1 = Vec3(1.0f, 0.0f, 0.0f);
    Vec3 T2 = Vec3::cross(Vh, T1);

    float r = std::sqrt(r1);
    float phi = 2.0f * M_PI * r2;
    float t1 = r * std::cos(phi);
    float t2 = r * std::sin(phi);
    Vec3 sample = T1 * t1 + T2 * t2 + Vh * std::sqrt(std::max(0.0f, 1.0f - t1 * t1 - t2 * t2));
    Vec3 H = Vec3(alpha * sample.x, alpha * sample.y, std::max(0.0f, sample.z)).normalize();
    Vec3 L = Vec3::reflect(-V, H).normalize();

    if (Vec3::dot(N, L) <= 0.0f) {
        L = Vec3::reflect(-V, N).normalize();
        if (Vec3::dot(N, L) <= 0.0f) return false;
    }

    Vec3 H2 = (V + L).normalize();
    float VdotH = std::max(Vec3::dot(V, H2), 0.001f);
    float NdotL = std::max(Vec3::dot(N, L), 1e-4f);
    float NdotV = std::max(Vec3::dot(N, V), 1e-4f);

    float fresnel = cc_f0 + (1.0f - cc_f0) * std::pow(1.0f - VdotH, 5.0f);

    float k = alpha * 0.5f;
    float G1L = NdotL / (NdotL * (1.0f - k) + k);

    // Iridescent thin-film tint (same OPD/cos model as the GPU bubble/clearcoat path).
    // iridescence=0 → white (plain clearcoat). At grazing the optical path difference
    // grows, cycling the interference hue (oil-slick / beetle-shell / candy paint).
    Vec3 ccTint = Vec3(1.0f, 1.0f, 1.0f);
    float iridescence = std::min(std::max(getClearcoatIridescence(), 0.0f), 1.0f);
    if (iridescence > 1e-3f) {
        float opd = getClearcoatFilmThickness() * (1.0f / std::max(VdotH, 0.15f));
        Vec3 film = Vec3(0.55f + 0.45f * std::cos(opd * 6.2831853f),
                         0.55f + 0.45f * std::cos(opd * 6.2831853f + 2.0944f),
                         0.55f + 0.45f * std::cos(opd * 6.2831853f + 4.18879f));
        ccTint = Vec3(1.0f - iridescence + iridescence * film.x,
                      1.0f - iridescence + iridescence * film.y,
                      1.0f - iridescence + iridescence * film.z);
    }

    // Attenuation is white specular scaled by Fresnel*G1L. Caller compensates for cc_prob.
    attenuation = Vec3(fresnel * G1L, fresnel * G1L, fresnel * G1L) * ccTint;
    scattered = Ray(rec.point + N * 0.001f, L);
    return true;
}

bool PrincipledBSDF::sss_random_walk_scatter(const Ray& r_in, const HitRecord& rec, Vec3& attenuation, Ray& scattered) const {
    Vec3 N = rec.normal;
    Vec3 sss_color = rec.surface_override.valid ? rec.surface_override.subsurface_color : getSubsurfaceColor();
    Vec3 sss_radius = getSubsurfaceRadius();
    float sss_scale = std::max(getSubsurfaceScale(), 0.001f);
    float sss_anisotropy = getSubsurfaceAnisotropy();

    auto compute_sigma_t = [](const Vec3& radius, float scale) {
        Vec3 scaled_radius = radius * scale;
        return Vec3(
            scaled_radius.x > 0.0001f ? 1.0f / scaled_radius.x : 10000.0f,
            scaled_radius.y > 0.0001f ? 1.0f / scaled_radius.y : 10000.0f,
            scaled_radius.z > 0.0001f ? 1.0f / scaled_radius.z : 10000.0f
        );
    };

    Vec3 sigma_t = compute_sigma_t(sss_radius, sss_scale);

    // If random-walk is disabled, perform a single-step SSS exit (GPU parity)
    if (getSssMethod() != 0) {
        float rand_channel = Vec3::random_float();
        float sigma_sample;
        if (rand_channel < 0.333f) sigma_sample = sigma_t.x;
        else if (rand_channel < 0.666f) sigma_sample = sigma_t.y;
        else sigma_sample = sigma_t.z;

        float scatter_dist = -std::log(std::max(Vec3::random_float(), 1e-6f)) / sigma_sample;
        scatter_dist = std::min(scatter_dist, sss_scale * 10.0f);

        Vec3 scatter_dir = sample_henyey_greenstein(-N, sss_anisotropy);

        Vec3 absorb = Vec3(
            std::exp(-sigma_t.x * scatter_dist),
            std::exp(-sigma_t.y * scatter_dist),
            std::exp(-sigma_t.z * scatter_dist)
        );

        Vec3 out_pos = rec.point - N * 0.001f + scatter_dir * scatter_dist;
        scattered = Ray(out_pos, scatter_dir.normalize());
        attenuation = sss_color * absorb;
        return true;
    }

    // Multi-scatter random walk (bounded)
    int maxSteps = getSssWalkMaxSteps();
    if (maxSteps <= 0) maxSteps = 1;
    Vec3 throughput = Vec3(1.0f, 1.0f, 1.0f);
    Vec3 pos = rec.point - N * 0.001f;
    Vec3 dir = sample_henyey_greenstein(-N, sss_anisotropy);

    for (int step = 0; step < maxSteps; ++step) {
        float rand_channel = Vec3::random_float();
        float sigma_sample;
        if (rand_channel < 0.333f) sigma_sample = sigma_t.x;
        else if (rand_channel < 0.666f) sigma_sample = sigma_t.y;
        else sigma_sample = sigma_t.z;

        float scatter_dist = -std::log(std::max(Vec3::random_float(), 1e-6f)) / sigma_sample;
        scatter_dist = std::min(scatter_dist, sss_scale * 10.0f);

        pos = pos + dir * scatter_dist;

        Vec3 absorb = Vec3(
            std::exp(-sigma_t.x * scatter_dist),
            std::exp(-sigma_t.y * scatter_dist),
            std::exp(-sigma_t.z * scatter_dist)
        );
        throughput = throughput * absorb;

        float survive_prob = std::clamp((throughput.x + throughput.y + throughput.z) / 3.0f, 0.01f, 0.99f);
        if (Vec3::random_float() > survive_prob) break;

        if (Vec3::dot(dir, N) > 0.0f) {
            scattered = Ray(pos + N * 0.001f, dir);
            attenuation = sss_color * throughput;
            return true;
        }

        dir = sample_henyey_greenstein(dir, sss_anisotropy);
    }

    // fallback: cosine exit
    Vec3 out_dir = Vec3::random_cosine_direction(N);
    scattered = Ray(pos + N * 0.001f, out_dir);
    attenuation = sss_color * throughput;
    return true;
}

bool PrincipledBSDF::translucent_scatter(const Ray& r_in, const HitRecord& rec, Vec3& attenuation, Ray& scattered) const {
    Vec3 N = rec.normal;
    Vec3 albedo;
    if (rec.surface_override.valid) {
        albedo = rec.surface_override.albedo;
    } else {
        albedo = getPropertyValue(albedoProperty, Vec2(rec.u, rec.v));
    }
    
    Vec3 trans_dir = Vec3::random_cosine_direction(-N);
    
    attenuation = albedo * 0.8f; 
    scattered = Ray(rec.point - N * 0.001f, trans_dir);
    
    return true;
}

// --- Lazy-allocated Material Extension Getters & Setters ---

// Clearcoat
float PrincipledBSDF::getClearcoat() const {
    return clearcoat_ext ? clearcoat_ext->clearcoat : 0.0f;
}
float PrincipledBSDF::getClearcoatRoughness() const {
    return clearcoat_ext ? clearcoat_ext->clearcoatRoughness : 0.03f;
}
float PrincipledBSDF::getClearcoatIridescence() const {
    return clearcoat_ext ? clearcoat_ext->clearcoatIridescence : 0.0f;
}
void PrincipledBSDF::setClearcoatIridescence(float val) {
    if (val > 0.001f) {
        if (!clearcoat_ext) clearcoat_ext = std::make_unique<ClearcoatExtension>();
        clearcoat_ext->clearcoatIridescence = val;
    } else if (clearcoat_ext) {
        clearcoat_ext->clearcoatIridescence = val;
    }
}
float PrincipledBSDF::getClearcoatFilmThickness() const {
    return clearcoat_ext ? clearcoat_ext->clearcoatFilmThickness : 0.55f;
}
void PrincipledBSDF::setClearcoatFilmThickness(float val) {
    if (std::abs(val - 0.55f) > 0.001f) {
        if (!clearcoat_ext) clearcoat_ext = std::make_unique<ClearcoatExtension>();
        clearcoat_ext->clearcoatFilmThickness = val;
    } else if (clearcoat_ext) {
        clearcoat_ext->clearcoatFilmThickness = val;
    }
}

// Subsurface
float PrincipledBSDF::getSubsurface() const {
    return sss_ext ? sss_ext->subsurface : 0.0f;
}
void PrincipledBSDF::setSubsurface(float val) {
    if (val > 0.001f) {
        if (!sss_ext) sss_ext = std::make_unique<SubsurfaceExtension>();
        sss_ext->subsurface = val;
    } else if (sss_ext) {
        sss_ext->subsurface = val;
    }
}
Vec3 PrincipledBSDF::getSubsurfaceColor() const {
    return sss_ext ? sss_ext->subsurfaceColor : Vec3(1.0f, 0.8f, 0.6f);
}
void PrincipledBSDF::setSubsurfaceColor(const Vec3& val) {
    if (!sss_ext) sss_ext = std::make_unique<SubsurfaceExtension>();
    sss_ext->subsurfaceColor = val;
}
Vec3 PrincipledBSDF::getSubsurfaceRadius() const {
    return sss_ext ? sss_ext->subsurfaceRadius : Vec3(1.0f, 0.2f, 0.1f);
}
void PrincipledBSDF::setSubsurfaceRadius(const Vec3& val) {
    if (!sss_ext) sss_ext = std::make_unique<SubsurfaceExtension>();
    sss_ext->subsurfaceRadius = val;
}
float PrincipledBSDF::getSubsurfaceScale() const {
    return sss_ext ? sss_ext->subsurfaceScale : 0.05f;
}
void PrincipledBSDF::setSubsurfaceScale(float val) {
    if (!sss_ext) sss_ext = std::make_unique<SubsurfaceExtension>();
    sss_ext->subsurfaceScale = val;
}
float PrincipledBSDF::getSubsurfaceAnisotropy() const {
    return sss_ext ? sss_ext->subsurfaceAnisotropy : 0.0f;
}
void PrincipledBSDF::setSubsurfaceAnisotropy(float val) {
    if (!sss_ext) sss_ext = std::make_unique<SubsurfaceExtension>();
    sss_ext->subsurfaceAnisotropy = val;
}
float PrincipledBSDF::getSubsurfaceIOR() const {
    return sss_ext ? sss_ext->subsurfaceIOR : 1.4f;
}
void PrincipledBSDF::setSubsurfaceIOR(float val) {
    if (!sss_ext) sss_ext = std::make_unique<SubsurfaceExtension>();
    sss_ext->subsurfaceIOR = val;
}
int PrincipledBSDF::getSssMethod() const {
    return sss_ext ? sss_ext->sssMethod : 0;
}
void PrincipledBSDF::setSssMethod(int val) {
    if (!sss_ext) sss_ext = std::make_unique<SubsurfaceExtension>();
    sss_ext->sssMethod = (val == 1) ? 1 : 0;
}
int PrincipledBSDF::getSssWalkMaxSteps() const {
    return sss_ext ? sss_ext->sssWalkMaxSteps : 64;
}
void PrincipledBSDF::setSssWalkMaxSteps(int val) {
    if (!sss_ext) sss_ext = std::make_unique<SubsurfaceExtension>();
    sss_ext->sssWalkMaxSteps = std::clamp(val, 8, 256);
}

// Resin
float PrincipledBSDF::getTransmissionDensity() const {
    return resin_ext ? resin_ext->transmissionDensity : 0.0f;
}
void PrincipledBSDF::setTransmissionDensity(float val) {
    if (val > 0.001f) {
        if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
        resin_ext->transmissionDensity = val;
    } else if (resin_ext) {
        resin_ext->transmissionDensity = val;
    }
}
Vec3 PrincipledBSDF::getResinColor() const {
    return resin_ext ? resin_ext->resinColor : Vec3(1.0f, 1.0f, 1.0f);
}
void PrincipledBSDF::setResinColor(const Vec3& val) {
    if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
    resin_ext->resinColor = val;
}
float PrincipledBSDF::getResinRoughness() const {
    return resin_ext ? resin_ext->resinRoughness : 0.1f;
}
void PrincipledBSDF::setResinRoughness(float val) {
    if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
    resin_ext->resinRoughness = val;
}
float PrincipledBSDF::getResinInclusion() const {
    return resin_ext ? resin_ext->resinInclusion : 0.0f;
}
void PrincipledBSDF::setResinInclusion(float val) {
    if (val > 0.001f) {
        if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
        resin_ext->resinInclusion = val;
    } else if (resin_ext) {
        resin_ext->resinInclusion = val;
    }
}
float PrincipledBSDF::getResinDirt() const {
    return resin_ext ? resin_ext->resinDirt : 0.0f;
}
void PrincipledBSDF::setResinDirt(float val) {
    if (val > 0.001f) {
        if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
        resin_ext->resinDirt = val;
    } else if (resin_ext) {
        resin_ext->resinDirt = val;
    }
}
float PrincipledBSDF::getResinInclusionScale() const {
    return resin_ext ? resin_ext->resinInclusionScale : 8.0f;
}
void PrincipledBSDF::setResinInclusionScale(float val) {
    if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
    resin_ext->resinInclusionScale = val;
}
Vec3 PrincipledBSDF::getResinDirtColor() const {
    return resin_ext ? resin_ext->resinDirtColor : Vec3(0.18f, 0.14f, 0.10f);
}
void PrincipledBSDF::setResinDirtColor(const Vec3& val) {
    if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
    resin_ext->resinDirtColor = val;
}
float PrincipledBSDF::getResinShard() const {
    return resin_ext ? resin_ext->resinShard : 0.0f;
}
void PrincipledBSDF::setResinShard(float val) {
    if (val > 0.001f) {
        if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
        resin_ext->resinShard = val;
    } else if (resin_ext) {
        resin_ext->resinShard = val;
    }
}
float PrincipledBSDF::getResinShardHue() const {
    return resin_ext ? resin_ext->resinShardHue : -1.0f;
}
void PrincipledBSDF::setResinShardHue(float val) {
    if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
    resin_ext->resinShardHue = val;
}
bool PrincipledBSDF::getResinObjectSpace() const {
    return resin_ext ? resin_ext->resinObjectSpace : true;
}
void PrincipledBSDF::setResinObjectSpace(bool val) {
    if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
    resin_ext->resinObjectSpace = val;
}
int PrincipledBSDF::getDustStyle() const {
    return resin_ext ? resin_ext->dustStyle : 0;
}
void PrincipledBSDF::setDustStyle(int val) {
    if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
    resin_ext->dustStyle = val;
}
Vec3 PrincipledBSDF::getDustColorA() const {
    return resin_ext ? resin_ext->dustColorA : Vec3(1.0f, 1.0f, 1.0f);
}
void PrincipledBSDF::setDustColorA(const Vec3& val) {
    if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
    resin_ext->dustColorA = val;
}
Vec3 PrincipledBSDF::getDustColorB() const {
    return resin_ext ? resin_ext->dustColorB : Vec3(1.0f, 1.0f, 1.0f);
}
void PrincipledBSDF::setDustColorB(const Vec3& val) {
    if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
    resin_ext->dustColorB = val;
}
int PrincipledBSDF::getShardShape() const {
    return resin_ext ? resin_ext->shardShape : 0;
}
void PrincipledBSDF::setShardShape(int val) {
    if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
    resin_ext->shardShape = val;
}
bool PrincipledBSDF::getGlassMarbleVolume() const {
    return resin_ext ? resin_ext->glassMarbleVolume : false;
}
void PrincipledBSDF::setGlassMarbleVolume(bool val) {
    if (val) {
        if (!resin_ext) resin_ext = std::make_unique<ResinExtension>();
        resin_ext->glassMarbleVolume = val;
    } else if (resin_ext) {
        resin_ext->glassMarbleVolume = val;
    }
}

// Bubble
bool PrincipledBSDF::getIsBubble() const {
    return bubble_ext ? bubble_ext->isBubble : false;
}
void PrincipledBSDF::setIsBubble(bool val) {
    if (val) {
        if (!bubble_ext) bubble_ext = std::make_unique<BubbleExtension>();
        bubble_ext->isBubble = val;
    } else if (bubble_ext) {
        bubble_ext->isBubble = val;
    }
}
float PrincipledBSDF::getBubbleIor() const {
    return bubble_ext ? bubble_ext->bubbleIor : 1.33f;
}
void PrincipledBSDF::setBubbleIor(float val) {
    if (!bubble_ext) bubble_ext = std::make_unique<BubbleExtension>();
    bubble_ext->bubbleIor = val;
}
float PrincipledBSDF::getBubbleFilm() const {
    return bubble_ext ? bubble_ext->bubbleFilm : 0.0f;
}
void PrincipledBSDF::setBubbleFilm(float val) {
    if (val > 0.001f) {
        if (!bubble_ext) bubble_ext = std::make_unique<BubbleExtension>();
        bubble_ext->bubbleFilm = val;
    } else if (bubble_ext) {
        bubble_ext->bubbleFilm = val;
    }
}

PrincipledBSDF::PrincipledBSDF(const PrincipledBSDF& other)
    : Material(other)
{
    // Copy base properties
    translucent = other.translucent;
    anisotropic = other.anisotropic;
    transmission = other.transmission;
    coverage = other.coverage;
    sheen = other.sheen;
    sheen_tint = other.sheen_tint;
    surface_deposition = other.surface_deposition;
    anisotropicDirection = other.anisotropicDirection;
    opacityAlpha = other.opacityAlpha;
    micro_detail_strength = other.micro_detail_strength;
    micro_detail_scale = other.micro_detail_scale;
    tile_break_strength = other.tile_break_strength;

    // Deep copy extensions
    if (other.sss_ext) {
        sss_ext = std::make_unique<SubsurfaceExtension>(*other.sss_ext);
    }
    if (other.clearcoat_ext) {
        clearcoat_ext = std::make_unique<ClearcoatExtension>(*other.clearcoat_ext);
    }
    if (other.resin_ext) {
        resin_ext = std::make_unique<ResinExtension>(*other.resin_ext);
    }
    if (other.bubble_ext) {
        bubble_ext = std::make_unique<BubbleExtension>(*other.bubble_ext);
    }
}

PrincipledBSDF& PrincipledBSDF::operator=(const PrincipledBSDF& other) {
    if (this == &other) return *this;

    Material::operator=(other);

    // Copy base properties
    translucent = other.translucent;
    anisotropic = other.anisotropic;
    transmission = other.transmission;
    coverage = other.coverage;
    sheen = other.sheen;
    sheen_tint = other.sheen_tint;
    surface_deposition = other.surface_deposition;
    anisotropicDirection = other.anisotropicDirection;
    opacityAlpha = other.opacityAlpha;
    micro_detail_strength = other.micro_detail_strength;
    micro_detail_scale = other.micro_detail_scale;
    tile_break_strength = other.tile_break_strength;

    // Deep copy extensions
    if (other.sss_ext) {
        sss_ext = std::make_unique<SubsurfaceExtension>(*other.sss_ext);
    } else {
        sss_ext.reset();
    }
    if (other.clearcoat_ext) {
        clearcoat_ext = std::make_unique<ClearcoatExtension>(*other.clearcoat_ext);
    } else {
        clearcoat_ext.reset();
    }
    if (other.resin_ext) {
        resin_ext = std::make_unique<ResinExtension>(*other.resin_ext);
    } else {
        resin_ext.reset();
    }
    if (other.bubble_ext) {
        bubble_ext = std::make_unique<BubbleExtension>(*other.bubble_ext);
    } else {
        bubble_ext.reset();
    }

    return *this;
}

