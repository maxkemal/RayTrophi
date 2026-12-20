#include "Ray.h"
#include "Hittable.h"
#include <cmath>
#include <algorithm>
#include "Dielectric.h"
#include <perlin.h>

namespace {
bool refract_like_optix(const Vec3& uv, const Vec3& n, float eta, Vec3& refracted) {
    Vec3 unit = uv.normalize();
    float cos_theta = std::clamp(Vec3::dot(-unit, n), -1.0f, 1.0f);
    Vec3 r_out_perp = eta * (unit + cos_theta * n);
    float k = 1.0f - r_out_perp.length_squared();
    if (k < 0.0f) {
        return false;
    }
    Vec3 r_out_parallel = -std::sqrt(k) * n;
    refracted = (r_out_perp + r_out_parallel).normalize();
    return true;
}

Vec3 offset_ray_like_optix(const Vec3& p, const Vec3& n) {
    constexpr float origin = 1.0f / 32.0f;
    constexpr float float_scale = 1.0f / 65536.0f;
    constexpr float int_scale = 256.0f;

    float p_val[3] = { p.x, p.y, p.z };
    float n_val[3] = { n.x, n.y, n.z };
    float out[3];

    for (int i = 0; i < 3; ++i) {
        if (std::fabs(p_val[i]) < origin) {
            out[i] = p_val[i] + float_scale * n_val[i];
        } else {
            union { float f; int i; } u;
            u.f = p_val[i];
            int of_i = static_cast<int>(int_scale * n_val[i]);
            u.i += (p_val[i] < 0.0f ? -of_i : of_i);
            out[i] = u.f;
        }
    }

    return Vec3(out[0], out[1], out[2]);
}
}

Dielectric::Dielectric(float index_of_refraction,  const Vec3& color, float caustic_intensity,
     float tint_factor, float roughness, float scratch_density)
    : color(color), caustic_intensity(caustic_intensity), 
    tint_factor(tint_factor), roughness(roughness) {
    // Slightly different IOR for each color channel to simulate dispersion
    ir = Vec3(index_of_refraction,
        index_of_refraction * 1.01f,
        index_of_refraction * 1.02f);
}
float Dielectric::get_opacity(const Vec2& uv) const {
    return 1.0f;  // Dielectric materyal tamamen opak, bu yüzden 1.0 döndür
}

Vec3 Dielectric::getEmission(const Vec2& uv, const Vec3& p, float pointiness, const Vec3& objectOrigin,
                             const float* attribs, const float* objectPos,
                             const Vec3* shadingNormal, const Vec3& viewDir) const {
    return Vec3(0.0f, 0.0, 0.0f);
}
Vec3 Dielectric::calculate_reflected_attenuation(const Vec3& base_color, const Vec3& fresnel_factor) const {
    Vec3 reflected_color = base_color * fresnel_factor;
   // double attenuation_factor = exp(-thickness);
    return apply_tint(reflected_color);  // Renk uygulandı
}
// Kırılan ışığın katkısını hesaplama
Vec3 Dielectric::calculate_refracted_attenuation(const Vec3& base_color, double thickness, const Vec3& fresnel_factor, const Vec3& ior) const {
    // Fresnel hesabından gelen kırılma bileşeni
    Vec3 refracted_color = base_color * (Vec3(1.0f, 1.0, 1.0f) - fresnel_factor);

    // Beer-Lambert yasasına göre zayıflama
    // Malzeme için yaklaşık absorpsiyon katsayısı
    Vec3 absorption_coef(0.1f, 0.08f, 0.12f); // RGB için farklı absorpsiyon değerleri

    // Exponential decay: e^(-absorption * thickness)
    Vec3 attenuation(
        static_cast<float>(exp(-absorption_coef.x * thickness)),
        static_cast<float>(exp(-absorption_coef.y * thickness)),
        static_cast<float>(exp(-absorption_coef.z * thickness))
    );

    return apply_tint(refracted_color * attenuation);
}
Vec3 Dielectric::apply_scratches(const Vec3& color, const Vec3& point) const {
    if (scratch_density <= 0.0f) return color;

    static Perlin noise; // Static olarak tanımlayarak her seferinde yeni instance oluşturmasını önlüyoruz

    // Scale faktörlerini ayarla
    float base_scale = 20.0f;
    Vec3 scaled_point = point * base_scale;

    // Farklı frekanslarda noise ve turbulence kullan
    float noise_val = noise.noise(scaled_point);
    float turb_val = noise.turb(scaled_point * 2.0f, 4); // Daha detaylı çizikler için turbulence

    // Çiziklerin yönünü belirle
    Vec3 direction_point = point * 0.1f; // Daha geniş ölçekte yön değişimi için
    float angle = noise.noise(direction_point) * M_PI;
    Vec3 scratch_direction(std::cos(angle), std::sin(angle), 0.0f);

    // Ana scratch pattern'i oluştur
    float pattern = std::abs(noise_val) * 0.5f + std::abs(turb_val) * 0.5f;

    // Scratch threshold'u scratch_density'e göre ayarla
    float scratch_threshold = 1.0f - scratch_density;

    // Scratch efektinin gücünü hesapla
    float scratch_strength = 0.0f;
    if (pattern > scratch_threshold) {
        scratch_strength = (pattern - scratch_threshold) / (1.0f - scratch_threshold);

        // Non-linear scratch effect için üstel fonksiyon
        scratch_strength = std::pow(scratch_strength, 1.5f);

        // Yöne bağlı faktörü ekle
        float directional_factor = std::abs(Vec3::dot(
            scratch_direction,
            Vec3(point.x, point.y, 0.0f).normalize()
        ));
        scratch_strength *= (0.7f + 0.3f * directional_factor);

        // Turbulence ile detay ekle
        scratch_strength *= (1.0f + 0.2f * turb_val);
    }

    // Scratch rengi için temel beyaz highlight
    Vec3 scratch_color(1.0f, 1.0, 1.0f);

    // Derinlik etkisi için scratch rengini hafifçe karart
    scratch_color = scratch_color * (0.9f + 0.1f * pattern);

    // Final renk karışımını hesapla
    Vec3 final_color = color * (1.0f - scratch_strength * 0.4f) +
        scratch_color * scratch_strength * 0.4f;

    // Hafif kontrast ayarı
    final_color = Vec3(
        std::pow(final_color.x, 1.05f),
        std::pow(final_color.y, 1.05f),
        std::pow(final_color.z, 1.05f)
    );

    return Vec3::clamp(final_color, 0.0f, 1.0f);
}
bool Dielectric::scatter(const Ray& r_in, const HitRecord& rec, Vec3& attenuation, Ray& scattered, bool& is_specular) const {
    is_specular = true;
    Vec3 unit_direction = r_in.direction.normalize();
    Vec3 macro_normal = rec.interpolated_normal.normalize();

    float cos_theta = fmin(Vec3::dot(-unit_direction, macro_normal), 1.0f);
    float sin_theta = sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
    float refract_ratio = rec.front_face ? (1.0f / ir[1]) : ir[1];
    bool cannot_refract = sin_theta * refract_ratio > 1.0f;
    float reflect_prob = reflectance(cos_theta, ir[1]);

    Vec3 micro_normal = macro_normal;
    float alpha = roughness * roughness;
    float r1 = Vec3::random_float();
    float r2 = Vec3::random_float();
    float phi = 2.0f * 3.14159265f * r1;
    float cos_theta_h = std::sqrt((1.0f - r2) / std::max(1.0f + (alpha * alpha - 1.0f) * r2, 1e-7f));
    float sin_theta_h = std::sqrt(std::max(0.0f, 1.0f - cos_theta_h * cos_theta_h));
    Vec3 h_local(sin_theta_h * std::cos(phi), sin_theta_h * std::sin(phi), cos_theta_h);
    
    Vec3 up = (std::abs(macro_normal.z) < 0.999f) ? Vec3(0, 0, 1) : Vec3(1, 0, 0);
    Vec3 tX = Vec3::cross(up, macro_normal).normalize();
    Vec3 tY = Vec3::cross(macro_normal, tX);
    if (roughness >= 0.01f) {
        micro_normal = (tX * h_local.x + tY * h_local.y + macro_normal * h_local.z).normalize();
    }

    bool do_reflect = cannot_refract || (Vec3::random_float() < reflect_prob);

    // ── Spectral dispersion: ONLY the refracted lobe disperses (GPU backend parity —
    // the mirror lobe is wavelength-independent). Channel is picked ONCE per path and
    // travels on the Ray so the exit interface refracts with the same channel IOR.
    // Selection collapses attenuation to one channel ×3; blue bends more than red.
    int  disp_out_ch = r_in.dispersion_channel;   // 0 = unset, 1/2/3 = R/G/B
    Vec3 disp_sel(1.0f, 1.0f, 1.0f);
    if (!do_reflect && dispersion > 1e-3f) {
        int ch = disp_out_ch - 1;
        if (ch < 0) {
            ch = std::min(static_cast<int>(Vec3::random_float() * 3.0f), 2);
            disp_sel = Vec3(ch == 0 ? 3.0f : 0.0f,
                            ch == 1 ? 3.0f : 0.0f,
                            ch == 2 ? 3.0f : 0.0f);
            disp_out_ch = ch + 1;
        }
        float iorCh  = ir[1];
        float spread = (iorCh - 1.0f) * dispersion * 0.06f;  // half of total F–C spread
        iorCh += (ch == 0) ? -spread : ((ch == 2) ? spread : 0.0f);
        refract_ratio = rec.front_face ? (1.0f / iorCh) : iorCh;
    }

    Vec3 direction;
    Vec3 offset_dir;
    if (do_reflect) {
        direction = Vec3::reflect(unit_direction, micro_normal).normalize();
        attenuation = Vec3(1.0f, 1.0f, 1.0f);
        offset_dir = macro_normal;
    } else {
        bool refracted_success = refract_like_optix(unit_direction, micro_normal, refract_ratio, direction);
        if (!refracted_success || Vec3::dot(direction, macro_normal) >= 0.0f) {
            direction = Vec3::reflect(unit_direction, macro_normal).normalize();
            attenuation = Vec3(1.0f, 1.0f, 1.0f);
            offset_dir = macro_normal;
        } else {
            float cosInside = std::max(std::abs(Vec3::dot(direction.normalize(), -macro_normal)), 0.05f);
            float thickness = 0.65f / cosInside;
            Vec3 clampedColor = Vec3::clamp(color, 0.0f, 1.0f);
            Vec3 absorption(
                (1.0f - clampedColor.x) * thickness,
                (1.0f - clampedColor.y) * thickness,
                (1.0f - clampedColor.z) * thickness
            );
            attenuation = Vec3(
                std::exp(-absorption.x),
                std::exp(-absorption.y),
                std::exp(-absorption.z)
            );
            offset_dir = -macro_normal;
        }
    }

    scattered = Ray(offset_ray_like_optix(rec.point, offset_dir), direction.normalize());
    scattered.dispersion_channel = disp_out_ch;
    attenuation = attenuation * disp_sel;

    return true;
}


float Dielectric::getIndexOfRefraction() const {
    return ir[1];  // Return the green channel IOR as an average
}

Vec3 Dielectric::fresnel(const Vec3& incident, const Vec3& normal, const Vec3& ir_values) const {
    float cos_i = std::clamp(Vec3::dot(-incident, normal), -1.0f, 1.0f);

    // Havadan cama mı, camdan havaya mı?
    float eta_i = 1.0f, eta_t = ir_values[1];
    if (cos_i > 0.0f) std::swap(eta_i, eta_t);

    float sin_t2 = (eta_i / eta_t) * (eta_i / eta_t) * (1.0f - cos_i * cos_i);
    if (sin_t2 > 1.0f) return Vec3(1.0f, 1.0f, 1.0f);  // Tam yansıma

    float cos_t = sqrt(1.0f - sin_t2);

    float r0_r = ((ir_values[0] - eta_i) / (ir_values[0] + eta_i)) * ((ir_values[0] - eta_i) / (ir_values[0] + eta_i));
    float fr_r = r0_r + (1.0f - r0_r) * pow(1.0f - fabs(cos_i), 3.0f);

    float r0_g = ((ir_values[1] - eta_i) / (ir_values[1] + eta_i)) * ((ir_values[1] - eta_i) / (ir_values[1] + eta_i));
    float fr_g = r0_g + (1.0f - r0_g) * pow(1.0f - fabs(cos_i), 3.0f);

    float r0_b = ((ir_values[2] - eta_i) / (ir_values[2] + eta_i)) * ((ir_values[2] - eta_i) / (ir_values[2] + eta_i));
    float fr_b = r0_b + (1.0f - r0_b) * pow(1.0f - fabs(cos_i), 3.0f);

    return Vec3(fr_r, fr_g, fr_b);
}

// calculate_caustic function removed for True Caustics Path Tracing

Vec3 Dielectric::apply_tint(const Vec3& color) const {   
    return color *(1.0f - tint_factor) + color * tint_factor;
}

Vec3 Dielectric::apply_roughness(const Vec3& dir, const Vec3& normal) const {
    float rough_factor = roughness * roughness; // Roughness karesi daha doğru sonuç verir
    if (rough_factor == 0.0f) return dir; // Pürüzsüzse yön değiştirme

    // Rastgele küçük bir yön sapması ekleyelim
    Vec3 random_vec = Vec3::random_unit_vector() * rough_factor;
    Vec3 perturbed_dir = (dir + random_vec).normalize();

    return perturbed_dir;
}

float Dielectric::calculate_attenuation(float distance) const {
    const float absorption_coefficient = 0.01f;  // Daha düşük absorpsiyon
    return std::exp(-absorption_coefficient * distance);
}

float Dielectric::reflectance(float cosine, float ref_idx) {
    float r0 = (1.0f - ref_idx) / (1.0f + ref_idx);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * std::pow(1.0f - cosine, 5.0f);
}


