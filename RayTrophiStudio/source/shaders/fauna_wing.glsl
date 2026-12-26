// Diffuse transmission through a thin membrane. Both paths supply the
// incident radiance, visibility, back-facing cosine and Lambert factor.
vec3 wingTransmission(vec3 albedo, float mask, float elevation) {
    return albedo * (0.65 * mask * smoothstep(0.0, 0.06, elevation));
}
