// Three unit-box distance fields in RGB. All use the same flat condensation
// plane. The empty side margins allow adjacent cells to choose different
// profiles and orientations without sampling a neighbour's surface.
float cumulusDome(vec3 p, vec3 centre, vec3 radii) {
    return (length((p - centre) / radii) - 1.0) * min(radii.x, min(radii.y, radii.z));
}

float cumulusBody(vec3 p, float rise, float lean) {
    float d = cumulusDome(p, vec3(0.0, 0.095, 0.0), vec3(0.425, 0.235, 0.365));
    // Overlapping ascending thermals, with a lower shoulder opposite the summit.
    d = smin(d, cumulusDome(p, vec3(-0.19, 0.27, 0.02),
                           vec3(0.218, 0.235, 0.225)), 0.055);
    d = smin(d, cumulusDome(p, vec3(0.20, 0.25, 0.115),
                           vec3(0.202, 0.195, 0.185)), 0.045);
    d = smin(d, cumulusDome(p, vec3(0.005, rise * 0.48, -0.04),
                           vec3(0.265, rise * 0.43, 0.25)), 0.065);
    d = smin(d, length(p - vec3(lean, rise - 0.17, -0.07)) - 0.17, 0.04);
    d = smin(d, length(p - vec3(lean - 0.125, rise - 0.245, 0.065)) - 0.143, 0.032);
    d = smin(d, length(p - vec3(lean + 0.115, rise - 0.265, 0.055)) - 0.13, 0.03);
    d = smin(d, length(p - vec3(-0.085, rise * 0.48, 0.18)) - 0.143, 0.035);
    d = smin(d, length(p - vec3(0.14, rise * 0.55, -0.215)) - 0.126, 0.035);
    return max(d, -p.y);
}

vec4 cumulusLibrary(vec3 uvw) {
    vec3 p = uvw - vec3(0.5, 0.0, 0.5);
    return vec4(cumulusBody(p, 0.59, -0.14),
                cumulusBody(p, 0.79, 0.135),
                cumulusBody(p, 0.975, -0.045), -1.0);
}
