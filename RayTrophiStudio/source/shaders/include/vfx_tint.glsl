// Energy materials reserve the seed's low byte for animation. Bit 31 is
// outside the legacy 24-bit seed range, so old presets keep their palette.
vec3 energyColor(vec3 source) {
    uint packedColor = fx.control.y;
    if ((packedColor & 0x80000000u) == 0u) return source;
    vec3 tint = vec3((uvec3(packedColor) >> uvec3(8, 15, 22)) & uvec3(127)) / 127.0;
    float peak = max(source.r, max(source.g, source.b));
    float core = min(source.r, min(source.g, source.b));
    return tint * (peak - core) + core * sqrt(tint);
}
