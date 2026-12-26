// Include after fauna_atlas.glsl. Alpha is linear even for an sRGB base map.
float membraneTap(CoatTable t, uint start, ivec2 size, ivec2 p, uvec2 wrap) {
    int x = coatWrap(p.x, size.x, wrap.x);
    int y = coatWrap(p.y, size.y, wrap.y);
    return float(t.data[start + uint(y * size.x + x)] >> 24u) / 255.0;
}

float membraneLevel(CoatTable t, uint map, vec2 uv, int level) {
    ivec2 size = max(ivec2(1), ivec2(t.data[map], t.data[map+1]) >> level);
    uint start = t.header[0] + t.data[map+5+level];
    uvec2 wrap = uvec2(t.data[map+3], t.data[map+4]);
    vec2 f = uv * vec2(size) - 0.5;
    ivec2 p = ivec2(floor(f));
    vec2 w = fract(f);
    float a = membraneTap(t, start, size, p, wrap);
    float b = membraneTap(t, start, size, p + ivec2(1,0), wrap);
    float c = membraneTap(t, start, size, p + ivec2(0,1), wrap);
    float d = membraneTap(t, start, size, p + ivec2(1,1), wrap);
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

float membraneAlpha(CoatTable t, uint block, vec2 uv, vec2 dx, vec2 dy) {
    uint raw = t.data[t.header[0] + block];
    if ((raw & 0x80000000u) == 0u) return 1.0;
    uint map = t.header[0] + (raw & 0x7fffffffu);
    vec2 size = vec2(t.data[map], t.data[map+1]);
    float span = max(length(dx * size), length(dy * size));
    float level = min(log2(max(1.0, span)), float(t.data[map+2]));
    return mix(membraneLevel(t, map, uv, int(level)),
               membraneLevel(t, map, uv, int(ceil(level))), fract(level));
}

// Scramble each layer independently. A 64-frame cycle for temporal resolve,
// phase zero for the static shadow atlas and non-temporal views.
float membraneNoise(uvec2 pixel, uint phase, uint layer) {
    uint v = pixel.x * 1973u + pixel.y * 9277u + layer * 26699u;
    v = v * 747796405u + 2891336453u;
    uint word = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    uint bits = (word >> 22u) ^ word;
    return fract(float(bits >> 8u) * (1.0 / 16777216.0) + float((phase * 39u) & 63u) / 64.0);
}
