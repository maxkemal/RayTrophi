// Per-species BDA. Offsets refer to the first atlas word after vertex metadata.
layout(buffer_reference, std430, buffer_reference_align=4) readonly buffer CoatTable {
    uint header[6];
    uint data[];
};

int coatWrap(int i, int size, uint mode) {
    if (mode == 33071u) return clamp(i, 0, size - 1);
    int period = mode == 33648u ? size * 2 : size;
    int j = (i % period + period) % period;
    return j < size ? j : period - 1 - j;
}

vec3 coatTexel(CoatTable t, uint start, ivec2 size, ivec2 pos, uvec2 wrap, bool srgb) {
    int x = coatWrap(pos.x, size.x, wrap.x);
    int y = coatWrap(pos.y, size.y, wrap.y);
    vec3 c = unpackUnorm4x8(t.data[start + uint(y * size.x + x)]).rgb;
    if (!srgb) return c;
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c,vec3(0.04045)));
}

vec3 coatBilinear(CoatTable t, uint map, vec2 uv, int level, bool srgb) {
    ivec2 size = max(ivec2(1), ivec2(t.data[map], t.data[map+1]) >> level);
    uint start = t.header[0] + t.data[map+5+level];
    uvec2 wrap = uvec2(t.data[map+3], t.data[map+4]);
    vec2 f = uv * vec2(size) - 0.5;
    ivec2 p = ivec2(floor(f));
    vec2 w = fract(f);
    return mix(mix(coatTexel(t,start,size,p,wrap,srgb), coatTexel(t,start,size,p+ivec2(1,0),wrap,srgb),w.x),
               mix(coatTexel(t,start,size,p+ivec2(0,1),wrap,srgb),
                   coatTexel(t,start,size,p+ivec2(1,1),wrap,srgb),w.x),w.y);
}

vec3 coatSample(CoatTable t, uint slot, vec2 uv, vec2 dx, vec2 dy, bool srgb) {
    uint map = t.header[0] + (t.data[slot] & 0x7fffffffu);
    vec2 size = vec2(t.data[map], t.data[map+1]);
    float span = max(length(dx * size), length(dy * size));
    float level = min(log2(max(1.0, span)), float(t.data[map+2]));
    return mix(coatBilinear(t,map,uv,int(level),srgb), coatBilinear(t,map,uv,int(ceil(level)),srgb),
               fract(level));
}

void coatShade(CoatTable t, uint block, vec2 uv, vec2 dx, vec2 dy,
               vec3 edgeA, vec3 edgeB, vec2 a, vec2 b, inout vec3 albedo, inout vec3 n) {
    uint slot = t.header[0] + block;
    if (t.data[slot] != 0u) {
        vec3 factor = uintBitsToFloat(uvec3(t.data[slot+2],t.data[slot+3],t.data[slot+4]));
        albedo = coatSample(t,slot,uv,dx,dy,true) * factor;
    }
    float det = a.x*b.y - a.y*b.x;
    if (t.data[slot+1] == 0u || abs(det) < 1e-14) return;
    vec3 s = (edgeA*b.y - edgeB*a.y) / det;
    vec3 tangent = s - dot(s,n)*n;
    if (dot(tangent,tangent) < 1e-12) return;
    tangent = normalize(tangent);
    vec3 bitangent = cross(n,tangent);
    bitangent *= sign(dot(bitangent,(edgeB*a.x - edgeA*b.x) / det));
    vec3 m = coatSample(t,slot+1,uv,dx,dy,false) * 2.0 - 1.0;
    m.xy *= uintBitsToFloat(t.data[slot+5]);
    vec3 mapped = mat3(tangent,bitangent,n)*m;
    if (dot(mapped,mapped) > 1e-10) n = normalize(mapped);
}
