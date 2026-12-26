// Three affine rows per joint. Positions and bind normals share the same four reads.
mat3x4 faunaBone(FaunaTable t, uint at) {
    return mat3x4(uintBitsToFloat(uvec4(t.data[at], t.data[at+1], t.data[at+2], t.data[at+3])),
                  uintBitsToFloat(uvec4(t.data[at+4], t.data[at+5], t.data[at+6], t.data[at+7])),
                  uintBitsToFloat(uvec4(t.data[at+8], t.data[at+9], t.data[at+10], t.data[at+11])));
}

void skinKey(FaunaTable t, uint first, uint frame, uvec4 ids, vec4 weights,
             vec4 point, vec3 normal, out vec3 p, out vec3 n) {
    p = vec3(0);
    n = vec3(0);
    for (int j = 0; j < 4; ++j) {
        if (weights[j] == 0.0) break;
        mat3x4 rows = faunaBone(t, first + (frame + ids[j]) * 12u);
        p += (point * rows) * weights[j];
        mat3 linear = mat3(rows);
        n += (inverse(linear) * normal) * weights[j];
    }
    n = normalize(n);
}

void skinPair(FaunaTable t, uint vertex, uint frames, float fraction, out vec3 p, out vec3 n) {
    uint base = t.poses & 0x3fffffffu;
    uint joints = t.data[base];
    uint first = base + 2u + t.vertices * 12u;
    uint at = base + 2u + vertex * 12u;
    vec4 point = vec4(faunaRead3(t, at), 1);
    vec3 normal = faunaRead3(t, at+3);
    uint a = t.data[at+6], b = t.data[at+7];
    uvec4 ids = uvec4(a & 65535u, a >> 16, b & 65535u, b >> 16);
    vec4 w = uintBitsToFloat(uvec4(t.data[at+8], t.data[at+9], t.data[at+10], t.data[at+11]));
    skinKey(t, first, (frames & 65535u) * joints, ids, w, point, normal, p, n);
    if (fraction > 0.0) {
        vec3 q, m;
        skinKey(t, first, (frames >> 16) * joints, ids, w, point, normal, q, m);
        p = mix(p, q, fraction);
        n = mix(n, m, fraction);
    }
}
