// Windows offline texture bake. One thread owns one compressed 4x4 block.
cbuffer Bake : register(b0) {
    uint width;
    uint height;
    uint channels;
    uint retry;
};
Texture2D<uint2> scalarSource : register(t0);
Texture2D<float4> colorSource : register(t1);
Texture2D<float4> firstBC7 : register(t2);
Texture2D<float4> secondBC7 : register(t3);
RWByteAddressBuffer outputBytes : register(u0);

// In either endpoint ordering, fit the closest interpolant and refine both
// endpoints by solving the two-variable least squares system for fixed indices.
void fit(uint values[16], uint valid, float2 initial, bool six,
         inout uint bestError, inout uint2 bestBits) {
    float2 endpoints = initial;
    uint steps = six ? 5 : 7;
    [loop] for (uint iteration = 0; iteration < 5; ++iteration) {
        int2 e = int2(round(clamp(endpoints, 0.0, 255.0)));
        if (six ? (e.x > e.y) : (e.x <= e.y)) break;
        float scale = float(steps) / (e.y == e.x ? 1.0 : float(e.y - e.x));
        uint2 bits = uint2(uint(e.x) | (uint(e.y) << 8), 0);
        uint error = 0;
        float3 gram = 0;
        float2 rhs = 0;
        [loop] for (uint i = 0; i < 16; ++i) {
            int v = int(values[i]);
            int k = int(round(clamp((v - e.x) * scale, 0.0, float(steps))));
            int a = int(steps) - k;
            int delta = v * int(steps) - (a * e.x + k * e.y);
            uint index = k == 0 ? 0 : (k == int(steps) ? 1 : uint(k + 1));
            if (six && min(v, 255 - v) * 5 < abs(delta)) {
                index = v < 128 ? 6 : 7;
                delta = (v < 128 ? v : v - 255) * 5;
            }
            if (valid & (1u << i)) {
                // Equal scale for the two palettes (LCM 35).
                int d = delta * (six ? 7 : 5);
                error += uint(d * d);
                if (!six || index < 6) {
                    gram += float3(a * a, a * k, k * k);
                    rhs += float2(a, k) * (v * int(steps));
                }
            }
            uint shift = 16 + i * 3;
            if (shift < 32) bits.x |= index << shift;
            if (shift == 31) bits.y |= index >> 1;
            if (shift >= 32) bits.y |= index << (shift - 32);
        }
        if (error < bestError) {
            bestError = error;
            bestBits = bits;
        }
        float det = gram.x * gram.z - gram.y * gram.y;
        if (det <= 0 || bestError == 0) break;
        float2 next = float2(gram.z * rhs.x - gram.y * rhs.y,
                             gram.x * rhs.y - gram.y * rhs.x) / det;
        if (all(round(next) == float2(e))) break;
        endpoints = next;
    }
}

uint2 encode(uint2 origin, uint component) {
    uint values[16];
    uint lo = 255, hi = 0, innerLo = 255, innerHi = 0, valid = 0;
    [unroll] for (uint i = 0; i < 16; ++i) {
        uint2 p = origin + uint2(i % 4, i / 4);
        uint2 size = uint2(width, height);
        if (all(p < size)) valid |= 1u << i;
        uint v = scalarSource.Load(int3(min(p, size - 1), 0))[component];
        values[i] = v;
        lo = min(lo, v);
        hi = max(hi, v);
        if (v > 0 && v < 255) {
            innerLo = min(innerLo, v);
            innerHi = max(innerHi, v);
        }
    }
    if (lo == hi) return uint2(lo | (hi << 8), 0);
    uint2 bits = 0;
    uint error = 0xffffffffu;
    fit(values, valid, float2(hi, lo), false, error, bits);
    if (error && innerLo <= innerHi) {
        fit(values, valid, float2(innerLo, innerHi), true, error, bits);
    }
    if (error) {
        float inset = (hi - lo) / 16.0;
        fit(values, valid, float2(hi - inset, lo + inset), false, error, bits);
    }
    return bits;
}

// Compare hardware-decoded BC7 blocks in byte space, even for sRGB DDS.
// Layout per block: RGB SSE, alpha SSE, maximum alpha error, selected candidate.
uint3 measure(uint2 origin, bool alternate) {
    uint3 error = 0;
    [unroll] for (uint i = 0; i < 16; ++i) {
        int3 p = int3(origin + uint2(i % 4, i / 4), 0);
        float4 decoded = alternate ? secondBC7.Load(p) : firstBC7.Load(p);
        int4 diff = int4(round(colorSource.Load(p) * 255)) - int4(round(decoded * 255));
        error.x += uint(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z);
        error.y += uint(diff.w * diff.w);
        error.z = max(error.z, uint(abs(diff.w)));
    }
    return error;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 origin = id.xy * 4;
    if (origin.x >= width || origin.y >= height) return;
    uint block = id.y * ((width + 3) / 4) + id.x;
    if (channels == 4) {
        uint3 a = measure(origin, false);
        uint3 b = retry ? measure(origin, true) : a;
        bool useB = (a.z > 32 && b.z <= 32) ||
            ((a.z > 32) == (b.z > 32) && b.x + 19 * b.y < a.x + 19 * a.y);
        outputBytes.Store4(block * 16, uint4(useB ? b : a, useB ? 1 : 0));
    } else {
        uint offset = block * channels * 8;
        outputBytes.Store2(offset, encode(origin, 0));
        if (channels == 2) outputBytes.Store2(offset + 8, encode(origin, 1));
    }
}
