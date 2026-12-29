// Geometric surface reconstruction from this frame's coverage depth, in FULL
// resolution pixel coordinates.
// Prefer the closer-depth neighbor to avoid crossing silhouette edges.
bool giPosition(ivec2 p, out vec3 world, out float depth) {
    world = vec3(0); depth = 1.0;
    if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, ivec2(pc.full.xy)))) return false;
    depth = texelFetch(giDepth, p, 0).r;
    if (depth >= 1.0) return false;
    vec2 ndc = (vec2(p) + 0.5) / vec2(pc.full.xy) * 2.0 - 1.0;
    vec4 h = pc.invViewProj * vec4(ndc, depth, 1.0);
    if (abs(h.w) < 1e-12) return false;
    world = h.xyz / h.w;
    return !any(isnan(world)) && !any(isinf(world));
}
bool giSurface(ivec2 p, out vec3 world, out vec3 normal, out float depth, out float bias) {
    normal = vec3(0); bias = 0.02;
    if (!giPosition(p, world, depth)) return false;
    vec3 a,b,c,d; float za,zb,zc,zd;
    bool va=giPosition(p+ivec2(-1,0),a,za), vb=giPosition(p+ivec2(1,0),b,zb);
    bool vc=giPosition(p+ivec2(0,-1),c,zc), vd=giPosition(p+ivec2(0,1),d,zd);
    if ((!va&&!vb)||(!vc&&!vd)) return false;
    vec3 dx = va && (!vb || abs(za-depth)<abs(zb-depth)) ? world-a : b-world;
    vec3 dy = vc && (!vd || abs(zc-depth)<abs(zd-depth)) ? world-c : d-world;
    vec3 n=cross(dx,dy);
    if (dot(n,n)<1e-16) return false;
    normal=normalize(n);
    vec2 ndc=(vec2(p)+0.5)/vec2(pc.full.xy)*2.0-1.0;
    vec4 h=pc.invViewProj*vec4(ndc,max(depth-1e-6,0.0),1.0);
    if (abs(h.w)<1e-12) return false;
    vec3 towardCamera=h.xyz/h.w-world;
    if (dot(normal,towardCamera)<0.0) normal=-normal;
    bias=max(0.02,length(towardCamera)*3.0);
    return true;
}
// The full-res pixel a trace texel stands for. At half resolution the choice is a
// fixed checkerboard of nearest and farthest depth inside the 2x2 block, so a
// thin blade and the ground behind it both keep texels of their own.
ivec2 giSourcePixel(ivec2 g) {
    int scale = int(pc.full.z);
    if (scale <= 1) return g;
    // Both phases need foreground and background representatives.
    bool nearest = ((g.x + (g.y >> 1)) & 1) == 0;
    ivec2 best = min(g * scale, ivec2(pc.full.xy) - 1);
    float bestZ = nearest ? 2.0 : -1.0;
    for (int y = 0; y < scale; ++y) for (int x = 0; x < scale; ++x) {
        ivec2 q = min(g * scale + ivec2(x, y), ivec2(pc.full.xy) - 1);
        float z = texelFetch(giDepth, q, 0).r;
        if (z >= 1.0) continue;
        if (nearest ? z < bestZ : z > bestZ) { bestZ = z; best = q; }
    }
    return best;
}
