// RTVFX003: three strips, each with four XY tiles per array layer.
// The eight Z samples stay fixed in world space as the camera moves.
vec4 volumeSlice(vec2 xy, int z, int column, int frame) {
    float tile = float(textureSize(burstCache, 0).y / 2);
    vec2 uv = clamp(xy, vec2(.5 / tile), vec2(1.0 - .5 / tile));
    vec2 cell = vec2(2 * column + (z & 1), (z >> 1) & 1);
    float columns = (fx.control.z & 16384u) != 0u ? 2.0 : 6.0;
    vec3 coord = vec3((cell + uv) / vec2(columns, 2), frame * 2 + (z >> 2));
    return textureLod(burstCache, coord, 0.0);
}

vec4 volumeFrame(vec3 uvw, int column, int frame) {
    float z = clamp(uvw.z * 8.0 - .5, 0.0, 7.0);
    int lo = int(z);
    return mix(volumeSlice(uvw.xy, lo, column, frame),
               volumeSlice(uvw.xy, min(7, lo + 1), column, frame), fract(z));
}

vec4 cachedVolume(vec3 offset, vec3 ray, float radius, float sceneT) {
    uint kind = fx.control.x;
    bool burst = kind == BURST;
    float age = clamp(phase(), 0.0, 1.0);
    float period = kind == FIRE ? 1.6 : (kind == SMOKE ? 3.2 : 2.4);
    float seed = fract(float(fx.control.y % 4096u) * .61803399);
    float f = burst ? age * 47.0 : fract(fx.eyeAge.w / period + seed) * 32.0;
    int first = burst ? int(f) : 48 + int(f);
    int next = burst ? min(first + 1, 47) : 48 + ((int(f) + 1) % 32);
    int column = burst ? int(fx.control.y % 3u) : (kind == FIRE ? 0 : (kind == SMOKE ? 1 : 2));
    bool clip = (fx.control.z & 16384u) != 0u;
    if (clip) {
        int frames = textureSize(burstCache, 0).z / 2;
        bool looped = (fx.control.z & 32768u) != 0u;
        f = float(fx.control.y >> 16u) / 65535.0 * float(looped ? frames : frames-1);
        first = int(f) % frames;
        next = looped ? (first + 1) % frames : min(first + 1, frames - 1);
        column = 0;
    }
    vec3 inv = 1.0 / mix(ray, vec3(1e-7), lessThan(abs(ray), vec3(1e-7)));
    vec3 a = (-radius-offset) * inv;
    vec3 b = (radius-offset) * inv;
    vec3 lo = min(a,b), hi = max(a,b);
    float start = max(0.0, max(lo.x, max(lo.y, lo.z)));
    float end = min(sceneT, min(hi.x, min(hi.y, hi.z)));
    if (end <= start) return vec4(0);
    int count = (fx.control.z & 255u) >= 24u ? 16 : 10;
    float stride = (end - start) / float(count);
    vec3 key = normalize(unpackUnorm4x8(fx.control.w).xyz * 2.0 - 1.0);
    float option = float((fx.control.z >> 16u) & 255u) / 255.0;
    float burn = burst ? 1.0 - smoothstep(.21, .55, age) : 1.0;
    float ash = burst ? .28 * smoothstep(.08, .32, age) : 0.0;
    float fade = burst ? smoothstep(0.0,.012,age)*(1.0-smoothstep(.46,1.0,age))
                       : smoothstep(0.0,.085,age)*(1.0-smoothstep(.70,1.0,age));
    float rise = kind == FIRE ? 1.65 : (kind == STEAM ? 1.35 : .56);
    float head = kind == FIRE ? min(1.0,.15 + fx.eyeAge.w*1.65)
                              : min(1.1,.14 + fx.eyeAge.w*rise*.88);
    float reach = option * smoothstep(0.0,.85,fx.eyeAge.w);
    // Match the live field's loss of thin fringes during cooling.
    float cooling = burst ? smoothstep(.34,.57,age) : 0.0;
    float tail = burst ? smoothstep(.62,.88,age) : 0.0;
    // Analytic UV displacement per frame from loop_fields.py. Its image V
    // points down, whereas volume Y points up. Keep this out of BC7 blocks.
    float cycle = floor(f) * (6.2831853 / 32.0);
    vec2 flow = kind == FIRE ? vec2(.003 + .001 * cos(cycle), .010)
              : kind == SMOKE ? vec2(.004, .006)
              : kind == STEAM ? vec2(.002, -.0015) : vec2(0);
    vec4 sum = vec4(0);
    for (int i = 0; i < count; ++i) {
        vec3 p = (offset + ray * (start + (float(i) + .5) * stride)) / radius;
        float orientation = dot(key, p) * inversesqrt(max(dot(p,p), 1e-6));
        float edge = 1.0 - smoothstep(.85, 1.0, max(abs(p.x), max(abs(p.y), abs(p.z))));
        float height = .5 + .5*p.y;
        float transit = min(fx.eyeAge.w, 2.0*height/rise);
        p -= clamp(fx.windLife.xyz * transit / radius, vec3(-.65), vec3(.65));
        if (!clip && burst) {
            float liveRoot = .55 * age - .22 - .44 * exp(-10.0 * age);
            p.y += -.66 + 2.06 * age - 1.08 * age * age - liveRoot;
            p.xz /= 1.0 + .095 * cooling - .18 * tail;
            if ((fx.control.y & 1u) != 0u) p.x = -p.x;
        } else if (!clip && kind == FIRE) {
            p.xz /= vec2(.56 + .79*reach, 1.0);
        }
        if (any(greaterThan(abs(p), vec3(1)))) continue;
        vec3 uvw = .5 + .5 * p;
        vec3 drift = vec3(flow, 0);
        if (kind == FIRE) drift.y += .004 * uvw.y;
        if (clip) drift = vec3(0);
        vec4 field = mix(volumeFrame(uvw - drift * fract(f), column, first),
                         volumeFrame(uvw + drift * (1.0 - fract(f)), column, next), fract(f));
        if (field.r < .005) continue;
        vec3 material = clamp(field.gba / field.r, 0.0, 1.0);
        float light = mix(.3, 1.0, material.z) * (.82 + .18 * orientation);
        if (!burst) edge *= 1.0 - smoothstep(head-.16, head, height);
        if (kind == SMOKE || burst) {
            // Sample extinction along the key independently of the viewing ray.
            vec3 dir = key;
            if (burst && (fx.control.y & 1u) != 0u) dir.x = -dir.x;
            vec3 probe = uvw + .09375 * dir;
            float blocker = 0.0;
            if (all(greaterThan(probe, vec3(0))) && all(lessThan(probe, vec3(1)))) {
                blocker = mix(volumeFrame(probe, column, first).r,
                              volumeFrame(probe, column, next).r, fract(f));
            }
            light = .19 + .32 * material.z + .66 * exp(-4.2*blocker) * (.72 + .28*orientation);
        }
        vec3 color = vec3(.18,.18,.19) * light;
        if (kind == STEAM) {
            color = vec3(.63,.75,.86) * light;
        } else if (kind == SMOKE) {
            color = sootScattering(option, light);
        } else {
            float heat = max(0.0, material.x - ash) * burn;
            if (kind == FIRE) heat *= 1.0 - smoothstep(.73,.99,age);
            vec3 flame = flameEmission(heat, kind == FIRE, height);
            if (burst) color = mix(color, vec3(.205,.212,.23) * light, cooling);
            color *= 1.0 - .78 * heat;
            color += flame * material.y * (burst ? .66 + 1.32 * exp(-age*22.0) : .95);
            if (burst) color += vec3(.32,.062,.008) * burn * material.y * (1.0 - heat);
        }
        float extinction = kind == STEAM ? 3.0 : (kind == SMOKE ? 5.2 + 2.8 * option : 5.2);
        extinction *= 1.0 + .14 * cooling - .49 * tail;
        float alpha = 1.0 - exp(-field.r * edge * fade * extinction * stride / radius);
        sum += (1.0 - sum.a) * alpha * vec4(color, 1.0);
        if (sum.a > .985) break;
    }
    return sum;
}
