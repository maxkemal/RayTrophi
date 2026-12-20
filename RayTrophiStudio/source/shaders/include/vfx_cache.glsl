// RTVFX001/002: independent array slices, premultiplied linear radiance.
layout(set=0,binding=4) uniform sampler2DArray burstCache;
layout(set=0,binding=5) uniform sampler2D heatBackground;

// Refract the scene before any fire or sparks. Reject foreground geometry
// at the original and displaced texels, including first-person props.
vec4 heatRefraction(vec3 offset, vec3 ray, float radius, float sceneT) {
    float t = -dot(offset,ray);
    if (t <= 0.0 || sceneT <= t-.45*radius) discard;
    vec3 p = (offset+t*ray)/radius;
    float age = phase();
    bool burst = (fx.control.z & 255u) == BURST;
    float shock = 0.0;
    vec2 radial = vec2(0);
    if (burst && (fx.control.z & 256u) == 0u && fx.eyeAge.w < .22) {
        float u = fx.eyeAge.w / .22;
        float front = .12 + .84 * (1.0 - (1.0-u)*(1.0-u));
        shock = 1.0 - smoothstep(.012, .092, abs(length(p) - front));
        shock *= smoothstep(0.0, .08, u) * (1.0 - smoothstep(.48, 1.0, u));
        shock *= smoothstep(-.1, .1, (sceneT-t)/radius);
        vec2 texel = 1.0 / vec2(textureSize(heatBackground,0));
        vec3 dx = fx.inverseViewProjection[0].xyz;
        vec3 dy = fx.inverseViewProjection[1].xyz;
        vec2 screen = vec2(dot(p, dx), dot(p, dy)) * texel;
        radial = screen / max(length(screen), 1e-10);
    }
    float growth = burst ? .32+.68*smoothstep(0.0,.43,age) : .85;
    p.y -= burst ? mix(-.55,.21,smoothstep(0.0,.63,age)) : .18;
    float r = length(p*vec3(1.0,.84,1.0))/growth;
    if (r >= 1.0 && shock <= 0.0) discard;
    float mask = (1.0-smoothstep(.53,1.0,r))*smoothstep(-.45,.12,(sceneT-t)/radius);
    mask *= smoothstep(0.0,.06,age)*(1.0-smoothstep(burst ? .45 : .68,1.0,age));
    vec3 q = p*vec3(23,11,19)+float(fx.control.y%97u);
    q.y -= 6.4*fx.eyeAge.w;
    vec2 warp = sin(q.xy+q.z+1.5*sin(q.yx*1.37))+.42*sin(2.43*q.yx+q.z);
    vec2 dims = vec2(textureSize(heatBackground,0));
    float strength = float(fx.control.w)/65535.0;
    vec2 displacement = warp * mask * .004 + radial * shock * .009;
    vec2 pixel = clamp(gl_FragCoord.xy+displacement*strength*dims.y,
                       vec2(.5),dims-.5);
    float zd = texelFetch(sceneDepth,ivec2(pixel),0).r;
    if (zd < 1.0) {
        vec4 h = fx.inverseViewProjection*vec4(pixel/dims*2.0-1.0,zd,1);
        if (abs(h.w) < 1e-7 || distance(h.xyz/h.w,fx.eyeAge.xyz) < t-.45*radius) discard;
    }
    float a = .82*max(mask,shock);
    // The compression front remains legible against a uniform sky or dark ground.
    vec3 rim = vec3(.22, .56, .92) * strength * shock * shock * shock;
    return vec4((textureLod(heatBackground,pixel/dims,0.0).rgb + rim)*a,a);
}

vec4 cacheLayer(vec2 uv, float layer) {
    ivec2 dims = textureSize(burstCache,0).xy;
    uint variants = uint(dims.x/dims.y);
    float halfTexel = .5/float(dims.y);
    uv.x = (float(fx.control.y%variants)+clamp(uv.x,halfTexel,1.0-halfTexel))/float(variants);
    return textureLod(burstCache, vec3(uv, layer), 0.0);
}

vec4 shadeCache(vec2 uv, float layer, vec3 key, float age) {
    if (any(lessThan(uv,vec2(0))) || any(greaterThan(uv,vec2(1)))) return vec4(0);
    vec4 material = cacheLayer(uv, layer);
    vec4 sides = cacheLayer(uv, layer+1.0);
    vec2 depth = cacheLayer(uv, layer+2.0).xy;
    vec3 incident = mix(vec3(sides.yw,depth.y), vec3(sides.xz,depth.x),
                        greaterThanEqual(key, vec3(0)));
    float diffuse = dot(incident, key*key);
    // The projection stores uncooled fuel. Match the live burst's burn window
    // before shading, including the scattered light and the return of soot.
    float burn = 1.0 - smoothstep(.21, .55, age);
    float ash = smoothstep(.08, .32, age);
    // Dense folds obscure the core. Use the baked transmission, so the
    // modulation follows the same flow vectors as the fuel.
    float escape = dot(sides, vec4(.25));
    float heat = max(0.0, material.g - .28 * ash) * burn;
    vec3 soot = mix(vec3(.042,.041,.044), vec3(.17,.17,.18), diffuse);
    soot *= (1.0 - .78 * heat) * (.78 + .22 * sides.z);
    float h2 = heat * heat;
    vec3 hot = vec3(4.6*h2 + 1.12*heat, 3.8*h2*heat + .09*heat,
                    1.95*h2*h2*h2 + .018*h2);
    hot *= material.b * (.49 + 1.32 * exp(-age * 22.0));
    hot *= mix(.46, 1.18, smoothstep(.12, .55, escape));
    hot += vec3(.52,.16,.034) * material.a * (1.0 - heat) * burn * burn;
    return vec4(soot+hot,1.0)*material.r;
}

vec4 cachedBurst(vec3 offset, vec3 ray, float radius, float sceneT) {
    vec3 normal = normalize(fx.eyeAge.xyz-fx.centerRadius.xyz);
    vec3 up = abs(normal.y)>.999 ? vec3(0,0,1) : vec3(0,1,0);
    vec3 right = normalize(cross(up,normal));
    up = cross(normal,right);
    float denom = dot(ray,normal);
    if (denom >= -.0001) return vec4(0);
    float t = -dot(offset,normal)/denom;
    if (t <= 0.0 || sceneT < t-radius) return vec4(0);
    vec3 p = offset+ray*t-clamp(fx.windLife.xyz*fx.eyeAge.w/radius,vec3(-.12),vec3(.12))*radius;
    float seed = fract(float(fx.control.y % 4096u)*.61803399);
    float angle = (seed-.5)*.24;
    mat2 turn = mat2(cos(angle),sin(angle),-sin(angle),cos(angle));
    vec2 local = turn*vec2(dot(p,right),dot(p,up));
    float mirror = (fx.control.y&1u)==0u ? 1.0 : -1.0;
    float age = clamp(phase(),0.0,1.0);
    // Register the F8 plume's rising root with the procedural burst. Legacy
    // single-variant packages have no prescribed trajectory.
    vec2 samplePos = local / radius;
    if (textureSize(burstCache,0).x > textureSize(burstCache,0).y) {
        float liveRoot = .55 * age - .22 - .44 * exp(-10.0 * age);
        float cacheRoot = -.66 + 2.06 * age - 1.08 * age * age;
        samplePos.y += cacheRoot - liveRoot;
    }
    vec2 uv = .5 + .5 * samplePos * vec2(mirror, -1.0);
    if (any(lessThan(uv,vec2(0))) || any(greaterThan(uv,vec2(1)))) return vec4(0);
    vec3 key = normalize(unpackUnorm4x8(fx.control.w).xyz*2.0-1.0);
    vec2 planar = turn*vec2(dot(key,right),dot(key,up));
    key = vec3(planar.x*mirror,planar.y,dot(key,normal));
    float last = float(textureSize(burstCache,0).z/3-1);
    float frame = age*last;
    float layer = floor(frame)*3.0;
    float fraction = fract(frame);
    vec2 flow = (cacheLayer(uv,layer+2.0).zw*255.0-128.0)/1024.0;
    vec4 a = shadeCache(uv-flow*fraction,layer,key,age);
    vec4 b = shadeCache(uv+flow*(1.0-fraction),min(layer+3.0,last*3.0),key,age);
    float thickness = sqrt(max(0.0,1.0-dot(local,local)/(radius*radius)));
    float soft = smoothstep(-.53*thickness-.02,.2,(sceneT-t)/radius);
    float edge = 1.0-smoothstep(.88,1.0,max(abs(local.x),abs(local.y))/radius);
    // Break up the upper silhouette before rising lobes reach the texture edge.
    vec2 q = samplePos;
    float curl = .055*sin(q.x*18.0+seed*13.0+age*4.0)
               + .023*sin(q.x*43.0-age*5.0);
    edge *= 1.0-smoothstep(.68,.98,q.y+.1*q.x*q.x+curl);
    return mix(a,b,fraction)*soft*edge*(1.0-smoothstep(.67,1.0,age));
}
