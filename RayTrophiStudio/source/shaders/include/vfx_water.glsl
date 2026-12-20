// RTVFX004 format 3. Two layers of 4x4 XY slices per frame.
vec2 waterSlice(vec2 xy, int z, int frame) {
    vec2 uv = (clamp(xy,vec2(.5/32.),vec2(1.-.5/32.)) +
               vec2(z & 3,(z >> 2) & 3)) * .25;
    return textureLod(burstCache,vec3(uv,2*frame+(z >> 4)),0.).rg;
}

vec2 waterField(vec3 p, float frame) {
    if (any(greaterThan(abs(p),vec3(1)))) return vec2(0);
    vec3 uvw = .5*p+.5;
    float z = clamp(32.*uvw.z-.5,0.,31.);
    int a = int(z), b = min(31,a+1);
    int i = int(frame);
    int n = textureSize(burstCache,0).z/2;
    int j = i+1 < n ? i+1 : ((fx.control.z & 32768u)!=0u ? 0 : i);
    vec2 lo = mix(waterSlice(uvw.xy,a,i),waterSlice(uvw.xy,b,i),fract(z));
    vec2 hi = mix(waterSlice(uvw.xy,a,j),waterSlice(uvw.xy,b,j),fract(z));
    return mix(lo,hi,fract(frame));
}

float foamGrain(vec3 p) {
    vec3 q = fract(p*.1031);
    q += dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}

vec4 cachedWater(vec3 offset, vec3 ray, float radius, float sceneT) {
    vec3 o = offset/radius;
    vec3 inv = 1./mix(ray,vec3(1e-7),lessThan(abs(ray),vec3(1e-7)));
    vec3 a = (-1.-o)*inv, b = (1.-o)*inv;
    vec3 lo = min(a,b), hi = max(a,b);
    float start = max(0.,max(lo.x,max(lo.y,lo.z)));
    float end = min(sceneT/radius,min(hi.x,min(hi.y,hi.z)));
    if (end<=start) discard;
    float phase01 = float(fx.control.y >> 16u)/65535.;
    float n = float(textureSize(burstCache,0).z/2);
    float frame = min(n-.0001,phase01*((fx.control.z & 32768u)!=0u ? n : n-1.));
    float stepT = max(.042,(end-start)/72.);
    float first = -1., thickness = 0.;
    float previous = 0.;
    const float iso = .21;
    for (int i=0; i<72; ++i) {
        float t = start + (float(i)+.5)*stepT;
        if (t>=end) break;
        float density = waterField(o+t*ray,frame).r;
        if (density >= iso && first < 0.) {
            first = max(start,t-stepT*(density-iso)/max(.001,density-previous));
        }
        thickness += smoothstep(.08,.48,density)*stepT;
        previous = density;
    }
    if (first < 0.) discard;
    vec3 hit = o+ray*first;
    vec3 e = vec3(.04,0,0);
    vec3 g = vec3(waterField(hit-e.xyy,frame).r-waterField(hit+e.xyy,frame).r,
                  waterField(hit-e.yxy,frame).r-waterField(hit+e.yxy,frame).r,
                  waterField(hit-e.yyx,frame).r-waterField(hit+e.yyx,frame).r);
    vec3 normal = dot(g,g)>.00001 ? normalize(g) : -ray;
    if (dot(normal,ray)>0.) normal = -normal;
    vec3 light = normalize(vec3(.42,.82,.38));
    vec3 reflected = reflect(ray,normal);
    float fresnel = .02+.98*pow(1.-clamp(dot(-ray,normal),0.,1.),5.);
    vec3 sky = mix(vec3(.08,.19,.22),vec3(.66,.86,1.),.5+.5*reflected.y);
    vec3 trans = exp(-thickness*vec3(3.7,1.15,.75));
    vec3 body = mix(vec3(.025,.25,.31),vec3(.28,.67,.76),trans);
    float foam = smoothstep(.08,.8,waterField(hit,frame).g) *
                 smoothstep(.07,.48,length(g));
    float detail = 1.-smoothstep(.006,.028,first*radius*.005);
    float grain = foamGrain(floor(hit*96.)) + .5*foamGrain(floor(hit*37.));
    foam = mix(foam, smoothstep(.25,.75,foam+.32*(grain-.75)),detail);
    float glint = pow(max(0.,dot(reflected,light)),96.);
    vec3 rgb = mix(body,sky,fresnel) + vec3(1.8)*glint;
    rgb = mix(rgb,vec3(.92,.98,1.)*(.78+.22*max(0.,dot(normal,light))),foam);
    float alpha = clamp(.24+.64*(1.-trans.r)+.68*fresnel+.68*foam+glint,0.,1.);
    alpha *= smoothstep(.0,.035,thickness);
    return vec4(rgb*alpha,alpha);
}
