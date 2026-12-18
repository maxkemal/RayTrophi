// Analytic core and helical wake, in collision radii. Keep the wake behind
// the launch plane and use the same scene-depth limit as the volume pass.
vec4 plasmaMaterial(vec3 origin, vec3 ray, float limit) {
    float age = fx.eyeAge.w;
    float emission = float(fx.control.z >> 16u) / 4096.0;
    float speed = max(.001, length(fx.windLife.xyz));
    vec3 axis = fx.windLife.xyz / speed;
    float travel = min(3.0, age * speed / fx.centerRadius.w);
    float t = -dot(origin, ray);
    vec3 nearest = origin + ray * t;
    float r = length(nearest);
    float surface = t - sqrt(max(0.0, 1.0-r*r));
    float visible = portalFade(surface, limit);
    float spin = age * 6.2 + float(fx.control.y & 255u)*.39;
    vec3 side = normalize(cross(axis, abs(axis.y)<.95 ? vec3(0,1,0) : vec3(1,0,0)));
    vec3 up = cross(side, axis);
    vec3 p = origin + surface * ray;
    vec2 q = vec2(dot(p,side), dot(p,up));
    float noise = plasmaNoise(q * 5.0 + vec2(spin, -spin*.47));
    float corona = filament(r-.83-.17*noise, .047);
    float core = filament(r,.34) * (1.0-smoothstep(.76,1.0,r));
    float haze = filament(r,.8) * (1.0-smoothstep(1.0,2.1,r));
    vec3 rgb = visible * (vec3(3.8,6.0,8.0)*core + vec3(.15,.72,2.5)*corona
                       + vec3(.05,.08,.76)*haze);
    // Integrate thin curled strands at staggered distances along the wake.
    int taps = (fx.control.z & 255u) <= 12u ? 6 : 12;
    for (int k=0; k<taps; ++k) {
        float f = (float(k)+.5)/float(taps);
        float angle = spin + f*9.0;
        vec3 shift = side*cos(angle)+up*sin(angle);
        vec3 v = origin + axis*(f*travel) - shift*(.32*(1.0-f));
        float s = -dot(v,ray);
        float d = length(v+s*ray);
        float glow = filament(d,.24-.18*f)*(1.0-smoothstep(.28,.56,d));
        rgb += vec3(.065,.32,1.24)*glow*portalFade(s,limit)*(1.0-f)
             * travel*2.0/float(taps);
    }
    return vec4(rgb*emission,0.0);
}
