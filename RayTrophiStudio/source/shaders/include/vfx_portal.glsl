// Local coordinates in effect radii. The anchor is midway between the two discs.
float plasmaNoise(vec2 p) {
    vec2 cell = floor(p);
    vec2 f = fract(p);
    f = f*f*(3.0-2.0*f);
    vec4 h = dot(cell, vec2(17.0, 113.0)) + vec4(0,17,113,130);
    h = fract(sin(h)*43758.54);
    return mix(mix(h.x,h.y,f.x),mix(h.z,h.w,f.x),f.y);
}

float filament(float d, float width) {
    float x = d/width;
    return 1.0/(1.0+x*x);
}

float portalFade(float t, float limit) {
    return smoothstep(0.0,.025,t)*smoothstep(0.0,.045,limit-t);
}

vec4 portalMaterial(vec3 o, vec3 ray, float limit) {
    float u = phase();
    float clock = fx.eyeAge.w;
    float seed = float(fx.control.y & 255u)*.27;
    bool low = (fx.control.z & 255u) <= 12u;
    float power = 0.0;
    float haze = 0.0;
    float rise = smoothstep(.07,.26,u);
    float wake = smoothstep(.16,.36,u);
    if (abs(ray.y) > .0001) {
        int sheets = low ? 2 : 5;
        for (int k=0; k<sheets; ++k) {
            bool floorRing = k == 0;
            float layer = float(k-1);
            float y = floorRing ? -.68 : .52+.057*layer;
            float t = (y-o.y)/ray.y;
            if (t <= 0.0 || t >= limit) continue;
            vec2 p = o.xz+t*ray.xz;
            float r = length(p);
            if (r > .98) continue;
            float a = atan(p.y,p.x+.000001);
            float spin = seed+clock*(floorRing ? 1.6 : -.83)+layer*.43+r*3.5;
            vec2 q = mat2(cos(spin),sin(spin),-sin(spin),cos(spin))*p;
            float n = plasmaNoise(q*12.0+layer);
            if (!low) n = .68*n+.32*plasmaNoise(q*44.0-clock*.37);
            float w = portalFade(t,limit);
            if (floorRing) {
                w *= 1.0-smoothstep(.76,.98,r);
                float rim = r-.56-.05*(n-.5);
                power += w*(filament(rim,.012)*(.8+8.0*n*n)
                           +1.6*filament(r-.26,.003));
                haze += w*filament(rim,.058)*n;
            } else {
                float d = r-.40-.084*layer-.42*(n-.5);
                float stream = .5+.5*sin(5.0*a+24.0*r+clock*3.1+7.0*n);
                w *= wake*(1.0-smoothstep(.78,.98,r));
                haze += w*filament(d,.15)*n*n*(.15+stream)*(low ? 3.8 : 2.1);
                power += w*filament(d,.027)*stream*n*n*5.5;
                power += w*step(.94,n)*filament(d,.22)*3.0;
            }
        }
    }
    vec3 rel = o-vec3(0,-.39,0);
    float t = -dot(rel,ray);
    float d = length(rel+t*ray);
    // Filament tails never reach zero. Limit each lobe in local space before
    // the projected unit box clips it, including at grazing camera angles.
    float core = portalFade(t,limit)*rise*(1.0-smoothstep(.37,.59,d));
    float fresnel = pow(1.0-sqrt(max(0.0,1.0-d*d/.0064)),3.0);
    power += core*(6.0*filament(d,.038)+2.0*fresnel*filament(d-.08,.007));
    haze += core*1.5*filament(d,.13);
    // Sparse rotating sparks on a camera-facing slice through each light source.
    for (int k=0; k<2; ++k) {
        vec3 v = o-vec3(0,k==0 ? -.39 : .51,0);
        float s = -dot(v,ray);
        vec3 p = v+s*ray;
        vec3 axis = abs(ray.y) < .99 ? vec3(0,1,0) : vec3(1,0,0);
        vec3 side = normalize(cross(axis,ray));
        vec2 q = vec2(dot(p,side),dot(p,cross(ray,side)));
        float a = seed+clock*(k==0 ? 1.2 : -.5);
        q = mat2(cos(a),sin(a),-sin(a),cos(a))*q;
        float env = filament(length(p),k==0 ? .105 : .235)
                  * (1.0-smoothstep(.28,.47,length(p)));
        vec2 cell = q*(k==0 ? 53.0 : 30.0);
        vec2 id = floor(cell);
        float rand = plasmaNoise(id);
        vec2 jitter = vec2(rand,plasmaNoise(id+23.0))*.7+.15;
        float spark = filament(length(fract(cell)-jitter),.085);
        float blink = smoothstep(.52,.99,sin(clock*5.0+rand*36.0));
        power += portalFade(s,limit)*(k==0 ? rise : wake)*env*env*spark*blink*13.0;
    }
    // Falling threads under the upper disc, each with a moving bright tip.
    int count = low ? 6 : 18;
    for (int j=0; j<count; ++j) {
        float i = float(j);
        float a = seed+i*2.4-clock*.46;
        float f = fract(i*.618+clock*.53);
        vec3 tip = vec3(cos(a)*.32,.59-.39*f,sin(a)*.32);
        vec3 v = o-tip;
        float h = clamp(v.y-ray.y*dot(v,ray),0.0,(1.0-ray.y*ray.y)*(.59-tip.y))
                  /max(.00001,1.0-ray.y*ray.y);
        v.y -= h;
        float s = -dot(v,ray);
        float dist = length(v+s*ray);
        power += wake*portalFade(s,limit)*(1.0-f)*exp(-h*7.0)
                 *(1.0-smoothstep(.18,.38,dist))
                 *filament(dist,.0025)*(1.0+4.0*exp(-h*160.0));
    }
    float gain = fx.windLife.x*smoothstep(0.0,.08,u)*(1.0-smoothstep(.81,1.0,u));
    vec3 rgb = vec3(.04,.066,1.0)*haze + vec3(.16,.28,1.0)*power
             + vec3(.7,.6,.34)*max(power-1.3,0.0);
    return vec4(gain*rgb,0.0);
}
