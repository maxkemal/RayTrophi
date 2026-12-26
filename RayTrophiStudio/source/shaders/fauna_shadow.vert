#version 450
layout(push_constant) uniform Shadow {
    mat4 vp;
    vec4 place;
    vec4 size;
    vec4 pose;
    vec4 up;
} pc;
const vec2 corner[6] = vec2[6](vec2(0,0), vec2(1,0), vec2(1,1),
                                vec2(0,0), vec2(1,1), vec2(0,1));
void main() {
    int part = gl_VertexIndex / 144;
    int cell = gl_VertexIndex / 6 % 24;
    vec2 uv = (vec2(cell / 6, cell % 6) + corner[gl_VertexIndex % 6]) / vec2(4,6);
    float z = uv.x * 2 - 1;
    float a = uv.y * 6.2831853;
    vec3 n = vec3(vec2(cos(a), sin(a)) * sqrt(max(0, 1-z*z)), z);
    float l = pc.size.x, h = pc.size.y, w = pc.size.z;
    vec3 f = vec3(sin(pc.place.w), 0, cos(pc.place.w));
    vec3 up = normalize(pc.up.xyz);
    vec3 right = normalize(cross(up, f));
    f = cross(right, up);
    vec3 p;
    if (pc.pose.w > 0.5) {
        f = f*cos(h) + up*sin(h);
        up = cross(f, right);
        p = l * vec3(0.19, 0.2, 0.5) * n;
        if (part == 1) p = l * (vec3(0, 0.13, 0.4) + 0.16*n);
        if (part >= 2) {
            float side = part == 2 ? -1 : 1;
            float angle = pc.up.w > 0.5 ? 0.12 : 0.85*sin(pc.size.w - 0.6*uv.x);
            float span = 0.5*w*uv.x;
            vec3 open = vec3(side*span*cos(angle), span*sin(angle) + l*(0.07 + n.y*0.045),
                             l*(0.08-0.29*uv.x + n.x*0.26));
            p = mix(l*vec3(side*0.15, 0.05+n.x*0.13, 0.24-0.76*uv.x), open, pc.pose.z);
        }
    } else {
        bool rest = pc.pose.z > 0.5;
        float y = rest ? 0.52*w : h-0.25*w;
        p = vec3(0,y,0) + n*vec3(w*0.4,w*0.5,l*0.5);
        float angle = pc.pose.z < -0.5 ? -0.95 : 0.78;
        vec3 neck = vec3(0,sin(angle),cos(angle))*pc.pose.x;
        vec3 base = vec3(0,y,0.38*l);
        if (part == 1) p = base+neck*uv.x+vec3(n.x,n.y,0)*w*0.24;
        if (part == 2) p = base+neck+vec3(0,0,0.21*pc.pose.y)+n*pc.pose.y*vec3(0.3,0.36,0.52);
        if (part >= 3) {
            float side = part % 2 == 0 ? -1 : 1;
            float end = part < 5 ? 1 : -1;
            float swing = sin(6.2831853*pc.size.w)*side*end*0.15*l;
            p = vec3(side*w*0.24+n.x*w*0.105, uv.x*y,
                     end*0.32*l + n.y*w*0.105 + (rest ? 0 : swing*(1-uv.x)));
        }
    }
    gl_Position = pc.vp * vec4(pc.place.xyz + mat3(right, up, f)*p, 1);
}
