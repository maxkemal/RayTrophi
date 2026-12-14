#version 450
#extension GL_GOOGLE_include_directive : require
#include "include/transient_vfx.glsl"

// Instance zero covers the local light. Other instances are procedural quads.
layout(location=0) out vec2 uv;
layout(location=1) flat out vec2 detail;

float random01(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return float((word >> 22u) ^ word) * (1.0 / 4294967296.0);
}

void main() {
    if (gl_InstanceIndex == 0) {
        uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
        gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
        detail = vec2(-1.0);
        return;
    }
    const vec2 corners[6] = vec2[6](vec2(-1,-1), vec2(1,-1), vec2(1,1),
                                    vec2(-1,-1), vec2(1,1), vec2(-1,1));
    uv = corners[gl_VertexIndex];
    uint seed = fx.control.y ^ (uint(gl_InstanceIndex)*2654435761u);
    float angle = random01(seed)*6.2831853;
    float energy = random01(seed);
    float stagger = random01(seed);
    float size = random01(seed);
    bool burst = fx.control.x == BURST;
    bool chips = fx.control.x == DUST;
    bool repeat = !burst && !chips;
    float seconds = fx.eyeAge.w;
    float life = repeat ? .8 + energy*.75 : min(fx.windLife.w, .48 + energy*.73);
    float t = repeat ? fract(seconds/life + stagger) : (seconds - .09*stagger)/life;
    gl_Position = vec4(2,2,2,1);
    detail = vec2(0);
    if (t < 0.0 || t >= 1.0) return;
    vec3 radial = vec3(cos(angle),0,sin(angle));
    float radius = fx.centerRadius.w;
    vec3 p, velocity;
    if (repeat) {
        p = radial*(.07+.22*size+.08*sin(5.0*t+angle)) + vec3(0,1.72*t-.82,0);
        velocity = vec3(0,1.72,0)+radial*(.4*cos(5.0*t+angle));
    } else {
        float speed = (.36+energy*.84)*(chips ? .78 : 1.0);
        float rise = (1.1+1.9*size)*(chips ? .65 : 1.0);
        float gravity = rise + (chips ? .04 : .62);
        p = radial*speed*t + vec3(0,(chips ? -.72 : -.2)+t*(rise-gravity*t),0);
        velocity = radial*speed + vec3(0,rise-2.0*gravity*t,0);
    }
    vec3 drift = clamp(fx.windLife.xyz*life/radius,vec3(-.48),vec3(.48));
    p += drift*t;
    velocity += drift;
    vec3 center = fx.centerRadius.xyz + radius*p;
    vec3 view = fx.eyeAge.xyz-center;
    if (dot(view,view)<1e-7) return;
    view = normalize(view);
    vec3 side = cross(view,velocity);
    if (dot(side,side)<1e-8) return;
    side = normalize(side);
    vec3 axis = cross(side,view);
    float width = (chips ? .012 : .005)*(.68+size);
    float tail = chips ? width*1.6 : width+min(.052,length(velocity)*.014);
    vec3 world = center + radius*(side*uv.x*width + axis*uv.y*tail);
    gl_Position = inverse(fx.inverseViewProjection)*vec4(world,1);
    float envelope = smoothstep(0.0,.08,t)*(1.0-smoothstep(.54,1.0,t));
    envelope *= smoothstep(0.0,.045,phase())*(1.0-smoothstep(.65,1.0,phase()));
    detail = vec2(envelope,energy);
}
