#version 450
#extension GL_GOOGLE_include_directive : require
#include "include/transient_vfx.glsl"

// Instance zero covers the local light. Other instances are procedural quads.
layout(location=0) out vec2 uv;
layout(location=1) flat out vec2 detail;
layout(location=2) flat out vec4 keyLight;
layout(location=3) flat out vec4 fillLight;

float random01(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return float((word >> 22u) ^ word) * (1.0 / 4294967296.0);
}

void main() {
    keyLight = vec4(0);
    fillLight = vec4(0);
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
    bool ember = (fx.control.z & 2048u) != 0u;
    if (ember) seed ^= 0xacf9837bu;
    float angle = random01(seed)*6.2831853;
    float energy = random01(seed);
    float stagger = random01(seed);
    float size = random01(seed);
    bool burst = fx.control.x == BURST;
    bool chips = fx.control.x == DUST;
    bool repeat = !burst && !chips;
    float seconds = fx.eyeAge.w;
    float life = repeat ? .8 + energy*.75 : min(fx.windLife.w, .48 + energy*.73);
    if (ember) life = min(fx.windLife.w, .85 + energy*1.35);
    float t = repeat ? fract(seconds/life + stagger) : (seconds - .09*stagger)/life;
    gl_Position = vec4(2,2,2,1);
    detail = vec2(0);
    if (t < 0.0 || t >= 1.0) return;
    vec3 radial = vec3(cos(angle),0,sin(angle));
    float radius = fx.centerRadius.w;
    vec3 p, velocity;
    if (burst && ember) {
        vec3 outward = vec3(fx.windLife.x,0,fx.windLife.z);
        if (length(outward) > 1.0) {
            outward = normalize(outward);
            radial -= 2.0*min(dot(radial,outward),0.0)*outward;
        }
        float flight = life*t;
        vec3 launch = radial*(1.45+3.3*size) + vec3(0,2.0+4.4*energy,0);
        p = vec3(0,-.53,0) + (launch-vec3(0,4.905*flight,0))*flight/radius;
        velocity = (launch-vec3(0,9.81*flight,0))*life/radius;
    } else if (ember) {
        float curl = 7.0*t + angle;
        float speed = burst ? .65+.93*size : .24+.38*size;
        float rise = 1.1+.91*energy;
        p = radial*((repeat ? .26 : .02)+speed*t+.065*sin(curl))
          + vec3(0,(burst ? -.64 : -.8)+t*(rise-.32*t),0);
        velocity = radial*(speed+.455*cos(curl)) + vec3(0,rise-.64*t,0);
    } else if (repeat) {
        p = radial*(.07+.22*size+.08*sin(5.0*t+angle)) + vec3(0,1.72*t-.82,0);
        velocity = vec3(0,1.72,0)+radial*(.4*cos(5.0*t+angle));
    } else {
        float speed = (.36+energy*.84)*(chips ? .78 : 1.0);
        float rise = (1.1+1.9*size)*(chips ? .65 : 1.0);
        float gravity = rise + (chips ? .04 : .62);
        float root = chips ? -.72 : ((fx.control.z & 4096u) != 0u ? -.64 : -.2);
        p = radial*speed*t + vec3(0,root+t*(rise-gravity*t),0);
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
    if (ember) {
        width = (.012+.015*size)/max(1.0,sqrt(radius));
        tail = width*(1.25+.55*energy);
        if (burst) {
            width *= .83+.26*sin(23.0*seconds+angle);
            tail = width*(2.4+3.6*energy);
        }
    }
    vec3 world = center + radius*(side*uv.x*width + axis*uv.y*tail);
    gl_Position = inverse(fx.inverseViewProjection)*vec4(world,1);
    float envelope = smoothstep(0.0,.08,t)*(1.0-smoothstep(.54,1.0,t));
    envelope *= smoothstep(0.0,.045,phase())*(1.0-smoothstep(.65,1.0,phase()));
    if (ember) envelope *= .72+.28*sin(21.0*seconds+angle+8.0*t);
    detail = vec2(envelope,energy);
}
