layout(push_constant) uniform TransientVfxPC {
    mat4 inverseViewProjection;
    vec4 eyeAge;         // world camera xyz, elapsed seconds
    vec4 centerRadius;   // world cube centre, half extent in metres
    vec4 windLife;       // world velocity m/s, lifetime seconds
    uvec4 control;       // style, seed, march samples, array frame count
} fx;

const uint FIRE = 0u;
const uint SMOKE = 1u;
const uint BURST = 2u;
const uint STEAM = 3u;
const uint DUST = 4u;

float phase() {
    return fx.eyeAge.w / max(fx.windLife.w, 0.001);
}

bool alive() {
    return fx.eyeAge.w >= 0.0 && fx.eyeAge.w < fx.windLife.w && fx.centerRadius.w > 0.0;
}
