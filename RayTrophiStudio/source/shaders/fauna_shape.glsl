#ifndef FAUNA_SHAPE_GLSL
#define FAUNA_SHAPE_GLSL
// The bodies of the creatures without a mesh, one vertex at a time and free of any binding:
// fauna_animal.vert draws them, fauna_rt_shape.comp writes them into the ray traced scene.
// These shapes are placeholders for real models; keep light and visibility out of here.

const float PI = 3.14159265;

struct BeastLook {
    vec4 coat;  // rgb, shoulder height (m)
    vec4 belly; // rgb, body length (m)
    vec4 legs;  // rgb, chest depth (m)
    vec4 parts; // neck, head, ear, tail (m)
    vec4 more;  // antler (m), 1 = bounds like a hare
};

struct FaunaPoint {
    vec3 world, normal, albedo;
    vec3 local; // metres in the body's own frame
};

const vec2 kQuad[6] = vec2[6](vec2(0, 0), vec2(1, 0), vec2(1, 1), vec2(0, 0), vec2(1, 1), vec2(0, 1));

struct Tube {
    vec3 a, b;
    float ra, rb;
    float flat_x; // width / height
    vec3 color_a, color_b;
};

vec3 pitched(float angle) { return vec3(0.0, sin(angle), cos(angle)); }

FaunaPoint faunaFish(int vertexIndex, int rings, int sides, vec4 inPlace, vec4 inGait, vec4 inUp, vec4 inMood) {
    FaunaPoint o = FaunaPoint(inPlace.xyz, vec3(0.0, 1.0, 0.0), vec3(0.0), vec3(0.0));
    int cells = (rings * sides);
    int part = vertexIndex / (6 * cells);
    int cell = (vertexIndex / 6) % cells;
    vec2 q = kQuad[vertexIndex % 6];
    float u = (float(cell / sides) + q.x) / float(rings);
    float phi = 2.0 * PI * (float(cell % sides) + q.y) / float(sides);
    float t = 2.0 * u - 1.0;
    float r = sqrt(max(0.0, 1.0 - t*t));
    vec3 n = vec3(cos(phi)*r, sin(phi)*r, t);
    float L = inPlace.w;
    float H = inGait.z;
    float W = inUp.w;
    vec3 p = n * vec3(W, H, L * 0.84) * 0.5;
    p.xy *= mix(0.5, 1.1, smoothstep(-1.0, 0.35, t));
    p.z += 0.08 * L;
    o.albedo = inUp.rgb * mix(1.65, 0.62, smoothstep(-0.65, 0.85, n.y));
    if (part == 1) {
        p = vec3(n.x * W * 0.09, n.y * H * (0.62 - 0.44*u), L * (-0.5 + 0.24*u));
    } else if (part == 2) {
        p = vec3(n.x * W * 0.06, H * (0.36 + 0.36*r + n.y*0.035), L * (0.18*t - 0.02));
    } else if (part == 3) {
        p = vec3(n.x * W * 0.06, -H * (0.24 + 0.28*r + n.y*0.03), L * (0.12*t - 0.11));
    } else if (part >= 4) {
        float side = part == 4 ? -1.0 : 1.0;
        p = vec3(side*W*(0.38 + 0.65*u), H*(-0.1 - 0.22*u + n.y*0.04),
                 L*(0.17 - 0.19*u + 0.055*n.x));
    }
    if (part > 0) o.albedo = inMood.rgb;
    float rear = clamp(0.5 - p.z/L, 0.0, 1.0);
    p.x += 0.15 * L * rear * rear * sin(inGait.y - 4.3 * rear);
    vec3 f = vec3(sin(inGait.x), 0, cos(inGait.x));
    mat3 basis = mat3(vec3(f.z, 0, -f.x), vec3(0, 1, 0), f);
    o.world = inPlace.xyz + basis * p;
    o.normal = normalize(basis * n);
    o.local = p;
    return o;
}

FaunaPoint faunaBird(int vertexIndex, int rings, int sides, vec4 inPlace, vec4 inGait, vec4 inUp, vec4 inMood) {
    FaunaPoint o = FaunaPoint(inPlace.xyz, vec3(0.0, 1.0, 0.0), vec3(0.0), vec3(0.0));
    int cells = (rings * sides);
    int part = vertexIndex / (6 * cells);
    int cell = (vertexIndex / 6) % cells;
    vec2 q = kQuad[vertexIndex % 6];
    float u = (float(cell / sides) + q.x) / float(rings);
    float phi = 2.0 * PI * (float(cell % sides) + q.y) / float(sides);
    float t = 2.0 * u - 1.0;
    float r = sqrt(max(0.0, 1.0 - t * t));
    vec3 n = vec3(cos(phi) * r, sin(phi) * r, t);
    vec3 p = n * vec3(0.19, 0.20, 0.50);
    o.albedo = inUp.rgb * mix(1.55, 0.85, smoothstep(-0.7, 0.3, n.y));
    if (part == 1) p = vec3(0, 0.13, 0.39) + n * 0.16;
    if (part == 2) {
        p = vec3(0, 0.11, 0.56) + n * vec3(0.06, 0.045, 0.14) * (1.0 - 0.75 * t);
        o.albedo = vec3(0.28, 0.16, 0.055);
    }
    if (part == 3) p = vec3(0, 0.02, -0.53) + n * vec3(0.16, 0.035, 0.32);
    if (part >= 4) {
        float side = part == 4 ? -1.0 : 1.0;
        float span = inUp.w * 0.5 / max(inPlace.w, 0.001);
        float angle = inMood.w > 1.5 ? 0.12 : 0.85 * sin(inGait.y - 0.6 * u);
        vec3 open = vec3(side * span * u * cos(angle), 0.07 + span * u * sin(angle)
                         + n.y * 0.045, 0.08 - 0.29 * u + n.x * 0.26);
        vec3 closed = vec3(side * (0.15 + n.y * 0.06), 0.05 + n.x * 0.13, 0.24 - 0.76 * u);
        p = mix(closed, open, inGait.z);
        n = normalize(vec3(-side * sin(angle), cos(angle), 0.04 * n.x)) * (n.y < 0 ? -1 : 1);
        o.albedo = inMood.rgb * (1.0 - 0.35 * u);
    }
    vec3 forward = vec3(sin(inGait.x), 0, cos(inGait.x));
    vec3 right = vec3(forward.z, 0, -forward.x);
    forward = forward * cos(inGait.w) + vec3(0, sin(inGait.w), 0);
    mat3 basis = mat3(right, cross(forward, right), forward);
    o.world = inPlace.xyz + basis * p * inPlace.w;
    o.normal = basis * n;
    o.local = p * inPlace.w;
    return o;
}

// Four legs: 28 tapered tubes placed by the walk itself. Feet stand still on the ground while
// they carry, because the stride grows with the distance covered.
FaunaPoint faunaBeast(int vertexIndex, int rings, int sides, vec4 inPlace, vec4 inGait, vec4 inUp, vec4 inMood, BeastLook look) {
    FaunaPoint o = FaunaPoint(inPlace.xyz, vec3(0.0, 1.0, 0.0), vec3(0.0), vec3(0.0));
    float S = look.coat.w, L = look.belly.w, C = min(look.legs.w, 0.8 * S);
    float neckL = look.parts.x, headL = look.parts.y, earL = look.parts.z, tailL = look.parts.w;
    bool bounds = look.more.y > 0.5;

    vec3 up = normalize(inUp.xyz);
    vec3 ahead = vec3(sin(inGait.x), 0.0, cos(inGait.x));
    ahead = normalize(ahead - up * dot(ahead, up));
    mat3 rot = mat3(cross(up, ahead), up, ahead);

    float lie = clamp(inMood.y, 0.0, 1.0);

    int perTube = (rings * sides) * 6;
    int which = vertexIndex / perTube, local = vertexIndex % perTube;

    // Gait from the speed in body sizes, not from a table of species.
    float speed = inGait.w / max(sqrt(9.81 * S * inPlace.w), 0.1);
    float moving = smoothstep(0.02, 0.12, speed) * (1.0 - lie);
    float run = bounds ? 1.0 : smoothstep(1.4, 1.8, speed);
    float trot = bounds ? 0.0 : smoothstep(0.55, 0.75, speed) * (1.0 - run);
    float carry = mix(mix(0.62, 0.45, trot), 0.30, run); // share of the stride a foot stands
    float phase = inGait.y;
    float stride = inGait.z > 0.0 ? inGait.z / max(inPlace.w, 0.01) : 1.2 * S;
    float bob = moving * S * (run * 0.05 * sin(2.0 * PI * phase) + trot * 0.02 * sin(4.0 * PI * phase));
    float lean = moving * run * 0.10 * cos(2.0 * PI * phase);

    float drop = lie * (S - 0.98 * C);
    float grazing = clamp(-inMood.x, 0.0, 1.0) * (1.0 - lie);
    float trunkY = S - 0.5 * C - drop + bob;
    float foreDip = 0.10 * S * grazing;
    vec3 rump = vec3(0.0, trunkY + 0.02 * C - lean * 0.4 * L, -0.33 * L);
    vec3 chest = vec3(0.0, trunkY - foreDip + lean * 0.3 * L, 0.27 * L);
    if (bounds) rump.y -= 0.10 * C * (1.0 - moving);

    float mood = inMood.x * (1.0 - 0.6 * lie);
    float nod = moving * (1.0 - run) * 0.05 * sin(4.0 * PI * phase);
    float neckAngle = (mood < 0.0 ? mix(0.80, -0.95, -mood) : mix(0.80, 1.15, mood)) - 0.35 * moving * run + nod;
    float headAngle = mood < 0.0 ? mix(-0.35, -1.25, -mood) : mix(-0.35, -0.10, mood);
    vec3 nape = chest + vec3(0.0, 0.18 * C, 0.06 * L);
    vec3 skull = nape + pitched(neckAngle) * neckL * (1.0 + 0.2 * grazing);
    vec3 brow = skull + pitched(headAngle) * 0.45 * headL;
    vec3 nose = skull + pitched(headAngle) * 0.92 * headL;

    vec3 coat = look.coat.rgb * (0.88 + 0.24 * inMood.z), belly = look.belly.rgb, shank = look.legs.rgb;
    Tube t = Tube(rump, chest, 0.45 * C, 0.47 * C, 0.74, coat, coat);
    if (which == 1) {
        t = Tube(chest + vec3(0.0, 0.04 * C, -0.05 * L), nape + pitched(neckAngle) * 0.10 * C, 0.42 * C, 0.27 * C, 0.72, coat, coat);
    } else if (which == 2) {
        t = Tube(nape - pitched(neckAngle) * 0.10 * C, skull, 0.30 * C, 0.15 * C, 0.75, coat, coat);
    } else if (which == 3) {
        t = Tube(skull - pitched(headAngle) * 0.08 * headL, brow, 0.25 * headL, 0.21 * headL, 0.85, coat, coat);
    } else if (which == 4) {
        t = Tube(brow, nose, 0.19 * headL, 0.10 * headL, 0.85, coat, mix(shank, vec3(0.03), 0.5));
    } else if (which > 4 && which < 17) {
        int leg = (which - 5) / 3, bone = (which - 5) % 3; // 0 left fore, 1 right fore, 2 left hind, 3 right hind
        float side = (leg & 1) == 0 ? -1.0 : 1.0;
        bool hind = leg >= 2;
        float walkAt = leg == 0 ? 0.25 : leg == 1 ? 0.75 : leg == 2 ? 0.0 : 0.5;
        float trotAt = (leg == 0 || leg == 3) ? 0.0 : 0.5;
        float runAt = leg == 0 ? 0.42 : leg == 1 ? 0.52 : leg == 2 ? 0.0 : 0.09;
        if (bounds) runAt = leg == 0 ? 0.45 : leg == 1 ? 0.55 : 0.0;
        float at = run > 0.5 ? runAt : trot > 0.5 ? trotAt : walkAt;
        float p = fract(phase + at);
        float reach = min(0.5 * carry * stride, 0.62 * S);
        float lift = S * mix(0.10, 0.22, max(trot, run));
        vec2 step_ = p < carry ? vec2(reach * (1.0 - 2.0 * p / carry), 0.0)
                               : vec2(reach * (2.0 * smoothstep(0.0, 1.0, (p - carry) / (1.0 - carry)) - 1.0),
                                      lift * sin(PI * (p - carry) / (1.0 - carry)));
        step_ *= moving;
        vec3 root = hind ? rump : chest;
        vec3 hip = root + vec3(side * 0.14 * C, -0.06 * C, hind ? 0.05 * L : -0.04 * L);
        float leg_m = S - 0.60 * C; // hip to ground when standing
        vec3 foot = vec3(side * mix(0.20, 0.23, lie) * C, step_.y, hip.z + step_.x + lie * (hind ? 0.30 : -0.32) * leg_m);
        // Two bones; the hind joint points back, the fore joint ahead.
        float upper = 0.52 * leg_m, lower = 0.53 * leg_m;
        vec3 line = foot - hip;
        float d = clamp(length(line), 0.15 * leg_m, 0.999 * (upper + lower));
        vec3 dir = normalize(line);
        foot = hip + dir * min(length(line), d);
        float along = (d * d + upper * upper - lower * lower) / (2.0 * d);
        float out_ = sqrt(max(upper * upper - along * along, 0.0));
        vec3 bend = normalize(cross(vec3(1.0, 0.0, 0.0), dir)) * (hind ? 1.0 : -1.0);
        bend = bend.z * (hind ? -1.0 : 1.0) < 0.0 ? -bend : bend;
        vec3 knee = hip + dir * along + bend * out_;
        knee.y = max(knee.y, 0.06 * C);
        if (!hind) {
            vec3 tucked = vec3(side * 0.23 * C, 0.10 * C, hip.z + 0.12 * leg_m);
            knee = mix(knee, tucked, smoothstep(0.25, 1.0, lie));
        }
        vec3 middle = mix(coat, shank, 0.6);
        if (bone == 0) t = Tube(hip, knee, (hind ? 0.24 : 0.17) * C, 0.075 * C, 0.65, coat, middle);
        else if (bone == 1) t = Tube(knee, foot + vec3(0.0, 0.03 * S, 0.0), 0.070 * C, 0.045 * C, 0.9, middle, shank);
        else t = Tube(foot + vec3(0.0, 0.035 * S, -0.005 * S), foot + vec3(0.0, 0.012 * S, 0.03 * S), 0.050 * C, 0.055 * C, 0.9, vec3(0.03), vec3(0.03));
    } else if (which == 17) {
        vec3 root = rump + vec3(0.0, 0.24 * C, -0.26 * C);
        t = Tube(root, root + vec3(0.0, mix(-0.75, 0.6, moving * run), -0.6) * tailL, 0.07 * C, 0.05 * C, 1.0, coat, belly);
    } else if (which == 18 || which == 19) {
        float side = which == 18 ? -1.0 : 1.0;
        float alert = clamp(inMood.x, 0.0, 1.0);
        vec3 root = skull + vec3(side * 0.15 * headL, 0.17 * headL, 0.0);
        vec3 tip = root + normalize(vec3(side * mix(0.8, 0.35, alert), 1.0, mix(-0.7, 0.05, alert) - moving * run)) * earL;
        t = Tube(root, tip, 0.13 * earL + 0.02 * headL, 0.10 * earL, 0.6, coat, mix(coat, shank, 0.5));
    } else if (which > 19) {
        float A = look.more.x;
        if (A <= 0.0 || which >= 28) {
            o.world = inPlace.xyz; // no antlers: every corner in one point, nothing to hit or draw
            return o;
        }
        float side = (which & 1) == 0 ? -1.0 : 1.0;
        vec3 root = skull + vec3(side * 0.10 * headL, 0.20 * headL, 0.04 * headL);
        vec3 fork = root + vec3(side * 0.42, 0.42, -0.26) * A;
        vec3 tip = fork + vec3(side * 0.02, 0.50, 0.16) * A;
        vec3 bone = vec3(0.24, 0.17, 0.10), pale = bone * 1.6;
        int part = (which - 20) / 2;
        if (part == 0) {
            t = Tube(root, fork, 0.048 * A, 0.036 * A, 1.0, bone * 0.7, bone);
        } else if (part == 1) {
            t = Tube(fork, tip, 0.036 * A, 0.014 * A, 1.0, bone, pale);
        } else {
            vec3 at = part == 2 ? mix(root, fork, 0.12) : mix(fork, tip, 0.25);
            vec3 way = part == 2 ? vec3(side * 0.10, 0.16, 0.34) : vec3(side * 0.20, 0.26, 0.24);
            t = Tube(at, at + way * A, 0.029 * A, 0.011 * A, 1.0, bone, pale);
        }
    }

    int cell = local / 6;
    vec2 q = kQuad[local % 6];
    float along = (float(cell / sides) + q.x) / float(rings);
    float angle = (float(cell % sides) + q.y) / float(sides) * 2.0 * PI;
    vec3 axis = t.b - t.a;
    axis = length(axis) > 1e-5 ? normalize(axis) : vec3(0.0, 0.0, 1.0);
    vec3 wide = normalize(abs(axis.x) > 0.95 ? cross(vec3(0, 1, 0), axis) : vec3(1, 0, 0) - axis * axis.x);
    vec3 high = cross(axis, wide);
    // Rings gather at the ends, where the tube closes to a dome.
    float e = sin((along - 0.5) * PI);
    float dome = sqrt(max(1.0 - pow(abs(e), 5.0), 0.0));
    float radius = mix(t.ra, t.rb, 0.5 * e + 0.5) * dome;
    vec3 shift = vec3(0.0);
    if (which == 0) { // one trunk: tucked at the loins, a hare sits with a round back
        float loins = exp(-pow((e + 0.25) / 0.35, 2.0));
        radius *= 1.0 - (bounds ? -0.10 : 0.16) * loins;
        shift.y = (bounds ? 0.30 * (1.0 - 0.7 * moving) + 0.12 * lean / 0.1 : 0.05) * C * loins;
    }
    vec3 around = wide * cos(angle) * t.flat_x + high * sin(angle);
    vec3 p = mix(t.a - axis * 0.55 * t.ra, t.b + axis * 0.55 * t.rb, 0.5 * e + 0.5) + around * radius + shift;
    vec3 n = normalize(wide * cos(angle) / t.flat_x + high * sin(angle) + axis * sign(e) * 2.0 * pow(abs(e), 5.0));

    o.albedo = mix(t.color_a, t.color_b, along);
    if (which == 0) o.albedo = mix(o.albedo, belly, smoothstep(0.25, 0.75, -n.y));
    if (which == 0) o.albedo = mix(o.albedo, belly, 0.8 * smoothstep(0.6, 0.95, -n.z)); // light rump
    o.local = p;
    o.world = inPlace.xyz + rot * (p * inPlace.w);
    o.normal = rot * n;
    // The trunk keeps light from the legs and the belly.
    float open = clamp(p.y / max(S - 0.7 * C, 0.05), 0.0, 1.0);
    o.albedo *= which < 5 ? 1.0 : mix(0.95, 0.72, open);
    return o;
}

FaunaPoint faunaShape(int vertexIndex, int rings, int sides, vec4 inPlace, vec4 inGait, vec4 inUp, vec4 inMood, BeastLook look) {
    if (inMood.w > 2.5) return faunaFish(vertexIndex, rings, sides, inPlace, inGait, inUp, inMood);
    if (inMood.w > 0.5) return faunaBird(vertexIndex, rings, sides, inPlace, inGait, inUp, inMood);
    return faunaBeast(vertexIndex, rings, sides, inPlace, inGait, inUp, inMood, look);
}
#endif
