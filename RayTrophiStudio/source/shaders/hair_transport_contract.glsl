// K-1A: private hair continuation tag (RayPayload size unchanged).
// Values 0..8 retain existing meanings; 17..32 encode a hair budget of 1..16.
#ifndef HAIR_TRANSPORT_CONTRACT_GLSL
#define HAIR_TRANSPORT_CONTRACT_GLSL
const uint HAIR_BOUNCE_BASE = 16u;
const uint HAIR_MAX_BOUNCES = 16u;
const float HAIR_PATH_TMIN = 1e-6;
bool hairBounceTag(uint type) {
    return type > HAIR_BOUNCE_BASE && type <= HAIR_BOUNCE_BASE + HAIR_MAX_BOUNCES;
}
uint hairBounceBudget(uint type) { return type - HAIR_BOUNCE_BASE; }
#endif
