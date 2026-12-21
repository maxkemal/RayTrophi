#ifndef RT_PLANT_CARD_ID_GLSL
#define RT_PLANT_CARD_ID_GLSL

// bit 31: opaque ribbon, bit 30: textured card, bit 29: reserved.
// Bits 16..18 and 19..28 are filled only by the vertex stage.
bool isPlantCard(uint id) {
    return (id & 0xe0000000u) == 0x40000000u;
}

uint previewMaterialIndex(uint id) {
    return isPlantCard(id) ? (id & 0xffffu) : (id & 0x7fffffffu);
}
#endif
