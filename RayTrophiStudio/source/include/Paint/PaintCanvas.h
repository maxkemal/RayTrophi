#pragma once

#include "Paint/PaintTextureSet.h"

#include <memory>
#include <string>

class Material;

// Making the canvas a paint channel starts from. Nothing here touches the scene or the graphics
// card, so it may run on a worker as long as nobody writes the pixels of `source` meanwhile.
namespace Paint {

struct PaintCanvas {
    std::shared_ptr<Texture> texture; // not uploaded yet
    std::shared_ptr<Texture> source;  // what it was copied from; null when it was filled from the material
    bool seeded = false;
};

std::string paintCanvasName(const std::string& node, const std::string& material, PaintChannel channel);
std::shared_ptr<Texture> paintSourceTexture(const Material& material, PaintChannel channel);
bool isPaintCanvas(const Texture& texture); // made here, so a brush may be writing to it
PaintCanvas makePaintCanvas(const Material* material, const std::shared_ptr<Texture>& source, PaintChannel channel,
                            const std::string& name, int resolution);

} // namespace Paint
