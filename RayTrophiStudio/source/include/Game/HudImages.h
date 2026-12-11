#pragma once

#include "imgui.h"

#include <string>

namespace Game {

// HUD icon images: project-relative image files (PNG/JPG/TGA/BMP) decoded once and cached
// as UI textures. The engine knows no icon names; an icon set is a project asset.
//
// Studio and the Player's non-Vulkan fallback upload through the SDL renderer; the Player
// on Windows/Android uses PlayerSwapchainPresenter::createUiTexture (ImGui Vulkan backend).
// hudImageAcquire creates textures, so call it only from the UI thread while drawing.

// Resolves `path` (project-relative, see hudImagePathValid) and returns the cached texture.
// Returns false (and caches the failure) when the file is missing or cannot be decoded.
bool hudImageAcquire(const std::string &path, ImTextureRef &ref, int &width, int &height);

// "" when the image is loaded or loadable, else "not_found" or "decode_failed". Never creates
// a texture, so it is safe from any thread (hud.status).
std::string hudImageProblem(const std::string &path);

// Project-relative image path rule shared by the HUD parser: non-empty, no drive/absolute
// root, no ".." segment, extension png/jpg/jpeg/tga/bmp.
bool hudImagePathValid(const std::string &path);

// Destroys every cached texture (project switch / shutdown).
void hudImagesRelease();

} // namespace Game
