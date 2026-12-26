#pragma once
#include "Atmosphere/NightSky.h"
class World;
namespace AppRuntime {
// Publishes the night inputs (project settings + world calendar) that the
// renderers resolve. Returns true when moon or stars moved enough to redraw.
bool syncNightSky(World& world);
// Same without starting the moon's clock: for the renderer's own world sync.
void publishNightSky(const World& world);
// Main thread: the night of this world now (moon_elevation, illuminated,
// moon_fraction, night). Outside the physical sky `enabled` is false and the
// rest keeps its day values.
atmosphere::NightState currentNight(const World& world);
}
