#include "../RayTrophiStudio/source/src/Physics/TerrainPlayback.h"

using TerrainPlayback::SavedOutput;
static_assert(SavedOutput{true, true}.usable(true, false));
static_assert(SavedOutput{true, false}.usable(false, false));
static_assert(!SavedOutput{false, true}.usable(true, false));
static_assert(!SavedOutput{true, false}.usable(true, false));
static_assert(!SavedOutput{true, true, false}.usable(true, false));
static_assert(!SavedOutput{true, true, true, false}.usable(true, false));
static_assert(!SavedOutput{true, true, true, true, false}.usable(true, false));
static_assert(!SavedOutput{true, true}.usable(true, true));

int main() {}
