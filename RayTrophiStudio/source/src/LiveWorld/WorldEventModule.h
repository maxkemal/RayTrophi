#pragma once
struct SceneData;
namespace Game { class ModuleRegistry; }
namespace Fauna { struct AnimalInput; }
namespace LiveWorld {
void bindCombat(Fauna::AnimalInput& input);
void registerWorldEvents(Game::ModuleRegistry&);
}
