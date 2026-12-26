#include "CreatureModelReport.h"
#include "CreatureModelStatus.h"
#include "../AnimalSceneFeed.h"
#include "../BirdSceneFeed.h"
#include "../FishSceneFeed.h"
#include "../FaunaHost.h"

namespace Fauna::Render {
void reportCreatureModels(nlohmann::json& rows) {
    rows = nlohmann::json::array();
    ModelReport::groupRows(rows, CreatureKind::Animal, "animals", animalSpecies());
    ModelReport::groupRows(rows, CreatureKind::Bird, "birds", birdSpecies());
    ModelReport::groupRows(rows, CreatureKind::Fish, "fish", fishSpecies());
    ModelReport::groupRows(rows, CreatureKind::Insect, "insects", drawFrame().species);
}
} // namespace Fauna::Render
