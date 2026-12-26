#include "../RayTrophiStudio/source/src/Fauna/FaunaAlerts.h"
#include "../RayTrophiStudio/source/src/Fauna/Sound/FaunaSound.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void require(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

} // namespace

int main() {
    using namespace Fauna;

    // 1. Shared alerts: player + NPC + vehicle + gunshot + manual disturb all appear and expire.
    clearAlerts();
    pushAlert(Vec3(10.0f, 0.0f, 0.0f), 8.0f, AlertSource::Npc, 100.0, 4.0);
    pushAlert(Vec3(20.0f, 0.0f, 0.0f), 25.0f, AlertSource::Gunshot, 100.0, 2.0);
    pushAlert(Vec3(-5.0f, 0.0f, 3.0f), 12.0f, AlertSource::Vehicle, 100.0, 5.0);
    pushAlert(Vec3(1.0f, 0.0f, 1.0f), 6.0f, AlertSource::Manual, 100.0, 3.0);

    Threat player{Vec3(0.0f, 0.0f, 0.0f), Vec3(0.0f), 0.4f};
    std::vector<Threat> threats;
    gatherThreats(101.0, true, player, threats);
    require(threats.size() == 5, "player + 4 alerts active at t=101");

    gatherThreats(102.5, false, player, threats);
    require(threats.size() == 3, "gunshot expired at t=102.5");

    gatherThreats(106.0, false, player, threats);
    require(threats.empty(), "all alerts expired at t=106");

    // Sabotage 1: invalid/negative radius or TTL ignored safely.
    pushAlert(Vec3(0.0f), -5.0f, AlertSource::Gunshot, 100.0, 2.0);
    pushAlert(Vec3(0.0f), 5.0f, AlertSource::Gunshot, 100.0, -1.0);
    require(activeAlertCount(100.0) == 0, "invalid alerts rejected");

    // Automatic fire is one alert; a clock restart forgets the old ones; the deaf do not hear shots.
    for (int i = 0; i < 100; ++i) {
        pushAlert(Vec3(0.02f * float(i), 0.0f, 0.0f), 60.0f, AlertSource::Gunshot, 200.0 + 0.05 * i, 3.0);
    }
    pushAlert(Vec3(3.0f, 0.0f, 0.0f), 0.4f, AlertSource::Npc, 205.0, 0.5);
    require(activeAlertCount(205.0) == 2, "a burst stays one alert and keeps the NPC");
    gatherThreats(205.0, false, player, threats, false);
    require(threats.size() == 1 && threats[0].radius < 1.0f, "insects and fish do not hear the shot");
    gatherThreats(1.0, false, player, threats);
    require(threats.empty(), "alerts from before a clock restart are dropped");

    // 2. Scatter habitat tags: imported flower/shrub/canopy/carrion tags update revision.
    clearAllScatterHabitatTags();
    const uint64_t rev0 = scatterHabitatTagRevision();
    AttractorKind k = AttractorKind::Count;
    require(parseAttractorKind("flower", k) && k == AttractorKind::Flower, "parse flower");
    require(parseAttractorKind("shrub", k) && k == AttractorKind::Shrub, "parse shrub");
    require(parseAttractorKind("canopy", k) && k == AttractorKind::Canopy, "parse canopy");
    require(parseAttractorKind("carrion", k) && k == AttractorKind::Carrion, "parse carrion");
    // Sabotage 2: unknown habitat tag rejected.
    require(!parseAttractorKind("lava_pit", k), "unknown habitat tag rejected");

    setScatterHabitatTag("imported_meadow_flowers", AttractorKind::Flower);
    require(scatterHabitatTagRevision() > rev0, "tag revision bumped");
    require(scatterHabitatTag("imported_meadow_flowers", k) && k == AttractorKind::Flower,
            "lookup flower tag");
    clearScatterHabitatTag("imported_meadow_flowers");
    require(!scatterHabitatTag("imported_meadow_flowers", k), "cleared tag");

    std::string error;
    setScatterHabitatTag("meadow", AttractorKind::Flower);
    const auto saved = scatterHabitatTagsJson();
    clearAllScatterHabitatTags();
    require(loadScatterHabitatTags(saved, error) && scatterHabitatTag("meadow", k), "tags round trip");
    require(!loadScatterHabitatTags({{"meadow", "lava"}}, error) && scatterHabitatTag("meadow", k),
            "a bad tag list changes nothing");

    // 3. Data-driven sound name mapping (zero species names in C++).
    require(Sound::kindFromName("wolf_howl") == Sound::Kind::WolfHowl, "wolf_howl");
    require(Sound::kindFromName("bee_buzz") == Sound::Kind::BeeBuzz, "bee_buzz");
    require(Sound::kindFromName("sparrow_chirp") == Sound::Kind::SparrowChirp, "sparrow_chirp");
    require(Sound::kindFromName("nonexistent") == Sound::Kind::Silent, "unknown sound -> Silent");

    std::cout << "PASS fauna_alerts_test (" << g_checks << " checks)\n";
    return 0;
}
