#include "Game/Inventory.h"

#include <cstdio>
#include <cstdlib>

using Json = nlohmann::json;
using namespace Game;
static void check(bool value, const char *name) {
    std::printf("%s %s\n", value ? "PASS" : "FAIL", name);
    if (!value) std::exit(1);
}

int main() {
    InventoryCatalog catalog;
    std::string error;
    check(catalog.load(Json::array({{{"id", "berry"}, {"max_stack", 4}, {"weight", .25}},
                                   {{"id", "rock"}, {"max_stack", 1}, {"weight", 2.0}}}), error),
          "definitions load");
    Inventory bag;
    check(bag.configure(2, 3.0, error), "capacity configure");
    int changed = 0;
    check(bag.add(catalog, "berry", 5, &changed, error) && changed == 5 && bag.count("berry") == 5,
          "stack split");
    check(!bag.add(catalog, "rock", 2, &changed, error) && bag.count("rock") == 0,
          "capacity atomic");
    check(bag.remove(catalog, "berry", 2, &changed, error) && changed == 2 && bag.count("berry") == 3,
          "remove");
    const Json saved = bag.save();
    Inventory restored;
    check(restored.load(catalog, saved, error) && restored.count("berry") == 3,
          "save load");
    Inventory other;
    check(other.configure(2, 3.0, error) && restored.transferTo(catalog, other, "berry", 2, &changed, error) &&
              changed == 2 && restored.count("berry") == 1 && other.count("berry") == 2,
          "transfer");
    return 0;
}
