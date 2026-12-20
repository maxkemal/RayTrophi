#pragma once

#include <string>

namespace TextureBakeService {

struct Status {
    bool running = false;
    int done = 0;
    int total = 0;
    int reused = 0;
    int migrated = 0;
    int built = 0;
    int failed = 0;
    bool projectChanged = false;
};

bool start(std::string* outError = nullptr);
bool locked();
void tick();
Status status();

} // namespace TextureBakeService
