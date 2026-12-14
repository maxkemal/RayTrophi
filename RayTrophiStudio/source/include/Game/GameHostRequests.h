#pragma once

#include <string>
#include <vector>

namespace Game {

// Requests a game makes of its HOST application (window, process) through
// rule actions (`host.fullscreen`, `host.quit`). The game core never touches
// the window: it queues the request and the host that owns the window (the
// Player) drains the queue once per frame. A host that does not support a
// request (Studio playtest) simply never drains it; the queue is bounded.
struct HostRequest {
    std::string type;          // "fullscreen" | "quit"
    std::string mode;          // fullscreen: "on" | "off" | "toggle"
};

void postHostRequest(HostRequest request);
std::vector<HostRequest> drainHostRequests();
// Requests posted since start-up (drained or not), for status/tests.
unsigned long long hostRequestsPosted();

} // namespace Game
