#pragma once

#include <string>

namespace VfxTimeline {
bool available(const std::string& id);
float draw(const std::string& id);
void transport(const std::string& id, bool play, bool pause, bool stop);
void seek(const std::string& id, float seconds);
void scrubItem(const std::string& id, float seconds, bool changed);
} // namespace VfxTimeline
