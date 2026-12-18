#pragma once

#include <algorithm>
#include <string>
#include <vector>

namespace Game {

struct NpcGroupTags {
    std::string group;
    int rank = -1;
    bool leader = false;
    std::string duty = "auto";
};

inline bool parseNpcGroupTags(const std::vector<std::string>& tags, NpcGroupTags& out) {
    out = {};
    bool hasDuty = false;
    for (const auto& t : tags) {
        if (t.compare(0, 10, "npc_group:") == 0) {
            if (!out.group.empty() || t.size() <= 10 || t.size() > 106 ||
                t.find_first_not_of(" \t", 10) == std::string::npos ||
                t.find_first_of("\r\n") != std::string::npos) {
                return false;
            }
            out.group = t.substr(10);
        } else if (t.compare(0, 9, "npc_rank:") == 0) {
            if (out.rank >= 0 || t.size() < 10 || t.size() > 11 ||
                t.find_first_not_of("0123456789", 9) != std::string::npos) {
                return false;
            }
            out.rank = t[9] - '0';
            if (t.size() == 11) {
                out.rank = out.rank * 10 + t[10] - '0';
            }
        } else if (t == "npc_leader") {
            out.leader = true;
        } else if (t.compare(0, 9, "npc_duty:") == 0) {
            out.duty = t.substr(9);
            if (hasDuty || (out.duty != "auto" && out.duty != "patrol" &&
                            out.duty != "scout" && out.duty != "post")) {
                return false;
            }
            hasDuty = true;
        }
    }
    return true;
}

inline NpcGroupTags readNpcGroupTags(const std::vector<std::string>& tags) {
    NpcGroupTags result;
    if (!parseNpcGroupTags(tags, result)) {
        return {};
    }
    return result;
}

inline std::vector<std::string> writeNpcGroupTags(const std::vector<std::string>& tags,
                                                   const NpcGroupTags& group) {
    std::vector<std::string> result;
    for (const auto& t : tags) {
        if (t != "npc_leader" && t.compare(0, 10, "npc_group:") &&
            t.compare(0, 9, "npc_rank:") && t.compare(0, 9, "npc_duty:")) {
            result.push_back(t);
        }
    }
    if (!group.group.empty()) {
        result.push_back("npc_group:" + group.group);
    }
    if (group.rank >= 0) {
        result.push_back("npc_rank:" + std::to_string(group.rank));
    }
    if (group.leader) {
        result.push_back("npc_leader");
    }
    if (group.duty != "auto") {
        result.push_back("npc_duty:" + group.duty);
    }
    return result;
}

} // namespace Game
