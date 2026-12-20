#pragma once

#include "Game/GameComponents.h"
#include "Game/NpcGroupTags.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <tuple>

namespace Game {

// Rebuild the roster before the first agent takes a turn. No runtime promotion
// or temporary coverage changes the authored role, tags or waypoint array.
class NpcDutyTeam {
public:
    struct Member {
        NpcGroupTags design;
        std::string leader;
        std::string deputy;
        std::string duty;
        std::string covering;
        int rank = 0;
        int size = 0;
        bool alive = false;
        bool responding = false;
        bool defending = false;
        double firstContact = -100;

        bool routeOnly() const {
            return design.duty == "patrol";
        }
        Vec3 contact{0.f};
        std::array<Vec3, 2> handled{};
        int handledCount = 0;
        Vec3 home{0.f};
        Vec3 feet{0.f};
        Vec3 coverPoint{0.f};
        double lastContact = -100;
        unsigned generation = 0;
    };

private:
    using Roster = std::map<std::string, Member>;
    Roster members;
    unsigned generation = 0;

public:
    void begin() {
        ++generation;
    }

    void enroll(const EntityRecord& rec, const Vec3& feet) {
        const auto& npc = rec.npc_agent;
        if (!npc.enabled || npc.role == "idle" || npc.role == "flee") {
            return;
        }
        auto tags = readNpcGroupTags(rec.tags);
        if (tags.group.empty()) {
            return;
        }
        auto& m = members[rec.entity_id];
        const bool alive = !rec.health.enabled || !rec.health.dead;
        if (tags.group != m.design.group || (alive && !m.alive)) {
            m = Member{};
            m.home = feet;
        }
        m.design = std::move(tags);
        m.generation = generation;
        m.alive = alive;
        m.feet = feet;
        m.rank = m.design.rank >= 0 ? m.design.rank :
            (npc.role == "guard" ? 45 : npc.role == "patrol" ? 35 : 25);
        m.duty = m.design.duty;
        if (m.duty == "auto") {
            m.duty = npc.role == "guard" ? "post" : "patrol";
        }
    }

    void resolve(double now) {
        using Entry = Roster::value_type;
        std::map<std::string, std::vector<Entry*>> groups;
        for (auto it = members.begin(); it != members.end();) {
            if (it->second.generation != generation) {
                it = members.erase(it);
                continue;
            }
            groups[it->second.design.group].push_back(&*it);
            ++it;
        }
        for (auto& pair : groups) {
            auto& group = pair.second;
            std::sort(group.begin(), group.end(), [](const Entry* a, const Entry* b) {
                const auto key = [](const Entry* e) {
                    const auto& m = e->second;
                    return std::tie(m.alive, m.design.leader, m.rank);
                };
                return key(a) == key(b) ? a->first < b->first : key(a) > key(b);
            });
            const auto alive = std::find_if(group.begin(), group.end(),
                [](const Entry* e) { return !e->second.alive; });
            const int count = static_cast<int>(alive - group.begin());
            const bool perimeter = std::any_of(group.begin(), alive, [](const Entry* e) {
                return e->second.routeOnly();
            });
            const int limit = !perimeter && count >= 6 ? 2 : 1;
            int responders = 0;
            for (auto* e : group) {
                auto& m = e->second;
                m.size = count;
                m.leader = count ? group[0]->first : "";
                m.deputy = count > 1 ? group[1]->first : "";
                m.covering.clear();
                if (!m.alive || m.duty == "post" || now - m.lastContact > 3.5 ||
                    responders >= limit) {
                    m.responding = false;
                }
                if (!m.responding || !m.routeOnly()) {
                    m.defending = false;
                }
                if (m.responding) {
                    ++responders;
                }
            }
            // A perimeter observer keeps the assignment until contact expires.
            // Resolve simultaneous sightings by distance, then stable roster order.
            if (perimeter && !responders) {
                Member* first = nullptr;
                for (auto it = group.begin(); it != alive; ++it) {
                    auto& m = (*it)->second;
                    if (!m.routeOnly() || now - m.lastContact > 0.35) {
                        continue;
                    }
                    if (!first || m.firstContact < first->firstContact ||
                        (m.firstContact == first->firstContact &&
                         (m.feet - m.contact).length_squared() <
                         (first->feet - first->contact).length_squared())) {
                        first = &m;
                    }
                }
                if (first) {
                    first->responding = true;
                    ++responders;
                }
            }
            // Keep a small number of active inquiries. Use observations from
            // the previous tick, never iteration order or hidden target data.
            for (int priority = 0; priority < 3 && responders < limit; ++priority) {
                for (auto it = group.begin(); it != alive && responders < limit; ++it) {
                    auto& m = (*it)->second;
                    const int order = m.duty == "scout" ? 0 : (it == group.begin() ? 2 : 1);
                    if (order == priority && m.duty != "post" && !m.responding &&
                        now - m.lastContact <= 0.35) {
                        m.responding = true;
                        ++responders;
                    }
                }
            }
            std::array<Vec3, 2> handled{};
            int used = 0;
            for (auto* e : group) {
                if (e->second.responding && used < 2) {
                    handled[used++] = e->second.contact;
                }
            }
            for (auto* e : group) {
                e->second.handled = handled;
                e->second.handledCount = used;
            }
            // A promoted deputy checks the previous lead's post. Other vacant
            // posts go to nearby available members, one extra post per member.
            for (auto it = alive; it != group.end(); ++it) {
                const auto& lost = (*it)->second;
                Entry* best = nullptr;
                float bestCost = 1.e30f;
                for (auto j = group.begin(); j != alive; ++j) {
                    auto& m = (*j)->second;
                    if (m.duty == "post" || m.routeOnly() || !m.covering.empty()) {
                        continue;
                    }
                    float cost = (m.home - lost.home).length_squared();
                    if (it == alive && j == group.begin() &&
                        (lost.design.leader || lost.rank >= m.rank)) {
                        cost = -1.f;
                    }
                    if (cost < bestCost) {
                        best = *j;
                        bestCost = cost;
                    }
                }
                if (best) {
                    best->second.covering = (*it)->first;
                    best->second.coverPoint = lost.home;
                }
            }
        }
    }

    Member* find(const std::string& id) {
        const auto it = members.find(id);
        return it == members.end() ? nullptr : &it->second;
    }

    static bool handling(const Member* member, const Vec3& point) {
        if (!member) {
            return false;
        }
        for (int i = 0; i < member->handledCount; ++i) {
            if ((member->handled[i] - point).length_squared() <= 64.f) {
                return true;
            }
        }
        return false;
    }

    bool fixedPost(const std::string& id) {
        auto* m = find(id);
        return m && m->duty == "post";
    }

    nlohmann::json status(const std::string& id) {
        const auto* m = find(id);
        if (!m) {
            return nullptr;
        }
        return {{"group", m->design.group}, {"alive", m->alive}, {"rank", m->rank}, {"duty", m->duty},
                {"leader", m->leader}, {"deputy", m->deputy}, {"alive_count", m->size},
                {"covering", m->covering}, {"responding", m->responding},
                {"route_only", m->routeOnly()}, {"defending", m->defending},
                {"rank_auto", m->design.rank < 0}, {"preferred_leader", m->design.leader}};
    }
};

inline NpcDutyTeam& npcDutyTeam() {
    static NpcDutyTeam team;
    return team;
}

} // namespace Game
