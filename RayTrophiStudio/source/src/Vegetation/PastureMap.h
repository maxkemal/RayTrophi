#pragma once
#include "LiveWorld/Habitat.h"
#include "Vegetation/ScatterVisibility.h"
#include <array>
#include <span>

namespace Vegetation {
// Square grid in world XZ, row-major. Negative inputs mean no observation.
// Soil capacities and forage are dry kg/m², plants contribute kg per instance.
class PastureMap final : public LiveWorld::Habitat {
  public:
    struct Terrain {
        float height = 0, slopeDeg = -1, waterDepth = -1;
        float capacity = -1, grass = -1, browse = -1, cover = -1;
        bool blocked = false;
    };
    struct Plant {
        int group;
        size_t index;
        LiveWorld::EntityKey key;
        Vec3 at;
        float grassKg, browseKg, cover;
        bool visible;
    };
    // Traits indexed by the group's source slot. The application chooses
    // species yields, never derive forage from a display name.
    struct Yield { float grassKg, browseKg, cover; };
    template<class Group,class Visible>
    static void appendGroup(std::vector<Plant>& plants,const Group& group,
                            std::span<const Yield> yields,Visible visible) {
        if (group.transient) return;
        const auto& rest=group.initial_instances.size()==group.instances.size()
            ? group.initial_instances : group.instances;
        for (size_t i=0;i<rest.size() && i<group.scatter.keys.size();++i) {
            auto slot=size_t(rest[i].source_index);
            if (slot>=yields.size()) continue;
            const auto& y=yields[slot];
            plants.push_back({group.id,i,group.scatter.keys[i],rest[i].position,
                              y.grassKg,y.browseKg,y.cover,visible(group,i)});
        }
    }
    // Rebuild on changes to placement, terrain or source traits. Visibility alone
    // is updated through sync. The caller supplies the initial visibility snapshot.
    bool build(Vec3 origin, float metres, unsigned side, std::span<const Terrain> terrain,
               std::span<const Plant> plants, const ScatterJournal& journal);
    template<class Visible>
    void sync(const ScatterJournal& journal, Visible visible) {
        touched_ = 0;
        auto apply = [&](auto& row, bool on) {
            if (row.visible == on) return;
            row.visible = on;
            refresh(row.cell);
        };
        bool all = journal.read(cursor_, [&](const ScatterEdit& e) {
            auto it = rows_.find({e.group_id,e.index});
            if (it != rows_.end() && it->second.key == e.key) apply(it->second,e.visible);
        });
        if (all) for (auto& [id,row] : rows_) apply(row,visible(id.group,id.index));
        if (touched_) ++revision_;
    }
    // Visits grass plants in cells bitten since the last call whose whole mass has been
    // eaten. `gone(key)` returns true when the removal was recorded; the cell's debt then
    // drops by that plant, because sync() will take its mass out of the cell.
    template<class Gone>
    void eatenPlants(const LiveWorld::ClockSample& clock, Gone&& gone) {
        for (const size_t i : bitten_) {
            auto& t = tiles_[i];
            t.bitten = false;
            double debt = deficit(t, clock.seconds);
            for (const auto& id : t.sources) {
                const auto& row = rows_.at(id);
                if (!row.visible || !(row.grass > 0) || row.grass > debt || !row.key.valid()) continue;
                if (gone(row.key)) debt -= row.grass;
            }
            t.eaten = debt;
            t.when = clock.seconds;
        }
        bitten_.clear();
    }
    float applyIntake(const Vec3&, float kg, const LiveWorld::ClockSample&);
    LiveWorld::HabitatSample sample(const Vec3&, const LiveWorld::ClockSample&) const override;
    LiveWorld::Place find(LiveWorld::Resource, const Vec3&, float, const LiveWorld::ClockSample&) const override;
    uint64_t revision() const override { return revision_; }
    size_t touched() const { return touched_; }

  private:
    struct Id { int group; size_t index; bool operator==(const Id&) const = default; };
    struct Hash { size_t operator()(Id id) const { return LiveWorld::mix(uint64_t(id.group)) ^ id.index; } };
    struct Row { LiveWorld::EntityKey key; size_t cell; float grass,browse,cover; bool visible; };
    struct Tile {
        Terrain soil;
        std::vector<Id> sources;
        std::array<float,4> amount{};
        float walk = -1;
        double eaten = 0, when = 0;
        bool bitten = false; // listed in bitten_
    };
    struct Node { std::array<float,4> high{-1,-1,-1,-1}; };
    std::vector<Tile> tiles_;
    std::vector<size_t> bitten_;
    std::vector<Node> tree_;
    std::unordered_map<Id,Row,Hash> rows_;
    ScatterCursor cursor_;
    Vec3 origin_{0,0,0};
    unsigned side_ = 0, span_ = 1;
    float metres_ = 1;
    uint64_t revision_ = 0;
    size_t touched_ = 0;
    size_t cell(const Vec3&) const;
    void refresh(size_t);
    static double deficit(const Tile&, double seconds);
};
} // namespace Vegetation
