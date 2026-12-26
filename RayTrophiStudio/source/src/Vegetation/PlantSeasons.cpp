#include "PlantSeasons.h"
#include "InstanceGroup.h"
#include "Vegetation/PlantSourceIO.h"

namespace Vegetation {
void bindPlantSeasons(std::span<const InstanceGroup> groups) {
    std::vector<FloweringState::Source> entries;
    for (const auto& g:groups) {
        if (g.transient) continue;
        std::vector<size_t> slots(g.sources.size(),SIZE_MAX);
        for (size_t i=0;i<g.sources.size();++i) {
            const auto& source=g.sources[i];
            bool flower=false;
            for (const auto& mesh:source.flat_meshes)
                if (mesh && PlantSourceIO::flowers(mesh)) {flower=true;break;}
            // Avoid applying the leaf curve to untagged rocks, buildings or props.
            if (!flower && !PlantSourceIO::linked(source)) continue;
            slots[i]=entries.size();
            entries.push_back({source.name,flower,{}});
        }
        for (size_t i=0;i<g.instances.size() && i<g.scatter.keys.size();++i) {
            size_t slot=size_t(g.instances[i].source_index);
            if (slot>=slots.size() || slots[slot]==SIZE_MAX) continue;
            entries[slots[slot]].keys.push_back(g.scatter.keys[i]);
        }
    }
    floweringState().replace(std::move(entries));
}
} // namespace Vegetation
