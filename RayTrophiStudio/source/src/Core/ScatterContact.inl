// Included once by PlayerCharacterController.cpp. Units are instance-local,
// relative to the source's bottom pivot. No renderer handles or LOD state.
#include "Core/AnimalScatter.h"
namespace AppRuntime {
namespace {
using ScatterRules = std::vector<ScatterContactRule>;

ScatterRules parseScatterContacts(const json& set) {
    ScatterRules result;
    if (!set.contains("scatter")) return result;
    const auto& list = set.at("scatter");
    if (!list.is_array()) invalid("colliders.scatter must be an array");
    for (const auto& row : list) {
        if (!row.is_object()) invalid("scatter contact must be an object");
        for (auto it = row.begin(); it != row.end(); ++it) {
            const auto& k = it.key();
            if (k != "group" && k != "source" && k != "kind" &&
                k != "radius" && k != "height") invalid("unknown scatter contact key: "+k);
        }
        ScatterContactRule rule;
        rule.group = text(row,"group");
        rule.source = text(row,"source");
        const auto kind = text(row,"kind");
        if (rule.group.empty() || (kind != "solid" && kind != "touch") ||
            !row.contains("radius") || !row.contains("height"))
            invalid("scatter requires group, kind (solid or touch), radius and height");
        rule.solid = kind == "solid";
        rule.radius = scalar(row,"radius",0.f,.005f,100.f);
        rule.height = scalar(row,"height",0.f,.01f,1000.f);
        for (const auto& other : result)
            if (other.group == rule.group && (other.source.empty() || rule.source.empty() ||
                    other.source == rule.source))
                invalid("overlapping scatter contact rules: "+rule.group);
        result.push_back(std::move(rule));
    }
    return result;
}

json colliderSettings(const CharacterControllerConfig& c) {
    if (!c.colliders_object_form && c.collider_mode == ColliderMode::List &&
        c.collider_exclude.empty() && c.scatter_contacts.empty()) return c.colliders;
    json value = {{"mode",colliderModeNames[static_cast<size_t>(c.collider_mode)]},
                  {"include",c.colliders},{"exclude",c.collider_exclude}};
    for (const auto& r : c.scatter_contacts) {
        json entry = {{"group",r.group},{"kind",r.solid ? "solid" : "touch"},
                      {"radius",r.radius},{"height",r.height}};
        if (!r.source.empty()) entry["source"] = r.source;
        value["scatter"].push_back(std::move(entry));
    }
    return value;
}
} // namespace

static const InstanceGroup* contactSource(const ScatterContactRule& rule) {
    const InstanceGroup* source=nullptr;
    for (const auto& g : InstanceManager::getInstance().getGroups()) {
        if (g.transient || g.name!=rule.group) continue;
        if (source) return nullptr;
        source=&g;
    }
    if (!source || source->point_sphere_mode || source->sources.empty()) return nullptr;
    if (!rule.source.empty() && std::count_if(source->sources.begin(),source->sources.end(),
            [&](const auto& s){return s.name==rule.source;})!=1) return nullptr;
    return source;
}

void validateScatterContacts(const CharacterControllerConfig& config) {
    for (const auto& rule : config.scatter_contacts) {
        if (std::find(config.collider_exclude.begin(),config.collider_exclude.end(),
                      rule.group)!=config.collider_exclude.end()) continue;
        if (!contactSource(rule))
            invalid("scatter group/source missing, ambiguous or unsupported: "+rule.group+"/"+rule.source);
    }
}

struct ScatterContactBatch {
    struct Zone { Vec3 base, tip; float radius; size_t group,slot; };
    AnimalBends bends;
    struct Contact { std::string name; bool inside = false, next = false; };
    std::vector<Contact> groups;
    std::vector<Zone> zones;
    std::unordered_map<uint64_t,std::vector<size_t>> cells;
    std::vector<size_t> large;
    size_t solids = 0, unresolved = 0;

    static int cell(float x) {
        return int(std::floor(std::clamp(x/4.f,-1.e8f,1.e8f)));
    }
    static uint64_t key(int x, int z) {
        return uint64_t(uint32_t(x)) << 32 | uint32_t(z);
    }

    // A single closed, outward-wound static mesh per group. Applying the
    // full affine transform also handles slope alignment and unequal axes.
    static void addSolid(JoltBodyDesc& body, const Matrix4x4& m,
                         const ScatterContactRule& rule, bool mirror) {
        const auto start = uint32_t(body.mesh_vertices.size());
        constexpr uint32_t sides = 12;
        for (uint32_t i=0; i<sides; ++i) {
            const float a = 6.283185307f*i/sides;
            Vec3 v(rule.radius*std::cos(a),0.f,rule.radius*std::sin(a));
            body.mesh_vertices.push_back(m.transform_point(v));
            v.y = rule.height;
            body.mesh_vertices.push_back(m.transform_point(v));
        }
        auto face = [&](uint32_t a,uint32_t b,uint32_t c) {
            if (mirror) std::swap(b,c);
            body.mesh_indices.insert(body.mesh_indices.end(),{start+a,start+b,start+c});
        };
        for (uint32_t i=0; i<sides; ++i) {
            const auto a=2*i, b=2*((i+1)%sides);
            face(a,a+1,b); face(b,a+1,b+1);
            if (i && i+1<sides) { face(0,a,b); face(1,b+1,a+1); }
        }
    }

    void addZone(const Zone& z, float playerRadius) {
        const auto id = zones.size();
        zones.push_back(z);
        const float pad = z.radius + playerRadius;
        const int x0=cell((std::min)(z.base.x,z.tip.x)-pad);
        const int x1=cell((std::max)(z.base.x,z.tip.x)+pad);
        const int z0=cell((std::min)(z.base.z,z.tip.z)-pad);
        const int z1=cell((std::max)(z.base.z,z.tip.z)+pad);
        if (int64_t(x1-x0+1)*(z1-z0+1)>64) { large.push_back(id); return; }
        for (int x=x0;x<=x1;++x) for (int y=z0;y<=z1;++y)
            cells[key(x,y)].push_back(id);
    }

    std::vector<uint32_t> bodies;
    std::string name;
    uint64_t sourceId = 0, generation = 0;

    bool build(const CharacterControllerConfig& config, JoltWorld& world) {
        const auto& manager = InstanceManager::getInstance();
        for (const auto& rule : config.scatter_contacts) {
            if (rule.group != name) continue;
            if (std::find(config.collider_exclude.begin(),config.collider_exclude.end(),
                          rule.group)!=config.collider_exclude.end()) continue;
            const auto* source=contactSource(rule);
            // A previously valid group may have been deleted after authoring.
            // Do not disable the entire controller or keep a stale body.
            if (!source) { ++unresolved; continue; }
            sourceId = source->scatter.source();
            generation = manager.scatterVisibilityGeneration(sourceId);
            auto contact = std::find_if(groups.begin(),groups.end(),
                [&](const auto& g){return g.name==rule.group;});
            const size_t group = size_t(contact-groups.begin());
            if (contact==groups.end()) groups.push_back({rule.group});
            JoltBodyDesc body;
            body.dynamic=false;
            body.motion_type=JoltMotionType::Static;
            body.shape=JoltShapeType::Mesh;
            const auto& rest = source->initial_instances.size() == source->instances.size()
                ? source->initial_instances : source->instances;
            for (size_t i = 0; i < rest.size(); ++i) {
                if (!manager.isScatterVisible(*source, i)) continue;
                const auto& instance = rest[i];
                const auto index = size_t(instance.source_index);
                if (index>=source->sources.size()) continue;
                if (!rule.source.empty() && source->sources[index].name!=rule.source) continue;
                const auto& s=instance.scale;
                if (s.x==0 || s.y==0 || s.z==0) continue;
                const auto m=instance.toMatrix();
                const auto base=instance.position;
                const auto tip=m.transform_point(Vec3(0.f,rule.height,0.f));
                // Use the largest stretch in the local XZ plane. A tall
                // upright blade must not gain width from its vertical scale.
                const Vec3 x=m.transform_point(Vec3(rule.radius,0.f,0.f))-base;
                const Vec3 z=m.transform_point(Vec3(0.f,0.f,rule.radius))-base;
                const float a=x.dot(x), b=x.dot(z), d=z.dot(z);
                const float radius=std::sqrt(.5f*(a+d+std::hypot(a-d,2.f*b)));
                if (!std::isfinite(base.length()) || !std::isfinite(tip.length()) ||
                    !std::isfinite(radius)) return false;
                if (rule.solid) {
                    if (body.mesh_vertices.size()>UINT32_MAX-24u) return false;
                    addSolid(body,m,rule,((s.x<0)!=(s.y<0))!=(s.z<0));
                    ++solids;
                } else {
                    const auto axis=tip-base;
                    const float length=axis.length();
                    if (!(length>0.f)) continue;
                    const float cap=(std::min)(radius,length*.5f);
                    const auto inset=axis*(cap/length);
                    addZone({base+inset,tip-inset,radius,group,i},config.capsule_radius);
                }
            }
            if (!body.mesh_indices.empty()) {
                const auto id=world.createBody(body);
                if (id==kInvalidBody) return false;
                bodies.push_back(id);
            }
        }
        return true;
    }

    // Closest points of two finite capsule axes, including the sphere case.
    static bool overlap(const Zone& zone, Vec3 p, Vec3 q, float r) {
        const Vec3 u=q-p, v=zone.tip-zone.base, w=p-zone.base;
        const float a=u.dot(u), b=u.dot(v), c=v.dot(v), d=u.dot(w), e=v.dot(w);
        const float det=a*c-b*b;
        float s=det>1e-7f*a*c ? std::clamp((b*e-c*d)/det,0.f,1.f) : 0.f;
        float t=c>0.f ? std::clamp((b*s+e)/c,0.f,1.f) : 0.f;
        if (a>0.f) s=std::clamp((b*t-d)/a,0.f,1.f);
        const Vec3 delta=w+u*s-v*t;
        return delta.dot(delta) <= (r+zone.radius)*(r+zone.radius);
    }

    template<class Visit>
    void query(Vec3 p, Vec3 q, float pad, Visit visit) const {
        for (int x=cell((std::min)(p.x,q.x)-pad);x<=cell((std::max)(p.x,q.x)+pad);++x)
            for (int y=cell((std::min)(p.z,q.z)-pad);y<=cell((std::max)(p.z,q.z)+pad);++y) {
                auto it=cells.find(key(x,y));
                if (it!=cells.end()) for (auto id:it->second) visit(id);
            }
        for (auto id:large) visit(id);
    }

    template<class Notify>
    void update(Vec3 feet, Vec3 up, float h, float r, Notify notify) {
        const Vec3 p=feet+up*r, q=feet+up*(h-r);
        auto visit=[&](size_t id) {
            const auto& z=zones[id];
            auto& g=groups[z.group];
            if (!g.next) g.next=overlap(z,p,q,r);
        };
        query(p,q,0,visit);
        for (auto& g:groups) {
            if (g.inside!=g.next) notify(g.name,g.next);
            g.inside=g.next;
            g.next=false;
        }
    }
};

struct ScatterContacts {
    using Names = std::vector<std::pair<uint32_t, std::string>>;
    std::vector<ScatterContactBatch> batches;
    size_t solids = 0, unresolved = 0, touchCount = 0;
    uint64_t builds = 0;

    bool bent=false;
    template<class Groups>
    void updateAnimals(Vec3 eye, std::span<const Fauna::AnimalPose> poses,
                       std::span<const Fauna::AnimalSpeciesInfo> species, Groups& instances) {
        if (poses.empty() && !bent) return;
        AnimalScatter selected;
        selected.select(eye,poses);
        bent=false;
        for (auto& batch:batches) {
            if (batch.zones.empty() && batch.bends.last.empty()) continue;
            auto it=std::find_if(instances.begin(),instances.end(),[&](auto& g){
                return !g.transient && g.name==batch.name && g.scatter.source()==batch.sourceId;
            });
            if (it==instances.end()) { batch.bends.last.clear(); continue; }
            batch.bends.restore(*it);
            for (size_t i=0;i<selected.count;++i) {
                auto& a=*selected.nearest[i].pose;
                if (a.species>=species.size()) continue;
                auto& info=species[a.species];
                float h=info.shoulder_m*a.scale;
                float r=(std::min)(.5f*h,.25f*info.length_m*a.scale);
                if (h>100.f || !(r>0) || !std::isfinite(h) || !std::isfinite(r)) continue;
                Vec3 p=a.at+a.up*r,q=a.at+a.up*(h-r);
                batch.query(p,q,r,[&](size_t id) {
                    auto& z=batch.zones[id];
                    if (batch.overlap(z,p,q,r)) batch.bends.apply(*it,z.slot,a.at);
                });
            }
            bent |= !batch.bends.last.empty();
        }
    }

    bool replace(ScatterContactBatch& batch, const CharacterControllerConfig& config,
                 JoltWorld& world, std::vector<uint32_t>& owned, Names& names) {
        ScatterContactBatch next;
        next.name = batch.name;
        if (!next.build(config, world)) {
            for (auto id : next.bodies) world.removeBody(id);
            return false; // keep the old handles and retry at the next step
        }
        if (!batch.groups.empty() && !next.groups.empty()) {
            next.groups.front().inside = batch.groups.front().inside;
        }
        for (auto id : batch.bodies) {
            world.removeBody(id);
            std::erase(owned, id);
            std::erase_if(names, [id](const auto& pair) { return pair.first == id; });
        }
        for (auto id : next.bodies) {
            owned.push_back(id);
            names.emplace_back(id, next.name);
            ++builds;
        }
        solids = solids - batch.solids + next.solids;
        unresolved = unresolved - batch.unresolved + next.unresolved;
        touchCount = touchCount - batch.zones.size() + next.zones.size();
        next.bends=std::move(batch.bends);
        batch = std::move(next);
        return true;
    }

    bool prepare(const CharacterControllerConfig& config, JoltWorld& world,
                 std::vector<uint32_t>& owned, Names& names) {
        for (const auto& rule : config.scatter_contacts) {
            if (std::any_of(batches.begin(), batches.end(), [&](const auto& batch) {
                    return batch.name == rule.group;
                })) continue;
            auto& batch = batches.emplace_back();
            batch.name = rule.group;
            if (!replace(batch, config, world, owned, names)) return false;
        }
        return true;
    }

    void refresh(const CharacterControllerConfig& config, JoltWorld& world,
                 std::vector<uint32_t>& owned, Names& names) {
        const auto& manager = InstanceManager::getInstance();
        for (auto& batch : batches) {
            if (batch.generation == manager.scatterVisibilityGeneration(batch.sourceId)) continue;
            replace(batch, config, world, owned, names);
        }
    }

    template<class Notify>
    void update(Vec3 feet, Vec3 up, float height, float radius, Notify notify) {
        for (auto& batch : batches) batch.update(feet, up, height, radius, notify);
    }
};
} // namespace AppRuntime
