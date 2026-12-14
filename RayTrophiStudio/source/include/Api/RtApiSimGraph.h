#pragma once
/*
* RtApiSimGraph.h - rtapi facade, simulation node graphs, scoped graphs and attribute discovery.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Vec3.h"

#include <cstdint>
#include <string>
#include <vector>

namespace NodeSystem { namespace Sim { class SimulationNodeGraph; } }

namespace rtapi {

// ---------------------------------------------------------------------------
// Simulation node graph (Faz N0/N1/N2).
// docs/dev/NODE_SIMULATION_ARCHITECTURE_PLAN.md, BOLUM D.
//
// ★★ The graph DRIVES the existing solvers; it is not a simulation core and it
// owns no state. Evaluating it produces COMMANDS — an intent the caller can
// inspect without anything being applied. That separation is what lets a script
// verify a graph's meaning without running a simulation.
struct SimCommandInfo {
    std::string kind;        // "bind_domain", "set_parameter", "couple"
    // "domain" | "object" | "world" — which storage this command targets.
    // Only set_parameter reads this today: a World command carries no target
    // name (there is exactly one world), so the apply layer needs this to
    // tell "domain command with an empty target" (an error) apart from
    // "world command, which has none by design".
    std::string scope = "domain";
    std::string target;      // domain/object NAME — identity, never a handle
    std::string key;
    float       value = 0.0f;
    std::string text;
    uint32_t    source_node = 0;
};
// ★ A node asking for a restart REPORTS it; nothing acts on it. Discarding a
// running simulation is the user's decision, and doing it silently is the
// failure shape this codebase keeps rediscovering.
struct SimRestartRequest {
    uint32_t    node_id = 0;
    std::string reason;
};
struct SimGraphEvaluation {
    bool evaluated = false;
    // ★★ Why a graph produced nothing. An empty command list on a graph that was
    // never found must not read as "this graph declares no commands" — that is
    // the "a default is not a measurement" shape. `evaluated` false plus this
    // string says the reading was not taken.
    std::string error;
    std::vector<SimCommandInfo>   commands;        // topological order IS meaningful
    std::vector<SimRestartRequest> restart_requests;
};
// One opt-in parameter on a Solver / Domain Settings node.
//
// ★★★ `in_use` false does NOT mean "zero". It means this graph has no opinion
// about the parameter and will not write it. Collapsing the two would make an
// untouched dial overwrite an authored value with a number nobody chose.
struct SimNodeField {
    std::string key;          // the same name readParameter/writeParameter use
    bool        in_use = false;
    float       value = 0.0f;
    // Applying this field would discard the accumulated simulation state.
    // Reported per field so the prompt can name the one dial responsible.
    bool        requires_restart = false;
};

struct SimNodeInfo {
    uint32_t    id = 0;
    // The implicit node naming this graph's owner. It cannot be retargeted, so a
    // panel should draw it pinned rather than offering an editable name field.
    bool        is_owner_node = false;
    std::string type_id;
    std::string display_name;
    bool        enabled = true;
    int         input_count = 0;
    int         output_count = 0;
    std::string domain;      // DomainRef nodes
    std::string channel;     // Field nodes
    std::string source;      // "grid" | "attribute"
    // Field Inspect only. ★ `stats_available` false means the value could NOT be
    // measured; it is not the same as a field that measured zero.
    bool     has_stats = false;
    bool     stats_available = false;
    uint32_t particle_count = 0;   // elements measured
    // ★★ The backing array can be LONGER than the particle count — a granular
    // array outlived six removed particles on 2026-08-17. `array_in_sync` false
    // means the solver's arrays disagree with each other; the statistics above
    // still describe the live particles only.
    uint32_t array_size = 0;
    bool     array_in_sync = true;
    // ★★★ Surface Inspect only. False means the reading is the host mirror as of
    // the last readback — or, before any readback, the INITIALISATION values.
    // Measured 2026-08-17: fuel_remaining = -1 across a whole crate is the
    // "not seeded yet" sentinel, not a fuel level.
    bool     host_fresh = true;
    // ★ double: substance_tag is a uint32 identity and a float rounds it into a
    // DIFFERENT identity past 2^24 (measured: ...163 read back as ...160).
    double   min_value = 0.0;
    double   max_value = 0.0;
    double   mean_value = 0.0;
    // Cache node only. ★★★ `cache_stale` true means a cache EXISTS and was built
    // from a DIFFERENT authored config — it still serves frames, and they
    // describe a scene that no longer exists. Nothing else tells it apart from a
    // healthy cache, which is how stale physics reaches a render.
    bool     has_cache_status = false;
    bool     cache_valid = false;
    bool     cache_baking = false;
    bool     cache_stale = false;
    uint32_t cache_ram_frames = 0;
    // Solver / Domain Settings nodes. Empty for every other node type.
    // ★ Published so a script can DISCOVER which parameters a node offers
    // instead of reading the source — the same reason the attribute naming
    // layer exists.
    std::vector<SimNodeField> fields;
};
// ── Scoped simulation graphs ────────────────────────────────────────────────
//
// Decision record: docs/dev/SIMULATION_NODE_OBJECT_MODEL.md, section 8 steps 1-2.
//
// ★★★ A graph belongs to a NAMED scene entity: an object, a domain, or the
// world. There is no "the" simulation graph any more, and — deliberately — no
// optional scope argument. "Use the active domain" is exactly the silent
// assumption this repository keeps paying for: the call succeeds, configures a
// different entity, and no later reading contradicts it.
//
// scope is "object" | "domain" | "world"; owner is the entity's name, and is
// ignored for "world" because there is only one.
struct SimGraphRef {
    std::string scope;
    std::string owner;
    uint32_t    node_count = 0;
    // The implicit node naming this graph's owner. 0 means the scope has none —
    // World, which has no owner node by design (there is only one world, so
    // there is no name to pick between; see section 8 step 4).
    uint32_t    owner_node = 0;
    // ★★★ The named entity is GONE, but the graph is still here. Removing a
    // domain drops its graph at that one call site; objects are deleted through
    // several paths (command history, UI, project load), so instead of claiming
    // to have hooked them all this is MEASURED and reported. A stranded graph
    // still draws and still accepts edits while driving nothing — the fracture
    // UI state shape — and a flag nobody can read is how that stays invisible.
    bool        owner_missing = false;
};
std::vector<SimGraphRef> simGraphList();
// Idempotent: creating an existing graph succeeds and changes nothing. Fails
// when the named entity does not exist, so a typo cannot produce a live graph
// that drives nothing.
Result simGraphCreate(const std::string& scope, const std::string& owner);
Result simGraphDelete(const std::string& scope, const std::string& owner);

// ★★★ The editor panel draws THIS object; it does not keep a copy. A panel that
// mirrors state the core owns is how the fracture UI cache outlived a scene
// change and how the panel came to disagree with the solver — so the drawing
// surface is given the original, never a snapshot.
//
// ★★ Returns null when no graph exists for the scope. The panel must say so
// rather than fall back to another graph: showing one owner's nodes under
// another's name is the panel-lies failure this layer exists to end.
// Forward-declared to keep solver/node headers out of the API header (D.4).
NodeSystem::Sim::SimulationNodeGraph* simulationGraph(const std::string& scope,
                                                      const std::string& owner);
// Discoverability, which is the whole point of the naming layer: until now the
// only way to learn an attribute existed was to read the solver source.
std::vector<std::string> simListAttributes(const std::string& domain);
// Same, for per-object surface (MSF) attributes: temperature, char, melt,
// surface_water_kg_m2, fuel_remaining, mass_loss. N5.
std::vector<std::string> simListSurfaceAttributes(const std::string& object);
// ── Unified attribute discovery + measurement (rt.attr) ─────────────────────
//
// Decision record: docs/dev/SIMULATION_NODE_OBJECT_MODEL.md, section 9.5-9.6.
// `simListAttributes`/`simListSurfaceAttributes` above are the domain/object
// halves of the SAME naming layer, kept split because that is how the panel's
// Field Inspect / Surface Inspect node pickers happen to consume them. This is
// the one script/IPC surface that merges them, and adds the half that never
// had a caller-facing path at all: measuring a named attribute did not exist
// outside placing a Field/Surface Inspect node in a graph and evaluating it.
//
// scope is "object" | "domain" | "world"; id is the entity's name, ignored for
// "world" because there is only one.
struct AttrStatsInfo {
    // ★ false means the value could NOT be measured — no live particles, no
    // MSF field, unknown name. Not the same as a field that measured zero;
    // collapsing the two is the "a default is not a measurement" mistake.
    bool     available = false;
    uint32_t count = 0;         // elements actually counted
    uint32_t array_size = 0;    // backing array length
    bool     in_sync = true;    // array_size == count; false = solver arrays disagree
    double   min_value = 0.0;
    double   max_value = 0.0;
    double   mean_value = 0.0;
};
std::vector<std::string> listAttributes(const std::string& scope, const std::string& id);
Result getAttributeStats(const std::string& scope, const std::string& id,
                         const std::string& name, AttrStatsInfo& out);
// ★ clear() empties the canvas but re-seeds the owner node: a scoped graph is
// never ownerless, because a node authored on an ownerless canvas would name
// nothing.
Result simGraphClear(const std::string& scope, const std::string& owner);
Result simGraphAddNode(const std::string& scope, const std::string& owner,
                       const std::string& type_id, uint32_t& out_id);
Result simGraphSetNodeText(const std::string& scope, const std::string& owner,
                           uint32_t node_id, const std::string& key,
                           const std::string& value);
Result simGraphSetNodeValue(const std::string& scope, const std::string& owner,
                            uint32_t node_id, const std::string& key, float value);
Result simGraphConnect(const std::string& scope, const std::string& owner,
                       uint32_t from_node, int from_pin,
                       uint32_t to_node, int to_pin);
SimGraphEvaluation simGraphEvaluate(const std::string& scope, const std::string& owner);
// ★★★ Returns a Result, not just the vector. An empty list from a graph that
// was never found is indistinguishable from a graph that genuinely has no
// nodes — "a default is not a measurement", and here the default would tell a
// caller its typo'd owner name was fine. Measured 2026-08-18: the test that
// asserted an unknown owner is refused caught exactly this.
Result simGraphNodes(const std::string& scope, const std::string& owner,
                     std::vector<SimNodeInfo>& out_nodes);

// N3 — applying the graph as an OVERRIDE layer.
//
// ★★★ Overrides are reversible by construction: the authored value is captured
// before the first write of a key and restored by simGraphClearOverrides().
// A graph never mutates authored data (plan B.5) — solver configuration is
// runtime state and has to stay resettable to frame 0.
struct SimApplyResult {
    bool     ok = false;
    uint32_t applied = 0;
    uint32_t overrides_held = 0;     // keys whose authored value we are holding
    // Parameters that need a simulation restart, when the caller did not allow
    // one. ★ Refused and reported, never applied quietly: a graph edit must not
    // discard a running simulation on its own.
    std::vector<std::string> refused;
    std::vector<std::string> failed;
};
SimApplyResult simGraphApply(const std::string& scope, const std::string& owner,
                             bool allow_restart);
// ★★★ The override layer is deliberately NOT scoped. It is keyed by the entity
// and parameter actually written, so it already spans graphs — and restoring
// "only this graph's" overrides is not a thing the solver can do: two graphs
// that wrote the same key hold one authored value between them. Scoping the
// restore would leave whichever graph cleared second unable to put anything
// back, silently stranding an authored value.
Result   simGraphClearOverrides();   // restores every captured authored value
uint32_t simGraphOverrideCount();

// N4 — couplings, and the reason this phase exists.
//
// ★★★ The graph DECLARES couplings; stepGridDomains decides the order they
// actually run in. Both are reported here so they can be compared. A graph that
// showed a chosen order while the solver ran a different one would look like
// control and be a lie — and "producer ≠ consumer" is already one of this
// repository's recurring failure classes.
struct SimCouplingEntry {
    std::string coupling;        // "fluid_to_gas", "gas_to_fluid_ignition", ...
    std::string producer;        // actual entries only: which system wrote
    std::string consumer;        // actual entries only: which system read
    std::string source_domain;
    std::string target_domain;
    bool        active = false;
    uint32_t    source_node = 0; // declared entries only
    // Which graph declared it (declared entries only). A coupling joins two
    // domains, so the report spans every scope and has to say where each
    // declaration came from.
    std::string scope;
    std::string owner;
};
struct SimCouplingReport {
    std::vector<SimCouplingEntry> declared;   // graph order
    std::vector<SimCouplingEntry> actual;     // solver execution order
    // ★ false means the solver was never asked — no particle system exists. An
    // empty `actual` with traced == true means "stepped, and nothing coupled",
    // which is a measurement. Without this flag the two are indistinguishable.
    bool traced = false;
    bool order_matches = true;
    std::vector<std::string> declared_not_running;
    std::vector<std::string> running_not_declared;
};
SimCouplingReport simGraphCouplings();

// Per-step physical transfer ledger. Mass is kg, energy is joules and momentum
// is kg*m/s. It reports what the solver actually transferred, never authored
// intent.
struct MatterExchangeEntry {
    uint64_t event_id = 0;
    std::string kind;
    std::string source;
    std::string target;
    std::string substance;
    double source_mass_kg = 0.0;
    double target_mass_kg = 0.0;
    double source_energy_j = 0.0;
    double target_energy_j = 0.0;
    double latent_required_j = 0.0;
    double latent_accounted_j = 0.0;
    Vec3 source_momentum_kg_m_s;
    Vec3 target_momentum_kg_m_s;
};
struct MatterExchangeReport {
    bool traced = false;
    uint64_t step = 0;
    std::vector<MatterExchangeEntry> exchanges;
    double source_mass_kg = 0.0;
    double target_mass_kg = 0.0;
    double mass_error_kg = 0.0;
    double source_energy_j = 0.0;
    double target_energy_j = 0.0;
    double latent_required_j = 0.0;
    double latent_accounted_j = 0.0;
    double energy_error_j = 0.0;
};
MatterExchangeReport matterExchangeReport();

// ── Measured interaction: which forces/colliders geometrically reach a domain
//
// Decision record: SIMULATION_NODE_OBJECT_MODEL.md section 9.6 stage 3 (and
// 1.3/9.1: a force field and a collider carry no `domain` field, and that is
// the correct ontology — force is spatial, not declared to a region). The only
// honest answer to "does this affect that domain" is a geometric overlap of
// world-space bounds, never a name lookup, so this is a REPORT, not a link a
// script can author.
struct SimIntersectionEntry {
    std::string name;
    std::string kind;          // "force" | "collider"
    bool        intersects = false;
    // ★ false when this entry's world extent could not be bounded from the
    // fields available (a mesh_sdf/convex/mesh_bvh collider carries no box in
    // SimulationColliderInfo) — reported as unmeasurable, never guessed as
    // non-intersecting. Same shape as "false, NOT zeros" elsewhere in this file.
    bool        measurable = true;
};
Result simDomainIntersections(const std::string& domain,
                              std::vector<SimIntersectionEntry>& out);

// N6 — the bake, and the state a script needs to reason about it.
//
// ★★ "Bake" in this application is not a hidden background job: playing the
// timeline caches each frame in RAM, and bakeSimulation() writes a deterministic
// disk cache for a frame range. Both already exist; what was missing was any way
// to SEE the result from outside.
//
// ★★★ Three states look identical from the outside and are not: nothing baked
// yet, a bake running, and a bake INVALIDATED because the authored config
// changed. The last is the one that silently makes a render use stale physics,
// and it is invisible without the signature.
struct SimCacheStatus {
    bool     valid = false;          // a disk bake is bound and usable
    bool     baking = false;         // a cooperative bake is running right now
    std::string cache_dir;           // empty when the bake is RAM-only
    uint32_t ram_frames = 0;         // frames held in the timeline scrub cache
    int      first_frame = 0;
    int      last_frame = 0;
    bool     has_range = false;      // false when ram_frames == 0
    uint64_t config_signature = 0;   // authored config hash the cache was built from
    // Cached frames up to this one were simulated before a live edit that kept
    // the past (a force field changed mid-run): replaying them shows the OLD
    // setup. -1 = none. predates_edit_reason names the edit.
    int      predates_edit_frame = -1;
    std::string predates_edit_reason;
    // ★★★ MEASURED SIZE, and the reason the cap is now in bytes. The scrub
    // cache used to be bounded by a FRAME COUNT, which bounds memory only if a
    // frame has a fixed size — at 64^3 a frame is ~4 MiB and 600 frames is
    // 2.4 GiB, at 160x248x160 the same 600 frames is 137 GiB. The old RAM
    // estimator also excluded grid states outright, so the one number a script
    // or the UI could read was blind to the largest consumer by two orders of
    // magnitude. `ram_bytes` covers the compressed grid cache; `budget_bytes`
    // is the ceiling at which capture stops accepting new frames.
    uint64_t ram_bytes = 0;
    uint64_t budget_bytes = 0;
    // ★ Capture REFUSES past the budget rather than evicting: a scrub cache that
    // silently drops frames the user believes are baked reads as "the sim
    // changed when I scrubbed back", which is indistinguishable from a solver
    // bug. True means frames in the baked range may be missing for that reason.
    bool     budget_reached = false;
};
Result simCacheStatus(SimCacheStatus& out);
// Blocking on purpose: baking is an explicit action, and the caller asked for
// it. The interactive UI uses the cooperative begin/tick path instead.
Result simBake(const std::string& cache_dir, int start_frame, int end_frame,
               float fps);
// ram_only drops the RAM timeline frames but keeps the disk bake bound, so the
// next timeline read comes FROM DISK. Playback prefers RAM, which carries more
// state than the disk format; without this a test of the disk path would read
// the RAM frame and pass whatever the file contains.
Result simClearCache(bool ram_only = false);

} // namespace rtapi
