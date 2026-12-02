# World Blueprint v1 (Studio)

WorldBlueprint v1 supports declarative mesh authoring in Studio. The same
operations are available over IPC and Python and exchange in-memory JSON data.

## `blueprint.apply`

The document is an object with `version: 1` and a `meshes` array. Each mesh has
a unique `name`, `positions`, and `indices`. The `normals` and `uvs` fields are optional.

```json
{
  "version": 1,
  "meshes": [{
    "name": "triangle",
    "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    "indices": [0, 1, 2],
    "normals": [[0, 0, 1], [0, 0, 1], [0, 0, 1]],
    "uvs": [[0, 0], [1, 0], [0, 1]]
  }]
}
```

Positions are 3D vectors, indices are triangle indices, and UVs are 2D
vectors. Supplied normals must be finite and nonzero. The compiler normalizes
them and generates smooth normals when omitted.
`blueprint.apply` returns `{ "created": ["triangle"] }`.

### Authored components

A v1 document may include `components` alongside `meshes`. Each row contains
`entity` (the name of a new mesh in the document) and `components` (a canonical
Game component object). Apply and prefab instantiation create and undo the
geometry and components together. Export includes authored component records
for exported meshes. Runtime-only component state stays in the active scene.

## `prefab.instantiate`

An inline prefab has scalar parameter defaults and a nested blueprint:

```json
{
  "parameters": { "name": "triangle" },
  "blueprint": {
    "version": 1,
    "meshes": [{
      "name": {"$param": "name"},
      "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
      "indices": [0, 1, 2]
    }]
  }
}
```

A parameter reference uses the exact object form `{"$param":"name"}`. Arguments
override defaults. The result is the same `{ "created": [names] }`
shape as `blueprint.apply`.

Library instances record the requested source ID on each created flat mesh.
Inline JSON and YAML prefabs can supply a top-level `id` using the same ID
syntax as the library. An invalid inline ID rejects the operation before any
scene edits. Anonymous inline prefabs and direct blueprint objects have no
source ID.

Studio Outliner rows display `[Prefab] <id>`. IPC `scene.object_info` and
Python `rt.scene.objects()` expose the same optional `prefab_source_id`
field. The ID survives RTP save and reopen, rename, duplication, and
undo/redo. RTP files without source metadata open without badges.
WorldBlueprint export contains the resulting geometry and authored components.

Apply and instantiate validate completely before mutating the scene and are recorded
as one undoable operation. Invalid versions, names, topology, vectors,
duplicate names, unknown/missing parameters, or malformed references return an
error and leave the scene unchanged. Aggregate limits are 512 meshes,
1,000,000 vertices, and 3,000,000 indices per request.

## File-backed prefab library

`prefab.list` and `rt.prefab.list()` return the sorted library IDs as
`{"ids": [...]}`. Pass one ID to `prefab.instantiate` or
`rt.prefab.instantiate(id="mesh_triangle", arguments={"name": "Marker"})`.
The existing inline invocation remains available. Supply exactly one non-null
`id` or `prefab`.

Studio looks for `<id>.rtprefab.json` in `assets/prefabs` beside the executable.
The Studio project copies its source library to that location. IDs start with
a lowercase ASCII letter and contain up to 64 lowercase ASCII letters,
digits or underscores. Caller-provided paths are rejected. Files use the same
schema as inline prefabs and have a 1 MiB limit.

`mesh_triangle` and `mesh_quad` are starter geometry with scalar `name` and
`size` overrides. `pressure_plate` attaches an authored trigger volume that
emits player enter and exit events and sinks visually: `trigger_volume`
accepts optional `press_offset` (vec3) and `press_time_s`; while the player is
inside, the entity translation eases (smoothstep) to base + offset and back on
exit. The base translation is captured when a press starts and restored exactly;
`press_amount` is runtime-only and never authored. Do not combine it with a
`mover` on the same entity (both write the translation).
`interactive_door` is a SLIDING door slab (mover only translates) with an
interactable; opening is not built in, bind a rules_v2 `entity.move` rule to
its event (`payload.door` = entity name). `moving_platform` is a slab with a
two-point ping-pong mover; mover targets are absolute world positions.

### Prefabs not yet possible (missing pieces)

- `crate_breakable`: `health` exists but death only emits `entity.died`;
  nothing breaks or hides the crate by itself. Needs an `on_death` hook that
  hides/fractures the entity (a prefab-level rule or a `health.on_death_action`).
- `torch_ignitable`: needs a heat/fire component kind (ignite on event or
  temperature threshold, emitter + light binding) and a sim-node bridge from
  the component registry; blueprint cannot author sim nodes.
- `patrol_npc`: needs an agent/NPC component kind (waypoint patrol, navigation,
  character mesh/rig binding) and a mover variant that follows waypoints with
  facing; the current mover has no rotation and no entity-state triggers.
- Common gap: blueprint prefabs cannot author rules_v2 rules, so interaction to
  mover activation (door open/close with easing) needs a rule block or a
  `mover` trigger binding (e.g. `mover.activate_on_event`).

## YAML authoring

Documents and prefabs can be written as YAML. There is no YAML library in the
repo: a small strict parser (`Blueprint::parseYamlSubset`, `BlueprintYaml.cpp`)
converts a documented SUBSET to the same JSON the rest of the pipeline already
consumes. Nothing downstream changes: `compileDocument`, `patchDocument` and
prefab expansion see ordinary JSON.

Entry points (IPC and Python mirror each other):

| Call | YAML form |
|---|---|
| `blueprint.from_yaml` / `rt.blueprint.from_yaml(yaml)` | returns the converted JSON; read-only, for inspecting a conversion |
| `blueprint.apply`, `blueprint.patch` | `document_yaml` string instead of `document` (exactly one) |
| `prefab.instantiate` | `prefab_yaml` string instead of `prefab` (exactly one of `id`, `prefab`, `prefab_yaml`) |
| `prefab.list`, `prefab.instantiate id=` | also read `<id>.rtprefab.yaml` from the library |

Library rule: if both `<id>.rtprefab.json` and `<id>.rtprefab.yaml` exist the
id is AMBIGUOUS. `prefab.list` shows it once and `prefab.instantiate` refuses
it with a message; nothing is silently preferred. Same id grammar and 1 MiB
limit as JSON prefabs. `mesh_quad_yaml` is the bundled YAML twin of `mesh_quad`.

### Supported subset

- Block mappings and block sequences by indentation, spaces only. A sequence
  may sit at the same indent as its parent key (`key:` then `- a`).
- `- ` items may hold a mapping (`- name: a` then continuation keys aligned
  with `name`), a nested sequence (`- - 1`), a scalar or a flow collection.
- Flow sequences and mappings on ONE line, nested freely: `[1, 2, 3]`,
  `[[0,0,0],[1,0,0]]`, `{a: 1, b: x}`, trailing comma allowed, `{a: }` is null.
- Scalars: integers (int64/uint64, larger become doubles), floats incl.
  exponent and leading `-`/`+` (`1.5e3`, `-.5`), `true`/`false`
  (also `True`/`TRUE`...), `null`/`~`/empty, plain strings, single-quoted
  (`''` escape) and double-quoted (`\"` `\\` `\/` `\n` `\t` `\r` `\b` `\f`
  `\0` `\uXXXX`, surrogate pairs combined).
- Numbers use a JSON-like grammar: `007`, `0x10`, `.inf`, `1_000` stay
  STRINGS. Quote anything that must be a string but looks numeric or boolean
  (`"1"`, `"true"`). Numbers that overflow double are refused.
- `#` comments (full line, or after whitespace outside quotes) and one optional
  leading `---`. A UTF-8 BOM and CRLF line ends are accepted.
- Keys: plain (including `$param`) or quoted. Prefab parameter references are
  the JSON object `{"$param": "name"}`; in YAML write `{$param: name}` or the
  block form `$param: name` under a key.

### Rejected (each with `YAML line L:C: reason`)

Tabs in indentation, anchors (`&`), aliases (`*`), tags (`!`), block scalars
(`|` `>`), `? ` complex keys, directives (`%`), a second document (`---` or
`...` after content), duplicate keys (block and flow), inconsistent
indentation, multi-line flow collections or multi-line scalars, `key: a: b`,
text after a closing quote, bad escapes, unpaired surrogates, control
characters, invalid UTF-8, an empty document, and a root that is not a mapping
(for the `document_yaml` / `prefab_yaml` parameters).

Limits: input 1 MiB, nesting depth 32, 2,000,000 nodes. The parser never
throws (the TU builds without C++ exception handling).

Example (`assets/prefabs/mesh_quad_yaml.rtprefab.yaml`):

```yaml
parameters:
  name: MeshQuad
  size: 1
blueprint:
  version: 1
  meshes:
    - name: {$param: name}
      positions:
        - [0, 0, 0]
        - [{$param: size}, 0, 0]
        - [{$param: size}, {$param: size}, 0]
        - [0, {$param: size}, 0]
      indices: [0, 1, 2, 0, 2, 3]
      uvs: [[0, 0], [1, 0], [1, 1], [0, 1]]
```

Acceptance: `python scripts/test/rt_blueprint_yaml_ipc.py`.

## `blueprint.export`

`blueprint.export` and `rt.blueprint.export` return a v1 document from eligible
scene meshes. An explicit array of exact names preserves the requested order.
Omitting names, or passing null, exports eligible meshes in scene order.
An empty array selects zero meshes. Missing, duplicate, ambiguous or invalid
explicit names cause the export to fail.

The snapshot contains baked world-space positions, triangle indices, and
available normals and UVs from flat DNA geometry. It excludes transient and
terrain meshes and captures geometry only. Materials, rigs, animation,
transforms as separate objects, and gameplay state require other formats.
Export does not modify the scene, write files, or create a history entry.
The IPC transport response size limit still applies.

## `blueprint.patch`

`blueprint.patch` and `rt.blueprint.patch` take a detached `document` and up
to 128 RFC 6902 `operations`. The result is a validated v1 document. Invalid
paths, operations and mesh data, or a failed `test`, return an error without
changing the source document or scene. The root can be replaced but cannot
be removed. Depth and size budgets bound intermediate values and copies.

To publish a result, call `blueprint.apply` explicitly. Existing scene names
remain reserved, so rename exported meshes before applying a copy into the
same scene. Empty exported or patched documents are valid snapshots and
`blueprint.apply` requires at least one mesh.

## Mesh creation and surface placement

Studio exposes both operations over IPC and Python. `scene.create_mesh`
takes `name`, `positions`, `indices` and optional `normals` and `uvs`.
The WorldBlueprint compiler validates and creates the mesh as a single
undoable addition and returns `{"name": name}`.

`scene.place_on_surface` takes a mesh `name`, a world-space `origin` and
a nonzero `direction`. The optional `filter` defaults to
`mesh_and_terrain` and also accepts `terrain_only` and `ground_plane`.
The first two filters use the standard Y=0 fallback if no geometry is hit.
The query excludes the target mesh and uses other flat scene meshes or
terrain. `offset` defaults to zero and adds a signed distance along the
hit normal. `align_to_normal` defaults to true and rotates the mesh's
local +Y axis to the hit normal while preserving its scale.

Placement moves the existing pivot as one undoable transform. The result
includes `name`, `kind`, `object` (the hit mesh name when applicable),
`position` (the new world pivot), `normal`, and ray `distance` before
offset. The target must be an authored flat mesh with its own transform.
Active animation poses, skinned meshes, and physics-driven targets are
unsupported. Invalid rays and misses leave the scene unchanged.

## Graph and domain authoring

`nodes.apply_graph_json` installs a fully validated material or simulation
graph. A material selector names an existing material and uses pin version 3.
Simulation uses pin version 1 and an object, domain or world scope. Scoped
simulation graphs remain in session memory. Use the existing `sim_graph.apply`
call to apply a configured graph to its solver.

`sim.create_unified_domain` authors one Matter descriptor with gas and liquid
participation flags and a library substance. The solver follows the existing
scene runtime lifecycle. MPM participation comes from the substance and MSF
from authored collider configuration.

## Atomic batch v2

Studio accepts `batch(version=2, calls=[...])` over IPC and
`rt.batch(calls, version=2)` in Python. The IPC default remains version 1,
which supports up to 64 independent child calls. Version 2 supports 1 to 512
calls and an 8 MiB result budget.

The v2 methods are `scene.add_primitive`, `scene.create_mesh`,
`scene.object_exists`, `blueprint.apply`, and `prefab.instantiate`. Each success entry wraps the child
result as `{"result": ...}`. Within v2, `scene.add_primitive` returns
`{"name": "..."}`. Prior results can fill scalar parameter values using
one-based step references like `$1.name` or `$1.created.0`. Array indices
within a result are zero-based. Embedded references remain literal text.

An invalid call or failed step returns a batch error. Scene mutations
recorded by earlier steps are reversed and the prior undo and redo entries
are preserved. A successful mutation batch records one undo entry. A
read-only batch leaves history alone. IPC authorizes each remote child
through the existing per-method policy.

After Phase 3, run live acceptance from a separate terminal with an empty,
disposable scene open in Studio.

```powershell
python scripts/test/rt_blueprint_prefab_ipc.py
python scripts/test/rt_blueprint_yaml_ipc.py
python scripts/test/rt_atomic_batch_v2_ipc.py
python scripts/test/rt_scene_authoring_ipc.py
python scripts/test/rt_phase3b_graph_domain_ipc.py
```

Planned follow-ups include gameplay prefab assets and broader component and
scene authoring.
