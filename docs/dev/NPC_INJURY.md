# NPC injury and pose selection

The Entity Inspector uses the same pose registry as the RTP component parser.
Use `game.components` with `authored.status` and `authored.patch` in Studio
outside Playtest. The Python equivalent is `rt.game.components(operation, config)`.
Preserve the entity's other tags and animation entries when editing its component.

* Add `npc_injury:retreat` to the entity tags to enable injury movement. Health
  must be enabled. A drop to 70% or less starts a five-metre retreat lasting
  up to six seconds. A later hit renews it. Manual destinations take priority.
  The destination uses visible or remembered contact, or the actor's rear
  when the source is unknown. Movement still uses normal avoidance.
* Bind the looping `flee` animation to the injured gait. Below the threshold
  movement is limited to 68% of weather-adjusted speed and at most 1.32 m/s.
  Healing above the threshold restores ordinary locomotion.
* Bind `dead_prone`, `dead_crouch`, `dead_moving` and the existing `dead`.
  The first three reject loop=true with `npc_death_must_not_loop`.
  Unbound low poses hold their matching pose. Moving falls fall back to dead.
  A single choice is retained until the NPC returns to life.

Read `game.npc` with operation `status` and optional config.entity through
IPC, or call `rt.game.npc("status", {"entity": name})`. Check
`agents[name].animation` for pose, clip, limping, retreating and error.
Both paths share the component validator and simulation.

## RoadValley checks

Run `python -B scripts/test/check_roadvalley_injury.py` offline and repeat with
`--live` after starting a rebuilt Player session. The live probe is read-only.
The scene authoring script `scripts/test/roadvalley_injury.py` defaults to a dry
run. It uses the existing RTAN tracks and appends a replacement block only
when clip data changes. Old JSON still addresses the original binary block.

Check an upright, walking, crouched and prone SWAT independently. Wait longer
than the fall clip, check that it has not restarted, then reset and verify
normal playback. Check a nonfatal second injury, recovery and an explicit
move order. The two robot rigs retain their shutdown clips.

For timing, compare repeated windows with the same camera and targets. Inspect
`perf.list` counters for runtime.contact.posed_query, runtime.contact.posed_candidate,
simulation.wet_paint and simulation.impact.restore_device alongside
`viewport.texture_streaming_status` impact_paint_pool. Compare first contact,
immediate repeat and a return to a frozen surface. A queued mark can wait
while a single background job decodes its page. Device upload remains on
the simulation thread. On systems without a worker the synchronous path remains.
Check that pending hits drain, earlier paint survives and the budget holds.
