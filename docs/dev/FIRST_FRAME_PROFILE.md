# Player first frame and impact initialization

RoadValley on Ryzen 7 5700X and RTX 3060, before the change, reported 57.733 s
from scene open to first presentation. The first_frame checkpoint covered 48.969 s.
This measures a stage, not driver compilation alone. Project geometry took 78 ms.
The recorded first wet paint peak of 29.306 ms is a separate simulation measurement.

On the next build the material group took 32 ms. Cloud scene compilation took
47.39 s and the old immediate join blocked first presentation for 47.30 s.
A later seeded run recorded 83 ms for the same compilation and 1.02 s for
first_frame, even though the visible cloud layers were off.

Desktop Player can overlap two extra material compilations on hosts reporting
eight or more logical CPUs. Studio, Android and smaller hosts retain serial
material setup. The cloud scene worker is independent of the material group.

## Cloud scene lifecycle

A raster device prepares descriptors with the weather resources. The first
eligible scene pass with active transport requests a background pipeline. The
test includes fog, storm cells, cirrus, lightning and precipitation. Ground
snow alone does not require this pass. The sky and surface passes keep running.
While pending, scene-depth weather effects are temporarily absent. A completed
job wakes an idle viewport and publishes the original shader at a frame boundary.
Device teardown must drain outstanding driver work before destroying its layout.
Player mutes and stops scene audio before hiding the window. If a loader owns
the scene, audio is stopped after joining that loader and before GPU teardown.
Exit before driver entry cancels queued work. A running driver call must finish
and save its cache. Compare the `[CloudScene] Pending build drained` time in
SceneLog.txt with the viewer phase of `[PlayerShutdown]` after an early quit.
Repeat after cloud publication to measure normal shutdown.
Thread or driver failure leaves the optional pass unavailable and records
`startup.cloud.failed`. A shader reload can retry it.

The worker owns a separate cloud_scene cache, validated by Vulkan device and
driver header plus a hash of the SPIR-V and layout revision. Save completes before
publication. A first run can be cold even if the shared viewport cache exists.
A successful seed read does not guarantee driver reuse. The existing
`RT_VK_PIPELINE_CACHE=0` switch disables disk persistence.
The desktop viewport cache can reuse a header-validated Vulkan seed up to 64 MiB
after shader stamp changes. The driver chooses matching entries. Simulation and
RT keep exact stamp matching. A seed does not prove individual pipeline hits.

At most one 512-square impact page per atlas can defer its geometry fence until
tile metadata submission. Channel upload reuses the first four source planes and
supplies a separate white opacity plane when requested. Large canvas transfers
retain bounded batches. No change to the active surface budget.

## Measurement

1. Build Player and Studio in x64 Release. Start a fresh Player process with
   RoadValley.rtp. Do not clear existing user caches.
2. Run `python -B scripts/test/check_first_frame.py --live` externally. Check the
   cache seed, viewport.resource_setup, startup.material.group, individual variant
   times and startup.cloud.scene. No startup.cloud.join should appear.
   Concurrent durations overlap. For fresh clear-weather sessions with no fog
   use `--cloud idle`. With active weather use `--cloud ready` and on the next
   launch `--cloud warm`. The probe waits externally for publication and checks
   cache counters. Check the visual transition and closing during compilation.
   Record total and first_frame separately. A fresh process can still be warm.
3. Run `python -B scripts/test/check_resident_materials.py --live` before any hits.
   Repeat the timing report for paint.wet.rebuild, paint.wet.channel_setup,
   paint.wet.channel_upload and simulation.wet_paint. Check restored paint visually.
4. Restart Player with the same project and settings for the warm comparison.
   Check clouds, snow, depth coverage, normal and opacity channels in both hosts.
   For an isolated genuinely cold benchmark use a separate test profile with
   empty caches and the same GPU and driver.
