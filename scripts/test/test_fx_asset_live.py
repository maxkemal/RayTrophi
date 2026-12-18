"""Export small live gas, liquid, and DEM RTVFX004 clips over external IPC.

Run this from a separate terminal while a disposable, already-open Studio
scene is paused.  The helper creates temporary domains and sources, steps each
solver, writes independent assets under ``--output-folder``, and removes its
temporary authoring objects in ``finally``.  It never saves or opens a project.
"""

from __future__ import annotations

import argparse
import sys
import statistics
import time
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "test"))
sys.path.insert(0, str(ROOT / "scripts" / "vfx"))

from rt_ipc import RtIpc  # noqa: E402
import fx_asset  # noqa: E402
import fx_asset_points  # noqa: E402
import fx_gpu_matter  # noqa: E402


def _call_checked(client, method, **params):
    result = client.call(method, **params)
    if isinstance(result, dict) and (result.get("ok") is False or "__error" in result):
        raise RuntimeError(f"{method}: {result}")
    return result


def _make_gas(client, domain, source):
    _call_checked(client, "fluid.create_domain", name=domain, type="gas",
                  domain_min=[-0.4, 0.0, -0.4], domain_max=[0.4, 0.8, 0.4],
                  voxel_size=0.1)
    _call_checked(client, "fluid.set_param", domain=domain, enabled=True,
                  visible=False, backend="vulkan", boundary="closed")
    _call_checked(client, "flow_source.create", name=source, domain=domain,
                  phase="gas", source_mode="point", position=[0.0, 0.2, 0.0],
                  radius=0.16, density=1.0, temperature=900.0, fuel=0.5,
                  velocity=[0.0, 0.4, 0.0], enabled=True)


def _make_liquid(client, domain, source, dem=False):
    _call_checked(client, "fluid.create_domain", name=domain, type="matter",
                  domain_min=[-0.5, 0.0, -0.5], domain_max=[0.5, 1.0, 0.5],
                  voxel_size=0.1)
    _call_checked(client, "fluid.set_param", domain=domain, enabled=True,
                  visible=False, backend="vulkan", boundary="closed",
                  default_substance="Sand" if dem else "Water",
                  solid_phase=False, thermal_liquid_enabled=False)
    if dem:
        _call_checked(client, "fluid.set_grain_settings", domain=domain,
                      radius_m=0.02, max_substeps=1024,
                      fluid_coupling=False, volume_exclusion=False)
    _call_checked(client, "flow_source.create", name=source, domain=domain,
                  phase="liquid", source_mode="point",
                  fluid_substance="Sand" if dem else "Water",
                  position=[0.0, 0.7, 0.0], radius=0.12,
                  velocity=[0.0, -0.2, 0.0], fluid_velocity_spread=0.0,
                  enabled=True, limit_parcels=True, parcels=24,
                  fluid_particles_per_second=240.0)


def _export_lane(client, lane, output, frames, gpu_matter=False, isolated=False):
    suffix = uuid.uuid4().hex[:8]
    domain = f"FxAssetLive_{lane}_{suffix}"
    source = f"FxAssetLiveSource_{suffix}"
    try:
        if lane == "gas":
            _make_gas(client, domain, source)
            result = fx_asset.record_gas(
                lambda dt: _call_checked(client, "fluid.step", dt=dt),
                lambda operation, config: _call_checked(
                    client, "game.effects", operation=operation, config=config),
                domain, output, kind="smoke", frames=frames, dt=1 / 60,
                tile=64, fmt="rgba8")
        else:
            _make_liquid(client, domain, source, dem=lane == "dem")
            if gpu_matter:
                timings = []

                def advance(dt):
                    start = time.perf_counter()
                    _call_checked(client, "fluid.step", dt=dt)
                    elapsed = (time.perf_counter()-start)*1000
                    stats = _call_checked(client, "fluid.step_stats", domain=domain)
                    timings.append([elapsed, stats["total_ms"], stats["upload_bytes"],
                                    stats["download_bytes"], stats["dispatch_calls"]])

                result = fx_gpu_matter.record(
                    advance,
                    lambda operation, config: _call_checked(
                        client, "game.effects", operation=operation, config=config),
                    domain, output, lane=lane, center=[0.0, 0.5, 0.0],
                    half_extent_m=0.5, frames=frames,
                    edge=128 if lane == "liquid" else 64, dt=1 / 60,
                    radius_m=0.02, foam_gain=1.0, isolated=isolated)
                labels = ["step_ipc_ms", "solver_ms", "upload_B", "download_B", "dispatches"]
                metrics = dict(zip(labels, map(statistics.median, zip(*timings[1:]))))
                metrics["bake_ms"] = statistics.median(result["recipe"]["dispatch_readback_ms"][1:])
                print(lane, "isolated" if isolated else "scene", metrics, flush=True)
            else:
                result = fx_asset_points.record(
                    lambda dt: _call_checked(client, "fluid.step", dt=dt),
                    lambda operation, config: _call_checked(
                        client, "game.effects", operation=operation, config=config),
                    domain, output, lane=lane, frames=frames, edge=64,
                    dt=1 / 60, fmt=2)
        return result
    finally:
        try:
            client.call("flow_source.remove", name=source)
        finally:
            client.call("fluid.remove_domain", domain=domain)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=("gas", "liquid", "dem", "all"),
                        default="all", help="lane to export (default: all)")
    parser.add_argument("--output-folder", type=Path, required=True,
                        help="new or empty folder for RTVFX004 outputs")
    parser.add_argument("--frames", type=int, default=8,
                        help="frames per clip, from 8 to 15 (default: 8)")
    parser.add_argument("--gpu-matter", action="store_true",
                        help="use matter_arm/matter_finish GPU bake for liquid and DEM")
    parser.add_argument("--compare-dem", action="store_true",
                        help="also bake a second DEM domain without scene colliders")
    args = parser.parse_args(argv)
    if args.compare_dem and (not args.gpu_matter or args.lane not in ("all", "dem")):
        parser.error("--compare-dem requires --gpu-matter and lane dem or all")
    if not 8 <= args.frames <= 15:
        parser.error("--frames must be between 8 and 15")
    args.output_folder.mkdir(parents=True, exist_ok=True)
    lanes = ("gas", "liquid", "dem") if args.lane == "all" else (args.lane,)
    client = RtIpc()
    try:
        for lane in lanes:
            destination = args.output_folder / f"{lane}.rtvfx"
            result = _export_lane(client, lane, destination, args.frames, args.gpu_matter)
            print(f"{lane}: {result.get('output', destination)}")
            if lane == "dem" and args.compare_dem:
                _export_lane(client, lane, args.output_folder / "dem_isolated.rtvfx",
                             args.frames, gpu_matter=True, isolated=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
