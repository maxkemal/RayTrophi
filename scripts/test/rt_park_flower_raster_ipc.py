"""Measure Fast Raster through one flower opening and drying cycle in a disposable Player scene.

Open the same unpainted scene, camera and resolution in each build to compare JSON output.
The script resets wet paint and the park. It never opens or saves a project.
"""

import argparse
import json
import math
import statistics
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc, RtIpcError


SETTLED_SECONDS = 2.4
POLL_SECONDS = 0.04
RASTER_COUNTERS = ("raster_refits", "raster_rebuilds", "raster_refit_nodes", "raster_refit_total_ms")
RAW_FIELDS = ("frame_ms", "cpu_record_ms", "draw_calls", "visible_triangles")
DISPLAY_FIELDS = ("render_ms_avg", "advance_ms_avg", "upload_ms_avg", "draw_calls",
                  "visible_triangles")


def summarize(rows):
    result = {"samples": len(rows)}
    for key in RAW_FIELDS + DISPLAY_FIELDS[:3]:
        values = sorted(row[key] for row in rows if key in row)
        if values:
            result[key] = {
                "median": round(statistics.median(values), 4),
                "p95": round(values[math.ceil(0.95 * len(values)) - 1], 4),
                "max": round(values[-1], 4),
            }
    return result


class FrameSampler:
    def __init__(self, ipc):
        self.ipc = ipc
        try:
            raw = ipc.call("viewport.frame_telemetry")
        except RtIpcError as error:
            if "unsupported_in_player" not in str(error) and "unknown method" not in str(error):
                raise
            raw = {}
        self.use_raw = bool(raw.get("available") and "frames_submitted" in raw)
        self.last_serial = raw.get("frames_submitted", 0)
        self.last_window = -math.inf

    def read(self):
        if self.use_raw:
            frame = self.ipc.call("viewport.frame_telemetry")
            if not frame.get("available") or frame["frames_submitted"] <= self.last_serial:
                return None
            self.last_serial = frame["frames_submitted"]
            return {key: frame[key] for key in RAW_FIELDS if key in frame}
        return self.read_display_window()

    def read_display_window(self):
        frame = self.ipc.call("player.display")["frame"]
        now = time.monotonic()
        if (frame.get("idle") or not frame.get("cost_frames") or
                not 0.0 <= frame.get("cost_age_s", -1.0) <= 0.15 or now - self.last_window < 0.9):
            return None
        self.last_window = now
        return {key: frame[key] for key in DISPLAY_FIELDS if key in frame}


def demo(ipc, operation="status", **config):
    return ipc.call("paint.wet_demo", operation=operation, config=config)


def runtime(ipc):
    return ipc.call("agent.get_state_summary", include_probe=False)["runtime"]


def wait_for(ipc, condition, label):
    deadline = time.monotonic() + 35.0
    while time.monotonic() < deadline:
        state = demo(ipc)
        if condition(state):
            return state
        time.sleep(POLL_SECONDS)
    raise RuntimeError(f"Timed out waiting for {label}")


def measure(ipc, sampler, start, stop, label, initial_runtime, *, record=lambda _: True):
    frames = []
    display_windows = []
    submitted = []
    peak_patches = peak_vertices = 0

    def sample(state):
        nonlocal peak_patches, peak_vertices
        if stop(state):
            return True
        if record(state):
            frame = sampler.read()
            if frame is not None:
                frames.append(frame)
                if sampler.use_raw:
                    submitted.append((time.monotonic(), sampler.last_serial))
            if sampler.use_raw:
                window = sampler.read_display_window()
                if window is not None:
                    display_windows.append(window)
            fold = state["park_life"].get("petal_fold", {})
            peak_patches = max(peak_patches, fold.get("updated_patches", 0))
            peak_vertices = max(peak_vertices, fold.get("updated_vertices", 0))
        return False

    end = wait_for(ipc, sample, label)
    final_runtime = runtime(ipc)
    if initial_runtime.get("scene_revision") != final_runtime.get("scene_revision"):
        raise RuntimeError("The scene changed during measurement")
    counters_before = initial_runtime.get("simulation", {})
    counters_after = final_runtime.get("simulation", {})
    result = summarize(frames)
    if len(submitted) >= 2:
        first_time, first_serial = submitted[0]
        last_time, last_serial = submitted[-1]
        result["submitted_frames_per_wall_second"] = round(
            (last_serial - first_serial) / (last_time - first_time), 2)
    if display_windows:
        result["overlapping_1s_display_windows"] = summarize(display_windows)
    if sampler.use_raw and not frames:
        raise RuntimeError(f"No fresh raster frames while measuring {label}")
    result.update({key: counters_after[key] - counters_before[key] for key in RASTER_COUNTERS
                   if key in counters_before and key in counters_after})
    if result.get("raster_refits") and "raster_refit_total_ms" in result:
        result["ms_per_raster_refit"] = round(
            result["raster_refit_total_ms"] / result["raster_refits"], 4)
        result["raster_refit_total_ms"] = round(result["raster_refit_total_ms"], 4)
    start_fold = start["park_life"].get("petal_fold", {})
    end_fold = end["park_life"].get("petal_fold", {})
    if "revision" in start_fold and "revision" in end_fold:
        result["petal_fold"] = {
            "revision_delta": end_fold["revision"] - start_fold["revision"],
            "peak_sampled_patches_per_tick": peak_patches,
            "peak_sampled_vertices_per_tick": peak_vertices,
        }
    return result, end, final_runtime


def measure_cycle(ipc, display, total):
    sampler = FrameSampler(ipc)
    initial_runtime = runtime(ipc)
    start = demo(ipc, "park_life", action="bloom_all")
    opened = lambda state: state["park_life"]["flowers_open"] == total
    closed = lambda state: state["park_life"]["flowers_closed"] == total
    opening, opened_state, opened_runtime = measure(
        ipc, sampler, start, opened, "all flower patches to open", initial_runtime)

    steady_open, _, _ = measure(
        ipc, sampler, opened_state,
        lambda state: state["time_s"] - opened_state["time_s"] >= SETTLED_SECONDS,
        "settled open flowers", opened_runtime)

    # Start sampling just before the dry timeout and span both transition edges.
    # Bloom delays spread the exact start and end times across the patches.
    hold_seconds = start["park_life"].get("flower_open_seconds", 12.0)
    dry = wait_for(ipc, lambda state: not opened(state) or
                   state["time_s"] - start["time_s"] >= hold_seconds - 0.25,
                   "the dry-out threshold")
    closing, closed_state, closed_runtime = measure(
        ipc, sampler, dry, closed, "all flower patches to close", runtime(ipc),
        record=lambda state: not opened(state))

    steady_closed, _, _ = measure(
        ipc, sampler, closed_state,
        lambda state: state["time_s"] - closed_state["time_s"] >= SETTLED_SECONDS,
        "settled closed flowers", closed_runtime)

    phases = {"opening": opening, "settled_open": steady_open, "closing": closing,
              "settled_closed": steady_closed}
    for name, result in phases.items():
        if "petal_fold" in result:
            revision_delta = result["petal_fold"]["revision_delta"]
            if (revision_delta > 0) != (name in ("opening", "closing")):
                raise RuntimeError(f"Unexpected change in petal geometry during {name}: {result}")

    return {
        "scene": ipc.call("project.path"),
        "tier": "fast_raster",
        "render": display["render"],
        "output": display["output"],
        "pacing_hz": display["pacing_hz"],
        "flower_patches": total,
        "frame_sample_source": ("fresh backend frames" if sampler.use_raw else
                                "fresh 1-second Player display windows overlapping each phase"),
        "phases": phases,
    }


def run(ipc):
    if ipc.call("viewport.get_presentation_status")["active_tier"] != "fast_raster":
        raise RuntimeError("Select Fast Raster before running this benchmark")
    before = demo(ipc)
    park = before["park_life"]
    total = park["flowers_total"]
    if not before["prepared"] or not park["flowers_enabled"] or total <= 0:
        raise RuntimeError("Open a disposable Boyama Odasi scene with park flowers")
    display = ipc.call("player.display")
    demo(ipc, "stop")
    try:
        # A settled scene has to draw for the baseline to be comparable with animated frames.
        ipc.call("player.set_display", continuous=True)
        stopped_at = demo(ipc)["time_s"]
        wait_for(ipc, lambda state: state["time_s"] - stopped_at >= 3.2, "previous drops to clear")
        ipc.call("paint.wet_reset")
        demo(ipc, "park_life", action="reset")
        return measure_cycle(ipc, display, total)
    finally:
        try:
            demo(ipc, "park_life", action="reset")
            if before["running"]:
                demo(ipc, "start")
        finally:
            ipc.call("player.set_display", continuous=display["continuous"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise-disposable", action="store_true",
                        help="allow temporary display changes and reset the open scene's paint and park")
    if not parser.parse_args().exercise_disposable:
        parser.error("open a disposable Boyama Odasi scene and pass --exercise-disposable")
    ipc = RtIpc(pipe_name=PLAYER_PIPE_NAME)
    try:
        print(json.dumps(run(ipc), indent=2))
    finally:
        ipc.close()


if __name__ == "__main__":
    main()
