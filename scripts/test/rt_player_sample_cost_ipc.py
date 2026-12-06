"""Compare fixed 1/2 spp on an already open, moving Full Vulkan RT Player scene."""

import argparse
import statistics
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def direct_rt_frames(ipc, svgf=None):
    status = ipc.call("viewport.get_presentation_status")
    if not status["direct_rt_presenting"] or status["direct_rt_fsr"]:
        raise RuntimeError("Expected Full Vulkan RT with FSR off")
    if svgf is not None and status["direct_rt_svgf"] != svgf:
        raise RuntimeError(f"Expected SVGF to be {'on' if svgf else 'off'}")
    return status["direct_rt_frames"]


def wait_for_sample_count(ipc, samples):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = ipc.call("render.rt_sampling")
        if state["last_submitted_samples"] == samples:
            return
        time.sleep(0.05)
    raise RuntimeError(f"Player did not submit {samples} spp. Keep the scene moving.")


def measure(ipc, samples, svgf):
    ipc.call("render.set_rt_sampling", samples_per_frame=samples)
    wait_for_sample_count(ipc, samples)
    if svgf:
        denoiser = ipc.call("render.realtime_denoiser_stats", synchronize=False)
        warmup_end = direct_rt_frames(ipc, svgf) + denoiser["history_max"]
        deadline = time.monotonic() + 10
        while direct_rt_frames(ipc, svgf) < warmup_end:
            if time.monotonic() >= deadline:
                raise RuntimeError("SVGF warm-up stalled. Keep the scene moving.")
            time.sleep(0.1)
    state = ipc.call("render.set_gpu_timing", enabled=True)
    if not state["capturing"]:
        raise RuntimeError("Could not start the RT GPU timestamp capture")
    start_frames = direct_rt_frames(ipc, svgf)
    start = time.monotonic()
    deadline = start + 20
    denoise_times = []
    while time.monotonic() < deadline:
        time.sleep(0.25)
        timing = ipc.call("render.gpu_timing_stats")
        if timing["failed"]:
            raise RuntimeError(f"RT GPU timing failed: {timing['error']}")
        if svgf:
            denoiser = ipc.call("render.realtime_denoiser_stats", synchronize=False)
            if (not denoiser["presenting"] or denoiser["atrous_iterations"] != 2
                    or denoiser["sample"] < samples):
                raise RuntimeError("Expected two SVGF passes on the accumulated RT samples")
            if denoiser["gpu_timing_available"]:
                denoise_times.append(denoiser["total_ms"])
        if (len(timing["samples"]) == timing["capacity"]
                and time.monotonic() - start >= 3):
            break
    else:
        raise RuntimeError("Capture did not finish. Keep the animation running for both passes.")

    end_frames = direct_rt_frames(ipc, svgf)
    elapsed = time.monotonic() - start
    wait_for_sample_count(ipc, samples)
    rows = timing["samples"]
    dimensions = {(row["width"], row["height"]) for row in rows}
    if len(dimensions) != 1:
        raise RuntimeError("RT extent changed during the measurement")
    width, height = dimensions.pop()
    gpu_ms = statistics.median(row["gpu_ms"] for row in rows)
    fps = (end_frames - start_frames) / elapsed
    denoise = f" | {statistics.median(denoise_times):.2f} ms SVGF GPU" if denoise_times else ""
    print(f"{samples} spp | {width}x{height} | {fps:.1f} RT frames/s | "
          f"{gpu_ms:.2f} ms median camera RT GPU time{denoise}", flush=True)
    return width, height, gpu_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svgf", action="store_true",
                        help="Enable SVGF with two passes for both measurements")
    parser.add_argument("--leave-at", type=int, choices=(1, 2),
                        help="Keep this fixed sample count for visual inspection")
    args = parser.parse_args()
    ipc = RtIpc(PLAYER_PIPE_NAME)
    state = ipc.call("render.rt_sampling")
    if not state["available"]:
        raise RuntimeError(state["reason"])
    direct_rt_frames(ipc, None if args.svgf else False)
    invalid, _ = ipc.try_call("render.set_rt_sampling", samples_per_frame=3)
    if invalid:
        raise RuntimeError("Player accepted an invalid sample count")
    if ipc.call("render.gpu_timing_stats")["capturing"]:
        raise RuntimeError("Another RT GPU timing capture is already running")

    previous = state["samples_per_frame"]
    display = ipc.call("player.display")
    finish_at = previous
    try:
        if not display["continuous"]:
            ipc.call("player.set_display", continuous=True)
        if args.svgf:
            ipc.call("render.set_realtime_denoiser", mode="svgf", atrous_iterations=2)
        first = measure(ipc, 1, args.svgf)
        second = measure(ipc, 2, args.svgf)
        if first[:2] != second[:2]:
            raise RuntimeError("The RT extent differed between 1 and 2 spp")
        print(f"Additional sample | {second[2] - first[2]:+.2f} ms GPU per frame")
        if args.leave_at is not None:
            finish_at = args.leave_at
    finally:
        try:
            ipc.call("render.set_gpu_timing", enabled=False)
        finally:
            try:
                ipc.call("render.set_rt_sampling", samples_per_frame=finish_at)
            finally:
                if not display["continuous"]:
                    ipc.call("player.set_display", continuous=False)


if __name__ == "__main__":
    main()
