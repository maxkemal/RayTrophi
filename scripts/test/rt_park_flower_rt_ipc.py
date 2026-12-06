"""Accept the park flower animation in an already-open Full RT Player scene.

The test is deliberately disposable: it only runs when ``--exercise-disposable``
is present and requires a freshly prepared park (no flower has bloomed yet).
It does not reset wet paint or open/save a project.  Run it from a separate
terminal while the Player is open on the fresh scene.
"""

import argparse
import json
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


POLL_SECONDS = 0.05
TIMEOUT_SECONDS = 40.0


def demo(ipc, operation="status", **config):
    return ipc.call("paint.wet_demo", operation=operation, config=config)


def runtime(ipc):
    return ipc.call("agent.get_state_summary", include_probe=False)["runtime"]


def wait_until(predicate, label):
    deadline = time.monotonic() + TIMEOUT_SECONDS
    latest = None
    while time.monotonic() < deadline:
        latest = predicate()
        if latest:
            return latest
        time.sleep(POLL_SECONDS)
    raise AssertionError(f"Timed out waiting for {label}: {latest}")


def simulation_counters(state):
    counters = state.get("simulation")
    assert isinstance(counters, dict), state
    required = ("raster_rebuilds", "direct_rt_geometry_rebuilds", "direct_rt_blas_refit_nodes",
                "direct_rt_transform_batches")
    missing = [key for key in required if key not in counters]
    assert not missing, f"Player build lacks RT park counters: {missing}"
    return {key: int(counters[key]) for key in required}


def wait_settled(ipc):
    def settled():
        state = runtime(ipc)
        if not state.get("scene_ready") or state.get("error") or state.get("device_lost"):
            return None
        return state

    wait_until(settled, "the Full RT scene to load")
    # Live gameplay continues presenting, so render_pending is not an idle test.
    time.sleep(1.0)
    return runtime(ipc)


def run(ipc):
    presentation = ipc.call("viewport.get_presentation_status")
    assert presentation.get("active_tier") == "full_vulkan_rt", presentation
    assert presentation.get("direct_rt_presenting") is True, presentation

    before_demo = demo(ipc)
    park = before_demo.get("park_life", {})
    total = int(park.get("flowers_total", 0))
    assert before_demo.get("prepared") and park.get("flowers_enabled") and total > 0, (
        "Open a fresh Boyama Odası park scene with flowers", before_demo)
    assert before_demo.get("running") is True, "Start the open Player before running this test"
    assert park.get("flowers_bloomed") == 0 and not park.get("butterflies"), (
        "The test requires a fresh, unbloomed park; it will not reset paint or park state",
        park)

    settled = wait_settled(ipc)
    baseline = simulation_counters(settled)
    base_fold = park.get("petal_fold", {})
    base_revision = int(base_fold.get("revision", 0))

    demo(ipc, "park_life", action="bloom_all")

    def opened_with_geometry():
        current = demo(ipc)
        current_park = current.get("park_life", {})
        current_runtime = runtime(ipc)
        fold = current_park.get("petal_fold", {})
        counters = simulation_counters(current_runtime)
        assert counters["direct_rt_geometry_rebuilds"] == baseline["direct_rt_geometry_rebuilds"], (
            "Flower animation triggered a direct RT geometry rebuild", baseline, counters)
        assert counters["raster_rebuilds"] == baseline["raster_rebuilds"], (
            "Full RT flower animation triggered a raster rebuild", baseline, counters)
        if (current_park.get("flowers_open") == total and
                current_park.get("flowers_bloomed") == total and
                int(fold.get("revision", 0)) > base_revision and
                counters["direct_rt_blas_refit_nodes"] >
                baseline["direct_rt_blas_refit_nodes"] and
                counters["direct_rt_transform_batches"] >
                baseline["direct_rt_transform_batches"]):
            return current, current_runtime
        return None

    result = wait_until(opened_with_geometry, "flower petal refits and RT transform batches")
    after_demo, after_runtime = result
    after = simulation_counters(after_runtime)
    assert after["direct_rt_blas_refit_nodes"] > baseline["direct_rt_blas_refit_nodes"], (
        baseline, after)
    assert after["direct_rt_transform_batches"] > baseline["direct_rt_transform_batches"], (
        baseline, after)
    assert int(after_demo["park_life"]["petal_fold"]["revision"]) > base_revision

    return {
        "scene": ipc.call("project.path"),
        "tier": presentation["active_tier"],
        "flowers": total,
        "baseline": baseline,
        "after": after,
        "deltas": {key: after[key] - baseline[key] for key in baseline},
        "petal_fold_revision_delta": (
            int(after_demo["park_life"]["petal_fold"]["revision"]) - base_revision),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise-disposable", action="store_true",
                        help="allow bloom_all on the freshly opened disposable park scene")
    args = parser.parse_args()
    if not args.exercise_disposable:
        parser.error("open a fresh Boyama Odası Full RT scene and pass --exercise-disposable")
    ipc = RtIpc(pipe_name=PLAYER_PIPE_NAME)
    try:
        print(json.dumps(run(ipc), indent=2))
    finally:
        ipc.close()


if __name__ == "__main__":
    main()
