"""Live IPC verification for the shared observe.spatial and observe.check_invariants endpoints.

Runs read-only spatial summary and invariant checks against an open Studio or
Player instance without mutating scene state.
"""

import argparse
import math

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc

SPATIAL_OBJECT_KEYS = {
    "name",
    "world_min",
    "world_max",
    "center",
    "visible",
    "in_frustum",
    "has_physics",
}

INVARIANT_CHECKS = [
    "grounded_on_terrain",
    "no_interpenetration",
    "bounds_finite",
]

VIOLATION_KEYS = {
    "check",
    "entity",
    "detail",
}


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_vec3(value):
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in value
        )
    )


def assert_spatial_schema(result):
    assert isinstance(result, dict), f"Expected dict result, got {type(result).__name__}"
    for key in ("count", "total_objects", "objects"):
        assert key in result, f"Missing key {key!r} in {result}"

    assert _is_int(result["count"]) and result["count"] >= 0, result
    assert _is_int(result["total_objects"]) and result["total_objects"] >= 0, result
    assert result["count"] <= result["total_objects"], result

    objects = result["objects"]
    assert isinstance(objects, list), result
    assert len(objects) == result["count"], (
        f"Expected {result['count']} objects, got {len(objects)}"
    )

    for obj in objects:
        assert isinstance(obj, dict), f"Expected object dict, got {type(obj).__name__}"
        missing = SPATIAL_OBJECT_KEYS - set(obj)
        assert not missing, f"Missing object keys {sorted(missing)} in {obj}"
        assert isinstance(obj["name"], str), obj
        assert _is_vec3(obj["world_min"]), obj
        assert _is_vec3(obj["world_max"]), obj
        assert _is_vec3(obj["center"]), obj
        assert isinstance(obj["visible"], bool), obj
        assert isinstance(obj["in_frustum"], bool), obj
        assert isinstance(obj["has_physics"], bool), obj


def assert_invariants_schema(result, requested_checks):
    assert isinstance(result, dict), f"Expected dict result, got {type(result).__name__}"
    for key in ("ok", "checked", "violations"):
        assert key in result, f"Missing key {key!r} in {result}"

    assert isinstance(result["ok"], bool), result
    checked = result["checked"]
    assert isinstance(checked, list) and all(isinstance(c, str) for c in checked), result
    missing_checks = set(requested_checks) - set(checked)
    assert not missing_checks, f"Missing checked invariants {sorted(missing_checks)} in {checked}"

    violations = result["violations"]
    assert isinstance(violations, list), result
    for violation in violations:
        assert isinstance(violation, dict), (
            f"Expected violation dict, got {type(violation).__name__}"
        )
        missing = VIOLATION_KEYS - set(violation)
        assert not missing, f"Missing violation keys {sorted(missing)} in {violation}"
        assert isinstance(violation["check"], str), violation
        assert isinstance(violation["entity"], str), violation
        assert isinstance(violation["detail"], str), violation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--player",
        action="store_true",
        help="Connect to an open Player pipe instead of Studio.",
    )
    parser.add_argument(
        "--pipe",
        default=None,
        help="Explicit Windows named-pipe path (overrides --player default).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Timeout in seconds (default: 5.0).",
    )
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")

    pipe_name = args.pipe or (PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    ipc = RtIpc(pipe_name)
    try:
        full_spatial = ipc.call("observe.spatial")
        assert_spatial_schema(full_spatial)
        print(
            f"PASS observe.spatial default "
            f"(count={full_spatial['count']}, total_objects={full_spatial['total_objects']})"
        )

        frustum_spatial = ipc.call("observe.spatial", in_frustum_only=True)
        assert_spatial_schema(frustum_spatial)
        assert all(obj["in_frustum"] is True for obj in frustum_spatial["objects"]), (
            frustum_spatial
        )
        print(
            f"PASS observe.spatial in_frustum_only "
            f"(count={frustum_spatial['count']}, total_objects={frustum_spatial['total_objects']})"
        )

        sample_prefix = ""
        if full_spatial["objects"]:
            first_name = full_spatial["objects"][0]["name"]
            sample_prefix = first_name[: min(len(first_name), 4)]
        else:
            sample_prefix = "__rt_observe_spatial_empty__"

        filtered_spatial = ipc.call(
            "observe.spatial",
            prefix=sample_prefix,
            max_items=10,
        )
        assert_spatial_schema(filtered_spatial)
        assert filtered_spatial["count"] <= 10, filtered_spatial
        assert all(obj["name"].startswith(sample_prefix) for obj in filtered_spatial["objects"]), (
            filtered_spatial
        )
        print(
            f"PASS observe.spatial prefix+max_items "
            f"(prefix={sample_prefix!r}, count={filtered_spatial['count']})"
        )

        invariants = ipc.call("observe.check_invariants", checks=INVARIANT_CHECKS)
        assert_invariants_schema(invariants, INVARIANT_CHECKS)
        print(
            f"PASS observe.check_invariants "
            f"(ok={invariants['ok']}, checked={len(invariants['checked'])}, "
            f"violations={len(invariants['violations'])})"
        )
        return 0
    finally:
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
