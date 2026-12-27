"""IPC contract smoke test for the P2 mesh shape channel."""

import argparse
import uuid
from rt_ipc import RtIpc, RtIpcError

parser = argparse.ArgumentParser(description="Run on a disposable flat mesh in a test scene")
parser.add_argument("object", help="Name of a flat mesh with at least one vertex")
target = parser.parse_args().object


client = RtIpc()


def call(method, **params):
    try:
        return client.call(method, **params)
    except RtIpcError as error:
        raise AssertionError(f"{method}: {error}") from error


result = call("mesh.shapes.list", object=target)
assert result["object"] == target, result
assert isinstance(result["shapes"], list), result

name = "__codex_shape_contract_" + uuid.uuid4().hex[:8]
added = call(
    "mesh.shapes.add",
    object=target,
    shape={
        "name": name,
        "kind": "expression",
        "weight": 0.0,
        "deltas": [{"vertex": 0, "position": [0.001, 0.0, 0.0]}],
    },
)
assert added["shape"] == name, added

updated = call("mesh.shapes.set_weight", object=target, shape=name, weight=0.5)
assert updated["weight"] == 0.5, updated

try:
    call("mesh.shapes.set_weight", object=target, shape=name, weight=2.0)
except AssertionError:
    pass
else:
    raise AssertionError("out-of-range shape weight was accepted")

channels = call("mesh.shapes.list", object=target)["shapes"]
assert next(item["weight"] for item in channels if item["name"] == name) == .5
print("PASS mesh shape IPC contract", name)
