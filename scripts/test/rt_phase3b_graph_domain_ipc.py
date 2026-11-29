"""Live IPC acceptance for Phase 3B graph and unified-domain authoring.

Run externally with RayTrophi Studio open (the script never launches/builds):

    python scripts/test/rt_phase3b_graph_domain_ipc.py

The test uses an existing unused Principled material and a disposable Matter
domain.  It validates the atomic graph-document boundary by applying a valid
document, rejecting a bad link, and proving the installed graph is unchanged.
Invalid domain bounds are likewise rejected without adding a domain.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc, RtIpcError


def expect_error(client: RtIpc, method: str, **params) -> str:
    try:
        client.call(method, **params)
    except RtIpcError as exc:
        return str(exc)
    raise AssertionError(f"{method} unexpectedly accepted invalid input")


def domain_names(client: RtIpc) -> set[str]:
    result = client.call("fluid.list_domains")
    assert isinstance(result, dict) and isinstance(result.get("domains"), list), result
    return {str(row["name"]) for row in result["domains"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    ipc = RtIpc()
    material = None
    domain = f"Phase3B_IPC_{uuid.uuid4().hex[:10]}"
    material_graph_installed = False
    sim_graph_installed = False
    try:
        # Discover the actual catalog selectors before authoring either graph.
        type_catalog = ipc.call("nodes.types")
        type_ids = {row["type_id"] for row in type_catalog}
        assert "MatV2.Output" in type_ids, "Material Output selector is not registered"
        sim_type = next(
            (type_id for type_id in sorted(type_ids)
             if type_id.startswith("sim.") and type_id != "sim.domain_ref"),
            None,
        )
        assert sim_type, "no non-owner simulation node selector is registered"
        print(f"[PASS] nodes.types selectors (simulation={sim_type})")

        materials = ipc.call("material.list")
        graph_names_before = set(ipc.call("nodes.graphs", graph_type="material"))
        candidates = [
            row["name"] for row in materials
            if row.get("type") == "principled" and row["name"] not in graph_names_before
        ]
        assert candidates, "need an existing Principled material without a node graph"
        material = candidates[0]

        valid_material = {
            "nodes": [{"id": 1, "type_id": "MatV2.Output", "x": 0.0, "y": 0.0}],
            "links": [],
        }
        applied = ipc.call(
            "nodes.apply_graph_json",
            graph_type="material",
            graph_name=material,
            document=valid_material,
            scope="",
        )
        assert applied["node_count"] == 1 and applied["link_count"] == 0, applied
        material_graph_installed = True
        material_nodes_before = ipc.call("nodes.list", graph_type="material", graph_name=material)

        bad_material = {
            "nodes": [{"id": 1, "type_id": "MatV2.Output"}],
            "links": [{"from_node": 1, "from_out": 999, "to_node": 1, "to_in": 0}],
        }
        error = expect_error(
            ipc,
            "nodes.apply_graph_json",
            graph_type="material",
            graph_name=material,
            document=bad_material,
            scope="",
        )
        material_nodes_after = ipc.call("nodes.list", graph_type="material", graph_name=material)
        assert material_nodes_after == material_nodes_before, material_nodes_after
        print(f"[PASS] material graph bad-link rejection is atomic: {error}")

        domains_before = domain_names(ipc)
        bounds_error = expect_error(
            ipc,
            "sim.create_unified_domain",
            name=domain,
            bounds_min=[1.0, 1.0, 1.0],
            bounds_max=[0.0, 0.0, 0.0],
            voxel_size=0.1,
            gas_enabled=True,
            liquid_enabled=True,
            default_substance="Water",
        )
        assert domain_names(ipc) == domains_before, domain_names(ipc)
        print(f"[PASS] invalid unified-domain bounds leave scene unchanged: {bounds_error}")

        created = ipc.call(
            "sim.create_unified_domain",
            name=domain,
            bounds_min=[-1.0, 0.0, -1.0],
            bounds_max=[1.0, 2.0, 1.0],
            voxel_size=0.1,
            gas_enabled=True,
            liquid_enabled=True,
            default_substance="Water",
        )
        assert created["name"] == domain and created["default_substance"] == "Water", created

        valid_sim = {
            "nodes": [{"id": 1, "type_id": sim_type}],
            "links": [],
        }
        sim_result = ipc.call(
            "nodes.apply_graph_json",
            graph_type="simulation",
            graph_name=domain,
            document=valid_sim,
            scope="domain",
        )
        assert sim_result["node_count"] >= 2 and sim_result["link_count"] == 0, sim_result
        sim_graph_installed = True
        sim_nodes_before = ipc.call("sim_graph.nodes", scope="domain", owner=domain)

        bad_sim = {
            "nodes": [{"id": 1, "type_id": sim_type}],
            "links": [{"from_node": 1, "from_out": 0, "to_node": 999, "to_in": 0}],
        }
        error = expect_error(
            ipc,
            "nodes.apply_graph_json",
            graph_type="simulation",
            graph_name=domain,
            document=bad_sim,
            scope="domain",
        )
        sim_nodes_after = ipc.call("sim_graph.nodes", scope="domain", owner=domain)
        assert sim_nodes_after == sim_nodes_before, sim_nodes_after
        print(f"[PASS] simulation graph bad-link rejection is atomic: {error}")
        print("PASS: Phase 3B graph JSON and unified-domain IPC acceptance")
        return 0
    finally:
        if sim_graph_installed:
            try:
                ipc.call("sim_graph.delete", scope="domain", owner=domain)
            except RtIpcError:
                pass
        if material_graph_installed and material:
            try:
                ipc.call("nodes.remove_graph", graph_type="material", graph_name=material)
            except RtIpcError:
                pass
        try:
            ipc.call("fluid.remove_domain", domain=domain)
        except RtIpcError:
            pass
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
