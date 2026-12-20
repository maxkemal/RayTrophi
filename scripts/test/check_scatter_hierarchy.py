"""Standalone reference check for the RV6b scatter hierarchy selector.

The test deliberately has no engine imports: it is a small CPU oracle for the
preorder forest contract shared by the CPU and stackless GPU selectors.
"""

from dataclasses import dataclass
from math import sqrt
from typing import Iterable, List, Set, Tuple


@dataclass(frozen=True)
class Node:
    center: Tuple[float, float, float]
    radius: float
    error: float
    triangle_count: int
    end_exclusive: int


def shear_bound(rows: Iterable[Iterable[float]]) -> float:
    """Conservative scale bound using the same A^T A as the shader."""
    a = [tuple(float(v) for v in row) for row in rows]
    gram = [[sum(a[k][i] * a[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]
    return sqrt(max(sum(abs(v) for v in row) for row in gram))


def valid_end(nodes: List[Node], index: int) -> bool:
    end = nodes[index].end_exclusive
    return index < end <= len(nodes)


def should_stop(node: Node, focal: float, stretch: float, depth: float,
                previously_selected: bool) -> bool:
    return (node.error * stretch * focal <=
            max(0.0, depth - node.radius * stretch) *
            (1.0 if previously_selected else 0.85))


def cpu_recursive(nodes: List[Node], history: Set[int], focal: float,
                  stretch: float) -> Set[int]:
    selected: Set[int] = set()

    def visit(index: int) -> int:
        if index >= len(nodes):
            return index
        node = nodes[index]
        if not valid_end(nodes, index):
            return index + 1
        depth = node.center[2]
        leaf = node.end_exclusive == index + 1
        if leaf or should_stop(node, focal, stretch, depth, index in history):
            selected.add(index)
            return node.end_exclusive
        child = index + 1
        while child < node.end_exclusive:
            child = visit(child)
        return node.end_exclusive

    cursor = 0
    while cursor < len(nodes):
        cursor = visit(cursor)
    return selected


def gpu_stackless(nodes: List[Node], history: Set[int], focal: float,
                  stretch: float) -> Set[int]:
    selected: Set[int] = set()
    index = 0
    while index < len(nodes):
        node = nodes[index]
        if not valid_end(nodes, index):
            index += 1
            continue
        leaf = node.end_exclusive == index + 1
        if leaf or should_stop(node, focal, stretch, node.center[2], index in history):
            selected.add(index)
            index = node.end_exclusive
        else:
            index += 1
    return selected


def words(bits: Set[int], count: int) -> List[int]:
    out = [0] * ((count + 31) // 32)
    for bit in bits:
        out[bit // 32] |= 1 << (bit % 32)
    return out


def make_forest() -> List[Node]:
    nodes: List[Node] = []

    def add_tree(depth: float, error: float, tris: int) -> None:
        def leaf(cx: float, triangle_count: int, leaf_error: float) -> None:
            nodes.append(Node((cx, 0.0, depth), 0.2, leaf_error,
                              triangle_count, len(nodes) + 1))

        root = len(nodes)
        nodes.append(Node((0.0, 0.0, depth), 1.0, error, tris, 0))
        left = len(nodes)
        nodes.append(Node((-1.0, 0.0, depth), 0.45, error * 0.55, tris // 2, 0))
        leaf(-1.0, tris // 4, error * 0.2)
        leaf(-1.0, tris - tris // 2 - tris // 4, error * 0.2)
        nodes[left] = Node(nodes[left].center, nodes[left].radius, nodes[left].error,
                           tris // 2, len(nodes))
        right = len(nodes)
        nodes.append(Node((1.0, 0.0, depth), 0.45, error * 0.55, tris - tris // 2, 0))
        right_tris = tris - tris // 2
        leaf(1.0, right_tris // 2, error * 0.2)
        leaf(1.0, right_tris - right_tris // 2, error * 0.2)
        nodes[right] = Node(nodes[right].center, nodes[right].radius, nodes[right].error,
                            tris - tris // 2, len(nodes))
        nodes[root] = Node(nodes[root].center, nodes[root].radius, nodes[root].error,
                           tris, len(nodes))

    # Five roots make a mixed-depth forest and put leaves across both bitset words.
    for depth, error, tris in ((3.0, 2.0, 12), (14.0, 5.0, 16),
                               (31.0, 9.0, 20), (7.0, 1.5, 8), (48.0, 12.0, 24)):
        add_tree(depth, error, tris)

    # Invalid spans are intentionally present; both implementations must skip them.
    nodes.append(Node((0.0, 0.0, 10.0), 1.0, 1.0, 3, len(nodes)))
    nodes.append(Node((0.0, 0.0, 10.0), 1.0, 1.0, 3, len(nodes) + 99))
    return nodes


def gpu_masks(nodes, prior, focal, stretch):
    # Emulate a single invocation with an in-place persistent word array.
    masks = words(prior, len(nodes))
    i = 0
    for w, previous in enumerate(masks):
        chosen = 0
        while i < min(len(nodes), 32*(w+1)):
            n = nodes[i]
            assert valid_end(nodes, i)
            bit = 1 << (i % 32)
            z = n.center[2] - n.radius*stretch
            if n.end_exclusive == i+1 or (focal > 0 and z > 0 and
                    n.error*stretch*focal <= z*(1 if bit & previous else .85)):
                chosen |= bit
                i = n.end_exclusive
            else:
                i += 1
        masks[w] = chosen
    return masks


def check_masks():
    # Selecting the root must erase two full words and a partial one.
    nodes = [Node((0, 0, 10), 1, 1, 20, 101)]
    nodes += [Node((0, 0, 10), .1, 0, 1, i+1) for i in range(1, 101)]
    leaves = set(range(1, 101))
    assert gpu_masks(nodes, leaves, 1, 1) == [1, 0, 0, 0]
    assert gpu_masks(nodes, {0}, 10, 1) == words(leaves, len(nodes))
    assert gpu_masks(nodes, {0}, 0, 1) == words(leaves, len(nodes))
    assert gpu_masks(nodes, {0}, 8, 1) == [1, 0, 0, 0]
    assert gpu_masks(nodes, leaves, 8, 1) == words(leaves, len(nodes))
    forest = make_forest()[:-2]
    for f in (.1, 1, 2.5, 4, 100):
        for stretch in (.2, 1, 3):
            prior = {0, 17, 31, 32}
            expected = cpu_recursive(forest, prior, f, stretch)
            assert gpu_masks(forest, prior, f, stretch) == words(expected, len(forest))
            assert gpu_masks(forest, expected, f, stretch) == words(expected, len(forest))


def main() -> None:
    check_masks()
    nodes = make_forest()
    assert len(nodes) > 32
    assert shear_bound(((1.0, 0.2, 0.0), (0.0, 2.0, 0.1),
                        (0.0, 0.0, 0.5))) >= 2.0

    # History intentionally crosses the 32-bit word boundary.
    history = {0, 17, 31, 32, 39}
    for focal, stretch in ((1.0, 1.0), (2.5, 1.0), (1.0, 1.7), (4.0, 0.8)):
        cpu = cpu_recursive(nodes, history, focal, stretch)
        gpu = gpu_stackless(nodes, history, focal, stretch)
        assert cpu == gpu, (focal, stretch, sorted(cpu), sorted(gpu))
        packed = words(cpu, len(nodes))
        assert words(set(i for i in range(len(nodes))
                         if packed[i // 32] & (1 << (i % 32))), len(nodes)) == packed

    # Coverage: selected internal nodes stand for their complete subtree;
    # selected leaves partition the source triangle count with no overlap.
    selected = cpu_recursive(nodes, history, 2.5, 1.0)
    valid_source = sum(nodes[i].triangle_count for i in range(len(nodes))
                       if valid_end(nodes, i) and nodes[i].end_exclusive == i + 7)
    covered = sum(nodes[i].triangle_count for i in selected if valid_end(nodes, i))
    assert covered == valid_source, (covered, valid_source, sorted(selected))
    print("scatter hierarchy reference: PASS")


if __name__ == "__main__":
    main()
