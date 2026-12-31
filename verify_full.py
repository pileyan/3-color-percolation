#!/usr/bin/env python3
"""Verify the local replacement inequality for three colours at p = 1023/1024.

Each record compares the coloured star with the auxiliary cell for one
boundary condition. All probabilities have a common integer denominator.
"""

import argparse
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from math import prod
from multiprocessing import Pool
from typing import BinaryIO, Iterable, Iterator, Optional

Partition = tuple[int, ...]
Pins = tuple[int, int, int, int]
Tables = tuple[list[int], list[int]]
Test = tuple[Partition, int, int, list[int]]

# The four site states are vacancy, red, green and blue.
W = (1, 341, 341, 341)
Q = (2206, 1363, 1300, 1116, 2207)  # 0, 23, 13, 12, F
G = (3, 5)  # closed, open
H = (2, 1)
DEN = 1024**9 * 8 * 3 * 8192
PINS = tuple(product(range(4), repeat=4))
CONFIGURATIONS = 4**9 * 2**2

# bb denotes the copy of b on the far side of g.
CONTACTS = ("bb", "c", "f", "l", "m", "n", "r")
EDGES = (
    ("x", "a"), ("x", "l"), ("x", "f"),
    ("y", "a"), ("y", "m"), ("y", "d"),
    ("z", "b"), ("z", "d"), ("z", "r"),
    ("d", "n"), ("b", "bb"), ("f", "c"),
)
# A spanning tree suffices to represent the fully connected state F.
CENTER = ((), (("b", "c"),), (("a", "c"),), (("a", "b"),),
          (("a", "b"), ("a", "c")))


def require(condition: bool, message: str) -> None:
    """Keep all verification checks active even under python -O."""
    if not condition:
        raise RuntimeError(message)


def check_gates() -> None:
    """Recover Q by averaging over the independent edges g and h."""
    require(sum(W) == 1024 and sum(Q) == 8192 and Q[4] > Q[0],
            "Invalid site or cell distribution")
    require(min(W + Q + G + H) > 0 and sum(G) == 8 and sum(H) == 3,
            "Invalid probability weights")
    right = (3782, 194, 10400, 8928, 17656)
    upper = (6618, 4089, 3900, 26, 1751)
    detach = (0, 1, 0, 0, 1)  # Isolate corner 1 when g is closed.
    add12 = (3, 4, 4, 3, 4)  # Join corners 1 and 2 when h is open.
    require(min(right + upper) >= 0 and sum(right) == 40960
            and sum(upper) == 16384, "Invalid residual distribution")
    rg, rh = [0] * 5, [0] * 5
    for k in range(5):
        rg[k] += G[1] * right[k]
        rg[detach[k]] += G[0] * right[k]
        rh[k] += H[0] * upper[k]
        rh[add12[k]] += H[1] * upper[k]
    require(rg == [40 * q for q in Q], "The right cell does not recover Q")
    require(rh == [6 * q for q in Q], "The upper cell does not recover Q")


def partitions(prefix: Partition = (), groups: int = 0) -> Iterator[Partition]:
    """Assign each contact to an existing block or start the next block."""
    if len(prefix) == len(CONTACTS):
        yield prefix
        return
    for i in range(groups + 1):
        yield from partitions(prefix + (i,), max(groups, i + 1))


PARTS = tuple(partitions())
INDEX = {p: i for i, p in enumerate(PARTS)}


def internal_partition(edges: Iterable[tuple[str, str]]) -> int:
    """Label connected components in order of first contact."""
    adj: dict[str, list[str]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    label = {}
    group = 0
    for v in CONTACTS:
        if v in label:
            continue
        stack = [v]
        while stack:
            a = stack.pop()
            if a not in label:
                label[a] = group
                stack.extend(adj.get(a, ()))
        group += 1
    return INDEX[tuple(label[v] for v in CONTACTS)]


@lru_cache(maxsize=1)
def connectivity() -> list[tuple[int, ...]]:
    """Tabulate contact partitions for each edge mask and central state."""
    rows = []
    for mask in range(1 << len(EDGES)):
        edges = tuple(e for i, e in enumerate(EDGES) if mask & (1 << i))
        rows.append(tuple(internal_partition(edges + center) for center in CENTER))
    return rows


def conducts(a: int, b: int) -> bool:
    return a != 0 and b != 0 and a != b


def star(a: int, b: int, c: int, u: int) -> int:
    """Return the index in Q of the connectivity induced by the star."""
    ea, eb, ec = conducts(a, u), conducts(b, u), conducts(c, u)
    if ea and eb and ec:
        return 4
    if eb and ec:
        return 1
    if ea and ec:
        return 2
    if ea and eb:
        return 3
    return 0


@lru_cache(maxsize=1)
def configurations() -> list:
    """Cache the eight sites other than u without identifying any colours."""
    rows = []
    for a, b, c, d, f, x, y, z in product(range(4), repeat=8):
        # Bit positions follow EDGES. The four pinned edges are added in tables.
        mask = (conducts(x, a) | conducts(x, f) << 2 | conducts(y, a) << 3
                | conducts(y, d) << 5 | conducts(z, b) << 6 | conducts(z, d) << 7)
        w8 = prod(W[v] for v in (a, b, c, d, f, x, y, z))
        states = tuple(star(a, b, c, u) for u in range(4))
        rows.append((mask, x, y, z, d, w8, states))
    return rows


@lru_cache(maxsize=None)
def increments(w8: int) -> list:
    """Return the six numerator contributions for each choice of g, h and u."""
    result = []
    for g, h in product(range(2), repeat=2):
        weights = []
        for u in range(4):
            w = w8 * G[g] * H[h] * W[u]
            weights.append((8192 * w,) + tuple(q * w for q in Q))
        result.append(((g << 10) | (h << 11), weights))
    return result


def tables(pins: Pins) -> Tables:
    """Sum weights by internal partition, conditional on four fixed sites."""
    ell, m, n, r = pins
    coloured = [0] * len(PARTS)
    reference = [0] * len(PARTS)
    graph = connectivity()
    visited = 0
    for mask, x, y, z, d, w8, states in configurations():
        mask |= (conducts(x, ell) << 1 | conducts(y, m) << 4
                 | conducts(z, r) << 8 | conducts(d, n) << 9)
        for bits, weights in increments(w8):
            idx = graph[mask | bits]
            i0, i1, i2, i3, i4 = idx
            # u is immaterial before replacement. Summing over it on both
            # sides puts the two numerators over the same denominator.
            for u, (wy, w0, w1, w2, w3, w4) in enumerate(weights):
                coloured[idx[states[u]]] += wy
                reference[i0] += w0
                reference[i1] += w1
                reference[i2] += w2
                reference[i3] += w3
                reference[i4] += w4
                visited += 1
    require(visited == CONFIGURATIONS, f"Incomplete enumeration for {pins}")
    require(sum(coloured) == sum(reference) == DEN, f"Invalid mass for {pins}")
    return coloured, reference


def boundary_tests() -> Iterator[Test]:
    """List all internal partitions connecting each pair of external blocks."""
    for rho in PARTS:
        k = max(rho) + 1
        hits = {pair: [] for pair in combinations(range(k), 2)}
        for index, pi in enumerate(PARTS):
            # Merge whole components so that a path may re-enter the region.
            labels = list(range(k))
            first = {}
            for outer, inner in zip(rho, pi):
                previous = first.setdefault(inner, outer)
                a, b = labels[outer], labels[previous]
                if a != b:
                    labels = [a if label == b else label for label in labels]
            for i, j in hits:
                if labels[i] == labels[j]:
                    hits[i, j].append(index)
        for (i, j), indices in hits.items():
            yield rho, i, j, indices


@dataclass
class Counts:
    negative: int = 0
    equal: int = 0
    positive: int = 0

    @property
    def total(self) -> int:
        return self.negative + self.equal + self.positive

    def row(self, name: str) -> str:
        return (f"{name:>6} {self.total:>10} {self.negative:>10}"
                f" {self.equal:>10} {self.positive:>10}")


def verify(results: Iterable[Tables], progress: bool, dump: Optional[BinaryIO]) -> str:
    """Compare exact numerators and return a deterministic report."""
    require(len(PARTS) == len(INDEX) == 877, "Unexpected partition count")
    tests = list(boundary_tests())
    require(len(tests) == 4802, "Unexpected number of block pairs")
    counts = {k: Counts() for k in range(2, 8)}
    smallest = example = first_failure = None
    processed = 0
    for pins, (coloured, reference) in zip(PINS, results):
        for rho, i, j, hits in tests:
            cy = sum(map(coloured.__getitem__, hits))
            cq = sum(map(reference.__getitem__, hits))
            if dump is not None:
                dump.write(cy.to_bytes(16, "little") + cq.to_bytes(16, "little"))
            z = cy - cq
            row = counts[max(rho) + 1]
            if z < 0:
                if first_failure is None:
                    first_failure = f"{pins=}, {rho=}, {i=}, {j=}, Z={z}"
                row.negative += 1
            elif z == 0:
                row.equal += 1
            else:
                row.positive += 1
                if smallest is None or z < smallest:
                    smallest = z
            if (pins, rho, i, j) == ((1, 2, 1, 1), (0, 1, 2, 3, 4, 5, 2), 3, 4):
                example = cy, cq
        processed += 1
        if progress and (processed == 1 or processed % 8 == 0):
            print(f"Boundary assignments completed: {processed}/{len(PINS)}",
                  file=sys.stderr, flush=True)

    total = Counts(sum(r.negative for r in counts.values()),
                   sum(r.equal for r in counts.values()),
                   sum(r.positive for r in counts.values()))
    require(processed * CONFIGURATIONS == 268435456 and total.total == 1229312,
            "Incomplete verification")
    require(total.negative == 0, f"First failed inequality: {first_failure}")
    require(example is not None and smallest is not None, "Missing reference values")
    rows = [r.row(str(k)) for k, r in counts.items()]
    return "\n".join([
        "Local replacement at p = 1023/1024",
        f"Internal assignments: {processed * CONFIGURATIONS}",
        "",
        "Blocks      Tests      Z < 0      Z = 0      Z > 0",
        *rows,
        total.row("Total"),
        "",
        f"Common denominator: {DEN}",
        f"Smallest positive Z: {smallest}",
        f"Example numerators (star, auxiliary): {example}",
        "All local inequalities hold.",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", "--jobs", type=int, default=1, help="worker processes")
    parser.add_argument("--progress", action="store_true", help="report progress on stderr")
    parser.add_argument("--dump", metavar="FILE", help="write numerator pairs to a new file")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    check_gates()
    with open(args.dump, "xb") if args.dump else nullcontext() as dump:
        if args.jobs == 1:
            report = verify(map(tables, PINS), args.progress, dump)
        else:
            with Pool(args.jobs) as pool:
                report = verify(pool.imap(tables, PINS), args.progress, dump)
    print(report)


if __name__ == "__main__":
    main()
