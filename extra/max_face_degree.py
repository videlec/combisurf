r"""
Measure whether the centre of a large face is better in the spring layout in
space or out of it, and print the threshold that the rule below supports.
The constant ``MAX_FACE_DEGREE`` of :mod:`combisurf.layout.spatial_layout`
is chosen with this output in view.

Usage, from the project root::

    sage -python extra/max_face_degree.py DATA [NAME ...]

``DATA`` is a folder of files ``NAME.py``, each defining an oriented map
``M`` (it is run in a scope holding ``OrientedMap`` only). The maps with one
large face are the maps ``AS_IS`` as they are, and the maps ``GROWN`` with
their largest face grown to each degree of ``DEGREES`` (row
``NAME+DEGREE``); the names given restrict them.

For each map, the mesh with ``subdivide=True`` is laid out by the default
:func:`~combisurf.layout.spatial_layout.spatial_layout`, seeds 0, 1 and 2,
with the centre of the large face in the layout (*in*:
``max_face_degree=None``) and out of it (*out*: ``max_face_degree=d - 1``,
``d`` the degree of the large face). The pairs of triangles that cross are
counted among the triangles of the other faces. A row gives the name, ``d``,
the degree of the next largest face, the points of the mesh, the counts
*in*, the counts *out* and their two sums. A row is won by *out* when its
sum *out* is smaller than its sum *in*.

The rows are sorted by degree. The last line is ``max_face_degree: D - 1``
for the smallest degree ``D`` of the table such that every row of degree at
least ``D`` is won by *out*, and the row just below (if any) is not: the
faces of degree ``D`` and more are left out. Without such a degree, it is
``max_face_degree: none (out wins R of N rows)``.
"""
import sys
import time
from pathlib import Path

import sage.all  # noqa: F401

import numpy as np

from combisurf import OrientedMap
from combisurf.layout.spatial_layout import self_crossings, spatial_layout
from combisurf.surface_mesh import SurfaceMesh

AS_IS = ("map1670", "map2525")
GROWN = ("sample-M3-E4000", "sample-M1-E4000")
DEGREES = (50, 100, 200, 400, 800, 1600)
SEEDS = (0, 1, 2)


def read_map(path):
    r"""
    Return the map ``M`` defined by the file ``path``.
    """
    scope = {"OrientedMap": OrientedMap}
    exec(Path(path).read_text(), scope)
    return scope["M"]


def grow_face(m, degree):
    r"""
    Return a copy of ``m`` whose largest face has degree at least ``degree``.

    While the largest face has a degree below ``degree``, the first edge of
    its boundary walk whose other side is another face is deleted, which
    merges the two faces. The edges are then relabelled without a gap, as
    :meth:`~combisurf.oriented_map.OrientedMap.graph` needs.
    """
    m = m.copy(mutable=True)
    # Each deletion removes an edge: the loop stops after at most that many.
    for _ in range(m.num_edges() + 1):
        F = max(m.faces(), key=len)
        if len(F) >= degree:
            m.relabel()
            return m
        inside = set(F)
        for h in F:
            if (h ^ 1) not in inside:
                m.delete_edge(h // 2)
                break
        else:
            raise ValueError("the largest face has degree %d and no other "
                             "face beside it" % len(F))
    raise RuntimeError("grow_face did not stop")


def maps(data, names):
    r"""
    Return the pairs ``(row name, map)`` to measure, restricted to ``names``.
    """
    known = AS_IS + GROWN
    for name in names:
        if name not in known:
            raise ValueError("unknown map %r, expected one of %s"
                             % (name, ", ".join(known)))
    res = []
    for name in known:
        if names and name not in names:
            continue
        m = read_map(Path(data) / (name + ".py"))
        if name in AS_IS:
            res.append((name, m))
        else:
            res.extend(("%s+%d" % (name, d), grow_face(m, d)) for d in DEGREES)
    return res


def measure(name, m):
    r"""
    Return the row of the map ``m``: name, degree, next degree, points, the
    counts in, the counts out.
    """
    mesh = SurfaceMesh(m, subdivide=True)
    degrees = np.array(mesh.face_degrees())
    d = int(degrees.max())
    large = [int(f) for f in np.flatnonzero(degrees == d)]
    rest = degrees[degrees < d]
    following = int(rest.max()) if len(rest) else 0
    counts = {}
    for mfd in (None, d - 1):
        counts[mfd] = [len(self_crossings(mesh, spatial_layout(mesh, seed=seed,
                                                               max_face_degree=mfd),
                                          hidden_faces=large))
                       for seed in SEEDS]
    return [name, d, following, mesh.num_points(), counts[None], counts[d - 1]]


def threshold(rows):
    r"""
    Return the last line for the rows sorted by degree.
    """
    won = [sum(r[5]) < sum(r[4]) for r in rows]
    degrees = [r[1] for r in rows]
    for D in sorted(set(degrees)):
        above = [w for w, d in zip(won, degrees) if d >= D]
        below = [w for w, d in zip(won, degrees) if d < D]
        if all(above) and not (below and below[-1]):
            return "max_face_degree: %d" % (D - 1)
    return "max_face_degree: none (out wins %d of %d rows)" % (sum(won), len(rows))


def main(data, names):
    start = time.perf_counter()
    rows = []
    for name, m in maps(data, names):
        t = time.perf_counter()
        rows.append(measure(name, m))
        sys.stderr.write("%s %.1f s\n" % (name, time.perf_counter() - t))
    rows.sort(key=lambda r: r[1])
    seeds = ",".join(str(s) for s in SEEDS)
    lines = [["map", "degree", "next", "points", "in(%s)" % seeds,
              "out(%s)" % seeds, "in", "out"]]
    for r in rows:
        lines.append([r[0], str(r[1]), str(r[2]), str(r[3]),
                      ",".join(str(c) for c in r[4]), ",".join(str(c) for c in r[5]),
                      str(sum(r[4])), str(sum(r[5]))])
    widths = [max(len(line[i]) for line in lines) for i in range(len(lines[0]))]
    for line in lines:
        print("  ".join(c.ljust(w) for c, w in zip(line, widths)).rstrip())
    print(threshold(rows))
    sys.stderr.write("total %.1f s\n" % (time.perf_counter() - start))


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    main(args[0], args[1:])
