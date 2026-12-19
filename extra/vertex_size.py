r"""
Measure the gap between the vertices of the maps laid out in space, and print
the constants that the default radius of the dots of
:class:`~combisurf.spatial_plot.SpatialPlot` is chosen with
(``MAX_VERTEX_SIZE`` and ``VERTEX_SIZE_FACTOR`` of
:mod:`combisurf.spatial_plot`).

Usage, from the project root::

    sage -python extra/vertex_size.py DATA

``DATA`` is a folder of files ``NAME.py``, each defining an oriented map
``M`` (it is run in a scope holding ``OrientedMap`` only).

Each map is laid out by the default
:func:`~combisurf.layout.spatial_layout.spatial_layout` (seed 0). The columns
of a row, sorted by number of vertices, are:

- ``map``, ``vertices``, ``edges`` -- the name and the sizes of the map;
- ``nearest`` -- the median over the vertices of the distance to the nearest
  other vertex, divided by the extent of the picture (the largest side of the
  bounding box of all the points of the mesh); ``nan`` for a map with one
  vertex;
- ``rule`` -- the radius ``default_vertex_size(vertices)``;
- ``max/nearest`` and ``rule/nearest`` -- the diameter of a dot of radius
  ``MAX_VERTEX_SIZE`` and of radius ``rule``, over ``nearest``.

The last three lines are ``MAX_VERTEX_SIZE``, ``VERTEX_SIZE_FACTOR`` and the
two counts of vertices where the rule leaves the cap and reaches the floor
(the largest ``nv`` with ``default_vertex_size(nv)`` equal to
``MAX_VERTEX_SIZE``, and the largest with it above ``DEFAULT_EDGE_SIZE``).

The factor is chosen so that the last column stays below one half on the
maps that the floor does not reach: a dot is then narrower than half the gap
to its nearest neighbour.
"""
import sys
from pathlib import Path

import sage.all  # noqa: F401

import numpy as np
from scipy.spatial import cKDTree

from combisurf import OrientedMap
from combisurf.layout.spatial_layout import spatial_layout
from combisurf.spatial_plot import (DEFAULT_EDGE_SIZE, MAX_VERTEX_SIZE,
                                    VERTEX_SIZE_FACTOR, default_vertex_size)
from combisurf.surface_mesh import SurfaceMesh


def read_map(path):
    r"""
    Return the map ``M`` defined by the file ``path``.
    """
    scope = {"OrientedMap": OrientedMap}
    exec(Path(path).read_text(), scope)
    return scope["M"]


def measure(name, m):
    r"""
    Return the row of the map ``m``: name, vertices, edges, nearest, rule,
    and the two ratios.
    """
    mesh = SurfaceMesh(m)
    pos = np.asarray(spatial_layout(mesh, seed=0)).reshape(3, -1)
    extent = float((pos.max(axis=1) - pos.min(axis=1)).max())
    v = pos[:, mesh.point_dimensions() == 0].T
    nv = len(v)
    if nv < 2:
        nearest = float("nan")
    else:
        dist, _ = cKDTree(v).query(v, k=2)
        nearest = float(np.median(dist[:, 1])) / extent
    rule = default_vertex_size(nv)
    return [name, nv, m.num_edges(), nearest, rule,
            2 * MAX_VERTEX_SIZE / nearest, 2 * rule / nearest]


def last_count(predicate):
    r"""
    Return the largest ``nv`` such that ``predicate(nv)`` holds, the
    predicate being true up to a point and false after it.
    """
    nv = 1
    while predicate(2 * nv):
        nv *= 2
    lo, hi = nv, 2 * nv
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if predicate(mid):
            lo = mid
        else:
            hi = mid
    return lo


def main(data):
    rows = [measure(p.stem, read_map(p)) for p in sorted(Path(data).glob("*.py"))]
    rows.sort(key=lambda r: r[1])
    lines = [["map", "vertices", "edges", "nearest", "rule", "max/nearest",
              "rule/nearest"]]
    for r in rows:
        lines.append([r[0], str(r[1]), str(r[2]), "%.4f" % r[3],
                      "%.4f" % r[4], "%.2f" % r[5], "%.2f" % r[6]])
    widths = [max(len(line[i]) for line in lines) for i in range(len(lines[0]))]
    for line in lines:
        print("  ".join(c.ljust(w) if i == 0 else c.rjust(w)
                        for i, (c, w) in enumerate(zip(line, widths))))
    print("MAX_VERTEX_SIZE: %s" % MAX_VERTEX_SIZE)
    print("VERTEX_SIZE_FACTOR: %s" % VERTEX_SIZE_FACTOR)
    print("rule leaves the cap after %d vertices, reaches the floor after %d"
          % (last_count(lambda nv: default_vertex_size(nv) == MAX_VERTEX_SIZE),
             last_count(lambda nv: default_vertex_size(nv) > DEFAULT_EDGE_SIZE)))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
