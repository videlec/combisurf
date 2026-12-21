r"""
Layout of a surface mesh in space

The coordinates of a :class:`~combisurf.surface_mesh.SurfaceMesh` are an
array of shape ``(3, n)``, one row per coordinate and one column per point of
the mesh. :func:`self_crossings` measures how far they are from an embedding
of the surface: it lists the pairs of triangles of the mesh that cross each
other.

:func:`spatial_layout` computes such coordinates by a spring layout of the
graph of the mesh: the own layout of this module, on numpy and scipy
arrays, which can use the faces of the mesh (the rest lengths of the spokes
and springs across the sides of the triangles, :func:`layout_springs`) and
smooths the surface by a bending step, or the spring layouts of SageMath and of networkx. The own layout can refine
its result on a scaffold, a triangulation of the surface finer than the
mesh around the triangles that cross or have no shape of their own
(:func:`layout_scaffold`, :func:`cut_scaffold`), which exists during the
layout only.

EXAMPLES::

    sage: import numpy as np
    sage: from combisurf import OrientedMap
    sage: from combisurf.surface_mesh import SurfaceMesh
    sage: from combisurf.layout.spatial_layout import self_crossings
    sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"), subdivide=False)
    sage: pos = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 1, 0], [-1, -1, 0]]).T
    sage: self_crossings(mesh, pos)
    array([], shape=(0, 2), dtype=int64)
"""
# ****************************************************************************
#  This file is part of combisurf
#
#       Copyright (C) 2026 Vincent Delecroix
#
#  This program is free software; you can redistribute it and/or
#  modify it under the terms of the GNU General Public License
#  as published by the Free Software Foundation; either version 2
#  of the License, or (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program; if not, write to the Free Software
#  Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
# ****************************************************************************

import numbers
import operator

import numpy as np

from combisurf.surface_mesh import SurfaceMesh, resolve_hidden_faces

# A box whose largest side is at most the side of a cell meets at most 2
# cells along each axis, 8 in all, and one of largest side at most three
# cells 64. A box meeting more cells is long compared with the typical
# triangle (a spoke of a large face crosses the whole picture): registered
# in the grid it would add one entry per cell and one candidate pair per
# triangle of each of these cells, repeated in every cell that two long
# boxes share, whereas a direct comparison of its box with every box costs
# one vectorised test per triangle and yields each pair once.
MAX_CELLS_PER_BOX = 64

# The cell coordinates are packed into one integer of 63 bits, 21 bits per
# axis: the side of a cell is raised to the span of the boxes divided by
# 2^20, so that a coordinate stays below 2^21.
_CELL_BITS = 21

# Pairs of boxes or of triangles handled at once, to bound the size of the
# temporary arrays of the vectorised tests (a few dozen arrays of three
# floats per pair).
_CHUNK = 1 << 16


def _frozen_pairs(pairs):
    pairs = np.ascontiguousarray(pairs, dtype=np.int64).reshape(-1, 2)
    pairs.setflags(write=False)
    return pairs


def _overlap(lo, hi, i, j):
    # Whether the closed boxes ``i`` and ``j`` meet, for index arrays.
    return ((lo[i] <= hi[j]) & (lo[j] <= hi[i])).all(axis=1)


def candidate_pairs(lo, hi):
    r"""
    Return the pairs of boxes that overlap, through a uniform grid.

    The side of a cell is the median of the largest sides of the boxes,
    raised to at least the span of the boxes divided by `2^{20}` (so that
    the three coordinates of a cell pack into one integer), and replaced by
    1 when every box is one and the same point. Each box is registered in
    every cell it meets, except the boxes meeting more than
    ``MAX_CELLS_PER_BOX`` cells, which are compared with every box
    directly. Two closed boxes that overlap share a point, whose cell both
    meet, so the pairs of boxes registered in a common cell, with those of
    the large boxes, hold all the overlapping pairs; they are deduplicated,
    then kept when the boxes overlap.

    INPUT:

    - ``lo``, ``hi`` -- float arrays of shape ``(t, 3)``, the lowest and the
      highest corners of the boxes

    OUTPUT: an integer array of shape ``(k, 2)``, the pairs ``(i, j)`` with
    ``i < j`` of boxes whose closed boxes meet, each pair once, the rows
    sorted

    EXAMPLES::

        sage: import numpy as np
        sage: from combisurf.layout.spatial_layout import candidate_pairs
        sage: lo = np.array([[0., 0, 0], [1, 1, 1], [3, 0, 0], [-5, 0.5, 0.5]])
        sage: hi = np.array([[1., 1, 1], [2, 2, 2], [4, 1, 1], [5, 0.6, 0.6]])
        sage: candidate_pairs(lo, hi).tolist()
        [[0, 1], [0, 3], [2, 3]]

    TESTS:

    Two groups of 300 equal boxes of side 1, each box in the 8 cells of
    side 1 that it meets: the pairs of one cell fit in one run, those of
    the 16 cells do not::

        sage: from combisurf.layout.spatial_layout import _CHUNK
        sage: lo = np.zeros((600, 3))
        sage: lo[300:] += 5
        sage: hi = lo + 1
        sage: 300 * 299 // 2 < _CHUNK < 16 * (300 * 299 // 2)
        True
        sage: len(candidate_pairs(lo, hi)) == 2 * (300 * 299 // 2)
        True

    Coordinates whose differences overflow::

        sage: candidate_pairs(np.array([[-1e308, 0, 0], [0, 0, 0]]),
        ....:                 np.array([[0, 0, 0], [1e308, 0, 0]]))
        Traceback (most recent call last):
        ...
        ValueError: the coordinates are too large for the grid: the span of the boxes is not a finite float
    """
    lo = np.asarray(lo, dtype=float).reshape(-1, 3)
    hi = np.asarray(hi, dtype=float).reshape(-1, 3)
    t = len(lo)
    if t < 2:
        return np.zeros((0, 2), dtype=np.int64)

    origin = lo.min(axis=0)
    span = float((hi.max(axis=0) - origin).max())
    if not np.isfinite(span):
        raise ValueError("the coordinates are too large for the grid: the "
                         "span of the boxes is not a finite float")
    side = float(np.median((hi - lo).max(axis=1)))
    side = max(side, span / (1 << (_CELL_BITS - 1)))
    if not side > 0:
        # Every box is the same point.
        side = 1.0
    # Floor of a monotonic function of the coordinate: a point of two boxes
    # lies in a cell that both boxes are registered in.
    clo = np.floor((lo - origin) / side).astype(np.int64)
    chi = np.floor((hi - origin) / side).astype(np.int64)
    extent = chi - clo + 1
    ncells = extent.prod(axis=1)
    large = np.flatnonzero(ncells > MAX_CELLS_PER_BOX)
    small = np.flatnonzero(ncells <= MAX_CELLS_PER_BOX)

    found = []

    # The small boxes in the grid: one entry per box and cell.
    counts = ncells[small]
    total = int(counts.sum())
    box = np.repeat(small, counts)
    k = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    ex, ey = extent[box, 0], extent[box, 1]
    cx = clo[box, 0] + k % ex
    cy = clo[box, 1] + (k // ex) % ey
    cz = clo[box, 2] + k // (ex * ey)
    key = (cx << (2 * _CELL_BITS)) | (cy << _CELL_BITS) | cz
    order = np.lexsort((box, key))
    key, box = key[order], box[order]
    # Each entry is paired with the entries after it in its cell, by runs of
    # consecutive entries holding at most _CHUNK pairs (or one entry, whose
    # pairs are fewer than the boxes): the pairs of a dense cell, quadratic
    # in its number of boxes, are never all built at once.
    _, start, size = np.unique(key, return_index=True, return_counts=True)
    end = np.repeat(start + size, size)
    after = end - 1 - np.arange(total, dtype=np.int64)
    upto = np.cumsum(after)
    before = upto - after
    s = 0
    while s < total:
        e = int(np.searchsorted(upto, before[s] + _CHUNK, side="right"))
        e = max(e, s + 1)
        run = after[s:e]
        npairs = int(run.sum())
        if npairs:
            src = np.repeat(np.arange(s, e, dtype=np.int64), run)
            offset = (np.arange(npairs, dtype=np.int64)
                      - np.repeat(before[s:e] - before[s], run))
            a, b = box[src], box[src + 1 + offset]
            keep = _overlap(lo, hi, a, b)
            found.append(np.stack([a[keep], b[keep]], axis=1))
        s = e

    # The large boxes against every box, by blocks of bounded size.
    if len(large):
        block = max(1, (1 << 22) // t)
        for s in range(0, len(large), block):
            rows = large[s:s + block]
            meet = ((lo[rows, None, :] <= hi[None, :, :])
                    & (lo[None, :, :] <= hi[rows, None, :])).all(axis=2)
            i, j = np.nonzero(meet)
            i = rows[i]
            keep = i != j
            found.append(np.stack([i[keep], j[keep]], axis=1))

    if not found:
        return np.zeros((0, 2), dtype=np.int64)
    pairs = np.concatenate(found)
    pairs = np.sort(pairs, axis=1)
    pairs = np.unique(pairs[:, 0] * t + pairs[:, 1])
    return np.stack([pairs // t, pairs % t], axis=1)


def _orient(a, b, c, d):
    # det(b - a, c - a, d - a), row by row.
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)


def _segment_crosses(p, q, a, b, c):
    # Whether the segment pq crosses the triangle abc, row by row, with
    # strict signs: a zero volume makes it false.
    s = np.sign(_orient(a, b, c, p)) * np.sign(_orient(a, b, c, q))
    t1 = np.sign(_orient(p, q, a, b))
    t2 = np.sign(_orient(p, q, b, c))
    t3 = np.sign(_orient(p, q, c, a))
    return (s < 0) & (t1 != 0) & (t1 == t2) & (t2 == t3)


def crossing_mask(pos, triangles, pairs):
    r"""
    Return which of the pairs of triangles cross.

    The test rests on one predicate, a segment ``pq`` crossing a triangle
    ``abc``: ``orient(a, b, c, p)`` and ``orient(a, b, c, q)`` are of
    opposite strict signs and ``orient(p, q, a, b)``, ``orient(p, q, b,
    c)``, ``orient(p, q, c, a)`` are of the same strict sign, where
    ``orient(a, b, c, d) = det(b - a, c - a, d - a)``. Two triangles are
    compared by the number of points (indices, not coordinates) they share:

    - none: they cross when one of the three sides of either crosses the
      other;
    - one point ``x``: they cross when the side of either opposite to ``x``
      crosses the other, since their intersection is then a segment from
      ``x`` whose far end lies on one of these two sides;
    - two or three: they never count (two triangles on a common side meet
      along it; three is a triangle of a face that meets itself, met twice).

    A triangle with a repeated point (the fan of a loop that is not
    subdivided) has no interior and never counts. A zero volume (coplanar or
    touching triangles) makes the predicate false, so such pairs do not
    count; coordinates computed in floating point meet them only by
    accident.

    INPUT:

    - ``pos`` -- a float array of shape ``(3, n)``

    - ``triangles`` -- an integer array of shape ``(t, 3)`` of indices of
      points

    - ``pairs`` -- an integer array of shape ``(k, 2)`` of indices of
      triangles

    OUTPUT: a boolean array of length ``k``

    EXAMPLES::

        sage: import numpy as np
        sage: from combisurf.layout.spatial_layout import crossing_mask
        sage: pos = np.array([[0., 0, 0], [2, 0, 0], [0, 2, 0],
        ....:                 [0.5, 0.5, -1], [0.5, 0.5, 1], [3, 3, 0],
        ....:                 [5, 5, 5]]).T
        sage: tri = np.array([[0, 1, 2], [3, 4, 5], [0, 3, 6], [0, 4, 6], [0, 1, 6]])
        sage: crossing_mask(pos, tri, np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2]])).tolist()
        [True, True, False, False, False]
    """
    p = np.asarray(pos, dtype=float).T
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    out = np.zeros(len(pairs), dtype=bool)
    for s in range(0, len(pairs), _CHUNK):
        A = triangles[pairs[s:s + _CHUNK, 0]]
        B = triangles[pairs[s:s + _CHUNK, 1]]
        # Both triangles have three distinct points.
        distinct = ((A[:, 0] != A[:, 1]) & (A[:, 1] != A[:, 2]) & (A[:, 2] != A[:, 0])
                    & (B[:, 0] != B[:, 1]) & (B[:, 1] != B[:, 2]) & (B[:, 2] != B[:, 0]))
        a_in_b = (A[:, :, None] == B[:, None, :]).any(axis=2)
        b_in_a = (B[:, :, None] == A[:, None, :]).any(axis=2)
        shared = a_in_b.sum(axis=1)
        PA = [p[A[:, i]] for i in range(3)]
        PB = [p[B[:, i]] for i in range(3)]

        res = np.zeros(len(A), dtype=bool)
        none = np.flatnonzero(distinct & (shared == 0))
        if len(none):
            hit = np.zeros(len(none), dtype=bool)
            for X, Y in ((PA, PB), (PB, PA)):
                ya, yb, yc = (Y[i][none] for i in range(3))
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    hit |= _segment_crosses(X[i][none], X[j][none], ya, yb, yc)
            res[none] = hit
        one = np.flatnonzero(distinct & (shared == 1))
        if len(one):
            hit = np.zeros(len(one), dtype=bool)
            for X, Y, shared_x in ((PA, PB, a_in_b), (PB, PA, b_in_a)):
                # The two points of X other than the shared one, in order.
                xi = np.argmax(shared_x[one], axis=1)
                u, v = (xi + 1) % 3, (xi + 2) % 3
                rows = np.arange(len(one))
                Xs = np.stack([X[i][one] for i in range(3)], axis=1)
                ya, yb, yc = (Y[i][one] for i in range(3))
                hit |= _segment_crosses(Xs[rows, u], Xs[rows, v], ya, yb, yc)
            res[one] = hit
        out[s:s + _CHUNK] = res
    return out


def self_crossings(mesh, pos, hidden_faces=False):
    r"""
    Return the pairs of triangles of ``mesh`` that cross on the coordinates
    ``pos``.

    The pairs are found among the pairs of triangles whose bounding boxes
    overlap (:func:`candidate_pairs`) and tested by :func:`crossing_mask`,
    which says what crossing means: two triangles sharing two or three
    points never count, and neither do the pairs whose test meets a zero
    volume (coplanar or touching triangles), which coordinates computed in
    floating point meet only by accident. The answer is a diagnostic of the
    coordinates: nothing is refused on it.

    INPUT:

    - ``mesh`` -- a :class:`~combisurf.surface_mesh.SurfaceMesh`

    - ``pos`` -- the coordinates of the points of the mesh, an array-like of
      shape ``(3, n)`` with ``n = mesh.num_points()``, finite

    - ``hidden_faces`` -- ``False`` (default, no face), ``True`` (every
      face) or a list of indices of faces (in ``m.faces()``); the triangles
      of a hidden face are not counted

    OUTPUT: a read-only integer array of shape ``(k, 2)``, the pairs
    ``(s, t)`` with ``s < t`` of indices of triangles (rows of
    ``mesh.triangles()``) that cross, each pair once, the rows sorted

    EXAMPLES:

    The tetrahedron with its corners on a cube and the centres of its faces
    pushed outwards is embedded::

        sage: import numpy as np
        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh
        sage: from combisurf.layout.spatial_layout import self_crossings
        sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
        sage: mesh = SurfaceMesh(m)
        sage: corners = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
        sage: def tetra(mesh, push=(1.2, 1.2, 1.2, 1.2)):
        ....:     pos = np.zeros((3, mesh.num_points()))
        ....:     for v, c in enumerate(corners):
        ....:         pos[:, v] = c
        ....:     for f in range(4):
        ....:         ts = mesh.triangles()[mesh.triangle_faces() == f]
        ....:         pos[:, mesh.face_centre(f)] = pos[:, sorted(set(ts[:, 1].tolist()))].mean(axis=1) * push[f]
        ....:     return pos
        sage: self_crossings(mesh, tetra(mesh))
        array([], shape=(0, 2), dtype=int64)

    With the centre of the face 0 pushed through the opposite corner, its
    triangles pierce the other faces; hidden, they are not counted::

        sage: pos = tetra(mesh, push=(-5, 1.2, 1.2, 1.2))
        sage: X = self_crossings(mesh, pos)
        sage: len(X)
        6
        sage: faces = mesh.triangle_faces()
        sage: all(0 in faces[pair].tolist() for pair in X)
        True
        sage: self_crossings(mesh, pos, hidden_faces=[0])
        array([], shape=(0, 2), dtype=int64)

    TESTS:

    The centre of the face 0 moved out of the tetrahedron, past the face 2:
    the triangle 0 of the face 0 and the triangle 7 of the face 2, which share
    the point 1, fold through each other, whereas the triangles 0 and 4,
    which share the point 0, do not cross::

        sage: from combisurf.layout.spatial_layout import crossing_mask
        sage: pos = tetra(mesh)
        sage: pos[:, mesh.face_centre(0)] = (-2, -1, 0)
        sage: self_crossings(mesh, pos).tolist()
        [[0, 7], [0, 8]]
        sage: mesh.triangles()[[0, 7, 8, 4]].tolist()
        [[4, 0, 1], [6, 1, 3], [6, 3, 2], [5, 0, 3]]
        sage: crossing_mask(pos, mesh.triangles(), [[0, 7], [0, 4]]).tolist()
        [True, False]

    Every face hidden::

        sage: self_crossings(mesh, tetra(mesh, push=(-5, 1.2, 1.2, 1.2)), hidden_faces=True)
        array([], shape=(0, 2), dtype=int64)

    A face that meets itself: the triangles 1 and 7 of its fan are the same
    triangle met twice, they share three points and are not counted::

        sage: m2 = OrientedMap(fp="(0,1,~0,~1,2,3,~2,~3)")
        sage: mesh2 = SurfaceMesh(m2)
        sage: mesh2.triangles()[[1, 7]].tolist()
        [[9, 1, 2], [9, 2, 1]]
        sage: pos2 = np.array([[np.cos(i), np.sin(2 * i), np.cos(3 * i)]
        ....:                  for i in range(mesh2.num_points())]).T
        sage: crossing_mask(pos2, mesh2.triangles(), [[1, 7]]).tolist()
        [False]
        sage: X = self_crossings(mesh2, pos2)
        sage: X[(X == 1).any(axis=1) | (X == 7).any(axis=1)].tolist()
        [[1, 3], [1, 5], [1, 9], [1, 11], [1, 15], [1, 17], [1, 21], [1, 23],
         [3, 7], [5, 7], [7, 9], [7, 11], [7, 15], [7, 17], [7, 21], [7, 23]]

    The errors::

        sage: pos = tetra(mesh)
        sage: self_crossings(mesh, pos[:, :7])
        Traceback (most recent call last):
        ...
        ValueError: pos must have shape (3, 8), got (3, 7)
        sage: bad = pos.copy(); bad[1, 2] = float('nan')
        sage: self_crossings(mesh, bad)
        Traceback (most recent call last):
        ...
        ValueError: pos must have finite coordinates
        sage: self_crossings(mesh, pos, hidden_faces=None)
        Traceback (most recent call last):
        ...
        ValueError: hidden_faces must be True, False or a list of face indices, got None
        sage: self_crossings(mesh, pos, hidden_faces=[4])
        Traceback (most recent call last):
        ...
        ValueError: hidden_faces: the face 4 is not between 0 and 3
    """
    n = mesh.num_points()
    pos = np.array(pos, dtype=float)
    if pos.shape != (3, n):
        raise ValueError("pos must have shape (3, %d), got %s" % (n, pos.shape))
    if not np.isfinite(pos).all():
        raise ValueError("pos must have finite coordinates")
    if hidden_faces is None:
        raise ValueError("hidden_faces must be True, False or a list of face "
                         "indices, got None")
    hidden = np.zeros(len(mesh.face_degrees()), dtype=bool)
    hidden[resolve_hidden_faces(mesh, hidden_faces)] = True
    ids = np.flatnonzero(~hidden[mesh.triangle_faces()])
    triangles = mesh.triangles()[ids]
    corners = pos.T[triangles]
    pairs = candidate_pairs(corners.min(axis=1), corners.max(axis=1))
    pairs = pairs[crossing_mask(pos, triangles, pairs)]
    # ``ids`` is increasing: the pairs stay ordered and sorted.
    return _frozen_pairs(ids[pairs])


IMPLEMENTATIONS = ("numpy", "sage", "networkx")

# The keywords of the own layout and their defaults.
NUMPY_OPTIONS = {
    "repulsion": "dense",
    "repulsion_radius": 3.0,
    "face_lengths": True,
    "spoke_strength": 1.0,
    "hinges": True,
    "hinge_strength": 0.1,
    "bending": 1.0,
    "scaffold": 0,
    "scaffold_iterations": 20,
}

# The degree above which the entry point leaves the centre of a face out of
# the layout (``max_face_degree``). The centre of a face of degree d holds d
# spokes, which pull the whole boundary of the face towards one point and
# can fold the layout around it; left out, the boundary is held by its
# segments only. Every centre is placed afterwards, at the mean of its
# boundary; a centre left out takes no part in the forces.
#
# The table below shows no degree from which leaving the centre out always
# lowers the crossings, but for the two rows of the largest degrees: the rule
# of the script gives a value (its last line) that rests on these two maps
# alone. The value is therefore set by the picture: the fan of triangles of
# a face of hundreds of sides covers the picture, and such a face is hidden
# by default.
#
# Printed by ``extra/max_face_degree.py``, the crossing pairs among the
# triangles of the other faces, the centre of the largest face in the layout
# or out of it, seeds 0, 1 and 2, subdivide=True:
#
#   map                   degree  next  points  in(0,1,2)       out(0,1,2)     in    out
#   sample-M3-E4000+50    50      13    1927    328,235,329     387,262,329    892   978
#   sample-M1-E4000+50    51      29    3290    1131,1080,1036  1052,986,1205  3247  3243
#   sample-M1-E4000+100   100     29    3283    1099,914,828    751,1061,941   2841  2753
#   sample-M3-E4000+100   101     13    1902    333,268,307     270,333,232    908   835
#   sample-M3-E4000+200   200     13    1855    442,310,233     345,466,150    985   961
#   sample-M1-E4000+200   209     29    3248    831,916,1149    638,795,762    2896  2195
#   sample-M3-E4000+400   400     11    1760    322,309,353     281,247,270    984   798
#   sample-M1-E4000+400   408     29    3149    738,1000,915    663,675,698    2653  2036
#   sample-M3-E4000+800   800     11    1569    163,152,108     121,139,67     423   327
#   sample-M1-E4000+800   810     29    2766    728,610,464     401,341,362    1802  1104
#   sample-M1-E4000+1600  1600    29    1793    130,223,192     61,67,108      545   236
#   sample-M3-E4000+1600  1601    8     1165    12,27,2         0,16,25        41    41
#   map1670               1938    30    2188    106,69,96       47,132,33      271   212
#   map2525               2625    102   3347    317,250,299     139,146,148    866   433
#   max_face_degree: 1937
MAX_FACE_DEGREE = 200

# Entries of a block of the dense repulsion (rows times points), to bound its
# temporary arrays (a few arrays of that size, of 8 bytes per entry).
_BLOCK_ENTRIES = 1 << 20

# Floor of a squared distance, relative to k^2, in the repulsion: it caps the
# force between two very close points (as SageMath's layout caps the squared
# distance) and keeps coinciding points finite.
_FLOOR = 1e-4


def _check_number(name, x, positive=False):
    if not isinstance(x, numbers.Real) or isinstance(x, bool):
        raise TypeError("%s must be a real number, got %r" % (name, x))
    x = float(x)
    if not np.isfinite(x) or x < 0 or (positive and x == 0):
        raise ValueError("%s must be a %s finite number, got %r"
                         % (name, "positive" if positive else "non-negative", x))
    return x


def _check_options(implementation, options):
    unknown = sorted(set(options) - set(NUMPY_OPTIONS))
    if unknown:
        raise TypeError("spatial_layout() got an unexpected keyword argument %r"
                        % unknown[0])
    if options and implementation != "numpy":
        raise ValueError("%s: the keywords of implementation='numpy' do not "
                         "apply to %r" % (", ".join(sorted(options)), implementation))
    opts = dict(NUMPY_OPTIONS)
    opts.update(options)
    if opts["repulsion"] not in ("dense", "truncated"):
        raise ValueError("repulsion must be 'dense' or 'truncated', got %r"
                         % (opts["repulsion"],))
    for name in ("face_lengths", "hinges"):
        if not isinstance(opts[name], (bool, np.bool_)):
            raise TypeError("%s must be True or False, got %r" % (name, opts[name]))
        opts[name] = bool(opts[name])
    opts["repulsion_radius"] = _check_number("repulsion_radius",
                                             opts["repulsion_radius"], positive=True)
    for name in ("spoke_strength", "hinge_strength", "bending"):
        opts[name] = _check_number(name, opts[name])
    for name in ("scaffold", "scaffold_iterations"):
        opts[name] = _check_count(name, opts[name])
    return opts


def _check_count(name, x):
    if not isinstance(x, numbers.Integral):
        raise TypeError("%s must be an integer, got %s" % (name, x))
    x = operator.index(x)
    if x < 0:
        raise ValueError("%s must be non-negative, got %d" % (name, x))
    return x


def _fan_sizes(mesh):
    # The number of triangles of the fan of each face: the number of pieces
    # of its boundary walk.
    return np.bincount(mesh.triangle_faces(), minlength=len(mesh.face_degrees()))


def _circumradius(d, k):
    # Of the regular d-gon of side k; k for a face of fewer than three sides.
    d = np.asarray(d, dtype=float)
    out = np.full(d.shape, float(k))
    big = d >= 3
    out[big] = k / (2 * np.sin(np.pi / d[big]))
    return out


def _apothem(d, k):
    # Of the regular d-gon of side k; 0 for a face of fewer than three sides,
    # which is flat.
    d = np.asarray(d, dtype=float)
    out = np.zeros(d.shape)
    big = d >= 3
    out[big] = k / (2 * np.tan(np.pi / d[big]))
    return out


def layout_springs(mesh, k, max_face_degree=None, face_lengths=False,
                   spoke_strength=1.0, hinges=False, hinge_strength=0.1):
    r"""
    Return the springs of the own layout of ``mesh``.

    The springs are the layout edges of the mesh
    (:meth:`~combisurf.surface_mesh.SurfaceMesh.layout_edges`), at rest
    length ``k``, and the spokes (from the centre of a face) of strength
    ``spoke_strength``. With ``face_lengths``, a spoke of a face whose fan has
    ``d`` triangles rests at the circumradius ``k / (2 sin(pi/d))`` of the
    regular ``d``-gon of side ``k`` (``k`` for ``d < 3``), so that the face
    opens as a flat regular polygon.

    With ``hinges``, each pair of triangles sharing a side adds a spring of
    strength ``hinge_strength`` between their opposite corners, at the
    distance of two regular triangles unfolded along that side: across a
    segment (two fans), the two centres, at the sum ``k / (2 tan(pi/d))``
    of the apothems of the two faces (0 for ``d < 3``); across a spoke (two
    triangles of one fan), two points of the boundary walk, at the chord
    ``2 k cos(pi/d)`` of the regular ``d``-gon over two sides. The pairs
    whose opposite corners coincide, those with a triangle with a repeated
    point, those touching a centre left out, and those across a segment
    that is a side of more than two triangles (parallel segments of a map
    that is not subdivided, where the side does not tell which triangles
    face each other) are skipped.

    INPUT:

    - ``mesh`` -- a :class:`~combisurf.surface_mesh.SurfaceMesh`

    - ``k`` -- a positive float, the natural length

    - ``max_face_degree``, ``face_lengths``, ``spoke_strength``, ``hinges``,
      ``hinge_strength`` -- as in :func:`spatial_layout`, except that the
      face terms are off by default

    OUTPUT: a tuple ``(ends, rest, strength)``: an integer array of shape
    ``(s, 2)`` of points of the mesh, and two float arrays of length ``s``

    EXAMPLES:

    On the tetrahedron, the six segments, the twelve spokes and, with the
    hinges, six springs across the segments and twelve across the spokes::

        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh
        sage: from combisurf.layout.spatial_layout import layout_springs
        sage: mesh = SurfaceMesh(OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)"))
        sage: ends, rest, strength = layout_springs(mesh, 1.0)
        sage: len(ends), sorted(set(rest.tolist()))
        (18, [1.0])
        sage: ends, rest, strength = layout_springs(mesh, 1.0, face_lengths=True, hinges=True)
        sage: len(ends)
        36
        sage: sorted(set(rest.round(6).tolist()))
        [0.57735, 1.0]
    """
    n = mesh.num_points()
    dims = mesh.point_dimensions()
    cells = mesh.point_cells()
    fan = _fan_sizes(mesh)
    edges = np.asarray(mesh.layout_edges(max_face_degree), dtype=np.int64).reshape(-1, 2)
    centre = np.where(dims[edges[:, 1]] == 2, edges[:, 1],
                      np.where(dims[edges[:, 0]] == 2, edges[:, 0], -1))
    spoke = centre >= 0
    rest = np.full(len(edges), float(k))
    if face_lengths:
        rest[spoke] = _circumradius(fan[cells[centre[spoke]]], k)
    strength = np.ones(len(edges))
    strength[spoke] = spoke_strength
    ends, rests, strengths = [edges], [rest], [strength]

    if hinges:
        tri = mesh.triangles()
        tface = mesh.triangle_faces()
        degrees = mesh.face_degrees()
        laid = np.ones(len(degrees), dtype=bool)
        if max_face_degree is not None:
            laid = np.array(degrees) <= max_face_degree
        proper = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])

        # Across a spoke: the triangle t = [c, a, b] and the next one of its
        # fan, [c, b, e], cyclically; the triangles of a fan are consecutive.
        first = np.searchsorted(tface, tface)
        nxt = np.arange(len(tri)) + 1
        last = nxt == first + fan[tface]
        nxt[last] = first[last]
        a, e = tri[:, 1], tri[nxt, 2]
        ok = laid[tface] & proper & proper[nxt] & (a != e)
        ends.append(np.stack([a[ok], e[ok]], axis=1))
        d = fan[tface[ok]].astype(float)
        rests.append(2 * k * np.cos(np.pi / d))
        strengths.append(np.full(len(d), hinge_strength))

        # Across a segment: the two triangles over it, one in each direction.
        ids = np.flatnonzero(proper)
        lo = np.minimum(tri[ids, 1], tri[ids, 2])
        hi = np.maximum(tri[ids, 1], tri[ids, 2])
        order = np.lexsort((ids, lo * n + hi))
        ids, key = ids[order], (lo * n + hi)[order]
        _, start, count = np.unique(key, return_index=True, return_counts=True)
        start = start[count == 2]
        s, t = ids[start], ids[start + 1]
        c1, c2 = tri[s, 0], tri[t, 0]
        f1, f2 = tface[s], tface[t]
        ok = (c1 != c2) & laid[f1] & laid[f2]
        ends.append(np.stack([c1[ok], c2[ok]], axis=1))
        rests.append(_apothem(fan[f1[ok]], k) + _apothem(fan[f2[ok]], k))
        strengths.append(np.full(int(ok.sum()), hinge_strength))

    return (np.concatenate(ends).astype(np.int64).reshape(-1, 2),
            np.concatenate(rests), np.concatenate(strengths))


def layout_scaffold(mesh, k, max_face_degree=None, face_lengths=False, spoke_strength=1.0):
    r"""
    Return the scaffold of the layout of ``mesh``: its points laid out, the
    sides of its triangles and these triangles.

    The scaffold is a triangulated surface that may be cut finer than the
    mesh (:func:`cut_scaffold`). Its points are the points of the mesh laid
    out: all of them but the centres of the faces of degree above
    ``max_face_degree``, numbered in the order of the mesh. Its sides belong
    to the surface, not to pairs of points: one per segment of the mesh (a
    row of :meth:`~combisurf.surface_mesh.SurfaceMesh.segments`), at rest
    length ``k`` and strength 1, and one per triangle of a face laid out,
    its spoke ``centre - start``, at the rest length and strength of the
    spokes in :func:`layout_springs`. Two segments joining the same two
    points, or the two spokes of a face to the same point, are then
    distinct sides, and every side is a side of at most two triangles. The
    triangles are those of the faces laid out, with the side ``j`` joining
    the corners ``j`` and ``j + 1`` (modulo 3): for a triangle ``[centre,
    start, end]``, its spoke, the segment it lies over
    (:meth:`~combisurf.surface_mesh.SurfaceMesh.triangle_segments`) and the
    spoke of the next triangle of its fan.

    INPUT:

    - ``mesh`` -- a :class:`~combisurf.surface_mesh.SurfaceMesh`

    - ``k`` -- a positive float, the natural length

    - ``max_face_degree``, ``face_lengths``, ``spoke_strength`` -- as in
      :func:`layout_springs`

    OUTPUT: a dictionary of arrays:

    - ``"num_points"`` -- the number of points

    - ``"mesh_points"`` -- the points of the mesh, an integer array: the
      point ``i`` of the scaffold is the point ``mesh_points[i]`` of the
      mesh, and the points after them are not points of the mesh

    - ``"sides"`` -- an integer array of shape ``(s, 2)``, the two ends of
      each side

    - ``"side_rest"``, ``"side_strength"`` -- two float arrays of length
      ``s``, the rest length and the strength of each side

    - ``"triangles"`` -- an integer array of shape ``(t, 3)``, the three
      corners of each triangle, in the direction of the surface

    - ``"triangle_sides"`` -- an integer array of shape ``(t, 3)``, the side
      joining the corners ``j`` and ``j + 1`` of each triangle

    - ``"triangle_reversed"`` -- a boolean array of shape ``(t, 3)``,
      whether the side ``j`` runs from the corner ``j + 1`` to the corner
      ``j``, its ends taken in the order of ``"sides"``; the two triangles
      of a side run it in opposite directions

    - ``"triangle_origins"`` -- an integer array of length ``t``, the
      triangle of the mesh (row of
      :meth:`~combisurf.surface_mesh.SurfaceMesh.triangles`) each triangle
      lies in

    EXAMPLES:

    The tetrahedron has 8 points, 18 sides and 12 triangles, and the map of
    genus 2 with one vertex and one face, not subdivided, 2 points, 12
    sides and 8 triangles; in both the points minus the sides plus the
    triangles are the Euler characteristic, and every side is a side of two
    triangles::

        sage: from collections import Counter
        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh
        sage: from combisurf.layout.spatial_layout import layout_scaffold
        sage: tetrahedron = SurfaceMesh(OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)"))
        sage: genus2 = SurfaceMesh(OrientedMap(fp="(0,1,~0,~1,2,3,~2,~3)"), subdivide=False)
        sage: def counts(S):
        ....:     p, s, t = S["num_points"], len(S["sides"]), len(S["triangles"])
        ....:     twice = set(Counter(S["triangle_sides"].ravel().tolist()).values())
        ....:     return p, s, t, p - s + t, twice
        sage: counts(layout_scaffold(tetrahedron, 1.0))
        (8, 18, 12, 2, {2})
        sage: counts(layout_scaffold(genus2, 1.0))
        (2, 12, 8, -2, {2})

    The sides of a triangle join its corners::

        sage: S = layout_scaffold(genus2, 1.0, face_lengths=True)
        sage: S["triangles"][0].tolist(), S["sides"][S["triangle_sides"][0]].tolist()
        ([1, 0, 0], [[1, 0], [0, 0], [1, 0]])
        sage: S["triangle_reversed"][0].tolist()
        [False, False, True]
        sage: S["side_rest"][S["triangle_sides"][0]].round(6).tolist()
        [1.306563, 1.0, 1.306563]

    The centre of a face of degree above ``max_face_degree`` is not a
    point, and the triangles of its face are not triangles::

        sage: m = OrientedMap(fp="(0,1,2)(~0,3,4,5)(~1,~4)(~2,~5,~3)")
        sage: mesh = SurfaceMesh(m)
        sage: S = layout_scaffold(mesh, 1.0, max_face_degree=3)
        sage: mesh.face_centre(1) in S["mesh_points"].tolist()
        False
        sage: sorted(set(mesh.triangle_faces()[S["triangle_origins"]].tolist()))
        [0, 2, 3]
    """
    n = mesh.num_points()
    tri = mesh.triangles()
    tface = mesh.triangle_faces()
    fan = _fan_sizes(mesh)
    degrees = np.array(mesh.face_degrees())
    laid_faces = np.ones(len(degrees), dtype=bool)
    if max_face_degree is not None:
        laid_faces = degrees <= max_face_degree
    laid_points = np.ones(n, dtype=bool)
    laid_points[n - len(degrees):][~laid_faces] = False
    mesh_points = np.flatnonzero(laid_points)
    local = np.full(n, -1, dtype=np.int64)
    local[mesh_points] = np.arange(len(mesh_points))

    segments = mesh.segments()
    ns = len(segments)
    ids = np.flatnonzero(laid_faces[tface])
    t = len(ids)
    # The spoke of the triangle ids[i] is the side ns + i; the next triangle
    # of a fan, cyclically, is the next row of the mesh but at the end of
    # the fan, as the triangles of a fan are consecutive.
    first = np.searchsorted(tface, tface)
    nxt = np.arange(len(tri)) + 1
    last = nxt == first + fan[tface]
    nxt[last] = first[last]
    spoke = np.full(len(tri), -1, dtype=np.int64)
    spoke[ids] = ns + np.arange(t)

    sides = np.concatenate([segments, tri[ids][:, :2]])
    rest = np.full(ns + t, float(k))
    if face_lengths:
        rest[ns:] = _circumradius(fan[tface[ids]], k)
    strength = np.ones(ns + t)
    strength[ns:] = spoke_strength

    seg = mesh.triangle_segments()[ids]
    tsides = np.stack([spoke[ids], seg, spoke[nxt[ids]]], axis=1)
    # The two triangles over a segment run it in opposite directions: the
    # one whose start is not the first end of the segment runs it backwards,
    # and for a loop, whose ends are one point, the second of its two
    # triangles.
    loop = segments[seg, 0] == segments[seg, 1]
    order = np.argsort(seg, kind="stable")
    rank = np.zeros(t, dtype=bool)
    rank[order[1:]] = seg[order[1:]] == seg[order[:-1]]
    rev_seg = np.where(loop, rank, tri[ids, 1] != segments[seg, 0])
    reversed_ = np.stack([np.zeros(t, dtype=bool), rev_seg, np.ones(t, dtype=bool)], axis=1)

    return {"num_points": len(mesh_points),
            "mesh_points": mesh_points,
            "sides": local[sides].reshape(-1, 2),
            "side_rest": rest,
            "side_strength": strength,
            "triangles": local[tri[ids]].reshape(-1, 3),
            "triangle_sides": tsides.reshape(-1, 3),
            "triangle_reversed": reversed_.reshape(-1, 3),
            "triangle_origins": ids}


def _flat_corners(L0, L1, L2):
    # The corners of a flat triangle in the plane with the sides L0 (corners
    # 0 and 1), L1 (1 and 2) and L2 (2 and 0), the corner 2 above the first
    # side; a triangle whose lengths violate the triangle inequality is
    # flattened onto the line of its first side.
    x = (L0 * L0 + L2 * L2 - L1 * L1) / (2 * L0)
    y = np.sqrt(np.maximum(L2 * L2 - x * x, 0))
    return [np.array([0.0, 0.0]), np.array([L0, 0.0]), np.array([x, y])]


def cut_scaffold(scaffold, marked):
    r"""
    Return the scaffold ``scaffold`` cut by the sides ``marked``.

    Each marked side gets a new point and is replaced by its two halves, at
    half its rest length and of the same strength. Each triangle is then
    cut by its marked sides, so that two triangles sharing a side still
    share its halves:

    - one: in two, by the side from the new point to the opposite corner;

    - two: in three, by the side joining the two new points and the shorter
      (in rest length) of the two sides from a new point to the opposite
      corner of the quadrilateral left;

    - three: in four, by the three sides joining the new points.

    A new side inside a triangle has strength 1 and rests at its length in
    the flat triangle whose sides have the rest lengths of the triangle cut.
    Each new triangle keeps the triangle of the mesh of the triangle it
    comes from. The points of the scaffold keep their numbers, the new ones
    come after them in the order of the marked sides.

    INPUT:

    - ``scaffold`` -- a scaffold, as returned by :func:`layout_scaffold` or
      by this function

    - ``marked`` -- a boolean array over the sides, or a list of indices of
      sides

    OUTPUT: a tuple ``(cut, ends)``: the new scaffold, and an integer array
    of shape ``(m, 2)``, the two ends of the side cut by each new point

    EXAMPLES:

    Cutting every side of the scaffold of the tetrahedron gives 26 points,
    72 sides and 48 triangles, and every side of that of the map of genus 2
    with one vertex and one face, not subdivided, 14 points, 48 sides and 32
    triangles; cutting one side adds a point, three sides and two
    triangles. The Euler characteristic does not change, and every side
    stays a side of two triangles::

        sage: from collections import Counter
        sage: import numpy as np
        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh
        sage: from combisurf.layout.spatial_layout import layout_scaffold, cut_scaffold
        sage: tetrahedron = SurfaceMesh(OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)"))
        sage: genus2 = SurfaceMesh(OrientedMap(fp="(0,1,~0,~1,2,3,~2,~3)"), subdivide=False)
        sage: def counts(S):
        ....:     p, s, t = S["num_points"], len(S["sides"]), len(S["triangles"])
        ....:     twice = set(Counter(S["triangle_sides"].ravel().tolist()).values())
        ....:     return p, s, t, p - s + t, twice
        sage: for mesh in (tetrahedron, genus2):
        ....:     S = layout_scaffold(mesh, 1.0, face_lengths=True)
        ....:     every = np.ones(len(S["sides"]), dtype=bool)
        ....:     S1, _ = cut_scaffold(S, [0])
        ....:     S2, _ = cut_scaffold(S, every)
        ....:     S3, _ = cut_scaffold(S2, np.ones(len(S2["sides"]), dtype=bool))
        ....:     print(counts(S), counts(S1), counts(S2), counts(S3))
        (8, 18, 12, 2, {2}) (9, 21, 14, 2, {2}) (26, 72, 48, 2, {2}) (98, 288, 192, 2, {2})
        (2, 12, 8, -2, {2}) (3, 15, 10, -2, {2}) (14, 48, 32, -2, {2}) (62, 192, 128, -2, {2})

    The spoke 6 of the triangle ``[4, 0, 1]`` cut: its halves, at half its
    rest length, follow the 17 sides kept, and the new point 8 joins the
    corner 1 of that triangle, and the corner 2 of the triangle ``[4, 2,
    0]`` on the other side of the spoke, by two new sides, at the length of
    a median of the flat triangles::

        sage: S = layout_scaffold(tetrahedron, 1.0, face_lengths=True)
        sage: S["sides"][6].tolist(), round(float(S["side_rest"][6]), 6)
        ([4, 0], 0.57735)
        sage: S1, ends = cut_scaffold(S, [6])
        sage: ends.tolist()
        [[4, 0]]
        sage: S1["sides"][17:].tolist()
        [[4, 8], [8, 0], [8, 1], [8, 2]]
        sage: S1["side_rest"][17:].round(6).tolist()
        [0.288675, 0.288675, 0.763763, 0.763763]
        sage: [T.tolist() for T in S1["triangles"][-4:]]
        [[4, 8, 1], [8, 0, 1], [0, 8, 2], [8, 4, 2]]

    The new triangles keep the triangle of the mesh they lie in::

        sage: S["triangle_origins"].tolist()
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        sage: S1["triangle_origins"].tolist()
        [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 0, 2, 2]

    TESTS:

    An empty list marks no side; an array of another type is refused::

        sage: S0, ends = cut_scaffold(S, [])
        sage: len(S0["sides"]) == len(S["sides"]), ends.shape
        (True, (0, 2))
        sage: cut_scaffold(S, [0.5])
        Traceback (most recent call last):
        ...
        TypeError: marked must be a boolean array or an array of side indices, got dtype float64
    """
    sides = scaffold["sides"]
    rest = scaffold["side_rest"]
    strength = scaffold["side_strength"]
    tri = scaffold["triangles"]
    tsides = scaffold["triangle_sides"]
    trev = scaffold["triangle_reversed"]
    origins = scaffold["triangle_origins"]
    ns = len(sides)
    npts = scaffold["num_points"]

    marked = np.asarray(marked)
    if marked.dtype == bool:
        if marked.shape != (ns,):
            raise ValueError("marked must have length %d, got %s" % (ns, marked.shape))
        idx = np.flatnonzero(marked)
    else:
        # An empty list becomes a float array: no side marked.
        if marked.size and not np.issubdtype(marked.dtype, np.integer):
            raise TypeError("marked must be a boolean array or an array of side "
                            "indices, got dtype %s" % marked.dtype)
        idx = np.unique(marked.astype(np.int64).ravel())
        if len(idx) and not (0 <= idx[0] and idx[-1] < ns):
            raise ValueError("marked: the sides are between 0 and %d" % (ns - 1))
    m = len(idx)

    keep = np.ones(ns, dtype=bool)
    keep[idx] = False
    base = int(keep.sum())
    remap = np.full(ns, -1, dtype=np.int64)
    remap[keep] = np.arange(base)
    newpt = np.full(ns, -1, dtype=np.int64)
    newpt[idx] = npts + np.arange(m)
    # The half of the side s from its first end is base + 2 i, the one to
    # its second end base + 2 i + 1, for the i-th marked side s.
    first = np.full(ns, -1, dtype=np.int64)
    first[idx] = base + 2 * np.arange(m)
    halves = np.empty((2 * m, 2), dtype=np.int64)
    halves[0::2, 0] = sides[idx, 0]
    halves[0::2, 1] = newpt[idx]
    halves[1::2, 0] = newpt[idx]
    halves[1::2, 1] = sides[idx, 1]

    new_sides = [sides[keep], halves]
    new_rest = [rest[keep], np.repeat(rest[idx] / 2, 2)]
    new_strength = [strength[keep], np.repeat(strength[idx], 2)]

    hit = (~keep)[tsides]
    plain = np.flatnonzero(~hit.any(axis=1))
    out_tri = [tri[plain]]
    out_sides = [remap[tsides[plain]]]
    out_rev = [trev[plain]]
    out_origins = [origins[plain]]

    inner_ends, inner_rest = [], []
    ntri, nsides, nrev, norigins = [], [], [], []

    def inner(a, b, length):
        # A new side from a to b; the triangle that creates it runs it
        # forwards, the other one backwards.
        inner_ends.append((a, b))
        inner_rest.append(length)
        return base + 2 * m + len(inner_ends) - 1

    for t in np.flatnonzero(hit.any(axis=1)).tolist():
        P = tri[t].tolist()
        S = tsides[t].tolist()
        R = trev[t].tolist()
        X = _flat_corners(*(float(rest[s]) for s in S))
        M = [newpt[s] for s in S]
        XM = [(X[j] + X[(j + 1) % 3]) / 2 for j in range(3)]

        def start(j):
            # The half of the side j at the corner j, with its direction.
            h = first[S[j]] + (1 if R[j] else 0)
            return h, R[j]

        def end(j):
            # The half of the side j at the corner j + 1.
            h = first[S[j]] + (0 if R[j] else 1)
            return h, R[j]

        def whole(j):
            return remap[S[j]], R[j]

        def add(corners, three, origin=origins[t]):
            ntri.append(corners)
            nsides.append([s for s, _ in three])
            nrev.append([r for _, r in three])
            norigins.append(origin)

        cut = [j for j in range(3) if hit[t, j]]
        if len(cut) == 1:
            a = cut[0]
            b, c = (a + 1) % 3, (a + 2) % 3
            D = inner(M[a], P[c], float(np.hypot(*(XM[a] - X[c]))))
            add([P[a], M[a], P[c]], [start(a), (D, False), whole(c)])
            add([M[a], P[b], P[c]], [end(a), whole(b), (D, True)])
        elif len(cut) == 2:
            u = next(j for j in range(3) if not hit[t, j])
            a, b = (u + 1) % 3, (u + 2) % 3
            E = inner(M[a], M[b], float(np.hypot(*(XM[a] - XM[b]))))
            add([M[a], P[b], M[b]], [end(a), start(b), (E, True)])
            la = float(np.hypot(*(XM[a] - X[u])))
            lb = float(np.hypot(*(XM[b] - X[a])))
            if la <= lb:
                D = inner(M[a], P[u], la)
                add([P[a], M[a], P[u]], [start(a), (D, False), whole(u)])
                add([M[a], M[b], P[u]], [(E, False), end(b), (D, True)])
            else:
                D = inner(M[b], P[a], lb)
                add([P[a], M[a], M[b]], [start(a), (E, False), (D, False)])
                add([P[a], M[b], P[u]], [(D, True), end(b), whole(u)])
        else:
            I01 = inner(M[0], M[1], float(np.hypot(*(XM[0] - XM[1]))))
            I12 = inner(M[1], M[2], float(np.hypot(*(XM[1] - XM[2]))))
            I20 = inner(M[2], M[0], float(np.hypot(*(XM[2] - XM[0]))))
            add([P[0], M[0], M[2]], [start(0), (I20, True), end(2)])
            add([M[0], P[1], M[1]], [end(0), start(1), (I01, True)])
            add([M[2], M[1], P[2]], [(I12, True), end(1), start(2)])
            add([M[0], M[1], M[2]], [(I01, False), (I12, False), (I20, False)])

    new_sides.append(np.array(inner_ends, dtype=np.int64).reshape(-1, 2))
    new_rest.append(np.array(inner_rest, dtype=float))
    new_strength.append(np.ones(len(inner_ends)))
    out_tri.append(np.array(ntri, dtype=np.int64).reshape(-1, 3))
    out_sides.append(np.array(nsides, dtype=np.int64).reshape(-1, 3))
    out_rev.append(np.array(nrev, dtype=bool).reshape(-1, 3))
    out_origins.append(np.array(norigins, dtype=np.int64))

    cut = {"num_points": npts + m,
           "mesh_points": scaffold["mesh_points"],
           "sides": np.concatenate(new_sides),
           "side_rest": np.concatenate(new_rest),
           "side_strength": np.concatenate(new_strength),
           "triangles": np.concatenate(out_tri),
           "triangle_sides": np.concatenate(out_sides),
           "triangle_reversed": np.concatenate(out_rev),
           "triangle_origins": np.concatenate(out_origins)}
    return cut, sides[idx].reshape(-1, 2)


def scaffold_springs(scaffold, hinges=False, hinge_strength=0.1):
    r"""
    Return the springs of the layout of the scaffold ``scaffold``.

    The springs are its sides and, with ``hinges``, for each side of two
    triangles, a spring of strength ``hinge_strength`` between the two
    opposite corners, at their distance when the two triangles are
    unfolded flat along the side, with the rest lengths of their sides; a
    pair whose opposite corners are one point is skipped. Springs joining
    the same two points are merged into one, the first one kept (the sides
    come before the hinges), and a spring whose ends are one point is
    dropped.

    On an uncut scaffold built with ``face_lengths``, the unfolded lengths
    are those of :func:`layout_springs` across the sides of a face of at
    least three sides: the sum of the apothems across a segment, the chord
    ``2 k cos(pi/d)`` across a spoke. They differ on a face of fewer than
    three sides, whose triangles here have three sides of length ``k``, and
    without ``face_lengths``, where every triangle here has three sides of
    length ``k``; unlike :func:`layout_springs`, the hinges here also join
    the triangles with a repeated point and those over parallel segments,
    since a side tells which two triangles it belongs to.

    INPUT:

    - ``scaffold`` -- a scaffold (:func:`layout_scaffold`,
      :func:`cut_scaffold`)

    - ``hinges`` -- boolean (default ``False``)

    - ``hinge_strength`` -- a non-negative float (default ``0.1``)

    OUTPUT: a tuple ``(ends, rest, strength)``: an integer array of shape
    ``(s, 2)`` of points of the scaffold, and two float arrays of length
    ``s``

    EXAMPLES:

    On the tetrahedron with each edge cut in three, the springs of the
    scaffold join the pairs of points of the springs of
    :func:`layout_springs`, at the same rest lengths; the springs there
    that join the same two points (the three hinges across the three
    segments of an edge, the hinges of the two faces of an edge that join
    two points of that edge) are one spring here::

        sage: import numpy as np
        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh
        sage: from combisurf.layout.spatial_layout import (layout_scaffold,
        ....:     scaffold_springs, layout_springs)
        sage: mesh = SurfaceMesh(OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)"),
        ....:                    subdivide=2)
        sage: S = layout_scaffold(mesh, 1.0, face_lengths=True)
        sage: def springs(ends, rest, strength):
        ....:     return sorted(set((min(a, b), max(a, b), round(float(r), 9))
        ....:                       for (a, b), r in zip(ends.tolist(), rest)))
        sage: A = scaffold_springs(S, hinges=True)
        sage: B = layout_springs(mesh, 1.0, face_lengths=True, hinges=True)
        sage: len(A[0]), len(B[0]), springs(*A) == springs(*B)
        (84, 108, True)

    On the theta graph, not subdivided, the three segments join the same
    two points and are one spring; the spokes of a face of two sides are
    one spring each way; the hinges across a segment join the centres of
    two faces, at twice the height of an equilateral triangle::

        sage: theta = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"), subdivide=False)
        sage: S = layout_scaffold(theta, 1.0, face_lengths=True)
        sage: ends, rest, strength = scaffold_springs(S)
        sage: ends.tolist()
        [[0, 1], [2, 0], [2, 1], [3, 1], [3, 0], [4, 0], [4, 1]]
        sage: ends, rest, strength = scaffold_springs(S, hinges=True)
        sage: ends[7:].tolist(), rest[7:].round(6).tolist()
        ([[2, 3], [2, 4], [3, 4]], [1.732051, 1.732051, 1.732051])
    """
    sides = scaffold["sides"]
    rest = scaffold["side_rest"]
    strength = scaffold["side_strength"]
    ends, rests, strengths = [sides], [rest], [strength]
    if hinges:
        tri = scaffold["triangles"]
        tsides = scaffold["triangle_sides"]
        trev = scaffold["triangle_reversed"]
        flat = tsides.ravel()
        order = np.argsort(flat, kind="stable")
        s = flat[order]
        _, start, count = np.unique(s, return_index=True, return_counts=True)
        start = start[count == 2]
        occ = np.stack([order[start], order[start + 1]], axis=1)
        side = s[start]
        L = rest[side]
        tt, jj = occ // 3, occ % 3
        lengths = rest[tsides]
        # The opposite corner of each occurrence, in the plane where the side
        # runs from its first end at 0 to its second end at L, on the side of
        # positive ordinates: its distances to the ends of the side are the
        # rest lengths of the two other sides of its triangle, the side j + 2
        # meeting the corner j and the side j + 1 the corner j + 1.
        to_j = lengths[tt, (jj + 2) % 3]
        to_j1 = lengths[tt, (jj + 1) % 3]
        rv = trev[tt, jj]
        to_a = np.where(rv, to_j1, to_j)
        to_b = np.where(rv, to_j, to_j1)
        x = (L[:, None] ** 2 + to_a ** 2 - to_b ** 2) / (2 * L[:, None])
        y = np.sqrt(np.maximum(to_a ** 2 - x ** 2, 0))
        unfolded = np.hypot(x[:, 0] - x[:, 1], y[:, 0] + y[:, 1])
        opposite = tri[tt, (jj + 2) % 3]
        ok = opposite[:, 0] != opposite[:, 1]
        ends.append(opposite[ok])
        rests.append(unfolded[ok])
        strengths.append(np.full(int(ok.sum()), float(hinge_strength)))

    ends = np.concatenate(ends).astype(np.int64).reshape(-1, 2)
    rest = np.concatenate(rests)
    strength = np.concatenate(strengths)
    proper = np.flatnonzero(ends[:, 0] != ends[:, 1])
    lo = np.minimum(ends[proper, 0], ends[proper, 1])
    hi = np.maximum(ends[proper, 0], ends[proper, 1])
    _, firsts = np.unique(lo * (int(ends.max(initial=0)) + 1) + hi, return_index=True)
    kept = proper[np.sort(firsts)]
    return ends[kept], rest[kept], strength[kept]


def _dense_repulsion(q, k, weights=None):
    # The force k^2/d of every pair, as the weight k^2/d^2 on the difference
    # of its two points, by blocks of rows: the squared distances are
    # |a|^2 + |b|^2 - 2 a.b (a matrix product), and the force on a block is
    # q_block * w.sum(1) - w @ q. The squared distance computed so loses
    # about eps * (|a|^2 + |b|^2) to the cancellation; the points are
    # centred, so |a| is at most the size of the layout, of order sqrt(n) k,
    # and the error stays far below the floor _FLOOR * k^2 for any size a
    # dense layout can afford, while the force of a pair closer than the
    # floor is capped anyway. With weights, the force of a pair is
    # multiplied by the product of the weights of its points.
    n = len(q)
    k2 = k * k
    floor = _FLOOR * k2
    sq = np.einsum("ij,ij->i", q, q)
    out = np.empty_like(q)
    block = max(1, _BLOCK_ENTRIES // max(n, 1))
    for s in range(0, n, block):
        b = q[s:s + block]
        d2 = sq[s:s + block, None] + sq[None, :] - 2 * (b @ q.T)
        np.maximum(d2, floor, out=d2)
        w = k2 / d2
        rows = np.arange(len(b))
        w[rows, s + rows] = 0
        if weights is None:
            out[s:s + block] = b * w.sum(axis=1)[:, None] - w @ q
        else:
            w *= weights[None, :]
            out[s:s + block] = (b * w.sum(axis=1)[:, None] - w @ q) * weights[s:s + block, None]
    return out


def _truncated_repulsion(q, k, radius, weights=None):
    # The force k^2/d times (1 - d^2/R^2)^2 on the pairs within R, as the
    # weight k^2/d^2 (1 - d^2/R^2)^2 on the difference of the two points: the
    # factor and its derivative vanish at R, so a pair entering the radius
    # adds no jump to the force.
    from scipy.spatial import cKDTree

    n = len(q)
    k2 = k * k
    R2 = radius * radius
    pairs = cKDTree(q).query_pairs(radius, output_type="ndarray")
    out = np.zeros_like(q)
    if not len(pairs):
        return out
    i, j = pairs[:, 0], pairs[:, 1]
    delta = q[i] - q[j]
    d2 = np.maximum(np.einsum("ij,ij->i", delta, delta), _FLOOR * k2)
    w = k2 / d2 * (1 - np.minimum(d2 / R2, 1)) ** 2
    if weights is not None:
        w *= weights[i] * weights[j]
    f = delta * w[:, None]
    for c in range(3):
        out[:, c] = (np.bincount(i, f[:, c], minlength=n)
                     - np.bincount(j, f[:, c], minlength=n))
    return out


def _umbrella_operator(edges, n):
    # The umbrella operator of the graph on n points with the rows of edges
    # (pairs of indices in range(n)), as a sparse CSR matrix: row i maps the
    # coordinates of the points to the mean of the neighbours of i minus the
    # point i. A double edge counts once. A point without neighbour has a
    # zero row, its diagonal included, so that a step built on the operator
    # leaves it in place instead of pulling it to the origin.
    from scipy.sparse import csr_matrix, diags

    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    A = csr_matrix((np.ones(2 * len(edges)),
                    (np.concatenate([edges[:, 0], edges[:, 1]]),
                     np.concatenate([edges[:, 1], edges[:, 0]]))), shape=(n, n))
    A.sum_duplicates()
    A.data[:] = 1
    deg = np.asarray(A.sum(axis=1)).ravel()
    mean = csr_matrix(A.multiply(1 / np.maximum(deg, 1)[:, None]))
    return mean - diags(np.where(deg > 0, 1.0, 0.0), format="csr")


def _numpy_layout(p, ends, rest, strength, iterations, k, repulsion, radius,
                  t0=None, weights=None, solve=None):
    # The own spring layout on the points p of shape (n, 3), in place; see
    # spatial_layout for the model. The temperature starts at t0, or by
    # default at a tenth of the extent of p (k if larger); the weights, if
    # given, multiply the repulsion of a pair by the weights of its points.
    # The solver, if given, maps one coordinate (a vector of length n) to
    # its solve by the matrix of the bending step, which replaces each
    # coordinate after the move of every iteration of the second half.
    from scipy.sparse import csr_matrix

    n = len(p)
    m = len(ends)
    i, j = ends[:, 0], ends[:, 1]
    # Incidence of the springs: the force of the spring s acts as +f on i
    # and -f on j, gathered by one sparse product.
    inc = csr_matrix((np.concatenate([np.ones(m), -np.ones(m)]),
                      (np.concatenate([i, j]), np.concatenate([np.arange(m)] * 2))),
                     shape=(n, m))
    if t0 is None:
        extent = float((p.max(axis=0) - p.min(axis=0)).max()) if n else 0.0
        t0 = max(0.1 * extent, k)
    for it in range(iterations):
        q = p - p.mean(axis=0)
        if repulsion == "dense":
            force = _dense_repulsion(q, k, weights)
        else:
            force = _truncated_repulsion(q, k, radius * k, weights)
        if m:
            delta = q[j] - q[i]
            d = np.sqrt(np.einsum("ij,ij->i", delta, delta))
            force += inc @ (delta * (strength * (d / rest - 1))[:, None])
        t = t0 * (1 - it / iterations)
        length = np.sqrt(np.einsum("ij,ij->i", force, force))
        scale = np.minimum(1, t / np.maximum(length, 1e-300))
        p += force * scale[:, None]
        if solve is not None and 2 * it >= iterations:
            p[:] = np.stack([solve(p[:, x]) for x in range(3)], axis=1)
    return p


def degenerate_triangles(mesh):
    r"""
    Return which triangles of ``mesh`` have no shape of their own.

    A triangle is degenerate when it has a repeated point (the fan of a
    loop that is not subdivided), when another triangle has the same three
    points (the two sides of an edge in one face) or when it lies over a
    segment whose two ends are those of another segment (a multiple edge
    that is not subdivided). The layout of the mesh cannot open such a
    triangle: its points are those of another triangle or of a segment.

    OUTPUT: a boolean array of length
    :meth:`~combisurf.surface_mesh.SurfaceMesh.num_triangles`

    EXAMPLES::

        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh
        sage: from combisurf.layout.spatial_layout import degenerate_triangles
        sage: genus2 = OrientedMap(fp="(0,1,~0,~1,2,3,~2,~3)")
        sage: theta = OrientedMap(vp="(0,1,2)(~0,~2,~1)")
        sage: tetrahedron = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
        sage: for m, s in [(genus2, False), (genus2, True), (theta, False),
        ....:              (theta, True), (tetrahedron, True)]:
        ....:     d = degenerate_triangles(SurfaceMesh(m, subdivide=s))
        ....:     print(len(d), int(d.sum()))
        8 8
        24 24
        6 6
        12 0
        12 0
    """
    tri = mesh.triangles()
    out = (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 2] == tri[:, 0])
    _, inverse, count = np.unique(np.sort(tri, axis=1), axis=0, return_inverse=True,
                                  return_counts=True)
    out |= count[inverse.ravel()] > 1
    seg = mesh.segments()
    _, inverse, count = np.unique(np.sort(seg, axis=1), axis=0, return_inverse=True,
                                  return_counts=True)
    out |= (count[inverse.ravel()] > 1)[mesh.triangle_segments()]
    return out


# The temperature at the start of a round of the scaffolding, relative to k:
# a move of half a side of the mesh at most, so that the round refines the
# shape of the layout around the triangles cut and does not redo it.
_ROUND_TEMPERATURE = 0.5

# The size of the random move of a new point of the scaffolding, relative to
# k: far above the floor of the squared distances in the repulsion
# (sqrt(_FLOOR) = 0.01), so that two coinciding new points get a direction
# apart, and far below the rest length of a half side.
_JITTER = 0.05


def _area_weights(scaffold, norm=None):
    # The weight of each point: a third of the rest area of each of its
    # triangles, divided by norm (by default their mean); a point of no
    # triangle (its faces left out of the layout) has weight 1.
    tri = scaffold["triangles"]
    L = scaffold["side_rest"][scaffold["triangle_sides"]]
    # Heron's formula in the form that is stable for thin triangles, on the
    # lengths a >= b >= c.
    a, b, c = np.sort(L, axis=1)[:, ::-1].T
    area = 0.25 * np.sqrt(np.maximum(
        (a + (b + c)) * (c - (a - b)) * (c + (a - b)) * (a + (b - c)), 0))
    w = np.zeros(scaffold["num_points"])
    np.add.at(w, tri.ravel(), np.repeat(area / 3, 3))
    touched = np.zeros(len(w), dtype=bool)
    touched[tri.ravel()] = True
    if norm is None:
        norm = float(w[touched].mean()) if touched.any() else 1.0
    w /= norm
    w[~touched] = 1.0
    return w, norm


def _scaffold_layout(mesh, p, k, rounds, iterations, seed, max_face_degree, opts):
    # The rounds of the scaffolding after the layout of the mesh; p holds the
    # positions of the points laid out, of shape (len(points), 3). Return the
    # new positions of these points.
    #
    # The repulsion of a pair is multiplied by the weights of its points, the
    # rest areas of their triangles: a cut replaces a triangle by smaller
    # ones whose new points would otherwise each repel as much as a point of
    # the mesh, so that a region cut finer would push the rest of the layout
    # away and swell; weighted, the total weight of a region does not depend
    # on how finely it is cut.
    n = mesh.num_points()
    large = resolve_hidden_faces(mesh, None, max_face_degree=max_face_degree)
    S = layout_scaffold(mesh, k, max_face_degree=max_face_degree,
                        face_lengths=opts["face_lengths"],
                        spoke_strength=opts["spoke_strength"])
    points = S["mesh_points"]
    q = np.array(p, dtype=float)
    # The centres left out are in hidden triangles only: any finite
    # coordinates do for the crossing test.
    full = np.zeros((3, n))
    norm = _area_weights(S)[1]
    rng = np.random.default_rng([seed, 1])
    for r in range(rounds):
        full[:, points] = q[:len(points)].T
        bad = np.zeros(mesh.num_triangles(), dtype=bool)
        bad[self_crossings(mesh, full, hidden_faces=large).ravel()] = True
        if r == 0:
            bad |= degenerate_triangles(mesh)
        chosen = bad[S["triangle_origins"]]
        if not chosen.any():
            break
        S, ends = cut_scaffold(S, np.unique(S["triangle_sides"][chosen]))
        # The two triangles of a side cut have the same two ends, so a new
        # point at their middle could coincide with another one (two
        # occurrences of a side), and no force of the model separates two
        # points at the same place: each new point moves by a small random
        # vector.
        mid = q[ends].mean(axis=1) + rng.uniform(-1, 1, (len(ends), 3)) * (_JITTER * k)
        q = np.concatenate([q, mid])
        ends_s, rest, strength = scaffold_springs(S, hinges=opts["hinges"],
                                                  hinge_strength=opts["hinge_strength"])
        weights = _area_weights(S, norm)[0]
        _numpy_layout(q, ends_s, rest, strength, iterations, k, opts["repulsion"],
                      opts["repulsion_radius"], t0=_ROUND_TEMPERATURE * k, weights=weights)
    return q[:len(points)]


def spatial_layout(mesh, pos=None, iterations=100, seed=0, implementation="numpy",
                   max_face_degree=None, **options):
    r"""
    Return coordinates in space for the points of ``mesh``, by a spring
    layout.

    The points laid out are all the points of the mesh but the centres of
    the faces of degree (in the map) above ``max_face_degree``, joined by
    the edges :meth:`~combisurf.surface_mesh.SurfaceMesh.layout_edges`.
    Every centre is then placed at the mean of the other points of its
    triangles, the centres laid out included: the fan of a face is flat.

    The implementations:

    - ``"numpy"``: the layout of this module, on numpy and scipy arrays. It
      lets every pair of points repel with a force ``k^2/d`` (``d`` their
      distance, ``k = sqrt(1/n)`` for ``n`` points laid out, as in the two
      others), and every spring (:func:`layout_springs`) of rest length
      ``L`` and strength ``s`` pull its ends with the force ``s (d/L - 1)
      d``, which pushes them apart below ``L`` and grows as the attraction
      ``d^2/k`` of Fruchterman and Reingold above. At each iteration every
      point moves along its total force by at most a temperature ``t``,
      which starts at a tenth of the extent of the initial positions (or
      ``k`` if larger) and decreases linearly to 0, as in networkx: large
      moves first untangle the initial random positions, and the moves
      vanish at the end, so that the layout settles without oscillating.
      The repulsion of every pair is computed by blocks
      (``repulsion="dense"``), or restricted to the pairs closer than
      ``repulsion_radius * k`` and brought smoothly to 0 at that distance
      (``repulsion="truncated"``, through a k-d tree of scipy). It is the
      default because, of the three, it alone takes the faces into account
      (the rest lengths of the spokes, the hinges), which lowers the
      crossings.

      With ``bending=c`` (``c > 0``, the default ``1.0``), each move of the
      second half of the iterations of a call, a layout resumed from
      ``pos`` included, is followed by a bending step: the points ``p``
      laid out are replaced by the solution ``q`` of ``(I + c L^T L) q =
      p``, ``L`` the umbrella operator (the mean of the neighbours minus
      the point) of the graph of the points laid out. The hinges have a
      rest length and only pull, which the repulsion stretches; the step
      has none and smooths the surface, which lowers the crossings. It
      also thins the surface of a small map made of long thin parts. The
      rounds of the scaffolding do not apply it.

      With ``scaffold=r``, the layout of the mesh is followed by at most
      ``r`` rounds on a scaffold (:func:`layout_scaffold`), a finer
      triangulation of the surface that exists during the layout only.
      Each round finds the problematic triangles of the mesh: those that
      cross another one (:func:`self_crossings`) and, in the first round,
      the degenerate ones (:func:`degenerate_triangles`). It cuts the
      triangles of the scaffold that lie in them by all their sides, and
      the triangles beside them by their sides cut (:func:`cut_scaffold`),
      places each new point near the middle of its side, and runs
      ``scaffold_iterations`` iterations on all the points of the
      scaffold, with its springs (:func:`scaffold_springs`) and a
      temperature that starts at a fraction of ``k``: the round refines
      the shape of the layout and does not redo it. In the repulsion of a
      round, each point weighs the rest area of its triangles, so that a
      cut does not change the weight of a region. A round without a
      problematic triangle ends the rounds; with ``iterations=0``, the
      rounds alone run from ``pos``.

    - ``"sage"``: ``spring_layout_fast(G, dim=3)`` of SageMath, which also
      centres and scales the result into the unit ball.

    - ``"networkx"``: ``networkx.spring_layout(G, dim=3)``, which also
      centres and scales the result into the cube ``[-1, 1]^3``; networkx
      is not a dependency of combisurf and is imported only here.

    INPUT:

    - ``mesh`` -- a :class:`~combisurf.surface_mesh.SurfaceMesh`

    - ``pos`` -- ``None`` (default) or initial coordinates, an array-like of
      shape ``(3, n)`` with ``n = mesh.num_points()``, finite; without it,
      the initial coordinates are ``numpy.random.default_rng(seed).random((3,
      n))`` for every implementation

    - ``iterations`` -- a non-negative integer (default ``100``)

    - ``seed`` -- a non-negative integer (default ``0``), the seed of the
      initial coordinates (and of networkx)

    - ``implementation`` -- ``"numpy"`` (default), ``"sage"`` or
      ``"networkx"``

    - ``max_face_degree`` -- ``None`` (default) or an integer; the centres of
      the faces of larger degree are left out of the layout

    The keywords of ``implementation="numpy"`` only:

    - ``repulsion`` -- ``"dense"`` (default) or ``"truncated"``

    - ``repulsion_radius`` -- a positive number (default ``3.0``), the
      radius of the truncated repulsion in units of ``k``

    - ``face_lengths`` -- boolean (default ``True``), the spokes of a face
      at the circumradius of a regular polygon (:func:`layout_springs`)

    - ``spoke_strength`` -- a non-negative number (default ``1.0``), the
      strength of the spokes relative to the segments

    - ``hinges`` -- boolean (default ``True``), springs across the sides of
      the triangles that resist a fold (:func:`layout_springs`)

    - ``hinge_strength`` -- a non-negative number (default ``0.1``), their
      strength relative to the segments

    - ``bending`` -- a non-negative number (default ``1.0``), the constant
      of the bending step; ``0`` for none

    - ``scaffold`` -- a non-negative integer (default ``0``), the number of
      rounds of the scaffolding

    - ``scaffold_iterations`` -- a non-negative integer (default ``20``),
      the iterations of each round; with ``0``, no round runs and the
      result is that of ``scaffold=0``

    OUTPUT: a new float array of shape ``(3, n)``, one row per coordinate
    and one column per point of the mesh

    EXAMPLES:

    The tetrahedron, by each implementation::

        sage: import numpy as np
        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh
        sage: from combisurf.layout.spatial_layout import spatial_layout, self_crossings
        sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
        sage: mesh = SurfaceMesh(m)
        sage: pos = spatial_layout(mesh)
        sage: pos.shape, bool(np.isfinite(pos).all())
        ((3, 8), True)
        sage: pos = spatial_layout(mesh, implementation="sage")
        sage: pos.shape, bool(np.isfinite(pos).all())
        ((3, 8), True)
        sage: pos = spatial_layout(mesh, implementation="networkx")  # needs networkx
        sage: pos.shape, bool(np.isfinite(pos).all())  # needs networkx
        ((3, 8), True)

    Every centre is at the mean of the three corners of its face, by each
    implementation::

        sage: tri = mesh.triangles()
        sage: for impl in ["numpy", "sage"]:
        ....:     pos = spatial_layout(mesh, implementation=impl)
        ....:     print(impl, all(np.allclose(pos[:, mesh.face_centre(f)],
        ....:                                 pos[:, np.unique(tri[mesh.triangle_faces() == f][:, 1:])].mean(axis=1))
        ....:                     for f in range(4)))
        numpy True
        sage True

    The own layout without the face terms, with the truncated repulsion::

        sage: pos = spatial_layout(mesh, face_lengths=False, hinges=False,
        ....:                      repulsion="truncated")
        sage: pos.shape, bool(np.isfinite(pos).all())
        ((3, 8), True)

    The crossing pairs of the torus of 3 x 3 squares, at the seeds 0 to 4,
    without and with the bending step::

        sage: t = OrientedMap(fp=[[0, 2, 25, 11], [1, 23, 12, 14], [3, 4, 6, 29],
        ....:                     [5, 15, 16, 18], [7, 8, 10, 33], [9, 19, 20, 22],
        ....:                     [13, 35, 24, 26], [17, 27, 28, 30], [21, 31, 32, 34]])
        sage: torus = SurfaceMesh(t)
        sage: torus
        Surface mesh with 18 points, 18 segments and 36 triangles
        sage: [len(self_crossings(torus, spatial_layout(torus, seed=s, bending=0)))
        ....:  for s in range(5)]
        [8, 8, 12, 9, 9]
        sage: [len(self_crossings(torus, spatial_layout(torus, seed=s))) for s in range(5)]
        [0, 0, 12, 0, 0]

    The centre of the face of degree 4 left out, at the mean of the other
    points of its triangles::

        sage: m2 = OrientedMap(fp="(0,1,2)(~0,3,4,5)(~1,~4)(~2,~5,~3)")
        sage: mesh2 = SurfaceMesh(m2)
        sage: mesh2.face_degrees()
        [3, 4, 2, 3]
        sage: pos = spatial_layout(mesh2, max_face_degree=3)
        sage: others = np.unique(mesh2.triangles()[mesh2.triangle_faces() == 1][:, 1:])
        sage: bool(np.allclose(pos[:, mesh2.face_centre(1)], pos[:, others].mean(axis=1)))
        True

    The scaffolding opens the degenerate triangles of the map of genus 2
    with one vertex and one face (all of them, with a repeated point when
    it is not subdivided, and each with the same three points as another
    one when it is) and of the theta graph that is not subdivided::

        sage: genus2 = OrientedMap(fp="(0,1,~0,~1,2,3,~2,~3)")
        sage: theta = OrientedMap(vp="(0,1,2)(~0,~2,~1)")
        sage: for mm, s in [(genus2, False), (genus2, True), (theta, False)]:
        ....:     mesh3 = SurfaceMesh(mm, subdivide=s)
        ....:     a = spatial_layout(mesh3, scaffold=1)
        ....:     b = spatial_layout(mesh3, scaffold=1)
        ....:     c = spatial_layout(mesh3)
        ....:     print(mesh3.num_triangles(), a.shape == (3, mesh3.num_points()),
        ....:           bool(np.isfinite(a).all()), bool((a == b).all()), bool((a == c).all()))
        8 True True True False
        24 True True True False
        6 True True True False

    A boundary walk that meets a point several times counts it once::

        sage: for mm, s in [(genus2, False), (genus2, True), (theta, False)]:
        ....:     mesh3 = SurfaceMesh(mm, subdivide=s)
        ....:     a = spatial_layout(mesh3)
        ....:     t3, f3 = mesh3.triangles(), mesh3.triangle_faces()
        ....:     print(all(np.allclose(a[:, mesh3.face_centre(f)],
        ....:                           a[:, np.unique(t3[f3 == f][:, 1:])].mean(axis=1))
        ....:               for f in range(len(mesh3.face_degrees()))))
        True
        True
        True

    The layout of the tetrahedron has no crossing pair and no degenerate
    triangle, so the scaffolding does nothing::

        sage: X = spatial_layout(mesh)
        sage: len(self_crossings(mesh, X))
        0
        sage: bool((spatial_layout(mesh, scaffold=2) == X).all())
        True
        sage: bool((spatial_layout(mesh, scaffold=0) == X).all())
        True

    Without iteration in a round, no round runs::

        sage: for mm, s in [(genus2, False), (theta, False)]:
        ....:     mesh3 = SurfaceMesh(mm, subdivide=s)
        ....:     a = spatial_layout(mesh3, scaffold=2, scaffold_iterations=0)
        ....:     print(bool((a == spatial_layout(mesh3)).all()))
        True
        True

    A centre left out is still placed at the mean of the other points of its
    triangles::

        sage: pos = spatial_layout(mesh2, max_face_degree=3, scaffold=1)
        sage: bool(np.allclose(pos[:, mesh2.face_centre(1)], pos[:, others].mean(axis=1)))
        True

    TESTS:

    The same seed gives the same coordinates, another seed others::

        sage: for impl in ["numpy", "sage"]:
        ....:     a = spatial_layout(mesh, seed=1, implementation=impl)
        ....:     b = spatial_layout(mesh, seed=1, implementation=impl)
        ....:     c = spatial_layout(mesh, seed=2, implementation=impl)
        ....:     print(impl, bool((a == b).all()), bool((a == c).all()))
        numpy True False
        sage True False
        sage: a = spatial_layout(mesh, seed=1, implementation="networkx")  # needs networkx
        sage: b = spatial_layout(mesh, seed=1, implementation="networkx")  # needs networkx
        sage: c = spatial_layout(mesh, seed=2, implementation="networkx")  # needs networkx
        sage: bool((a == b).all()), bool((a == c).all())  # needs networkx
        (True, False)

    The initial coordinates without iteration, and as a start::

        sage: init = np.random.default_rng(int(5)).random((3, mesh.num_points()))
        sage: dim = mesh.point_dimensions()
        sage: bool((spatial_layout(mesh, pos=init, iterations=0)[:, dim != 2]
        ....:       == init[:, dim != 2]).all())
        True
        sage: bool((spatial_layout(mesh, iterations=0)[:, dim != 2] ==
        ....:       np.random.default_rng(int(0)).random((3, mesh.num_points()))[:, dim != 2]).all())
        True
        sage: P0 = spatial_layout(mesh, pos=init, iterations=0)
        sage: bool(all(np.allclose(P0[:, mesh.face_centre(f)],
        ....:                      init[:, np.unique(tri[mesh.triangle_faces() == f][:, 1:])].mean(axis=1))
        ....:           for f in range(4)))
        True
        sage: for impl in ["numpy", "sage"]:
        ....:     a = spatial_layout(mesh, pos=init, iterations=10, implementation=impl)
        ....:     b = spatial_layout(mesh, iterations=10, implementation=impl)
        ....:     print(impl, bool((a == b).all()))
        numpy False
        sage False
        sage: a = spatial_layout(mesh, pos=init, iterations=10, implementation="networkx")  # needs networkx
        sage: b = spatial_layout(mesh, iterations=10, implementation="networkx")  # needs networkx
        sage: bool((a == b).all())  # needs networkx
        False

    Without iteration, a centre left out is still placed::

        sage: init2 = np.random.default_rng(int(5)).random((3, mesh2.num_points()))
        sage: pos = spatial_layout(mesh2, pos=init2, iterations=0, max_face_degree=3)
        sage: c = mesh2.face_centre(1)
        sage: d2 = mesh2.point_dimensions()
        sage: bool((pos[:, d2 != 2] == init2[:, d2 != 2]).all())
        True
        sage: bool(np.allclose(pos[:, c], pos[:, others].mean(axis=1)))
        True

    Each face term changes the layout::

        sage: a = spatial_layout(mesh, face_lengths=False, hinges=False)
        sage: b = spatial_layout(mesh, face_lengths=True, hinges=False)
        sage: c = spatial_layout(mesh, face_lengths=False, hinges=True)
        sage: d = spatial_layout(mesh)
        sage: [bool((x == y).all()) for x, y in [(a, b), (a, c), (b, c), (b, d), (c, d)]]
        [False, False, False, False, False]

    The bending step changes the layout; with one iteration, which is not
    in the second half, it does not run::

        sage: a = spatial_layout(mesh, bending=0)
        sage: bool((a == spatial_layout(mesh)).all())
        False
        sage: a = spatial_layout(mesh, iterations=1, bending=0)
        sage: bool((a == spatial_layout(mesh, iterations=1)).all())
        True

    The errors::

        sage: spatial_layout(mesh, implementation="igraph")
        Traceback (most recent call last):
        ...
        ValueError: implementation must be one of 'numpy', 'sage', 'networkx', got 'igraph'
        sage: spatial_layout(mesh, implementation="sage", hinges=True)
        Traceback (most recent call last):
        ...
        ValueError: hinges: the keywords of implementation='numpy' do not apply to 'sage'
        sage: spatial_layout(mesh, spring=True)
        Traceback (most recent call last):
        ...
        TypeError: spatial_layout() got an unexpected keyword argument 'spring'
        sage: spatial_layout(mesh, repulsion="sparse")
        Traceback (most recent call last):
        ...
        ValueError: repulsion must be 'dense' or 'truncated', got 'sparse'
        sage: spatial_layout(mesh, pos=init[:, :7])
        Traceback (most recent call last):
        ...
        ValueError: pos must have shape (3, 8), got (3, 7)
        sage: bad = init.copy(); bad[0, 0] = float('inf')
        sage: spatial_layout(mesh, pos=bad)
        Traceback (most recent call last):
        ...
        ValueError: pos must have finite coordinates
        sage: spatial_layout(mesh, iterations=-1)
        Traceback (most recent call last):
        ...
        ValueError: iterations must be non-negative, got -1
        sage: spatial_layout(mesh, iterations=1.5)
        Traceback (most recent call last):
        ...
        TypeError: iterations must be an integer, got 1.50000000000000
        sage: spatial_layout(mesh, seed=-1)
        Traceback (most recent call last):
        ...
        ValueError: seed must be non-negative, got -1
        sage: spatial_layout(mesh, scaffold=-1)
        Traceback (most recent call last):
        ...
        ValueError: scaffold must be non-negative, got -1
        sage: spatial_layout(mesh, scaffold=1.5)
        Traceback (most recent call last):
        ...
        TypeError: scaffold must be an integer, got 1.50000000000000
        sage: spatial_layout(mesh, scaffold=1, implementation="sage")
        Traceback (most recent call last):
        ...
        ValueError: scaffold: the keywords of implementation='numpy' do not apply to 'sage'
        sage: spatial_layout(mesh, bending=-1)
        Traceback (most recent call last):
        ...
        ValueError: bending must be a non-negative finite number, got -1.0
        sage: spatial_layout(mesh, bending="a")
        Traceback (most recent call last):
        ...
        TypeError: bending must be a real number, got 'a'
        sage: spatial_layout(mesh, implementation="sage", bending=1)
        Traceback (most recent call last):
        ...
        ValueError: bending: the keywords of implementation='numpy' do not apply to 'sage'
        sage: spatial_layout(m)
        Traceback (most recent call last):
        ...
        TypeError: mesh must be a SurfaceMesh, got OrientedMap
    """
    if not isinstance(mesh, SurfaceMesh):
        raise TypeError("mesh must be a SurfaceMesh, got %s" % type(mesh).__name__)
    if implementation not in IMPLEMENTATIONS:
        raise ValueError("implementation must be one of %s, got %r"
                         % (", ".join(repr(x) for x in IMPLEMENTATIONS), implementation))
    opts = _check_options(implementation, options)
    iterations = _check_count("iterations", iterations)
    if not isinstance(seed, numbers.Integral):
        raise TypeError("seed must be an integer, got %s" % (seed,))
    seed = operator.index(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative, got %d" % seed)
    if max_face_degree is not None:
        if not isinstance(max_face_degree, numbers.Integral):
            raise TypeError("max_face_degree must be None or an integer, got %s"
                            % (max_face_degree,))
        max_face_degree = operator.index(max_face_degree)

    n = mesh.num_points()
    if pos is None:
        pos = np.random.default_rng(seed).random((3, n))
    else:
        pos = np.array(pos, dtype=float)
        if pos.shape != (3, n):
            raise ValueError("pos must have shape (3, %d), got %s" % (n, pos.shape))
        if not np.isfinite(pos).all():
            raise ValueError("pos must have finite coordinates")

    large = resolve_hidden_faces(mesh, None, max_face_degree=max_face_degree)
    laid = np.ones(n, dtype=bool)
    laid[[mesh.face_centre(f) for f in large]] = False
    points = np.flatnonzero(laid)
    edges = np.asarray(mesh.layout_edges(max_face_degree), dtype=np.int64).reshape(-1, 2)

    if implementation == "numpy":
        k = float(np.sqrt(1.0 / len(points)))
        ends, rest, strength = layout_springs(
            mesh, k, max_face_degree=max_face_degree, face_lengths=opts["face_lengths"],
            spoke_strength=opts["spoke_strength"], hinges=opts["hinges"],
            hinge_strength=opts["hinge_strength"])
        local = np.full(n, -1, dtype=np.int64)
        local[points] = np.arange(len(points))
        p = np.ascontiguousarray(pos[:, points].T)
        solve = None
        if opts["bending"] and iterations:
            from scipy.sparse import identity
            from scipy.sparse.linalg import factorized

            # The bending step minimises |q - p|^2 + c |L q|^2, L the
            # umbrella operator: it solves (I + c L^T L) q = p, a symmetric
            # positive definite system for c >= 0, factorised once. The
            # rows of L sum to zero, so L^T L kills the constant vectors:
            # the step commutes with a translation of the points and keeps
            # the barycentre of a connected layout fixed. The step is
            # implicit because the same term as a force goes through the cap
            # of the temperature on the sum of the forces: it has no effect
            # at a small constant and makes the layout unstable at a large
            # one. It starts at half of the iterations: from the first one it
            # would flatten the whole surface before the layout has untangled
            # the random positions.
            L = _umbrella_operator(local[edges], len(points))
            solve = factorized((identity(len(points), format="csc")
                                + opts["bending"] * (L.T @ L)).tocsc())
        _numpy_layout(p, local[ends], rest, strength, iterations, k,
                      opts["repulsion"], opts["repulsion_radius"], solve=solve)
        if opts["scaffold"] and opts["scaffold_iterations"]:
            p = _scaffold_layout(mesh, p, k, opts["scaffold"], opts["scaffold_iterations"],
                                 seed, max_face_degree, opts)
        pos[:, points] = p.T
    elif implementation == "sage":
        from sage.graphs.generic_graph_pyx import spring_layout_fast
        from sage.graphs.graph import Graph

        vertices = points.tolist()
        G = Graph([vertices, edges.tolist()], format="vertices_and_edges")
        vpos = {v: pos[:, v].tolist() for v in vertices}
        res = spring_layout_fast(G, iterations=iterations, dim=3, vpos=vpos)
        pos[:, points] = np.array([res[v] for v in vertices], dtype=float).T
    else:
        import networkx

        vertices = points.tolist()
        G = networkx.Graph()
        G.add_nodes_from(vertices)
        G.add_edges_from(edges.tolist())
        init = {v: pos[:, v] for v in vertices}
        res = networkx.spring_layout(G, dim=3, iterations=iterations, pos=init, seed=seed)
        pos[:, points] = np.array([res[v] for v in vertices], dtype=float).T

    # In the layout the repulsion pushes a centre off its face, so that the
    # fan of the face is a cone; at the mean of the points of its boundary
    # it is as flat as the boundary allows. The fan goes once around the
    # boundary walk, so the second point of its triangles runs over the
    # boundary points, which a walk may meet several times: a point is
    # counted once, through the distinct pairs (centre, point).
    tri = mesh.triangles()
    key = np.unique(tri[:, 0].astype(np.int64) * n + tri[:, 1])
    centres = key // n
    ends = key % n
    count = np.bincount(centres, minlength=n)
    for d in range(3):
        pos[d] = np.where(count > 0,
                          np.bincount(centres, weights=pos[d, ends], minlength=n)
                          / np.maximum(count, 1), pos[d])
    return pos
