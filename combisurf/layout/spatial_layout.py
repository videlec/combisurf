r"""
Layout of a surface mesh in space

The coordinates of a :class:`~combisurf.surface_mesh.SurfaceMesh` are an
array of shape ``(3, n)``, one row per coordinate and one column per point of
the mesh. :func:`self_crossings` measures how far they are from an embedding
of the surface: it lists the pairs of triangles of the mesh that cross each
other.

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

import numpy as np

from combisurf.surface_mesh import resolve_hidden_faces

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

# Pairs of triangles tested at once, to bound the size of the temporary
# arrays of the vectorised test (a few dozen arrays of three floats per
# pair).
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

    The side of a cell is the median of the largest sides of the boxes. Each
    box is registered in every cell it meets, except the boxes meeting more
    than ``MAX_CELLS_PER_BOX`` cells, which are compared with every box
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
    """
    lo = np.asarray(lo, dtype=float).reshape(-1, 3)
    hi = np.asarray(hi, dtype=float).reshape(-1, 3)
    t = len(lo)
    if t < 2:
        return np.zeros((0, 2), dtype=np.int64)

    origin = lo.min(axis=0)
    span = float((hi.max(axis=0) - origin).max())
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
    # Each entry is paired with the entries after it in its cell.
    _, start, size = np.unique(key, return_index=True, return_counts=True)
    end = np.repeat(start + size, size)
    after = end - 1 - np.arange(total, dtype=np.int64)
    npairs = int(after.sum())
    if npairs:
        src = np.repeat(np.arange(total, dtype=np.int64), after)
        offset = np.arange(npairs, dtype=np.int64) - np.repeat(np.cumsum(after) - after, after)
        a, b = box[src], box[src + 1 + offset]
        keep = _overlap(lo, hi, a, b)
        found.append(np.stack([a[keep], b[keep]], axis=1))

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
        flat = ((A[:, 0] != A[:, 1]) & (A[:, 1] != A[:, 2]) & (A[:, 2] != A[:, 0])
                & (B[:, 0] != B[:, 1]) & (B[:, 1] != B[:, 2]) & (B[:, 2] != B[:, 0]))
        a_in_b = (A[:, :, None] == B[:, None, :]).any(axis=2)
        b_in_a = (B[:, :, None] == A[:, None, :]).any(axis=2)
        shared = a_in_b.sum(axis=1)
        PA = [p[A[:, i]] for i in range(3)]
        PB = [p[B[:, i]] for i in range(3)]

        res = np.zeros(len(A), dtype=bool)
        none = np.flatnonzero(flat & (shared == 0))
        if len(none):
            hit = np.zeros(len(none), dtype=bool)
            for X, Y in ((PA, PB), (PB, PA)):
                ya, yb, yc = (Y[i][none] for i in range(3))
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    hit |= _segment_crosses(X[i][none], X[j][none], ya, yb, yc)
            res[none] = hit
        one = np.flatnonzero(flat & (shared == 1))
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
