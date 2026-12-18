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
and springs across the sides of the triangles, :func:`layout_springs`), or
the spring layouts of SageMath and of networkx.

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
    ``MAX_CELLS_PER_BOX`` cells, which are compared with every box directly. Two closed boxes that overlap share a point, whose cell both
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

    Many boxes in one cell, more pairs than are built at once::

        sage: from combisurf.layout.spatial_layout import _CHUNK
        sage: lo = np.zeros((600, 3))
        sage: lo[300:] += 5
        sage: hi = lo + 1
        sage: 300 * 299 > _CHUNK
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
}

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
    for name in ("spoke_strength", "hinge_strength"):
        opts[name] = _check_number(name, opts[name])
    return opts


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
                   spoke_strength=1.0, hinges=False, hinge_strength=0.5):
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


def _dense_repulsion(q, k):
    # The force k^2/d^2 along the unit vector of every pair, by blocks of
    # rows: the squared distances are |a|^2 + |b|^2 - 2 a.b (a matrix
    # product), and the force on a block is q_block * w.sum(1) - w @ q. The
    # squared distance computed so loses about eps * (|a|^2 + |b|^2) to the
    # cancellation; the points are centred, so |a| is at most the size of
    # the layout, of order sqrt(n) k, and the error stays far below the floor
    # _FLOOR * k^2 for any size a dense layout can afford, while the force
    # of a pair closer than the floor is capped anyway.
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
        out[s:s + block] = b * w.sum(axis=1)[:, None] - w @ q
    return out


def _truncated_repulsion(q, k, radius):
    # The force k^2/d^2 times (1 - d^2/R^2)^2 on the pairs within R: the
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
    f = delta * w[:, None]
    for c in range(3):
        out[:, c] = (np.bincount(i, f[:, c], minlength=n)
                     - np.bincount(j, f[:, c], minlength=n))
    return out


def _numpy_layout(p, ends, rest, strength, iterations, k, repulsion, radius):
    # The own spring layout on the points p of shape (n, 3), in place; see
    # spatial_layout for the model.
    from scipy.sparse import csr_matrix

    n = len(p)
    m = len(ends)
    i, j = ends[:, 0], ends[:, 1]
    # Incidence of the springs: the force of the spring s acts as +f on i
    # and -f on j, gathered by one sparse product.
    inc = csr_matrix((np.concatenate([np.ones(m), -np.ones(m)]),
                      (np.concatenate([i, j]), np.concatenate([np.arange(m)] * 2))),
                     shape=(n, m))
    extent = float((p.max(axis=0) - p.min(axis=0)).max()) if n else 0.0
    t0 = max(0.1 * extent, k)
    for it in range(iterations):
        q = p - p.mean(axis=0)
        if repulsion == "dense":
            force = _dense_repulsion(q, k)
        else:
            force = _truncated_repulsion(q, k, radius * k)
        if m:
            delta = q[j] - q[i]
            d = np.sqrt(np.einsum("ij,ij->i", delta, delta))
            force += inc @ (delta * (strength * (d / rest - 1))[:, None])
        t = t0 * (1 - it / iterations)
        length = np.sqrt(np.einsum("ij,ij->i", force, force))
        scale = np.minimum(1, t / np.maximum(length, 1e-300))
        p += force * scale[:, None]
    return p


def spatial_layout(mesh, pos=None, iterations=100, seed=0, implementation="numpy",
                   max_face_degree=None, **options):
    r"""
    Return coordinates in space for the points of ``mesh``, by a spring
    layout.

    The points laid out are all the points of the mesh but the centres of
    the faces of degree (in the map) above ``max_face_degree``, joined by
    the edges :meth:`~combisurf.surface_mesh.SurfaceMesh.layout_edges`.
    Each centre left out is then placed at the mean of the other points of
    its triangles.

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
      (``repulsion="truncated"``, through a k-d tree of scipy).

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

    - ``seed`` -- an integer (default ``0``), the seed of the initial
      coordinates (and of networkx)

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

    .. TODO::

        The defaults of the keywords of ``"numpy"``, and the default
        implementation, are provisional: they are to be chosen on a
        comparison of the layouts of a set of maps.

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

    The own layout without the face terms, with the truncated repulsion::

        sage: pos = spatial_layout(mesh, face_lengths=False, hinges=False,
        ....:                      repulsion="truncated")
        sage: pos.shape, bool(np.isfinite(pos).all())
        ((3, 8), True)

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
        sage: bool((spatial_layout(mesh, pos=init, iterations=0) == init).all())
        True
        sage: bool((spatial_layout(mesh, iterations=0) ==
        ....:       np.random.default_rng(int(0)).random((3, mesh.num_points()))).all())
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
        sage: bool((np.delete(pos, c, axis=1) == np.delete(init2, c, axis=1)).all())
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
    if not isinstance(iterations, numbers.Integral):
        raise TypeError("iterations must be an integer, got %s" % (iterations,))
    iterations = operator.index(iterations)
    if iterations < 0:
        raise ValueError("iterations must be non-negative, got %d" % iterations)
    if not isinstance(seed, numbers.Integral):
        raise TypeError("seed must be an integer, got %s" % (seed,))
    seed = operator.index(seed)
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
        _numpy_layout(p, local[ends], rest, strength, iterations, k,
                      opts["repulsion"], opts["repulsion_radius"])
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

    tri = mesh.triangles()
    tface = mesh.triangle_faces()
    for f in large:
        others = np.unique(tri[tface == f][:, 1:])
        pos[:, mesh.face_centre(f)] = pos[:, others].mean(axis=1)
    return pos
