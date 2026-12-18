r"""
Combinatorial mesh of an oriented map

The mesh of an :class:`~combisurf.oriented_map.OrientedMap` is the
combinatorial surface that is laid out in space and drawn: its points are
the points of the graph returned by
:meth:`~combisurf.oriented_map.OrientedMap.graph` (the vertices of the map
and the points inserted on its edges) together with one centre per face. Its
segments are the pieces of the edges, and each face is the fan of triangles
around its centre, one triangle per piece of its boundary. No triangulation
of a face is chosen, so the mesh depends on no choice and every
automorphism of the map is one of the mesh.

The mesh is exact: it holds integers only, no coordinates and no floating
point number.

EXAMPLES::

    sage: from combisurf import OrientedMap
    sage: from combisurf.surface_mesh import SurfaceMesh
    sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
    sage: SurfaceMesh(m)
    Surface mesh with 8 points, 6 segments and 12 triangles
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
from collections.abc import Iterable

import numpy as np


def _frozen(a):
    r"""
    Return the integer array ``a``, read-only.
    """
    a = np.asarray(a, dtype=np.int64)
    a.setflags(write=False)
    return a


def _is_index(x):
    # Python, numpy and Sage integers are registered as ``numbers.Integral``;
    # a Sage real has an ``__index__`` that raises, so the presence of that
    # method does not tell an integer.
    return isinstance(x, numbers.Integral)


def _is_cell_list(x):
    return isinstance(x, Iterable) and not isinstance(x, (str, bytes, dict))


def resolve_hidden_faces(mesh, hidden_faces, max_face_degree=None):
    r"""
    Return the faces of ``mesh`` designated by ``hidden_faces``.

    INPUT:

    - ``mesh`` -- a :class:`SurfaceMesh`

    - ``hidden_faces`` -- ``False`` (no face), ``True`` (every face),
      ``None`` (the faces of degree above ``max_face_degree``, none if it is
      ``None``) or a list of indices of faces (in ``m.faces()``)

    - ``max_face_degree`` -- ``None`` (default) or an integer

    OUTPUT: the sorted list of the indices of the faces, each once

    EXAMPLES::

        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh, resolve_hidden_faces
        sage: m = OrientedMap(fp="(0,1,2)(~0,3,4,5)(~1,~4)(~2,~5,~3)")
        sage: mesh = SurfaceMesh(m)
        sage: mesh.face_degrees()
        [3, 4, 2, 3]
        sage: resolve_hidden_faces(mesh, False)
        []
        sage: resolve_hidden_faces(mesh, True)
        [0, 1, 2, 3]
        sage: resolve_hidden_faces(mesh, [3, 1, 3])
        [1, 3]
        sage: resolve_hidden_faces(mesh, None)
        []
        sage: resolve_hidden_faces(mesh, None, max_face_degree=2)
        [0, 1, 3]

    TESTS::

        sage: resolve_hidden_faces(mesh, [4])
        Traceback (most recent call last):
        ...
        ValueError: hidden_faces: the face 4 is not between 0 and 3
        sage: resolve_hidden_faces(mesh, 2)
        Traceback (most recent call last):
        ...
        ValueError: hidden_faces must be None, True, False or a list of face indices, got 2
        sage: resolve_hidden_faces(mesh, ['a'])
        Traceback (most recent call last):
        ...
        ValueError: hidden_faces: 'a' is not a face index
    """
    h = hidden_faces
    degrees = mesh.face_degrees()
    nf = len(degrees)
    if h is True:
        return list(range(nf))
    if h is False:
        return []
    if h is None:
        if max_face_degree is None:
            return []
        return [f for f, d in enumerate(degrees) if d > max_face_degree]
    if not _is_cell_list(h):
        raise ValueError("hidden_faces must be None, True, False or a list "
                         "of face indices, got %r" % (h,))
    out = set()
    for f in h:
        if not _is_index(f):
            raise ValueError("hidden_faces: %r is not a face index" % (f,))
        f = operator.index(f)
        if not 0 <= f < nf:
            raise ValueError("hidden_faces: the face %d is not between 0 and %d"
                             % (f, nf - 1))
        out.add(f)
    return sorted(out)


class SurfaceMesh:
    r"""
    The combinatorial mesh of an oriented map.

    The points are the vertices of the graph of
    :meth:`~combisurf.oriented_map.OrientedMap.graph` (numbered as there:
    first the vertices of the map, then the points inserted on the edges)
    followed by the centres of the faces. The segments are the pieces of the
    edge paths of that method, and each face is the fan of triangles
    ``[centre, start, end]`` over the pieces of its boundary.

    INPUT:

    - ``m`` -- a connected :class:`~combisurf.oriented_map.OrientedMap` with
      at least one edge and no folded edge

    - ``subdivide`` -- boolean, non-negative integer or callable (default
      ``True``); forwarded unchanged to
      :meth:`~combisurf.oriented_map.OrientedMap.graph`, which describes it

    EXAMPLES::

        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh
        sage: m = OrientedMap(vp="(0,1,2)(~0,~2,~1)")
        sage: mesh = SurfaceMesh(m)
        sage: mesh
        Surface mesh with 8 points, 6 segments and 12 triangles
        sage: mesh.euler_characteristic()
        2

    TESTS:

    The paths are those of ``OrientedMap.graph``, also where a loop is
    subdivided::

        sage: m2 = OrientedMap(fp="(0,1,~0,~1,2,3,~2,~3)")
        sage: for mm, s in [(m, True), (m2, 1)]:
        ....:     mesh = SurfaceMesh(mm, subdivide=s)
        ....:     paths = mm.graph(subdivide=s)[3]
        ....:     print(all(mesh.edge_path(e) == paths[e]
        ....:               for e in mm.edge_indices()))
        True
        True

    Each segment is a side of exactly two triangles, with multiplicity::

        sage: from collections import Counter
        sage: for mm, s in [(m, True), (m2, 1), (m2, False)]:
        ....:     mesh = SurfaceMesh(mm, subdivide=s)
        ....:     sides = Counter(frozenset(t[1:]) for t in mesh.triangles().tolist())
        ....:     segs = Counter(frozenset(t) for t in mesh.segments().tolist())
        ....:     print(all(sides[k] == 2 * c for k, c in segs.items()))
        True
        True
        True

    A map with an inactive edge has the counts of the same map after
    ``relabel``, and its segments keep the edge indices::

        sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)", mutable=True)
        sage: m.delete_edge(0)
        sage: mesh = SurfaceMesh(m)
        sage: mesh
        Surface mesh with 7 points, 5 segments and 10 triangles
        sage: mesh.euler_characteristic()
        2
        sage: sorted(set(mesh.segment_edges().tolist()))
        [1, 2, 3, 4, 5]
        sage: r = m.copy(mutable=True)
        sage: r.relabel()
        sage: for s in (True, False, 1, 2):
        ....:     a = SurfaceMesh(m, subdivide=s)
        ....:     b = SurfaceMesh(r, subdivide=s)
        ....:     print(a.num_points() == b.num_points(),
        ....:           len(a.segments()) == len(b.segments()),
        ....:           len(a.triangles()) == len(b.triangles()))
        True True True
        True True True
        True True True
        True True True

    The errors::

        sage: SurfaceMesh(OrientedMap(""))
        Traceback (most recent call last):
        ...
        ValueError: the map has no edge
        sage: SurfaceMesh(OrientedMap(fp="(0,1,2)"))
        Traceback (most recent call last):
        ...
        NotImplementedError: the map has a folded edge
        sage: SurfaceMesh(OrientedMap(fp="(0,1,2)(~0,~1,~2)(3,4,5)(~3,~4,~5)"))
        Traceback (most recent call last):
        ...
        NotImplementedError: the map is not connected
    """
    def __init__(self, m, subdivide=True):
        if m.num_edges() == 0:
            raise ValueError("the map has no edge")
        if m.has_folded_edge():
            raise NotImplementedError("the map has a folded edge")
        if not m.is_connected():
            raise NotImplementedError("the map is not connected")

        G, _, _, paths = m.graph(subdivide=subdivide)
        n = G.num_verts()
        faces = m.faces()
        nv = m.num_vertices()

        dims = [0] * nv + [1] * (n - nv) + [2] * len(faces)
        cells = list(range(nv)) + [None] * (n - nv) + list(range(len(faces)))
        segments = []
        segment_edges = []
        first_segment = {}
        for e in m.edge_indices():
            path = paths[e]
            first_segment[e] = len(segments)
            for i in range(1, len(path) - 1):
                cells[path[i]] = e
            for a, b in zip(path, path[1:]):
                segments.append((a, b))
                segment_edges.append(e)

        triangles = []
        triangle_faces = []
        triangle_segments = []
        for f, face in enumerate(faces):
            for h in face:
                e = h // 2
                path = paths[e]
                ids = range(first_segment[e], first_segment[e] + len(path) - 1)
                if h % 2:
                    path = path[::-1]
                    ids = ids[::-1]
                for (a, b), s in zip(zip(path, path[1:]), ids):
                    triangles.append((n + f, a, b))
                    triangle_faces.append(f)
                    triangle_segments.append(s)

        self._map = m
        self._subdivide = subdivide
        self._paths = paths
        self._num_graph_points = n
        self._num_faces = len(faces)
        self._face_degrees = [len(face) for face in faces]
        self._point_dimensions = _frozen(dims)
        self._point_cells = _frozen(cells)
        self._segments = _frozen(segments).reshape(-1, 2)
        self._segment_edges = _frozen(segment_edges)
        self._triangles = _frozen(triangles).reshape(-1, 3)
        self._triangle_faces = _frozen(triangle_faces)
        self._triangle_segments = _frozen(triangle_segments)

    def _repr_(self):
        r"""
        Return a short description of the mesh.

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"), subdivide=False)
            Surface mesh with 5 points, 3 segments and 6 triangles
        """
        return "Surface mesh with %d points, %d segments and %d triangles" % (
            self.num_points(), self.num_segments(), self.num_triangles())

    __repr__ = _repr_

    def num_points(self):
        r"""
        Return the number of points of the mesh.

        OUTPUT: an integer, the number of points of the graph of
        :meth:`~combisurf.oriented_map.OrientedMap.graph` plus the number of
        faces

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
            sage: SurfaceMesh(m, subdivide=2).num_points()
            20
        """
        return len(self._point_dimensions)

    def num_segments(self):
        r"""
        Return the number of segments of the mesh.

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
            sage: SurfaceMesh(m, subdivide=2).num_segments()
            18
        """
        return len(self._segments)

    def num_triangles(self):
        r"""
        Return the number of triangles of the mesh.

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
            sage: SurfaceMesh(m, subdivide=2).num_triangles()
            36
        """
        return len(self._triangles)

    def point_dimensions(self):
        r"""
        Return the dimension of the cell of the map each point lies in.

        OUTPUT: a read-only integer array of length :meth:`num_points`, with
        0 for a vertex of the map, 1 for a point inside an edge and 2 for the
        centre of a face

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: mesh.point_dimensions().tolist()
            [0, 0, 1, 1, 1, 2, 2, 2]
        """
        return self._point_dimensions

    def point_cells(self):
        r"""
        Return the index of the cell of the map each point lies in.

        OUTPUT: a read-only integer array of length :meth:`num_points`: the
        index of the vertex (in ``m.vertices()``), of the edge or of the face
        (in ``m.faces()``) according to :meth:`point_dimensions`

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: mesh.point_cells().tolist()
            [0, 1, 0, 1, 2, 0, 1, 2]
        """
        return self._point_cells

    def segments(self):
        r"""
        Return the segments, the pieces of the edges.

        OUTPUT: a read-only integer array of shape ``(s, 2)``, each row the
        two points of a segment in the direction of its edge (from the
        vertex of the half-edge ``2 e`` to that of ``2 e + 1``)

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"), subdivide=False)
            sage: mesh.segments().tolist()
            [[0, 1], [0, 1], [0, 1]]
        """
        return self._segments

    def segment_edges(self):
        r"""
        Return the edge of the map each segment belongs to.

        OUTPUT: a read-only integer array of length :meth:`num_segments`

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"), subdivide=False)
            sage: mesh.segment_edges().tolist()
            [0, 1, 2]
        """
        return self._segment_edges

    def triangles(self):
        r"""
        Return the triangles of the fans of the faces.

        OUTPUT: a read-only integer array of shape ``(t, 3)``, each row
        ``[centre, start, end]`` where ``centre`` is the centre of the face
        and ``(start, end)`` a piece of its boundary, read in the direction
        of the face

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"), subdivide=False)
            sage: mesh.triangles().tolist()
            [[2, 0, 1], [2, 1, 0], [3, 1, 0], [3, 0, 1], [4, 0, 1], [4, 1, 0]]
        """
        return self._triangles

    def triangle_faces(self):
        r"""
        Return the face of the map each triangle belongs to.

        OUTPUT: a read-only integer array of length :meth:`num_triangles`

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"), subdivide=False)
            sage: mesh.triangle_faces().tolist()
            [0, 0, 1, 1, 2, 2]
        """
        return self._triangle_faces

    def triangle_segments(self):
        r"""
        Return the segment each triangle lies over.

        The side ``(start, end)`` of a triangle is a segment of the mesh, run
        in the direction of its face; this method tells which one, also when
        several segments join the same two points.

        OUTPUT: a read-only integer array of length :meth:`num_triangles`,
        the index of a row of :meth:`segments` for each triangle

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"), subdivide=False)
            sage: mesh.triangle_segments().tolist()
            [0, 1, 0, 2, 1, 2]

        The two ends of the segment of a triangle are its points ``start``
        and ``end``, and each segment lies under exactly two triangles::

            sage: from collections import Counter
            sage: tetrahedron = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
            sage: genus2 = OrientedMap(fp="(0,1,~0,~1,2,3,~2,~3)")
            sage: for m in (tetrahedron, genus2):
            ....:     for s in (True, 1, False):
            ....:         mesh = SurfaceMesh(m, subdivide=s)
            ....:         seg = mesh.segments()[mesh.triangle_segments()]
            ....:         tri = mesh.triangles()
            ....:         ends = all(set(a) == set(b) for a, b in zip(seg.tolist(), tri[:, 1:].tolist()))
            ....:         count = Counter(mesh.triangle_segments().tolist())
            ....:         twice = sorted(count) == list(range(mesh.num_segments())) and set(count.values()) == {2}
            ....:         print(s, ends, twice)
            True True True
            1 True True
            False True True
            True True True
            1 True True
            False True True
        """
        return self._triangle_segments

    def face_degrees(self):
        r"""
        Return the degrees of the faces in the map.

        OUTPUT: a new list of integers, the number of half-edges of each face,
        in the order of ``m.faces()``

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: m = OrientedMap(fp="(0,1,~0,~1,2,3,~2,~3)")
            sage: SurfaceMesh(m).face_degrees()
            [8]
            sage: m = OrientedMap(vp="(0,1,2)(~0,~2,~1)")
            sage: SurfaceMesh(m, subdivide=False).face_degrees()
            [2, 2, 2]
        """
        return list(self._face_degrees)

    def edge_path(self, e):
        r"""
        Return the points on the edge ``e``.

        INPUT:

        - ``e`` -- an active edge of the map

        OUTPUT: the list of points from the vertex of the half-edge ``2 e``
        to that of ``2 e + 1``, as the ``e``-th path of
        :meth:`~combisurf.oriented_map.OrientedMap.graph`

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: m = OrientedMap(vp="(0,1,2)(~0,~2,~1)")
            sage: mesh = SurfaceMesh(m)
            sage: mesh.edge_path(0)
            [0, 2, 1]
            sage: mesh.edge_path(0) == m.graph()[3][0]
            True

        An inactive edge has no path::

            sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)", mutable=True)
            sage: m.delete_edge(0)
            sage: SurfaceMesh(m).edge_path(0)
            Traceback (most recent call last):
            ...
            ValueError: e must be an edge of the map, got 0
        """
        if self._paths[e] is None:
            raise ValueError("e must be an edge of the map, got %s" % e)
        return list(self._paths[e])

    def face_centre(self, f):
        r"""
        Return the point at the centre of the face ``f``.

        INPUT:

        - ``f`` -- the index of a face in ``m.faces()``

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: mesh.face_centre(1)
            6
            sage: int(mesh.point_dimensions()[6])
            2
        """
        if not 0 <= f < self._num_faces:
            raise ValueError("f must be between 0 and %d, got %s" % (self._num_faces - 1, f))
        return self._num_graph_points + int(f)

    def layout_edges(self, max_face_degree=None):
        r"""
        Return the edges of the graph that is laid out in space.

        These are the pairs of distinct points of the segments and, for each
        face, the pairs of its centre with each distinct point of its
        triangles. The graph is simple.

        INPUT:

        - ``max_face_degree`` -- ``None`` (default) or an integer; the faces
          of degree (in the map) above it are very large and their centres
          are left out, with their spokes

        OUTPUT: a read-only integer array of shape ``(k, 2)``, each row
        ``(i, j)`` with ``i < j``, each pair once, the rows sorted

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
            sage: mesh = SurfaceMesh(m)
            sage: len(mesh.layout_edges())
            18
            sage: len(mesh.layout_edges(max_face_degree=2))
            6
            sage: len(SurfaceMesh(m, subdivide=2).layout_edges())
            54

            sage: m = OrientedMap(vp="(0,1,2)(~0,~2,~1)")
            sage: len(SurfaceMesh(m).layout_edges())
            18
            sage: len(SurfaceMesh(m, subdivide=False).layout_edges())
            7

            sage: m = OrientedMap(fp="(0,1,~0,~1,2,3,~2,~3)")
            sage: [len(SurfaceMesh(m, subdivide=s).layout_edges())
            ....:  for s in (True, False, 1)]
            [21, 1, 9]
        """
        pairs = set()
        for a, b in self._segments.tolist():
            if a != b:
                pairs.add((min(a, b), max(a, b)))
        keep = [d <= max_face_degree if max_face_degree is not None else True
                for d in self._face_degrees]
        for f, a, b in self._triangles.tolist():
            if keep[f - self._num_graph_points]:
                for p in (a, b):
                    pairs.add((min(f, p), max(f, p)))
        return _frozen(sorted(pairs)).reshape(-1, 2)

    def euler_characteristic(self):
        r"""
        Return the Euler characteristic of the mesh.

        It is the number of points, minus the number of segments and of
        spokes (one per triangle, the side from the centre to the start),
        plus the number of triangles. It equals ``V - E + F`` of the map.

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: m = OrientedMap(fp="(0,1,~0,~1,2,3,~2,~3)")
            sage: SurfaceMesh(m).euler_characteristic()
            -2
            sage: SurfaceMesh(m, subdivide=False).euler_characteristic()
            -2
        """
        t = self.num_triangles()
        return self.num_points() - (self.num_segments() + t) + t
