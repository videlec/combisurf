r"""
Picture of a surface mesh in space

A :class:`SpatialPlot` draws a :class:`~combisurf.surface_mesh.SurfaceMesh`
on coordinates given for each of its points: the faces are shaded triangles,
the edges are segments, the vertices are dots. The picture is a static SVG:
the triangles, the segments and the dots are sorted together from the back to
the front (the painter's algorithm) and projected orthogonally. The SVG text
needs no dependency; the same sorted primitives give a matplotlib figure,
through which the picture is also written as PDF or PNG.

The picture in space, rather than its projection, is given as a
``Graphics3d`` object of SageMath, to add to other 3D objects and to show in
the viewers of SageMath, and as the text of a VRML 2.0 or a Wavefront OBJ
file, for the viewers of meshes. These conversions write the coordinates as
they are given, with the colours of the style.

The coordinates are not computed here. A face is seen from its front side
where its boundary is read counterclockwise, and from its back side
otherwise; the two sides have their own colours.

EXAMPLES::

    sage: from combisurf import OrientedMap
    sage: from combisurf.surface_mesh import SurfaceMesh
    sage: from combisurf.spatial_plot import SpatialPlot
    sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
    sage: mesh = SurfaceMesh(m)
    sage: import numpy as np
    sage: corners = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]).T
    sage: pos = np.zeros((3, 8))
    sage: pos[:, :4] = corners
    sage: for f in range(4):
    ....:     ts = mesh.triangles()[mesh.triangle_faces() == f]
    ....:     c = pos[:, sorted(set(ts[:, 1].tolist()))].mean(axis=1)
    ....:     pos[:, mesh.face_centre(f)] = 1.2 * c
    sage: P = SpatialPlot(mesh, pos)
    sage: P
    Spatial plot of a surface mesh with 8 points, 6 segments and 12 triangles
    sage: P.svg()[:62]
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 600">'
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

import copy
import math
import numbers
import operator
import os

import numpy as np

from sage.plot.colors import Color

from combisurf.layout.spatial_layout import self_crossings, spatial_layout
from combisurf.surface_mesh import _is_cell_list, _is_index, resolve_hidden_faces

# The two sides of a face and the edges.
FRONT_COLOR = (0.80, 0.62, 0.90)
BACK_COLOR = (0.95, 0.80, 0.55)
EDGE_COLOR = "#26002e"
VERTEX_COLOR = "#0d000f"

# Widths are in units of the picture normalised into the unit ball (the
# sizes of ``Graph.plot3d``), which is 300 user units of the SVG.
#
# An edge of 0.003 (0.9 user unit) is seen as a line on the coarse meshes
# and does not hide the triangles on the fine ones.
DEFAULT_EDGE_SIZE = 0.003

# MAX_VERTEX_SIZE is the radius of a dot on a small map, wide enough to tell
# a vertex from a bend of an edge. On a larger map the radius is
# VERTEX_SIZE_FACTOR / sqrt(nv), since the distance between neighbouring
# vertices goes as nv^-1/2 (see ``default_vertex_size``). Both are chosen
# with ``extra/vertex_size.py``, whose output is:
#
#     map              vertices  edges  nearest    rule  max/nearest  rule/nearest
#     genus2-one-face         1      4      nan  0.0080          nan           nan
#     theta                   2      3   0.4831  0.0080         0.03          0.03
#     tetrahedron             4      6   1.0016  0.0080         0.02          0.02
#     torus-grid-3            9     18   0.3514  0.0080         0.05          0.05
#     sample-M3-E100         21     38   0.1932  0.0080         0.08          0.08
#     sample-Q1-E50          25     50   0.0708  0.0080         0.23          0.23
#     sample-M1-E100         27     50   0.0469  0.0080         0.34          0.34
#     torus-grid-12         144    288   0.1094  0.0067         0.15          0.12
#     genus2-grid-8         190    384   0.0659  0.0058         0.24          0.18
#     sample-M3-E1000       232    469   0.0294  0.0053         0.54          0.36
#     sample-M1-E1000       250    500   0.0209  0.0051         0.77          0.48
#     sample-Q1-E500        250    500   0.0297  0.0051         0.54          0.34
#     sample-M3-E4000       973   1944   0.0149  0.0030         1.08          0.40
#     sample-Q1-E2000      1000   2000   0.0135  0.0030         1.18          0.44
#     sample-M1-E4000      1027   2000   0.0093  0.0030         1.72          0.65
#     map1670              1242   1670   0.0086  0.0030         1.85          0.70
#     map2525              1858   2525   0.0072  0.0030         2.21          0.83
#     MAX_VERTEX_SIZE: 0.008
#     VERTEX_SIZE_FACTOR: 0.08
#     rule leaves the cap after 100 vertices, reaches the floor after 711
MAX_VERTEX_SIZE = 0.008
VERTEX_SIZE_FACTOR = 0.08

# Width of the stroke, in user units, that hides the seams (gaps of
# antialiasing) between two opaque triangles.
SEAM_WIDTH = 0.5

_LIGHT = np.array([0.3, 0.4, 0.86])
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)

SIZE = 600

# Side of the square figure of matplotlib, in inches.
FIGURE_SIZE = 6

# Sides of the regular polygon that draws a dot in matplotlib, whose
# collections of polygons have no circle: the polygon departs from its circle
# by 1 - cos(pi/16), 2 % of the radius, which a dot of a few points does not
# show.
DOT_SIDES = 16

SAVE_FORMATS = (".svg", ".pdf", ".png", ".wrl", ".obj")

DEFAULT_STYLE = {
    "face_colors": FRONT_COLOR,
    "edge_colors": EDGE_COLOR,
    "vertex_colors": VERTEX_COLOR,
    "two_sided": BACK_COLOR,
    "face_opacity": 0.5,
    "edge_size": DEFAULT_EDGE_SIZE,
    "vertex_size": None,
    "shading": True,
    "hidden_faces": None,
}

# The keys that are one value for all cells, or a dictionary from values to
# lists of cells.
CELL_KEYS = ("face_colors", "edge_colors", "vertex_colors", "two_sided",
             "face_opacity", "edge_size", "vertex_size")

# Let u = 2^-53 be the unit roundoff. In ``rotation_matrix`` the cosines and
# sines err by at most one unit of the last place, 2 u, and each entry of the
# rotation is one product of two of them, so it errs by at most 5 u. An entry
# of ``r @ r.T`` is a sum of three products of entries of modulus at most 1,
# rows of norm 1: it errs by at most 2 sqrt(3) 5 u + 3 u < 21 u. The
# determinant, whose derivative in an entry is its cofactor, of modulus at
# most 1, errs by at most 9 * 5 u plus the rounding of its own evaluation, a
# few u. The tolerance 64 * 2^-52 = 128 u leaves above these bounds a margin
# for a rotation given by the user as a product of several rotations, whose
# errors add up.
ROTATION_TOLERANCE = 64 * 2.0 ** -52


def rotation_matrix(elevation, azimuth):
    r"""
    Return the rotation of the view of the given angles.

    INPUT:

    - ``elevation``, ``azimuth`` -- the angles in degrees: the rotation of
      angle ``azimuth`` around the third axis, then the rotation of angle
      ``elevation`` around the first axis

    OUTPUT: a 3 x 3 array

    EXAMPLES::

        sage: from combisurf.spatial_plot import rotation_matrix
        sage: rotation_matrix(0, 0).tolist()
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        sage: rotation_matrix(90, 0).round(12).tolist()
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    """
    a, e = np.radians(azimuth), np.radians(elevation)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0],
                   [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)],
                   [0, np.sin(e), np.cos(e)]])
    return rx @ rz


def project_and_sort(points, triangles, segments, dots, rotation):
    r"""
    Return the rotated points and the order in which to draw the primitives.

    The points are centred on the centre of their bounding box and scaled
    into the unit ball, then rotated. The primitives are the triangles, the
    segments and the dots, in this order: the order returned is a
    permutation of ``range(len(triangles) + len(segments) + len(dots))``,
    from the back to the front. The depth of a triangle is the mean third
    coordinate of its points. A segment is drawn right after the frontmost
    of the triangles that have it as a side, and a dot right after the
    frontmost of the triangles and segments that contain its point: its
    depth is the largest of its own mean depth and of theirs, and at equal
    depth triangles come first, then segments, then dots. An edge then
    lies above the faces it bounds and is not lifted above the faces in
    front of them, as a shift of every segment towards the eye by one
    constant would do on a coarse mesh (or fail to do on a fine one).

    INPUT:

    - ``points`` -- an array of shape ``(3, n)``

    - ``triangles`` -- an integer array of shape ``(t, 3)`` of indices of
      points

    - ``segments`` -- an integer array of shape ``(s, 2)``

    - ``dots`` -- an integer array of shape ``(d,)`` of indices of points

    - ``rotation`` -- a 3 x 3 array, applied to the column of the
      coordinates of each point

    OUTPUT: a pair ``(order, projected)``; ``projected`` is an array of
    shape ``(3, n)``: the first two rows are the plane of the picture and the
    third one is the depth, the larger the nearer to the eye

    EXAMPLES::

        sage: import numpy as np
        sage: from combisurf.spatial_plot import project_and_sort
        sage: pts = np.array([[0., 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        sage: tri = np.array([[0, 1, 2]])
        sage: seg = np.array([[0, 3]])
        sage: order, proj = project_and_sort(pts, tri, seg, np.array([3]),
        ....:                                np.eye(3))
        sage: order.tolist()
        [0, 1, 2]
        sage: proj.shape
        (3, 4)

    TESTS:

    A segment behind a triangle that it does not bound stays behind it, and
    the side of a triangle comes after it, even when the triangle leans
    towards the eye::

        sage: pts = np.array([[0., 2, 0, 0, 1], [0, 0, 2, 0, 1],
        ....:                 [0, 0, 0, 1, -1]])
        sage: tri = np.array([[3, 1, 2]])
        sage: seg = np.array([[1, 2], [4, 0]])
        sage: order, _ = project_and_sort(pts, tri, seg, np.array([], dtype=int),
        ....:                             np.eye(3))
        sage: order.tolist()
        [2, 0, 1]
    """
    p = np.asarray(points, dtype=float).T
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    segments = np.asarray(segments, dtype=np.int64).reshape(-1, 2)
    dots = np.asarray(dots, dtype=np.int64).reshape(-1)
    n = len(p)
    p = p - (p.max(axis=0) + p.min(axis=0)) / 2
    radius = np.linalg.norm(p, axis=1).max()
    if radius > 0:
        p = p / radius
    p = p @ np.asarray(rotation, dtype=float).T
    z = p[:, 2]
    tdepth = z[triangles].mean(axis=1)

    # The segment of each side of a triangle, found by the unordered pair of
    # its points.
    sdepth = z[segments].mean(axis=1)
    if len(segments) and len(triangles):
        skey = segments.min(axis=1) * n + segments.max(axis=1)
        sorder = np.argsort(skey, kind="stable")
        sorted_keys = skey[sorder]
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = triangles[:, i], triangles[:, j]
            tkey = np.minimum(a, b) * n + np.maximum(a, b)
            k = np.minimum(np.searchsorted(sorted_keys, tkey),
                           len(sorted_keys) - 1)
            hit = sorted_keys[k] == tkey
            np.maximum.at(sdepth, sorder[k[hit]], tdepth[hit])

    # The frontmost triangle or segment at each point.
    front = np.full(n, -np.inf)
    for j in range(3):
        np.maximum.at(front, triangles[:, j], tdepth)
    for j in range(2):
        np.maximum.at(front, segments[:, j], sdepth)
    ddepth = np.maximum(z[dots], front[dots])

    depth = np.concatenate([tdepth, sdepth, ddepth])
    kind = np.concatenate([np.zeros(len(triangles), dtype=np.int64),
                           np.ones(len(segments), dtype=np.int64),
                           np.full(len(dots), 2, dtype=np.int64)])
    order = np.lexsort((kind, depth))
    return order, np.ascontiguousarray(p.T)


def _cell_values(key, value, n, parse, default, active=None):
    r"""
    Return the list of the ``n`` parsed values of the style ``key``.

    ``value`` is one value for all cells, or a dictionary from values to
    lists of cells; the cells that are not listed get ``default``. If
    ``active`` is not ``None``, it is the set of the cells that exist (the
    edges of a map with inactive edges have gaps) and a listed cell outside
    it is an error.
    """
    if not isinstance(value, dict):
        return [parse(key, value)] * n
    out = [default] * n
    seen = set()
    for v, cells in value.items():
        pv = parse(key, v)
        if not _is_cell_list(cells):
            raise ValueError("%s: the cells of %r must be given as a list, got %r"
                             % (key, v, cells))
        for c in cells:
            if not _is_index(c):
                raise ValueError("%s: %r is not a cell index" % (key, c))
            c = operator.index(c)
            if not 0 <= c < n:
                raise ValueError("%s: the cell %d is not between 0 and %d"
                                 % (key, c, n - 1))
            if active is not None and c not in active:
                raise ValueError("%s: the cell %d is not an edge of the map"
                                 % (key, c))
            if c in seen:
                raise ValueError("%s: the cell %d is listed twice" % (key, c))
            seen.add(c)
            out[c] = pv
    return out


def _parse_color(key, v):
    return tuple(Color(v).rgb())


def _parse_back(key, v):
    if v is False:
        return None
    if v is True:
        return BACK_COLOR
    return tuple(Color(v).rgb())


def _parse_opacity(key, v):
    v = float(v)
    if not 0 <= v <= 1:
        raise ValueError("%s must be between 0 and 1, got %s" % (key, v))
    return v


def _parse_size(key, v):
    v = float(v)
    if not v >= 0 or v == float("inf"):
        raise ValueError("%s must be finite and non-negative, got %s"
                         % (key, v))
    return v


_PARSERS = {
    "face_colors": _parse_color,
    "edge_colors": _parse_color,
    "vertex_colors": _parse_color,
    "two_sided": _parse_back,
    "face_opacity": _parse_opacity,
    "edge_size": _parse_size,
    "vertex_size": _parse_size,
}


def mesh_cell_counts(mesh):
    r"""
    Return the numbers of vertices, edges and faces of the map of ``mesh``.

    The second number is one more than the largest edge index, the length of
    the arrays indexed by edge: it counts the inactive edges, if any.

    EXAMPLES::

        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh
        sage: from combisurf.spatial_plot import mesh_cell_counts
        sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
        sage: mesh_cell_counts(SurfaceMesh(m))
        (4, 6, 4)
        sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)", mutable=True)
        sage: m.delete_edge(0)
        sage: mesh_cell_counts(SurfaceMesh(m))
        (4, 6, 3)
    """
    dims = mesh.point_dimensions()
    nv = int((dims == 0).sum())
    nf = int((dims == 2).sum())
    ne = int(mesh.segment_edges().max()) + 1
    return nv, ne, nf


def default_vertex_size(nv):
    r"""
    Return the default radius of the dots of a map with ``nv`` vertices.

    The sizes are fractions of the extent of the picture and the distance
    between neighbouring vertices goes as `nv^{-1/2}`: the radius is
    ``VERTEX_SIZE_FACTOR / sqrt(nv)``, at most ``MAX_VERTEX_SIZE``. It is at
    least ``DEFAULT_EDGE_SIZE``, the default width of the edges, below which
    a dot disappears under its edges.

    EXAMPLES::

        sage: from combisurf.spatial_plot import default_vertex_size
        sage: default_vertex_size(4)
        0.008
        sage: default_vertex_size(100)
        0.008
        sage: round(default_vertex_size(190), 5)
        0.0058
        sage: default_vertex_size(1242)
        0.003
        sage: default_vertex_size(10**6)
        0.003
    """
    return float(min(MAX_VERTEX_SIZE,
                     max(DEFAULT_EDGE_SIZE, VERTEX_SIZE_FACTOR / math.sqrt(nv))))


def _active_edges(mesh):
    r"""
    Return the sorted list of the active edges of the map of ``mesh``.
    """
    return np.unique(mesh.segment_edges()).tolist()


def resolve_style(mesh, style):
    r"""
    Return the style of ``style`` as one array per key and per cell.

    INPUT:

    - ``mesh`` -- a :class:`~combisurf.surface_mesh.SurfaceMesh`

    - ``style`` -- a dictionary of the keys of :class:`SpatialPlot` that are
      given by cell (the others are ignored), all present

    OUTPUT: a dictionary of arrays, with one row per face, per edge or per
    vertex of the map:

    - ``"face_rgb"``, ``"back_rgb"`` -- the colours of the two sides of the
      faces, arrays of shape ``(nf, 3)``; the back colour is the front one
      where ``two_sided`` is ``False``
    - ``"face_opacity"`` -- an array of length ``nf``
    - ``"edge_rgb"`` -- shape ``(ne, 3)``; ``"edge_size"`` -- length ``ne``
    - ``"vertex_rgb"`` -- shape ``(nv, 3)``; ``"vertex_size"`` -- length
      ``nv``

    EXAMPLES::

        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh
        sage: from combisurf.spatial_plot import resolve_style, DEFAULT_STYLE
        sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
        sage: style = dict(DEFAULT_STYLE, face_opacity={0.2: [1]})
        sage: r = resolve_style(SurfaceMesh(m), style)
        sage: r["face_opacity"].tolist()
        [0.5, 0.2, 0.5, 0.5]
        sage: r["edge_rgb"].shape
        (6, 3)
    """
    nv, ne, nf = mesh_cell_counts(mesh)
    cells = {"face_colors": nf, "edge_colors": ne, "vertex_colors": nv,
             "two_sided": nf, "face_opacity": nf, "edge_size": ne,
             "vertex_size": nv}
    vertex_default = default_vertex_size(nv)

    def parse_vertex_size(key, v):
        return vertex_default if v is None else _parse_size(key, v)

    parsers = dict(_PARSERS, vertex_size=parse_vertex_size)
    default = {k: parsers[k](k, DEFAULT_STYLE[k]) for k in CELL_KEYS}
    edges = set(_active_edges(mesh))
    values = {k: _cell_values(k, style[k], cells[k], parsers[k], default[k],
                              edges if k in ("edge_colors", "edge_size")
                              else None)
              for k in CELL_KEYS}
    face_rgb = np.array(values["face_colors"], dtype=float).reshape(nf, 3)
    back_rgb = face_rgb.copy()
    for f, c in enumerate(values["two_sided"]):
        if c is not None:
            back_rgb[f] = c
    return {
        "face_rgb": face_rgb,
        "back_rgb": back_rgb,
        "face_opacity": np.array(values["face_opacity"], dtype=float),
        "edge_rgb": np.array(values["edge_colors"], dtype=float).reshape(ne, 3),
        "edge_size": np.array(values["edge_size"], dtype=float),
        "vertex_rgb": np.array(values["vertex_colors"], dtype=float).reshape(nv, 3),
        "vertex_size": np.array(values["vertex_size"], dtype=float),
    }


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(
        min(255, max(0, int(255 * v + 0.5))) for v in rgb)


def _frozen_positions(pos, n):
    r"""
    Return ``pos`` as a read-only float array of shape ``(3, n)``, after
    checking its shape and that its coordinates are finite.
    """
    pos = np.array(pos, dtype=float)
    if pos.shape != (3, n):
        raise ValueError("pos must have shape (3, %d), got %s"
                         % (n, pos.shape))
    if not np.isfinite(pos).all():
        raise ValueError("pos must have finite coordinates")
    # An array over an immutable ``bytes`` buffer cannot be made writable
    # again by ``setflags``, unlike an array that owns its data.
    return np.frombuffer(pos.tobytes(), dtype=float).reshape(3, n)


class SpatialPlot:
    r"""
    The picture of a surface mesh on given coordinates.

    The picture is a static SVG (:meth:`svg`) or a matplotlib figure
    (:meth:`matplotlib`), drawn from the same primitives. The front side of
    a face is the one from which its boundary is seen counterclockwise (the
    triangle ``[centre, start, end]`` of the mesh has its normal ``(start -
    centre) x (end - centre)`` towards the eye). A fixed light gives a flat
    shading to the faces. The picture in space is a ``Graphics3d`` object of
    SageMath (:meth:`graphics3d`), or the text of a VRML 2.0 file
    (:meth:`vrml`) or of a Wavefront OBJ file (:meth:`obj`).

    INPUT:

    - ``mesh`` -- a :class:`~combisurf.surface_mesh.SurfaceMesh`

    - ``pos`` -- the coordinates of the points of the mesh, an array-like of
      shape ``(3, n)`` with ``n = mesh.num_points()``: one row per
      coordinate, one column per point. It is copied into a read-only float
      array.

    - ``max_face_degree`` -- ``None`` (default) or an integer; the faces of
      degree (in the map) above it are very large. It only sets the default
      of ``hidden_faces``.

    - ``elevation``, ``azimuth`` -- the view in degrees (default 20 and 30)

    - ``seed`` -- ``None`` (default) or a non-negative integer, the seed of
      the layout that gave ``pos``; it is only recorded (see :meth:`seed`)

    - ``face_colors``, ``edge_colors``, ``vertex_colors`` -- the colours of
      the front side of the faces, of the edges and of the dots of the
      vertices of the map (anything accepted by
      :class:`sage.plot.colors.Color`)

    - ``two_sided`` -- the colour of the back side of the faces, or
      ``False`` for the front colour on both sides

    - ``face_opacity`` -- a number between 0 and 1 (default 0.5)

    - ``edge_size`` -- the width of the edges (default 0.003), in units of
      the picture normalised into the unit ball

    - ``vertex_size`` -- ``None`` (default) for a radius that follows the
      number of vertices of the map (see :func:`default_vertex_size`), or a
      radius in the same units; ``vertex_size=0`` draws no dot

    - ``shading`` -- boolean (default ``True``), flat shading on or off

    - ``hidden_faces`` -- ``None`` (default: the faces of degree above
      ``max_face_degree``, none if it is ``None``), ``False`` (no face),
      ``True`` (every face: the picture is the graph of the map) or a list
      of indices of faces (in ``m.faces()``)

    Each of ``face_colors``, ``edge_colors``, ``vertex_colors``,
    ``two_sided``, ``face_opacity``, ``edge_size`` and ``vertex_size`` is
    either one value for all cells, or a dictionary from values to lists of
    cells (indices of vertices, edges or faces of the map). A cell that is
    not listed keeps the default value; a cell listed twice or out of range
    raises a :exc:`ValueError`.

    EXAMPLES::

        sage: from combisurf import OrientedMap
        sage: from combisurf.surface_mesh import SurfaceMesh
        sage: from combisurf.spatial_plot import SpatialPlot
        sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
        sage: mesh = SurfaceMesh(m)
        sage: import numpy as np
        sage: corners = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
        sage: def tetra(mesh):
        ....:     pos = np.zeros((3, mesh.num_points()))
        ....:     for v, c in enumerate(corners):
        ....:         pos[:, v] = c
        ....:     for f in range(4):
        ....:         ts = mesh.triangles()[mesh.triangle_faces() == f]
        ....:         pos[:, mesh.face_centre(f)] = pos[:, sorted(set(ts[:, 1].tolist()))].mean(axis=1) * 1.2
        ....:     return pos
        sage: pos = tetra(mesh)
        sage: P = SpatialPlot(mesh, pos, face_opacity=0.8, hidden_faces=[0])
        sage: P
        Spatial plot of a surface mesh with 8 points, 6 segments and 12 triangles
        sage: P.hidden_faces()
        [0]

    TESTS:

    The default opacity of the faces::

        sage: SpatialPlot(mesh, pos).style()["face_opacity"]
        0.5

    The elements of the SVG::

        sage: from xml.etree import ElementTree as ET
        sage: NS = '{http://www.w3.org/2000/svg}'
        sage: def count(P):
        ....:     root = ET.fromstring(P.svg())
        ....:     return (len(list(root.iter(NS + 'path'))), len(list(root.iter(NS + 'circle'))))
        sage: count(SpatialPlot(mesh, pos))
        (18, 4)
        sage: count(SpatialPlot(mesh, pos, hidden_faces=True))
        (6, 4)
        sage: count(SpatialPlot(mesh, pos, hidden_faces=False))
        (18, 4)

    The default radius of the dots follows the number of vertices, and
    ``None`` goes back to it::

        sage: n = 200
        sage: m200 = OrientedMap(fp=[[2 * i for i in range(n)],
        ....:                        [2 * i + 1 for i in reversed(range(n))]])
        sage: mesh200 = SurfaceMesh(m200)
        sage: mesh200
        Surface mesh with 202 points, 200 segments and 400 triangles
        sage: pos200 = np.random.default_rng(0r).random((3r, mesh200.num_points()))
        sage: P200 = SpatialPlot(mesh200, pos200)
        sage: P200.style()['vertex_size'] is None
        True
        sage: def radii(P):
        ....:     root = ET.fromstring(P.svg())
        ....:     return sorted({e.get('r') for e in root.iter(NS + 'circle')})
        sage: radii(P200)
        ['1.70']
        sage: P200.set_style(vertex_size=0.008)
        sage: radii(P200)
        ['2.40']
        sage: P200.set_style(vertex_size={0.02: [0]})
        sage: radii(P200)
        ['1.70', '6.00']

    The key ``None`` of a dictionary gives the default radius to its
    vertices::

        sage: P200.set_style(vertex_size={None: [0], 0.02: [1]})
        sage: r = [e.get('r') for e in ET.fromstring(P200.svg()).iter(NS + 'circle')]
        sage: len(r), sorted(set(r)), r.count('6.00')
        (200, ['1.70', '6.00'], 1)
        sage: P200.set_style(vertex_size={None: [0, 1]})
        sage: radii(P200)
        ['1.70']
        sage: P200.set_style(vertex_size=None)
        sage: radii(P200)
        ['1.70']

    The front side of every triangle faces outwards, the normal having a
    positive scalar product with the position of the centre::

        sage: all(np.dot(np.cross(pos[:, a] - pos[:, c], pos[:, b] - pos[:, c]),
        ....:            pos[:, c]) > 0 for c, a, b in mesh.triangles().tolist())
        True

    The colours of a cell are found on its elements and on no other::

        sage: P = SpatialPlot(mesh, pos, vertex_colors={'red': [1]},
        ....:                 edge_colors={'#00ff00': [2]},
        ....:                 face_colors={'blue': [3]}, shading=False)
        sage: root = ET.fromstring(P.svg())
        sage: for tag, attr, key, cell in [('circle', 'data-vertex', 'fill', 1),
        ....:                              ('path', 'data-edge', 'stroke', 2),
        ....:                              ('path', 'data-face', 'fill', 3)]:
        ....:     els = [e for e in root.iter(NS + tag) if e.get(attr) is not None]
        ....:     mine = {e.get(key) for e in els if e.get(attr) == str(cell)}
        ....:     others = {e.get(key) for e in els if e.get(attr) != str(cell)}
        ....:     print(sorted(mine), mine & others)
        ['#ff0000'] set()
        ['#00ff00'] set()
        ['#0000ff'] set()

    Hidden faces leave their triangles out, not their edges::

        sage: P = SpatialPlot(mesh, pos, hidden_faces=[2])
        sage: root = ET.fromstring(P.svg())
        sage: [e.get('data-face') for e in root.iter(NS + 'path')].count('2')
        0
        sage: len([e for e in root.iter(NS + 'path') if e.get('data-edge') is not None])
        6
        sage: SpatialPlot(mesh, pos, max_face_degree=2).hidden_faces()
        [0, 1, 2, 3]
        sage: SpatialPlot(mesh, pos, max_face_degree=3).hidden_faces()
        []
        sage: SpatialPlot(mesh, pos).hidden_faces()
        []
        sage: SpatialPlot(mesh, pos, hidden_faces=True).hidden_faces()
        [0, 1, 2, 3]

    The style and the view do not change the positions::

        sage: P = SpatialPlot(mesh, pos)
        sage: before = P.positions().copy()
        sage: P.set_style(face_colors='red', hidden_faces=[1])
        sage: P.set_view(rotation=np.eye(3))
        sage: P.set_view(elevation=3, azimuth=4)
        sage: _ = P.svg()
        sage: bool((P.positions() == before).all())
        True
        sage: P.positions().flags.writeable
        False
        sage: pos[0, 0] = 5
        sage: bool((P.positions() == before).all())
        True

    The text is the same at every call and for the same input::

        sage: P.svg() == P.svg()
        True
        sage: SpatialPlot(mesh, tetra(mesh)).svg() == SpatialPlot(mesh, tetra(mesh)).svg()
        True

    A translucent triangle has an opacity and no stroke, an opaque one a
    stroke of its colour::

        sage: root = ET.fromstring(SpatialPlot(mesh, tetra(mesh), face_opacity=0.5).svg())
        sage: tri = [e for e in root.iter(NS + 'path') if e.get('data-face') is not None]
        sage: len(tri), {e.get('fill-opacity') for e in tri}, {e.get('stroke') for e in tri}
        (12, {'0.5'}, {None})
        sage: root = ET.fromstring(SpatialPlot(mesh, tetra(mesh), face_opacity=1).svg())
        sage: tri = [e for e in root.iter(NS + 'path') if e.get('data-face') is not None]
        sage: all(e.get('stroke') == e.get('fill') for e in tri)
        True
        sage: {e.get('fill-opacity') for e in tri}
        {None}

    A finer mesh::

        sage: mesh2 = SurfaceMesh(m, subdivide=2)
        sage: pos2 = np.array([[np.cos(i) + i % 3, np.sin(2 * i), i * 0.1]
        ....:                  for i in range(mesh2.num_points())]).T
        sage: P2 = SpatialPlot(mesh2, pos2)
        sage: P2
        Spatial plot of a surface mesh with 20 points, 18 segments and 36 triangles
        sage: root = ET.fromstring(P2.svg())
        sage: len(list(root.iter(NS + 'path'))), len(list(root.iter(NS + 'circle')))
        (54, 4)

    The errors::

        sage: SpatialPlot(mesh, pos[:, :7])
        Traceback (most recent call last):
        ...
        ValueError: pos must have shape (3, 8), got (3, 7)
        sage: SpatialPlot(mesh, pos.T)
        Traceback (most recent call last):
        ...
        ValueError: pos must have shape (3, 8), got (8, 3)
        sage: bad = pos.copy(); bad[1, 2] = float('nan')
        sage: SpatialPlot(mesh, bad)
        Traceback (most recent call last):
        ...
        ValueError: pos must have finite coordinates
        sage: SpatialPlot(mesh, pos, colour='red')
        Traceback (most recent call last):
        ...
        ValueError: unknown style key 'colour'
        sage: SpatialPlot(mesh, pos, hidden_faces=[4])
        Traceback (most recent call last):
        ...
        ValueError: hidden_faces: the face 4 is not between 0 and 3
        sage: SpatialPlot(mesh, pos, face_colors={'red': [0, 1], 'blue': [1]})
        Traceback (most recent call last):
        ...
        ValueError: face_colors: the cell 1 is listed twice
        sage: SpatialPlot(mesh, pos, edge_colors={'red': [6]})
        Traceback (most recent call last):
        ...
        ValueError: edge_colors: the cell 6 is not between 0 and 5
        sage: m0 = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)", mutable=True)
        sage: m0.delete_edge(0)
        sage: m0.plot3d(edge_colors={'red': [0]})
        Traceback (most recent call last):
        ...
        ValueError: edge_colors: the cell 0 is not an edge of the map
        sage: SpatialPlot(mesh, pos, edge_colors={'red': [1.5]})
        Traceback (most recent call last):
        ...
        ValueError: edge_colors: 1.50000000000000 is not a cell index
        sage: SpatialPlot(mesh, pos, face_colors={'red': 1})
        Traceback (most recent call last):
        ...
        ValueError: face_colors: the cells of 'red' must be given as a list, got 1
        sage: SpatialPlot(mesh, pos, hidden_faces=2)
        Traceback (most recent call last):
        ...
        ValueError: hidden_faces must be None, True, False or a list of face indices, got 2
        sage: SpatialPlot(mesh, pos, hidden_faces=['a'])
        Traceback (most recent call last):
        ...
        ValueError: hidden_faces: 'a' is not a face index
        sage: SpatialPlot(mesh, pos, max_face_degree=2.5)
        Traceback (most recent call last):
        ...
        ValueError: max_face_degree must be None or an integer, got 2.50000000000000
        sage: P.positions().setflags(write=True)
        Traceback (most recent call last):
        ...
        ValueError: cannot set WRITEABLE flag to True of this array
        sage: SpatialPlot(mesh, pos, face_opacity=2)
        Traceback (most recent call last):
        ...
        ValueError: face_opacity must be between 0 and 1, got 2.0
        sage: P.set_view(rotation=2 * np.eye(3))
        Traceback (most recent call last):
        ...
        ValueError: rotation must be orthogonal with determinant 1
        sage: P.set_view(rotation=np.diag([1, 1, -1]))
        Traceback (most recent call last):
        ...
        ValueError: rotation must be orthogonal with determinant 1
        sage: P.set_view(elevation=1, rotation=np.eye(3))
        Traceback (most recent call last):
        ...
        ValueError: give either the angles or a rotation, not both
        sage: P.save("x.jpg")
        Traceback (most recent call last):
        ...
        ValueError: the extension must be .svg, .pdf, .png, .wrl or .obj, got 'x.jpg'
        sage: SpatialPlot(mesh, pos, seed=-1)
        Traceback (most recent call last):
        ...
        ValueError: seed must be non-negative, got -1
        sage: SpatialPlot(mesh, pos, seed=1.5)
        Traceback (most recent call last):
        ...
        TypeError: seed must be None or an integer, got 1.50000000000000

    A map with an inactive edge, here the edge 0 of the tetrahedron, is
    drawn with its active edges only::

        sage: import xml.etree.ElementTree as ET
        sage: P = m0.plot3d()
        sage: P
        Spatial plot of a surface mesh with 7 points, 5 segments and 10 triangles
        sage: root = ET.fromstring(P.svg())
        sage: len([e for e in root.iter() if e.tag.endswith('path')])
        15
        sage: [g for g in P.obj().splitlines() if g.startswith('g edge')]
        ['g edge_1', 'g edge_2', 'g edge_3', 'g edge_4', 'g edge_5']
        sage: s = P.vrml()
        sage: t = s[s.index('IndexedLineSet'):]
        sage: colours = t[t.index('color ['):t.index('coordIndex')]
        sage: lines = t[t.index('coordIndex'):]
        sage: colours.count(','), lines.count(' -1,')
        (5, 5)
        sage: P.graphics3d()
        Graphics3d Object
        sage: P.set_style(edge_colors={'red': [1]})
    """
    def __init__(self, mesh, pos, max_face_degree=None, elevation=20,
                 azimuth=30, seed=None, **style):
        pos = _frozen_positions(pos, mesh.num_points())
        if max_face_degree is not None:
            if not _is_index(max_face_degree):
                raise ValueError("max_face_degree must be None or an integer, got %r"
                                 % (max_face_degree,))
            max_face_degree = operator.index(max_face_degree)
        if seed is not None:
            if not isinstance(seed, numbers.Integral):
                raise TypeError("seed must be None or an integer, got %s" % (seed,))
            seed = operator.index(seed)
            if seed < 0:
                raise ValueError("seed must be non-negative, got %d" % seed)
        self._mesh = mesh
        self._pos = pos
        self._max_face_degree = max_face_degree
        self._seed = seed
        self._elevation = None
        self._azimuth = None
        self._rotation = None
        self._style = dict(DEFAULT_STYLE)
        self.set_style(**style)
        self.set_view(elevation=elevation, azimuth=azimuth)

    def _repr_(self):
        r"""
        Return a short description of the picture.

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2)
            Spatial plot of a surface mesh with 8 points, 6 segments and 12 triangles
        """
        return "Spatial plot of a surface mesh with %d points, %d segments and %d triangles" % (
            self._mesh.num_points(), self._mesh.num_segments(),
            self._mesh.num_triangles())

    __repr__ = _repr_

    def mesh(self):
        r"""
        Return the mesh that is drawn.

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2).mesh() is mesh
            True
        """
        return self._mesh

    def positions(self):
        r"""
        Return the coordinates of the points.

        OUTPUT: a read-only float array of shape ``(3, n)``

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2).positions().shape
            (3, 8)
        """
        return self._pos

    def seed(self):
        r"""
        Return the seed of the layout the picture started from.

        OUTPUT: the seed recorded at construction, a non-negative integer,
        or ``None`` if none was given; :meth:`refine_layout` keeps it while
        it moves the coordinates

        EXAMPLES::

            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: from combisurf.layout.spatial_layout import spatial_layout
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: P = SpatialPlot(mesh, spatial_layout(mesh, seed=3), seed=3)
            sage: P.seed()
            3
            sage: print(SpatialPlot(mesh, P.positions()).seed())
            None
        """
        return self._seed

    def refine_layout(self, iterations):
        r"""
        Run more iterations of the layout from the current coordinates.

        The coordinates become those of
        :func:`~combisurf.layout.spatial_layout.spatial_layout` with its
        default implementation and options, started from the current
        coordinates, with the ``max_face_degree`` of the picture; its
        bending step runs in the second half of these iterations. The view,
        the style and the recorded seed are kept. The centres of the faces
        are placed again at the end, at the mean of their boundary.

        INPUT:

        - ``iterations`` -- a non-negative integer

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: from combisurf.layout.spatial_layout import spatial_layout
            sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
            sage: mesh = SurfaceMesh(m)
            sage: P = SpatialPlot(mesh, spatial_layout(mesh, seed=3), seed=3,
            ....:                 face_colors="red", elevation=10)
            sage: before = P.positions()
            sage: style, view = P.style(), P.view()
            sage: P.refine_layout(0)
            sage: bool((P.positions() == before).all())
            True
            sage: P.refine_layout(10)
            sage: bool((P.positions() == before).all())
            False
            sage: P.style() == style, bool((P.view() == view).all()), P.seed()
            (True, True, 3)
            sage: P.positions().flags.writeable
            False

        TESTS::

            sage: P.refine_layout(-1)
            Traceback (most recent call last):
            ...
            ValueError: iterations must be non-negative, got -1
            sage: P.refine_layout(1.5)
            Traceback (most recent call last):
            ...
            TypeError: iterations must be an integer, got 1.50000000000000
        """
        pos = spatial_layout(self._mesh, pos=self._pos, iterations=iterations,
                             max_face_degree=self._max_face_degree)
        self._pos = _frozen_positions(pos, self._mesh.num_points())

    def set_view(self, elevation=None, azimuth=None, rotation=None):
        r"""
        Set the view, by two angles or by a rotation matrix.

        INPUT:

        - ``elevation``, ``azimuth`` -- angles in degrees (see
          :func:`rotation_matrix`); if only one is given, the other keeps its
          last value, provided the last view was set by angles

        - ``rotation`` -- an orthogonal 3 x 3 matrix of determinant 1,
          applied to the coordinates of each point, whose third coordinate
          is the depth (towards the eye); not together with the angles

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: P = SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2)
            sage: P.set_view(elevation=0, azimuth=0)
            sage: P.view().tolist()
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            sage: P.set_view(rotation=[[0, -1, 0], [1, 0, 0], [0, 0, 1]])
            sage: P.view().tolist()
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        """
        if rotation is not None:
            if elevation is not None or azimuth is not None:
                raise ValueError("give either the angles or a rotation, not both")
            r = np.array(rotation, dtype=float)
            if r.shape != (3, 3) or not np.isfinite(r).all():
                raise ValueError("rotation must be a finite 3 x 3 matrix")
            if (np.abs(r @ r.T - np.eye(3)).max() > ROTATION_TOLERANCE
                    or abs(np.linalg.det(r) - 1) > ROTATION_TOLERANCE):
                raise ValueError("rotation must be orthogonal with determinant 1")
            self._rotation = r
            self._elevation = self._azimuth = None
            return
        if elevation is None and azimuth is None:
            raise ValueError("give the angles or a rotation")
        if elevation is None:
            elevation = self._elevation
        if azimuth is None:
            azimuth = self._azimuth
        if elevation is None or azimuth is None:
            raise ValueError("the last view was not set by angles: give both angles")
        self._elevation = float(elevation)
        self._azimuth = float(azimuth)
        self._rotation = rotation_matrix(self._elevation, self._azimuth)

    def view(self):
        r"""
        Return the rotation matrix of the view.

        OUTPUT: a copy, a 3 x 3 float array

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: P = SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2, elevation=0, azimuth=90)
            sage: P.view().round(12).tolist()
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        """
        return self._rotation.copy()

    def set_style(self, **style):
        r"""
        Update the given keys of the style, and keep the others.

        INPUT: the style keys of :class:`SpatialPlot`

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: P = SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2)
            sage: P.set_style(shading=False, face_colors={'red': [0]})
            sage: P.style()['shading'], P.style()['face_colors']
            (False, {'red': [0]})
            sage: P.style()['two_sided']
            (0.95, 0.8, 0.55)
            sage: P.set_style(speed=3)
            Traceback (most recent call last):
            ...
            ValueError: unknown style key 'speed'
        """
        for k in style:
            if k not in DEFAULT_STYLE:
                raise ValueError("unknown style key %r" % k)
        new = dict(self._style)
        new.update(copy.deepcopy(style))
        resolve_style(self._mesh, new)
        self._hidden_list(new)
        self._style = new

    def style(self):
        r"""
        Return the style.

        OUTPUT: a copy of the current style, a dictionary with one entry per
        style key

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: P = SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2, edge_size=0.01)
            sage: sorted(P.style())[:3]
            ['edge_colors', 'edge_size', 'face_colors']
            sage: float(P.style()['edge_size'])
            0.01
        """
        return copy.deepcopy(self._style)

    def _hidden_list(self, style):
        # Resolve the ``hidden_faces`` of ``style`` into a sorted list.
        return resolve_hidden_faces(self._mesh, style["hidden_faces"],
                                    self._max_face_degree)

    def hidden_faces(self):
        r"""
        Return the faces that are not drawn.

        OUTPUT: the sorted list of the indices of the hidden faces, as
        resolved from the style ``hidden_faces`` and ``max_face_degree``

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: pos = np.arange(24).reshape(3, 8) ** 2
            sage: SpatialPlot(mesh, pos).hidden_faces()
            []
            sage: SpatialPlot(mesh, pos, max_face_degree=2).hidden_faces()
            []
            sage: SpatialPlot(mesh, pos, max_face_degree=1).hidden_faces()
            [0, 1, 2]
            sage: SpatialPlot(mesh, pos, max_face_degree=1, hidden_faces=[2, 0]).hidden_faces()
            [0, 2]
        """
        return self._hidden_list(self._style)

    def self_crossings(self):
        r"""
        Return the pairs of triangles that cross, among those that are drawn.

        OUTPUT: the array of
        :func:`~combisurf.layout.spatial_layout.self_crossings` on the mesh,
        the coordinates and the hidden faces of the picture

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
            sage: mesh = SurfaceMesh(m)
            sage: pos = np.zeros((3, 8))
            sage: pos[:, :4] = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]).T
            sage: pos[:, 4:] = 0.4 * np.array([(1, 1, -1), (1, -1, 1), (-1, -1, -1), (-1, 1, 1)]).T
            sage: SpatialPlot(mesh, pos).self_crossings()
            array([], shape=(0, 2), dtype=int64)
            sage: pos[:, mesh.face_centre(0)] = (-2, -1, 0)
            sage: P = SpatialPlot(mesh, pos)
            sage: P.self_crossings().tolist()
            [[0, 7], [0, 8]]
            sage: P.set_style(hidden_faces=[0])
            sage: P.self_crossings().tolist()
            []
        """
        return self_crossings(self._mesh, self._pos, self.hidden_faces())

    def primitives(self):
        r"""
        Return the primitives of the picture, sorted from the back to the
        front, with what is needed to draw them.

        The primitives are the triangles of the faces that are not hidden,
        all the segments, and the dots of the vertices of positive size, in
        the order of :func:`project_and_sort`.

        OUTPUT: a dictionary of arrays

        - ``"points"`` -- the projected points, of shape ``(3, n)``: the first
          two rows are the plane of the picture, in units of the unit ball of
          the normalised picture, and the third one is the depth

        - ``"order"`` -- the order in which to draw the primitives, a
          permutation of ``range(t + s + d)``: an index below ``t`` is a
          triangle, below ``t + s`` a segment, and a dot otherwise

        - ``"triangles"`` -- shape ``(t, 3)``, indices of points;
          ``"triangle_faces"``, ``"triangle_opacity"`` -- length ``t``, the
          face in the map and its opacity; ``"triangle_rgb"`` -- shape ``(t,
          3)``, the colour of the side seen, shaded

        - ``"segments"`` -- shape ``(s, 2)``, indices of points;
          ``"segment_edges"``, ``"segment_size"`` -- length ``s``, the edge in
          the map and its width; ``"segment_rgb"`` -- shape ``(s, 3)``

        - ``"dots"`` -- length ``d``, indices of points; ``"dot_vertices"``,
          ``"dot_size"`` -- length ``d``, the vertex in the map and the
          radius of its dot; ``"dot_rgb"`` -- shape ``(d, 3)``

        The widths and the radii are in units of the normalised picture.
        ``"segments"`` and ``"segment_edges"`` are the read-only arrays of
        the mesh itself; the other entries are new arrays.

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: P = SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2,
            ....:                 hidden_faces=[0])
            sage: prim = P.primitives()
            sage: len(prim["triangles"]), len(prim["segments"]), len(prim["dots"])
            (8, 6, 2)
            sage: sorted(prim["order"].tolist()) == list(range(16))
            True
            sage: sorted(set(prim["triangle_faces"].tolist()))
            [1, 2]
        """
        mesh = self._mesh
        style = self._style
        res = resolve_style(mesh, style)
        hidden = np.zeros(mesh_cell_counts(mesh)[2], dtype=bool)
        hidden[self.hidden_faces()] = True
        tri_ids = np.flatnonzero(~hidden[mesh.triangle_faces()])
        triangles = mesh.triangles()[tri_ids]
        segments = mesh.segments()
        vertex_points = np.flatnonzero(mesh.point_dimensions() == 0)
        vertex_cells = mesh.point_cells()[vertex_points]
        dot_points = vertex_points[res["vertex_size"][vertex_cells] > 0]
        order, p = project_and_sort(self._pos, triangles, segments,
                                    dot_points, self._rotation)

        nt = len(triangles)
        faces = mesh.triangle_faces()[tri_ids]
        if style["shading"]:
            a, b, c = (p[:, triangles[:, i]] for i in range(3))
            # the normal of [centre, start, end] is (start - centre) x
            # (end - centre)
            normal = np.cross((b - a).T, (c - a).T)
            norm = np.linalg.norm(normal, axis=1)
            norm[norm == 0] = 1
            normal = normal / norm[:, None]
            shade = 0.45 + 0.55 * np.abs(normal @ _LIGHT)
            front = normal[:, 2] > 0
        else:
            shade = np.ones(nt)
            if nt:
                a, b, c = (p[:, triangles[:, i]] for i in range(3))
                normal = np.cross((b - a).T, (c - a).T)
                front = normal[:, 2] > 0
            else:
                front = np.zeros(0, dtype=bool)
        tri_rgb = np.where(front[:, None], res["face_rgb"][faces],
                           res["back_rgb"][faces]) * shade[:, None]

        edges = mesh.segment_edges()
        dot_vertices = mesh.point_cells()[dot_points].astype(np.int64)
        return {
            "points": p,
            "order": order,
            "triangles": triangles,
            "triangle_faces": faces,
            "triangle_rgb": tri_rgb,
            "triangle_opacity": res["face_opacity"][faces],
            "segments": segments,
            "segment_edges": edges,
            "segment_rgb": res["edge_rgb"][edges],
            "segment_size": res["edge_size"][edges],
            "dots": dot_points,
            "dot_vertices": dot_vertices,
            "dot_rgb": res["vertex_rgb"][dot_vertices],
            "dot_size": res["vertex_size"][dot_vertices],
        }

    def svg(self):
        r"""
        Return the picture as SVG text.

        The elements are in depth order, from the back to the front: a
        ``path`` for each triangle (with the attribute ``data-face``) and for
        each segment (``data-edge``), a ``circle`` for each dot
        (``data-vertex``), the value being the index of the cell in the map.
        The viewBox is 600 x 600 and the unit ball of the normalised picture
        is the disc of radius 300.

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: P = SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2)
            sage: s = P.svg()
            sage: s.startswith('<svg') and s.endswith('</svg>')
            True
            sage: s.count('<path'), s.count('<circle')
            (18, 2)
        """
        prim = self.primitives()
        p = prim["points"]
        triangles, segments = prim["triangles"], prim["segments"]
        nt, ns = len(triangles), len(segments)

        s = SIZE / 2
        x = s + s * p[0]
        y = s - s * p[1]
        out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d">'
               % (SIZE, SIZE),
               '<g stroke-linejoin="round" stroke-linecap="round">']
        for k in prim["order"].tolist():
            if k < nt:
                t = triangles[k].tolist()
                f = int(prim["triangle_faces"][k])
                d = "L".join("%.1f %.1f" % (x[i], y[i]) for i in t)
                col = _hex(prim["triangle_rgb"][k])
                op = prim["triangle_opacity"][k]
                if op < 1:
                    out.append('<path d="M%sz" fill="%s" fill-opacity="%g" '
                               'data-face="%d"/>' % (d, col, op, f))
                else:
                    out.append('<path d="M%sz" fill="%s" stroke="%s" '
                               'stroke-width="%g" data-face="%d"/>'
                               % (d, col, col, SEAM_WIDTH, f))
            elif k < nt + ns:
                k -= nt
                i, j = segments[k].tolist()
                e = int(prim["segment_edges"][k])
                out.append('<path d="M%.1f %.1fL%.1f %.1f" fill="none" '
                           'stroke="%s" stroke-width="%.2f" data-edge="%d"/>'
                           % (x[i], y[i], x[j], y[j], _hex(prim["segment_rgb"][k]),
                              prim["segment_size"][k] * s, e))
            else:
                k -= nt + ns
                i = int(prim["dots"][k])
                v = int(prim["dot_vertices"][k])
                out.append('<circle cx="%.1f" cy="%.1f" r="%.2f" fill="%s" '
                           'data-vertex="%d"/>'
                           % (x[i], y[i], prim["dot_size"][k] * s,
                              _hex(prim["dot_rgb"][k]), v))
        out.append("</g></svg>")
        return "\n".join(out)

    def matplotlib(self):
        r"""
        Return the picture as a matplotlib figure.

        The primitives of :meth:`primitives` are drawn in their order by one
        ``PolyCollection``, so that the faces, the edges and the dots stay
        interleaved as in the SVG: a triangle is a closed polygon, a segment
        an open polygon of two points without fill, a dot a regular polygon.
        The figure is a square with one axes filling it, without frame, in
        which the unit ball of the normalised picture is the inscribed disc.
        matplotlib is imported here only, and no backend is selected.

        OUTPUT: a ``matplotlib.figure.Figure``

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: P = SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2)
            sage: F = P.matplotlib()
            sage: F
            <Figure size 600x600 with 1 Axes>
            sage: [c] = F.axes[0].collections
            sage: s = P.svg()
            sage: len(c.get_paths()) == s.count('<path') + s.count('<circle')
            True
        """
        from matplotlib.figure import Figure
        from matplotlib.collections import PolyCollection

        prim = self.primitives()
        p = prim["points"]
        triangles, segments = prim["triangles"], prim["segments"]
        nt, ns = len(triangles), len(segments)
        # A size of the style, in units of the unit ball, is that many times
        # the half side of the figure, in points (1/72 inch).
        half = 72 * FIGURE_SIZE / 2
        seam = SEAM_WIDTH / (SIZE / 2) * half
        angles = 2 * np.pi * np.arange(DOT_SIDES) / DOT_SIDES
        circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        clear = (0, 0, 0, 0)

        polygons, faces, edges, widths = [], [], [], []
        for k in prim["order"].tolist():
            if k < nt:
                # The first point is repeated: the collection is not closed,
                # and the stroke would miss the last side.
                t = triangles[k].tolist()
                polygons.append(p[:2, t + t[:1]].T)
                rgb = tuple(prim["triangle_rgb"][k])
                op = float(prim["triangle_opacity"][k])
                if op < 1:
                    faces.append(rgb + (op,))
                    edges.append(clear)
                    widths.append(0)
                else:
                    faces.append(rgb + (1,))
                    edges.append(rgb + (1,))
                    widths.append(seam)
            elif k < nt + ns:
                k -= nt
                polygons.append(p[:2, segments[k]].T)
                faces.append(clear)
                edges.append(tuple(prim["segment_rgb"][k]) + (1,))
                widths.append(prim["segment_size"][k] * half)
            else:
                k -= nt + ns
                i = int(prim["dots"][k])
                polygons.append(p[:2, i] + prim["dot_size"][k] * circle)
                faces.append(tuple(prim["dot_rgb"][k]) + (1,))
                edges.append(clear)
                widths.append(0)

        fig = Figure(figsize=(FIGURE_SIZE, FIGURE_SIZE))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_axis_off()
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
        ax.add_collection(PolyCollection(
            polygons, closed=False, facecolors=faces, edgecolors=edges,
            linewidths=widths, joinstyle="round", capstyle="round"))
        return fig

    def _face_groups(self, opacity):
        r"""
        Return the triangles of the faces that are not hidden, grouped by the
        opacity of their face.

        INPUT:

        - ``opacity`` -- an array of one opacity per face of the map

        OUTPUT: a list of pairs ``(value, ids)``, in increasing order of the
        values, ``ids`` the array of the indices in the mesh of the triangles
        whose face has that opacity; a value no face that is drawn has is
        absent

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: P = SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2,
            ....:                 hidden_faces=[2])
            sage: [(v, ids.tolist()) for v, ids in P._face_groups(np.array([1, 0.5, 0.2]))]
            [(0.5, [4, 5, 6, 7]), (1.0, [0, 1, 2, 3])]
        """
        faces = self._mesh.triangle_faces()
        hidden = np.zeros(len(opacity), dtype=bool)
        hidden[self.hidden_faces()] = True
        visible = ~hidden[faces]
        tri_opacity = opacity[faces]
        return [(v, np.flatnonzero(visible & (tri_opacity == v)))
                for v in np.unique(tri_opacity[visible]).tolist()]

    def graphics3d(self):
        r"""
        Return the picture as a ``Graphics3d`` object of SageMath.

        The coordinates are those of :meth:`positions`, neither rotated nor
        normalised: the object is added with ``+`` to other 3D objects of
        SageMath and shown in its viewers. It is the sum of

        - one ``IndexFaceSet`` per opacity of the faces that are not hidden,
          in increasing order of the opacities, each triangle with the front
          colour of its face;
        - one line along each edge of the map, with the colour of the edge
          and a thickness in pixels of its size times ``SIZE / 2``, the scale
          of the SVG;
        - one point per vertex of positive size, of diameter twice its size
          on the same scale.

        The viewer lights the faces itself: ``shading`` and ``two_sided``
        are not carried.

        OUTPUT: a ``sage.plot.plot3d.base.Graphics3d``

        EXAMPLES::

            sage: import numpy as np
            sage: from collections import Counter
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: from sage.plot.plot3d.base import Graphics3d
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: pos = np.arange(24).reshape(3, 8) ** 2
            sage: P = SpatialPlot(mesh, pos)
            sage: G = P.graphics3d()
            sage: isinstance(G, Graphics3d)
            True
            sage: def kinds(P):
            ....:     return Counter(type(g).__name__ for g in P.graphics3d().flatten().all)
            sage: sorted(kinds(P).items())
            [('IndexFaceSet', 1), ('Line', 3), ('Point', 2)]
            sage: def face_sets(P):
            ....:     return [g for g in P.graphics3d().flatten().all
            ....:             if type(g).__name__ == 'IndexFaceSet']
            sage: [len(S.face_list()) for S in face_sets(P)]
            [12]
            sage: G + sphere((0, 0, 2))
            Graphics3d Object

        The faces of one opacity make one set, the sets in increasing order of
        the opacities::

            sage: Q = SpatialPlot(mesh, pos, face_opacity={0.5: [1], 1: [0, 2]})
            sage: [(len(S.face_list()), S.texture.opacity) for S in face_sets(Q)]
            [(4, 0.5), (8, 1.0)]

        Hidden faces leave their triangles out, not their edges and vertices::

            sage: [len(S.face_list()) for S in face_sets(SpatialPlot(mesh, pos, hidden_faces=[0]))]
            [8]
            sage: sorted(kinds(SpatialPlot(mesh, pos, hidden_faces=True)).items())
            [('Line', 3), ('Point', 2)]
            sage: sorted(kinds(SpatialPlot(mesh, pos, vertex_size=0)).items())
            [('IndexFaceSet', 1), ('Line', 3)]

        The colour of a face is that of its triangles and of no other, as the
        three.js viewer reads it::

            sage: [S] = face_sets(SpatialPlot(mesh, pos, face_colors={'red': [1]}))
            sage: colors = S.threejs_repr(S.default_render_params())[0][1]['faceColors']
            sage: [i for i, c in enumerate(colors) if c == '#ff0000']
            [4, 5, 6, 7]
            sage: mesh.triangle_faces().tolist()
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]

        The coordinates are those of the picture::

            sage: S.vertex_list()[1]
            (1.0, 81.0, 289.0)
        """
        from sage.plot.plot3d.base import Graphics3dGroup
        from sage.plot.plot3d.index_face_set import IndexFaceSet
        from sage.plot.plot3d.shapes2 import line3d, point3d
        from sage.plot.plot3d.texture import Texture

        mesh = self._mesh
        res = resolve_style(mesh, self._style)
        points = [tuple(p) for p in self._pos.T.tolist()]
        half = SIZE / 2

        objects = []
        textures = [Texture(color=tuple(rgb), opacity=op) for rgb, op in
                    zip(res["face_rgb"].tolist(), res["face_opacity"].tolist())]
        triangles = mesh.triangles()
        faces = mesh.triangle_faces()
        for op, ids in self._face_groups(res["face_opacity"]):
            objects.append(IndexFaceSet(
                [tuple(t) for t in triangles[ids].tolist()], points,
                texture_list=[textures[f] for f in faces[ids].tolist()],
                opacity=op))
        # One line per edge of the map rather than one per segment: a sum of
        # many small objects is slow to build and to render.
        for e in _active_edges(mesh):
            objects.append(line3d(
                [points[i] for i in mesh.edge_path(e)],
                color=tuple(res["edge_rgb"][e].tolist()),
                thickness=float(res["edge_size"][e]) * half))
        vertex_points = np.flatnonzero(mesh.point_dimensions() == 0).tolist()
        vertex_cells = mesh.point_cells()[vertex_points].tolist()
        for i, v in zip(vertex_points, vertex_cells):
            size = float(res["vertex_size"][v])
            if size > 0:
                objects.append(point3d(
                    points[i], color=tuple(res["vertex_rgb"][v].tolist()),
                    size=2 * size * half))
        return Graphics3dGroup(objects)

    def vrml(self):
        r"""
        Return the mesh as the text of a VRML 2.0 file.

        The coordinates are those of :meth:`positions`, written once in a
        ``Coordinate`` node that the first shape defines (``DEF``) and the
        others use (``USE``), all the points of the mesh in their order. The
        faces that are not hidden are one ``IndexedFaceSet`` per opacity, in
        increasing order of the opacities, seen from both sides, with one
        colour per triangle, the front colour of its face; the edges are one
        ``IndexedLineSet`` with one polyline and one colour per edge of the
        map. The viewer lights the faces itself: ``shading`` and
        ``two_sided`` are not carried, and neither are ``edge_size`` nor
        ``vertex_size``, which the format has no means to give; the vertices
        are not written as objects.

        OUTPUT: a string ending with a newline

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: pos = np.arange(24).reshape(3, 8) ** 2
            sage: P = SpatialPlot(mesh, pos, face_opacity=1)
            sage: s = P.vrml()
            sage: print('\n'.join(s.splitlines()[:13]))
            #VRML V2.0 utf8
            Shape {
              appearance Appearance {
                material Material {
                  transparency 0
                }
              }
              geometry IndexedFaceSet {
                solid FALSE
                coord DEF mesh_points Coordinate {
                  point [
                    0.000000 64.000000 256.000000,
                    1.000000 81.000000 289.000000,
            sage: s.count('DEF '), s.count('USE '), s.count('IndexedFaceSet')
            (1, 1, 1)
            sage: s.endswith('\n')
            True

        TESTS:

        One face set per opacity::

            sage: s = SpatialPlot(mesh, pos, face_opacity={0.5: [1], 1: [0, 2]}).vrml()
            sage: s.count('DEF '), s.count('USE '), s.count('IndexedFaceSet')
            (1, 2, 2)
            sage: 'transparency 0.5\n' in s
            True

        Without faces, the line set holds the coordinates::

            sage: s = SpatialPlot(mesh, pos, hidden_faces=True).vrml()
            sage: s.count('DEF '), s.count('USE '), s.count('IndexedFaceSet')
            (1, 0, 0)

        The text is the same at every call::

            sage: P.vrml() == P.vrml()
            True
        """
        mesh = self._mesh
        res = resolve_style(mesh, self._style)
        edges = _active_edges(mesh)
        triangles = mesh.triangles()
        faces = mesh.triangle_faces()
        out = ["#VRML V2.0 utf8"]
        coord = ["    coord DEF mesh_points Coordinate {", "      point ["]
        coord.extend("        %.6f %.6f %.6f," % tuple(p)
                     for p in self._pos.T.tolist())
        coord.extend(["      ]", "    }"])

        def color_node(rgbs):
            return (["    color Color {", "      color ["]
                    + ["        %.6f %.6f %.6f," % tuple(c) for c in rgbs]
                    + ["      ]", "    }"])

        for op, ids in self._face_groups(res["face_opacity"]):
            out.extend(["Shape {",
                        "  appearance Appearance {",
                        "    material Material {",
                        "      transparency %g" % (1 - op),
                        "    }",
                        "  }",
                        "  geometry IndexedFaceSet {",
                        "    solid FALSE"])
            out.extend(coord)
            coord = ["    coord USE mesh_points"]
            out.append("    colorPerVertex FALSE")
            out.extend(color_node(res["face_rgb"][faces[ids]].tolist()))
            out.append("    coordIndex [")
            out.extend("      %d %d %d -1," % tuple(t)
                       for t in triangles[ids].tolist())
            out.extend(["    ]", "  }", "}"])

        out.extend(["Shape {",
                    "  appearance Appearance {",
                    "    material Material { }",
                    "  }",
                    "  geometry IndexedLineSet {"])
        out.extend(coord)
        out.append("    colorPerVertex FALSE")
        out.extend(color_node(res["edge_rgb"][edges].tolist()))
        out.append("    coordIndex [")
        out.extend("      %s -1," % " ".join(str(i) for i in mesh.edge_path(e))
                   for e in edges)
        out.extend(["    ]", "  }", "}"])
        return "\n".join(out) + "\n"

    def obj(self):
        r"""
        Return the mesh as the text of a Wavefront OBJ file.

        The text holds one line ``v x y z`` per point of the mesh, in their
        order, with the coordinates of :meth:`positions`; then, for each face
        of the map that is not hidden, a group ``g face_F`` of one line ``f i
        j k`` per triangle; then, for each edge of the map, a group ``g
        edge_E`` of one line ``l i j ...`` along its path. The indices of the
        points start from 1, as the format requires. The style is not
        carried: the colours and the opacities need a second file (a
        material library), and the format has no width of line nor size of
        point; the vertices are not written as objects.

        OUTPUT: a string ending with a newline

        EXAMPLES::

            sage: import numpy as np
            sage: from collections import Counter
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: pos = np.arange(24).reshape(3, 8) ** 2
            sage: P = SpatialPlot(mesh, pos)
            sage: s = P.obj()
            sage: print('\n'.join(s.splitlines()[:25]))
            v 0.000000 64.000000 256.000000
            v 1.000000 81.000000 289.000000
            v 4.000000 100.000000 324.000000
            v 9.000000 121.000000 361.000000
            v 16.000000 144.000000 400.000000
            v 25.000000 169.000000 441.000000
            v 36.000000 196.000000 484.000000
            v 49.000000 225.000000 529.000000
            g face_0
            f 6 1 3
            f 6 3 2
            f 6 2 4
            f 6 4 1
            g face_1
            f 7 2 3
            f 7 3 1
            f 7 1 5
            f 7 5 2
            g face_2
            f 8 1 4
            f 8 4 2
            f 8 2 5
            f 8 5 1
            g edge_0
            l 1 3 2
            sage: def kinds(s):
            ....:     c = Counter(line.split()[0] for line in s.splitlines())
            ....:     return c['v'], c['f'], c['l'], c['g']
            sage: kinds(s)
            (8, 12, 3, 6)
            sage: kinds(SpatialPlot(mesh, pos, hidden_faces=[0]).obj())
            (8, 8, 3, 5)
            sage: s.endswith('\n'), P.obj() == s
            (True, True)
            sage: sorted({int(i) for line in s.splitlines() if line.startswith('f ')
            ....:         for i in line.split()[1:]})
            [1, 2, 3, 4, 5, 6, 7, 8]
        """
        mesh = self._mesh
        nf = mesh_cell_counts(mesh)[2]
        hidden = set(self.hidden_faces())
        out = ["v %.6f %.6f %.6f" % tuple(p) for p in self._pos.T.tolist()]
        triangles = mesh.triangles() + 1
        faces = mesh.triangle_faces()
        order = np.argsort(faces, kind="stable")
        triangles = triangles[order]
        bounds = np.searchsorted(faces[order], np.arange(nf + 1))
        for f in range(nf):
            if f in hidden:
                continue
            out.append("g face_%d" % f)
            out.extend("f %d %d %d" % tuple(t)
                       for t in triangles[bounds[f]:bounds[f + 1]].tolist())
        for e in _active_edges(mesh):
            out.append("g edge_%d" % e)
            out.append("l " + " ".join(str(i + 1) for i in mesh.edge_path(e)))
        return "\n".join(out) + "\n"

    def _repr_svg_(self):
        r"""
        Return the SVG text, for Jupyter.

        EXAMPLES::

            sage: import numpy as np
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: P = SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2)
            sage: P._repr_svg_() == P.svg()
            True
        """
        return self.svg()

    def save(self, filename):
        r"""
        Write the picture in a file, in the format of its extension.

        INPUT:

        - ``filename`` -- a path ending with ``.svg``, ``.pdf``, ``.png``,
          ``.wrl`` or ``.obj`` (case ignored); the SVG text is :meth:`svg`,
          the PDF and the PNG are written by matplotlib from
          :meth:`matplotlib`, the VRML text is :meth:`vrml` and the OBJ text
          is :meth:`obj`

        EXAMPLES::

            sage: import numpy as np
            sage: import os, tempfile
            sage: from combisurf import OrientedMap
            sage: from combisurf.surface_mesh import SurfaceMesh
            sage: from combisurf.spatial_plot import SpatialPlot
            sage: mesh = SurfaceMesh(OrientedMap(vp="(0,1,2)(~0,~2,~1)"))
            sage: P = SpatialPlot(mesh, np.arange(24).reshape(3, 8) ** 2)
            sage: with tempfile.TemporaryDirectory() as d:
            ....:     name = os.path.join(d, 'a.svg')
            ....:     P.save(name)
            ....:     print(open(name).read() == P.svg())
            True

        A PDF of one page (its page tree counts one page), and a PNG::

            sage: with tempfile.TemporaryDirectory() as d:
            ....:     P.save(os.path.join(d, 'a.pdf'))
            ....:     P.save(os.path.join(d, 'a.PNG'))
            ....:     pdf = open(os.path.join(d, 'a.pdf'), 'rb').read()
            ....:     png = open(os.path.join(d, 'a.PNG'), 'rb').read()
            sage: pdf.startswith(b'%PDF'), pdf.count(b'/Count 1')
            (True, 1)
            sage: png.startswith(b'\x89PNG\r\n\x1a\n')
            True

        The mesh files::

            sage: with tempfile.TemporaryDirectory() as d:
            ....:     P.save(os.path.join(d, 'a.wrl'))
            ....:     P.save(os.path.join(d, 'a.OBJ'))
            ....:     wrl = open(os.path.join(d, 'a.wrl')).read()
            ....:     obj = open(os.path.join(d, 'a.OBJ')).read()
            sage: wrl == P.vrml(), obj == P.obj()
            (True, True)

        TESTS::

            sage: P.save('a.svgz')
            Traceback (most recent call last):
            ...
            ValueError: the extension must be .svg, .pdf, .png, .wrl or .obj, got 'a.svgz'
        """
        filename = str(filename)
        extension = os.path.splitext(filename)[1].lower()
        if extension not in SAVE_FORMATS:
            raise ValueError("the extension must be %s or %s, got %r"
                             % (", ".join(SAVE_FORMATS[:-1]), SAVE_FORMATS[-1],
                                filename))
        texts = {".svg": self.svg, ".wrl": self.vrml, ".obj": self.obj}
        if extension in texts:
            with open(filename, "w") as out:
                out.write(texts[extension]())
        else:
            self.matplotlib().savefig(filename)
