Gallery
=======

``OrientedMap.plot3d`` returns a picture in space of a map, a
:class:`~combisurf.spatial_plot.SpatialPlot`, which is displayed as an SVG
image. Each picture below is under the code that produced it, and each cell
runs alone: copy one and change its values. The options are described in
:meth:`combisurf.oriented_map.OrientedMap.plot3d` and in
:class:`combisurf.spatial_plot.SpatialPlot`.

Tetrahedron
-----------

The defaults.

.. jupyter-execute::

    from combisurf import OrientedMap
    m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
    m.plot3d()

Colours of faces, edges and vertices given by the cells they apply to, and
the sizes of the edges and of the vertices.

.. jupyter-execute::

    from combisurf import OrientedMap
    m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
    m.plot3d(face_colors={"orange": [0], "steelblue": [1]},
             edge_colors={"red": [0]}, vertex_colors={"green": [0]},
             edge_size=0.02, vertex_size=0.04)

More points on the edges, and opaque faces.

.. jupyter-execute::

    from combisurf import OrientedMap
    m = OrientedMap(fp="(0,1,2)(~0,3,4)(~1,~4,5)(~2,~5,~3)")
    m.plot3d(subdivide=3, face_opacity=1, two_sided=False)

Cube
----

No shading, and a size for the edges 0 to 3 that bound the first face.

.. jupyter-execute::

    from combisurf import OrientedMap
    m = OrientedMap(fp="(0,1,2,3)(~0,8,4,~9)(~1,9,5,~10)(~2,10,6,~11)"
                       "(~3,11,7,~8)(~7,~6,~5,~4)")
    m.plot3d(shading=False, face_opacity=0.7,
             edge_size={0.03: [0, 1, 2, 3]})

Torus
-----

The grids are built from their list of squares. The square ``s`` of the cell
``(x, y)`` has its right neighbour at ``(x+1, y)`` and its upper neighbour
at ``(x, y+1)``, the row and the column closing on themselves. The left
side of the square ``s`` is the edge ``2*s`` and its bottom side the edge
``2*s + 1``: the even edges are the vertical ones, the odd edges the
horizontal ones. The index of a face is not the index of a square. Changing
``cells`` changes the surface.

The defaults, on a torus of 12 by 12 squares.

.. jupyter-execute::

    from combisurf import OrientedMap
    k = 12
    cells = [(x, y) for x in range(k) for y in range(k)]
    index = {c: i for i, c in enumerate(cells)}
    m = OrientedMap(fp=[[4*s + 2, 4*index.get((x+1, y), index[0, y]) + 1,
                         4*index.get((x, y+1), index[x, 0]) + 3, 4*s]
                        for (x, y), s in index.items()])
    m.plot3d()

Another view, and the edges coloured by direction.

.. jupyter-execute::

    from combisurf import OrientedMap
    k = 12
    cells = [(x, y) for x in range(k) for y in range(k)]
    index = {c: i for i, c in enumerate(cells)}
    m = OrientedMap(fp=[[4*s + 2, 4*index.get((x+1, y), index[0, y]) + 1,
                         4*index.get((x, y+1), index[x, 0]) + 3, 4*s]
                        for (x, y), s in index.items()])
    m.plot3d(elevation=60, azimuth=0, vertex_size=0, edge_size=0.006,
             edge_colors={"red": list(range(0, 2*k*k, 2)),
                          "blue": list(range(1, 2*k*k, 2))})

The graph alone: all the faces are hidden.

.. jupyter-execute::

    from combisurf import OrientedMap
    k = 12
    cells = [(x, y) for x in range(k) for y in range(k)]
    index = {c: i for i, c in enumerate(cells)}
    m = OrientedMap(fp=[[4*s + 2, 4*index.get((x+1, y), index[0, y]) + 1,
                         4*index.get((x, y+1), index[x, 0]) + 3, 4*s]
                        for (x, y), s in index.items()])
    m.plot3d(hidden_faces=True, edge_colors="steelblue")

Twelve faces hidden, and a colour for the back of the others.

.. jupyter-execute::

    from combisurf import OrientedMap
    k = 12
    cells = [(x, y) for x in range(k) for y in range(k)]
    index = {c: i for i, c in enumerate(cells)}
    m = OrientedMap(fp=[[4*s + 2, 4*index.get((x+1, y), index[0, y]) + 1,
                         4*index.get((x, y+1), index[x, 0]) + 3, 4*s]
                        for (x, y), s in index.items()])
    m.plot3d(hidden_faces=list(range(k)), two_sided="lightgray")

Surface of genus 2
------------------

A surface of 192 squares, made of three blocks of 8 by 8 squares in an L.
The defaults.

.. jupyter-execute::

    from combisurf import OrientedMap
    k = 8
    cells = [(x, y) for x in range(2*k) for y in range(2*k) if x < k or y < k]
    index = {c: i for i, c in enumerate(cells)}
    m = OrientedMap(fp=[[4*s + 2, 4*index.get((x+1, y), index[0, y]) + 1,
                         4*index.get((x, y+1), index[x, 0]) + 3, 4*s]
                        for (x, y), s in index.items()])
    m.plot3d()

The layout starts from several seeds and keeps the best one, with more
iterations. ``P.seed()`` is the seed kept.

.. jupyter-execute::

    from combisurf import OrientedMap
    k = 8
    cells = [(x, y) for x in range(2*k) for y in range(2*k) if x < k or y < k]
    index = {c: i for i, c in enumerate(cells)}
    m = OrientedMap(fp=[[4*s + 2, 4*index.get((x+1, y), index[0, y]) + 1,
                         4*index.get((x, y+1), index[x, 0]) + 3, 4*s]
                        for (x, y), s in index.items()])
    P = m.plot3d(attempts=8, iterations=300)
    P

The picture is one of the surface, not an embedding: its triangles may
cross. Here the layout is refined, the view changed, and the faces whose
triangles cross are in red, as ``self_crossings()`` tells.

.. jupyter-execute::

    from combisurf import OrientedMap
    k = 8
    cells = [(x, y) for x in range(2*k) for y in range(2*k) if x < k or y < k]
    index = {c: i for i, c in enumerate(cells)}
    m = OrientedMap(fp=[[4*s + 2, 4*index.get((x+1, y), index[0, y]) + 1,
                         4*index.get((x, y+1), index[x, 0]) + 3, 4*s]
                        for (x, y), s in index.items()])
    P = m.plot3d()
    P.refine_layout(200)
    P.set_view(elevation=70, azimuth=120)
    faces = P.mesh().triangle_faces()
    crossing = sorted({int(faces[t])
                       for pair in P.self_crossings() for t in pair})
    P.set_style(face_colors={"red": crossing})
    P

One vertex, genus 2
-------------------

The coordinates are computed apart and given as ``pos3d``.

.. jupyter-execute::

    from combisurf import OrientedMap
    from combisurf.surface_mesh import SurfaceMesh
    from combisurf.layout.spatial_layout import spatial_layout
    m = OrientedMap(fp="(0,1,~0,~1,2,3,~2,~3)")
    pos = spatial_layout(SurfaceMesh(m), implementation="sage", seed=1)
    m.plot3d(pos3d=pos)

Other outputs
-------------

``save`` writes the format of the extension: ``.svg``, ``.pdf``, ``.png``,
``.wrl`` or ``.obj``. ``graphics3d`` returns a SageMath 3d object, to which
other objects can be added.

.. code-block:: python

    P.save("torus.svg")
    P.graphics3d() + sphere((0, 0, 2))
