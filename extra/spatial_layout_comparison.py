r"""
Compare two spring layouts in space of the meshes of oriented maps.

Usage, from the project root::

    sage -python extra/spatial_layout_comparison.py DATA OUT [NAME ...]

``DATA`` is a folder of files ``NAME.py``, each defining an oriented map
``M`` (it is run in a scope holding ``OrientedMap`` only); the maps are taken
by number of edges, then by name, or only the maps ``NAME`` given. For each
map and each value of ``subdivide`` (``False``, ``True``), the graph of the
mesh (:meth:`~combisurf.surface_mesh.SurfaceMesh.layout_edges`, without the
centres of the faces of degree above ``MAX_FACE_DEGREE``) is laid out in
space by

- networkx: ``networkx.spring_layout(dim=3)``, seed 0;
- SageMath: ``spring_layout_fast(dim=3)``, from the initial positions drawn
  by ``numpy.random.default_rng(seed)`` for the seeds 0, 1 and 2, and once
  without iteration, which times its preparation alone.

Each layout of a map runs in a fresh process. The centre of a face left out
is then put at the mean of the other points of its triangles, and the pairs
of triangles that cross are counted, those faces hidden. The script writes
into ``OUT`` (created if missing) the picture of each layout,
``NAME-LAYOUT-sSUBDIVIDE-SEED.svg``, the table ``comparison.txt`` and the
page ``contact-sheet.html``, which shows the pictures side by side.

networkx must be importable; it is not a dependency of combisurf.
"""
import datetime
import html
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import sage.all  # noqa: F401

import networkx

from sage.graphs.generic_graph_pyx import spring_layout_fast
from sage.graphs.graph import Graph
from sage.version import version as sage_version

from combisurf import OrientedMap
from combisurf.layout.spatial_layout import self_crossings
from combisurf.spatial_plot import SpatialPlot
from combisurf.surface_mesh import SurfaceMesh

ITERATIONS = 100
MAX_FACE_DEGREE = 200
SAGE_SEEDS = (0, 1, 2)
NETWORKX_SEED = 0
LAYOUTS = ("networkx", "sage")
SUBDIVIDES = (False, True)


def read_map(path):
    r"""
    Return the map ``M`` defined by the file ``path``.
    """
    scope = {"OrientedMap": OrientedMap}
    exec(Path(path).read_text(), scope)
    return scope["M"]


def read_maps(data, names=None):
    r"""
    Return the list of the pairs ``(name, map)`` of the folder ``data``, by
    number of edges then by name, or of the maps ``names`` in this order.
    """
    data = Path(data)
    if names:
        return [(name, read_map(data / (name + ".py"))) for name in names]
    maps = [(p.stem, read_map(p)) for p in data.glob("*.py")]
    maps.sort(key=lambda nm: (nm[1].num_edges(), nm[0]))
    return maps


def layout_graph(mesh, max_face_degree=MAX_FACE_DEGREE):
    r"""
    Return the points and the edges of the graph of ``mesh`` that is laid
    out, and the faces whose centres are left out.
    """
    large = [f for f, d in enumerate(mesh.face_degrees()) if d > max_face_degree]
    left_out = {mesh.face_centre(f) for f in large}
    points = [i for i in range(mesh.num_points()) if i not in left_out]
    edges = mesh.layout_edges(max_face_degree=max_face_degree).tolist()
    return points, edges, large


def sage_layout(points, edges, seed, iterations=ITERATIONS):
    r"""
    Return the positions of ``spring_layout_fast`` from random initial
    positions, and the time of the call.
    """
    G = Graph([points, edges], format="vertices_and_edges")
    init = np.random.default_rng(seed).random((len(points), 3))
    vpos = {v: init[i].tolist() for i, v in enumerate(points)}
    t0 = time.perf_counter()
    pos = spring_layout_fast(G, iterations=iterations, dim=3, vpos=vpos)
    elapsed = time.perf_counter() - t0
    return {v: list(pos[v]) for v in points}, elapsed


def networkx_layout(points, edges, seed, iterations=ITERATIONS):
    r"""
    Return the positions of ``networkx.spring_layout`` and the time of the
    call.
    """
    G = networkx.Graph()
    G.add_nodes_from(points)
    G.add_edges_from(edges)
    t0 = time.perf_counter()
    pos = networkx.spring_layout(G, dim=3, iterations=iterations, seed=seed)
    elapsed = time.perf_counter() - t0
    return {v: list(pos[v]) for v in points}, elapsed


def mesh_positions(mesh, coords, large):
    r"""
    Return the array ``(3, n)`` of the positions, the centre of each face of
    ``large`` at the mean of the other points of its triangles.
    """
    pos = np.zeros((3, mesh.num_points()))
    for v, c in coords.items():
        pos[:, v] = c
    triangles = mesh.triangles()
    faces = mesh.triangle_faces()
    for f in large:
        others = np.unique(triangles[faces == f][:, 1:])
        pos[:, mesh.face_centre(f)] = pos[:, others].mean(axis=1)
    return pos


def svg_name(name, layout, subdivide, seed):
    return "%s-%s-s%s-%s.svg" % (name, layout, subdivide, seed)


def child(data, out, name, subdivide, layout):
    r"""
    Run one layout of one map and print one line per seed.
    """
    m = read_map(Path(data) / (name + ".py"))
    mesh = SurfaceMesh(m, subdivide=subdivide)
    points, edges, large = layout_graph(mesh)
    if layout == "sage":
        _, setup = sage_layout(points, edges, 0, iterations=0)
        print("RESULT", name, m.num_edges(), subdivide, layout, "setup",
              len(points), "%.3f" % setup, "-", "-", flush=True)
        runs = [(seed, sage_layout) for seed in SAGE_SEEDS]
    else:
        runs = [(NETWORKX_SEED, networkx_layout)]
    for seed, run in runs:
        coords, elapsed = run(points, edges, seed)
        pos = mesh_positions(mesh, coords, large)
        t0 = time.perf_counter()
        crossings = self_crossings(mesh, pos, hidden_faces=large)
        ctime = time.perf_counter() - t0
        SpatialPlot(mesh, pos, max_face_degree=MAX_FACE_DEGREE).save(
            Path(out) / svg_name(name, layout, subdivide, seed))
        print("RESULT", name, m.num_edges(), subdivide, layout, seed,
              len(points), "%.3f" % elapsed, len(crossings), "%.3f" % ctime,
              flush=True)


def run_child(data, out, name, subdivide, layout):
    cmd = [sys.executable, __file__, "--child", str(data), str(out), name,
           str(subdivide), layout]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode:
        sys.stderr.write(res.stderr)
        raise RuntimeError("the layout %s of %s with subdivide=%s failed"
                           % (layout, name, subdivide))
    rows = []
    for line in res.stdout.splitlines():
        if line.startswith("RESULT "):
            print(line[7:], flush=True)
            rows.append(line.split()[1:])
    return rows


def main(data, out, names):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    table = []
    for name, m in read_maps(data, names):
        for subdivide in SUBDIVIDES:
            res = {}
            for layout in LAYOUTS:
                for row in run_child(data, out, name, subdivide, layout):
                    res[layout, row[4]] = row
            nx = res["networkx", str(NETWORKX_SEED)]
            table.append({
                "map": name, "edges": m.num_edges(), "subdivide": subdivide,
                "points": nx[5], "nx-time": nx[6], "nx-cross": nx[7],
                "sage-setup": res["sage", "setup"][6],
                "sage-time": [res["sage", str(s)][6] for s in SAGE_SEEDS],
                "sage-cross": [res["sage", str(s)][7] for s in SAGE_SEEDS]})

    header = ("map", "edges", "subdivide", "points", "nx-time", "nx-cross",
              "sage-setup", "sage-time", "sage-cross(0,1,2)")
    lines = [header]
    for r in table:
        lines.append((r["map"], str(r["edges"]), str(r["subdivide"]),
                      r["points"], r["nx-time"], r["nx-cross"],
                      r["sage-setup"], r["sage-time"][0],
                      ",".join(r["sage-cross"])))
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    text = ["%s SageMath %s networkx %s, %d iterations, max_face_degree=%d"
            % (datetime.date.today(), sage_version, networkx.__version__,
               ITERATIONS, MAX_FACE_DEGREE)]
    text += ["  ".join(c.ljust(w) for c, w in zip(line, widths)).rstrip()
             for line in lines]
    (out / "comparison.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))

    cells = [("networkx", NETWORKX_SEED, "nx")]
    cells += [("sage", s, "sage %d" % s) for s in SAGE_SEEDS]
    page = ["<!DOCTYPE html>", "<html><head><meta charset=\"utf-8\">",
            "<title>Spatial layouts</title></head><body>",
            "<p>%s</p>" % html.escape(text[0]),
            "<table border=\"1\">",
            "<tr><th>map</th>" + "".join("<th>%s</th>" % c[2] for c in cells)
            + "</tr>"]
    for r in table:
        row = ["<tr><td>%s<br>%s edges<br>subdivide=%s<br>%s points</td>"
               % (html.escape(r["map"]), r["edges"], r["subdivide"], r["points"])]
        for layout, seed, _ in cells:
            if layout == "networkx":
                t, c = r["nx-time"], r["nx-cross"]
            else:
                t, c = r["sage-time"][seed], r["sage-cross"][seed]
            src = svg_name(r["map"], layout, r["subdivide"], seed)
            row.append("<td><img src=\"%s\" width=\"300\"><br>%s s, %s crossings</td>"
                       % (html.escape(src), t, c))
        page.append("".join(row) + "</tr>")
    page.append("</table></body></html>")
    (out / "contact-sheet.html").write_text("\n".join(page) + "\n")
    print("total %.1f s" % (time.perf_counter() - start))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--child":
        _, data, out, name, subdivide, layout = args
        if subdivide not in ("False", "True") or layout not in LAYOUTS:
            raise ValueError("bad child arguments %r" % (args,))
        child(data, out, name, subdivide == "True", layout)
    else:
        if len(args) < 2:
            raise SystemExit(__doc__)
        main(args[0], args[1], args[2:])
