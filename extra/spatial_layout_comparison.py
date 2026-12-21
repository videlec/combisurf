r"""
Compare the spring layouts in space of the meshes of oriented maps.

Usage, from the project root::

    sage -python extra/spatial_layout_comparison.py DATA OUT [NAME ...]

``DATA`` is a folder of files ``NAME.py``, each defining an oriented map
``M`` (it is run in a scope holding ``OrientedMap`` only); the maps are taken
by number of edges, then by name, or only the maps ``NAME`` given. For each
map and each value of ``subdivide`` (``False``, ``True``), the mesh is laid
out by :func:`~combisurf.layout.spatial_layout.spatial_layout`, the centres
of the faces of degree above ``MAX_FACE_DEGREE`` left out, in the columns

- ``networkx``: ``implementation="networkx"``, seed 0;
- ``sage``: ``implementation="sage"``, seeds 0, 1 and 2, and once without
  iteration, which times its preparation alone (``sage-setup``);
- ``numpy-plain``: the own layout without the face terms and without the
  bending step (``PLAIN``), seeds 0, 1 and 2;
- ``numpy-faces``: the own layout with the face terms, without the bending
  step (``FACES``), seeds 0, 1 and 2;
- ``numpy-bending``: the own layout with the face terms and the bending
  step (``BENDING``, the default of the layout), seeds 0, 1 and 2;
- ``numpy-scaffold``: the own layout with the face terms, without the
  bending step, and the rounds of the scaffolding after it (``SCAFFOLD``:
  ``scaffold`` rounds of ``scaffold_iterations`` iterations each, which
  cut finer the triangles that cross or are degenerate), seeds 0, 1 and 2;
  its time includes the rounds.

Every seed gives the same initial positions to every implementation. Each
layout (column) of a map runs in a fresh process. The pairs of triangles
that cross are counted, the faces whose centres are left out hidden. The
table gives, per map and ``subdivide``, the number of points laid out, the
time of seed 0 and the crossings of each seed per column. The script writes
into ``OUT`` (created if missing) the picture of each layout,
``NAME-LAYOUT-sSUBDIVIDE-SEED.svg``, the table ``comparison.txt`` and the
page ``contact-sheet.html``, which shows the pictures side by side, one
column per layout and seed.

networkx must be importable; it is not a dependency of combisurf.
"""
import datetime
import html
import subprocess
import sys
import time
from pathlib import Path

import sage.all  # noqa: F401

import networkx
import scipy

from sage.version import version as sage_version

from combisurf import OrientedMap
from combisurf.layout.spatial_layout import MAX_FACE_DEGREE, self_crossings, spatial_layout
from combisurf.spatial_plot import SpatialPlot
from combisurf.surface_mesh import SurfaceMesh, resolve_hidden_faces

ITERATIONS = 100
SUBDIVIDES = (False, True)

# The two variants of the own layout, chosen by a tuning on torus-grid-12,
# sample-M1-E1000 and map1670 (both with subdivide=True), seeds 0 and 1: the
# dense repulsion, since the truncated one at radii 2, 3 and 5 k added
# crossings on two of the three maps; with the face terms, the spoke rest
# lengths with hinges of strength 0.1, the fewest crossings in total among
# the strengths 0.1 to 1 of the hinges and 0.5 to 2 of the spokes. Both
# without the bending step.
PLAIN = {"repulsion": "dense", "face_lengths": False, "hinges": False, "bending": 0.0}
FACES = {"repulsion": "dense", "face_lengths": True, "spoke_strength": 1.0,
         "hinges": True, "hinge_strength": 0.1, "bending": 0.0}
# The layout of FACES with the bending step of constant 1, the default of
# the layout: the constant 3 gave the same total of crossings on the test
# maps, and flattens the small maps more.
BENDING = dict(FACES, bending=1.0)
# The layout of FACES followed by 2 rounds of 20 iterations of the
# scaffolding, the variant the column numpy-scaffold measures.
SCAFFOLD = dict(FACES, scaffold=2, scaffold_iterations=20)

# Name, implementation, options and seeds of each layout.
LAYOUTS = {
    "networkx": ("networkx", {}, (0,)),
    "sage": ("sage", {}, (0, 1, 2)),
    "numpy-plain": ("numpy", PLAIN, (0, 1, 2)),
    "numpy-faces": ("numpy", FACES, (0, 1, 2)),
    "numpy-bending": ("numpy", BENDING, (0, 1, 2)),
    "numpy-scaffold": ("numpy", SCAFFOLD, (0, 1, 2)),
}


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


def svg_name(name, layout, subdivide, seed):
    return "%s-%s-s%s-%s.svg" % (name, layout, subdivide, seed)


def child(data, out, name, subdivide, layout):
    r"""
    Run one layout of one map and print one line per seed.
    """
    implementation, options, seeds = LAYOUTS[layout]
    m = read_map(Path(data) / (name + ".py"))
    mesh = SurfaceMesh(m, subdivide=subdivide)
    large = resolve_hidden_faces(mesh, None, max_face_degree=MAX_FACE_DEGREE)
    points = mesh.num_points() - len(large)
    runs = list(seeds)
    if layout == "sage":
        runs = ["setup"] + runs
    for seed in runs:
        t0 = time.perf_counter()
        pos = spatial_layout(mesh, iterations=0 if seed == "setup" else ITERATIONS,
                             seed=0 if seed == "setup" else seed,
                             implementation=implementation,
                             max_face_degree=MAX_FACE_DEGREE, **options)
        elapsed = time.perf_counter() - t0
        if seed == "setup":
            print("RESULT", name, m.num_edges(), subdivide, layout, "setup",
                  points, "%.3f" % elapsed, "-", "-", flush=True)
            continue
        t0 = time.perf_counter()
        crossings = self_crossings(mesh, pos, hidden_faces=large)
        ctime = time.perf_counter() - t0
        SpatialPlot(mesh, pos, max_face_degree=MAX_FACE_DEGREE).save(
            Path(out) / svg_name(name, layout, subdivide, seed))
        print("RESULT", name, m.num_edges(), subdivide, layout, seed,
              points, "%.3f" % elapsed, len(crossings), "%.3f" % ctime,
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


def parameters():
    def fmt(opts):
        return ",".join("%s=%s" % kv for kv in sorted(opts.items()))
    return ("%d iterations, max_face_degree=%d, numpy-plain: %s, numpy-faces: %s, "
            "numpy-bending: %s, numpy-scaffold: %s"
            % (ITERATIONS, MAX_FACE_DEGREE, fmt(PLAIN), fmt(FACES), fmt(BENDING),
               fmt(SCAFFOLD)))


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
            r = {"map": name, "edges": m.num_edges(), "subdivide": subdivide,
                 "points": res["networkx", "0"][5],
                 "sage-setup": res["sage", "setup"][6]}
            for layout, (_, _, seeds) in LAYOUTS.items():
                r[layout] = [(res[layout, str(s)][6], res[layout, str(s)][7])
                             for s in seeds]
            table.append(r)

    header = ["map", "edges", "subdivide", "points", "sage-setup"]
    for layout, (_, _, seeds) in LAYOUTS.items():
        header += ["%s-time" % layout,
                   "%s-cross(%s)" % (layout, ",".join(str(s) for s in seeds))]
    lines = [header]
    for r in table:
        line = [r["map"], str(r["edges"]), str(r["subdivide"]), r["points"],
                r["sage-setup"]]
        for layout in LAYOUTS:
            line += [r[layout][0][0], ",".join(c for _, c in r[layout])]
        lines.append(line)
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    text = ["%s SageMath %s networkx %s scipy %s, %s"
            % (datetime.date.today(), sage_version, networkx.__version__,
               scipy.__version__, parameters())]
    text += ["  ".join(c.ljust(w) for c, w in zip(line, widths)).rstrip()
             for line in lines]
    (out / "comparison.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))

    cells = [(layout, i, seed) for layout, (_, _, seeds) in LAYOUTS.items()
             for i, seed in enumerate(seeds)]
    page = ["<!DOCTYPE html>", "<html><head><meta charset=\"utf-8\">",
            "<title>Spatial layouts</title></head><body>",
            "<p>%s</p>" % html.escape(text[0]),
            "<table border=\"1\">",
            "<tr><th>map</th>" + "".join("<th>%s %d</th>" % (layout, seed)
                                         for layout, _, seed in cells)
            + "</tr>"]
    for r in table:
        row = ["<tr><td>%s<br>%s edges<br>subdivide=%s<br>%s points</td>"
               % (html.escape(r["map"]), r["edges"], r["subdivide"], r["points"])]
        for layout, i, seed in cells:
            t, c = r[layout][i]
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
