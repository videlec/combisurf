r"""
Draw a fixed sample of random planar maps and write each into a file.

Usage, from the project root::

    sage -python extra/random_planar_sample.py FOLDER

The sample holds nine maps: three classes of ``planarmap`` (``-M1`` all
maps, ``-M3`` 3-connected maps, ``-Q1`` quartic maps), each at about 50, 500
and 2000 edges, drawn with one fixed seed. Each map is written into
``FOLDER/NAME.py`` (the folder is created if missing) as a comment giving the
arguments of ``random_planar_map``, then a line ``M = OrientedMap(...)``. The
file is read back and checked against the map and against the expected
numbers of vertices, edges and faces.

The maps are drawn by :func:`random_planar_map` of
``extra/random_planar_map.py``, which runs the program ``planarmap`` found at
the path ``PLANAR_MAP_BIN`` given in that file.
"""
import sys
from pathlib import Path

import sage.all  # noqa: F401

from combisurf import OrientedMap
from random_planar_map import random_planar_map

# The seed of ``planarmap`` for every map of the sample.
SEED = "-X1"

# Name, class argument, edges argument and expected (V, E, F): three classes
# of maps of ``planarmap`` at about 50, 500 and 2000 edges of the map.
# ``-E`` counts the edges of ``planarmap`` its own way: for ``-M1`` and
# ``-M3`` it is about twice the number E of edges of the map drawn, for
# ``-Q1`` it is E.
SAMPLE = [
    ("sample-M1-E100", "-M1", "-E100", (27, 50, 25)),
    ("sample-M1-E1000", "-M1", "-E1000", (250, 500, 252)),
    ("sample-M1-E4000", "-M1", "-E4000", (1027, 2000, 975)),
    ("sample-M3-E100", "-M3", "-E100", (21, 38, 19)),
    ("sample-M3-E1000", "-M3", "-E1000", (232, 469, 239)),
    ("sample-M3-E4000", "-M3", "-E4000", (973, 1944, 973)),
    ("sample-Q1-E50", "-Q1", "-E50", (25, 50, 27)),
    ("sample-Q1-E500", "-Q1", "-E500", (250, 500, 252)),
    ("sample-Q1-E2000", "-Q1", "-E2000", (1000, 2000, 1002)),
]


def main(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    bad = False
    for name, cls, edges, expected in SAMPLE:
        m = random_planar_map(cls, edges, SEED)
        path = folder / (name + ".py")
        path.write_text("# random_planar_map(%r, %r, %r)\nM = %r\n"
                        % (cls, edges, SEED, m))
        scope = {"OrientedMap": OrientedMap}
        exec(path.read_text(), scope)
        if scope["M"] != m:
            print(name, "ROUND TRIP FAILED")
            bad = True
            continue
        size = (m.num_vertices(), m.num_edges(), m.num_faces())
        if size != expected:
            print(name, "SIZE MISMATCH: expected", expected, "got", size)
            bad = True
            continue
        print(name, *size, "round trip ok")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
