"""ehita.py testid: ala, tile'ide hinnang ja võõra indeksi kaitse. GPU-d ega võrku pole vaja.

  python tests/test_ehita.py
"""
import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ehita  # noqa: E402
from geosearch import grid  # noqa: E402


def args(**kw):
    return Namespace(**{"eesti": False, "bbox": None, "koht": None, "raadius": 15, **kw})


def exits(f, *a):
    try:
        f(*a)
    except SystemExit:
        return True
    return False


def test_area_around_point():
    box = ehita.area(args(koht=(58.38, 26.72), raadius=15))
    x, y = grid.wgs_to_lest(58.38, 26.72)
    assert box[2] - box[0] == 30000 and box[3] - box[1] == 30000
    assert abs((box[0] + box[2]) / 2 - x) <= 1 and abs((box[1] + box[3]) / 2 - y) <= 1


def test_area_is_clipped_to_estonia():
    ex0, ey0, ex1, ey1 = grid.EST_BBOX
    box = ehita.area(args(bbox=(ex0 - 50000, ey0 + 1000, ex0 + 20000, ey0 + 9000)))
    assert box == [float(ex0), float(ey0 + 1000), float(ex0 + 20000), float(ey0 + 9000)]
    assert ehita.area(args(eesti=True)) == list(grid.EST_BBOX)


def test_area_outside_estonia_stops():
    assert exits(ehita.area, args(koht=(48.85, 2.35), raadius=5))  # Pariis
    assert exits(ehita.area, args(bbox=(0, 0, 1000, 1000)))


def test_tile_estimate():
    box = [650000.0, 6470000.0, 652000.0, 6472000.0]
    r0, r1, c0, c1 = grid.tile_range(11, box)
    assert ehita.tile_estimate(11, box) == (r1 - r0 + 1) * (c1 - c0 + 1)
    est = list(grid.EST_BBOX)
    r0, r1, c0, c1 = grid.tile_range(12, est)
    assert ehita.tile_estimate(12, est) == round((r1 - r0 + 1) * (c1 - c0 + 1) * 0.5)
    assert ehita.tile_estimate(13, box) > ehita.tile_estimate(12, box) > ehita.tile_estimate(11, box)


def test_index_state_and_other_area():
    box = [650000.0, 6470000.0, 652000.0, 6472000.0]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        assert ehita.index_state(out, box) is None
        (out / "build_args.json").write_text(json.dumps({"bbox": box}))
        (out / "progress.txt").write_text("3")
        assert ehita.index_state(out, box) == "pooleli"
        (out / "vecs.npy").write_bytes(b"")
        assert ehita.index_state(out, box) == "valmis"
        assert exits(ehita.index_state, out, [650000.0, 6470000.0, 660000.0, 6480000.0])


def test_bad_tempo_stops_before_anything_runs():
    argv = sys.argv
    try:
        sys.argv = ["ehita.py", "--koht", "58.38", "26.72", "--tempo", "0"]
        assert exits(ehita.main)
    finally:
        sys.argv = argv


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} testi läbitud")
