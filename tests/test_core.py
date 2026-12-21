"""Kiired testid ilma GPU ja andmeteta.

  python tests/test_core.py          # või: python -m pytest tests
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from geosearch import grid  # noqa: E402
from geosearch.locate import check_same_pca, coverage, dedupe, match_status, merge_same_place, truth_rank, unrotate, weak_note  # noqa: E402


def test_wgs_lest_round_trip():
    for lat, lon in [(58.3780, 26.7250), (59.4370, 24.7530), (57.7881, 23.2584)]:
        x, y = grid.wgs_to_lest(lat, lon)
        la, lo = grid.lest_to_wgs(x, y)
        assert abs(la - lat) < 1e-7 and abs(lo - lon) < 1e-7


def test_tartu_lest_coordinates():
    # Tartu raekoja plats on L-EST97-s umbes x=659 000, y=6 474 000
    x, y = grid.wgs_to_lest(58.3800, 26.7225)
    assert 655_000 < x < 663_000 and 6_470_000 < y < 6_478_000


def test_tile_of_is_inside_tile():
    for z in (9, 11, 12, 13):
        x, y = 600_123.4, 6_500_456.7
        r, c = grid.tile_of(z, x, y)
        x0, y0 = grid.tile_origin(z, r, c)  # ülemine vasak nurk
        assert x0 <= x < x0 + grid.tile_m(z) and y0 - grid.tile_m(z) < y <= y0


def test_unrotate_maps_back_to_original_query():
    h, w = 40, 60
    q = np.zeros((h, w, 3), np.uint8)
    q[5, 50] = 255  # piksli (x=50, y=5) keskpunkt on (50.5, 5.5)
    for k in range(4):
        qr = np.rot90(q, k)
        y, x = np.argwhere(qr[..., 0])[0]
        pt = np.array([[x + 0.5, y + 0.5]])
        A = np.array([[2.0, 0, 7], [0, 2.0, 9]])
        m = unrotate(dict(q=qr, A=A.copy(), pts_a=pt.copy(), rot=0.0), k)
        assert np.array_equal(m["q"], q)
        assert np.allclose(m["pts_a"], [[50.5, 5.5]])
        assert np.allclose(m["A"] @ [50.5, 5.5, 1], A @ [*pt[0], 1])  # sama koht kaardil


def test_fetch_waits_when_server_is_busy():
    import tempfile
    from geosearch import tiles

    class Resp:
        def __init__(self, code, headers=None):
            self.status_code, self.headers, self.content = code, headers or {}, b"\xff\xd8" + bytes(2000)

    class Session:
        answers = [Resp(429, {"Retry-After": "120"}), Resp(200)]

        def get(self, url, timeout):
            return self.answers.pop(0)

    pauses, saved = [], (tiles.TILE_DIR, tiles._session, tiles.throttle.pause)
    s = Session()
    with tempfile.TemporaryDirectory() as d:
        tiles.TILE_DIR, tiles._session, tiles.throttle.pause = Path(d), lambda: s, pauses.append
        try:
            assert tiles.fetch(12, 1, 1)
        finally:
            tiles.TILE_DIR, tiles._session, tiles.throttle.pause = saved
    assert pauses == [120]


def test_bulk_download_waits_for_off_hours():
    from datetime import datetime
    from geosearch.tiles import seconds_to_off_hours as left
    assert left(datetime(2026, 12, 21, 13, 30)) == 4.5 * 3600  # esmaspäev
    assert left(datetime(2026, 12, 21, 18, 0)) == left(datetime(2026, 12, 21, 7, 59)) == 0
    assert left(datetime(2026, 12, 19, 13, 0)) == 0  # laupäev


def test_dedupe_drops_neighbours():
    meta = np.array([[0, 0, 500], [100, 0, 500], [1000, 0, 500], [0, 260, 500]], float)
    keep = dedupe(meta, [0.9, 0.8, 0.7, 0.6], n=10)
    assert [tuple(m[:2]) for m, _ in keep] == [(0, 0), (1000, 0), (0, 260)]


def test_dedupe_limit_and_extra():
    meta = np.array([[i * 1000, 0, 500] for i in range(5)], float)
    keep = dedupe(meta, np.arange(5)[::-1], n=3, extra=[3, 2, 1, 0, 0])
    assert len(keep) == 3 and keep[0][2] == 3


def test_truth_rank():
    cands = [(np.array([0, 0, 500.0]), 0.9), (np.array([5000, 0, 500.0]), 0.8)]
    assert truth_rank(cands, 5100, 0) == 2
    assert truth_rank(cands, 0, 300) == 1           # 300 < 0,75 * 500
    assert truth_rank(cands, 0, 400) is None        # 400 > 0,75 * 500


def test_coverage():
    q = np.zeros((100, 200, 3), np.uint8)
    full = dict(q=q, pts_a=np.array([[0, 0], [200, 0], [200, 100], [0, 100]], float))
    line = dict(q=q, pts_a=np.array([[0, 50], [100, 51], [200, 50]], float))
    assert abs(coverage(full) - 1.0) < 1e-6
    assert coverage(line) < 0.01
    assert coverage(dict(q=q, pts_a=np.zeros((2, 2)))) == 0.0


def test_match_status():
    assert match_status(None) is None
    assert match_status(dict(inliers=10, coverage=0.9)) is None
    assert match_status(dict(inliers=30, coverage=0.05)) == "nõrk"
    assert match_status(dict(inliers=45, coverage=0.40)) == "nõrk"
    assert match_status(dict(inliers=50, coverage=0.01)) == "vaste"
    assert "koondunud" in weak_note(dict(inliers=30, coverage=0.05))
    assert "koondunud" not in weak_note(dict(inliers=30, coverage=0.40))
    # stabiilsuse kontroll: kindel punktide arv, aga ei püsinud nihutatud lõikudega -> nõrk + hoiatus
    assert match_status(dict(inliers=58, coverage=0.07, stable=2)) == "nõrk"
    assert match_status(dict(inliers=58, coverage=0.07, stable=4)) == "vaste"
    assert "Ebakindel" in weak_note(dict(inliers=58, coverage=0.07, stable=2))


def test_merge_same_place():
    r = [dict(x=0, y=0, size=250, inliers=90), dict(x=0.5, y=0.3, size=125, inliers=85),
         dict(x=5000, y=0, size=250, inliers=20), dict(x=100, y=0, size=250, inliers=15)]
    out = merge_same_place(r)
    assert [v["inliers"] for v in out] == [90, 20, 15]
    assert out[0]["same_place"] == 2


def test_check_same_pca():
    import tempfile
    d = Path(tempfile.mkdtemp())
    a = dict(mu=np.zeros(4), E=np.eye(4)[:, :2], ev=np.ones(2))
    np.savez(d / "a.npz", **a)
    np.savez(d / "b.npz", **a)
    np.savez(d / "c.npz", **dict(a, ev=np.array([1.0, 2.0])))
    check_same_pca([d / "a.npz", d / "b.npz"])  # sama sisu: korras
    try:
        check_same_pca([d / "a.npz", d / "c.npz"])
        assert False, "erinev PCA pidi andma vea"
    except ValueError:
        pass


def test_lora_merge():
    import torch
    from geosearch.lora import LoRALinear
    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 6)
    lo = LoRALinear(lin, rank=2, alpha=4)
    torch.nn.init.normal_(lo.B)  # vaikimisi B = 0, adapter tühi
    x = torch.randn(3, 8)
    y = lo(x).detach()
    assert torch.allclose(lo.merged()(x), y, atol=1e-5)


def test_read_model():
    import json
    import tempfile
    from geosearch.locate import read_model, write_model_json
    root = Path(tempfile.mkdtemp())
    ad = root / "a.pt"
    ad.write_bytes(b"adapter-1")
    d1, d2, d3, d4 = (root / n for n in ("i1", "i2", "i3", "i4"))
    for d in (d1, d2, d3, d4):
        d.mkdir()
    write_model_json(d1, "base", ad)
    write_model_json(d2, "base", ad)
    write_model_json(d3, "base", None)
    assert read_model([d1, d2]) == d1 / "adapter.pt"
    assert read_model([d3, d4]) is None  # alusmudel / model.json puudub
    try:
        read_model([d1, d3])
        assert False, "eri mudeliga indeksid pidid andma vea"
    except ValueError:
        pass
    (d2 / "adapter.pt").write_bytes(b"muudetud")
    try:
        read_model([d2])
        assert False, "vale kontrollsumma pidi andma vea"
    except ValueError:
        pass
    assert json.loads((d1 / "model.json").read_text())["adapter"] == "adapter.pt"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} testi läbitud")
