"""server.py testid: API kontrollid, otsingujärjekord ja otsitava ala piir. Mudeleid ega indeksit ei laeta.

  python tests/test_server.py      # vajab teeki httpx (FastAPI TestClient)
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import server  # noqa: E402
from geosearch import grid  # noqa: E402

try:
    from fastapi.testclient import TestClient
except ImportError:  # httpx puudub
    TestClient = None


class Queue:
    """Asendab GPU töölise: otsinguid ei käivitata, ainult jäetakse meelde."""
    def __init__(self):
        self.jobs = []

    def submit(self, fn, job):
        self.jobs.append(job)


def setup(state="ready"):
    server.ENGINE.update(state=state, windows=0, detail="")
    server.JOBS.clear()
    server.worker = Queue()
    return TestClient(server.app)


def image(w=200, h=150, fmt="PNG"):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (h, w, 3), np.uint8)).save(buf, fmt)
    return {"image": ("pilt.png", buf.getvalue())}


def test_coverage_outline_and_hole():
    # 5 × 5 km ruut 250 m sammuga aknakeskmetega, keskel 2 × 2 km auk (nt järv)
    x0, y0 = 650000, 6470000
    c = np.arange(125, 5000, 250)
    xs, ys = np.meshgrid(x0 + c, y0 + c)
    keep = ~((xs >= x0 + 2000) & (xs < x0 + 4000) & (ys >= y0 + 2000) & (ys < y0 + 4000))
    meta = np.stack([xs[keep], ys[keep], np.full(keep.sum(), 250.0)], 1)
    cov = server.coverage([meta[: len(meta) // 2], meta[len(meta) // 2:]])
    assert cov["km2"] == 21
    assert len(cov["outer"]) == 1 and len(cov["holes"]) == 1
    def corners(ring):  # tagasi L-EST97 meetritesse, 1 m täpsusega
        return sorted({tuple(round(v) for v in grid.wgs_to_lest(*p)) for p in ring})

    def square(a, b):
        return sorted({(x0 + i, y0 + j) for i in (a, b) for j in (a, b)})

    assert corners(cov["outer"][0]) == square(0, 5000)  # piir käib ruutude servi pidi
    assert corners(cov["holes"][0]) == square(2000, 4000)


def test_other_sites_cannot_start_search():
    c = setup("loading")
    assert c.post("/api/search", files=image(), headers={"origin": "https://muu.example"}).status_code == 403
    assert c.post("/api/search", files=image(), headers={"origin": "http://testserver"}).status_code == 503


def test_search_checks_the_upload():
    c = setup()
    assert c.post("/api/search", files={"image": ("x.png", b"pole pilt")}).json()["detail"] == "not_image"
    assert c.post("/api/search", files=image(40, 40)).json()["detail"] == "too_small"
    limit = server.MAX_UPLOAD
    try:
        server.MAX_UPLOAD = 100
        assert c.post("/api/search", files=image()).status_code == 413
    finally:
        server.MAX_UPLOAD = limit
    assert server.worker.jobs == []


def test_job_lifecycle():
    c = setup()
    r = c.post("/api/search", files=image(), data={"north_up": "false", "n_verify": "9999"})
    job_id = r.json()["id"]
    job = server.worker.jobs[0]
    assert (job.north_up, job.n_verify) == (False, 400)
    assert c.get(f"/api/jobs/{job_id}").json()["state"] == "queued"
    img = c.get(f"/api/jobs/{job_id}/query.jpg")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert c.get(f"/api/jobs/{job_id}/puudub.jpg").status_code == 404
    assert c.get("/api/jobs/puudub").status_code == 404
    assert c.post(f"/api/jobs/{job_id}/cancel").json() == {"ok": True}
    server.run(job)  # tühistatud otsing ei puuduta mudelit
    assert c.get(f"/api/jobs/{job_id}").json()["state"] == "cancelled"


def test_old_jobs_are_dropped_and_cancelled():
    c = setup()
    ids = [c.post("/api/search", files=image()).json()["id"] for _ in range(server.KEEP_JOBS + 2)]
    assert list(server.JOBS) == ids[2:]
    assert [j.cancel for j in server.worker.jobs[:3]] == [True, True, False]
    assert c.get(f"/api/jobs/{ids[0]}").status_code == 404


def test_engine_coverage_and_cache_headers():
    c = setup("loading")
    assert c.get("/api/engine").json()["state"] == "loading"
    assert set(c.get("/api/coverage").json()) == {"km2", "outer", "holes"}
    page = c.get("/")
    assert page.status_code == 200 and page.headers["cache-control"] == "no-cache"
    assert "cache-control" not in c.get("/api/engine").headers


if __name__ == "__main__":
    if TestClient is None:
        print("vahele: teek httpx puudub (pip install httpx)")
        sys.exit(0)
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} testi läbitud")
