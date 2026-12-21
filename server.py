"""Uus veebiliides: kaart üle kogu akna, kärpimine lehel, päringupilt läbipaistvalt kaardi peal.

  python server.py                 # http://127.0.0.1:7861
  python server.py --port 8000

Töötab ainult sinu arvutis (127.0.0.1). Päringupilte ega tulemusi kettale ei salvestata.
Leht ise on web/index.html, siin on ainult API ja otsingujärjekord.
"""
import argparse
import io
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from geosearch import grid, tiles
from geosearch.locate import (LOW_COVERAGE, MIN_INLIERS, STABLE_SHIFTS, STRONG_INLIERS, Locator, footprint,
                              match_status, pick_level, unstable)
from search import match_image, place_info, trim_borders

WEB = Path(__file__).resolve().parent / "web"
MAX_UPLOAD = 40 * 1024 * 1024
MIN_SIDE = 64      # väiksema pildi pealt pole midagi otsida
KEEP_JOBS = 10     # mitu viimast otsingut mälus hoida
N_RESULTS = 10     # mitu kandidaati lehele saata
THUMB_PX = 320
COVER_CELL = 1000  # indekseeritud ala joonistatakse 1 km ruutude täpsusega
STATUS = {"vaste": "sure", "nõrk": "weak"}  # locate.match_status -> lehe olek


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, q, north_up, n_verify):
        self.id = uuid.uuid4().hex
        self.q, self.north_up, self.n_verify = q, north_up, n_verify
        self.state = "queued"  # queued | running | done | cancelled | error
        self.done = self.total = self.best = 0
        self.points = None     # kõigi kandidaatide keskpunktid [lat, lon], kaardile
        self.result = None
        self.images = {}       # nimi -> JPEG baidid
        self.cancel = False


JOBS: "OrderedDict[str, Job]" = OrderedDict()
COVERAGE = {"km2": 0, "outer": [], "holes": []}
ENGINE = {"state": "loading", "windows": 0, "detail": ""}
LOC = None
worker = ThreadPoolExecutor(1)  # GPU on üks: mudelite laadimine ja otsingud käivad järjest
lock = threading.Lock()


# ---------------------------------------------------------------- otsitav ala

def cover_mask(metas, cell):
    """Akende keskpunktid -> ruudustik (1 = ruudus on mõni aken) ja selle vasak-ülemine nurk (x0, y1)."""
    xy = np.concatenate([m[:, :2] for m in metas])
    x0 = xy[:, 0].min() // cell * cell - cell      # üks tühi ruut ümber, et piirjoon oleks kinnine
    y1 = xy[:, 1].max() // cell * cell + 2 * cell
    w = int((xy[:, 0].max() - x0) // cell) + 2
    h = int((y1 - xy[:, 1].min()) // cell) + 2

    mask = np.zeros((h, w), np.uint8)
    mask[((y1 - xy[:, 1]) // cell).astype(int), ((xy[:, 0] - x0) // cell).astype(int)] = 1
    return mask, x0, y1


def coverage(metas, cell=COVER_CELL):
    """Indekseeritud ala akende keskpunktide järgi: km², välispiirid ja augud (nt järved) [[lat, lon], ...]."""
    mask, x0, y1 = cover_mask(metas, cell)
    out = dict(km2=int(mask.sum()) * (cell / 1000) ** 2, outer=[], holes=[])

    # Iga ruut 4 × 4 pikslina. Piirjoon läbib ruutude servapiksleid (asukoht ruudus 0 või 3),
    # need viiakse ruudu servale: 0 -> ruudu algus, 3 -> ruudu lõpp.
    big = np.pad(np.kron(mask, np.ones((4, 4), np.uint8)), 1)

    def edge(c):
        return (c - 1) // 4 + ((c - 1) % 4 >= 2)

    lines, tree = cv2.findContours(big, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for line, (*_, parent) in zip(lines, tree[0]):
        if len(line) < 3:
            continue
        ring = [latlon(x0 + edge(px) * cell, y1 - edge(py) * cell) for px, py in line[:, 0]]
        out["holes" if parent >= 0 else "outer"].append(ring)
    return out


def load_engine():
    global LOC
    try:
        LOC = Locator()
        metas = [LOC.M] + ([LOC.SM] if LOC.SM is not None else [])
        COVERAGE.update(coverage(metas))
        ENGINE.update(state="ready", windows=sum(len(m) for m in metas))
        print(f"Valmis: {ENGINE['windows']} akent", flush=True)
    except Exception as e:  # noqa: BLE001  (leht näitab põhjust, server jääb püsti)
        missing = not (tiles.DATA_DIR / "index_pyr" / "vecs.npy").exists()
        ENGINE.update(state="no_index" if missing else "error", detail=str(e))
        print(f"Mootori laadimine ebaõnnestus: {e!r}", flush=True)


# ---------------------------------------------------------------- otsing

def jpeg(im, quality=88, max_side=None):
    im = im if isinstance(im, Image.Image) else Image.fromarray(im)
    if max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality)
    return b.getvalue()


def latlon(x, y):
    return [round(v, 7) for v in grid.lest_to_wgs(float(x), float(y))]


def window_result(m):
    """Kandidaat, millel usaldusväärset sobitust pole: näitame otsinguakent, mitte teisendust."""
    x, y, s = map(float, m)
    h = s / 2
    z = pick_level(s)
    mos, (x0, y0), r = tiles.mosaic(z, (x - h, y - h, x + h, y + h))
    c, t, n = int((x - h - x0) / r), int((y0 - y - h) / r), int(s / r)  # veerg, rida, külg pikslites
    quad = [latlon(x + dx * h, y + dy * h) for dx, dy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    return x, y, quad, mos[t:t + n, c:c + n]


def describe(job, v, m, rank, sim, i):
    """Üks kandidaat lehe jaoks; ortofoto pisipilt läheb job.images alla."""
    status = match_status(v)
    out = dict(status=status, inliers=v["inliers"] if v else 0, rank=rank + 1, sim=round(float(sim), 3),
               window=round(float(m[2])), kind="large" if LOC.last_kinds[rank] == "aken" else "small")

    if status:
        x, y = v["x"], v["y"]
        out["quad"] = [latlon(*p) for p in footprint(v)]

        # ortofoto täpselt päringupildi raamis ja asendis
        h, w = v["q"].shape[:2]
        thumb = cv2.warpAffine(v["mos"], v["A"], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

        mpp = v["m_per_px_query"]
        qh, qw = job.q.shape[:2]
        out.update(width_m=round(qw * mpp), height_m=round(qh * mpp), m_per_px=round(mpp, 3),
                   rotation=round(v["rot"], 1), same_place=v["same_place"],
                   coverage=round(v["coverage"], 3), low_coverage=v["coverage"] < LOW_COVERAGE,
                   stable=v.get("stable"), unstable=unstable(v))
    else:
        x, y, out["quad"], thumb = window_result(m)

    job.images[f"cand{i}.jpg"] = jpeg(thumb, 85, THUMB_PX)
    lat, lon = latlon(x, y)
    out.update(lat=lat, lon=lon, x=round(float(x)), y=round(float(y)))
    return out


def shown_candidates(results, cands):
    """Lehele: kontrollitud kandidaadid punktide järgi; kui ükski ei andnud punkte, vektorotsingu järjekorras.
    -> [(tulemus või None, akna meta, koht vektorotsingus, sarnasus)]"""
    if results:
        return [(v, cands[v["rank"]][0], v["rank"], v["sim"]) for v in results[:N_RESULTS]]
    return [(None, m, k, s) for k, (m, s) in enumerate(cands[:N_RESULTS])]


def run(job):
    if job.cancel:
        job.state = "cancelled"
        return
    job.state = "running"

    def progress(i, n, best):
        if job.cancel:
            raise Cancelled
        if job.points is None:
            job.points = [latlon(c[0][0], c[0][1]) for c in LOC.last_candidates]
        job.done, job.total, job.best = i, n, best

    try:
        t0 = time.time()
        results = LOC.locate(job.q, rotations=not job.north_up, n_verify=job.n_verify, progress=progress)
        dt = time.time() - t0
        cands = LOC.last_candidates

        items = shown_candidates(results, cands)
        out = [describe(job, v, m, k, s, i) for i, (v, m, k, s) in enumerate(items)]
        status = out[0]["status"] if out else None
        if status:
            job.images["match.jpg"] = jpeg(match_image(results[0]))
        for c in out:
            c["status"] = STATUS.get(c["status"])

        job.result = dict(status=STATUS.get(status, "none"), seconds=round(dt, 1),
                          checked=job.done + 1, total=len(cands), candidates=out,
                          min_points=MIN_INLIERS, strong_points=STRONG_INLIERS, shifts=len(STABLE_SHIFTS))
        job.state = "done"
    except Cancelled:
        job.state = "cancelled"
    except Exception as e:  # noqa: BLE001
        print(f"Otsing ebaõnnestus: {e!r}", flush=True)
        job.state, job.result = "error", dict(detail=str(e))


# ---------------------------------------------------------------- API

app = FastAPI(title="GeoLocEST", docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def same_origin(request: Request, call_next):
    """Teised veebilehed ei saa brauseri kaudu siinset otsingut käivitada."""
    origin = request.headers.get("origin")
    if request.method == "POST" and origin and urlparse(origin).netloc != request.headers.get("host"):
        return JSONResponse({"detail": "bad_origin"}, 403)
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"  # pärast uuendust ei jää brauserisse vana leht
    return response


@app.get("/api/engine")
def engine():
    return ENGINE


@app.get("/api/coverage")
def index_coverage():
    return COVERAGE


@app.post("/api/search")
def search(image: UploadFile = File(...), north_up: bool = Form(True), n_verify: int = Form(150)):
    if ENGINE["state"] != "ready":
        raise HTTPException(503, "engine_" + ENGINE["state"])
    raw = image.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "too_large")
    try:
        q = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "not_image") from None
    q = trim_borders(q)
    if min(q.shape[:2]) < MIN_SIDE:
        raise HTTPException(400, "too_small")
    job = Job(q, north_up, int(np.clip(n_verify, 20, 400)))
    job.images["query.jpg"] = jpeg(q, 90)
    with lock:
        JOBS[job.id] = job
        while len(JOBS) > KEEP_JOBS:
            JOBS.popitem(last=False)[1].cancel = True
    worker.submit(run, job)
    return {"id": job.id}


def get_job(job_id):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "no_job")
    return job


@app.get("/api/jobs/{job_id}")
def job_state(job_id: str, points: bool = False):
    j = get_job(job_id)
    out = dict(state=j.state, done=j.done, total=j.total, best=j.best, has_points=j.points is not None)
    if points:
        out["points"] = j.points
    if j.state in ("done", "error"):
        out["result"] = j.result
    return out


@app.post("/api/jobs/{job_id}/cancel")
def job_cancel(job_id: str):
    get_job(job_id).cancel = True
    return {"ok": True}


@app.get("/api/jobs/{job_id}/{name}")
def job_image(job_id: str, name: str):
    data = get_job(job_id).images.get(name)
    if data is None:
        raise HTTPException(404, "no_image")
    return Response(data, media_type="image/jpeg")


@app.get("/api/place")
def place(lat: float, lon: float):
    return place_info(lat, lon)


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/", StaticFiles(directory=WEB), name="web")


def main():
    ap = argparse.ArgumentParser(description="GeoLocEST veebiliides (ainult selles arvutis)")
    ap.add_argument("--port", type=int, default=7861)
    a = ap.parse_args()
    print(f"Ava brauseris http://127.0.0.1:{a.port}  (mudelid laevad taustal)", flush=True)
    worker.submit(load_engine)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
