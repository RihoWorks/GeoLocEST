"""Linnatest vanemate ortofotodega: kas otsing leiab linnapildi, mis on tehtud teisel aastal?

Iga juhusliku linnakoha kohta tehakse kolm päringut:
  praegune  - praegune ortofoto (sama mis indeksis) = kontroll
  2020      - Maa- ja Ruumiameti 'of2020asulad' (kevad, ~5 a vanem)
  2015      - Maa- ja Ruumiameti 'of2015asulad' (kevad, ~10 a vanem)

Jätkatav: iga tulemus kirjutatakse kohe --log faili ja korduskäivitus jätab tehtud päringud vahele.

  python evaluate_old.py --n 25 --log eval/linnad.jsonl
"""
import argparse
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from geosearch import grid, tiles
from geosearch.locate import Locator, match_status, truth_rank

WMS = "https://kaart.maaamet.ee/wms/ajalooline"
SOURCES = {"praegune": None, "2020": "of2020asulad", "2015": "of2015asulad"}
RES = 0.4  # päringupildi m/px

# linnaala: (nimi, lat, lon, raadius m)
CITIES = [
    ("Tallinn kesklinn", 59.4370, 24.7530, 2000), ("Tallinn Lasnamäe", 59.4330, 24.8500, 1500),
    ("Tallinn Mustamäe", 59.4050, 24.6800, 1200), ("Tartu", 58.3780, 26.7250, 2000),
    ("Narva", 59.3770, 28.1900, 1500), ("Pärnu", 58.3850, 24.5000, 1500),
    ("Kohtla-Järve", 59.3990, 27.2700, 1200), ("Viljandi", 58.3640, 25.5900, 1000),
    ("Rakvere", 59.3470, 26.3550, 1000), ("Maardu", 59.4760, 25.0200, 800),
    ("Kuressaare", 58.2500, 22.4850, 1000), ("Sillamäe", 59.3990, 27.7600, 800),
    ("Valga", 57.7760, 26.0450, 800), ("Võru", 57.8340, 27.0100, 900),
    ("Jõhvi", 59.3570, 27.4100, 800), ("Haapsalu", 58.9400, 23.5400, 800),
    ("Paide", 58.8860, 25.5570, 700), ("Keila", 59.3030, 24.4130, 700),
]


def make_samples(n, seed):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        name, lat, lon, rad = CITIES[i % len(CITIES)] if i < len(CITIES) else rng.choice(CITIES)
        x0, y0 = grid.wgs_to_lest(lat, lon)
        a, d = rng.uniform(0, 2 * math.pi), rad * math.sqrt(rng.random())
        ext = math.exp(rng.uniform(math.log(300), math.log(1000)))
        out.append(dict(id=i, city=name, x=x0 + d * math.cos(a), y=y0 + d * math.sin(a),
                        w=ext, h=ext / rng.uniform(1.0, 1.5)))
    return out


def fetch_wms(layer, s):
    x, y, w, h = s["x"], s["y"], s["w"], s["h"]
    W, H = int(w / RES), int(h / RES)
    p = dict(SERVICE="WMS", VERSION="1.1.1", REQUEST="GetMap", LAYERS=layer, STYLES="", SRS="EPSG:3301",
             BBOX=f"{x - w / 2},{y - h / 2},{x + w / 2},{y + h / 2}",
             WIDTH=W, HEIGHT=H, FORMAT="image/jpeg")

    for attempt in range(4):
        try:
            r = requests.get(WMS, params=p, timeout=90)
            if r.ok and r.headers.get("content-type", "").startswith("image"):
                return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def fetch_current(s):
    x, y, w, h = s["x"], s["y"], s["w"], s["h"]
    z = 13
    r = grid.res(z)
    img, (x0, y0), _ = tiles.mosaic(z, (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    px, py = int((x - w / 2 - x0) / r), int((y0 - (y + h / 2)) / r)
    return np.ascontiguousarray(img[py:py + int(h / r), px:px + int(w / r)])


def valid(img):
    """Kattuvuseta WMS vastus on ühtlane hall/valge; tühjad tile'id on mustad."""
    if img is None or min(img.shape[:2]) < 64:
        return False
    flat = (img.max(2).astype(int) - img.min(2) < 6) & ((img.mean(2) > 235) | (img.mean(2) < 5))
    return flat.mean() < 0.2 and img.std() > 12


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--log", required=True)
    return ap.parse_args()


def read_log(log):
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_one(loc, s, src, img):
    t = time.time()
    res = loc.locate(img)
    dt = time.time() - t

    top = res[0] if res and match_status(res[0]) is not None else None
    err = math.hypot(top["x"] - s["x"], top["y"] - s["y"]) if top else None
    crank = truth_rank(loc.last_candidates, s["x"], s["y"])
    return dict(id=s["id"], city=s["city"], source=src, ext=round(s["w"]), skipped=False,
                ok=err is not None and err < 100, err=err, inliers=top["inliers"] if top else 0,
                best_inliers=res[0]["inliers"] if res else 0, cand_rank=crank, time=round(dt, 1))


def print_row(s, src, r):
    head = f"{s['id']:3d} {src:8s} {s['city']:18s}"
    if r["skipped"]:
        print(f"{head} – pilti pole (kattuvus puudub)", flush=True)
    else:
        print(f"{head} {r['ext']:4d} m  {'OK ' if r['ok'] else 'VALE'}  punkte {r['best_inliers']:4d}  "
              f"kandidaat nr {r['cand_rank']}  {r['time']:.1f} s", flush=True)


def main():
    a = parse_args()
    log = Path(a.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    rows = read_log(log)
    done = {(r["id"], r["source"]) for r in rows}
    if done:
        print(f"jätkan: {len(done)} päringut juba tehtud")

    samples = make_samples(a.n, a.seed)
    loc = Locator()
    imgdir = log.parent / (log.stem + "_pildid")
    imgdir.mkdir(exist_ok=True)
    t0 = time.time()

    with open(log, "a", encoding="utf-8") as f:
        for s in samples:
            for src, layer in SOURCES.items():
                if (s["id"], src) in done:
                    continue
                img = fetch_current(s) if layer is None else fetch_wms(layer, s)
                if not valid(img):
                    r = dict(id=s["id"], city=s["city"], source=src, ext=round(s["w"]), skipped=True)
                else:
                    Image.fromarray(img).save(imgdir / f"{s['id']:03d}_{src}.jpg", quality=90)
                    r = evaluate_one(loc, s, src, img)

                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(r)
                print_row(s, src, r)

    summarize(rows)
    print(f"kokku {(time.time() - t0) / 60:.1f} min")


def summarize(rows):
    print()
    for src in SOURCES:
        rs = [r for r in rows if r["source"] == src and not r["skipped"]]
        if not rs:
            continue
        ok = sum(r["ok"] for r in rs)
        inc = sum(r["cand_rank"] is not None for r in rs)
        med = np.median([r["best_inliers"] for r in rs if r["ok"]] or [0])
        skipped = sum(r["source"] == src and r["skipped"] for r in rows)
        print(f"{src:9s} õigeid {ok}/{len(rs)} ({ok / len(rs) * 100:.0f}%)   "
              f"õige koht kandidaatide seas {inc}/{len(rs)}   "
              f"õigete punktide mediaan {med:.0f}   vahele jäetud {skipped}")


if __name__ == "__main__":
    main()
