"""Mõõdab täpsust sünteetiliste päringutega: juhuslik koht, juhuslik ulatus,
teine eraldusvõime + värvi/JPEG moonutus. Vaste loetakse õigeks, kui viga < 100 m.

  python evaluate.py --n 50
"""
import argparse
import io
import math
import random
import time
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from geosearch import tiles
from geosearch.locate import TOP_VERIFY, Locator, match_status, truth_rank


def make_query(rng, M, min_ext=300):
    cx, cy, _ = M[rng.randrange(len(M))]
    cx += rng.uniform(-300, 300)
    cy += rng.uniform(-300, 300)
    ext = math.exp(rng.uniform(math.log(min_ext), math.log(2000)))      # päringu laius meetrites
    z = 13 if ext < 700 else 12                                      # indeksist erinev eraldusvõime
    aspect = rng.uniform(1.0, 1.5)
    w, h = ext, ext / aspect
    img, (x0, y0), r = tiles.mosaic(z, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    px, py = int((cx - w / 2 - x0) / r), int((y0 - (cy + h / 2)) / r)
    q = img[py:py + int(h / r), px:px + int(w / r)]
    if (q.sum(2) == 0).mean() > 0.2:
        return None
    im = Image.fromarray(q)
    if max(im.size) > 1400:
        im.thumbnail((1400, 1400))
    im = ImageEnhance.Color(im).enhance(rng.uniform(0.7, 1.3))
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.8, 1.2))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=rng.randint(40, 85))
    return np.asarray(Image.open(buf).convert("RGB")), cx, cy, ext


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-ext", type=float, default=300, help="väikseim päringu laius (m)")
    ap.add_argument("--index", nargs="+", help="indeksikaustad (vaikimisi kõik data/index*)")
    ap.add_argument("--verify", type=int, default=TOP_VERIFY, help="kontrollitavaid kandidaate")
    ap.add_argument("--log", required=True, help="tulemuste fail (.jsonl); olemasolevad päringud jäetakse vahele")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    log = Path(a.log)
    done = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()] if log.exists() else []
    if done:
        print(f"jätkan: {len(done)} päringut juba tehtud")
    loc = Locator(a.index)
    # testikohad alati taseme 11 indeksi akendest -> sama seemne korral samad kohad
    places = np.load(tiles.DATA_DIR / "index" / "meta.npy")
    t0 = time.time()
    i = 0
    with open(log, "a", encoding="utf-8") as f:
        while i < a.n:
            mq = make_query(rng, places, a.min_ext)  # sama rng jada ka jätkamisel
            if mq is None:
                continue
            i += 1
            if i <= len(done):
                continue
            q, cx, cy, ext = mq
            t = time.time()
            res = loc.locate(q, n_verify=a.verify)
            dt = time.time() - t
            top = res[0] if res and match_status(res[0]) is not None else None
            err = math.hypot(top["x"] - cx, top["y"] - cy) if top else None
            # mitmendal kohal oli õige koht vektorotsingus (None = polnud kandidaatide hulgas)
            crank = truth_rank(loc.last_candidates, cx, cy)
            r = dict(i=i, ext=round(ext), ok=err is not None and err < 100, err=err,
                     inliers=top["inliers"] if top else 0, cand_rank=crank, time=round(dt, 1))
            f.write(json.dumps(r) + "\n")
            f.flush()
            done.append(r)
            print(f"{i:3d}  laius {ext:5.0f} m  {'OK ' if r['ok'] else 'VALE'}  viga {err if err is not None else float('inf'):8.0f} m  "
                  f"inliers {r['inliers']:4d}  õige koht kandidaatide seas: {crank}  {dt:.1f} s", flush=True)
    summarize(done)
    print(f"kokku {(time.time() - t0) / 60:.1f} min")


def summarize(rows):
    ok = np.array([r["ok"] for r in rows])
    small = np.array([r["ext"] < 500 for r in rows])
    found = np.array([r["cand_rank"] is not None for r in rows])
    print(f"\nÕigeid: {ok.mean() * 100:.0f}% ({ok.sum()}/{len(ok)})   "
          f"alla 500 m: {ok[small].mean() * 100:.0f}% ({ok[small].sum()}/{small.sum()})   "
          f"500 m+: {ok[~small].mean() * 100:.0f}% ({ok[~small].sum()}/{(~small).sum()})")
    print(f"Õige koht kandidaatide seas: {found.mean() * 100:.0f}%   "
          f"keskmine aeg {np.mean([r['time'] for r in rows]):.1f} s")

if __name__ == "__main__":
    main()
