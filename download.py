"""Laeb ortofoto plaadid kettale.

  python download.py                    # kogu Eesti, tase 11 (~2 m/px)
  python download.py --level 12 --bbox 640000 6460000 680000 6490000
  python download.py --level 13 --parent-level 12   # ainult juba laetud pildiga taseme 12 plaatide all

Tempo on piiratud (--rate, vaikimisi 25 tile'i/s). Kõike korraga teeb ehita.py.
"""
import argparse
import time

from geosearch import grid, tiles

COVER_LEVEL = 9  # 2 km ruudud; kattuvuseta kohad on siin juba tühjad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=11)
    ap.add_argument("--bbox", type=float, nargs=4, default=grid.EST_BBOX, metavar=("XMIN", "YMIN", "XMAX", "YMAX"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rate", type=float, default=tiles.MAX_RATE, help="kõige rohkem tile'e sekundis")
    ap.add_argument("--parent-level", type=int, help="katvus juba laetud taseme plaatidest (nt 12), mitte "
                    "taseme 9 ruutudest: mere ja kattuvuseta servade plaate ei küsita")
    ap.add_argument("--bulk-from", type=int, default=2000, help="nii mitme või enama puuduva tile'i korral laeb "
                    "ainult töövälisel ajal (teenuse kasutustingimused)")
    a = ap.parse_args()
    assert a.level >= COVER_LEVEL and a.rate > 0
    tiles.MAX_RATE = a.rate

    t0 = time.time()
    if a.parent_level:
        pl = a.parent_level
        assert COVER_LEVEL <= pl < a.level
        r0, r1, c0, c1 = grid.tile_range(pl, a.bbox)
        parents = [(pl, int(d.name), int(f.stem)) for d in (tiles.TILE_DIR / str(pl)).iterdir() if d.is_dir()
                   and r0 <= int(d.name) <= r1 for f in d.glob("*.jpg") if c0 <= int(f.stem) <= c1]
        print(f"Katvus: tase {pl}, pildiga {len(parents)} plaati ({time.time() - t0:.0f} s)")
    else:
        pl = COVER_LEVEL
        r0, r1, c0, c1 = grid.tile_range(COVER_LEVEL, a.bbox)
        keys = [(COVER_LEVEL, r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
        print(f"Katvus: tase {COVER_LEVEL}, {len(keys)} plaati")
        tiles.fetch_many(todo := [k for k in keys if not tiles.is_cached(*k)], a.workers, progress_every=2000,
                         off_hours=len(todo) >= a.bulk_from)
        parents = [k for k in keys if tiles.fetch(*k)]  # kõik on nüüd puhvris
        print(f"  pildiga: {len(parents)}  ({time.time() - t0:.0f} s)")

    f = 2 ** (a.level - pl)
    br0, br1, bc0, bc1 = grid.tile_range(a.level, a.bbox)
    keys = [(a.level, pr * f + i, pc * f + j)
            for _, pr, pc in parents for i in range(f) for j in range(f)]
    keys = [k for k in keys if br0 <= k[1] <= br1 and bc0 <= k[2] <= bc1]
    todo = [k for k in keys if not tiles.is_cached(*k)]
    print(f"Tase {a.level}: {len(keys)} plaati, puudu {len(todo)}")
    res = tiles.fetch_many(todo, a.workers, progress_every=5000, off_hours=len(todo) >= a.bulk_from)
    print(f"  valmis, pildiga {sum(res.values())}/{len(res)}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
