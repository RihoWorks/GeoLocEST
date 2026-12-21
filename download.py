"""Laeb ortofoto tile'id kettale.

  python download.py                    # kogu Eesti, tase 11 (~2 m/px)
  python download.py --level 12 --bbox 640000 6460000 680000 6490000
  python download.py --level 13 --parent-level 12   # ainult juba laetud pildiga taseme 12 tile'ide all

Tempo on piiratud (--rate, vaikimisi 25 tile'i/s). Kõike korraga teeb ehita.py.
"""
import argparse
import time

from geosearch import grid, tiles

COVER_LEVEL = 9  # 2 km ruudud; kattuvuseta kohad on siin juba tühjad


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=11)
    ap.add_argument("--bbox", type=float, nargs=4, default=grid.EST_BBOX,
                    metavar=("XMIN", "YMIN", "XMAX", "YMAX"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rate", type=float, default=tiles.MAX_RATE, help="kõige rohkem tile'e sekundis")
    ap.add_argument("--parent-level", type=int,
                    help="katvus juba laetud taseme tile'idest (nt 12), mitte taseme 9 ruutudest: "
                         "mere ja kattuvuseta servade tile'e ei küsita")
    ap.add_argument("--bulk-from", type=int, default=2000,
                    help="nii mitme või enama puuduva tile'i korral laeb ainult töövälisel ajal "
                         "(teenuse kasutustingimused)")
    a = ap.parse_args()
    assert a.level >= COVER_LEVEL and a.rate > 0
    return a


def cached_parents(level, bbox):
    """Juba kettal olevad pildiga tile'id tasemel level (bbox piires)."""
    r0, r1, c0, c1 = grid.tile_range(level, bbox)
    out = []
    for row_dir in (tiles.TILE_DIR / str(level)).iterdir():
        if not row_dir.is_dir() or not r0 <= int(row_dir.name) <= r1:
            continue
        out += [(level, int(row_dir.name), int(f.stem)) for f in row_dir.glob("*.jpg")
                if c0 <= int(f.stem) <= c1]
    return out


def coverage_parents(bbox, a, t0):
    """Taseme 9 (2 km) tile'id laetakse alla; alles jäävad need, kus on pilt."""
    r0, r1, c0, c1 = grid.tile_range(COVER_LEVEL, bbox)
    keys = [(COVER_LEVEL, r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    print(f"Katvus: tase {COVER_LEVEL}, {len(keys)} tile'i")

    todo = [k for k in keys if not tiles.is_cached(*k)]
    tiles.fetch_many(todo, a.workers, progress_every=2000, off_hours=len(todo) >= a.bulk_from)

    parents = [k for k in keys if tiles.fetch(*k)]  # kõik on nüüd puhvris
    print(f"  pildiga: {len(parents)}  ({time.time() - t0:.0f} s)")
    return parents


def children(parents, parent_level, level, bbox):
    """Tasemel level kõik tile'id, mis jäävad pildiga vanemate alla ja bbox-i piiresse."""
    f = 2 ** (level - parent_level)
    r0, r1, c0, c1 = grid.tile_range(level, bbox)
    keys = [(level, pr * f + i, pc * f + j) for _, pr, pc in parents for i in range(f) for j in range(f)]
    return [k for k in keys if r0 <= k[1] <= r1 and c0 <= k[2] <= c1]


def main():
    a = parse_args()
    tiles.MAX_RATE = a.rate
    t0 = time.time()

    # 1. kus on üldse pilt: juba laetud vanemtase või taseme 9 katvus
    if a.parent_level:
        parent_level = a.parent_level
        assert COVER_LEVEL <= parent_level < a.level
        parents = cached_parents(parent_level, a.bbox)
        print(f"Katvus: tase {parent_level}, pildiga {len(parents)} tile'i ({time.time() - t0:.0f} s)")
    else:
        parent_level = COVER_LEVEL
        parents = coverage_parents(a.bbox, a, t0)

    # 2. soovitud taseme tile'id ainult nende all
    keys = children(parents, parent_level, a.level, a.bbox)
    todo = [k for k in keys if not tiles.is_cached(*k)]
    print(f"Tase {a.level}: {len(keys)} tile'i, puudu {len(todo)}")

    res = tiles.fetch_many(todo, a.workers, progress_every=5000, off_hours=len(todo) >= a.bulk_from)
    print(f"  valmis, pildiga {sum(res.values())}/{len(res)}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
