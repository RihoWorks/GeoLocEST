"""Ehitab otsinguindeksi algusest lõpuni: laeb Maa- ja Ruumiameti ortofoto tile'id ja arvutab vektorid.

  python ehita.py --koht 58.38 26.72 --raadius 15     # Tartu ümbrus, hea algus
  python ehita.py --bbox 640000 6460000 680000 6490000   # ristkülik, L-EST97
  python ehita.py --eesti                             # kogu Eesti
  python ehita.py --eesti --ilma-vaikesteta           # ilma 125 m akendeta (vt allpool)

Tile'id tulevad avalikust tasuta teenusest, seepärast on tempo piiratud (--tempo, vaikimisi 25 tile'i/s)
ja suuremaid alasid laetakse ainult töövälisel ajal (E-R 18-8 ja nädalavahetusel, Eesti aeg), nagu
teenuse kasutustingimused nõuavad. Juba laetud tile'e uuesti ei küsita. Vali ainult ala, mida vajad.
Katkestatud ehitus jätkub sama käsuga. --ilma-vaikesteta jätab ära taseme 13: neli korda vähem tile'e, aga alla ~200 m laiusega
piltide leidmine on nõrgem.

Uuema ortofoto jaoks tee uus indeks teise kausta (enne käsku GEOSEARCH_DATA=<kaust>).
Vektorite arvutamiseks on vaja NVIDIA videokaarti.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from geosearch import grid, tiles

ROOT = Path(__file__).resolve().parent
TILE_KB = {11: 15, 12: 13, 13: 13}  # keskmine tile'i suurus kettal
# tase, akende küljed pikslites, indeksi kaust, PCA (repos kaasas), eelmine tase katvuse jaoks
STEPS = [(11, (256, 512, 1024), "index_pyr", "pyr_pca.npz", None),
         (12, (256, 512), "index_l12_pyr", "pyr_pca.npz", None),
         (13, (256,), "index_l13_pyr", "pyr_pca13.npz", 12)]


def area(a):
    if a.eesti:
        return list(grid.EST_BBOX)
    if a.bbox:
        x0, y0, x1, y1 = a.bbox
    else:
        x, y = grid.wgs_to_lest(*a.koht)
        r = a.raadius * 1000
        x0, y0, x1, y1 = x - r, y - r, x + r, y + r
    ex0, ey0, ex1, ey1 = grid.EST_BBOX
    box = [float(round(v)) for v in (max(x0, ex0), max(y0, ey0), min(x1, ex1), min(y1, ey1))]
    if box[0] >= box[2] or box[1] >= box[3]:
        sys.exit("Ala on väljaspool Eestit. --koht võtab laiuskraadi ja pikkuskraadi, "
                 "--bbox L-EST97 meetrid (XMIN YMIN XMAX YMAX).")
    return box


def tile_estimate(z, bbox):
    """Tile'ide arv ülempiirina: kogu Eesti ristkülikust on katvusega ligi pool."""
    r0, r1, c0, c1 = grid.tile_range(z, bbox)
    n = (r1 - r0 + 1) * (c1 - c0 + 1)
    return round(n * 0.5) if bbox == list(grid.EST_BBOX) else n


def index_state(out, bbox):
    """'valmis' | 'pooleli' | None; teise alaga indeksit üle ei kirjutata."""
    args = out / "build_args.json"
    done, partial = (out / "vecs.npy").exists(), (out / "progress.txt").exists()
    if (done or partial) and args.exists():
        old = json.loads(args.read_text())["bbox"]
        if [float(v) for v in old] != bbox:
            sys.exit(f"{out} on tehtud teise ala jaoks ({old}).\nVali uue ala jaoks teine andmekaust: "
                     "määra enne käsku keskkonnamuutuja GEOSEARCH_DATA.")
    return "valmis" if done else "pooleli" if partial else None


def run(*args):
    print(f"\n== {' '.join(map(str, args))}", flush=True)
    code = subprocess.run([sys.executable, "-u", *map(str, args)], cwd=ROOT).returncode
    if code:
        sys.exit(f"\nSamm katkes (kood {code}). Sama käsk jätkab poolelijäänud kohast.")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--koht", type=float, nargs=2, metavar=("LAIUS", "PIKKUS"),
                   help="ala keskpunkt, WGS84 kraadid")
    g.add_argument("--bbox", type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                   help="ala L-EST97-s")
    g.add_argument("--eesti", action="store_true", help="kogu Eesti")
    ap.add_argument("--raadius", type=float, default=15, help="km, koos --koht valikuga (vaikimisi 15)")
    ap.add_argument("--ilma-vaikesteta", action="store_true", help="jäta 125 m aknad (tase 13) ära")
    ap.add_argument("--tempo", type=float, default=tiles.MAX_RATE, help="kõige rohkem tile'e sekundis")
    ap.add_argument("--jah", action="store_true", help="ära küsi kinnitust")
    a = ap.parse_args()
    if a.tempo <= 0:
        ap.error("--tempo peab olema positiivne")
    return a


def duration(seconds):
    h = seconds / 3600
    return f"{h:.0f} h" if h >= 2 else f"{h * 60:.0f} min"


def print_plan(todo, bbox, rate):
    """Hinnang: tile'ide arv, kettaruum ja aeg. Tagastab tile'ide arvu."""
    n = {s[0]: tile_estimate(s[0], bbox) for s, _ in todo}
    total = sum(n.values())
    gb = sum(k * TILE_KB[z] for z, k in n.items()) / 1e6
    count = f"{total:,}".replace(",", " ")
    print(f"Tile'e kõige rohkem ~{count} (~{gb:.1f} GB), tempoga {rate:g}/s kuni {duration(total / rate)}. "
          "Juba laetud tile'e uuesti ei küsita.")
    if total >= 2000 and tiles.seconds_to_off_hours(tiles.estonian_now()):
        print("Praegu on tööaeg: suurem allalaadimine algab kell 18 (teenuse kasutustingimused).")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = parse_args()
    bbox = area(a)

    # sammud, mis on veel tegemata (valmis indeksid jäetakse vahele)
    steps = [s for s in STEPS if not (a.ilma_vaikesteta and s[0] == 13)]
    todo = [(s, index_state(tiles.DATA_DIR / s[2], bbox)) for s in steps]
    todo = [(s, state) for s, state in todo if state != "valmis"]
    print(f"Ala: {(bbox[2] - bbox[0]) / 1000:.0f} × {(bbox[3] - bbox[1]) / 1000:.0f} km, "
          f"andmed: {tiles.DATA_DIR}")
    if not todo:
        print("Kõik indeksid on selle ala jaoks valmis. Käivita: python server.py")
        return

    print_plan(todo, bbox, a.tempo)
    import torch
    if not torch.cuda.is_available():
        sys.exit("NVIDIA videokaarti (CUDA) ei leitud, ilma selleta indeksit ehitada ei saa.")
    if not a.jah and input("Alustan? [j/E] ").strip().lower() not in ("j", "jah"):
        return

    # iga tase: tile'id alla, siis vektorid
    box = [f"{v:.0f}" for v in bbox]
    for (z, windows, name, pca, parent), state in todo:
        parent_args = ["--parent-level", parent] if parent else []
        resume_args = ["--resume"] if state == "pooleli" else []
        run("download.py", "--level", z, "--bbox", *box, "--rate", a.tempo, *parent_args)
        run("build_index.py", "--level", z, "--bbox", *box, "--windows", *windows,
            "--pca", ROOT / "pca" / pca, "--out", tiles.DATA_DIR / name, *resume_args)
    print("\nValmis. Käivita: python server.py")


if __name__ == "__main__":
    main()
