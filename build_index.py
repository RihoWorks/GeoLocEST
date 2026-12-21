"""Koostab otsinguindeksi: libisevad aknad mitmes mõõtkavas -> DINOv2 vektorid.

  python build_index.py                         # kogu Eesti
  python build_index.py --bbox ... --out data/index_test
  python build_index.py --pca pca/pyr_pca.npz --out data/index_pyr   # püramiid + PCA 512 (docs/TEHNIKA.md 4. osa)
  python build_index.py --level 12 --windows 256 512 --pca pca/pyr_pca.npz \\
      --quad-pca data/quad_pca_256w.npz --out data/index_l12_pyr    # + veerandid (sügavam zoom)

Vektorid kirjutatakse plokkhaaval kettale; --resume jätkab katkenud koostamist (sama tulemus bitt-täpselt).
"""
import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from geosearch import grid, tiles
from geosearch.embed import INPUT_PX, Embedder
from geosearch.locate import write_model_json

BLOCK = 32                     # ploki tuum tile'ides
WINDOWS_PX = (256, 512, 1024)  # vaikimisi akna küljed pikslites (tasemel 11: ~0.5, 1, 2 km); samm = pool akent
MAX_EMPTY = 0.3                # lubatud tühja (kattuvuseta) ala osakaal aknas
MIN_STD = 6.0                  # ühtlase pinnaga (avavesi) aknad jäetakse välja
BATCH = 256
CHUNK = 500_000                # .part -> .npy teisendus nii mitme rea kaupa


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=11)
    ap.add_argument("--bbox", type=float, nargs=4, default=grid.EST_BBOX)
    ap.add_argument("--out", default=str(tiles.DATA_DIR / "index"))
    ap.add_argument("--windows", type=int, nargs="+", default=WINDOWS_PX, help="akende küljed pikslites")
    ap.add_argument("--resume", action="store_true", help="jätka katkenud koostamist")
    ap.add_argument("--stride", type=float, default=0.5, help="akende samm akna laiuse osana")
    ap.add_argument("--pca", help="püramiidi PCA fail (make_pca.py); kopeeritakse indeksi kausta")
    ap.add_argument("--quad-pca", help="veerandite PCA fail (make_pca.py); salvestab ka veerandid")
    ap.add_argument("--adapter", help="peenhäälestuse LoRA-adapter; kopeeritakse indeksi kausta (model.json)")
    a = ap.parse_args()
    if a.quad_pca and not a.pca:
        raise SystemExit("--quad-pca vajab ka --pca (püramiidi indeksit)")
    return a


# ---------------------------------------------------------------- plokid ja aknad

def load_block(z, r0, c0, nr, nc, pool):
    """nr × nc tile'i üheks pildiks; None, kui ühtegi tile'i pole (meri)."""
    T = grid.TILE_PX
    img = np.zeros((nr * T, nc * T, 3), np.uint8)
    keys = [(r, c) for r in range(r0, r0 + nr) for c in range(c0, c0 + nc)]
    any_tile = False
    for (r, c), t in zip(keys, pool.map(lambda k: tiles.load(z, *k), keys)):
        if t is not None:
            img[(r - r0) * T:(r - r0 + 1) * T, (c - c0) * T:(c - c0 + 1) * T] = t
            any_tile = True
    return img if any_tile else None


def good_windows(g, w, s):
    """Akende (rida, veerg) ploki tuumas, mis pole liiga tühjad ega ühtlased (avavesi)."""
    empty = (g.sum(0) == 0).float()[None, None]
    gray = g.float().mean(0)[None, None]

    empty_share = F.avg_pool2d(empty, w, s)[0, 0]
    m1 = F.avg_pool2d(gray, w, s)[0, 0]
    m2 = F.avg_pool2d(gray * gray, w, s)[0, 0]
    std = (m2 - m1 * m1).clamp(min=0).sqrt()

    n = (BLOCK * grid.TILE_PX - 1) // s + 1  # aknad, mille nurk on tuumas
    ok = (empty_share[:n, :n] < MAX_EMPTY) & (std[:n, :n] > MIN_STD)
    iy, ix = torch.nonzero(ok, as_tuple=True)
    return iy.tolist(), ix.tolist()


def embed_block(emb, img, z, br, bc, windows, fv, fm, stride=0.5, fq=None):
    """Lõikab plokist aknad, arvutab vektorid ja kirjutab need faili. Tagastab akende arvu."""
    res = grid.res(z)
    x0, y0 = grid.tile_origin(z, br, bc)
    g = torch.from_numpy(img).cuda().permute(2, 0, 1)  # 3 × H × W uint8
    nb = 0

    for w in windows:
        s = int(w * stride)
        iy, ix = good_windows(g, w, s)

        for k in range(0, len(iy), BATCH):
            crops = torch.stack([g[:, y * s:y * s + w, x * s:x * s + w]
                                 for y, x in zip(iy[k:k + BATCH], ix[k:k + BATCH])])
            if w != INPUT_PX:
                crops = F.interpolate(crops.float(), (INPUT_PX, INPUT_PX), mode="bilinear",
                                      antialias=True, align_corners=False)
            if fq is None:
                fv.write(emb(crops).tobytes())
            else:
                f = emb.features(crops)
                fv.write(f["vec"].tobytes())
                fq.write(f["quads"].tobytes())

        # metainfo: akna keskpunkt (x, y) L-EST97-s ja laius meetrites
        cx = x0 + (np.array(ix) * s + w / 2) * res
        cy = y0 - (np.array(iy) * s + w / 2) * res
        fm.write(np.stack([cx, cy, np.full(len(ix), w * res)], 1).astype(np.float32).tobytes())
        nb += len(ix)
    return nb


# ---------------------------------------------------------------- failid ja jätkamine

class Parts:
    """Plokkhaaval kirjutatavad toorfailid. progress.txt = "<viimane valmis plokk> <ridu kokku>"."""

    def __init__(self, out, emb):
        self.out = out
        self.vecs = out / "vecs.f16.part"
        self.meta = out / "meta.f32.part"
        self.quads = out / "quads.f16.part"  # veerandid (N, 4, quad_dim), ainult --quad-pca korral
        self.progress = out / "progress.txt"
        self.cfg_path = out / "build_args.json"
        self.dim, self.quad_dim = emb.dim, emb.quad_dim

    def row_sizes(self):
        rows = [(self.vecs, self.dim * 2), (self.meta, 3 * 4)]
        if self.quad_dim:
            rows.append((self.quads, 4 * self.quad_dim * 2))
        return rows

    def start(self, cfg, resume):
        """Tagastab (esimene tegemata plokk, olemasolevate akende arv)."""
        if resume and self.progress.exists():
            old = json.loads(self.cfg_path.read_text()) if self.cfg_path.exists() else None
            if old != cfg:
                raise SystemExit(f"--resume: parameetrid erinevad eelmisest käivitusest\n"
                                 f"  enne: {old}\n  nüüd: {cfg}")
            done, n = map(int, self.progress.read_text().split())
            for f, row in self.row_sizes():  # lõika poolikud kirjed ära
                with open(f, "r+b") as fh:
                    fh.truncate(n * row)
            print(f"jätkan plokist {done + 2}, olemas {n} akent")
            return done + 1, n

        for f in (self.vecs, self.meta, self.quads, self.progress):
            f.unlink(missing_ok=True)
        self.cfg_path.write_text(json.dumps(cfg))
        return 0, 0

    def open(self):
        self.fv = open(self.vecs, "ab")
        self.fm = open(self.meta, "ab")
        self.fq = open(self.quads, "ab") if self.quad_dim else None

    def checkpoint(self, block, n):
        for f in (self.fv, self.fm, self.fq):
            if f:
                f.flush()
        self.progress.write_text(f"{block} {n}")

    def finish(self, n):
        """.part -> .npy (tükkhaaval, ilma kogu massiivi mällu laadimata)."""
        for f in (self.fv, self.fm, self.fq):
            if f:
                f.close()

        to_npy(self.vecs, self.out / "vecs.npy", (n, self.dim))
        np.save(self.out / "meta.npy", np.fromfile(self.meta, dtype=np.float32).reshape(n, 3))
        if self.quad_dim:
            to_npy(self.quads, self.out / "quads.npy", (n, 4, self.quad_dim))
            self.quads.unlink()
        for f in (self.vecs, self.meta, self.progress):
            f.unlink()


def to_npy(src_path, dst_path, shape):
    dst = np.lib.format.open_memmap(dst_path, mode="w+", dtype=np.float16, shape=shape)
    src = np.memmap(src_path, dtype=np.float16, mode="r", shape=shape)
    for i in range(0, shape[0], CHUNK):
        dst[i:i + CHUNK] = src[i:i + CHUNK]
    dst.flush()
    del dst, src


# ---------------------------------------------------------------- põhiprogramm

def main():
    a = parse_args()
    z, windows = a.level, a.windows
    res = grid.res(z)
    pad = -(-max(windows) // grid.TILE_PX)  # tile'e tuuma ümber, et suurimad aknad ära mahuks
    r0, r1, c0, c1 = grid.tile_range(z, a.bbox)
    blocks = [(r, c) for r in range(r0, r1 + 1, BLOCK) for c in range(c0, c1 + 1, BLOCK)]
    print(f"tase {z} ({res:.2f} m/px), {len(blocks)} plokki, aknad {[round(w * res) for w in windows]} m")

    # mudel ja selle identiteet indeksi kaustas (Locator arvutab päringu sama PCA-ga)
    emb = Embedder(pca=a.pca, quad_pca=a.quad_pca, adapter=a.adapter)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.pca:
        shutil.copyfile(a.pca, out / "pca.npz")
    if a.quad_pca:
        shutil.copyfile(a.quad_pca, out / "quad_pca.npz")
    write_model_json(out, emb.model.name_or_path, a.adapter)

    cfg = dict(level=z, bbox=list(a.bbox), windows=list(windows), stride=a.stride,
               model=emb.model.name_or_path, pca=a.pca, dim=emb.dim, quad_pca=a.quad_pca,
               quad_dim=emb.quad_dim, adapter=a.adapter)
    parts = Parts(out, emb)
    start, n = parts.start(cfg, a.resume)
    parts.open()

    pool = ThreadPoolExecutor(8)      # tile'ide dekodeerimine
    prefetch = ThreadPoolExecutor(1)  # järgmine plokk laeb GPU töö ajal
    side = BLOCK + pad
    todo = list(enumerate(blocks))[start:]
    t0 = time.time()

    nxt = prefetch.submit(load_block, z, *todo[0][1], side, side, pool) if todo else None
    for j, (bi, (br, bc)) in enumerate(todo):
        img = nxt.result()
        if j + 1 < len(todo):
            nxt = prefetch.submit(load_block, z, *todo[j + 1][1], side, side, pool)

        if img is not None:
            nb = embed_block(emb, img, z, br, bc, windows, parts.fv, parts.fm, a.stride, parts.fq)
            n += nb
            el = time.time() - t0
            left = el / (j + 1) * (len(todo) - j - 1)
            print(f"  plokk {bi + 1}/{len(blocks)}: +{nb} akent, kokku {n}  "
                  f"({el / 60:.1f} min, ~{left / 60:.1f} min jäänud)", flush=True)
        parts.checkpoint(bi, n)

    parts.finish(n)
    print(f"Salvestatud {n} vektorit -> {out}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
