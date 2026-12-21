"""Koostab otsinguindeksi: libisevad aknad mitmes mõõtkavas -> DINOv2 vektorid.

  python build_index.py                         # kogu Eesti
  python build_index.py --bbox ... --out data/index_test
  python build_index.py --pca pca/pyr_pca.npz --out data/index_pyr   # püramiid + PCA 512 (docs/TEHNIKA.md 4. osa)
  python build_index.py --level 12 --windows 256 512 --pca pca/pyr_pca.npz       --quad-pca data/quad_pca_256w.npz --out data/index_l12_pyr   # + veerandid (sügavam zoom)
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

BLOCK = 32            # ploki tuum plaatides
WINDOWS_PX = (256, 512, 1024)  # vaikimisi akna küljed pikslites (tasemel 11: ~0.5, 1, 2 km); samm = pool akent
MAX_EMPTY = 0.3       # lubatud tühja (kattuvuseta) ala osakaal aknas
MIN_STD = 6.0         # ühtlase pinnaga (avavesi) aknad jäetakse välja
BATCH = 256


def load_block(z, r0, c0, nr, nc, pool):
    T = grid.TILE_PX
    img = np.zeros((nr * T, nc * T, 3), np.uint8)
    keys = [(r, c) for r in range(r0, r0 + nr) for c in range(c0, c0 + nc)]
    any_tile = False
    for (r, c), t in zip(keys, pool.map(lambda k: tiles.load(z, *k), keys)):
        if t is not None:
            img[(r - r0) * T:(r - r0 + 1) * T, (c - c0) * T:(c - c0 + 1) * T] = t
            any_tile = True
    return img if any_tile else None


def main():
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
    z = a.level
    T = grid.TILE_PX
    windows = a.windows
    pad = -(-max(windows) // T)  # plaate tuuma ümber, et suurimad aknad ära mahuks
    res = grid.res(z)
    r0, r1, c0, c1 = grid.tile_range(z, a.bbox)
    blocks = [(r, c) for r in range(r0, r1 + 1, BLOCK) for c in range(c0, c1 + 1, BLOCK)]
    print(f"tase {z} ({res:.2f} m/px), {len(blocks)} plokki, aknad {[round(w * res) for w in windows]} m")

    if a.quad_pca and not a.pca:
        raise SystemExit("--quad-pca vajab ka --pca (püramiidi indeksit)")
    emb = Embedder(pca=a.pca, quad_pca=a.quad_pca, adapter=a.adapter)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.pca:
        shutil.copyfile(a.pca, out / "pca.npz")  # Locator arvutab päringu sama PCA-ga
    if a.quad_pca:
        shutil.copyfile(a.quad_pca, out / "quad_pca.npz")
    write_model_json(out, emb.model.name_or_path, a.adapter)
    # vektorid ja metainfo kirjutatakse plokkhaaval kettale (mitte mällu),
    # progress.txt = "<viimane valmis plokk> <ridu kokku>", et katkestuse järel saaks jätkata
    vpart, mpart, prog = out / "vecs.f16.part", out / "meta.f32.part", out / "progress.txt"
    qpart = out / "quads.f16.part"  # veerandid (N, 4, quad_dim), ainult --quad-pca korral
    cfg_path = out / "build_args.json"
    cfg = dict(level=z, bbox=list(a.bbox), windows=list(windows), stride=a.stride, model=emb.model.name_or_path,
               pca=a.pca, dim=emb.dim, quad_pca=a.quad_pca, quad_dim=emb.quad_dim, adapter=a.adapter)
    start, n = 0, 0
    if a.resume and prog.exists():
        old = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
        if old != cfg:
            raise SystemExit(f"--resume: parameetrid erinevad eelmisest käivitusest\n  enne: {old}\n  nüüd: {cfg}")
        done, n = map(int, prog.read_text().split())
        start = done + 1
        parts = [(vpart, emb.dim * 2), (mpart, 3 * 4)] + ([(qpart, 4 * emb.quad_dim * 2)] if emb.quad_dim else [])
        for f, row in parts:  # lõika poolikud kirjed ära
            with open(f, "r+b") as fh:
                fh.truncate(n * row)
        print(f"jätkan plokist {start + 1}, olemas {n} akent")
    else:
        for f in (vpart, mpart, qpart, prog):
            f.unlink(missing_ok=True)
        cfg_path.write_text(json.dumps(cfg))
    fv, fm = open(vpart, "ab"), open(mpart, "ab")
    fq = open(qpart, "ab") if emb.quad_dim else None

    pool = ThreadPoolExecutor(8)      # plaatide dekodeerimine
    prefetch = ThreadPoolExecutor(1)  # järgmine plokk laeb GPU töö ajal
    t0 = time.time()
    todo = list(enumerate(blocks))[start:]
    nxt = prefetch.submit(load_block, z, *todo[0][1], BLOCK + pad, BLOCK + pad, pool) if todo else None
    for j, (bi, (br, bc)) in enumerate(todo):
        img = nxt.result()
        if j + 1 < len(todo):
            nxt = prefetch.submit(load_block, z, *todo[j + 1][1], BLOCK + pad, BLOCK + pad, pool)
        if img is not None:
            nb = embed_block(emb, img, z, br, bc, windows, fv, fm, a.stride, fq)
            n += nb
            el = time.time() - t0
            print(f"  plokk {bi + 1}/{len(blocks)}: +{nb} akent, kokku {n}  "
                  f"({el / 60:.1f} min, ~{el / (j + 1) * (len(todo) - j - 1) / 60:.1f} min jäänud)", flush=True)
        fv.flush(), fm.flush()
        if fq:
            fq.flush()
        prog.write_text(f"{bi} {n}")
    fv.close(), fm.close()
    if fq:
        fq.close()

    # .part -> .npy (tükkhaaval, ilma kogu massiivi mällu laadimata)
    V = np.lib.format.open_memmap(out / "vecs.npy", mode="w+", dtype=np.float16, shape=(n, emb.dim))
    src = np.memmap(vpart, dtype=np.float16, mode="r", shape=(n, emb.dim))
    for i in range(0, n, 500_000):
        V[i:i + 500_000] = src[i:i + 500_000]
    V.flush()
    del V, src
    np.save(out / "meta.npy", np.fromfile(mpart, dtype=np.float32).reshape(n, 3))
    if emb.quad_dim:
        Q = np.lib.format.open_memmap(out / "quads.npy", mode="w+", dtype=np.float16, shape=(n, 4, emb.quad_dim))
        src = np.memmap(qpart, dtype=np.float16, mode="r", shape=(n, 4, emb.quad_dim))
        for i in range(0, n, 500_000):
            Q[i:i + 500_000] = src[i:i + 500_000]
        Q.flush()
        del Q, src
        qpart.unlink()
    for f in (vpart, mpart, prog):
        f.unlink()
    print(f"Salvestatud {n} vektorit -> {out}  ({(time.time() - t0) / 60:.1f} min)")


def embed_block(emb, img, z, br, bc, windows, fv, fm, stride=0.5, fq=None):
    """Lõikab plokist aknad, arvutab vektorid ja kirjutab need faili. Tagastab akende arvu."""
    T = grid.TILE_PX
    res = grid.res(z)
    x0, y0 = grid.tile_origin(z, br, bc)
    g = torch.from_numpy(img).cuda().permute(2, 0, 1)  # 3xHxW uint8
    empty = (g.sum(0) == 0).float()[None, None]
    gray = g.float().mean(0)[None, None]
    core = BLOCK * T
    nb = 0
    for w in windows:
        s = int(w * stride)
        # akende kaupa: tühja ala osakaal ja heledusehajuvus
        ef = F.avg_pool2d(empty, w, s)[0, 0]
        m1 = F.avg_pool2d(gray, w, s)[0, 0]
        m2 = F.avg_pool2d(gray * gray, w, s)[0, 0]
        std = (m2 - m1 * m1).clamp(min=0).sqrt()
        ny, nx = (core - 1) // s + 1, (core - 1) // s + 1
        ok = (ef[:ny, :nx] < MAX_EMPTY) & (std[:ny, :nx] > MIN_STD)
        iy, ix = torch.nonzero(ok, as_tuple=True)
        iy, ix = iy.tolist(), ix.tolist()
        for k in range(0, len(iy), BATCH):
            crops = torch.stack([g[:, y * s:y * s + w, x * s:x * s + w] for y, x in zip(iy[k:k + BATCH], ix[k:k + BATCH])])
            if w != INPUT_PX:
                crops = F.interpolate(crops.float(), (INPUT_PX, INPUT_PX), mode="bilinear", antialias=True, align_corners=False)
            if fq is None:
                fv.write(emb(crops).tobytes())
            else:
                f = emb.features(crops)
                fv.write(f["vec"].tobytes())
                fq.write(f["quads"].tobytes())
        cx = x0 + (np.array(ix) * s + w / 2) * res
        cy = y0 - (np.array(iy) * s + w / 2) * res
        fm.write(np.stack([cx, cy, np.full(len(ix), w * res)], 1).astype(np.float32).tobytes())
        nb += len(ix)
    return nb

if __name__ == "__main__":
    main()
