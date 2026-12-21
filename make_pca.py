"""Püramiidi (4608 -> 512) ja veerandite (768 -> 256) PCA + whitening juhuslike akende peal.

Aknad võetakse otse ortofoto tile'idest (sama tasemed, akna suurused ja filtrid kui build_index.py),
nii et PCA ei sõltu ühestki testvalimist. Valikud:
  --balance K   tasakaalustatud valim: võetakse 3× rohkem kandidaate, rühmitatakse DINOv2 CLS-vektori
                järgi K rühmaks (k-means) ja igast rühmast võrdselt; nii on linnad, rannad, rabad jms
                esindatud võrdsemalt kui ühtlases valimis, kus enamik on mets ja põld
  --exclude F   CSV (x;y;raadius_m L-EST97-s): need alad jäetakse välja, kui samu kohti kasutatakse
                hiljem hindamiseks (lekkimise vältimine)

  python make_pca.py                               # -> data/pca/pyr_pca.npz, data/pca/quad_pca_256w.npz
  python make_pca.py --balance 32 --out data/pca_balanced
  python make_pca.py --levels 13 --pyr-dim 256 --no-quad --out data/pca13
                                                   # taseme 13 125 m aknad (asendavad veerandeid)
"""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from build_index import MAX_EMPTY, MIN_STD, WINDOWS_PX
from geosearch import grid, tiles
from geosearch.embed import Embedder

LEVELS = {11: WINDOWS_PX, 12: (256, 512), 13: (256,)}  # samad aknad kui indeksites (ehita.py)
LEVEL_SHARE = {11: 0.21, 12: 0.79}                     # akende osakaal indeksis (~1 vs ~3,7 milj.)
PYR_DIM, QUAD_DIM = 512, 256


# ---------------------------------------------------------------- juhuslikud aknad

def pick_level(rng, share):
    """Tase osakaalude järgi, nt {11: 0.21, 12: 0.79}."""
    u = rng.random()
    for z, w in share.items():
        u -= w
        if u < 0:
            return z
    return z


def random_window(rng, share, exclude):
    """Juhuslik aken (tase, külg pikslites, keskpunkt) või None, kui see jääb välja jäetud alale."""
    z = pick_level(rng, share)
    px = rng.choice(LEVELS[z])
    size = px * grid.res(z)

    x0, y0, x1, y1 = grid.EST_BBOX
    x = rng.uniform(x0 + size, x1 - size)
    y = rng.uniform(y0 + size, y1 - size)

    if any(np.hypot(x - ex, y - ey) < r + size / 2 for ex, ey, r in exclude):
        return None
    return z, px, x, y


def read_window(z, px, x, y):
    """Akna pikslid kettal olevatest tile'idest või None, kui see ei läbiks build_index.py filtreid."""
    r, c = grid.tile_of(z, x, y)
    if not tiles.is_cached(z, r, c) or tiles.load(z, r, c) is None:  # meri / väljaspool katvust
        return None

    half = px * grid.res(z) / 2
    img, (ox, oy), res = tiles.mosaic(z, (x - half, y - half, x + half, y + half), download=False)
    c0 = int((x - half - ox) / res)
    r0 = int((oy - (y + half)) / res)
    win = img[r0:r0 + px, c0:c0 + px]

    if win.shape[:2] != (px, px):
        return None
    if (win.sum(2) == 0).mean() >= MAX_EMPTY:  # liiga palju tühja ala
        return None
    if win.mean(2).std() <= MIN_STD:           # ühtlane pind, nt avavesi
        return None
    return np.ascontiguousarray(win)


def sample_parts(emb, n, rng, exclude, batch=128, share=LEVEL_SHARE):
    """n juhuslikku akent -> püramiidi osad kujul (n, 6, 768).

    Aknad teisendatakse vektoriteks kohe partiide kaupa: mälus hoitakse ainult osi (~9 KB akna
    kohta), mitte pilte (2 km aken on 1024 × 1024 px)."""
    parts, buf = [], []
    done = tries = 0

    while done < n:
        tries += 1
        w = random_window(rng, share, exclude)
        win = read_window(*w) if w else None
        if win is None:
            continue

        buf.append(win)
        done += 1
        if len(buf) == batch or done == n:
            parts.append(emb.parts(emb._forward(buf)).half())
            buf = []
        if done % 5000 == 0:
            print(f"  {done:,} akent ({tries:,} katset)", flush=True)

    return torch.cat(parts).float()


# ---------------------------------------------------------------- tasakaalustamine ja PCA

def kmeans_balance(P, n, k, rng, iters=25):
    """CLS-vektorite k-means; igast rühmast kuni n // k akent (puudujääk täidetakse juhuslikult)."""
    X = P[:, 0]
    g = torch.Generator(device=X.device).manual_seed(rng.randrange(1 << 30))
    C = X[torch.randperm(len(X), generator=g, device=X.device)[:k]].clone()

    for _ in range(iters):
        lab = (X @ C.T).argmax(1)
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = F.normalize(X[m].mean(0), dim=-1)

    lab = (X @ C.T).argmax(1).cpu().numpy()
    sizes = np.bincount(lab, minlength=k)
    pick = []
    for j in range(k):
        idx = list(np.where(lab == j)[0])
        rng.shuffle(idx)
        pick += idx[:n // k]

    chosen = set(pick)
    rest = [i for i in range(len(X)) if i not in chosen]
    rng.shuffle(rest)
    pick += rest[:n - len(pick)]

    print(f"  k-means: {k} rühma, suurused min {sizes.min()} / mediaan {int(np.median(sizes))} "
          f"/ max {sizes.max()}", flush=True)
    return np.array(pick)


def fit(V, dim):
    """PCA: keskmine, esimesed dim omavektorit ja -väärtust ning seletatud osa."""
    mu = V.mean(0)
    ev, E = torch.linalg.eigh((V - mu).T @ (V - mu) / (len(V) - 1))
    ev, E = ev.flip(0), E.flip(1)  # suuremad ette
    return mu, E[:, :dim].contiguous(), ev[:dim], float(ev[:dim].sum() / ev.sum())


def save(path, mu, E, ev, **extra):
    np.savez(path, mu=mu.cpu().numpy(), E=E.cpu().numpy(), ev=ev.cpu().numpy(), **extra)


# ---------------------------------------------------------------- käsurida

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60_000, help="akende arv PCA jaoks")
    ap.add_argument("--balance", type=int, default=0, help="tasakaalustatud valim K rühmast (0 = ühtlane)")
    ap.add_argument("--exclude", help="CSV x;y;raadius_m (L-EST97)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(tiles.DATA_DIR / "pca"))
    ap.add_argument("--adapter", help="peenhäälestuse LoRA-adapter (PCA peab olema sama mudeliga kui indeks)")
    ap.add_argument("--levels", type=int, nargs="+", default=[11, 12], help="tasemed (vaikimisi 11 ja 12)")
    ap.add_argument("--pyr-dim", type=int, default=PYR_DIM, help="püramiidi PCA mõõtmed")
    ap.add_argument("--no-quad", action="store_true", help="veerandite PCA-d ei arvutata")
    return ap.parse_args()


def read_exclude(path):
    if not path:
        return []
    with open(path) as f:
        return [(float(x), float(y), float(r)) for x, y, r, *_ in csv.reader(f, delimiter=";")]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = parse_args()
    rng = random.Random(a.seed)
    t = time.time()

    # 1. juhuslikud aknad; tasakaalustamiseks 3× rohkem, millest valitakse
    pool = a.n * 3 if a.balance else a.n
    if set(a.levels) == {11, 12}:
        share = LEVEL_SHARE
    else:
        share = {z: 1 / len(a.levels) for z in a.levels}
    print(f"võtan {pool:,} juhuslikku akent (tile'id peavad olema alla laetud: download.py)", flush=True)
    P = sample_parts(Embedder(adapter=a.adapter), pool, rng, read_exclude(a.exclude), share=share)

    if a.balance:
        keep = kmeans_balance(P, a.n, a.balance, rng)
        P = P[torch.from_numpy(keep).to(P.device)]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 2. püramiidi PCA
    mu, E, ev, expl = fit(Embedder.pyramid_raw(P), a.pyr_dim)
    save(out / "pyr_pca.npz", mu, E, ev)
    print(f"püramiid: {len(P):,} akent, {a.pyr_dim} komponenti seletab {100 * expl:.1f}%", flush=True)

    # 3. veerandite PCA (vanem väikeste piltide otsing; tase 13 on selle asendanud)
    if not a.no_quad:
        quads = P[:, 2:].reshape(-1, P.shape[-1])  # veerandid on juba normeeritud
        mu, E, ev, expl = fit(quads, QUAD_DIM)
        save(out / "quad_pca_256w.npz", mu, E, ev, white=True)
        print(f"veerandid: {len(quads):,}, {QUAD_DIM} komponenti seletab {100 * expl:.1f}%", flush=True)

    print(f"-> {out}  ({(time.time() - t) / 60:.1f} min)")


if __name__ == "__main__":
    main()
