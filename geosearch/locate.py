"""Otsingu tuum: vektorotsing indeksist + LightGlue kontroll."""
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from . import grid, tiles
from .device import DEVICE
from .embed import Embedder, _load_pca, _project
from .match import Matcher, similarity_params

# ---------------------------------------------------------------- kandidaatide eelarve

TOP_RETRIEVE = 1500  # vektorotsingu kandidaadid enne dubleerimise eemaldamist
TOP_VERIFY = 150     # mitu erinevat kohta kontrollida (kontroll on kindel: rohkem = parem, aga aeglasem)
TOP_QUAD = 50        # lisaks väikeste akende kandidaate (docs/TEHNIKA.md 4. osa)

# ---------------------------------------------------------------- vastuse hindamine

MIN_INLIERS = 25     # alla selle vastet ei näidata
STRONG_INLIERS = 50  # nii palju punkte -> kindel vaste; 25–49 on nõrk vaste märkusega „vaata üle“
LOW_COVERAGE = 0.15  # nõrga vaste märkuses: punktid koondunud väikesesse alasse
# Päris päringute testis olid kõik valevasted 25–45 punktiga, õigetest vastetest 94% on ≥ 50 punkti.
# Kate ei erista usaldusväärselt (üks valevaste kattega 38%), seega see on ainult märkuses, mitte
# otsustaja; vt docs/TEHNIKA.md 5. ja 7. osa.

# Stabiilsuse kontroll (docs/TEHNIKA.md 5. osa): kindel vaste kontrollitakse uuesti 8 nihutatud
# kaardilõiguga; kui see püsib (≥ MIN_INLIERS) vähem kui pooltes, näidatakse seda nõrgana hoiatusega.
# Arhiivis püsisid kõik 193 õiget kindlat vastet ≥ 4 / 8 korral, valevaste 0–2 / 8 korral. Midagi ei
# eemaldata: kasutaja otsustab kontrollpildi järgi.
STABLE_SHIFTS = ((0.3, 0), (0, 0.3), (-0.3, -0.2), (0.2, -0.3),
                 (-0.3, 0), (0, -0.3), (0.3, 0.2), (-0.2, 0.3))  # keskpunkti nihe akna laiustes
STABLE_MIN = 4

# ---------------------------------------------------------------- kontrolli variandid

VERIFY_SCALES = (1.0, 0.7, 1.4)  # päringu eeldatav laius akna laiuse suhtes
VERIFY_GOOD = 60                 # kui põhivariant annab nii palju punkte, teisi ei proovita


# ---------------------------------------------------------------- päring ja vaste

def query_variants(im, rotations):
    """Päringu keskmine ruut; rotations=True -> ka 90°, 180° ja 270° pööratud."""
    h, w = im.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    sq = im[top:top + s, left:left + s]

    out = [sq]
    if rotations:
        out += [np.ascontiguousarray(np.rot90(sq, k)) for k in (1, 2, 3)]
    return out


# pööramata pildi punkt -> np.rot90(pilt, k) punkt; w, h on pööramata pildi mõõdud
_ROT90 = {
    1: lambda w, h: [[0, 1, 0], [-1, 0, w]],
    2: lambda w, h: [[-1, 0, w], [0, -1, h]],
    3: lambda w, h: [[0, -1, h], [1, 0, 0]],
}


def unrotate(m, k):
    """Vaste, mis leiti päringuga np.rot90(q, k), tagasi pööramata päringu raamistikku (muudab m-i)."""
    k %= 4
    m["quarter"] = k
    if not k:
        return m

    q = np.ascontiguousarray(np.rot90(m["q"], -k))
    h, w = q.shape[:2]
    r = np.array(_ROT90[k](w, h), float)

    m["q"] = q
    m["A"] = m["A"] @ np.vstack([r, [0, 0, 1]])
    m["pts_a"] = (m["pts_a"] - r[:, 2]) @ r[:, :2]
    m["rot"] = similarity_params(m["A"])[1]
    return m


def coverage(m):
    """Ühtivate punktide kumera katte pindala päringupildi pindala suhtes (0..1)."""
    pts = m["pts_a"].astype(np.float32)
    if len(pts) < 3:
        return 0.0
    h, w = m["q"].shape[:2]
    return float(cv2.contourArea(cv2.convexHull(pts)) / (w * h))


def unstable(v):
    """Kindel punktide arv, aga vaste ei püsinud nihutatud kaardilõikudega (stabiilsuse kontroll)."""
    return v.get("stable") is not None and v["stable"] < STABLE_MIN


def match_status(v):
    """'vaste' (≥ 50 punkti ja stabiilne) | 'nõrk' (25–49 punkti või ebastabiilne, märkusega) | None."""
    if not v or v["inliers"] < MIN_INLIERS:
        return None
    if v["inliers"] >= STRONG_INLIERS and not unstable(v):
        return "vaste"
    return "nõrk"


def weak_note(v):
    """Nõrga vaste selgitus kasutajale."""
    if unstable(v):
        s = (f"Ebakindel vaste: {v['inliers']} ühtivat punkti, aga nihutatud kaardilõikudega püsis "
             f"vaste ainult {v['stable']} korral {len(STABLE_SHIFTS)}-st")
    else:
        s = f"Nõrk vaste: {v['inliers']} ühtivat punkti (kindel alates {STRONG_INLIERS})"

    if v["coverage"] < LOW_COVERAGE:
        s += f", punktid koondunud väikesesse alasse (kate {100 * v['coverage']:.0f}%)"
    return s + ". Testides on osa sellistest olnud valed: vaata kontrollpilt ja kaart üle."


def footprint(v):
    """Päringupildi nurgad L-EST97-s: vasak-ülemine, parem-ülemine, parem-alumine, vasak-alumine."""
    h, w = v["q"].shape[:2]
    ox, oy = v["mos_origin"]
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float).T
    pts = v["A"] @ corners
    return [(ox + px * v["res"], oy - py * v["res"]) for px, py in pts.T]


# ---------------------------------------------------------------- kandidaatide nimekiri

def merge_same_place(results):
    """Kontrollitud tulemused (punktide järjekorras) -> igast kohast ainult parim.

    Sama koht tuleb sageli mitme kandidaadi kaudu (aken, veerand, naaberaken eri mõõtkavas);
    õigete vastete leitud keskpunktid langevad siis kokku meetri täpsusega. Sama kohaks loetakse
    keskpunktid, mis on lähemal kui veerand väiksemast aknast. v["same_place"] = mitu kandidaati
    andis sama koha (nii saab usaldust võrrelda järgmise *teise* kohaga)."""
    out = []
    for v in results:
        for u in out:
            if math.hypot(v["x"] - u["x"], v["y"] - u["y"]) < 0.25 * min(v["size"], u["size"]):
                u["same_place"] += 1
                break
        else:
            v["same_place"] = 1
            out.append(v)
    return out


def dedupe(meta, scores, n, extra=None):
    """Kandidaatide dubleerimise eemaldus: aken jääb alles, kui ükski parem kandidaat pole lähemal
    kui pool akent (naaberaknad ja sama koha eri mõõtkavad annavad sarnase skoori).

    meta: read [x, y, akna_laius_m] skoori järjekorras; tagastab kuni n paari (meta, skoor)
    või kolmikut (meta, skoor, extra[i]), kui extra on antud."""
    def far(m, o):
        return math.hypot(m[0] - o[0], m[1] - o[1]) > 0.5 * max(m[2], o[2])

    keep = []
    for i, (m, s) in enumerate(zip(meta, scores)):
        if all(far(m, o[0]) for o in keep):
            keep.append((m, float(s)) if extra is None else (m, float(s), extra[i]))
            if len(keep) >= n:
                break
    return keep


def truth_rank(cands, x, y):
    """Õige koha (x, y) positsioon kandidaatide seas (1, 2, ...) või None. Õige = akna keskpunkt
    on lähemal kui 0,75 akna laiust (sama tingimus kõigis hindamistes)."""
    for k, (m, *_) in enumerate(cands):
        if math.hypot(m[0] - x, m[1] - y) < m[2] * 0.75:
            return k + 1
    return None


def pick_level(size_m):
    """Tase, kus akna laius on ~700 px."""
    target = size_m / 700
    return min(range(10, 14), key=lambda z: abs(math.log(grid.res(z) / target)))


# ---------------------------------------------------------------- indeksi laadimine

def _to_device(arrays, width, device, chunk, rows=lambda a: a):
    """Mälukaardistatud massiivid ühte float16 tensorisse seadmel, tükkidena, et RAM ei paisuks."""
    total = sum(len(rows(a[:1])) * len(a) for a in arrays)
    out = torch.empty((total, width), dtype=torch.float16, device=device)
    i = 0
    for a in arrays:
        for k in range(0, len(a), chunk):
            part = rows(torch.from_numpy(np.ascontiguousarray(a[k:k + chunk])))
            out[i:i + len(part)] = part.to(device)
            i += len(part)
    return out


def load_index(index_dirs, device=DEVICE, chunk=500_000):
    """Indeksikaustade vektorid seadmele (float16) ja metainfo [x, y, akna_laius_m] -> (V, M)."""
    vecs = [np.load(d / "vecs.npy", mmap_mode="r") for d in index_dirs]
    V = _to_device(vecs, vecs[0].shape[1], device, chunk)
    M = np.concatenate([np.load(d / "meta.npy") for d in index_dirs])
    return V, M


def quad_meta(meta):
    """Akende [x, y, laius] -> veerandite [x, y, laius/2], järjekord vasak-ülemine, parem-ülemine,
    vasak-alumine, parem-alumine (sama mis Embedder.features)."""
    off = np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]], np.float32)
    q = np.repeat(meta[:, None, :], 4, 1).astype(np.float32)
    q[:, :, :2] += off[None] * meta[:, None, 2:3] / 4
    q[:, :, 2] = meta[:, None, 2] / 2
    return q.reshape(-1, 3)


def load_quads(index_dirs, device=DEVICE, chunk=500_000):
    """Indeksikaustade veerandid (quads.npy) -> (QV (N*4, d) float16 seadmel, QM [x, y, laius]
    veerandi kohta) või (None, None), kui ühelgi kaustal veerandeid pole."""
    dirs = [d for d in index_dirs if (d / "quads.npy").exists()]
    if not dirs:
        return None, None

    qs = [np.load(d / "quads.npy", mmap_mode="r") for d in dirs]
    width = qs[0].shape[2]
    QV = _to_device(qs, width, device, chunk, rows=lambda t: t.reshape(-1, width))
    QM = np.concatenate([quad_meta(np.load(d / "meta.npy")) for d in dirs])
    return QV, QM


def write_model_json(index_dir, base, adapter=None):
    """Indeksi mudeli identiteet: alusmudel ja (kui on) adapteri koopia kaustas koos kontrollsummaga."""
    from .lora import adapter_id

    index_dir = Path(index_dir)
    rec = dict(base=base, adapter=None, adapter_id=None)
    if adapter:
        shutil.copyfile(adapter, index_dir / "adapter.pt")
        rec.update(adapter="adapter.pt", adapter_id=adapter_id(index_dir / "adapter.pt"))
    (index_dir / "model.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


def read_model(index_dirs):
    """Kõigi kaustade mudel peab olema sama (alusmudel + adapter); tagastab adapteri tee või None.

    model.json puudumine = alusmudel ilma adapterita (vanad indeksid). Eri mudeliga indeksite
    ühendamine või kontrollsumma mittevastavus katkestab laadimise."""
    from .lora import adapter_id

    recs = []
    for d in index_dirs:
        f = Path(d) / "model.json"
        r = json.loads(f.read_text(encoding="utf-8")) if f.exists() else dict(adapter=None, adapter_id=None)
        if r.get("adapter"):
            path = Path(d) / r["adapter"]
            if adapter_id(path) != r["adapter_id"]:
                raise ValueError(f"{path}: adapteri kontrollsumma ei vasta model.json-ile")
            r["path"] = path
        recs.append(r)

    ids = {r.get("adapter_id") for r in recs}
    if len(ids) > 1:
        raise ValueError(f"indeksid on tehtud eri mudeliga (adapterid {sorted(map(str, ids))}); "
                         "neid ei saa ühendada")
    return recs[0].get("path") if recs else None


def check_same_pca(files):
    """Kõik indeksikaustad peavad kasutama täpselt sama PCA-d (päringuvektor arvutatakse esimese järgi).

    Sama mõõtmega, aga eri PCA-ga indeksite ühendamine annaks muidu vaikselt vale otsingu."""
    if len(files) < 2:
        return

    def same(d, ref, k):
        return k in d and d[k].shape == ref[k].shape and np.array_equal(d[k], ref[k])

    ref = np.load(files[0])
    for f in files[1:]:
        d = np.load(f)
        if not all(same(d, ref, k) for k in ("mu", "E", "ev")):
            raise ValueError(f"indeksid on tehtud eri PCA-ga: {files[0]} ja {f} erinevad "
                             "(ehita indeksid sama PCA failiga või kasuta ainult ühte komplekti)")


# Vaikimisi püramiidi indeks (CLS + 1×1 + 2×2, PCA 512 + whitening; docs/TEHNIKA.md 4. osa).
# Vanad 1536-mõõtmelised indeksid (index, index_l12) jäävad varuks, kui uusi pole.
_PYR = [tiles.DATA_DIR / "index_pyr", tiles.DATA_DIR / "index_l12_pyr"]
_OLD = [tiles.DATA_DIR / "index", tiles.DATA_DIR / "index_l12"]
DEFAULT_INDEXES = _PYR if all((d / "vecs.npy").exists() for d in _PYR) else _OLD
# väikesed aknad (tase 13, 125 m, oma PCA): kui olemas, asendavad veerandeid (docs/TEHNIKA.md 4. osa)
DEFAULT_SMALL = [d for d in [tiles.DATA_DIR / "index_l13_pyr"] if (d / "vecs.npy").exists()]


# ---------------------------------------------------------------- otsing

class Locator:
    def __init__(self, index_dirs=None, small_dirs=None):
        """index_dirs: üks või mitu indeksikausta; vaikimisi kõik olemasolevad DEFAULT_INDEXES.
        small_dirs: väikeste akende indeks (tase 13, oma PCA); vaikimisi DEFAULT_SMALL, [] = ei kasuta
        (siis veerandid, kui need on indeksis)."""
        if index_dirs is None:
            index_dirs = [d for d in DEFAULT_INDEXES if (d / "vecs.npy").exists()]
        elif isinstance(index_dirs, (str, Path)):
            index_dirs = [index_dirs]
        self.index_dirs = [Path(d) for d in index_dirs]
        self.small_dirs = [Path(d) for d in (DEFAULT_SMALL if small_dirs is None else small_dirs)]

        # püramiidi indeksi kaustas on pca.npz: päring peab olema arvutatud täpselt samamoodi
        pcas = [d / "pca.npz" for d in self.index_dirs if (d / "pca.npz").exists()]
        if pcas and len(pcas) != len(self.index_dirs):
            raise ValueError("indeksid on eri tüüpi: osal on pca.npz (püramiid), osal mitte")
        qpca = []
        if not self.small_dirs:
            qpca = [d / "quad_pca.npz" for d in self.index_dirs if (d / "quad_pca.npz").exists()]
        check_same_pca(pcas)
        check_same_pca(qpca)

        self.adapter = read_model(self.index_dirs + self.small_dirs)
        self.emb = Embedder(pca=pcas[0] if pcas else None, quad_pca=qpca[0] if qpca else None,
                            adapter=self.adapter)

        self.V, self.M = load_index(self.index_dirs)
        self.QV, self.QM = load_quads(self.index_dirs) if qpca else (None, None)
        self.SV = self.SM = self.small_pca = None
        if self.small_dirs:
            spca = [d / "pca.npz" for d in self.small_dirs]
            check_same_pca(spca)
            self.small_pca = _load_pca(spca[0], self.emb.device)
            self.SV, self.SM = load_index(self.small_dirs)
        if self.V.shape[1] != self.emb.dim:
            raise ValueError(f"indeksi vektorid on {self.V.shape[1]}-mõõtmelised, päring {self.emb.dim}")

        self.matcher = Matcher()

    # ------------------------------------------------------------ 1. etapp: vektorotsing

    def retrieve(self, q_img, rotations=True, k=TOP_RETRIEVE, n=TOP_VERIFY, with_rot=False):
        """Kuni n erinevat kohta [(meta, sarnasus)]; with_rot=True -> [(meta, sarnasus, pööre 0..3)],
        kus pööre on np.rot90 kordaja, mis andis akna parima skoori."""
        variants = query_variants(q_img, rotations)

        if self.SV is not None:
            # väikesed aknad (tase 13): sama püramiidi vektor, aga oma PCA-ga
            h = self.emb._forward(variants)
            vec = self.emb.pyramid(h).half().cpu().numpy()
            small = _project(Embedder.pyramid_raw(Embedder.parts(h)), self.small_pca).half().cpu().numpy()
            large = self._search(self.V, self.M, vec, k, n, with_rot)
            small = self._search(self.SV, self.SM, small, k, TOP_QUAD, with_rot)
            return self._interleave(large, small, "väike")

        if self.QV is None:
            out = self._search(self.V, self.M, self.emb(variants), k, n, with_rot)
            self.last_kinds = ["aken"] * len(out)
            return out

        # veerandid: kogu päringupildi tükkide keskmine vs akende veerandid (väikesed pildid)
        f = self.emb.features(variants)
        large = self._search(self.V, self.M, f["vec"], k, n, with_rot)
        quads = self._search(self.QV, self.QM, f["whole"], k, TOP_QUAD, with_rot)
        return self._interleave(large, quads, "veerand")

    def _interleave(self, large, small, kind):
        """Vaheldumisi aken, väike (veerand / tase 13), aken, ... ; ülejäänud lõpus. Sarnasused pole
        nende vahel võrreldavad (eri vektoriruumid), seega kummalgi on oma kandidaatide eelarve."""
        out, kinds = [], []
        for i in range(max(len(large), len(small))):
            if i < len(large):
                out.append(large[i])
                kinds.append("aken")
            if i < len(small):
                out.append(small[i])
                kinds.append(kind)
        self.last_kinds = kinds
        return out

    def _search(self, V, M, q, k, n, with_rot, step=500_000):
        """Skalaarkorrutis kõigi vektoritega, max üle pöörete, top-k -> dedupe kuni n kohta."""
        qv = torch.from_numpy(q).to(V.device)
        best = torch.empty(len(V), device=V.device, dtype=torch.float16)
        arg = torch.empty(len(V), device=V.device, dtype=torch.uint8)
        for i in range(0, len(V), step):
            v, a = (V[i:i + step] @ qv.T).max(1)
            best[i:i + step] = v
            arg[i:i + step] = a.to(torch.uint8)

        sc, idx = best.float().topk(min(k, len(V)))
        meta, scores = M[idx.cpu().numpy()], sc.cpu().numpy()
        rot = arg[idx].cpu().numpy() if with_rot else None
        return dedupe(meta, scores, n, rot)

    # ------------------------------------------------------------ 2. etapp: geomeetriline kontroll

    def _mosaic(self, z, cx, cy, half):
        """Kaardilõik (cx, cy) ümbert küljega 2*half meetrit + selle tunnuspunktid."""
        r = grid.res(z)
        mos, (mx0, my0), _ = tiles.mosaic(z, (cx - half, cy - half, cx + half, cy + half))
        px0 = int((cx - half - mx0) / r)
        py0 = int((my0 - (cy + half)) / r)
        n = int(2 * half / r)
        mos = np.ascontiguousarray(mos[py0:py0 + n, px0:px0 + n])
        return mos, (mx0 + px0 * r, my0 - py0 * r), r, self.matcher.features(mos)

    def verify(self, q_img, cx, cy, size_m):
        """Geomeetriline kontroll kandidaadi juures.

        Esmalt proovitakse põhivarianti (tase ~700 px akna kohta, päringu laius = akna laius).
        Kui see ei anna selget vastet, proovitakse ka ühe võrra jämedamat taset ja päringu
        mõõtkava x0.7 / x1.4: teise aasta / aastaaja fotode puhul sobivad peened detailid
        (rohi, rööpad, varjud) halvasti ja jämedam tase annab sageli palju rohkem punkte.
        """
        z0 = pick_level(size_m)
        variants = [(z0, 1.0)] + [(z, s) for z in (z0, max(10, z0 - 1)) for s in VERIFY_SCALES
                                  if (z, s) != (z0, 1.0)]
        half = size_m * 1.25  # mahutab ka x1.4 päringu, kui akna keskpunkt on kuni pool akent nihkes
        h, w = q_img.shape[:2]
        best, mosaics = None, {}

        for z, s in variants:
            if z not in mosaics:
                mosaics[z] = self._mosaic(z, cx, cy, half)
            mos, (ox, oy), r, fm = mosaics[z]

            # päringupilt sellisesse mõõtkavasse, et lühem külg ~ s * akna laius
            f = (s * size_m / r) / min(h, w)
            size = (max(16, int(w * f)), max(16, int(h * f)))
            q = cv2.resize(q_img, size, interpolation=cv2.INTER_AREA)
            m = self.matcher.match(self.matcher.features(q), fm)

            if m and (best is None or m["inliers"] > best["inliers"]):
                c = m["A"] @ np.array([q.shape[1] / 2, q.shape[0] / 2, 1.0])  # päringu keskpunkt kaardil
                scale, ang = similarity_params(m["A"])
                m.update(x=ox + c[0] * r, y=oy - c[1] * r, q=q, mos=mos, level=z,
                         m_per_px_query=r * scale * f, rot=ang, mos_origin=(ox, oy), res=r)
                m["coverage"] = coverage(m)
                best = m
            if best and best["inliers"] >= VERIFY_GOOD:
                break
        return best

    def verify_rotated(self, q_img, k, cx, cy, size_m):
        """verify päringuga, mida on pööratud k × 90° (np.rot90); tulemus on pööramata päringu raamistikus."""
        q = np.ascontiguousarray(np.rot90(q_img, k)) if k else q_img
        v = self.verify(q, cx, cy, size_m)
        return unrotate(v, k) if v else None

    def stability(self, q_img, v):
        """Mitu nihutatud kaardilõiku (STABLE_SHIFTS) annab leitud koha juures vähemalt MIN_INLIERS punkti."""
        n = 0
        for dx, dy in STABLE_SHIFTS:
            cx = v["x"] + dx * v["size"]
            cy = v["y"] + dy * v["size"]
            w = self.verify_rotated(q_img, v.get("quarter", 0), cx, cy, v["size"])
            n += bool(w and w["inliers"] >= MIN_INLIERS)
        return n

    # ------------------------------------------------------------ kogu otsing

    def locate(self, q_img, rotations=True, n_verify=TOP_VERIFY, early_stop=150, progress=None,
               check_stability=True):
        """Tagastab tulemused punktide järgi (dict: x, y, inliers, coverage, sim, rank, ...).

        progress(tehtud, kokku, parim_punktid): kutsutakse iga kontrollitud kandidaadi järel.
        check_stability: parima kindla vaste juures stabiilsuse kontroll (v["stable"], 8 lisakontrolli ~2 s)."""
        found = self.retrieve(q_img, rotations, n=n_verify, with_rot=True)
        cands = [c[:2] for c in found]
        self.last_candidates = cands  # [(meta[x, y, akna_laius_m], sarnasus)], aruande jaoks

        results = []
        for rank, (m, s) in enumerate(cands):
            if progress:
                progress(rank, len(cands), max((r["inliers"] for r in results), default=0))

            # sobitaja ei talu üle ~45° pööret: päring pööratakse nii, nagu vektorotsing akna leidis
            k = int(found[rank][2])
            v = self.verify_rotated(q_img, k, *map(float, m))
            if k and (v is None or v["inliers"] < MIN_INLIERS):
                # ~45° juures võib sobida ka pööramata pilt
                v0 = self.verify_rotated(q_img, 0, *map(float, m))
                if v0 and (v is None or v0["inliers"] > v["inliers"]):
                    v = v0

            if v:
                v.update(rank=rank, sim=s, size=float(m[2]))
                results.append(v)
                if v["inliers"] >= early_stop:
                    break

        results.sort(key=lambda v: v["inliers"], reverse=True)
        results = merge_same_place(results)
        if check_stability and results and results[0]["inliers"] >= STRONG_INLIERS:
            results[0]["stable"] = self.stability(q_img, results[0])
        return results
