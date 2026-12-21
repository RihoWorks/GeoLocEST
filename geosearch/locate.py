"""Otsingu tuum: vektorotsing indeksist + LightGlue kontroll."""
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from . import grid, tiles
from .device import DEVICE
from .embed import Embedder, _load_pca, _project
from .match import Matcher, similarity_params

TOP_RETRIEVE = 1500  # vektorotsingu kandidaadid enne dubleerimise eemaldamist
TOP_VERIFY = 150     # mitu erinevat kohta LightGluega üle kontrollida (geomeetriline kontroll on kindel, rohkem = parem)
TOP_QUAD = 50        # lisaks väikeste akende kandidaate (tase 13 125 m aknad või veerandid; docs/TEHNIKA.md 4. osa)
MIN_INLIERS = 25     # alla selle vastet ei näidata
STRONG_INLIERS = 50  # nii palju punkte -> kindel vaste; 25–49 näidatakse nõrga vastena märkusega „vaata üle“
LOW_COVERAGE = 0.15  # nõrga vaste märkuses: punktid koondunud väikesesse alasse
# stabiilsuse kontroll (docs/TEHNIKA.md 5. osa): kindel vaste kontrollitakse uuesti 8 nihutatud kaardilõiguga;
# kui see püsib (≥ MIN_INLIERS) vähem kui pooltes, näidatakse seda nõrgana hoiatusega. Arhiivis püsisid
# kõik 193 õiget kindlat vastet ≥ 4 / 8 korral, valevaste 0–2 / 8 korral. Midagi ei eemaldata:
# kasutaja otsustab kontrollpildi järgi.
STABLE_SHIFTS = ((0.3, 0), (0, 0.3), (-0.3, -0.2), (0.2, -0.3),
                 (-0.3, 0), (0, -0.3), (0.3, 0.2), (-0.2, 0.3))  # keskpunkti nihe akna laiustes
STABLE_MIN = 4
# Päris päringute testis olid kõik valevasted 25–45 punktiga, õigetest vastetest 94% on ≥ 50 punkti.
# Kate ei erista usaldusväärselt (üks valevaste kattega 38%), seega see on ainult märkuses, mitte
# otsustaja; vt docs/TEHNIKA.md 5. ja 7. osa.
VERIFY_SCALES = (1.0, 0.7, 1.4)  # päringu eeldatav laius akna laiuse suhtes (kontrolli variandid)
VERIFY_GOOD = 60     # kui põhivariant annab vähemalt nii palju punkte, teisi variante ei proovita


def query_variants(im, rotations):
    h, w = im.shape[:2]
    s = min(h, w)
    sq = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    out = [sq]
    if rotations:
        out += [np.ascontiguousarray(np.rot90(sq, k)) for k in (1, 2, 3)]
    return out


def unrotate(m, k):
    """Vaste, mis leiti päringuga np.rot90(q, k), tagasi pööramata päringu raamistikku (muudab m-i)."""
    k %= 4
    m["quarter"] = k
    if k:
        q = np.ascontiguousarray(np.rot90(m["q"], -k))
        h, w = q.shape[:2]
        # pööramata pildi punkt -> pööratud pildi punkt
        r = np.array({1: [[0, 1, 0], [-1, 0, w]], 2: [[-1, 0, w], [0, -1, h]], 3: [[0, -1, h], [1, 0, 0]]}[k], float)
        m.update(q=q, A=m["A"] @ np.vstack([r, [0, 0, 1]]), pts_a=(m["pts_a"] - r[:, 2]) @ r[:, :2])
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
    return "vaste" if v["inliers"] >= STRONG_INLIERS and not unstable(v) else "nõrk"


def weak_note(v):
    """Nõrga vaste selgitus kasutajale."""
    if unstable(v):
        s = (f"Ebakindel vaste: {v['inliers']} ühtivat punkti, aga nihutatud kaardilõikudega püsis vaste ainult "
             f"{v['stable']} korral {len(STABLE_SHIFTS)}-st")
    else:
        s = f"Nõrk vaste: {v['inliers']} ühtivat punkti (kindel alates {STRONG_INLIERS})"
    if v["coverage"] < LOW_COVERAGE:
        s += f", punktid koondunud väikesesse alasse (kate {100 * v['coverage']:.0f}%)"
    return s + ". Testides on osa sellistest olnud valed: vaata kontrollpilt ja kaart üle."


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
    keep = []
    for i, (m, s) in enumerate(zip(meta, scores)):
        if all(math.hypot(m[0] - o[0][0], m[1] - o[0][1]) > 0.5 * max(m[2], o[0][2]) for o in keep):
            keep.append((m, float(s)) if extra is None else (m, float(s), extra[i]))
            if len(keep) >= n:
                break
    return keep


def truth_rank(cands, x, y):
    """Õige koha (x, y) positsioon kandidaatide seas (1, 2, ...) või None. Õige = akna keskpunkt
    on lähemal kui 0,75 akna laiust (sama tingimus kõigis hindamistes)."""
    return next((k + 1 for k, c in enumerate(cands) if math.hypot(c[0][0] - x, c[0][1] - y) < c[0][2] * 0.75), None)


def load_index(index_dirs, device=DEVICE, chunk=500_000):
    """Indeksikaustade vektorid seadmele (float16) ja metainfo [x, y, akna_laius_m] -> (V, M)."""
    vecs = [np.load(d / "vecs.npy", mmap_mode="r") for d in index_dirs]
    V = torch.empty((sum(len(v) for v in vecs), vecs[0].shape[1]), dtype=torch.float16, device=device)
    i = 0
    for v in vecs:
        for k in range(0, len(v), chunk):  # tükkidena, et RAM ei paisuks
            part = torch.from_numpy(np.ascontiguousarray(v[k:k + chunk]))
            V[i:i + len(part)] = part.to(device)
            i += len(part)
    return V, np.concatenate([np.load(d / "meta.npy") for d in index_dirs])


def quad_meta(meta):
    """Akende [x, y, laius] -> veerandite [x, y, laius/2], järjekord vasak-ülemine, parem-ülemine,
    vasak-alumine, parem-alumine (sama mis Embedder.features)."""
    off = np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]], np.float32)
    q = np.repeat(meta[:, None, :], 4, 1).astype(np.float32)
    q[:, :, :2] += off[None] * meta[:, None, 2:3] / 4
    q[:, :, 2] = meta[:, None, 2] / 2
    return q.reshape(-1, 3)


def load_quads(index_dirs, device=DEVICE, chunk=500_000):
    """Indeksikaustade veerandid (quads.npy) -> (QV (N*4, d) float16 seadmel, QM [x, y, laius] veerandi kohta)
    või (None, None), kui ühelgi kaustal veerandeid pole."""
    dirs = [d for d in index_dirs if (d / "quads.npy").exists()]
    if not dirs:
        return None, None
    qs = [np.load(d / "quads.npy", mmap_mode="r") for d in dirs]
    QV = torch.empty((sum(len(q) * 4 for q in qs), qs[0].shape[2]), dtype=torch.float16, device=device)
    i = 0
    for q in qs:
        for k in range(0, len(q), chunk):
            part = torch.from_numpy(np.ascontiguousarray(q[k:k + chunk])).reshape(-1, q.shape[2])
            QV[i:i + len(part)] = part.to(device)
            i += len(part)
    return QV, np.concatenate([quad_meta(np.load(d / "meta.npy")) for d in dirs])


def write_model_json(index_dir, base, adapter=None):
    """Indeksi mudeli identiteet: alusmudel ja (kui on) adapteri koopia kaustas koos kontrollsummaga."""
    import json
    import shutil
    from .lora import adapter_id
    index_dir = Path(index_dir)
    rec = dict(base=base, adapter=None, adapter_id=None)
    if adapter:
        shutil.copyfile(adapter, index_dir / "adapter.pt")
        rec.update(adapter="adapter.pt", adapter_id=adapter_id(index_dir / "adapter.pt"))
    (index_dir / "model.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


def read_model(index_dirs):
    """Kõigi kaustade mudel peab olema sama (alusmudel + adapter); tagastab adapteri tee või None.

    model.json puudumine = alusmudel ilma adapterita (vanad indeksid). Eri mudeliga indeksite ühendamine
    või kontrollsumma mittevastavus katkestab laadimise."""
    import json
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
        raise ValueError(f"indeksid on tehtud eri mudeliga (adapterid {sorted(map(str, ids))}); neid ei saa ühendada")
    return recs[0].get("path") if recs else None


def check_same_pca(files):
    """Kõik indeksikaustad peavad kasutama täpselt sama PCA-d (päringuvektor arvutatakse esimese järgi).

    Sama mõõtmega, aga eri PCA-ga indeksite ühendamine annaks muidu vaikselt vale otsingu."""
    if len(files) < 2:
        return
    ref = np.load(files[0])
    for f in files[1:]:
        d = np.load(f)
        if any(k not in d or d[k].shape != ref[k].shape or not np.array_equal(d[k], ref[k]) for k in ("mu", "E", "ev")):
            raise ValueError(f"indeksid on tehtud eri PCA-ga: {files[0]} ja {f} erinevad "
                             "(ehita indeksid sama PCA failiga või kasuta ainult ühte komplekti)")


def pick_level(size_m):
    """Tase, kus akna laius on ~700 px."""
    target = size_m / 700
    return min(range(10, 14), key=lambda z: abs(math.log(grid.res(z) / target)))


# Vaikimisi püramiidi indeks (CLS + 1×1 + 2×2, PCA 512 + whitening; docs/TEHNIKA.md 4. osa).
# Vanad 1536-mõõtmelised indeksid (index, index_l12) jäävad varuks, kui uusi pole.
_PYR = [tiles.DATA_DIR / "index_pyr", tiles.DATA_DIR / "index_l12_pyr"]
_OLD = [tiles.DATA_DIR / "index", tiles.DATA_DIR / "index_l12"]
DEFAULT_INDEXES = _PYR if all((d / "vecs.npy").exists() for d in _PYR) else _OLD
# väikesed aknad (tase 13, 125 m, oma PCA): kui olemas, asendavad veerandeid (docs/TEHNIKA.md 4. osa)
DEFAULT_SMALL = [d for d in [tiles.DATA_DIR / "index_l13_pyr"] if (d / "vecs.npy").exists()]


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
        qpca = [] if self.small_dirs else [d / "quad_pca.npz" for d in self.index_dirs if (d / "quad_pca.npz").exists()]
        check_same_pca(pcas)
        check_same_pca(qpca)
        self.adapter = read_model(self.index_dirs + self.small_dirs)
        self.emb = Embedder(pca=pcas[0] if pcas else None, quad_pca=qpca[0] if qpca else None, adapter=self.adapter)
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

    def retrieve(self, q_img, rotations=True, k=TOP_RETRIEVE, n=TOP_VERIFY, with_rot=False):
        """Kuni n erinevat kohta [(meta, sarnasus)]; with_rot=True -> [(meta, sarnasus, pööre 0..3)],
        kus pööre on np.rot90 kordaja, mis andis akna parima skoori."""
        variants = query_variants(q_img, rotations)
        if self.SV is not None:
            # väikesed aknad (tase 13): sama püramiidi vektor, aga oma PCA-ga
            h = self.emb._forward(variants)
            vec = self.emb.pyramid(h).half().cpu().numpy()
            small = _project(Embedder.pyramid_raw(Embedder.parts(h)), self.small_pca).half().cpu().numpy()
            return self._interleave(self._search(self.V, self.M, vec, k, n, with_rot),
                                    self._search(self.SV, self.SM, small, k, TOP_QUAD, with_rot), "väike")
        if self.QV is None:
            out = self._search(self.V, self.M, self.emb(variants), k, n, with_rot)
            self.last_kinds = ["aken"] * len(out)
            return out
        # veerandid: kogu päringupildi tükkide keskmine vs akende veerandid (väikesed pildid)
        f = self.emb.features(variants)
        cp = self._search(self.V, self.M, f["vec"], k, n, with_rot)
        cq = self._search(self.QV, self.QM, f["whole"], k, TOP_QUAD, with_rot)
        return self._interleave(cp, cq, "veerand")

    def _interleave(self, cp, cq, kind):
        """Vaheldumisi aken, väike (veerand / tase 13), aken, ... ; ülejäänud aknad lõpus. Sarnasused pole
        nende vahel võrreldavad (eri vektoriruumid), seega kummalgi on oma kandidaatide eelarve."""
        out, kinds = [], []
        for i in range(max(len(cp), len(cq))):
            out += ([cp[i]] if i < len(cp) else []) + ([cq[i]] if i < len(cq) else [])
            kinds += (["aken"] if i < len(cp) else []) + ([kind] if i < len(cq) else [])
        self.last_kinds = kinds
        return out

    def _search(self, V, M, q, k, n, with_rot):
        """Skalaarkorrutis kõigi vektoritega, max üle pöörete, top-k -> dedupe kuni n kohta."""
        qv = torch.from_numpy(q).to(V.device)
        best = torch.empty(len(V), device=V.device, dtype=torch.float16)
        arg = torch.empty(len(V), device=V.device, dtype=torch.uint8)
        step = 500_000
        for i in range(0, len(V), step):
            v, a = (V[i:i + step] @ qv.T).max(1)
            best[i:i + step], arg[i:i + step] = v, a.to(torch.uint8)
        sc, idx = best.float().topk(min(k, len(V)))
        meta, scores = M[idx.cpu().numpy()], sc.cpu().numpy()
        return dedupe(meta, scores, n, arg[idx].cpu().numpy() if with_rot else None)

    def _mosaic(self, z, cx, cy, half):
        """Kaardilõik (cx, cy) ümbert küljega 2*half meetrit + selle tunnuspunktid."""
        r = grid.res(z)
        mos, (mx0, my0), _ = tiles.mosaic(z, (cx - half, cy - half, cx + half, cy + half))
        px0, py0 = int((cx - half - mx0) / r), int((my0 - (cy + half)) / r)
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
            q = cv2.resize(q_img, (max(16, int(w * f)), max(16, int(h * f))), interpolation=cv2.INTER_AREA)
            m = self.matcher.match(self.matcher.features(q), fm)
            if m and (best is None or m["inliers"] > best["inliers"]):
                A = m["A"]
                c = A @ np.array([q.shape[1] / 2, q.shape[0] / 2, 1.0])
                scale, ang = similarity_params(A)
                m.update(x=ox + c[0] * r, y=oy - c[1] * r, q=q, mos=mos, level=z,
                         m_per_px_query=r * scale * f, rot=ang, mos_origin=(ox, oy), res=r)
                m["coverage"] = coverage(m)
                best = m
            if best and best["inliers"] >= VERIFY_GOOD:
                break
        return best


    def locate(self, q_img, rotations=True, n_verify=TOP_VERIFY, early_stop=150, progress=None, check_stability=True):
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
            # sobitaja ei talu üle ~45° pööret: päring pööratakse nii, nagu vektorotsing selle akna leidis
            k = int(found[rank][2])
            v = self.verify_rotated(q_img, k, *map(float, m))
            if k and (v is None or v["inliers"] < MIN_INLIERS):  # ~45° juures võib sobida ka pööramata pilt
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

    def verify_rotated(self, q_img, k, cx, cy, size_m):
        """verify päringuga, mida on pööratud k × 90° (np.rot90); tulemus on pööramata päringu raamistikus."""
        v = self.verify(np.ascontiguousarray(np.rot90(q_img, k)) if k else q_img, cx, cy, size_m)
        return unrotate(v, k) if v else None

    def stability(self, q_img, v):
        """Mitu nihutatud kaardilõiku (STABLE_SHIFTS) annab leitud koha juures vähemalt MIN_INLIERS punkti."""
        n = 0
        for dx, dy in STABLE_SHIFTS:
            w = self.verify_rotated(q_img, v.get("quarter", 0), v["x"] + dx * v["size"], v["y"] + dy * v["size"],
                                    v["size"])
            n += bool(w and w["inliers"] >= MIN_INLIERS)
        return n


def footprint(v):
    """Päringupildi nurgad L-EST97-s [(x, y)] * 4 (vasak-ülemine, parem-ülemine, parem-alumine, vasak-alumine)."""
    h, w = v["q"].shape[:2]
    ox, oy = v["mos_origin"]
    pts = v["A"] @ np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float).T
    return [(ox + px * v["res"], oy - py * v["res"]) for px, py in pts.T]
