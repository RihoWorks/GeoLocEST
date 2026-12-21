"""Otsib aerofoto asukoha Eestis.

  python search.py pilt.jpg
  python search.py ekraanipilt.png --crop 58 157 1271 1066
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

from geosearch import grid
from geosearch.locate import MIN_INLIERS, TOP_VERIFY, Locator, match_status, weak_note


def load_query(path, crop=None):
    im = np.asarray(Image.open(path).convert("RGB"))
    if crop:
        x0, y0, x1, y1 = crop
        im = im[y0:y1, x0:x1]
    return trim_borders(im)


def trim_borders(im):
    """Kärbib mustad servad (nt pildivaaturi taust)."""
    bright = im.mean(2) > 12
    rows, cols = np.where(bright.mean(1) > 0.5)[0], np.where(bright.mean(0) > 0.5)[0]
    if len(rows) and len(cols):
        im = im[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return np.ascontiguousarray(im)


def match_image(m):
    """Kontrollpilt: päring vasakul, ortofoto paremal, ühtivad punktid joontega."""
    q, mos = m["q"], m["mos"]
    H = max(q.shape[0], mos.shape[0])
    canvas = np.zeros((H, q.shape[1] + mos.shape[1], 3), np.uint8)
    canvas[:q.shape[0], :q.shape[1]] = q
    canvas[:mos.shape[0], q.shape[1]:] = mos
    for (xa, ya), (xb, yb) in zip(m["pts_a"][::3], m["pts_b"][::3]):
        cv2.line(canvas, (int(xa), int(ya)), (int(xb) + q.shape[1], int(yb)), (0, 255, 0), 1, cv2.LINE_AA)
    corners = np.array([[0, 0, 1], [q.shape[1], 0, 1], [q.shape[1], q.shape[0], 1], [0, q.shape[0], 1]], float)
    poly = (m["A"] @ corners.T).T + [q.shape[1], 0]
    cv2.polylines(canvas, [poly.astype(np.int32)], True, (255, 60, 60), 3, cv2.LINE_AA)
    return Image.fromarray(canvas)


def draw(m, out_path):
    match_image(m).save(out_path, quality=90)


def inads_place(lat, lon):
    """Ametlik aadress Maa- ja Ruumiameti In-ADS teenusest (ainult Eesti).

    Tagastab dict(name, cadastre) või None (väljaspool Eestit, viga). In-ADS võtab L-EST97
    koordinaadid: x = idakoordinaat, y = põhjakoordinaat."""
    x, y = grid.wgs_to_lest(lat, lon)
    try:
        r = requests.get("https://inaadress.maaamet.ee/inaadress/gazetteer", params=dict(x=f"{x:.1f}", y=f"{y:.1f}"),
                         headers={"User-Agent": "geo_search_model/0.1"}, timeout=10)
        addrs = r.json().get("addresses") or []
    except (requests.RequestException, ValueError):
        return None
    if not addrs:
        return None
    # esimene on kõige täpsem (katastriüksus / hoone), EHAK-kirjed on ainult haldusüksused
    a = next((a for a in addrs if a.get("liikVal") != "EHAK"), addrs[0])
    return dict(name=a.get("ipikkaadress") or None,
                cadastre=a.get("tunnus") if a.get("liikVal") == "KATASTRIYKSUS" else None)


def place_info(lat, lon):
    """dict(name, cadastre, source): Eestis In-ADS, mujal (või vea korral) OSM Nominatim."""
    p = inads_place(lat, lon)
    if p and p["name"]:
        return dict(p, source="In-ADS")
    return dict(name=nominatim_place(lat, lon), cadastre=None, source="Nominatim")


def place_name(lat, lon):
    """Kohanimi (vt place_info)."""
    return place_info(lat, lon)["name"]


def nominatim_place(lat, lon):
    """Kohanimi OSM Nominatimist (küla/linn, vald, maakond)."""
    # Eesti külapiirid on OSM-is sageli 'city_district'
    settlement = ("isolated_dwelling", "hamlet", "village", "city_district", "suburb", "town", "city")
    parts = []
    # zoom 16 annab tänava/objekti, kuid hõredal alal võib küla puududa -> proovi ka zoom 14
    for zoom in (16, 14):
        try:
            r = requests.get("https://nominatim.openstreetmap.org/reverse",
                             params=dict(lat=f"{lat:.6f}", lon=f"{lon:.6f}", format="jsonv2", zoom=zoom,
                                         **{"accept-language": "et"}),
                             headers={"User-Agent": "geo_search_model/0.1"}, timeout=15)
            a = r.json().get("address", {})
        except (requests.RequestException, ValueError):
            break
        for k in ("road",) + settlement + ("municipality", "county"):
            if a.get(k) and a[k] not in parts:
                parts.append(a[k])
        if any(a.get(k) for k in settlement):
            break
        time.sleep(1.1)  # Nominatimi kasutustingimused: max 1 päring/s
    return ", ".join(parts) or None


def gmaps(lat, lon, span_m=800):
    return f"https://www.google.com/maps/@{lat:.6f},{lon:.6f},{span_m}m/data=!3m1!1e3"


def links(lat, lon):
    return {
        "Google": gmaps(lat, lon),
        "OSM": f"https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}#map=16/{lat:.6f}/{lon:.6f}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--index", nargs="+", help="indeksikaustad (vaikimisi kõik data/index*)")
    ap.add_argument("--no-rot", action="store_true", help="eelda, et pilt on põhja suunas")
    ap.add_argument("--verify", type=int, default=TOP_VERIFY)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    q = load_query(a.image, a.crop)
    print(f"päring {q.shape[1]}x{q.shape[0]} px")
    loc = Locator(a.index)
    t0 = time.time()
    results = loc.locate(q, rotations=not a.no_rot, n_verify=a.verify)
    dt = time.time() - t0

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    stem = Path(a.image).stem
    found = bool(results) and match_status(results[0]) is not None
    img_path = out / f"{stem}_vaste.jpg"
    if found:
        draw(results[0], img_path)
    report = make_report(a, q, results, loc.last_candidates, found, dt, len(loc.M), img_path, loc.index_dirs,
                         kinds=loc.last_kinds)
    print("\n" + report)
    txt_path = out / f"{stem}_vaste.txt"
    txt_path.write_text(report, encoding="utf-8")
    print(f"aruanne: {txt_path}")


def confidence(best, second):
    """second = järgmine *teine* koht (locate ühendab sama koha tulemused, vt merge_same_place)."""
    n = best["inliers"]
    if match_status(best) == "nõrk":  # ka kindel punktide arv, kui vaste ei püsinud (stabiilsuse kontroll)
        return "madal – kontrolli pilti"
    ratio = n / max(second["inliers"], 1) if second else float("inf")
    agree = best.get("same_place", 1) >= 2  # sama koha leidis mitu kandidaati (aken, väike aken, mõõtkava)
    if n >= 100 and ratio >= 3 or n >= 50 and ratio >= 2 and agree:
        return "kõrge"
    if n >= 50 and (ratio >= 2 or agree):
        return "hea"
    return "madal – kontrolli pilti"


def make_report(a, q, results, cands, found, dt, index_size, img_path, index_dirs, place=None, kinds=None):
    L = ["GEO_SEARCH_MODEL – OTSINGU ARUANNE", "=" * 40,
         f"Aeg:            {datetime.now():%Y-%m-%d %H:%M:%S}",
         f"Päringupilt:    {Path(a.image).resolve()}",
         f"Pildi suurus:   {q.shape[1]} x {q.shape[0]} px" + (f" (kärbitud: {a.crop})" if a.crop else ""),
         f"Indeks:         {', '.join(str(d) for d in index_dirs)} ({index_size} akent)",
         f"Pöörded:        {'ei (eeldatud põhja suunas)' if a.no_rot else '0/90/180/270°'}",
         f"Kontrollitud:   {a.verify} kandidaati, otsing {dt:.1f} s", ""]
    if not found:
        r0 = results[0] if results else None
        L += ["TULEMUS: vastet ei leitud",
              f"(parim kandidaat {r0['inliers'] if r0 else 0} ühtivat punkti, vaja vähemalt {MIN_INLIERS})"]
        if r0:
            la0, lo0 = grid.lest_to_wgs(r0["x"], r0["y"])
            L.append(f"  parim kandidaat: {la0:.6f}, {lo0:.6f}   {gmaps(la0, lo0)}")
        L.append("")
    else:
        b = results[0]
        lat, lon = grid.lest_to_wgs(b["x"], b["y"])
        h, w = q.shape[:2]
        mpp = b["m_per_px_query"]
        L += ["TULEMUS" + (" (NÕRK VASTE, VAATA ÜLE)" if match_status(b) == "nõrk" else "")]
        if match_status(b) == "nõrk":
            L.append(f"  {weak_note(b)}")
        place = place or place_info(lat, lon)
        L += [f"  Koht:         {place['name'] or '(kohanime ei leitud)'}  [{place['source']}]"]
        if place.get("cadastre"):
            L.append(f"  Katastriüksus: {place['cadastre']}")
        L += [
              f"  WGS84:        {lat:.6f}, {lon:.6f}",
              f"  WGS84 (DMS):  {dms(lat, 'N', 'S')}, {dms(lon, 'E', 'W')}",
              f"  L-EST97:      x={b['x']:.0f}  y={b['y']:.0f}",
              f"  Usaldus:      {confidence(b, results[1] if len(results) > 1 else None)}",
              f"  Ühtivad punktid: {b['inliers']} / {b['n_matches']} sobitust, katavad {100 * b['coverage']:.0f}% pildist",
              f"  Sama koha leidis {b.get('same_place', 1)} kandidaati (aken / väike aken / eri mõõtkava)",
              f"  Pildi ulatus: ~{w * mpp:.0f} x {h * mpp:.0f} m  ({mpp:.2f} m/px)",
              f"  Pööre:        {b['rot']:+.1f}° (0 = põhi üleval)",
              f"  Vektorotsingu koht: {b['rank'] + 1}. (sarnasus {b['sim']:.3f})",
              f"  Kontrollpilt: {img_path.resolve()}",
              "", "LINGID"]
        L += [f"  {k + ':':10s}{u}" for k, u in links(lat, lon).items()]
        L.append("")
    if found:
        L += ["KÕIK KONTROLLITUD KANDIDAADID (ühtivate punktide järgi)",
              f"  {'#':>2} {'punkte':>6} {'sarnasus':>8} {'vrank':>5}   {'lat':>9} {'lon':>9}   Google Maps"]
        for i, v in enumerate(results[:10]):
            la, lo = grid.lest_to_wgs(v["x"], v["y"])
            L.append(f"  {i + 1:>2} {v['inliers']:>6} {v['sim']:>8.3f} {v['rank'] + 1:>5}   {la:9.5f} {lo:9.5f}   "
                     f"{gmaps(la, lo)}")
    else:
        # vastet pole -> 10 enim punkte saanud kandidaati (akna keskpunkt), käsitsi kaardil vaatamiseks
        L += ["TOP 10 KANDIDAATI (ühtivate punktide järgi; vrank = koht vektorotsingus)",
              f"  {'#':>2} {'punkte':>6} {'sarnasus':>8} {'vrank':>5} {'aken':>6} {'tüüp':7s}   {'lat':>9} {'lon':>9}   Google Maps"]
        top = [(cands[v["rank"]][0], v["sim"], v["rank"], v["inliers"]) for v in results[:10]] or               [(m, s, i, 0) for i, (m, s) in enumerate(cands[:10])]
        for i, (m, s, vr, n) in enumerate(top):
            la, lo = grid.lest_to_wgs(float(m[0]), float(m[1]))
            L.append(f"  {i + 1:>2} {n:>6} {s:>8.3f} {vr + 1:>5} {m[2]:>5.0f}m {(kinds[vr] if kinds else ""):7s}   {la:9.5f} {lo:9.5f}   "
                     f"{gmaps(la, lo, int(m[2] * 1.6))}")
    return "\n".join(L) + "\n"


def dms(deg, pos, neg):
    h = pos if deg >= 0 else neg
    deg = abs(deg)
    d, m = int(deg), (deg - int(deg)) * 60
    return f"{d}°{int(m):02d}'{(m - int(m)) * 60:04.1f}\"{h}"


if __name__ == "__main__":
    main()
