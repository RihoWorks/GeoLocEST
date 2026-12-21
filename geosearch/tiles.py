"""Ortofoto tile'ide allalaadimine ja kettapuhver."""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from . import grid

DATA_DIR = Path(os.environ.get("GEOSEARCH_DATA", Path(__file__).resolve().parent.parent / "data"))
TILE_DIR = DATA_DIR / "tiles"

# Teenus tagastab kattuvuseta aladel (meri, välismaa) ~670-baidise asenduspildi
EMPTY_MAX_BYTES = 1500

# Teenus on avalik ja tasuta: kõik lõimed kokku ei küsi üle MAX_RATE tile'i sekundis (download.py --rate)
MAX_RATE = 25.0
MAX_PAUSE = 300  # server palub oodata (Retry-After): kõige rohkem nii palju sekundeid korraga

# Kaarditeenuste kasutustingimused (p 12): massiline allalaadimine ainult töövälisel ajal
WORK_HOURS = (8, 18)  # E-R, Eesti aeg


def estonian_now():
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Europe/Tallinn"))
    except Exception:  # noqa: BLE001  (Windowsis võib ajavööndite andmestik puududa: arvuti kell)
        return datetime.now()


def seconds_to_off_hours(now):
    """Mitu sekundit on tööpäeva lõpuni; 0 = praegu on tööväline aeg."""
    start, end = WORK_HOURS
    if now.weekday() >= 5 or not start <= now.hour < end:
        return 0.0
    return (now.replace(hour=end, minute=0, second=0, microsecond=0) - now) / timedelta(seconds=1)


def wait_off_hours():
    left = seconds_to_off_hours(estonian_now())
    if left:
        print(f"  tööaeg: ootan kella {WORK_HOURS[1]}-ni (Maa- ja Ruumiameti tingimused lubavad "
              "massilist allalaadimist töövälisel ajal). Võid ka katkestada ja hiljem sama käsuga "
              "jätkata.", flush=True)
    while left:
        time.sleep(min(left, 60))
        left = seconds_to_off_hours(estonian_now())


class Throttle:
    """Ühine päringute tempo kõigile lõimedele + ühine paus, kui server on üle koormatud."""

    def __init__(self):
        self.lock = threading.Lock()
        self.next = 0.0  # millal (time.monotonic) võib järgmine päring minna

    def wait(self):
        with self.lock:
            at = max(self.next, time.monotonic())
            self.next = at + 1 / MAX_RATE
        time.sleep(max(0.0, at - time.monotonic()))

    def pause(self, seconds):
        with self.lock:
            self.next = max(self.next, time.monotonic() + min(seconds, MAX_PAUSE))


throttle = Throttle()
_local = threading.local()


def _session() -> requests.Session:
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "GeoLocEST/0.1"
        _local.s = s
    return s


def _path(z, r, c) -> Path:
    return TILE_DIR / str(z) / str(r) / f"{c}.jpg"


def _empty_path(z, r, c) -> Path:
    return TILE_DIR / str(z) / str(r) / f"{c}.empty"


def is_cached(z, r, c) -> bool:
    return _path(z, r, c).exists() or _empty_path(z, r, c).exists()


def _download(url, retries):
    """Tile'i baidid või None (404). Ülekoormuse korral ootavad kõik lõimed; vigade korral proovib uuesti."""
    for attempt in range(retries):
        throttle.wait()
        try:
            resp = _session().get(url, timeout=30)
            if resp.status_code == 200:
                return resp.content
            if resp.status_code == 404:
                return None
            if resp.status_code in (429, 503):  # server palub hoogu maha võtta
                after = resp.headers.get("Retry-After", "")
                throttle.pause(int(after) if after.isdigit() else 30 * (attempt + 1))
                continue
        except requests.RequestException:
            pass
        time.sleep(1.5 * 2 ** attempt)
    raise RuntimeError(f"tile'i laadimine ebaõnnestus: {url}")


def fetch(z: int, r: int, c: int, retries: int = 4) -> bool:
    """Laeb tile'i puhvrisse (kui pole juba). Tagastab True, kui tile'il on pilt."""
    p, pe = _path(z, r, c), _empty_path(z, r, c)
    if p.exists():
        return True
    if pe.exists():
        return False

    data = _download(grid.TILE_URL.format(z=z, r=r, c=c), retries)
    p.parent.mkdir(parents=True, exist_ok=True)

    if data is None or len(data) <= EMPTY_MAX_BYTES or not data.startswith(b"\xff\xd8"):
        pe.touch()  # meri / väljaspool katvust: jäetakse meelde, et uuesti ei küsitaks
        return False

    tmp = p.with_suffix(".tmp")  # pooleli fail ei jää kunagi .jpg nime alla
    tmp.write_bytes(data)
    os.replace(tmp, p)
    return True


def fetch_many(keys, workers: int = 8, progress_every: int = 0, off_hours: bool = False):
    """keys: iteraator (z, r, c) kolmikutest. Tagastab {key: has_image}.

    off_hours: tööajal ootab (massiline allalaadimine). Vea korral jäetakse ootel päringud ära
    (muidu küsitaks katkisest teenusest edasi miljoneid tile'e)."""
    keys = list(keys)
    out = {}
    t0 = time.time()

    def report(i):
        speed = i / (time.time() - t0)
        print(f"  {i}/{len(keys)}  {speed:.0f} tile'i/s  ~{(len(keys) - i) / speed / 60:.1f} min jäänud",
              flush=True)

    ex = ThreadPoolExecutor(workers)
    try:
        for start in range(0, len(keys), 5000):  # osade kaupa, et järjekord mälu ei täidaks
            part = keys[start:start + 5000]
            if off_hours:
                wait_off_hours()
            results = ex.map(lambda k: fetch(*k), part)
            for i, (k, ok) in enumerate(zip(part, results), start + 1):
                out[k] = ok
                if progress_every and i % progress_every == 0:
                    report(i)
    finally:
        ex.shutdown(cancel_futures=True)
    return out


def load(z: int, r: int, c: int) -> np.ndarray | None:
    """RGB uint8 (256, 256, 3) või None, kui tile'i pole või see on tühi."""
    p = _path(z, r, c)
    if not p.exists():
        return None
    try:
        return np.asarray(Image.open(p).convert("RGB"))
    except OSError:
        return None


def mosaic(z: int, bbox, download: bool = True, workers: int = 8):
    """Kokku liidetud pilt etteantud alast.

    Tagastab (img uint8 HxWx3, (x0, y0) vasaku ülanurga koordinaat, res m/px).
    Puuduvad tile'id on mustad.
    """
    r0, r1, c0, c1 = grid.tile_range(z, bbox)
    keys = [(z, r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    if download:
        fetch_many([k for k in keys if not is_cached(*k)], workers=workers)

    T = grid.TILE_PX
    img = np.zeros(((r1 - r0 + 1) * T, (c1 - c0 + 1) * T, 3), np.uint8)
    for _, r, c in keys:
        t = load(z, r, c)
        if t is not None:
            img[(r - r0) * T:(r - r0 + 1) * T, (c - c0) * T:(c - c0 + 1) * T] = t
    return img, grid.tile_origin(z, r0, c0), grid.res(z)
