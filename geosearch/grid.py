"""Maa- ja Ruumiameti WMTS 'LEST' ruudustik (L-EST97, EPSG:3301).

Telgede tähistus: x = ida (easting), y = põhi (northing), meetrites.
"""
from functools import lru_cache

from pyproj import Transformer

TOP_Y = 7017000.0      # TopLeftCorner northing
LEFT_X = 40500.0       # TopLeftCorner easting
TILE_PX = 256
# ScaleDenominator tasemel 0; iga järgmine tase poolitab
_SCALE0 = 14285714.28571428731083869934

# Eesti ümbritsev ristkülik (L-EST97), väikese varuga
EST_BBOX = (365000.0, 6375000.0, 745000.0, 6640000.0)  # xmin, ymin, xmax, ymax

TILE_URL = "https://tiles.maaamet.ee/tm/wmts/1.0.0/foto/default/LEST/{z}/{r}/{c}.jpg"


def res(z: int) -> float:
    """Meetrit piksli kohta tasemel z."""
    return _SCALE0 / (2 ** z) * 0.00028


def tile_m(z: int) -> float:
    """Plaadi külje pikkus meetrites."""
    return res(z) * TILE_PX


def tile_of(z: int, x: float, y: float) -> tuple[int, int]:
    """(rida, veerg) plaadist, mis sisaldab punkti."""
    t = tile_m(z)
    return int((TOP_Y - y) // t), int((x - LEFT_X) // t)


def tile_origin(z: int, r: int, c: int) -> tuple[float, float]:
    """Plaadi ülemise vasaku nurga (x, y)."""
    t = tile_m(z)
    return LEFT_X + c * t, TOP_Y - r * t


def tile_range(z: int, bbox) -> tuple[int, int, int, int]:
    """bbox=(xmin,ymin,xmax,ymax) -> r0, r1, c0, c1 (kaasa arvatud)."""
    xmin, ymin, xmax, ymax = bbox
    r0, c0 = tile_of(z, xmin, ymax)
    r1, c1 = tile_of(z, xmax, ymin)
    return r0, r1, c0, c1


@lru_cache(maxsize=None)
def _tr(src: str, dst: str) -> Transformer:
    return Transformer.from_crs(src, dst, always_xy=True)


def lest_to_wgs(x: float, y: float) -> tuple[float, float]:
    """-> (lat, lon)"""
    lon, lat = _tr("EPSG:3301", "EPSG:4326").transform(x, y)
    return lat, lon


def wgs_to_lest(lat: float, lon: float) -> tuple[float, float]:
    """-> (x, y)"""
    return _tr("EPSG:4326", "EPSG:3301").transform(lon, lat)
