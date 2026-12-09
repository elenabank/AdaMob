"""Geohash <-> lat/lon conversion used across the repository, with a process-wide decode cache.

Decoding uses geohash2.decode_exactly() (cell center, rounded to 5 decimals);
geohash2.decode() would truncate to the cell's precision.
"""

import geohash2 as geohash

_decode_cache: dict[str, tuple[float, float]] = {}


def encode_geohash(lat: float, lon: float, precision: int = 7) -> str:
    return geohash.encode(lat, lon, precision=precision)


def decode_geohash(gh: str, ndigits: int = 5) -> tuple[float, float]:
    """(lat, lon) cell-center of a geohash token, cached process-wide."""
    cached = _decode_cache.get(gh)
    if cached is not None:
        return cached
    lat, lon, _, _ = geohash.decode_exactly(gh)
    result = (round(lat, ndigits), round(lon, ndigits))
    _decode_cache[gh] = result
    return result
