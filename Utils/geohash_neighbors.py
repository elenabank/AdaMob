from geohash2 import geohash


def geohash_neighbors(g: str):
    lat, lon, lat_err, lon_err = geohash.decode_exactly(g)

    # Full cell size
    dlat = lat_err * 2
    dlon = lon_err * 2
    precision = len(g)

    neighbors = set()
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            if dx == 0 and dy == 0:
                continue
            n = geohash.encode(lat + dx * dlat, lon + dy * dlon, precision)
            neighbors.add(n)

    return neighbors
