import numpy as np


def haversine(p1, p2):
    """
    Great-circle distance (km) between (lat, lon) points p1 and p2. Built on
    numpy ufuncs rather than the math module so this transparently supports
    both plain scalar points and numpy arrays of points (broadcasting a
    scalar p2 against an array p1, e.g. to score many candidates against one
    reference point in a single vectorized call) - see
    Perturbation/privacy_pipeline/perturbation/smoothness.py for the
    vectorized use.
    """
    R = 6371  # km
    lat1, lon1 = map(np.radians, p1)
    lat2, lon2 = map(np.radians, p2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
