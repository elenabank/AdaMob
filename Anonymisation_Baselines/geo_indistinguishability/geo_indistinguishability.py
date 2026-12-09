from multiprocessing import Pool, cpu_count

import numpy as np
from mpmath import lambertw
from numba import njit, prange

"""
This code was provided by a collegue adapted for our pipeline 
"""

# not needed: grid_info = pd.read_csv("nagoya_grid_boundaries.csv")


# ---------------------- Step 1: Fast coordinate transformation ----------------------
@njit(parallel=True)
def add_vector_to_pos_numba(lat_array, lon_array, r_array, theta_array):
    """
    Takes a lat/lon point and displaces it by a distance r in direction theta using spherical geometry (the haversine-style formula)
    """
    earth_radius = 6378137  # in meters

    n = lat_array.shape[0]
    lat_new = np.empty(n)
    lon_new = np.empty(n)

    for i in prange(n):
        ang_dist = r_array[i] / earth_radius
        lat1 = np.radians(lat_array[i])
        lon1 = np.radians(lon_array[i])

        lat2 = np.arcsin(
            np.sin(lat1) * np.cos(ang_dist)
            + np.cos(lat1) * np.sin(ang_dist) * np.cos(theta_array[i])
        )
        lon2 = lon1 + np.arctan2(
            np.sin(theta_array[i]) * np.sin(ang_dist) * np.cos(lat1),
            np.cos(ang_dist) - np.sin(lat1) * np.sin(lat2),
        )
        lon2 = (lon2 + 3 * np.pi) % (2 * np.pi) - np.pi

        lat_new[i] = np.degrees(lat2)
        lon_new[i] = np.degrees(lon2)

    return lat_new, lon_new


# ---------------------- Step 2: Laplace inverse gamma ----------------------
def inverse_cumulative_gamma(args):
    """
    Converts a uniform random sample z into a Laplace-distributed radius using the inverse CDF of the planar Laplace distribution.
    Uses the Lambert W function (lambertw) to solve it analytically.
    """
    epsilon, z = args
    x = (z - 1) / np.e
    return -(float(lambertw(x, -1).real) + 1) / epsilon


# ---------------------- Step 3: Parallel Laplace noise ----------------------
def generate_laplace_noise_parallel(epsilon, n_points):
    """
    Generates n_points random angles (uniform over 0–2π) and radii (from the Laplace inverse CDF)
    """

    theta = np.random.rand(n_points) * 2 * np.pi
    z = np.random.rand(n_points)

    with Pool(processes=cpu_count()) as pool:
        r = pool.map(inverse_cumulative_gamma, [(epsilon, zi) for zi in z])

    return np.array(r), theta


# ----------------------  pipeline ----------------------
def process_and_perturb(df, radius):  # also calculate for 400, 600, 800, 1000
    """
    Not needed:
    # Prepare grid mapping
    grid_boundaries[["x", "y"]] = grid_boundaries["Grid Label"].str.split(",", expand=True).astype(int)
    grid_boundaries[["Latitude", "Longitude"]] = grid_boundaries["Center (Latitude, Longitude)"] \
    .str.replace(" ", "") \
    .str.split(",", expand=True) \
    .astype(float)

    # Merge center locations
    df = df.merge(grid_boundaries[["x", "y", "Latitude", "Longitude"]], on=["x", "y"], how="left")
    """
    lat_array = df["lat"].values
    lon_array = df["lon"].values

    epsilon = 1 / radius
    r, theta = generate_laplace_noise_parallel(epsilon, len(lat_array))
    lat_noisy, lon_noisy = add_vector_to_pos_numba(lat_array, lon_array, r, theta)

    df_perturbed_latlon = df.copy()
    df_perturbed_latlon["lat"] = lat_noisy
    df_perturbed_latlon["lon"] = lon_noisy

    return df_perturbed_latlon


def run_gi(df, radius):

    np.random.seed(42)
    print(
        f"Before clustering: {len(df)} points, Unique locations: {df[['lat', 'lon']].drop_duplicates().shape[0]}"
    )
    df_perturbed_latlon = process_and_perturb(df, radius)
    print(
        f"After perturbation: {len(df_perturbed_latlon)} points, Unique locations: {df_perturbed_latlon[['lat', 'lon']].drop_duplicates().shape[0]}"
    )

    return df_perturbed_latlon
