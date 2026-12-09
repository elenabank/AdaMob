import numpy as np
import pandas as pd


def _prepare_locations(
    df,
    latitude_col="latitude",
    longitude_col="longitude",
    location_col="latitude_longitude",
):
    df = df.copy()
    df[latitude_col] = pd.to_numeric(df[latitude_col], errors="coerce")
    df[longitude_col] = pd.to_numeric(df[longitude_col], errors="coerce")
    df = df.dropna(subset=[latitude_col, longitude_col])
    df[location_col] = (
        df[latitude_col].astype(str) + "_" + df[longitude_col].astype(str)
    )
    return df


def stationarity(sequence):
    n = len(sequence)
    if n <= 1:
        return 1.0
    stationary_transitions = sum(sequence[i] == sequence[i - 1] for i in range(1, n))
    return stationary_transitions / (n - 1)


def repetitiveness(sequence):
    n = len(sequence)
    if n <= 1:
        return 1.0
    return 1.0 - (len(set(sequence)) / n)


def haversine_distance(latitudes, longitudes, center_latitude, center_longitude):
    earth_radius_km = 6371.0088
    latitudes_rad = np.radians(latitudes)
    longitudes_rad = np.radians(longitudes)
    center_latitude_rad = np.radians(center_latitude)
    center_longitude_rad = np.radians(center_longitude)
    delta_latitude = latitudes_rad - center_latitude_rad
    delta_longitude = longitudes_rad - center_longitude_rad
    a = (
        np.sin(delta_latitude / 2) ** 2
        + np.cos(center_latitude_rad)
        * np.cos(latitudes_rad)
        * np.sin(delta_longitude / 2) ** 2
    )
    return 2 * earth_radius_km * np.arcsin(np.sqrt(a))


def radius_of_gyration(latitudes, longitudes):
    latitudes = np.asarray(latitudes, dtype=float)
    longitudes = np.asarray(longitudes, dtype=float)
    if len(latitudes) == 0:
        return np.nan
    center_latitude = latitudes.mean()
    center_longitude = longitudes.mean()
    distances_km = haversine_distance(
        latitudes, longitudes, center_latitude, center_longitude
    )
    return float(np.sqrt(np.mean(distances_km**2)))


def compute_stationarity(
    df,
    user_col="user_id",
    timestamp_col="timestamp",
    latitude_col="latitude",
    longitude_col="longitude",
    location_col="latitude_longitude",
):
    df = _prepare_locations(
        df,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
        location_col=location_col,
    )
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    results = []
    for user_id, group in df.groupby(user_col):
        group = group.sort_values(timestamp_col)
        value = stationarity(group[location_col].tolist())
        results.append({user_col: user_id, "stationarity": value})
    return pd.DataFrame(results)


def compute_repetitiveness(
    df,
    user_col="user_id",
    timestamp_col="timestamp",
    latitude_col="latitude",
    longitude_col="longitude",
    location_col="latitude_longitude",
):
    df = _prepare_locations(
        df,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
        location_col=location_col,
    )
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    results = []
    for user_id, group in df.groupby(user_col):
        group = group.sort_values(timestamp_col)
        value = repetitiveness(group[location_col].tolist())
        results.append({user_col: user_id, "repetitiveness": value})
    return pd.DataFrame(results)


def compute_unique_locations(
    df,
    user_col="user_id",
    latitude_col="latitude",
    longitude_col="longitude",
    location_col="latitude_longitude",
):
    df = _prepare_locations(
        df,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
        location_col=location_col,
    )
    results = (
        df.groupby(user_col)[location_col]
        .nunique()
        .rename("unique_locations")
        .reset_index()
    )
    return results


def compute_radius_of_gyration(
    df, user_col="user_id", latitude_col="latitude", longitude_col="longitude"
):
    df = _prepare_locations(df, latitude_col=latitude_col, longitude_col=longitude_col)
    results = []
    for user_id, group in df.groupby(user_col):
        value = radius_of_gyration(
            group[latitude_col].to_numpy(), group[longitude_col].to_numpy()
        )
        results.append({user_col: user_id, "radius_of_gyration_km": value})
    return pd.DataFrame(results)


def compute_all_mobility_statistics(
    df,
    user_col="user_id",
    timestamp_col="timestamp",
    latitude_col="latitude",
    longitude_col="longitude",
):
    stationarity_df = compute_stationarity(
        df,
        user_col=user_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )
    repetitiveness_df = compute_repetitiveness(
        df,
        user_col=user_col,
        timestamp_col=timestamp_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )
    unique_locations_df = compute_unique_locations(
        df, user_col=user_col, latitude_col=latitude_col, longitude_col=longitude_col
    )
    radius_df = compute_radius_of_gyration(
        df, user_col=user_col, latitude_col=latitude_col, longitude_col=longitude_col
    )
    results = stationarity_df.merge(repetitiveness_df, on=user_col, how="outer")
    results = results.merge(unique_locations_df, on=user_col, how="outer")
    results = results.merge(radius_df, on=user_col, how="outer")
    return results
