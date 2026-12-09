import numpy as np
import pandas as pd

from Utils.geo_lookup import decode_geohash


class GeoDecoder:
    """Turns geohash trajectories into one lat/lon row per point (via Utils.geo_lookup)."""

    def token_to_latlon_from_token(self, token):

        if token is None or (isinstance(token, float) and np.isnan(token)):
            return (np.nan, np.nan)
        token = str(token).strip()
        if token in ["", "missing"]:
            return (np.nan, np.nan)

        return decode_geohash(token)

    def trajectory_to_latlon_df(
        self,
        df,
        orig_user_col="orig_user_id",
        traj_id_col="traj_id",
        traj_col="trajectory",
        user_col="user_id",
    ):
        records = []

        for orig_user_id, traj_id, user_id, trajectory in zip(
            df[orig_user_col], df[traj_id_col], df[user_col], df[traj_col]
        ):
            for token_index, timestamp in trajectory:
                lat, lon = self.token_to_latlon_from_token(token_index)

                if np.isnan(lat) or np.isnan(lon):
                    continue

                records.append(
                    (orig_user_id, traj_id, user_id, lat, lon, token_index, timestamp)
                )

        result = pd.DataFrame(
            records,
            columns=[
                orig_user_col,
                traj_id_col,
                user_col,
                "lat",
                "lon",
                "geohash",
                "timestamp",
            ],
        )
        result["timestamp"] = pd.to_datetime(result["timestamp"])
        return result
