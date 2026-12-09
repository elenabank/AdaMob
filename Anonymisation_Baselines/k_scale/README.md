# k-scale

Reimplementation of the anonymisation baseline from **"k-scale: k-Anonymizing
Millions of Trajectories"** (Mishra & Fiore, IEEE INFOCOM 2026,
[github.com/nds-group/k-scale](https://github.com/nds-group/k-scale)).

## Why "reimplementation" and not a port

The published k-scale code is a single exploratory notebook
(`Source/k-scale.ipynb`) hardcoded to the authors' private CDR/GPS datasets,
with globals that depend on cell-execution order and dead/commented-out
branches. More importantly, the step that decides *which* users get grouped
together isn't pinned down anywhere in the public repo: the notebook tries
about ten ad-hoc distance metrics without indicating which one produced the
paper's results, and the authors' own reproduction notebook
(`Evaluation/eval_k-scale.ipynb`) confirms the actual invocation used isn't
in the published material. A literal port therefore wasn't possible; this
module reimplements the two well-defined pieces cleanly instead, matching
the interface of the other baselines (`run_gi`, `run_bpucal`).

## Algorithm

1. **Grouping** ([grouping.py](grouping.py)) — every user is matched with
   their k-1 nearest neighbours by mobility-profile similarity: each user is
   represented by their center of mass + radius of gyration (standard
   mobility features, Gonzalez et al. 2008), and neighbours are found via
   great-circle distance between centers plus the difference in radius of
   gyration. This is the best-defined of the notebook's candidate metrics
   (its "activity space overlap" variant) and stands in for the step the
   published code leaves unspecified. Groups are personal (each user has
   their own k-1 neighbours), not a global partition into disjoint sets of
   k - this mirrors the notebook's own per-user `compareDistancesNN` usage.

2. **Merge** ([kmerge.py](kmerge.py)) — for each user's group, all members'
   check-ins are pooled and sorted by time, then greedily partitioned into
   consecutive segments, each closed the instant it contains at least one
   check-in from every one of the k members. Every segment becomes a shared
   spatiotemporal bounding box (lat/lon/time min-max) - within it, the k
   users are indistinguishable. The original notebook instead solves this
   with a dynamic program that minimizes total generalization cost
   (time-span x spatial-span) across all valid segmentations; this
   reimplementation trades that optimality for O(n) time instead of the
   DP's O(n²), which matters here (Shanghai alone has ~10M check-ins, and a
   k-scale group's point pool is k times one user's check-in count) - the
   same scalability trade-off "k-scale" itself is about.

3. **Output** ([k_scale.py](k_scale.py)) — `run_kscale(df, k)` takes a
   `(user_id, lat, lon, timestamp)` DataFrame and returns one row per
   original check-in with:
   - `orig_user_id`, `traj_id` - carried straight through unchanged when the
     input has them (e.g. `train_orig_latlon.csv`), same as
     geo_indistinguishability/bpucal, since k-scale doesn't change which
     original check-in a row is, only its lat/lon
   - `user_id`, `timestamp` - unchanged
   - `lat`, `lon` - the generalization box's centroid (so this baseline
     slots into the same `postprocess_perturbed_data` pipeline as GI/BPUCAL)
   - `box_lat_min`, `box_lat_max`, `box_lon_min`, `box_lon_max`,
     `box_ts_min`, `box_ts_max` - the actual generalization region, kept so
     callers can inspect anonymization strength rather than only ever
     seeing the collapsed point

## Usage

Via the shared CLI/config pipeline (mirrors `Perturbation/scripts/run_pipeline.py`):

```bash
python -m Anonymisation_Baselines.scripts.run_pipeline --dataset Foursquare_NYC --method kscale --config kscale_3.json
```

The config sets `k`, e.g. `{"method": "kscale", "experiment_name": "KScale3", "k": 3}`.

Or directly:

```python
from Anonymisation_Baselines.k_scale.k_scale import run_kscale

df_generalized = run_kscale(df, k=3)  # df: user_id, lat, lon, timestamp
```
