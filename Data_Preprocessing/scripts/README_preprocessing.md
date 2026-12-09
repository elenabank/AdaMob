# Preprocessing

`preprocess.py` turns the original Foursquare NYC (or Shanghai CDR) data into
everything the rest of the repository reads from `Data/<Dataset>/`. Run it
from the repository root:

```bash
python -m Data_Preprocessing.scripts.download_foursquare   # original TSMC2014 file, SHA-256 checked
python -m Data_Preprocessing.scripts.preprocess --dataset Foursquare_NYC
python -m Data_Preprocessing.scripts.preprocess --dataset Shanghai --raw <dir with .xlsx files>
```

`--raw` defaults to `Data/Foursquare_NYC/raw/dataset_TSMC2014_NYC.txt`
(the original, tab-separated TSMC2014 file) or `Data/Shanghai/raw/shanghai_cdr/`.
`--data-root` (default `Data`) changes where everything is written. The
preprocessed NYC files are already in the repository; to compare a rebuild
against them without overwriting them:

```bash
mkdir -p /tmp/rebuild/Foursquare_NYC/raw
python -m Data_Preprocessing.scripts.download_foursquare --out-dir /tmp/rebuild/Foursquare_NYC/raw
python -m Data_Preprocessing.scripts.preprocess --dataset Foursquare_NYC --data-root /tmp/rebuild
python -m Data_Preprocessing.scripts.compare_preprocessing Data/Foursquare_NYC /tmp/rebuild/Foursquare_NYC
```

## Steps

1. Convert UTC timestamps to local time (NYC).
2. Discretize locations to geohash precision 7 (cell centers) and time to
   30-minute slots, keeping the most visited location per slot.
3. Keep users with at least 7 valid days, where a valid day has at least 7
   *observed* records.
4. Complete missing slots in home (23:00–05:00) and work (10:00–12:00,
   14:00–17:00) periods.
   - NYC: home and work come from each user's most frequent "Home (private)"
     and "Office" venues. A missing one is replaced by the user's most visited
     location in that period. Users without any of these venue labels are not
     completed.
   - Shanghai: home and work are the most visited locations in those periods.
5. Keep each user's 100 days with the most records. Each day is one trajectory.
6. Build trajectories, train Word2Vec embeddings on the full vocabulary, and
   split 80/20 into train/test, stratified by user (`random_state=42`).

## Outputs (under `Data/<Dataset>/`)

```text
raw/foursquare_nyc.csv                   trajectory table (one row per point)
raw/foursquare_nyc_incl_geohashes.csv    same, with a geohash column
raw/train.csv, raw/test.csv              one row per trajectory
raw/train_orig_latlon.csv, raw/test_orig_latlon.csv   one row per point, with lat/lon
mappings/user_to_idx.pkl                 original user id -> model index
mappings/geohash_neighbors.csv           neighbors of every geohash cell
mappings/wv_*_orig.pkl, embeddings/embeddings_orig.pt   Word2Vec vocabulary and vectors
results/preprocessing/statistics.txt     dataset statistics after each step
```

## Comparing with the shipped files

```bash
python -m Data_Preprocessing.scripts.compare_preprocessing <shipped Data/Foursquare_NYC> <new Data/Foursquare_NYC>
```

A run from the original data gives the same 62 users, 5,200 trajectories,
129,215 points and the same train/test split as the shipped files, except:

- 32 points (27 train and 5 test trajectories) lie one geohash cell further east.
- The order of trajectories within a user in `train.csv`/`test.csv` (and
  thus `row_id`) may differ. The shipped files were sorted with an unstable
  sort whose order depends on the numpy version and CPU.
- Word2Vec embeddings differ between runs.
