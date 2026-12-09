# AdaMob

This repository contains the code for an iterative privacy pipeline for
human mobility trajectories. Trajectories are perturbed (geohash tokens are
swapped for spatial neighbors via beam search) until they resist
re-identification by trajectory-user-linking (TUL) models, while a
smoothness/utility objective keeps the perturbation as small as possible.
The repository also includes several anonymization baselines to compare
against, a set of TUL models used to *measure* re-identification risk, and
utility metrics to check that perturbed data still preserves the mobility
patterns that make it analytically useful.

---

## Project Structure

The repository is organized around the pipeline stages a dataset moves
through:

1. **Data preprocessing** — `Data_Preprocessing/`
2. **Privacy pipeline and baselines** — `Perturbation/`, `Anonymisation_Baselines/`
3. **Re-identification (TUL) models** — `Generalizability/`
4. **Utility evaluation** — `Utility_Tests/`
5. **Shared helpers** — `Utils/`

---

## 1. Data Preprocessing (`Data_Preprocessing/`)

Turns raw check-ins into everything the rest of the pipeline expects. The
preprocessed Foursquare NYC files are already included under `Data/Foursquare_NYC/`;
to rebuild them from the original data:

```bash
python -m Data_Preprocessing.scripts.download_foursquare   # checks SHA-256
python -m Data_Preprocessing.scripts.preprocess --dataset Foursquare_NYC
```


- `scripts/preprocess.py` — stage 1 converts the raw Foursquare NYC /
  Shanghai CDR source data into a trajectory table with one row per
  (user_id, traj_id) check-in; stage 2 groups it into one row per trajectory,
  trains Word2Vec embeddings on the full vocabulary, builds the stratified
  train/test split, and writes every mapping file under
  `Data/<Dataset>/mappings/`.
- `scripts/preprocessing_utils.py` — the building blocks both stages use,
  including grouping check-ins into trajectories on an existing `traj_id`
  column (`build_trajectories_from_traj_id`).

See `scripts/README_preprocessing.md` for the full list of inputs/outputs.

## 2. Privacy Pipeline and Baselines

### `Perturbation/` — the core contribution

An iterative loop (`privacy_pipeline/pipeline.py`): trajectories are scored
for re-identification risk by a TULER model retrained every iteration
(`privacy_pipeline/tuler_scorer.py`), grouped into anonymity sets, and the
trajectories that haven't yet reached their entropy target are perturbed via
beam search (`privacy_pipeline/perturbation/`) — swapping geohash tokens for
spatial neighbors under a smoothness constraint — before the next iteration
re-scores them. Runs are entirely config-driven:

```bash
python -m Perturbation.scripts.run_pipeline --dataset Foursquare_NYC \
    --config adamob_baseline.json
```

`--config` names a file in `configs/<Dataset>/` (default
`adamob_baseline.json`); `--max_iterations` overrides the config for quick
test runs. The result is written to `Data/<Dataset>/perturbed/train_<experiment>.csv`.

### `Anonymisation_Baselines/` — comparison methods

Three independent anonymization baselines behind one shared CLI:

- **geo-indistinguishability** (`geo_indistinguishability/`) — Laplace noise
  on individual points.
- **BPUCAL** (`bpucal/`) — perturbs whole day-trajectories using a
  pretrained embedding space and TUL model.
- **k-scale** (`k_scale/`) — a reimplementation of the k-scale anonymization
  baseline (see its own [README](Anonymisation_Baselines/k_scale/README.md)
  for why it's a reimplementation rather than a port).

```bash
python -m Anonymisation_Baselines.scripts.run_pipeline \
    --dataset Foursquare_NYC --method kscale --config kscale_3.json
```

`--method` selects `gi` / `bpucal` / `kscale`; `--config` names a file in
`configs/<Dataset>/`.

## 3. Re-identification / TUL Models (`Generalizability/`)

Four trajectory-user-linking model families to measure how identifiable
a finished, perturbed dataset actually is:

- **TULER** (`TULER/`) — RNN-based TUL model.
- **LDA** (`LDA/`) — Linear Discriminant Analysis on bag-of-locations features.
- **S2TUL** (`S2TUL/`) — graph-based TUL model.
- **ScaleTUL** (`ScaleTUL/`) — contrastive representation-based TUL model.

```bash
python -m Generalizability.run_all_models --dataset Foursquare_NYC \
    --experiments orig adamob_baseline GI200
```

Trains each model on `perturbed/train_<experiment>.csv` (`orig`: the unperturbed
training set), tests on the original test set, and writes accuracy/entropy
metrics to `Data/<Dataset>/results/re-identification/<experiment>/`.
ScaleTUL needs a CUDA GPU and `mamba-ssm` (`requirements-gpu.txt`, built with the
CUDA toolkit; not included in the Docker images) and is skipped otherwise.

## 4. Utility Evaluation (`Utility_Tests/`)

Compares original vs. perturbed data on mobility statistics (entropy,
regularity, radius of gyration), a second-order Markov next-location
predictor, and distribution-level comparisons (`utility/`), so a privacy
improvement can be weighed against its utility cost:

```bash
python -m Utility_Tests.scripts.run_utility --dataset Foursquare_NYC \
    --experiments adamob_baseline GI200
```

## 5. Shared Helpers (`Utils/`)

CLI argument parsing, config lookup and dataset directory layout (`cli.py`),
loading embeddings/mappings (`artifacts.py`), geohash decoding/neighbor lookup
(`geo.py`, `geo_lookup.py`, `geohash_neighbors.py`), Word2Vec embedding training (`embeddings.py`),
trajectory parsing (`trajectory_parser.py`), and evaluation metrics
(`metrics.py`, `metrics_v2.py`).

---

## Data

The experiments use the Foursquare NYC check-ins of the TSMC2014 dataset
(Yang et al., "Modeling User Activity Preference by Leveraging User Spatial
Temporal Characteristics in LBSNs", IEEE TSMC: Systems, 2015). The original file
is not redistributed; `Data_Preprocessing/scripts/download_foursquare.py` fetches
it. The preprocessed files the experiments start from are included:

```
Data/Foursquare_NYC/
├── raw/          # train.csv, test.csv, train_orig_latlon.csv, test_orig_latlon.csv (included)
├── mappings/     # user_to_idx.pkl, geohash_neighbors.csv, wv_*_orig.pkl (included)
├── embeddings/   # embeddings_orig.pt (included); baselines add their own
├── models/       # cached TUL model checkpoints (created)
├── anonymity_sets/  # cached initial anonymity sets (created)
├── perturbed/    # output of Perturbation and Anonymisation_Baselines (created)
└── results/      # evaluation output (created)
configs/Foursquare_NYC/  # experiment configs used in the paper
```

The Shanghai code path is kept in `Data_Preprocessing`, but the Shanghai data is
not included.

## Installation

With Docker (CPU by default; `--build-arg TORCH_VARIANT=cu128` for CUDA 12.8):

```bash
docker build -t adamob .
docker run --rm -v "$PWD/Data:/app/Data" adamob \
    python -m Perturbation.scripts.run_pipeline --dataset Foursquare_NYC --max_iterations 1
```

Or with Python 3.13 and pip:

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu   # or .../whl/cu128
pip install -r requirements.txt
pip install --no-build-isolation -r requirements-gpu.txt   # only for ScaleTUL (GPU + CUDA toolkit/nvcc)
```

### Quick functional test

`./test.sh` runs a reduced version of the whole pipeline on CPU (2 perturbation
iterations, one GI baseline, re-identification and utility) in a separate
`Data/FunctionalTest/` folder and prints a summary; `./test.sh --with-preprocessing`
additionally downloads and rebuilds the data. In Docker:

```bash
docker run --rm -v "$PWD/Data:/app/Data" adamob ./test.sh
```

### Full experiments

`./run_experiments.sh perturbation|baselines|reid|utility|all` runs all paper
configurations (GPU recommended) and records the runtime of each run in
`Data/logs/experiments_times.csv`; see ARTIFACT-APPENDIX.md.

The paper results were produced on an NVIDIA A40 (CUDA 12.8). A GPU is
recommended for full runs but not required, except for ScaleTUL.

## Reproducibility Notes

- Perturbation runs seed Python/NumPy/PyTorch (seed 42) and set
  `torch.backends.cudnn.deterministic = True`.
- All experiment parameters (model hyperparameters, perturbation strategy,
  anonymity-set size, etc.) live in the JSON config files under
  `configs/<Dataset>/`, not in the scripts themselves.
- Rebuilding the preprocessed files from the original data reproduces them
  except for 32 check-ins (27 train / 5 test trajectories) whose geohash
  differs; see `Data_Preprocessing/scripts/README_preprocessing.md`.
- Exact numerical results may vary slightly with PyTorch/CUDA version due to
  nondeterminism in GPU training.

## License

Licensed under the GNU General Public License v2.0 — see
[LICENSE](LICENSE).
