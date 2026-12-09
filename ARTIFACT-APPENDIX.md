# Artifact Appendix

Paper title: Adaptive Protection of Mobility Data Against Re-Identification

Requested Badge(s):
  - [x] **Available**
  - [x] **Functional**
  - [ ] **Reproduced**

## Description

Adaptive Protection of Mobility Data Against Re-Identification, Elena Bank (BIFOLD & TU Berlin), Anne Josiane Kouam (Inria & TU Berlin), Konrad Rieck (BIFOLD & TU Berlin), 2026.

This artifact contains the implementation of AdaMob, an iterative privacy
mechanism for mobility trajectories, and everything needed to evaluate it:

- `Perturbation/`: AdaMob. In each iteration a TULER trajectory-user-linking (TUL)
  model is trained on the current data, users are grouped into anonymity sets,
  and the trajectories with the lowest prediction entropy are perturbed by a beam
  search that replaces locations with neighbouring locations of other users in the
  same anonymity set, until each anonymity set reaches the entropy target.
- `Anonymisation_Baselines/`: the comparison methods geo-indistinguishability (GI),
  BPUCAL and k-scale.
- `Generalizability/`: re-identification of the perturbed data with four TUL
  models (TULER, S2TUL, ScaleTUL, LDA).
- `Utility_Tests/`: utility of the perturbed data (mobility statistics and
  next-location prediction).
- `Data_Preprocessing/`: preprocessing of the Foursquare NYC check-ins.
- `configs/Foursquare_NYC/`: the configurations of all experiments in the paper.

### Security/Privacy Issues and Ethical Concerns

The artifact does not disable any security mechanism and does not run exploits.
The Docker image runs without extra privileges; only the `Data/` folder is mounted.

It uses the public Foursquare TSMC2014 NYC check-in dataset (Yang et al., IEEE
TSMC: Systems, 2015), in which user IDs are already anonymized. The original file
is not redistributed but downloaded from the authors' public URL; the repository
contains only the preprocessed version (geohash cells of about 150 m, 30-minute
time slots). The re-identification models only link trajectories to these
anonymized user IDs.

## Basic Requirements

### Hardware Requirements

- Functional test (`./test.sh`): can run on a laptop (no special hardware
  requirements), 8 GB RAM recommended.
- Full experiments: an NVIDIA GPU is recommended. ScaleTUL requires a CUDA GPU.
  The paper results were produced on an NVIDIA A40 (48 GB) with CUDA 12.8.

### Software Requirements

1. OS: Debian GNU/Linux 13 (trixie) for the experiments, Ubuntu 24.04 for
   development; any OS with Docker works.
2. OS packages: none besides Docker (or Python 3.13 without Docker).
3. Container runtime: Docker 29.10.0 (rootless). For the GPU image additionally
   the NVIDIA Container Toolkit.
4. Python 3.13 (base image `python:3.13-slim`).
5. Python packages with versions: `requirements.txt` (torch 2.10.0,
   torch-geometric 2.7.0, numpy 2.4.2, pandas 3.0.1, scikit-learn 1.8.0,
   gensim 4.4.0, pygeohash 3.2.2, ...); for ScaleTUL also
   `requirements-gpu.txt` (mamba-ssm 2.3.2.post1), which needs the CUDA toolkit
   (nvcc) to install and is therefore not part of the Docker images.
6. ML models: none need to be downloaded; all models are trained by the scripts.
7. Datasets: Foursquare TSMC2014 NYC. The preprocessed files used by all
   experiments are included in `Data/Foursquare_NYC/`.
   `Data_Preprocessing/scripts/download_foursquare.py` downloads the original
   file (SHA-256 checked) if the preprocessing should be repeated.

### Estimated Time and Storage Consumption

- Functional test: about 5 human-minutes + 25 compute-minutes on a CPU with
  `--with-preprocessing` (measured: 22 minutes), or about 5 compute-minutes on a
  GPU; about 100 MB disk space (about 25 MB of it for the preprocessing).
- Docker image: about 1.2 GB (CPU) / 10.3 GB (GPU).
- Full experiments (GPU): about 23 compute-hours on one NVIDIA A40, almost all of
  it for the 17 AdaMob configurations (about 21 hours; see the experiments below
  for details). Storage: about 4.5 GB, mostly the per-iteration results of the
  AdaMob runs (about 200 MB per configuration).

## Environment

### Accessibility

https://github.com/elenabank/AdaMob/tree/master

### Set Up the Environment

```bash
git clone https://github.com/elenabank/AdaMob.git
cd AdaMob
docker build -t adamob .                                       # CPU
# docker build --build-arg TORCH_VARIANT=cu128 -t adamob-gpu .  # GPU (CUDA 12.8)
```

Without Docker (Python 3.13):

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu   # or .../whl/cu128
pip install -r requirements.txt
pip install --no-build-isolation -r requirements-gpu.txt   # only for ScaleTUL (GPU + CUDA toolkit/nvcc)
```

All commands below are run from the repository root. With Docker, prefix them with
`docker run --rm -v "$PWD/Data:/app/Data" adamob` (GPU: `docker run --rm --gpus all
-v "$PWD/Data:/app/Data" adamob-gpu`).

### Testing the Environment

```bash
docker run --rm -v "$PWD/Data:/app/Data" adamob ./test.sh
```

`test.sh` runs a reduced version of the whole evaluation on the included data, in a
separate folder `Data/FunctionalTest/`:

1. AdaMob with the baseline configuration, but only 2 iterations and 5 training
   epochs (`configs/functional_test.json`),
2. the GI baseline with r = 200 m,
3. re-identification with LDA, S2TUL and TULER (1 epoch each; ScaleTUL only with a GPU) on the
   original, the AdaMob and the GI training data,
4. the utility evaluation of the AdaMob and GI data,

and prints a summary and the total time. The full output is also saved to
`Data/logs/test_<date>_<time>.log`. `./test.sh --with-preprocessing` additionally downloads the
original dataset, repeats the preprocessing and compares the result with the
included files.

Expected output: the run ends with `Functional test finished.` and a summary like
the following (measured on a GPU; exact values vary between machines):

```
Re-identification on the original test set (lower acc / higher entropy = more private):
                  data model  acc@1  acc@5  entropy_mean
                  orig s2tul  0.973  0.993         1.421
                  orig   lda  0.973  0.988         0.004
                  orig tuler  0.999  0.999         0.110
adamob_functional_test s2tul  0.916  0.959         1.801
adamob_functional_test   lda  0.903  0.931         0.003
adamob_functional_test tuler  0.976  0.999         0.439
                 GI200 s2tul  0.611  0.883         2.915
                 GI200   lda  0.795  0.816         0.001
                 GI200 tuler  0.738  0.989         1.203

Utility of adamob_functional_test (Hellinger distance to original; lower = more similar):
               metric  hellinger_distance
         stationarity               0.199
       repetitiveness               0.064
     unique_locations               0.227
radius_of_gyration_km               0.224
Next-location prediction (Markov), original vs. perturbed training data:
         metric  original_train_accuracy  perturbed_train_accuracy
 top_1_accuracy                    0.729                     0.706
 top_5_accuracy                    0.824                     0.794
top_10_accuracy                    0.840                     0.808

Utility of GI200 (Hellinger distance to original; lower = more similar):
               metric  hellinger_distance
         stationarity               1.000
       repetitiveness               1.000
     unique_locations               0.920
radius_of_gyration_km               0.082
Next-location prediction (Markov), original vs. perturbed training data:
         metric  original_train_accuracy  perturbed_train_accuracy
 top_1_accuracy                    0.729                     0.044
 top_5_accuracy                    0.824                     0.056
top_10_accuracy                    0.840                     0.065
```

What to check: on the original data the TUL models identify almost all test
trajectories (acc@1 close to 1). After 2 AdaMob iterations, accuracy is already
lower and the TULER entropy higher, while the utility stays close to the original
(small Hellinger distances, almost the same next-location accuracy). GI reduces
re-identification more, but destroys utility (Hellinger distances close to 1,
next-location accuracy close to 0). With only 2 iterations and 1-5 epochs the
values are much weaker than in the paper.

## Artifact Evaluation

### Main Results and Claims

The paper evaluates on Foursquare NYC and Shanghai; only Foursquare NYC is included
in this artifact (see Limitations), so the experiments below reproduce the NYC
results.

#### Main Result 1: AdaMob protects against re-identification by TULER

After AdaMob, the TULER model that guides the perturbation re-identifies far
fewer trajectories. AdaMob substantially reduces re-identification and increases
prediction ambiguity across both datasets. While k-anonymity achieves stronger
overall protection, the effectiveness of other protection methods varies across
datasets. Supported by experiments 2, 4 and 5 (`adamob_baseline`), figure 4
and table 3.

#### Main Result 2: Better privacy-utility trade-off than the baselines

AdaMob preserves statistical and downstream utility while achieving a favorable
privacy–utility trade-off for high-utility mobility data publication. Supported by
experiments 2-5, figures 5, 6 and 12 and table 6.

#### Main Result 3: The protection transfers to other TUL models

AdaMob’s protection transfers beyond the TULER surrogate, reducing re-identification across the evaluated feature-, sequence-, and graph-based attackers. Supported by experiment 4, figure 7, 11 and table 5.

#### Main Result 4: AdaMob exhibits adaptive behavior
AdaMob concentrates protection on vulnerable trajectories and privacy-relevant locations, while its adaptive components jointly regulate the privacy–utility trade-off. Supported by
experiments 2, 4 and 5 (`adamob_baseline` and the variants with random
components: `adamob_anonset_random`, `adamob_trajectories_random` (runs 1-3),
`adamob_locations_random`, `adamob_random_full`), figure 1, 8a, 8b, 13a and 13b.
The per-trajectory entropies and the perturbation details are in
`Data/Foursquare_NYC/results/perturbation/<experiment>/iter_<n>/` (Experiment 2).

#### Main Result 5: Influence of the parameters

AdaMob is robust across its parameters, with P providing the clearest control over protection strength.
Supported by experiments 2, 4 and 5 (`adamob_P10/40/60/80`, `adamob_k5/9`,
`adamob_alpha0.5/0.7`, `adamob_gamma0.4/0.6`, each compared with
`adamob_baseline`), figure 8c, 9, 13c and 14.

### Experiments

`./run_experiments.sh <stage>` runs Experiments 2-5 with all configurations of the
paper (stages `perturbation`, `baselines`, `reid`, `utility` or `all`). It saves
the output to `Data/logs/experiments_<date>_<time>.log` and the runtime of every
single run to `Data/logs/experiments_times.csv`. With the GPU image:

```bash
docker build --build-arg TORCH_VARIANT=cu128 -t adamob-gpu .
docker run --rm -it --gpus all -v "$PWD/Data:/app/Data" adamob-gpu ./run_experiments.sh all
```

The commands below are what the script runs for each stage.

#### Experiment 1 (optional): Preprocessing

- Time: 2 human-minutes + 1 compute-minute (CPU; measured: 22 seconds).

```bash
python -m Data_Preprocessing.scripts.download_foursquare --out-dir Data/_rebuild/Foursquare_NYC/raw
python -m Data_Preprocessing.scripts.preprocess --dataset Foursquare_NYC --data-root Data/_rebuild
python -m Data_Preprocessing.scripts.compare_preprocessing Data/Foursquare_NYC Data/_rebuild/Foursquare_NYC
```

Expected: 62 users and 5,200 trajectories (4,160 train / 1,040 test). The last
command compares the rebuilt files with the included ones and should print:

```
raw/train.csv: 4160 vs 4160 rows, only in reference: 0, only in new: 0, differing values: {'trajectory': 27}
raw/test.csv: 1040 vs 1040 rows, only in reference: 0, only in new: 0, differing values: {'trajectory': 5}
raw/train_orig_latlon.csv: 103374 vs 103374 rows, only in reference: 0, only in new: 0, differing values: {'geohash': 27, 'lon': 27}
raw/test_orig_latlon.csv: 25841 vs 25841 rows, only in reference: 0, only in new: 0, differing values: {'geohash': 5, 'lon': 5}
mappings/geohash_neighbors.csv: 3604 vs 3604 rows, only in reference: 8, only in new: 8, differing values: none
mappings/user_to_idx.pkl: identical
```

That is, the same users, trajectories and split, except for 32 check-ins whose
geohash cell differs (see Limitations).

#### Experiment 2: AdaMob

- Time: 5 human-minutes + about 75 GPU-minutes per configuration, about 21
  GPU-hours for all 17.

```bash
./run_experiments.sh perturbation
# or individually:
for cfg in configs/Foursquare_NYC/adamob_*.json; do
    python -m Perturbation.scripts.run_pipeline --dataset Foursquare_NYC --config "$cfg"
done
```

Each run writes `Data/Foursquare_NYC/perturbed/train_<experiment>.csv` (and
`_latlon.csv`), and the per-iteration results (entropy per anonymity set and per
trajectory, perturbation details) to
`Data/Foursquare_NYC/results/perturbation/<experiment>/iter_<n>/`. A run stops when
all anonymity sets reach the entropy target or after 30 iterations. Interrupted runs
continue from the last completed iteration.

#### Experiment 3: Baselines

- Time: 5 human-minutes + about 25 compute-minutes for all 18 configurations
  (k-scale and GI about 10 seconds each, BPUCAL about 3.5 minutes each).

```bash
./run_experiments.sh baselines
# or individually:
for k in 3 5 7 9 15 20; do
    python -m Anonymisation_Baselines.scripts.run_pipeline --dataset Foursquare_NYC --method kscale --config kscale_$k.json
done
for r in 50 150 200 300 500 800; do
    python -m Anonymisation_Baselines.scripts.run_pipeline --dataset Foursquare_NYC --method gi --config gi_$r.json
done
for p in 00 10 20 40 60 80; do
    python -m Anonymisation_Baselines.scripts.run_pipeline --dataset Foursquare_NYC --method bpucal --config bpucal_$p.json
done
```

Each run writes `Data/Foursquare_NYC/perturbed/train_<NAME>.csv` (e.g. `GI200`,
`KScale3`, `BPUCAL20`) and Word2Vec embeddings for it.

#### Experiment 4: Re-identification

- Time: 5 human-minutes + about 3 GPU-minutes per experiment, about 2 GPU-hours
  for all 36 (`orig` and the 35 outputs of Experiments 2 and 3; without ScaleTUL).

```bash
./run_experiments.sh reid   # orig and every output of Experiments 2 and 3
# or for chosen experiments:
python -m Generalizability.run_all_models --dataset Foursquare_NYC \
    --experiments orig adamob_baseline GI200 KScale3 BPUCAL20
```

ScaleTUL is skipped in the Docker images (no mamba-ssm, see Limitations); run this
stage in a Python environment with `requirements-gpu.txt` to include it.

For each experiment, `Data/Foursquare_NYC/results/re-identification/<experiment>/summary.csv`
contains acc@1/3/5/10/20 and the mean prediction entropy on the original test set
for every model.

#### Experiment 5: Utility

- Time: 2 human-minutes + about 6 compute-seconds per experiment, about 4
  compute-minutes for all 35.

```bash
./run_experiments.sh utility
# or for chosen experiments:
python -m Utility_Tests.scripts.run_utility --dataset Foursquare_NYC \
    --experiments adamob_baseline GI200 KScale3 BPUCAL20
```

For each experiment, `Data/Foursquare_NYC/results/utility_outputs_v2/<experiment>/`
contains `statistical_utility_summary.csv` (Hellinger distance of the mobility
statistics to the original data), `downstream_utility_summary.csv` (Markov
next-location prediction accuracy) and `utility_summary.json`.

## Limitations

- The Shanghai dataset used in the code is not included (size).
  The preprocessing code for it is kept.
- ScaleTUL requires a CUDA GPU and mamba-ssm (no CPU implementation). mamba-ssm
  must be compiled with the CUDA toolkit, so it is not in the Docker images; ScaleTUL
  runs in a Python environment set up as described above. `run_all_models` skips
  it if no GPU or no mamba-ssm is available.
- Repeating the preprocessing from the original data gives identical files except
  for 32 check-ins (27 train / 5 test trajectories) whose longitude differs
  slightly and therefore falls into the neighbouring geohash cell (and 8 entries
  of the geohash neighbour list that follow from it). The included preprocessed
  files are those used in the paper.
- Training on GPUs is not fully deterministic, so re-runs give slightly different
  numbers. The random-replacement baselines (`adamob_locations_random`,
  `adamob_random_full`) are now seeded per trajectory; their re-runs will
  differ from the paper values within the expected random variation.
- The full set of experiments takes about 23 GPU-hours; `test.sh` is the
  reduced-scale version for the Functional badge.

## Notes on Reusability

- New experiments only need a new JSON file in `configs/<Dataset>/` (all
  parameters are listed in `configs/Foursquare_NYC/adamob_baseline.json`).
- Other datasets: any check-in data with user ID, timestamp and coordinates can be
  preprocessed into `Data/<Dataset>/` by adding a reader in
  `Data_Preprocessing/scripts/preprocess.py`; all other scripts take `--dataset`.
- The re-identification and utility evaluations work on any perturbed training
  set in the same CSV format, so they can be used to evaluate other mechanisms.
