# ScaleTUL

Integration of **ScaleTUL: Scalable Trajectory-User Linking with Dual-Stream
Representation Networks** (Zhang et al., AAAI 2025) into our
re-identification pipeline, with the same interface as TULER. The original
code can be found under https://github.com/sleevefishcode/ScalableTUL/tree/main/ScaleTUL_code.
We stay as close to the original as possible; each change is marked or commented in the code.

## How ScaleTUL works

1. **Stage 1 (contrastive):** an LSTM + Mamba encoder is trained with a
   supervised contrastive loss. Each trajectory is contrasted with a copy of
   itself with 90% of its points removed, and with the other trajectories in
   the batch; trajectories of the same user count as positives.
2. **User prototypes:** the mean encoding of each user's training
   trajectories.
3. **Stage 2 (predictor):** with the encoder frozen, an MLP learns to map a
   trajectory's encoding onto its user's prototype.
4. **Prediction:** the user whose prototype is most similar (cosine
   similarity).

## Differences from the original

**Note: ScaleTUL uses timestamps.** Unlike TULER, S2TUL and LDA, which only
see the locations (TULER and S2TUL their order, LDA not even that), ScaleTUL
also gets the time of each point: an hour-of-day embedding in both branches
and a learned encoding of the timestamp in the Mamba branch. This is part of
the original model and it gives ScaleTUL information the other
models don't have, which matters when comparing their results.

**Validation split per user.** The original holds out a random 20% of all
training trajectories, which can leave a user without any training
trajectory. We hold out 20% per user and always keep at least one in
training. The split happens before augmentation. Both stages pick their best
epoch and stop early on this validation set, as in the original. ScaleTUL
therefore trains on 20% fewer trajectories than TULER.

**Augmentation without exact copies.** The original joins consecutive
trajectories until they have ≥7 and ≥14 points, but also re-adds a single
trajectory that reaches the threshold on its own. Since our days have at
least 7 points, that would mostly duplicate the data. We only add joined
trajectories made of at least two trajectories, so on our data the
augmentation adds very few.

**No categories.** Our data has no POI categories, so the category
embedding is removed.

**Probabilities and entropy.** ScaleTUL outputs similarities, not
probabilities. For entropy and the per-trajectory predictions we use
`softmax(similarity / 0.1)`, with the contrastive temperature 0.1.

Smaller fixes:
- Hour of day is taken from our local timestamps, without the original's
  fixed +8 h offset.
- Prototypes come from the best stage-1 checkpoint (the original's code
  crashes if early stopping never fires).

## Outputs

The same files as TULER (`model.pt`, `epoch_results.csv`,
`train_per_trajectory_predictions.csv`, `summary.csv`), plus
`val_summary.csv` with the validation accuracy. `epoch_results.csv` also
logs the test accuracy per stage-2 epoch for comparison with TULER; it is
not used to pick the epoch.
