# Generalizability/ScaleTUL/privacy_pipeline/data.py
#
# Replaces ScalableTUL-main/ScaleTUL_code/{preprocess.py, loaddataset.py} and
# Mask_trajectory from utils.py.
#
# The original reads its own CSV format (user, [poi ids], [unix timestamps],
# [category ids]) and splits it itself. Our pipeline instead hands over a train
# dataframe (raw or perturbed) and a fixed test dataframe, both with a
# 'trajectory' column of [(geohash, "YYYY-MM-DD HH:MM:SS"), ...] as returned by
# the *first* value of Utils.trajectory_parser.parse_data_for_training (i.e.
# WITH timestamps - ScaleTUL needs them, unlike TULER).
#
# Pipeline in this module:
#   build_records()     dataframe -> list of Trajectory (poi ids, unix times)
#   split_train_val()   per-user (stratified) train/validation split
#   augment_records()   the original weekly / two-weekly merging (optional)
#   make_loader()       DataLoader with the original collate logic
#
# Torch is only needed for the Dataset/DataLoader part at the bottom.

import random
from collections import defaultdict, namedtuple
from datetime import datetime, timezone

import torch
from torch.utils.data import DataLoader, Dataset

# One trajectory. poi: location tokens (key_to_index + 1, so 0 stays padding),
# time: unix seconds per point, user_id: class label, traj_id: original
# trajectory id (None for trajectories created by augment_records).
Trajectory = namedtuple("Trajectory", ["poi", "time", "user_id", "traj_id"])


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def to_unix(ts):
    """
    "YYYY-MM-DD HH:MM:SS" -> unix seconds.

    Our timestamps are naive local times. We interpret them as UTC on purpose:
    then `unix % 86400 // 3600` is exactly the local wall-clock hour written in
    the string, which is what the hour embedding should see (see _hours()).
    TemporalEncoding gets these unix seconds unchanged, as in the original.
    """
    return int(datetime.fromisoformat(ts).replace(tzinfo=timezone.utc).timestamp())


def build_records(df, key_to_index, split_name=""):
    """
    Converts a dataframe with a timestamped 'trajectory' column into a list of
    Trajectory records.

    - Locations that are not in the vocabulary (key_to_index) are dropped
      TOGETHER WITH THEIR TIMESTAMP. (convert_key_to_index in
      Utils/trajectory_parser.py drops them from the location list only; doing
      that here would shift every later timestamp onto the wrong location.)
    - Trajectories that become empty are dropped (pack_padded_sequence in the
      LSTM branch cannot handle length 0); same handling as S2TUL/trainer_v2.py.
    - Records are sorted chronologically within each user (by first
      timestamp). The original merge_daily_to_weekly relies on the file being
      in chronological order per user; our train/test files are not
      necessarily (e.g. test.csv is not sorted by date within a user).
    """
    traj_ids = df["traj_id"].tolist() if "traj_id" in df.columns else [None] * len(df)

    records, n_oov, n_empty = [], 0, 0
    for user_id, traj, traj_id in zip(df["user_id"].tolist(), df["trajectory"].tolist(), traj_ids):
        poi, times = [], []
        for loc, ts in traj:
            idx = key_to_index.get(loc)
            if idx is None:
                n_oov += 1
                continue
            poi.append(idx + 1)  # +1: token 0 is padding in ScaleTUL
            times.append(to_unix(ts))
        if not poi:
            n_empty += 1
            continue
        records.append(Trajectory(poi, times, int(user_id), traj_id))

    # stable sort: user first, then chronological
    records.sort(key=lambda r: (r.user_id, r.time[0]))

    if n_oov or n_empty:
        print(f"[ScaleTUL] {split_name}: dropped {n_oov} out-of-vocabulary points "
              f"and {n_empty} trajectories that became empty")
    return records


# ---------------------------------------------------------------------------
# Train / validation split
# ---------------------------------------------------------------------------

def split_train_val(records, val_fraction, seed):
    """
    DEVIATION: the original (loaddataset.get_dataset) shuffles ALL training
    trajectories and takes a random 20% as validation, ignoring users. With
    many users that have only a few trajectories, that can put all of a user's
    trajectories into validation. That user then gets no prototype and the
    original code crashes with a KeyError in the stage-2 validation.

    Here the split is done per user (stratified): for each user, a random
    floor(val_fraction * n) of their trajectories go to validation (random, as
    in the original), but at least one always stays in training. A user with
    a single trajectory stays entirely in training.

    The split is done on the ORIGINAL trajectories, before augmentation
    (the original augments first and splits afterwards). Otherwise merged
    trajectories in the training set would contain the same days as the
    validation trajectories.

    val_fraction=0 -> no validation set (returns train=records, val=[]).
    Both returned lists keep the chronological order within each user.
    """
    if val_fraction <= 0:
        return list(records), []

    rng = random.Random(seed)
    by_user = defaultdict(list)
    for r in records:
        by_user[r.user_id].append(r)

    train, val = [], []
    for user_id in sorted(by_user):
        trajs = by_user[user_id]
        n_val = min(int(len(trajs) * val_fraction), len(trajs) - 1)
        val_idx = set(rng.sample(range(len(trajs)), n_val))
        for i, r in enumerate(trajs):
            (val if i in val_idx else train).append(r)
    return train, val


# ---------------------------------------------------------------------------
# Augmentation (original preprocess.merge_daily_to_weekly / _twoweekly)
# ---------------------------------------------------------------------------

def _merge(user_trajs, min_points, keep_leftover):
    """
    Original merging loop: append consecutive trajectories until the merged
    one has >= min_points points, emit it, start over. keep_leftover decides
    whether the unfinished rest at the end is emitted (weekly: if non-empty;
    two-weekly: if it has more than 7 points).

    DEVIATION: a merged trajectory is only emitted if it combines at least
    TWO trajectories. In the original, a single trajectory that already
    reaches min_points on its own is emitted again, i.e. added as an exact
    copy. Our data is preprocessed to have >= 7 points per day, so the
    original would duplicate every day in the weekly step (and the two-weekly
    step would copy those copies again; on the test data 2518 of 2525 added
    trajectories were exact copies). Such a single trajectory is skipped and
    merging restarts after it, exactly as if it had been emitted.
    Consequence for our data: the weekly step adds nothing (every day
    reaches 7 points alone); the two-weekly step joins days with < 14 points
    with the following day(s).
    """
    merged = []
    poi, times, n_parts = [], [], 0
    for r in user_trajs:
        poi.extend(r.poi)
        times.extend(r.time)
        n_parts += 1
        if len(poi) >= min_points:
            if n_parts >= 2:
                merged.append(Trajectory(poi, times, r.user_id, None))
            poi, times, n_parts = [], [], 0
    if n_parts >= 2 and keep_leftover(len(poi)):
        merged.append(Trajectory(poi, times, user_trajs[-1].user_id, None))
    return merged


def augment_records(train_records):
    """
    Adds the original's merged training trajectories (preprocess.split_dataset).

    Faithful to the original order of operations, except that no exact
    copies are added (see _merge):
      1. weekly    = merge the user's trajectories until >= 7 points,
                     appended to the user's list;
      2. two-weekly = merge the user's list *including the weekly ones from
                     step 1* until >= 14 points (leftover kept if > 7 points),
                     appended as well.
    Step 2 running over daily + weekly trajectories (so its last merged
    sequences cross from the last day back to the first weekly one) is how the
    original code behaves; it's kept as is.

    Merged trajectories get traj_id=None. Only the training part is
    augmented; validation and test stay as single trajectories.
    """
    by_user = defaultdict(list)
    for r in train_records:
        by_user[r.user_id].append(r)

    out, n_weekly, n_twoweekly = [], 0, 0
    for user_id in sorted(by_user):
        user_trajs = list(by_user[user_id])
        weekly = _merge(user_trajs, 7, keep_leftover=lambda n: n > 0)
        user_trajs.extend(weekly)
        twoweekly = _merge(user_trajs, 14, keep_leftover=lambda n: n > 7)
        user_trajs.extend(twoweekly)
        n_weekly += len(weekly)
        n_twoweekly += len(twoweekly)
        out.extend(user_trajs)

    print(f"[ScaleTUL] augmentation: {len(train_records)} trajectories "
          f"+ {n_weekly} weekly + {n_twoweekly} two-weekly = {len(out)}")
    return out


# ---------------------------------------------------------------------------
# Dataset / collate (original loaddataset.TulCollator + utils.Mask_trajectory)
# ---------------------------------------------------------------------------

class TulDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __getitem__(self, index):
        return self.records[index]

    def __len__(self):
        return len(self.records)


def _hours(times):
    """
    Hour-of-day tokens 1..24 (0 = padding).

    DEVIATION: the original computes ((t % 86400) / 3600 + 8) % 24 + 1, i.e.
    it shifts UTC by a fixed +8 hours (China time). Our unix times are built
    from local wall-clock strings interpreted as UTC (see to_unix), so the
    hour is taken without any offset. The original's float -> LongTensor
    truncation is the same as the integer division here.
    """
    return [(t % 86400) // 3600 + 1 for t in times]


def _pad(seqs, maxlen):
    return [s + [0] * (maxlen - len(s)) for s in seqs]


def mask_trajectory(poi_seqs, time_seqs, lengths, mask_ratio):
    """
    Original utils.Mask_trajectory (minus category): builds the second view
    for the contrastive loss by randomly removing int(len * mask_ratio)
    points from each trajectory (default 90%). At least one point always
    remains because int(len * 0.9) < len.
    Only change: masked indices are kept in a set instead of a list (faster
    membership test, same result).
    """
    masked_poi, masked_time, masked_len = [], [], []
    for poi_seq, time_seq, current_len in zip(poi_seqs, time_seqs, lengths):
        mask_count = int(current_len * mask_ratio)
        masked_indices = set(random.sample(range(current_len), mask_count))
        masked_poi.append([p for i, p in enumerate(poi_seq) if i not in masked_indices])
        masked_time.append([t for i, t in enumerate(time_seq) if i not in masked_indices])
        masked_len.append(current_len - mask_count)

    maxlen = max(masked_len)
    masked_hour = [_hours(t) + [0] * (maxlen - len(t)) for t in masked_time]
    return _pad(masked_poi, maxlen), masked_hour, _pad(masked_time, maxlen), masked_len


class TulCollator:
    def __init__(self, mask_ratio=0.9):
        self.mask_ratio = mask_ratio

    def _anchor(self, batch):
        poi_seqs = [r.poi for r in batch]
        time_seqs = [r.time for r in batch]
        lengths = [len(p) for p in poi_seqs]
        maxlen = max(lengths)
        hour_seq = [_hours(t) + [0] * (maxlen - len(t)) for t in time_seqs]
        return poi_seqs, time_seqs, lengths, _pad(poi_seqs, maxlen), hour_seq, _pad(time_seqs, maxlen)

    def collate_train(self, batch):
        """
        Stage-1 batches: the trajectory + its masked view + labels. Same
        output as the original collate_train (minus the category tensors):
        poi, hour, time, len, masked_poi, masked_hour, masked_time, masked_len, label.
        """
        batch = sorted(batch, key=lambda r: len(r.poi), reverse=True)  # as in the original
        poi_seqs, time_seqs, lengths, poi, hour, tm = self._anchor(batch)
        m_poi, m_hour, m_time, m_len = mask_trajectory(poi_seqs, time_seqs, lengths, self.mask_ratio)
        return (torch.LongTensor(poi), torch.LongTensor(hour), torch.LongTensor(tm), torch.LongTensor(lengths),
                torch.LongTensor(m_poi), torch.LongTensor(m_hour), torch.LongTensor(m_time), torch.LongTensor(m_len),
                torch.LongTensor([r.user_id for r in batch]))

    def collate_eval(self, batch):
        """
        Batches without the masked view: poi, hour, time, len, label.

        Used for prototype building, stage 2, validation and test. The
        original uses collate_train (and discards the masked view) for
        prototypes and stage 2, and collate_test for testing - the encoder
        inputs are identical, this just skips the unused masking.
        Unlike the original collate_test this does NOT sort the batch by
        length, so outputs stay in dataset order and can be matched back to
        traj_ids (the LSTM uses enforce_sorted=False, so sorting isn't needed).
        """
        _, _, lengths, poi, hour, tm = self._anchor(batch)
        return (torch.LongTensor(poi), torch.LongTensor(hour), torch.LongTensor(tm), torch.LongTensor(lengths),
                torch.LongTensor([r.user_id for r in batch]))


def make_loader(records, batch_size, mode, shuffle, mask_ratio=0.9, num_workers=4):
    """
    mode="train": stage-1 batches with masked view (original 'train'/'valid' loaders).
    mode="eval":  plain batches (original 'test' loader, minus shuffling when shuffle=False).
    drop_last=False and num_workers=4 as in the original.
    """
    collator = TulCollator(mask_ratio=mask_ratio)
    collate_fn = collator.collate_train if mode == "train" else collator.collate_eval
    return DataLoader(TulDataset(records), batch_size=batch_size, shuffle=shuffle, drop_last=False,
                      num_workers=num_workers, collate_fn=collate_fn)
