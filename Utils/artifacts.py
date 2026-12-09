
import pickle

import pandas as pd
import torch
from torch import nn


def load_pickle(path):
    if path is None:
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def load_artifacts(
    embeddings_path,
    key_to_index_path,
    index_to_key_path,
    user_to_idx_path,
    geohash_neighbors_path,
    device="cuda",
):
    if embeddings_path is not None:
        embeddings = torch.load(embeddings_path)
        vocab_size, embedding_dim = embeddings.shape

        PAD_IDX = vocab_size

        pad_row = torch.zeros(1, embedding_dim)
        embeddings = torch.cat([embeddings, pad_row], dim=0)

        embedding_layer = nn.Embedding(
            vocab_size + 1, embedding_dim, padding_idx=PAD_IDX
        )

        embedding_layer.weight.data[:] = embeddings
        embedding_layer.weight.requires_grad = False
        # The embedding layer stays on the CPU to save GPU memory.
    else:
        embedding_layer = None
        embedding_dim = None
        PAD_IDX = None

    key_to_index = load_pickle(key_to_index_path)
    index_to_key = load_pickle(index_to_key_path)
    user_to_idx = load_pickle(user_to_idx_path)

    if geohash_neighbors_path is not None:
        df = pd.read_csv(geohash_neighbors_path)
        geohash_neighbors = dict(zip(df["geohash"], df["neighbors"].str.split(",")))
    else:
        geohash_neighbors = None

    return {
        "embedding_layer": embedding_layer,
        "embedding_dim": embedding_dim,
        "pad_idx": PAD_IDX,
        "n_classes": len(user_to_idx) if user_to_idx is not None else None,
        "user_to_idx": user_to_idx,
        "key_to_index": key_to_index,
        "index_to_key": index_to_key,
        "geohash_neighbors": geohash_neighbors,
        "device": device,
    }


def load_artifacts_for_dataset(dataset, embeddings_dir, mappings_dir, device):

    # AdaMob (adamob_*) only uses locations from the original vocabulary, so it reuses the
    # original embeddings. The baselines create new locations and have their own embeddings.
    if "adamob" in dataset.lower():
        suffix = "orig"
    else:
        suffix = dataset

    embeddings_path = embeddings_dir / f"embeddings_{suffix}.pt"
    key_to_index_path = mappings_dir / f"wv_key_to_index_{suffix}.pkl"
    index_to_key_path = mappings_dir / f"wv_index_to_key_{suffix}.pkl"

    user_to_idx_path = mappings_dir / "user_to_idx.pkl"
    geohash_neighbors_path = mappings_dir / "geohash_neighbors.csv"

    artifacts = load_artifacts(
        embeddings_path=embeddings_path,
        key_to_index_path=key_to_index_path,
        index_to_key_path=index_to_key_path,
        user_to_idx_path=user_to_idx_path,
        geohash_neighbors_path=geohash_neighbors_path,
        device=device,
    )

    return artifacts
