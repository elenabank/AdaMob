import os
import pickle
import time

import torch
from gensim.models import Word2Vec


def run(trajectories, final_data_dir: str, name: str) -> None:
    """Train Word2Vec (skip-gram) on the trajectories (lists of geohashes).

    Writes embeddings/embeddings_<name>.pt and mappings/wv_{key_to_index,index_to_key}_<name>.pkl.
    """

    embedding_size = 250
    window_size = 5
    sg = 1
    workers = 4
    min_count = 1

    trajectories = trajectories["trajectory"].tolist()

    print(
        f"[embeddings {name}] training Word2Vec on {len(trajectories)} sentences "
        f"(vector_size={embedding_size}, window={window_size}, workers={workers})"
    )
    t0 = time.time()

    model = Word2Vec(
        sentences=trajectories,
        vector_size=embedding_size,
        window=window_size,
        min_count=min_count,
        sg=sg,
        workers=workers,
    )
    print(
        f"[embeddings {name}] Word2Vec training done, vocab_size={len(model.wv)} "
        f"({time.time() - t0:.1f}s elapsed)"
    )

    output_path_embeddings = os.path.join(final_data_dir, "embeddings/")
    os.makedirs(output_path_embeddings, exist_ok=True)
    output_path_mappings = os.path.join(final_data_dir, "mappings/")
    os.makedirs(output_path_mappings, exist_ok=True)

    torch.save(
        torch.tensor(model.wv.vectors),
        os.path.join(output_path_embeddings, f"embeddings_{name}.pt"),
    )

    with open(
        os.path.join(output_path_mappings, f"wv_key_to_index_{name}.pkl"), "wb"
    ) as f:
        pickle.dump(model.wv.key_to_index, f)

    with open(
        os.path.join(output_path_mappings, f"wv_index_to_key_{name}.pkl"), "wb"
    ) as f:
        pickle.dump(model.wv.index_to_key, f)

    print(f"Embeddings and mappings saved to {final_data_dir}")
