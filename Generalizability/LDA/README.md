# LDA

This module implements the Linear Discriminant Analysis (LDA) baseline
described in **"Identifying Human Mobility via Trajectory Embeddings"**
(Gao, Zhou, Zhang, Trajcevski, Luo & Zhang, IJCAI-17, the TULER paper) —
[paper](https://www.ijcai.org/proceedings/2017/0234.pdf)
The implementation lives in `privacy_pipeline/pipeline.py` and
`scripts/run_pipeline.py`.

## What's preserved from the paper

- **BoW embedding of trajectories.** The paper embeds each trajectory as a
  Bag-of-Words vector over check-in/location tokens
- **SVD as the LDA solver.** The paper states SVD is used to decompose the
  within-class scatter matrix. This maps directly
  onto sklearn's `LinearDiscriminantAnalysis` solver options — `svd`,
  `lsqr`, `eigen` are exactly the paper's three candidates — and `svd` is
  sklearn's default, so `LinearDiscriminantAnalysis()` at `pipeline.py:40`

## What we changed, and why

**Vocabulary is capped (`max_features=5000, min_df=2, max_df=0.95`,
`pipeline.py:12-16`), unlike the paper's plain BoW.** The paper's datasets
(Gowalla: 201 users, Brightkite: 92 users) have vocabularies small enough
that an uncapped BoW matrix fits comfortably in memory. Our dataset has a
much larger number of distinct locations (geohash cells), and
`vectorize_data()` densifies the full `(n_trajectories x vocab_size)`
matrix at once (`.toarray()`, `pipeline.py:18-19`) — at full vocabulary
size that array does not fit in memory. `max_features=5000` caps the
vocabulary to the 5000 most frequent locations; `min_df=2` and
`max_df=0.95` further drop locations that are too rare or too common to be
worth keeping within that budget.

