# S2TUL

This module implements a re-identification model inspired by **S²TUL: A
Semi-Supervised Framework for Trajectory-User Linking** (Deng, Sun, Zhao, Liu
& Zheng, WSDM '23) — [paper](https://dl.acm.org/doi/10.1145/3539597.3570410),
[original code](https://github.com/LIWEIDENG0830/S2TUL).

It is **not a full reproduction** of the paper. S2TUL was designed and
evaluated on small, single-city LBSN datasets (at most 209 users, a few
thousand trajectories). Our dataset has thousands of users and several
hundred thousand trajectories, which breaks a few of the paper's assumptions
outright (mainly: an all-pairs trajectory-comparison graph construction that
is tractable at 209 users is not tractable at this scale). The sections below
describe what we kept from the paper's design, what we changed, and why.

The implementation lives in `model.py`, `trainer.py`, `pipeline.py`,
and `scripts/run_pipeline.py`.

## What's preserved from S2TUL

- **Trajectories as graph nodes.** Trajectories, not locations, are the
  nodes of the graph — S2TUL's core framing (§3.2).
- **A repeatability-style graph.** Two trajectories are connected if they
  share visited locations, following S2TUL's repeatability graph `R`
  (§3.2, "there is an edge between two trajectories iff these trajectories
  share at least one POI").
- **Two parallel representations, fused before classification.** A
  trajectory gets (a) a graph-level representation from a *learnable,
  trajectory-identity-indexed* embedding propagated through graph
  convolution, and (b) a location-level representation from an LSTM over its
  raw location sequence. The two are concatenated and passed through a
  linear classifier — matching Eq. 3–5 of the paper. This identity-embedding
  branch (`S2TULModel.traj_embedding` in `model.py`) is what gives the
  graph a representation of its own, independent of what the sequence
  branch learns from the raw location sequence.
- **Semi-supervised, transductive training.** As in the paper (§3.2, "all
  the trajectories are contained in the constructed graph regardless
  whether they are labelled or not"), `trainer.py` builds **one** graph
  over training *and* test trajectories together, and the cross-entropy
  loss is computed only on the training nodes. Test-set trajectories still
  shape the learned representations through message passing, even though
  their labels are never used for the loss — this is the mechanism that
  makes the framework semi-supervised rather than plain supervised
  classification.

## What we changed, and why

**Only the repeatability graph is implemented; no spatial, spatio-temporal,
or heterogeneous graphs.** S2TUL's full framework builds five graphs
(repeatability `R`, spatial `S`, spatio-temporal `ST`, and the heterogeneous
merges `HRS`/`HRST`) and reports that spatial/temporal information helps but
is not the dominant signal (§4.3: "the improvements of these methods are
limited, which shows that these factors are not crucial"). We implement only
`R`-style overlap edges to keep graph construction affordable at our scale;
adding `S`/`ST` would mean an additional all-pairs distance/time comparison
on top of the one described below.

**Edges require ≥4 shared locations, not ≥1.** The paper's repeatability
graph connects any two trajectories sharing a single POI. At 108–209 users
this produces a graph that's still computable via a single trajectory-POI
matrix product. At our scale, an all-pairs comparison with a ≥1-location
threshold produces a near-complete graph and exhausts memory well before
training starts (`build_graph()` is inherently O(N²) in the number of
trajectories, same as the paper's own construction). Raising the threshold
to `MIN_OVERLAP = 4` (`model.py`) sparsifies the graph enough to fit in
memory while keeping the strongest similarity signal — trajectories that
share only one or two locations are weak evidence of common ownership
anyway.

**A weighted GCN instead of RGCN.** The paper's relational graph
convolution (RGCN, Eq. 3) learns a separate weight matrix per edge relation,
which is how it distinguishes repeatability/spatial/spatio-temporal edges.
Since we only construct one edge relation (location overlap), we replaced
RGCN with a plain `GCNConv` that takes a continuous Jaccard-similarity edge
weight (`intersection / union` of the two trajectories' visited locations)
instead of a discrete relation type. This is a simplification, not a strict
improvement: it drops the paper's per-relation weight matrices in exchange
for a continuous similarity signal on the one relation we do model. If
`S`/`ST` graphs are added later, this should probably go back to RGCN.

**No greedy trajectory-user relinking.** The paper's final component
(§3.6) reassigns predictions after the fact to satisfy a timespan-overlap
constraint (two trajectories that overlap in time cannot belong to the same
user). We evaluate per-trajectory classification accuracy directly and do
not implement this postprocessing step, since (per the paper's own ablation,
§4.4) its effect on accuracy is small ("the improvement of the relinking
method is limited").

**One graph over train *and* test, not two.** A trajectory-identity-embedding
branch only works if every trajectory — labeled or not — has a row in the
same embedding table used to build the graph; building separate per-split
graphs (each with its own, differently-sized identity-embedding table) would
leave test trajectories without a valid graph-branch representation at
evaluation time. `trainer.py` therefore builds a single graph and a
single identity-embedding table over train+test together, which is also
what the paper's transductive design requires (see "Semi-supervised,
transductive training" above). One consequence: this makes graph
construction cost `O((n_train + n_test)²)` instead of
`O(n_train²) + O(n_test²)`, which is strictly larger — another reason the
`MIN_OVERLAP = 4` threshold matters at this scale.

## Known limitations

- No spatial or spatio-temporal graph — only location-overlap edges.
- No greedy trajectory-user relinking / timespan-overlap enforcement at
  inference time.
- The weighted-GCN substitution for RGCN means we lose the paper's explicit
  multi-relation modeling, even where we might have more than one relation
  type in the future.
