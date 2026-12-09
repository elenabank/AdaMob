from dataclasses import dataclass, field


@dataclass
class PerturbationResult:
    row_id: int
    traj_id: str
    user_id: int
    orig_user_id: str
    anon_set_id: int

    original_traj: list
    perturbed_traj: list

    H_orig: float
    H_pert: float

    success: bool

    orig_probs: dict[int, float] | None = None
    pert_probs: dict[int, float] | None = None
    # (geohash, positions, entropy) per replacement step, see nodes.build_perturbation_stages
    stages: list[tuple[str, list[int], float]] = field(default_factory=list)
