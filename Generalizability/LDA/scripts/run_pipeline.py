import pandas as pd

from Generalizability.LDA.privacy_pipeline.pipeline import run
from Utils.trajectory_parser import parse_data_for_training


def run_lda(
    dataset,
    raw_data_dir,
    perturbed_data_dir,
    output_dir,
    test_df,
    artifacts,
    user_ids=None,
):

    print(f"\n=== Running LDA (Linear) on {dataset} ===")

    if dataset == "orig":
        train_path = f"{raw_data_dir}/train.csv"
    else:
        train_path = f"{perturbed_data_dir}/train_{dataset}.csv"

    _, train_df = parse_data_for_training(train_path, artifacts)

    if user_ids is not None:
        train_df = train_df[train_df["user_id"].isin(user_ids)].reset_index(drop=True)

    result = run(train_df, test_df, None, artifacts)

    metrics = result["metrics"]
    df = pd.DataFrame(
        [
            {
                "model": "lda",
                "acc@1": metrics["acc@1"],
                "acc@3": metrics["acc@3"],
                "acc@5": metrics["acc@5"],
                "acc@10": metrics["acc@10"],
                "acc@20": metrics["acc@20"],
                "entropy_mean": metrics["entropy_mean"],
                "entropy_std": metrics["entropy_std"],
            }
        ]
    )

    df.to_csv(output_dir / "summary.csv", index=False)

    print(f"Saved {output_dir / 'summary.csv'}")
