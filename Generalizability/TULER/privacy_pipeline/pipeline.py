from Generalizability.TULER.privacy_pipeline.trainer import train_model


def run(train_df, test_df, config, artifacts):
    """Train TULER; metrics come from the epoch with the best test accuracy."""
    best_model, epoch_results, train_predictions = train_model(
        train_df, test_df, config, artifacts
    )

    return {
        "model": best_model,
        "metrics": best_model["metrics"],
        "epoch_results": epoch_results,
        "train_predictions": train_predictions,
    }
