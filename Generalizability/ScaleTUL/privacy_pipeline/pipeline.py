from Generalizability.ScaleTUL.privacy_pipeline.trainer import train_model


# run ScaleTUL on one dataset (same interface as TULER's pipeline.run)

def run(train_df, test_df, config, artifacts):

    best_model, epoch_results, train_predictions = train_model(
        train_df,
        test_df,
        config,
        artifacts
    )

    return {
        "model": best_model,
        "metrics": best_model["metrics"],
        "val_metrics": best_model["val_metrics"],
        "epoch_results": epoch_results,
        "train_predictions": train_predictions
    }
