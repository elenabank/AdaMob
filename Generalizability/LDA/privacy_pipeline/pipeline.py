
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import top_k_accuracy_score

from Utils.metrics import compute_entropy_stats


def vectorize_data(df_train, df_test):
    vectorizer = CountVectorizer(  # Bag-of-words (locations as tokens)
        max_features=5000,  # Limit vocabulary to 5000 most frequent tokens
        min_df=2,  # Ignore tokens that appear in < 2 documents
        max_df=0.95,  # Ignore tokens that appear in > 95% of documents
    )

    X_train = vectorizer.fit_transform(df_train["text"]).toarray()
    X_test = vectorizer.transform(df_test["text"]).toarray()

    return X_train, X_test, vectorizer


def run(train_df, test_df, config, artifacts):
    print("Running Linear Discriminant Analysis...")

    train_df["text"] = train_df["trajectory"].apply(lambda x: " ".join(map(str, x)))
    test_df["text"] = test_df["trajectory"].apply(lambda x: " ".join(map(str, x)))
    print(f"train_df: {train_df.head()}")
    print(f"Processed text: {train_df['text'].iloc[0]}")
    print(f"test_df: {test_df.head()}")
    print(f"Processed text: {test_df['text'].iloc[0]}")

    X_train, X_test, _ = vectorize_data(train_df, test_df)
    y_train = train_df["user_id"].values
    y_test = test_df["user_id"].values

    # ---- LDA model ----
    model = LinearDiscriminantAnalysis()

    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)

    # ---- Metrics ----
    n_classes = probs.shape[1]

    topk_accs = {}
    for k in (1, 3, 5, 10, 20):
        kk = min(k, n_classes)
        try:
            topk_accs[f"acc@{k}"] = top_k_accuracy_score(
                y_test, probs, k=kk, labels=model.classes_
            )
        except ValueError:
            topk_accs[f"acc@{k}"] = 0.0

    entropy_mean, entropy_std = compute_entropy_stats(probs)

    return {
        "model": model,
        "metrics": {
            **topk_accs,
            "entropy_mean": entropy_mean,
            "entropy_std": entropy_std,
        },
    }
