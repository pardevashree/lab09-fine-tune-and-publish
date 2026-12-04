import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from finetune import LABELS, get_tokenizer, load_model, predict_proba, train
from prepare import sample_train, split_data
from tickets_data import make_tickets

plt.switch_backend("Agg")
N, SEED = 400, 0


def scores(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def main():
    train_df, val_df, test_df = split_data(make_tickets(), seed=0)
    s = sample_train(train_df, N, seed=SEED)
    own = pd.read_csv("data/own_messages.csv")

    tok = get_tokenizer()
    model = load_model(freeze_body=False, seed=SEED)
    train(model, tok, s, val_df, lr=1e-4, epochs=5, seed=SEED)

    tfidf = make_pipeline(
        TfidfVectorizer(), LogisticRegression(max_iter=1000, random_state=SEED)
    )
    tfidf.fit(s["text"], s["label"])
    common = s["label"].mode()[0]

    def finetuned(df):
        probs = predict_proba(model, tok, df["text"])
        return np.array([LABELS[i] for i in probs.argmax(axis=1)])

    methods = {
        "most_common": lambda df: np.array([common] * len(df)),
        "tfidf_logreg": lambda df: tfidf.predict(df["text"]),
        "whole_model": finetuned,
    }
    final = {"n_train": N, "seed": SEED, "test": {}, "own_40": {}}
    for name, predict in methods.items():
        final["test"][name] = scores(test_df["label"], predict(test_df))
        final["own_40"][name] = scores(own["label"], predict(own))

    ConfusionMatrixDisplay.from_predictions(
        test_df["label"], finetuned(test_df), labels=LABELS, xticks_rotation=45
    )
    plt.savefig("reports/confusion_matrix.png", dpi=150, bbox_inches="tight")
    Path("reports/final.json").write_text(json.dumps(final, indent=2))
    model.save_pretrained("model")
    tok.save_pretrained("model")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
