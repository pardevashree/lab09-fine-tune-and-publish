import argparse
from pathlib import Path

import pandas as pd

from baselines import most_common_label, tfidf_logreg
from finetune import get_tokenizer, load_model, train
from prepare import sample_train, split_data
from tickets_data import make_tickets

SIZES = [50, 150, 400]
SEEDS = [0, 1, 2]
SETTINGS = {
    "head_only": {"freeze_body": True, "lr": 3e-3, "epochs": 15},
    "whole_model": {"freeze_body": False, "lr": 1e-4, "epochs": 5},
}


def save(rows, logs, folder):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / "results.csv", index=False)
    pd.DataFrame(logs).to_csv(folder / "training_log.csv", index=False)


def main(quick=False):
    sizes, seeds = ([20], [0]) if quick else (SIZES, SEEDS)
    folder = Path("reports/quick" if quick else "reports")
    train_df, val_df, _ = split_data(make_tickets(), seed=0)  # test rows unused
    tok = get_tokenizer()
    rows, logs = [], []
    for seed in seeds:
        for n in sizes:
            s = sample_train(train_df, n, seed=seed)
            rows.append(
                {
                    "method": "most_common",
                    "n": n,
                    "seed": seed,
                    "val_accuracy": most_common_label(s, val_df),
                }
            )
            rows.append(
                {
                    "method": "tfidf_logreg",
                    "n": n,
                    "seed": seed,
                    "val_accuracy": tfidf_logreg(s, val_df, seed=seed),
                }
            )
            for name, cfg in SETTINGS.items():
                epochs = 1 if quick else cfg["epochs"]
                model = load_model(cfg["freeze_body"], seed=seed)
                history = train(
                    model, tok, s, val_df, lr=cfg["lr"], epochs=epochs, seed=seed
                )
                for h in history:
                    logs.append({"method": name, "n": n, "seed": seed, **h})
                rows.append(
                    {
                        "method": name,
                        "n": n,
                        "seed": seed,
                        "val_accuracy": history[-1]["val_accuracy"],
                    }
                )
                save(rows, logs, folder)
            print("done", seed, n)
    save(rows, logs, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    main(parser.parse_args().quick)
