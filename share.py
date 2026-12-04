import json
from pathlib import Path

CARD = """---
license: mit
base_model: distilbert/distilbert-base-uncased
pipeline_tag: text-classification
language: en
---

# Lakeshore Ticket Sorter

DistilBERT fine-tuned to sort short bike share support messages into four
queues: billing, bike_fault, station and account.

## Intended use
Suggest a queue for a support message. A person should check the suggestion.

## Training data
{n_train} invented support messages (from `tickets_data.py`), a stratified
sample of the training part of a 60/20/20 split. Whole model fine-tuned,
learning rate 1e-4, 5 epochs.

## Results
Every method was trained on the same {n_train} rows. Scores are on the 240
test rows and on 40 messages written by hand.

| Method | Test accuracy | Test macro F1 | Own 40 accuracy |
|---|---|---|---|
{rows}

## Limitations
The training text was invented from a small set of sentence patterns, so the
scores can be higher than with real customers. About one message in eight
says nothing about its topic, so no model can be perfect. The 40 hand-written
messages are few, so that score is only a rough check.
"""


def main():
    final = json.loads(Path("reports/final.json").read_text())
    rows = []
    for name in ["most_common", "tfidf_logreg", "whole_model"]:
        t, o = final["test"][name], final["own_40"][name]
        rows.append(
            f"| {name} | {t['accuracy']:.3f} | {t['macro_f1']:.3f} "
            f"| {o['accuracy']:.3f} |"
        )
    card = CARD.format(n_train=final["n_train"], rows="\n".join(rows))
    Path("model/README.md").write_text(card, encoding="utf-8")
    print("model card written")


if __name__ == "__main__":
    main()
