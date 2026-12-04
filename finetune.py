import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)



MODEL_NAME = "distilbert/distilbert-base-uncased"
LABELS = ["billing", "bike_fault", "station", "account"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
ID2LABEL = {i: name for name, i in LABEL2ID.items()}
MAX_LEN = 64


def get_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize(tokenizer, texts, labels):
    texts, labels = list(texts), list(labels)
    enc = tokenizer(texts, truncation=True, max_length=MAX_LEN)
    return [
        {
            "input_ids": enc["input_ids"][i],
            "attention_mask": enc["attention_mask"][i],
            "labels": LABEL2ID[labels[i]],
        }
        for i in range(len(texts))
    ]


def get_collator(tokenizer):
    return DataCollatorWithPadding(tokenizer)


def load_model(freeze_body, seed=0):
    torch.manual_seed(seed)  # seeds the new head
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=4, id2label=ID2LABEL, label2id=LABEL2ID
    )
    if freeze_body:
        for p in model.distilbert.parameters():
            p.requires_grad = False
    return model


def predict_proba(model, tokenizer, texts, batch_size=64):
    model.eval()
    texts = list(texts)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            out.append(torch.softmax(logits, dim=-1).numpy())
    return np.concatenate(out)


def train(model, tokenizer, train_df, val_df, lr, epochs, seed=0, batch_size=16):
    data = tokenize(tokenizer, train_df["text"], train_df["label"])
    gen = torch.Generator().manual_seed(seed)  # seeds the batch shuffling
    loader = DataLoader(
        data,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=get_collator(tokenizer),
        generator=gen,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch["labels"])
            count += len(batch["labels"])
        probs = predict_proba(model, tokenizer, val_df["text"])
        preds = np.array([LABELS[i] for i in probs.argmax(axis=1)])
        acc = float((preds == val_df["label"].to_numpy()).mean())
        history.append(
            {"epoch": epoch, "train_loss": total / count, "val_accuracy": acc}
        )
        print(history[-1])
    return history