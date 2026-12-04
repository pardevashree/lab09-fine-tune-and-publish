import numpy as np
import pytest
import torch

from finetune import LABELS, get_tokenizer, load_model, predict_proba, train
from prepare import sample_train, split_data
from tickets_data import make_tickets


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer()


@pytest.fixture(scope="module")
def data():
    train_df, val_df, _ = split_data(make_tickets(), seed=0)
    return train_df, val_df.head(16)


def body_state(model):
    return {k: v.clone() for k, v in model.distilbert.state_dict().items()}


def test_full_finetuning_changes_body(tok, data):
    train_df, val = data
    sample = sample_train(train_df, 16, seed=0)
    model = load_model(freeze_body=False, seed=0)
    before = body_state(model)
    train(model, tok, sample, val, lr=1e-4, epochs=1, seed=0)
    after = body_state(model)
    assert any(not torch.equal(before[k], after[k]) for k in before)


def test_same_seed_repeats_a_run(tok, data):
    train_df, val = data
    sample = sample_train(train_df, 16, seed=0)
    heads = []
    for _ in range(2):
        model = load_model(freeze_body=True, seed=0)
        train(model, tok, sample, val, lr=1e-3, epochs=1, seed=0)
        heads.append(model.classifier.weight.detach().clone())
    assert torch.allclose(heads[0], heads[1], atol=1e-6)


def test_model_can_memorize_a_tiny_batch(tok, data):
    train_df, val = data
    sample = sample_train(train_df, 8, seed=0)
    model = load_model(freeze_body=False, seed=0)
    train(model, tok, sample, val.head(8), lr=3e-4, epochs=25, seed=0)
    probs = predict_proba(model, tok, sample["text"])
    preds = np.array([LABELS[i] for i in probs.argmax(axis=1)])
    assert (preds == sample["label"].to_numpy()).all()
