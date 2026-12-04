import pytest
import torch

from finetune import LABEL2ID, MAX_LEN, get_tokenizer, load_model, tokenize, train
from prepare import sample_train, split_data
from tickets_data import make_tickets


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer()


@pytest.fixture(scope="module")
def small():
    train_df, val_df, _ = split_data(make_tickets(), seed=0)
    return sample_train(train_df, 16, seed=0), val_df.head(16)


def body_state(model):
    return {k: v.clone() for k, v in model.distilbert.state_dict().items()}


def test_tokenize_truncates_and_keeps_labels(tok):
    data = tokenize(tok, ["bike " * 200, "short one"], ["bike_fault", "billing"])
    assert len(data[0]["input_ids"]) == MAX_LEN
    assert len(data[1]["input_ids"]) < MAX_LEN
    assert data[0]["labels"] == LABEL2ID["bike_fault"]
    assert data[1]["labels"] == LABEL2ID["billing"]


def test_freeze_leaves_only_head_trainable():
    model = load_model(freeze_body=True)
    assert all(not p.requires_grad for p in model.distilbert.parameters())
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable
    assert all(n.startswith(("pre_classifier", "classifier")) for n in trainable)


def test_head_only_training_keeps_body_changes_head(tok, small):
    sample, val = small
    model = load_model(freeze_body=True, seed=0)
    body_before = body_state(model)
    head_before = model.classifier.weight.detach().clone()
    train(model, tok, sample, val, lr=1e-3, epochs=1, seed=0)
    body_after = body_state(model)
    assert all(torch.equal(body_before[k], body_after[k]) for k in body_before)
    assert not torch.equal(head_before, model.classifier.weight.detach())
