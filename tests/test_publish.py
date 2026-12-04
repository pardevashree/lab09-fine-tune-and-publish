import numpy as np
import pytest
from transformers import AutoModelForSequenceClassification

import app
import share
from finetune import LABELS, get_tokenizer, load_model, predict_proba


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    path = tmp_path_factory.mktemp("saved")
    tok = get_tokenizer()
    model = load_model(freeze_body=True, seed=0)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return path, tok, model


@pytest.fixture
def app_with_model(saved, monkeypatch):
    monkeypatch.setattr(app, "MODEL", str(saved[0]))
    app.load.cache_clear()
    yield app
    app.load.cache_clear()


def test_saved_model_reloads_with_same_prediction(saved):
    path, tok, model = saved
    texts = ["my card was charged twice", "the brakes feel weak"]
    reloaded = AutoModelForSequenceClassification.from_pretrained(path)
    before = predict_proba(model, tok, texts)
    after = predict_proba(reloaded, tok, texts)
    np.testing.assert_allclose(before, after, atol=1e-5)


def test_model_card_has_required_parts():
    assert share.CARD.startswith("---")
    assert "license:" in share.CARD
    assert "base_model:" in share.CARD
    for heading in ["## Intended use", "## Training data", "## Results"]:
        assert heading in share.CARD
    assert "## Limitations" in share.CARD
    assert "invented" in share.CARD


def test_app_scores_cover_every_queue_and_sum_to_one(app_with_model):
    scores, message = app_with_model.classify("my card was charged twice")
    assert set(scores) == set(LABELS)
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-4)
    assert message == ""


@pytest.mark.parametrize("text", ["", "   ", None])
def test_app_gives_clear_message_for_empty_text(app_with_model, text):
    scores, message = app_with_model.classify(text)
    assert scores == {}
    assert "type" in message.lower()
