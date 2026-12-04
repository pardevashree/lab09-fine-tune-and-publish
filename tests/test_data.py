import pytest

from baselines import most_common_label, tfidf_logreg
from prepare import sample_train, split_data
from tickets_data import make_tickets

LABELS = {"billing", "bike_fault", "station", "account"}


@pytest.fixture(scope="module")
def df():
    return make_tickets()


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_split_sizes_and_no_overlap(df, seed):
    train, val, test = split_data(df, seed=seed)
    assert (len(train), len(val), len(test)) == (720, 240, 240)
    a, b, c = (set(p["ticket_id"]) for p in (train, val, test))
    assert not a & b
    assert not a & c
    assert not b & c


def test_sample_size_labels_and_source(df):
    train, _, _ = split_data(df, seed=0)
    s = sample_train(train, 60, seed=0)
    assert len(s) == 60
    assert set(s["label"]) == LABELS
    assert set(s["ticket_id"]) <= set(train["ticket_id"])


def test_tfidf_beats_most_common(df):
    train, val, _ = split_data(df, seed=0)
    s = sample_train(train, 150, seed=0)
    assert tfidf_logreg(s, val) > most_common_label(s, val)
