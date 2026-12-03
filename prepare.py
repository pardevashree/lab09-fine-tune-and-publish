import pandas as pd
from sklearn.model_selection import train_test_split
from tickets_data import make_tickets


def split_data(df, seed=0):
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df["label"], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest["label"], random_state=seed
    )
    return train, val, test


def sample_train(train, n, seed=0):
    sample, _ = train_test_split(
        train, train_size=n, stratify=train["label"], random_state=seed
    )
    return sample