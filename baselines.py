from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline


def most_common_label(train_sample, val):
    label = train_sample["label"].mode()[0]
    preds = [label] * len(val)
    return accuracy_score(val["label"], preds)


def tfidf_logreg(train_sample, val, seed=0):
    model = make_pipeline(
        TfidfVectorizer(),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    model.fit(train_sample["text"], train_sample["label"])
    preds = model.predict(val["text"])
    return accuracy_score(val["label"], preds)
