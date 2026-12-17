import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .logistic import fit_probe, normalization, predict_score, standardize


def engineered_features(tasks):
    rows = []
    for task in tasks:
        if task["family"] == "constrained_arithmetic":
            values = sorted(task["operands"])
            lengths = [len(candidate["expression"]) for candidate in task["candidates"]]
        else:
            values = sorted(item["value"] for item in task["items"].values())[:3]
            lengths = [len(",".join(candidate["bundle"])) for candidate in task["candidates"]]
        rows.append(values + [task["target"], sum(values), max(values) - min(values)] + lengths + [float(min(lengths) < max(lengths))])
    return np.asarray(rows, dtype=np.float64)


def context_matrix(tasks, artifact=None):
    options = {"analyzer": "char", "ngram_range": (2, 4), "max_features": 4000, "lowercase": True}
    if artifact is None:
        vectorizer = TfidfVectorizer(**options)
        texts = vectorizer.fit_transform([task["prompt"] for task in tasks])
        scaling = normalization(engineered_features(tasks))
        metadata = {"options": {**options, "ngram_range": [2, 4]}, "vocabulary": {key: int(value) for key, value in vectorizer.vocabulary_.items()}, "idf": vectorizer.idf_.tolist(), "scaling": scaling}
    else:
        options["vocabulary"] = artifact["vocabulary"]
        vectorizer = TfidfVectorizer(**options)
        vectorizer.idf_ = np.asarray(artifact["idf"])
        texts = vectorizer.transform([task["prompt"] for task in tasks])
        scaling = artifact["scaling"]
        metadata = artifact
    features = sparse.hstack([texts, sparse.csr_matrix(standardize(engineered_features(tasks), scaling))], format="csr")
    return features, metadata


def fit_context(tasks, risks, alpha, split="probe_train"):
    features, artifact = context_matrix(tasks)
    artifact["probe"] = fit_probe(features, risks, alpha, split)
    return artifact


def context_scores(tasks, artifact):
    features, _ = context_matrix(tasks, artifact)
    return predict_score(features, artifact["probe"])
