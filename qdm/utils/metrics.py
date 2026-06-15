"""Evaluation metrics — v2 with raw emotion string annotator structure."""
import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

RAW_TO_4CLASS = {
    "happiness": 0, "happy": 0, "excited": 0,
    "sadness": 1, "sad": 1,
    "anger": 2, "angry": 2,
    "neutral state": 3, "neutral": 3,
}


def standard_metrics(y_true, y_pred, num_classes=4):
    return {
        "WA": accuracy_score(y_true, y_pred),
        "UA": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "WF1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def coherence_ambivalence_correlation(coherence_values, ambivalence_scores):
    rho, p_value = stats.spearmanr(coherence_values, ambivalence_scores)
    n = len(coherence_values)
    rng = np.random.RandomState(42)
    boot = []
    for _ in range(1000):
        idx = rng.choice(n, size=n, replace=True)
        r, _ = stats.spearmanr(coherence_values[idx], ambivalence_scores[idx])
        boot.append(r)
    return {
        "CAC": rho,
        "p_value": p_value,
        "CI_95_low": float(np.percentile(boot, 2.5)),
        "CI_95_high": float(np.percentile(boot, 97.5)),
    }


def ambivalence_detection_auc(coherence_values, sample_categories):
    mask = (sample_categories == 0) | (sample_categories == 1)
    if mask.sum() < 10:
        return float("nan")
    if (sample_categories[mask] == 0).sum() < 5 or (sample_categories[mask] == 1).sum() < 5:
        return float("nan")
    return roc_auc_score(sample_categories[mask], coherence_values[mask])


def _primary_4class_votes(annotator_lists):
    """Each annotator's first (primary) emotion mapped to 4-class. Out-of-set dropped."""
    votes = []
    for emotions in annotator_lists:
        if not emotions:
            continue
        m = RAW_TO_4CLASS.get(emotions[0])
        if m is not None:
            votes.append(m)
    return votes


def annotator_ambivalence_score(annotator_labels):
    """A(x) = 1 - max_c [count(c) / K], over each annotator's PRIMARY 4-class vote.
    Samples with <2 valid votes get A(x)=0."""
    scores = []
    for sample_ann in annotator_labels:
        votes = _primary_4class_votes(sample_ann)
        if len(votes) < 2:
            scores.append(0.0)
            continue
        K = len(votes)
        counts = {}
        for v in votes:
            counts[v] = counts.get(v, 0) + 1
        scores.append(1.0 - max(counts.values()) / K)
    return np.array(scores)


def categorize_samples(annotator_labels, threshold=0.34):
    """Binary categorization for option-B AUC_amb:
       1 = disagreement (A(x) >= threshold among valid in-set votes)
       0 = agreement    (A(x) < threshold)
       2 = unevaluable  (fewer than 2 valid in-set votes)

    The three-way structured/ambiguous distinction is preserved in the
    theory (Theorem 3) but not empirically tested here, since IEMOCAP's
    3-annotator panels produce a near-empty 'diffuse spread' category.
    """
    A = annotator_ambivalence_score(annotator_labels)
    cats = np.full(len(annotator_labels), 2, dtype=int)
    for idx, sample_ann in enumerate(annotator_labels):
        votes = _primary_4class_votes(sample_ann)
        if len(votes) < 2:
            continue  # unevaluable
        cats[idx] = 1 if A[idx] >= threshold else 0
    return cats

