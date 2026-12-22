"""Binary and multiclass classification metrics used in Stage 3."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, fbeta_score, log_loss, matthews_corrcoef,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, auc,
)


def binary_metrics(y_true, y_pred, ranking_scores=None, probabilities=None) -> dict:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    pred = np.asarray(y_pred, dtype=int).reshape(-1)
    if y.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if not set(np.unique(y)).issubset({0, 1}) or not set(np.unique(pred)).issubset({0, 1}):
        raise ValueError("Binary labels and predictions must contain only 0 and 1")
    matrix = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    result = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f_beta_2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "true_positives": tp, "true_negatives": tn, "false_positives": fp, "false_negatives": fn,
        "positive_prevalence": float(np.mean(y)), "roc_auc": float("nan"),
        "average_precision": float("nan"), "precision_recall_auc": float("nan"),
        "log_loss": float("nan"), "brier_score": float("nan"),
    }
    scores = np.asarray(ranking_scores, dtype=float).reshape(-1) if ranking_scores is not None else None
    if scores is not None and scores.shape != y.shape:
        raise ValueError("ranking scores must align with y_true")
    if scores is not None and len(np.unique(y)) == 2:
        result["roc_auc"] = float(roc_auc_score(y, scores))
        result["average_precision"] = float(average_precision_score(y, scores))
        precision, recall, _ = precision_recall_curve(y, scores)
        result["precision_recall_auc"] = float(auc(recall[::-1], precision[::-1]))
    probs = np.asarray(probabilities, dtype=float).reshape(-1) if probabilities is not None else None
    if probs is not None:
        if probs.shape != y.shape or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
            raise ValueError("probabilities must be finite, aligned, and within [0, 1]")
        result["log_loss"] = float(log_loss(y, np.column_stack([1-probs, probs]), labels=[0, 1]))
        result["brier_score"] = float(brier_score_loss(y, probs))
    return result


def multiclass_metrics(y_true, y_pred, probabilities=None, labels=None) -> dict:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    pred = np.asarray(y_pred, dtype=int).reshape(-1)
    if y.shape != pred.shape:
        raise ValueError("multiclass y_true and y_pred must have the same shape")
    class_labels = list(labels if labels is not None else sorted(set(y.tolist()) | set(pred.tolist())))
    result = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_precision": float(precision_score(y, pred, labels=class_labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, pred, labels=class_labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, labels=class_labels, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y, pred, labels=class_labels, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y, pred, labels=class_labels, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=class_labels, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred, labels=class_labels).tolist(),
    }
    if probabilities is not None:
        probs = np.asarray(probabilities, dtype=float)
        if probs.ndim != 2 or probs.shape != (len(y), len(class_labels)):
            raise ValueError("multiclass probabilities must have one column per class")
        if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
            raise ValueError("multiclass probabilities must be finite and within [0, 1]")
        if not np.allclose(probs.sum(axis=1), 1, atol=1e-6):
            raise ValueError("multiclass probability rows must sum to one")
        result["log_loss"] = float(log_loss(y, probs, labels=class_labels))
    return result
