"""Classification metrics in the fixed experiment label order."""

import numpy as np


def classification_report(matrix, labels):
    matrix = np.asarray(matrix)
    if (matrix.shape != (len(labels), len(labels)) or matrix.dtype.kind not in "iu"
            or (matrix < 0).any() or not matrix.sum()):
        raise ValueError("Expected a nonempty square matrix of nonnegative counts in class order")
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    correct = matrix.diagonal()

    def ratio(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros(len(labels)), where=denominator != 0)

    precision = ratio(correct, predicted)
    recall = ratio(correct, support)
    f1 = ratio(2 * correct, predicted + support)
    return {"rows": int(support.sum()), "accuracy": float(correct.sum() / support.sum()),
            "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()), "per_class": {
                label: {"precision": float(precision[i]), "recall": float(recall[i]),
                        "f1": float(f1[i]), "support": int(support[i])} for i, label in enumerate(labels)},
            "confusion_matrix": matrix.tolist()}
