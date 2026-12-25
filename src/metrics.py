from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
import numpy as np


def operating(y, p, t):
    z = p >= t
    tn, fp, fn, tp = map(int, confusion_matrix(y, z, labels=[0, 1]).ravel())
    return dict(
        threshold=float(t),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        precision=precision_score(y, z, zero_division=0),
        recall=recall_score(y, z),
        f1=f1_score(y, z),
        fpr=fp / (tn + fp),
        fnr=fn / (tp + fn),
    )


def metrics(y, p, t):
    x, z, _ = roc_curve(y, p)
    return dict(
        n=len(p),
        auc=roc_auc_score(y, p),
        ap=average_precision_score(y, p),
        roc=np.stack([x, z], 1).round(5).tolist(),
        **operating(y, p, t)
    )
