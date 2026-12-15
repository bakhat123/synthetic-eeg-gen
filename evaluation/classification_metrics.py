import pandas as pd
import sklearn.metrics as sm


def aggregate(m, p):
    a = m.assign(p=p).groupby("recording").mean()
    return a.label.to_numpy(), a.p.to_numpy()


def metrics(y, p, t):
    q = p >= t
    return dict(
        BA=sm.balanced_accuracy_score(y, q),
        F1=sm.f1_score(y, q, average="macro"),
        recall=sm.recall_score(y, q),
        specificity=sm.recall_score(y, q, pos_label=0),
        AUROC=sm.roc_auc_score(y, p),
        precision=sm.precision_score(y, q, zero_division=0),
        accuracy=sm.accuracy_score(y, q),
        matrix=sm.confusion_matrix(y, q).tolist(),
    )
