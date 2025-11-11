import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def Ridge(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    alphas: list,
    train_cols: list,
) -> dict:
    """
    Entrena modelos Ridge (Logistic Regression con L2) para distintos valores
    de alpha (C).
    """

    results = {}

    for alpha in alphas:
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(penalty="l2", C=alpha, solver="lbfgs", max_iter=5000),
        )

        pipe.fit(x_train[train_cols], y_train)

        y_pred = pipe.predict_proba(x_val[train_cols])[:, 1]

        results[alpha] = (y_pred, y_val)

    return results


def Lasso(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    alphas: list,
    train_cols: list,
) -> dict:
    """
    Entrena modelos Lasso (Logistic Regression con L1) para distintos
    valores de alpha.
    """

    results = {}

    for alpha in alphas:
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                penalty="l1", C=alpha, solver="liblinear", max_iter=5000
            ),
        )

        pipe.fit(x_train[train_cols], y_train)

        y_pred = pipe.predict_proba(x_val[train_cols])[:, 1]

        results[alpha] = (y_pred, y_val)

    return results

