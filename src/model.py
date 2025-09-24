from typing import Dict, Any, Tuple
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from joblib import dump
from .utils import MODELS_DIR, save_json
import warnings

def grids(random_state: int=42) -> Dict[str, Dict[str, Any]]:
    return {
        "logreg": {
            "estimator": LogisticRegression(max_iter=1000, solver="liblinear", random_state=random_state),
            "param_grid": {"C": [0.1, 0.3, 1.0, 3.0, 10.0], "penalty": ["l1","l2"]},
        },
        "rf": {
            "estimator": RandomForestClassifier(n_estimators=400, random_state=random_state, n_jobs=-1),
            "param_grid": {"max_depth":[None,6,10,14], "min_samples_split":[2,5,10]},
        },
        "xgb": {
            "estimator": XGBClassifier(
                n_estimators=500, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                eval_metric="logloss", random_state=random_state, n_jobs=-1
            ),
            "param_grid": {"max_depth":[3,4,5,6], "min_child_weight":[1,3,5]},
        },
    }

def fit_best(X_train: np.ndarray, y_train: np.ndarray, cv_splits: int=5, random_state: int=42) -> Tuple[str, Any, Dict]:
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    best = {"name": None, "auc": -1.0, "cv_results": {}}
    best_est = None
    for name, spec in grids(random_state).items():
        gs = GridSearchCV(
            estimator=spec["estimator"],
            param_grid=spec["param_grid"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            verbose=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gs.fit(X_train, y_train)
        auc = gs.best_score_
        best["cv_results"][name] = {"best_params": gs.best_params_, "cv_auc": float(auc)}
        if auc > best["auc"]:
            best["auc"] = float(auc)
            best["name"] = name
            best_est = gs.best_estimator_
    best_est.fit(X_train, y_train)
    return best["name"], best_est, best

def evaluate(model, X, y) -> Dict[str, float]:
    y_prob = model.predict_proba(X)[:,1]
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y, y_pred)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred)),
        "recall": float(recall_score(y, y_pred)),
        "f1": float(f1_score(y, y_pred)),
        "roc_auc": float(roc_auc_score(y, y_prob)),
        "avg_precision": float(average_precision_score(y, y_prob)),
        "cm_TN": int(cm[0,0]), "cm_FP": int(cm[0,1]), "cm_FN": int(cm[1,0]), "cm_TP": int(cm[1,1]),
    }

def get_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        return dict(sorted({fn: float(w) for fn, w in zip(feature_names, model.feature_importances_)}.items(), key=lambda x: -x[1]))
    if hasattr(model, "coef_"):
        w = np.abs(model.coef_[0])
        return dict(sorted({fn: float(val) for fn, val in zip(feature_names, w)}.items(), key=lambda x: -x[1]))
    return {}

def run(X_train, y_train, X_test, y_test, feature_names):
    name, model, cvmeta = fit_best(X_train, y_train)
    train_metrics = evaluate(model, X_train, y_train)
    test_metrics = evaluate(model, X_test, y_test)
    fi = get_feature_importance(model, feature_names)
    dump(model, MODELS_DIR / "best_model.joblib")
    save_json({"best_model": name, "cv": cvmeta, "train": train_metrics, "test": test_metrics}, MODELS_DIR / "metrics.json")
    save_json({"feature_importance": fi}, MODELS_DIR / "feature_importance.json")
    return name, model, train_metrics, test_metrics, fi