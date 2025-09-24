
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
from .utils import FIG_DIR

def plot_confusion_matrix(y_true, y_prob, path: Path):
    y_pred = (y_prob >= 0.5).astype(int)
    disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title("Confusion Matrix (0.5 threshold)")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def plot_roc(model, X, y, path: Path):
    RocCurveDisplay.from_estimator(model, X, y)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def plot_pr(model, X, y, path: Path):
    PrecisionRecallDisplay.from_estimator(model, X, y)
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def plot_feature_importance(fi_dict, top_k: int, path: Path):
    items = list(fi_dict.items())[:top_k]
    labels = [k for k,_ in items]
    vals = [v for _,v in items]
    plt.figure(figsize=(8, max(3, 0.3*len(items))))
    y = np.arange(len(items))
    plt.barh(y, vals)
    plt.yticks(y, labels)
    plt.gca().invert_yaxis()
    plt.title(f"Top {top_k} Feature Importances")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()