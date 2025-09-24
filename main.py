import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import json
from copy import deepcopy

from sklearn.metrics import (
    precision_recall_curve, classification_report, brier_score_loss, roc_auc_score
)
from sklearn.model_selection import StratifiedShuffleSplit, learning_curve, StratifiedKFold, cross_val_score
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import ConfusionMatrixDisplay

from src.preprocess import run as preprocess_run, DEFAULT_RAW_FILENAME
from src.model import run as model_run
from src.utils import (
    DATA_RAW, DATA_PROCESSED, REPORTS_DIR, FIG_DIR, MODELS_DIR,
    save_json, set_seed
)
from src.visualize import (
    plot_confusion_matrix, plot_roc, plot_pr, plot_feature_importance
)

def build_summary_md(test_metrics, top_features, tuned, class_reports, calib_info, cost_info, export_info, stability):
    lines = []
    lines.append("# Telco Customer Churn: Summary\n")

    if stability:
        lines.append("## Model Stability (CV on train)\n")
        lines.append(f"- cv_auc_mean: {stability['cv_auc_mean']:.4f}")
        lines.append(f"- cv_auc_std: {stability['cv_auc_std']:.4f}\n")

    lines.append("## Test Metrics (threshold = 0.5)\n")
    for k in ["roc_auc","avg_precision","accuracy","precision","recall","f1","cm_TN","cm_FP","cm_FN","cm_TP"]:
        lines.append(f"- **{k}**: {test_metrics[k]:.4f}" if isinstance(test_metrics[k], float) else f"- **{k}**: {test_metrics[k]}")

    lines.append("\n## Tuned Thresholds\n")
    lines.append(f"- best_f1_threshold: {tuned['best_f1_threshold']:.4f}")
    lines.append(f"- precision_at_best_f1: {tuned['precision_at_best_f1']:.4f}")
    lines.append(f"- recall_at_best_f1: {tuned['recall_at_best_f1']:.4f}")
    lines.append(f"- f1_at_best_f1: {tuned['f1_at_best_f1']:.4f}")
    if 'target_recall' in tuned:
        lines.append(f"- threshold_at_recall_{int(100*tuned['target_recall'])}: {tuned['threshold_at_target_recall']:.4f}")
        lines.append(f"- precision_at_recall_{int(100*tuned['target_recall'])}: {tuned['precision_at_target_recall']:.4f}")

    if calib_info:
        lines.append("\n## Probability Calibration\n")
        lines.append(f"- method: {calib_info['method']}")
        lines.append(f"- calib_brier: {calib_info['brier']:.4f}")
        lines.append(f"- calib_auc: {calib_info['auc']:.4f}")

    if cost_info:
        lines.append("\n## Cost-Sensitive Thresholding\n")
        lines.append(f"- contact_cost: {cost_info['contact_cost']}")
        lines.append(f"- save_rate: {cost_info['save_rate']}")
        lines.append(f"- retained_value: {cost_info['retained_value']}")
        lines.append(f"- best_profit_threshold: {cost_info['best_threshold']:.4f}")
        lines.append(f"- profit_per_1k: {cost_info['profit_per_1k']:.2f}")

    if export_info:
        lines.append("\n## High-Risk Customer Export\n")
        lines.append(f"- cutoff_threshold: {export_info['cutoff']:.4f}")
        lines.append(f"- exported_rows: {export_info['n_rows']}")
        lines.append(f"- file: {export_info['path']}")

    lines.append("\n## Classification Reports\n")
    for label, report in class_reports.items():
        lines.append(f"### Threshold {label}\n")
        lines.append("```\n" + report + "\n```\n")

    lines.append("\n## Top Features\n")
    for k,v in list(top_features.items())[:15]:
        lines.append(f"- {k}: {v:.4f}")
    return "\n".join(lines)

def tuned_thresholds(y_true, y_prob, target_recall: float = 0.70):
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1 = 2*prec*rec/(prec+rec+1e-12)
    best_idx = np.nanargmax(f1[:-1])
    best_thr = thr[best_idx]
    tuned = {
        "best_f1_threshold": float(best_thr),
        "precision_at_best_f1": float(prec[best_idx]),
        "recall_at_best_f1": float(rec[best_idx]),
        "f1_at_best_f1": float(f1[best_idx]),
    }
    idx = np.where(rec[:-1] >= target_recall)[0]
    if len(idx) > 0:
        i = idx[-1]
        tuned.update({
            "target_recall": float(target_recall),
            "threshold_at_target_recall": float(thr[i]),
            "precision_at_target_recall": float(prec[i])
        })
    return tuned

def plot_confusion_at(y_true, y_prob, thr, path: Path, title: str):
    y_pred = (y_prob >= thr).astype(int)
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def probability_calibration(base_model, X_train, y_train, X_valid, y_valid):
    methods = ["sigmoid", "isotonic"]
    best = None
    for m in methods:
        try:
            mdl = CalibratedClassifierCV(deepcopy(base_model), method=m, cv=3)
            mdl.fit(X_train, y_train)
            p = mdl.predict_proba(X_valid)[:,1]
            brier = brier_score_loss(y_valid, p)
            auc = roc_auc_score(y_valid, p)
            if (best is None) or (brier < best["brier"]):
                best = {"model": mdl, "method": m, "brier": brier, "auc": auc}
        except Exception as e:
            print(f"Calibration method {m} failed: {e}")
    return best

def cost_sensitive_threshold(y_prob, contact_cost=5.0, save_rate=0.2, retained_value=100.0):
    ts = np.linspace(0.01, 0.99, 99)
    best = {"t": 0.5, "profit": -1e18}
    profits = []
    for t in ts:
        mask = y_prob >= t
        if mask.sum() == 0:
            profits.append(0.0)
            continue
        profit = (save_rate * retained_value * y_prob[mask] - contact_cost).sum()
        profits.append(profit)
        if profit > best["profit"]:
            best = {"t": float(t), "profit": float(profit)}
    return ts, np.array(profits), best

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_csv", type=str, default=str(DATA_RAW / DEFAULT_RAW_FILENAME))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target_recall", type=float, default=0.70)
    parser.add_argument("--contact_cost", type=float, default=5.0)
    parser.add_argument("--save_rate", type=float, default=0.20)
    parser.add_argument("--retained_value", type=float, default=100.0)
    parser.add_argument("--export_highrisk", action="store_true", help="Export top high-risk customers")
    parser.add_argument("--export_topn", type=int, default=100, help="Number of rows to export")
    args = parser.parse_args()

    set_seed(args.seed)

    raw_path = Path(args.raw_csv)
    if not raw_path.exists():
        print(f"Raw CSV not found at {raw_path}.")
        return

    info = preprocess_run(raw_path)
    print(f"Preprocessing done. {info}")

    X_train = np.load(DATA_PROCESSED / "X_train.npy")
    X_test = np.load(DATA_PROCESSED / "X_test.npy")
    y_train = np.load(DATA_PROCESSED / "y_train.npy")
    y_test = np.load(DATA_PROCESSED / "y_test.npy")
    meta = pd.read_json(DATA_PROCESSED / "meta.json", typ="series")
    feature_names = list(meta["feature_names"])

    name, model, train_metrics, test_metrics, fi = model_run(X_train, y_train, X_test, y_test, feature_names)
    print(f"Best model: {name}")

    try:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        stability = {"cv_auc_mean": float(cv_scores.mean()), "cv_auc_std": float(cv_scores.std())}
    except Exception as e:
        print(f"CV stability failed: {e}")
        stability = None

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    y_prob_test = model.predict_proba(X_test)[:,1]
    try:
        plot_confusion_matrix(y_test, y_prob_test, FIG_DIR / "confusion_matrix.png")
        plot_roc(model, X_test, y_test, FIG_DIR / "roc_curve.png")
        plot_pr(model, X_test, y_test, FIG_DIR / "pr_curve.png")
        plot_feature_importance(fi, top_k=min(20, len(fi)), path=FIG_DIR / "feature_importance.png")
    except Exception as e:
        print(f"Plotting error (base): {e}")

    tuned = tuned_thresholds(y_test, y_prob_test, target_recall=args.target_recall)
    try:
        plot_confusion_at(y_test, y_prob_test, tuned['best_f1_threshold'], FIG_DIR / "confusion_matrix_bestF1.png",
                          f"Confusion Matrix (thr={tuned['best_f1_threshold']:.2f}, best F1)")
        if 'threshold_at_target_recall' in tuned:
            plot_confusion_at(y_test, y_prob_test, tuned['threshold_at_target_recall'], FIG_DIR / "confusion_matrix_targetRecall.png",
                              f"Confusion Matrix (thr={tuned['threshold_at_target_recall']:.2f}, recall>={int(100*tuned['target_recall'])}%)")
    except Exception as e:
        print(f"Plotting error (confusion): {e}")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    (idx_tr, idx_val) = next(sss.split(X_train, y_train))
    calib = probability_calibration(model, X_train[idx_tr], y_train[idx_tr], X_train[idx_val], y_train[idx_val])
    calib_info = {"method": calib['method'], "brier": calib['brier'], "auc": calib['auc']} if calib else None
    y_prob_cal = calib["model"].predict_proba(X_test)[:,1] if calib else y_prob_test

    try:
        frac_pos, mean_pred = calibration_curve(y_test, y_prob_cal, n_bins=10, strategy="uniform")
        plt.figure()
        plt.plot(mean_pred, frac_pos, marker="o")
        plt.plot([0,1],[0,1], linestyle="--")
        plt.xlabel("Mean predicted prob")
        plt.ylabel("Fraction of positives")
        method = calib['method'] if calib else 'none'
        plt.title(f"Calibration curve ({method})")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "calibration_curve.png")
        plt.close()
    except Exception as e:
        print(f"Calibration plotting failed: {e}")

    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values
        plt.figure()
        rng = np.random.default_rng(args.seed)
        shap.summary_plot(sv, features=X_test, feature_names=feature_names, show=False, rng=rng)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "shap_summary.png")
        plt.close()
    except Exception as e:
        print(f"SHAP skipped: {e}")

    try:
        idx_tenure = feature_names.index("tenure") if "tenure" in feature_names else None
        idx_contract_m2m = feature_names.index("Contract_Month-to-month") if "Contract_Month-to-month" in feature_names else None
        if idx_tenure is not None:
            PartialDependenceDisplay.from_estimator(model, X_test, [idx_tenure])
            plt.title("PDP: tenure")
            plt.tight_layout()
            plt.savefig(FIG_DIR / "pdp_tenure.png")
            plt.close()
        if (idx_tenure is not None) and (idx_contract_m2m is not None):
            PartialDependenceDisplay.from_estimator(model, X_test, [(idx_tenure, idx_contract_m2m)])
            plt.title("PDP: tenure x Contract_Month-to-month")
            plt.tight_layout()
            plt.savefig(FIG_DIR / "pdp_tenure_x_contract.png")
            plt.close()
    except Exception as e:
        print(f"PDP skipped: {e}")

    try:
        train_sizes, train_scores, val_scores = learning_curve(
            model, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 6), shuffle=True, random_state=args.seed
        )
        plt.figure()
        plt.plot(train_sizes, train_scores.mean(axis=1), marker='o', label='train AUC')
        plt.plot(train_sizes, val_scores.mean(axis=1), marker='s', label='cv AUC')
        plt.xlabel('Train size')
        plt.ylabel('ROC-AUC')
        plt.title('Learning curve (best model)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIG_DIR / "learning_curve.png")
        plt.close()
    except Exception as e:
        print(f"Learning curve skipped: {e}")

    ts, profits, best = cost_sensitive_threshold(
        y_prob_cal, contact_cost=args.contact_cost, save_rate=args.save_rate, retained_value=args.retained_value
    )
    try:
        plt.figure()
        plt.plot(ts, profits)
        plt.xlabel('Threshold')
        plt.ylabel('Total profit (test set)')
        plt.title('Profit vs threshold (calibrated probs)')
        plt.tight_layout()
        plt.savefig(FIG_DIR / "profit_curve.png")
        plt.close()
    except Exception as e:
        print(f"Profit curve skipped: {e}")

    cost_info = {
        "contact_cost": args.contact_cost,
        "save_rate": args.save_rate,
        "retained_value": args.retained_value,
        "best_threshold": float(best['t']),
        "profit_per_1k": float(1000.0 * best['profit'] / max(1, len(y_prob_cal)))
    }

    class_reports = {}
    y_pred_default = (y_prob_test >= 0.5).astype(int)
    class_reports["0.5"] = classification_report(y_test, y_pred_default, digits=3)
    y_pred_bestf1 = (y_prob_test >= tuned['best_f1_threshold']).astype(int)
    class_reports["bestF1"] = classification_report(y_test, y_pred_bestf1, digits=3)
    if 'threshold_at_target_recall' in tuned:
        y_pred_target = (y_prob_test >= tuned['threshold_at_target_recall']).astype(int)
        class_reports[f"recall>={int(100*tuned['target_recall'])}%"] = classification_report(y_test, y_pred_target, digits=3)

    summary_md = build_summary_md(test_metrics, fi, tuned, class_reports, calib_info, cost_info, export_info=None, stability=stability)
    with open(REPORTS_DIR / "summary.md", "w", encoding="utf-8") as f:
        f.write(summary_md)

    try:
        metrics_path = MODELS_DIR / "metrics.json"
        prev = json.loads(Path(metrics_path).read_text(encoding="utf-8")) if metrics_path.exists() else {}
        prev.update({"tuned": tuned, "calibration": calib_info, "cost_curve": cost_info, "stability": stability})
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(prev, f, indent=2)
    except Exception as e:
        print(f"Saving metrics.json failed: {e}")

    print("Artifacts saved under reports/ and models/.")

if __name__ == "__main__":
    main()