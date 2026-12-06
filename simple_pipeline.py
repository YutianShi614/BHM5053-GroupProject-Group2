"""
simple_pipeline.py -- course-level analysis for BHM5053 group project, Topic 1.

Deliberately limited to what the lectures cover:
  * feature engineering - log transforms, ratios, one-hot encoding, imputation
  * time-ordered hold-out split, 5-fold stratified cross-validation, regularisation
  * models - logistic regression, random forest, XGBoost, plus the incumbent rule engine
  * class imbalance handled with class weights only
  * metrics - confusion matrix, accuracy, precision, recall, F1, ROC-AUC, PR-AUC
  * explanation - mean absolute SHAP values
  * fairness - flag and false-positive rates compared across gender, age and region

Writes ../results_simple/ (results.json, model_metrics.csv, fairness_check.csv,
data_dictionary.csv, data_summary.csv) and ../figures_simple/ (chart PNGs + meta.json).

Run:  python3 code/simple_pipeline.py
"""

import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             classification_report, precision_recall_curve, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))
# --- chart labels -------------------------------------------------------------
LAB = {
 "legit": "Genuine",
 "fraud": "Fraudulent",
 "share": "share of claims (%)",
 "t_mix": "93% genuine vs 7% fraud: severe class imbalance",
 "t_val": "Fraudulent claims settle higher",
 "logy": "log10 paid amount",
 "metrics_title": "Test-set performance of the four approaches (higher is better)",
 "prec": "Precision",
 "rec": "Recall",
 "f1": "F1",
 "score": "score",
 "model_names": [
  "Logistic\nregression",
  "Random\nforest",
  "XGBoost",
  "Rule engine"
 ],
 "roc": "ROC curves: better is further to the top-left",
 "fpr": "false-positive rate",
 "tpr": "true-positive rate (recall)",
 "rand": "random guess (0.5)",
 "cm_title": "Confusion matrix (XGBoost, threshold 0.5)",
 "cm_p": [
  "flagged as genuine",
  "flagged as fraud"
 ],
 "cm_t": [
  "actually genuine",
  "actually fraud"
 ],
 "cm_x": "model decision",
 "cm_y": "true status",
 "share_cm": "number of claims",
 "shap_x": "mean |SHAP| value (average impact on the fraud score)",
 "shap_t": "Features that drive the score",
 "flow": [
  "Claim data\namount, timing, docs",
  "Feature engineering\nlog / ratios / one-hot",
  "Train 3 models\nLR, RF, XGBoost",
  "Score & flag\nprobability > 0.5",
  "Human review\nSIU decides"
 ],
 "flow_t": "The pipeline in five steps"
}

DATA = os.path.join(HERE, "data", "claims_synthetic.csv")
OUT = os.path.join(HERE, "..", "results_simple")
FIG = os.path.join(HERE, "..", "figures_simple")
SEED = 20261201
os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

# ---- stated business assumptions (no sensitivity analysis at this level) ----
AVG_FRAUD_VALUE = None          # computed from the data
RECOVERY_RATE = 0.7             # share of a stopped fraudulent claim that is saved
COST_PER_REVIEW = 2000          # handling cost of one escalated claim

NAVY, TEAL, AMBER, GREY, RED = "#123C63", "#0E7C7B", "#E8A33D", "#8A94A6", "#C1444A"
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E3E7ED", "legend.frameon": False})

NUM = ["paid_amount", "estimated_loss", "repair_quotation", "medical_bills", "policy_limit",
       "deductible", "policy_tenure_months", "prior_claims_5y", "claimant_claims_60d",
       "number_of_vehicles", "number_of_witnesses", "notification_lag_days",
       "repair_shop_claim_velocity", "duplicates_similarity"]
DERIVED = ["log_paid", "log_estimate", "paid_to_quotation", "paid_to_estimate",
           "amount_to_limit", "doc_completeness", "new_policy", "witness_per_vehicle"]
CAT = ["line_of_business", "damage_type", "channel"]
BIN = ["claimed_injury", "police_report_filed", "photos_attached", "weekend_claim"]
# gender, age and region are kept OUT of the features and used only for the fairness check
DEMO = ["gender", "age_band", "region"]


def build_xy():
    df = pd.read_csv(DATA, parse_dates=["claim_date"])
    df["log_paid"] = np.log1p(df["paid_amount"])
    df["log_estimate"] = np.log1p(df["estimated_loss"])
    df["paid_to_quotation"] = df["paid_amount"] / (df["repair_quotation"] + 1e-6)
    df["paid_to_estimate"] = df["paid_amount"] / (df["estimated_loss"] + 1e-6)
    df["amount_to_limit"] = df["paid_amount"] / (df["policy_limit"] + 1e-6)
    df["doc_completeness"] = df[["police_report_filed", "photos_attached"]].sum(axis=1)
    df["new_policy"] = (df["policy_tenure_months"] <= 6).astype(int)
    df["witness_per_vehicle"] = df["number_of_witnesses"] / (df["number_of_vehicles"] + 1e-6)
    cols = NUM + DERIVED + BIN + CAT
    X, y = df[cols], df["is_fraud"]
    return df, X, y


def make_pre():
    num = NUM + DERIVED + BIN
    cat = CAT
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def make_models():
    return {
        "Logistic Regression": Pipeline([
            ("pre", make_pre()),
            ("m", LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))]),
        "Random Forest": Pipeline([
            ("pre", make_pre()),
            ("m", RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=25,
                                        class_weight="balanced_subsample", random_state=SEED,
                                        n_jobs=-1))]),
        "XGBoost": Pipeline([
            ("pre", make_pre()),
            ("m", xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08,
                                    subsample=0.85, colsample_bytree=0.8, reg_lambda=3.0,
                                    eval_metric="logloss", random_state=SEED, n_jobs=-1))]),
    }


def rule_engine(df):
    """Incumbent practice: six handwritten red flags, escalate on two or more hits."""
    hit = (
        (df["paid_to_estimate"].fillna(0) > 1.4).astype(int)
        + (df["claimant_claims_60d"] >= 2).astype(int)
        + (df["duplicates_similarity"] > 0.85).astype(int)
        + (df["new_policy"] & (df["notification_lag_days"] <= 2)).astype(int)
        + (df["doc_completeness"] == 0).astype(int)
        + (df["number_of_vehicles"] >= 4).astype(int)
    )
    return (hit >= 2).astype(int)   # as most carriers do today: two flags before a claim is escalated


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    df, X, y = build_xy()

    months = df["claim_month"].to_numpy()
    tr, te = months < 18, months >= 18          # split by time, never by shuffle
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models, rows = make_models(), []
    probs = {}
    for name, mdl in models.items():
        scores = cross_val_score(mdl, Xtr, ytr, cv=cv, scoring="f1")
        mdl.fit(Xtr, ytr)
        p = mdl.predict_proba(Xte)[:, 1]
        probs[name] = p
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        rows.append({
            "model": name,
            "cv_f1_mean": round(float(scores.mean()), 3),
            "cv_f1_std": round(float(scores.std()), 3),
            "accuracy": round(float((pred == yte).mean()), 3),
            "precision": round(float(tp / (tp + fp)) if tp + fp else 0.0, 3),
            "recall": round(float(tp / (tp + fn)) if tp + fn else 0.0, 3),
            "f1": round(float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0, 3),
            "roc_auc": round(float(roc_auc_score(yte, p)), 3),
            "pr_auc": round(float(average_precision_score(yte, p)), 3),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "alert_rate": round(float(pred.mean()), 4),
        })

    r_pred = rule_engine(df[te])
    tn, fp, fn, tp = confusion_matrix(yte, r_pred).ravel()
    rprob = r_pred.astype(float)
    rows.append({"model": "Rule engine (today)", "cv_f1_mean": None, "cv_f1_std": None,
                 "accuracy": round(float((r_pred == yte).mean()), 3),
                 "precision": round(float(tp / (tp + fp)) if tp + fp else 0.0, 3),
                 "recall": round(float(tp / (tp + fn)) if tp + fn else 0.0, 3),
                 "f1": round(float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0, 3),
                 "roc_auc": round(float(roc_auc_score(yte, rprob)), 3),
                 "pr_auc": round(float(average_precision_score(yte, rprob)), 3),
                 "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                 "alert_rate": round(float(r_pred.mean()), 4)})

    best = max([r for r in rows if r["model"] != "Rule engine (today)"], key=lambda r: r["pr_auc"])
    primary = best["model"]
    p_best = probs[primary]

    paid = df.loc[te, "paid_amount"].to_numpy()
    fraud_value = float(paid[yte == 1].sum())
    econ = {}
    for name in (primary, "Rule engine (today)"):
        pr = p_best if name == primary else r_pred.astype(float)
        flag = (pr >= 0.5) if name == primary else (pr >= 1)
        caught = float(paid[flag & (yte == 1)].sum())
        econ[name] = {"fraud_caught": int((flag & (yte == 1)).sum()),
                      "false_alarms": int((flag & (yte == 0)).sum()),
                      "reviewed": int(flag.sum()),
                      "value_recovered": round(caught * RECOVERY_RATE, 0),
                      "review_cost": round(float(flag.sum()) * COST_PER_REVIEW, 0),
                      "net_value": round(caught * RECOVERY_RATE - float(flag.sum()) * COST_PER_REVIEW, 0),
                      "fraud_gross_loss": round(fraud_value, 0)}

    fair = []
    for attr in DEMO:
        grp = df.loc[te, attr].to_numpy()
        pred_b = (p_best >= 0.5).astype(int)
        for g in sorted(pd.unique(grp)):
            m = grp == g
            neg, pos = m & (yte == 0), m & (yte == 1)
            fair.append({"attribute": attr, "group": str(g), "n_claims": int(m.sum()),
                         "fraud_rate": round(float(yte[m].mean()), 4),
                         "flag_rate": round(float(pred_b[m].mean()), 4),
                         "false_positive_rate": round(float(pred_b[neg].mean()), 4) if neg.any() else None,
                         "catch_rate": round(float(pred_b[pos].mean()), 4) if pos.any() else None})

    shap_top, case = {}, {}
    try:
        import shap
        base = models[primary].named_steps["pre"]
        Xt = base.transform(X[te])
        sample = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
        import re as _re2
        names = [_re2.sub(r"^(num|cat|m)[0-9 _]*__", "", n) for n in base.get_feature_names_out()]
        sv = shap.TreeExplainer(models[primary].named_steps["m"]).shap_values(sample)
        sv = sv if isinstance(sv, np.ndarray) else sv[1]
        imp = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
        import re as _re
        shap_top = {_re.sub(r"^(num|cat|m)_{1,2}", "", k): round(float(v), 3)
                    for k, v in imp.head(10).items()}
        order = np.argsort(-p_best)[:1]
        i = int(order[0])
        row = df.loc[te].iloc[i]
        case = {"claim_id": str(row["claim_id"]), "score": round(float(p_best[i]), 3),
                "paid": float(row["paid_amount"]), "scheme": str(row["fraud_scheme"]),
                "top_features": list(shap_top)[:4]}
    except Exception as exc:
        case = {"error": repr(exc)}

    thr_rows = []
    for t in (0.2, 0.3, 0.5, 0.7, 0.9):
        fl = (p_best >= t)
        tn2, fp2, fn2, tp2 = confusion_matrix(yte, fl.astype(int)).ravel()
        thr_rows.append({"threshold": t, "alert_rate": round(float(fl.mean()), 4),
                         "precision": round(float(tp2 / (tp2 + fp2)) if tp2 + fp2 else 0.0, 3),
                         "recall": round(float(tp2 / (tp2 + fn2)) if tp2 + fn2 else 0.0, 3),
                         "fraud_caught": int(tp2), "false_alarms": int(fp2),
                         "net_value": round(float(paid[fl & (yte == 1)].sum()) * RECOVERY_RATE
                                            - float(fl.sum()) * COST_PER_REVIEW, 0)})

    out = {
        "threshold_choices": thr_rows,
        "meta": {"n_claims": int(len(df)), "n_train": int(tr.sum()), "n_test": int(te.sum()),
                 "fraud_rate": float(y.mean()), "test_fraud_rate": float(yte.mean()),
                 "n_features_used": len(NUM + DERIVED + BIN + CAT),
                 "models": list(models), "split": "by claim month: cohorts 1-18 for training, 19-24 held out for testing",
                 "seed": SEED,
                 "assumptions": {"recovery_rate": RECOVERY_RATE, "cost_per_review": COST_PER_REVIEW},
                 "excluded_from_features": ["gender", "age", "age_band", "region", "income_band"]},
        "metrics": rows, "primary_model": primary, "economics": econ, "fairness": fair,
        "shap_top": shap_top, "example_case": case,
        "fraud_value_test": round(fraud_value, 0),
        "avg_fraud_claim_value": round(float(paid[yte == 1].mean()), 0),
        "avg_legit_claim_value": round(float(paid[yte == 0].mean()), 0),
    }
    json.dump(out, open(os.path.join(OUT, "results.json"), "w"), indent=2, ensure_ascii=False)

    make_figures(df, yte, p_best, probs, rows, shap_top, models[primary])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "model_metrics.csv"), index=False)
    df.drop(columns=["claim_id", "claim_date", "repair_shop_id", "fraud_scheme"]).describe().T.round(2) \
      .to_csv(os.path.join(OUT, "data_summary.csv"))
    pd.DataFrame(fair).to_csv(os.path.join(OUT, "fairness_check.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nprimary model:", primary, "| net value:", econ[primary]["net_value"], "vs rules:",
          econ["Rule engine (today)"]["net_value"])
    print("SHAP top:", list(shap_top)[:5])
    return out


def make_figures(df, yte, p_best, probs, rows, shap_top, model):
    # 1 data profile
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    vc = df["is_fraud"].value_counts()
    ax[0].bar([LAB["legit"], LAB["fraud"]], [vc[0] / len(df) * 100, vc[1] / len(df) * 100],
              color=[GREY, RED])
    for i, v in enumerate([vc[0] / len(df) * 100, vc[1] / len(df) * 100]):
        ax[0].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=11)
    ax[0].set_ylabel(LAB["share"])
    ax[0].set_ylim(0, 105)
    ax[0].set_title(LAB["t_mix"])
    box = ax[1].boxplot([np.log10(df.loc[df.is_fraud == 0, "paid_amount"].clip(lower=1)),
                         np.log10(df.loc[df.is_fraud == 1, "paid_amount"].clip(lower=1))],
                        tick_labels=[LAB["legit"], LAB["fraud"]], patch_artist=True,
                        boxprops=dict(facecolor="#DCE6F1"), medianprops=dict(color=RED))
    ax[1].set_ylabel(LAB["logy"])
    ax[1].set_title(LAB["t_val"])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "s1_data.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2 metric comparison
    m = pd.DataFrame(rows)
    x = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    for i, col in enumerate(["precision", "recall", "f1"]):
        ax.bar(x + (i - 1) * 0.24, m[col], width=0.23, color=[NAVY, TEAL, AMBER][i],
               label={"precision": LAB["prec"], "recall": LAB["rec"], "f1": LAB["f1"]}[col])
    ax.set_xticks(x)
    ax.set_xticklabels(LAB["model_names"])
    ax.set_ylim(0, 1)
    ax.set_ylabel(LAB["score"])
    ax.set_title(LAB["metrics_title"])
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "s2_metrics.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3 ROC curves
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for i, (k, p) in enumerate(probs.items()):
        f, t, _ = roc_curve(yte, p)
        ax.plot(f, t, lw=2, color=[NAVY, TEAL, AMBER][i],
                label=f"{k}（AUC {roc_auc_score(yte, p):.2f}）")
    ax.plot([0, 1], [0, 1], ls=":", color=GREY, label=LAB["rand"])
    ax.set_xlabel(LAB["fpr"])
    ax.set_ylabel(LAB["tpr"])
    ax.set_title(LAB["roc"])
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "s3_roc.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 4 confusion matrix
    pred = (p_best >= 0.5).astype(int)
    cm = confusion_matrix(yte, pred)
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i][j]:,}", ha="center", va="center",
                    color="white" if cm[i][j] > cm.max() * 0.5 else NAVY, fontsize=13)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(LAB["cm_p"])
    ax.set_yticklabels(LAB["cm_t"])
    ax.set_xlabel(LAB["cm_x"])
    ax.set_ylabel(LAB["cm_y"])
    ax.set_title(LAB["cm_title"])
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "s4_confusion.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 5 SHAP
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    items = list(shap_top.items())[:10][::-1]
    ax.barh([k for k, _ in items], [v for _, v in items], color=NAVY)
    ax.set_xlabel(LAB["shap_x"])
    ax.set_title(LAB["shap_t"])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "s5_shap.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 6 five-step flow diagram
    steps = LAB["flow"]
    fig, ax = plt.subplots(figsize=(11, 2.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 22)
    ax.axis("off")
    for i, s in enumerate(steps):
        x0 = 2 + i * 19.6
        ax.add_patch(plt.Rectangle((x0, 5), 16.6, 12, fc="#EAF1F8", ec=NAVY, lw=1.2))
        ax.text(x0 + 8.3, 11, s, ha="center", va="center", fontsize=9, color="#12202E")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x0 + 19.4, 11), xytext=(x0 + 16.8, 11),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4))
    ax.text(50, 20, LAB["flow_t"], ha="center", fontsize=11, fontweight="bold", color=NAVY)
    fig.savefig(os.path.join(FIG, "s6_flow.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    
    return sorted(os.listdir(FIG))


def write_meta():
    """Record chart pixel sizes so the document builders can scale them exactly."""
    from PIL import Image
    meta = {}
    for f in sorted(os.listdir(FIG)):
        if f.endswith(".png"):
            w, h = Image.open(os.path.join(FIG, f)).size
            meta[f] = {"w": w, "h": h, "aspect": round(h / w, 5)}
    json.dump(meta, open(os.path.join(FIG, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
    write_meta()
