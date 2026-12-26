"""
Credit Risk: Probability-of-Default (PD) Scorecard
--------------------------------------------------
Data : German Credit (1,000 loan applicants, 20 attributes, 30% defaults)
Steps: 1) Weight-of-Evidence (WoE) binning + Information Value (IV) feature screening
       2) Logistic-regression PD model on WoE features -> points-based scorecard
       3) Benchmark against a gradient-boosted tree model (XGBoost)
       4) Validate with AUC, Gini, KS; choose a cut-off using a misclassification cost matrix
Run  : python scorecard.py   (writes results/ and figures/)
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_URL = "https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv"
LOCAL = os.path.join(HERE, "data", "german_credit.csv")
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(LOCAL if os.path.exists(LOCAL) else DATA_URL)
df["default"] = 1 - df["credit_risk"]          # credit_risk: 1 = good, 0 = bad
df = df.drop(columns="credit_risk")
print(f"Rows: {len(df)}, default rate: {df['default'].mean():.1%}")

train, test = train_test_split(df, test_size=0.3, stratify=df["default"], random_state=42)

NUMERIC = ["duration", "amount", "age"]
CATEG = [c for c in df.columns if c not in NUMERIC + ["default"]]


# ---------------------------------------------------------------- 2. WoE / IV
def make_bins(train_col, n=5):
    """Quantile bin edges learned on TRAIN only (avoids leakage)."""
    edges = np.unique(np.quantile(train_col, np.linspace(0, 1, n + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def to_bucket(series, col, edges):
    if col in edges:
        return pd.cut(series, edges[col]).astype(str)
    return series.astype(str)


def woe_table(bucket, y, eps=0.5):
    t = pd.crosstab(bucket, y)
    t.columns = ["good", "bad"]
    t = t + eps                                     # Laplace smoothing for empty cells
    dist_good = t["good"] / t["good"].sum()
    dist_bad = t["bad"] / t["bad"].sum()
    t["woe"] = np.log(dist_good / dist_bad)
    t["iv"] = (dist_good - dist_bad) * t["woe"]
    return t


edges = {c: make_bins(train[c]) for c in NUMERIC}
woe_maps, iv = {}, {}
for c in NUMERIC + CATEG:
    t = woe_table(to_bucket(train[c], c, edges), train["default"])
    woe_maps[c] = t["woe"].to_dict()
    iv[c] = t["iv"].sum()

iv = pd.Series(iv).sort_values(ascending=False)
iv.to_csv(os.path.join(HERE, "results", "information_value.csv"), header=["IV"])
selected = iv[iv >= 0.02].index.tolist()           # standard rule: IV < 0.02 = useless
print(f"\nInformation Value (top 8):\n{iv.head(8).round(3)}")
print(f"Selected {len(selected)} of {len(iv)} features with IV >= 0.02")


def woe_transform(frame):
    out = pd.DataFrame(index=frame.index)
    for c in selected:
        out[c] = to_bucket(frame[c], c, edges).map(woe_maps[c]).fillna(0.0)
    return out


Xtr_w, Xte_w = woe_transform(train), woe_transform(test)
ytr, yte = train["default"].values, test["default"].values


# ---------------------------------------------------------------- 3. Models
def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return np.max(tpr - fpr)


def evaluate(name, y, p):
    auc = roc_auc_score(y, p)
    return {"model": name, "AUC": round(auc, 3), "Gini": round(2 * auc - 1, 3), "KS": round(ks_stat(y, p), 3)}


cv = StratifiedKFold(5, shuffle=True, random_state=42)

logit = LogisticRegression(C=1.0, max_iter=1000)
cv_logit = cross_val_score(logit, Xtr_w, ytr, cv=cv, scoring="roc_auc")
logit.fit(Xtr_w, ytr)
p_logit = logit.predict_proba(Xte_w)[:, 1]

# XGBoost on one-hot raw features
X_all = pd.get_dummies(df.drop(columns="default"), drop_first=True).astype(float)
X_all.columns = [f"f{i}_" + "".join(ch if ch.isalnum() else "_" for ch in c) for i, c in enumerate(X_all.columns)]
Xtr_raw, Xte_raw = X_all.loc[train.index], X_all.loc[test.index]
xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8, eval_metric="auc", random_state=42)
cv_xgb = cross_val_score(xgb, Xtr_raw, ytr, cv=cv, scoring="roc_auc")
xgb.fit(Xtr_raw, ytr)
p_xgb = xgb.predict_proba(Xte_raw)[:, 1]

metrics = pd.DataFrame([evaluate("WoE Logistic Scorecard", yte, p_logit),
                        evaluate("XGBoost", yte, p_xgb)])
metrics["CV AUC (train, 5-fold)"] = [f"{cv_logit.mean():.3f} ± {cv_logit.std():.3f}",
                                     f"{cv_xgb.mean():.3f} ± {cv_xgb.std():.3f}"]
print(f"\nTest-set performance:\n{metrics.to_string(index=False)}")
metrics.to_csv(os.path.join(HERE, "results", "model_comparison.csv"), index=False)

# ---------------------------------------------------------------- 4. Scorecard points
# Convention: 600 points = odds of 50:1 (good:bad); every 20 points doubles the odds (PDO)
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50
factor = PDO / np.log(2)
offset = BASE_SCORE - factor * np.log(BASE_ODDS)
n = len(selected)
rows = []
for coef, c in zip(logit.coef_[0], selected):
    for bucket, w in woe_maps[c].items():
        # log-odds of GOOD = -(intercept + sum b_i * woe_i); split intercept evenly
        pts = -(coef * w + logit.intercept_[0] / n) * factor + offset / n
        rows.append({"feature": c, "bucket": bucket, "woe": round(w, 3), "points": round(pts)})
scorecard = pd.DataFrame(rows)
scorecard.to_csv(os.path.join(HERE, "results", "scorecard_points.csv"), index=False)

score_te = offset - factor * (logit.intercept_[0] + Xte_w.values @ logit.coef_[0])

# ---------------------------------------------------------------- 5. Cost-based cut-off
# Dataset's cost matrix: approving a defaulter costs 5, rejecting a good customer costs 1
thresholds = np.linspace(0.05, 0.95, 91)
# choose the cut-off on out-of-fold TRAIN predictions, then report it on the untouched test set
p_oof = cross_val_predict(LogisticRegression(max_iter=1000), Xtr_w, ytr, cv=cv, method="predict_proba")[:, 1]
cost = lambda t, p, y: 5 * np.sum((p < t) & (y == 1)) + 1 * np.sum((p >= t) & (y == 0))
best_t = thresholds[int(np.argmin([cost(t, p_oof, ytr) for t in thresholds]))]
costs = [cost(best_t, p_logit, yte)]
naive_cost = 5 * np.sum((p_logit < 0.5) & (yte == 1)) + np.sum((p_logit >= 0.5) & (yte == 0))
approve_rate = np.mean(p_logit < best_t)
bad_rate_approved = yte[p_logit < best_t].mean()
print(f"\nCost-optimal PD cut-off (chosen on train): {best_t:.2f}; test cost {min(costs)} vs {naive_cost} at 0.50")
print(f"Approval rate {approve_rate:.1%}, default rate among approved {bad_rate_approved:.1%} "
      f"(portfolio average {yte.mean():.1%})")

summary = {
    "n_rows": len(df), "default_rate": round(df["default"].mean(), 3),
    "features_selected": len(selected), "features_total": len(iv),
    "top_iv_features": iv.head(5).round(3).to_dict(),
    "test_metrics": metrics.to_dict(orient="records"),
    "cost_optimal_cutoff": round(float(best_t), 2),
    "cost_at_optimal": int(min(costs)), "cost_at_0.5": int(naive_cost),
    "cost_reduction_pct": round(100 * (1 - min(costs) / naive_cost), 1),
    "approval_rate": round(float(approve_rate), 3),
    "default_rate_among_approved": round(float(bad_rate_approved), 3),
}
with open(os.path.join(HERE, "results", "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

# ---------------------------------------------------------------- 6. Figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for name, p in [("WoE Logistic", p_logit), ("XGBoost", p_xgb)]:
    fpr, tpr, _ = roc_curve(yte, p)
    ax[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(yte, p):.3f})")
ax[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
ax[0].set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
ax[0].legend()
ax[1].hist(score_te[yte == 0], bins=20, alpha=0.6, label="Non-default")
ax[1].hist(score_te[yte == 1], bins=20, alpha=0.6, label="Default")
ax[1].set(title="Scorecard points by outcome", xlabel="Score", ylabel="Applicants")
ax[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(HERE, "figures", "roc_and_score_distribution.png"), dpi=130)

fig, ax = plt.subplots(figsize=(7, 4.5))
iv.sort_values().plot.barh(ax=ax, color=["#bbb" if v < 0.02 else "#2b6cb0" for v in iv.sort_values()])
ax.axvline(0.02, ls="--", color="red", lw=1)
ax.set(title="Information Value by feature (grey = dropped)", xlabel="IV")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "figures", "information_value.png"), dpi=130)
print("\nSaved results/ and figures/")
