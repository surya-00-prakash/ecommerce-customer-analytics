"""Predict whether an order will be returned. Run: python src/train_return_model.py
USE: gives each order a return probability so risky orders can be checked or confirmed before they cost money."""
import json
from sklearn.base import clone
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "models").mkdir(exist_ok=True)
df = pd.read_csv(ROOT / "data" / "orders.csv", parse_dates=["order_date"])
# late_days = how many days after the promised date the order arrived (0 if on time).
df["late_days"] = (df.delivery_days - df.promised_days).clip(lower=0)
# Inputs: text columns are one-hot encoded, numbers are put on one scale.
CAT = ["category", "payment", "city_tier"]; NUM = ["mrp", "discount_pct", "promised_days", "delivery_days", "late_days"]
# Time-ordered split: oldest 64% train, next 16% validation (to pick the model), latest 20% test (reported once).
cut_test, cut_val = df.order_date.quantile(0.8), df.order_date.quantile(0.64)
tr, va, te = df[df.order_date < cut_val], df[(df.order_date >= cut_val) & (df.order_date < cut_test)], df[df.order_date >= cut_test]
pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT), ("n", StandardScaler(), NUM)])
# Two models: a simple one (Logistic Regression) and a stronger one (Gradient Boosting).
models = {"Logistic Regression": LogisticRegression(max_iter=1000),
          "Gradient Boosting": GradientBoostingClassifier(random_state=0)}
res, val_auc = {}, {}
for name, m in models.items():
    pipe = Pipeline([("pre", clone(pre)), ("m", m)]).fit(tr[CAT + NUM], tr.returned)
    val_auc[name] = roc_auc_score(va.returned, pipe.predict_proba(va[CAT + NUM])[:, 1])
best_name = max(val_auc, key=val_auc.get)                           # chosen on validation, not on the test set
train_all = df[df.order_date < cut_test]                            # refit the winner on train + validation
for name, m in models.items():
    pipe = Pipeline([("pre", clone(pre)), ("m", clone(m))]).fit(train_all[CAT + NUM], train_all.returned)
    p = pipe.predict_proba(te[CAT + NUM])[:, 1]
    res[name] = {"ROC_AUC": round(roc_auc_score(te.returned, p), 3), "PR_AUC": round(average_precision_score(te.returned, p), 3)}
    if name == best_name: best = pipe
res["baseline_return_rate"] = round(float(te.returned.mean()), 3)
print(json.dumps(res, indent=1)); print("best:", best_name)
joblib.dump({"model": best, "features": CAT + NUM, "name": best_name, "metrics": res}, ROOT / "models" / "return_model.joblib")
