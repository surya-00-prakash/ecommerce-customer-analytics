"""Customer segments (RFM + KMeans) and bad-review risk model on the real Olist data."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

R = "data/raw/"
orders = pd.read_csv(R + "olist_orders_dataset.csv", parse_dates=["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"])
cust = pd.read_csv(R + "olist_customers_dataset.csv")
items = pd.read_csv(R + "olist_order_items_dataset.csv")
pay = pd.read_csv(R + "olist_order_payments_dataset.csv")
rev = pd.read_csv(R + "olist_order_reviews_dataset.csv").groupby("order_id", as_index=False)["review_score"].mean()
prod = pd.read_csv(R + "olist_products_dataset.csv")[["product_id", "product_category_name"]]
trans = pd.read_csv(R + "product_category_name_translation.csv")

# ---------- one row per order ----------
o = orders[orders.order_status == "delivered"].merge(cust[["customer_id", "customer_unique_id", "customer_state"]], on="customer_id")
agg = items.merge(prod, on="product_id", how="left").groupby("order_id").agg(
    price=("price", "sum"), freight=("freight_value", "sum"), n_items=("order_item_id", "max"), cat=("product_category_name", "first")).reset_index()
p = pay.groupby("order_id").agg(paid=("payment_value", "sum"), installments=("payment_installments", "max"), pay_type=("payment_type", "first")).reset_index()
o = o.merge(agg, on="order_id").merge(p, on="order_id").merge(rev, on="order_id", how="left")
o = o.merge(trans, on="product_category_name", how="left") if False else o
o["cat"] = o["cat"].map(dict(zip(trans.product_category_name, trans.product_category_name_english))).fillna("other")
o = o.dropna(subset=["order_delivered_customer_date", "paid"]).copy()
print("delivered orders used:", len(o), "customers:", o.customer_unique_id.nunique())

# ---------- 1. RFM + KMeans ----------
now = o.order_purchase_timestamp.max() + pd.Timedelta(days=1)
c = o.groupby("customer_unique_id").agg(recency=("order_purchase_timestamp", lambda s: (now - s.max()).days), orders=("order_id", "count"),
                                        spend=("paid", "sum"), avg_review=("review_score", "mean")).reset_index()
c["avg_review"] = c.avg_review.fillna(c.avg_review.mean())
Z = StandardScaler().fit_transform(np.c_[np.log1p(c.recency), np.log1p(c.spend), (c.orders > 1).astype(float) * 2, c.avg_review])
c["cluster"] = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(Z)
prof = c.groupby("cluster").agg(customers=("customer_unique_id", "count"), avg_recency_days=("recency", "mean"), avg_orders=("orders", "mean"),
                                avg_spend=("spend", "mean"), avg_review=("avg_review", "mean"), total_revenue=("spend", "sum"))
names = {}
for k, r in prof.iterrows():
    if r.avg_orders > 1.5: names[k] = "Repeat customers"
    elif r.avg_review < 3: names[k] = "Unhappy one-time buyers"
    elif r.avg_recency_days > prof.avg_recency_days.median(): names[k] = "Lapsed one-time buyers"
    else: names[k] = "Recent one-time buyers"
# make names unique if two clusters got the same label
seen = {}
for k in names:
    seen[names[k]] = seen.get(names[k], 0) + 1
    if seen[names[k]] > 1: names[k] += f" ({seen[names[k]]})"
prof.index = prof.index.map(names)
prof["revenue_share_%"] = (100 * prof.total_revenue / prof.total_revenue.sum()).round(1)
prof = prof.round(1).reset_index().rename(columns={"cluster": "segment"}).sort_values("total_revenue", ascending=False)
prof.to_csv("reports/segment_summary.csv", index=False)
print(prof.to_string(index=False))
ax = prof.set_index("segment")["revenue_share_%"].plot.barh(color="#2f6fba", figsize=(7, 3.2)); ax.set_xlabel("Share of revenue (%)"); ax.set_ylabel("")
plt.tight_layout(); plt.savefig("reports/revenue_by_segment.png", dpi=120); plt.close()

# ---------- 2. Bad-review risk model ----------
o = o.dropna(subset=["review_score"]).copy()
o["bad_review"] = (o.review_score <= 2).astype(int)
o["promised_days"] = (o.order_estimated_delivery_date - o.order_purchase_timestamp).dt.total_seconds() / 86400
o["delay_days"] = (o.order_delivered_customer_date - o.order_estimated_delivery_date).dt.total_seconds() / 86400  # > 0 = late
o["freight_share"] = o.freight / (o.price + o.freight).clip(lower=1)
top = o.cat.value_counts().index[:20]
o["cat"] = np.where(o.cat.isin(top), o.cat, "other")
o["pay_type"] = o.pay_type.fillna("other")
NUM = ["price", "freight", "freight_share", "n_items", "installments", "promised_days", "delay_days"]
CAT = ["cat", "pay_type", "customer_state"]
cut = pd.Timestamp("2018-05-01")
tr, te = o[o.order_delivered_customer_date < cut], o[o.order_purchase_timestamp >= cut]  # train on the past, test on the future
tr = tr[tr.order_purchase_timestamp < cut]
print(f"train {len(tr)} (bad-review rate {tr.bad_review.mean():.1%}), test {len(te)} ({te.bad_review.mean():.1%})")
pre_lin = ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM), ("c", OneHotEncoder(handle_unknown="ignore"), CAT)])
from sklearn.preprocessing import OrdinalEncoder
pre_gb = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT)], remainder="passthrough")
gb_cols = CAT + NUM
models = {"Logistic regression": Pipeline([("p", pre_lin), ("m", LogisticRegression(max_iter=1000))]),
          "Gradient boosting": Pipeline([("p", pre_gb), ("m", HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, categorical_features=[0, 1, 2], random_state=42))])}
res = {"Base rate": {"ROC_AUC": 0.5, "PR_AUC": round(float(te.bad_review.mean()), 3)}}
for k, m in models.items():
    m.fit(tr[gb_cols], tr.bad_review)
    s = m.predict_proba(te[gb_cols])[:, 1]
    res[k] = {"ROC_AUC": round(roc_auc_score(te.bad_review, s), 3), "PR_AUC": round(average_precision_score(te.bad_review, s), 3)}
print(res)
best = max(models, key=lambda k: res[k]["ROC_AUC"])
final = models[best].fit(o[gb_cols], o.bad_review)  # refit on all reviewed orders
joblib.dump(final, "models/review_model.joblib")
cats = sorted(o.cat.unique()); states = sorted(o.customer_state.unique()); pays = sorted(o.pay_type.unique())
# effect of lateness on bad-review rate, straight from the data
late = o.groupby(pd.cut(o.delay_days, [-100, -7, 0, 3, 7, 100], labels=["7+ days early", "0-7 days early", "1-3 days late", "3-7 days late", "7+ days late"]), observed=True).bad_review.agg(["mean", "size"])
print(late)
json.dump({"results": res, "best": best, "n_orders": int(len(o)), "bad_rate": round(float(o.bad_review.mean()), 3), "cats": cats, "states": states, "pays": pays,
           "late_effect": {str(i): [round(float(r["mean"]), 3), int(r["size"])] for i, r in late.iterrows()}, "n_customers": int(len(c)),
           "repeat_share": round(float((c.orders > 1).mean()), 3), "test_n": int(len(te))}, open("models/metrics.json", "w"), indent=1)
ax = late["mean"].mul(100).plot.bar(color="#c0392b", figsize=(7, 3.2)); ax.set_ylabel("Orders with 1-2 star review (%)"); ax.set_xlabel("")
plt.xticks(rotation=20); plt.tight_layout(); plt.savefig("reports/bad_review_by_delay.png", dpi=120); plt.close()
