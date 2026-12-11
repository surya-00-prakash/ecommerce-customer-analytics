"""Customer segmentation: RFM features + KMeans. Run: python src/rfm_segmentation.py
USE: groups customers by Recency (days since last order), Frequency (number of orders) and Monetary (net spend)
so marketing can treat each group differently."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
for _d in ("data", "models", "reports"): (ROOT / _d).mkdir(exist_ok=True)
orders = pd.read_csv(ROOT / "data" / "orders.csv", parse_dates=["order_date"])
# Customer value = money from orders that were kept: returned orders are refunded, so they are not revenue.
orders["net_value"] = orders.order_value.where(orders.returned == 0, 0)
today = orders.order_date.max() + pd.Timedelta(days=1)
rfm = orders.groupby("customer_id").agg(
    recency_days=("order_date", lambda s: (today - s.max()).days),
    frequency=("order_id", "count"), monetary=("net_value", "sum"),
    return_rate=("returned", "mean")).reset_index()

# Prepare the 3 numbers: cap extreme values at the 99th percentile, take square roots to tame skew, then put on one scale.
X = StandardScaler().fit_transform(rfm[["recency_days", "frequency", "monetary"]].apply(lambda c: c.clip(upper=c.quantile(.99))).pipe(lambda d: d.assign(monetary=d.monetary.pow(.5), frequency=d.frequency.pow(.5))))
# Silhouette score for k = 2..7 (higher = clearer groups). k = 4 is used because 4 groups are easy to act on.
scores = {k: silhouette_score(X, KMeans(k, n_init=10, random_state=0).fit_predict(X)) for k in range(2, 8)}
k = 4
km = KMeans(k, n_init=10, random_state=0).fit(X)
rfm["cluster"] = km.labels_
prof = rfm.groupby("cluster")[["recency_days", "frequency", "monetary"]].mean()

# name each cluster from its behaviour (rules, not guesses)
champ = prof.monetary.idxmax()
lost = prof.drop(champ).recency_days.idxmax()
rest = prof.drop([champ, lost]).frequency.sort_values()
names = {champ: "Champions (high value)", lost: "Lost / inactive",
         rest.index[0]: "At risk (few orders)", rest.index[-1]: "Regular / growing"}
rfm["segment"] = rfm.cluster.map(names)
rfm.to_csv(ROOT / "data" / "customer_segments.csv", index=False)
summary = rfm.groupby("segment").agg(customers=("customer_id", "count"), avg_recency_days=("recency_days", "mean"),
                                     avg_orders=("frequency", "mean"), avg_spend=("monetary", "mean"),
                                     return_rate=("return_rate", "mean")).round(2)
summary["share_of_revenue_%"] = (rfm.groupby("segment").monetary.sum() / rfm.monetary.sum() * 100).round(1)
summary.to_csv(ROOT / "reports" / "segment_summary.csv"); print(summary.to_string()); print("silhouette:", {k: round(v, 2) for k, v in scores.items()})
joblib.dump({"names": names, "kmeans": km}, ROOT / "models" / "segments.joblib")
ax = summary["share_of_revenue_%"].sort_values().plot.barh(title="Share of revenue by customer segment (%)")
plt.tight_layout(); plt.savefig(ROOT / "reports" / "revenue_by_segment.png", dpi=120)
