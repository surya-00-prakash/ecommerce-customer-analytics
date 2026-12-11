"""Simulated Indian e-commerce orders (SIMULATED, no real customer data).
Run from the project folder: python src/generate_data.py"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# Each category has a typical price and a typical return rate (fashion and footwear return the most).
CATS = {  # category: (mean price INR, base return rate)
    "Fashion": (1100, 0.22), "Electronics": (9500, 0.08), "Home & Kitchen": (1400, 0.07),
    "Beauty": (600, 0.05), "Grocery": (450, 0.02), "Books": (350, 0.02), "Footwear": (1600, 0.18)}

def generate(n_customers=5000, seed=42):
    rng = np.random.default_rng(seed)
    cust = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n_customers)],
        "city_tier": rng.choice(["Tier 1", "Tier 2", "Tier 3"], n_customers, p=[.35, .40, .25]),
        "activity": rng.gamma(1.4, 1.0, n_customers),                       # how often they shop
        "price_sensitivity": rng.beta(2, 3, n_customers)})                  # likes discounts
    start = pd.Timestamp("2024-12-01")
    rows = []
    for c in cust.itertuples():
        n_orders = max(int(rng.poisson(c.activity * 4.5)), 0)
        if n_orders == 0: continue
        churn_day = rng.integers(60, 730)                                   # some stop buying
        days = np.sort(rng.integers(0, 730, n_orders))
        days = days[days <= churn_day] if rng.random() < 0.45 else days
        for d in days:
            cat = rng.choice(list(CATS), p=[.24, .12, .14, .14, .20, .06, .10])
            price, base = CATS[cat]
            mrp = float(np.round(price * rng.lognormal(0, 0.45), 0))
            disc = float(np.clip(rng.normal(0.18 + 0.25 * c.price_sensitivity, 0.10), 0, 0.7))
            pay = rng.choice(["COD", "UPI", "Card"], p=[.38 if c.city_tier != "Tier 1" else .2, .42, .20 if c.city_tier != "Tier 1" else .38])
            promised = int(rng.choice([2, 3, 4, 5, 7], p=[.15, .30, .25, .20, .10]))
            delay = int(rng.choice([-1, 0, 1, 2, 3], p=[.12, .58, .15, .10, .05])) + int(c.city_tier == "Tier 3" and rng.random() < 0.3)
            actual = int(max(1, promised + delay))
            late = max(actual - promised, 0)
            # Return chance rises with COD payment, late delivery, very high discounts and Tier 3 cities.
            p = base * (1.5 if pay == "COD" else 1.0) * (1 + 0.25 * late) * (1 + 1.2 * max(disc - 0.35, 0))
            p *= 1.25 if c.city_tier == "Tier 3" else 1.0
            rows.append(dict(order_id=None, customer_id=c.customer_id, order_date=start + pd.Timedelta(days=int(d)),
                             category=cat, mrp=mrp, discount_pct=round(disc * 100, 1), order_value=round(mrp * (1 - disc), 0),
                             payment=pay, city_tier=c.city_tier, promised_days=promised, delivery_days=actual,
                             returned=int(rng.random() < min(p, 0.85))))
    df = pd.DataFrame(rows).sort_values("order_date").reset_index(drop=True)
    df["order_id"] = [f"O{i:06d}" for i in range(len(df))]
    return df

if __name__ == "__main__":
    (ROOT / "data").mkdir(exist_ok=True)               # the folder is not stored in git when empty
    df = generate(); df.to_csv(ROOT / "data" / "orders.csv", index=False)
    print(df.shape, "return rate:", round(df.returned.mean(), 3), "customers:", df.customer_id.nunique())
