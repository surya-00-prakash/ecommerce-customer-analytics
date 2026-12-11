"""E-commerce Customer Analytics app.
USE: (1) see which customer groups bring the most revenue and look up one customer,
     (2) check how likely an order is to be returned, so the team can act early.
Run: streamlit run app.py"""
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="E-commerce Customer Analytics | Surya Prakash", page_icon="🛒")
st.title("🛒 E-commerce Customer Analytics")
st.caption("Customer segments (RFM + KMeans) and order return risk. Trained on simulated orders.")

def run(script):
    """Run a script from src/ (creates the data or retrains the model when files are missing)."""
    subprocess.run([sys.executable, str(ROOT / "src" / script)], check=True, cwd=ROOT)

@st.cache_resource   # load once, not on every click
def load_all():
    if not (ROOT / "data" / "orders.csv").exists(): run("generate_data.py")
    try:                                   # models saved by another scikit-learn version fail to load: retrain here
        R = joblib.load(ROOT / "models" / "return_model.joblib")
    except Exception:
        run("train_return_model.py"); R = joblib.load(ROOT / "models" / "return_model.joblib")
    if not (ROOT / "data" / "customer_segments.csv").exists(): run("rfm_segmentation.py")
    return R, pd.read_csv(ROOT / "data" / "customer_segments.csv"), pd.read_csv(ROOT / "reports" / "segment_summary.csv")

R, seg, summary = load_all()

tab1, tab2 = st.tabs(["Customer segments", "Return risk for an order"])

# Tab 1 USE: marketing and retention. Champions = protect them; At risk / Lost = send win-back offers.
with tab1:
    st.subheader("Segment summary")
    st.dataframe(summary, hide_index=True)
    st.bar_chart(summary.set_index("segment")["share_of_revenue_%"])
    # Look up one customer to see their group and their last order, number of orders, spend and return rate.
    cid = st.text_input("Look up a customer ID (e.g. C00001)").strip().upper()
    if cid:
        row = seg[seg.customer_id == cid]
        if row.empty: st.warning("Customer not found (customers with no orders have no segment).")
        else:
            r = row.iloc[0]
            st.success(f"{cid}: **{r.segment}**")
            st.write(f"Last order {int(r.recency_days)} days ago, {int(r.frequency)} orders, spend ₹{r.monetary:,.0f}, return rate {r.return_rate:.0%}")

# Tab 2 USE: operations. Enter an order's details to get a return probability; high-risk orders
# (for example COD fashion orders delivered late) can get a confirmation call or a quality check.
with tab2:
    c1, c2 = st.columns(2)
    cat = c1.selectbox("Category", ["Fashion", "Electronics", "Home & Kitchen", "Beauty", "Grocery", "Books", "Footwear"])
    pay = c2.selectbox("Payment", ["COD", "UPI", "Card"])
    tier = c1.selectbox("City tier", ["Tier 1", "Tier 2", "Tier 3"])
    mrp = c2.number_input("MRP (₹)", 50, 100000, 1500, 50)
    disc = c1.slider("Discount %", 0, 70, 25)
    promised = c2.slider("Promised delivery (days)", 1, 10, 4)
    actual = c1.slider("Actual delivery (days)", 1, 14, 5)
    if actual - promised > 5:
        st.warning("Orders in the training data were at most about 5 days late, so this prediction is a rough guess.")
    if st.button("Predict return risk", type="primary"):
        row = pd.DataFrame([{"category": cat, "payment": pay, "city_tier": tier, "mrp": mrp, "discount_pct": disc,
                             "promised_days": promised, "delivery_days": actual,
                             "late_days": max(actual - promised, 0)}])[R["features"]]
        p = float(R["model"].predict_proba(row)[0, 1])
        # Risk bands: 35% and above is High, 20% to 35% is Medium (the average return rate is about 15%).
        level = "High" if p >= 0.35 else "Medium" if p >= 0.2 else "Low"
        st.success(f"Return probability: **{p:.0%}** ({level} risk)")
        st.caption(f"Average return rate is {R['metrics']['baseline_return_rate']:.0%}. Model: {R['name']}, ROC-AUC {R['metrics'][R['name']]['ROC_AUC']}.")
        if level != "Low": st.info("Ideas: confirm COD orders by call, check size and fit for fashion, avoid late deliveries.")
