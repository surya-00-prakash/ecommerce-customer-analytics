import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="E-commerce Customer Analytics | Surya Prakash", page_icon="🛒")
st.title("🛒 E-commerce Customer Analytics")
st.caption("Real data: about 96,000 delivered orders from Olist, a Brazilian online marketplace (2016-2018). Customer segments and a bad-review risk model.")


@st.cache_resource
def load():
    return joblib.load("models/review_model.joblib"), json.load(open("models/metrics.json")), pd.read_csv("reports/segment_summary.csv")


model, M, seg = load()
t1, t2 = st.tabs(["Customer segments", "Bad-review risk for an order"])

with t1:
    st.write(f"{M['n_customers']:,} customers, only {M['repeat_share']:.1%} ever ordered twice, so most revenue comes from one-time buyers.")
    st.dataframe(seg, hide_index=True)
    st.image("reports/revenue_by_segment.png")
    st.info("Action ideas: win back the lapsed one-time buyers with an offer, and fix the experience of the unhappy ones (average review 1.9) before spending on ads.")

with t2:
    st.write("How likely is an order to get a 1-2 star review? Change the delivery delay to see the effect of being late.")
    a, b = st.columns(2)
    delay = a.slider("Delivery vs promised date (days, + = late)", -20, 20, 0)
    promised = b.slider("Promised delivery time (days)", 3, 60, 24)
    price = a.number_input("Product price (R$)", 5.0, 3000.0, 100.0)
    freight = b.number_input("Freight cost (R$)", 0.0, 400.0, 20.0)
    n_items = a.selectbox("Items in order", [1, 2, 3, 4, 5], index=0)
    inst = b.selectbox("Payment instalments", [1, 2, 3, 4, 6, 8, 10], index=0)
    cat = a.selectbox("Product category", M["cats"], index=M["cats"].index("bed_bath_table") if "bed_bath_table" in M["cats"] else 0)
    pay = b.selectbox("Payment type", M["pays"], index=M["pays"].index("credit_card") if "credit_card" in M["pays"] else 0)
    state = a.selectbox("Customer state", M["states"], index=M["states"].index("SP") if "SP" in M["states"] else 0)
    x = pd.DataFrame([{"cat": cat, "pay_type": pay, "customer_state": state, "price": price, "freight": freight,
                       "freight_share": freight / max(price + freight, 1), "n_items": n_items, "installments": inst,
                       "promised_days": promised, "delay_days": delay}])
    p = float(model.predict_proba(x)[0, 1])
    st.subheader(f"Chance of a 1-2 star review: {p:.0%}")
    st.caption(f"Average across all orders: {M['bad_rate']:.0%}. In the data, orders 7+ days late got a bad review {M['late_effect']['7+ days late'][0]:.0%} of the time.")
    st.image("reports/bad_review_by_delay.png")
