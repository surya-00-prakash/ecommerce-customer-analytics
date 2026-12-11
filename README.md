# 🛒 E-commerce Customer Analytics (real Olist data)

**▶ [Try the live app](https://surya-ecommerce-analytics.streamlit.app)** · by Surya Prakash

Customer segmentation (RFM + KMeans) and a bad-review risk model on **real marketplace data**: about 96,000 delivered orders from Olist, a Brazilian online marketplace (2016-2018, anonymised, CC BY-NC-SA 4.0). Python, pandas, scikit-learn, Streamlit. The raw CSVs are not stored here (see `data/raw/README.md`).

## What I found
- Only **3%** of 93,349 customers ever ordered twice. Revenue comes mostly from one-time buyers, so repeat behaviour is the growth problem, not segmentation by spend.
- Segments (KMeans on recency, spend, repeat flag and average review): lapsed one-time buyers (56% of revenue), unhappy one-time buyers (21%, average review 1.9), recent one-time buyers (18%) and repeat customers (6%). See `reports/segment_summary.csv`.
- **Lateness is the clearest driver of bad reviews:** about 9-10% of on-time orders get a 1-2 star review, 20% of orders 1-3 days late, 62% of those 3-7 days late and 79% of those 7+ days late.

## Bad-review risk model
Predicts whether an order gets a 1-2 star review, using price, freight, items, instalments, category, payment type, state, promised days and delivery delay. Trained on orders before May 2018, tested on later orders (25,352), so it is judged on the future:

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Base rate | 0.50 | 0.102 |
| Logistic regression | 0.677 | 0.252 |
| **Gradient boosting** | **0.691** | **0.313** |

## Limits
- The model uses the delivery delay, which is only known at delivery, so it is a "what-if" and early-warning tool for late orders, not a prediction at checkout.
- Reviews are self-selected and many orders have none (only reviewed orders are modelled).
- Olist data is Brazil 2016-2018. Results show association, not cause.

## Run it
```bash
pip install -r requirements.txt
# download the Olist CSVs into data/raw/ (see data/raw/README.md)
python src/build.py       # segments, model, charts
streamlit run app.py
```
