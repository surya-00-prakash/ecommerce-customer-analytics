# 🛒 E-commerce Customer Analytics

**▶ [Try the live app](https://surya-ecommerce-analytics.streamlit.app)**

Customer segmentation (RFM + KMeans) and order return-risk prediction, with a Streamlit app.
Python, pandas, scikit-learn, Streamlit.

> **Data is simulated** (`src/generate_data.py`, about 25,000 Indian e-commerce orders, 4,200 customers). It shows the method; replace `data/orders.csv` with real orders (same columns) to get real results.

## What it does
1. **Customer segments:** Recency, Frequency, Monetary (+ return rate) per customer, clustered with KMeans into 4 segments (Champions, Regular / growing, At risk, Lost). Champions are about 14% of customers but about 44% of net revenue (returned orders are not counted).
2. **Return risk:** predicts whether an order will be returned from category, payment mode (COD/UPI/Card), city tier, price, discount and delivery delay. Test = latest 20% of orders (time-ordered split).

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| **Logistic Regression** | **0.769** | 0.357 |
| Gradient Boosting | 0.766 | 0.352 |

Baseline return rate is 15%, so the model ranks risky orders well above chance (AUC 0.5). The simple model matches the complex one on this data.

## Insights (from the simulated data)
- Return rate: COD 20% vs 12-13% for UPI/card; late deliveries 19% vs 13% on time; Tier 3 cities 19% vs 13-14%; fashion 32% and footwear 28% lead the categories.
- The model uses the delivery outcome (days late), so it is a **post-delivery return-risk score**, not a checkout-time score.
- Segment k=4 was chosen for business use; k=2 has a higher silhouette score (0.42 vs 0.34), so segment boundaries are soft.

## Run it
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/rfm_segmentation.py
python src/train_return_model.py
streamlit run app.py
```
In **VS Code**: File > Open Folder, then **Ctrl+Shift+B** runs every step and starts the app.

## Structure
```
app.py                       Streamlit app (segments + return risk)
src/generate_data.py         simulated orders
src/rfm_segmentation.py      RFM + KMeans, saves data/customer_segments.csv
src/train_return_model.py    return-risk model, saves models/return_model.joblib
reports/                     segment summary and chart
```
