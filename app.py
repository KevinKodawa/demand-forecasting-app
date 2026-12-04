"""
Streamlit deployment app for the Demand Forecasting model.
Run with: streamlit run app.py
Expects XGBoost_demand_model.pickle, label_encoders.pickle,
and feature_columns.pickle in the models/ folder (produced by train_model.py).
"""

import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

st.set_page_config(page_title="Demand Forecasting Dashboard", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'models'


@st.cache_resource
def load_artifacts():
    model_path = MODEL_DIR / 'XGBoost_demand_model.pickle'
    encoders_path = MODEL_DIR / 'label_encoders.pickle'
    features_path = MODEL_DIR / 'feature_columns.pickle'

    if not model_path.exists():
        st.error(
            "Model file not found. Run `python train_model.py` from the "
            "project root first to generate the files in models/."
        )
        st.stop()

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(encoders_path, 'rb') as f:
        encoders = pickle.load(f)
    with open(features_path, 'rb') as f:
        feature_order = pickle.load(f)
    return model, encoders, feature_order


model, encoders, feature_order = load_artifacts()

st.title("Product Demand Forecasting Dashboard")
st.caption("XGBoost model trained on historical demand data")

st.header("Input Operational Parameters")

col1, col2 = st.columns(2)
with col1:
    price = st.number_input("Price", min_value=0.0, value=65.0, step=1.0)
    discount = st.number_input("Discount %", min_value=0, max_value=100, value=10)
    inventory = st.number_input("Inventory Level", min_value=0, value=300)
    comp_price = st.number_input("Competitor Pricing", min_value=0.0, value=65.0, step=1.0)
    month = st.slider("Month", 1, 12, 6)
    weekday = st.selectbox(
        "Day of Week",
        options=list(range(7)),
        format_func=lambda i: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i],
    )

with col2:
    category = st.selectbox("Category", encoders['Category'].classes_.tolist())
    region = st.selectbox("Region", encoders['Region'].classes_.tolist())
    weather = st.selectbox("Weather Condition", encoders['Weather Condition'].classes_.tolist())
    seasonality = st.selectbox("Seasonality", encoders['Seasonality'].classes_.tolist())
    promotion = st.selectbox("Promotion Active", [0, 1])
    epidemic = st.selectbox("Epidemic Status", [0, 1])

if st.button("Predict Demand", type="primary"):
    discounted_price = price * (1 - discount / 100)
    price_gap = price - comp_price

    input_df = pd.DataFrame([{
        'Inventory Level': inventory,
        'Price': price,
        'Discount': discount,
        'Discounted Price': discounted_price,
        'Competitor Pricing': comp_price,
        'Price Gap vs Competitor': price_gap,
        'Promotion': promotion,
        'Epidemic': epidemic,
        'Month': month,
        'Weekday': weekday,
        'Category': category,
        'Region': region,
        'Weather Condition': weather,
        'Seasonality': seasonality,
    }])

    # Encode categoricals with the same encoders used in training
    for col, encoder in encoders.items():
        input_df[col] = encoder.transform(input_df[col])

    # Ensure column order matches training exactly
    input_df = input_df[feature_order]

    prediction = model.predict(input_df)[0]
    st.success(f"Predicted Demand: **{int(round(prediction))} units**")
