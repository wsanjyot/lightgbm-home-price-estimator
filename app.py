import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Predictor")

@st.cache_resource
def load_artifact():
    return joblib.load("models/house_model.joblib")

art = load_artifact()
model, categories, columns = art["model"], art["categories"], art["columns"]

labels = {
    "carpet_sqft": "Carpet area (sqft)", "super_sqft": "Super area (sqft)",
    "bhk": "BHK", "Bathroom": "Bathrooms", "Balcony": "Balconies",
    "floor_no": "Floor number (0 = ground)", "total_floors": "Total floors",
    "parking_count": "Parking spaces",
}

st.title("House Price Predictor")
st.caption("Leave a field empty if you don't know it.")

values = {}
for col in columns:
    if col in categories:
        options = list(categories[col])
        default = options.index("Unknown") if "Unknown" in options else 0
        values[col] = st.selectbox(col.replace("_", " ").capitalize(), options, index=default)
    else:
        lowest = -2.0 if col == "floor_no" else 0.0
        values[col] = st.number_input(labels.get(col, col), min_value=lowest, value=None, step=1.0)

if st.button("Predict price"):
    floor, total = values.get("floor_no"), values.get("total_floors")
    if not values.get("carpet_sqft") and not values.get("super_sqft"):
        st.error("Enter the carpet area or super area.")
    elif floor is not None and total is not None and floor > total:
        st.error("Floor number can't be higher than total floors.")
    else:
        row = pd.DataFrame([values], columns=columns)
        for col in columns:
            if col in categories:
                row[col] = pd.Categorical(row[col], categories=categories[col])
            else:
                row[col] = pd.to_numeric(row[col]).astype(float)
        price = np.expm1(model.predict(row))[0]
        st.success(f"Estimated price: ₹{price / 1e5:,.1f} lakh")
        st.caption("This is an estimate from listing data, not a valuation.")