# fast_food_health_risk_single_item.py
import streamlit as st
import pandas as pd
import pickle

# ----------------------
# Load model, scaler, and training columns
# ----------------------
model = pickle.load(open("model.pkl", "rb"))       # trained classifier
scaler = pickle.load(open("scaler.pkl", "rb"))     # StandardScaler
columns = pickle.load(open("columns.pkl", "rb"))   # list of training columns

# Mapping numeric labels to health risk
label_map = {
    5: "Healthy",
    4: "Moderate",
    3: "Unhealthy"
}

# ----------------------
# Streamlit App
# ----------------------
st.set_page_config(page_title="🍔 Fast Food Health Risk Predictor")
st.title("🍔 Fast Food Health Risk Predictor")
st.write("Enter the details of your fast food item to predict its health risk.")

# ----------------------
# User Inputs
# ----------------------
item_name = st.text_input("Item Name", "")
calories = st.number_input("Calories", min_value=0, max_value=2000, value=0)
total_fat = st.number_input("Total Fat (g)", min_value=0, max_value=100, value=0)
sugar = st.number_input("Sugar (g)", min_value=0, max_value=100, value=0)
sodium = st.number_input("Sodium (mg)", min_value=0, max_value=3000, value=0)
cholesterol = st.number_input("Cholesterol (mg)", min_value=0, max_value=500, value=0)
protein = st.number_input("Protein (g)", min_value=0, max_value=100, value=0)

# ----------------------
# Predict Button
# ----------------------
if st.button("Predict Health Risk"):
    # Create input dataframe
    user_input = {
        "item": item_name,
        "calories": calories,
        "total_fat": total_fat,
        "sugar": sugar,
        "sodium": sodium,
        "cholesterol": cholesterol,
        "protein": protein
    }

    input_df = pd.DataFrame([user_input])

    # One-hot encode item
    input_df = pd.get_dummies(input_df)

    # Align with training columns
    input_df = input_df.reindex(columns=columns, fill_value=0)

    # Scale numeric features
    input_scaled = scaler.transform(input_df)

    # Predict numeric label
    prediction_numeric = model.predict(input_scaled)[0]

    # Map to health risk
    health_risk = label_map.get(prediction_numeric, "Unknown")

    # Show result
    st.success(f"✅ Predicted Health Risk: {health_risk}")
