import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score

st.set_page_config(page_title="Car Price Predictor", layout="centered")
st.title("🚗 Car Selling Price Predictor")
st.markdown("Enter the car details below to predict the **Selling Price**:")




# Load and preprocess data
@st.cache_data
def load_data():
    df = pd.read_csv("car data.csv")
    df = df.drop("Car_Name", axis=1)

    le = LabelEncoder()
    for col in ['Fuel_Type', 'Seller_Type', 'Transmission']:
        df[col] = le.fit_transform(df[col])
    return df

df = load_data()

# Split features and target
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# Split and train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# model = LinearRegression()
model=RandomForestRegressor()
model.fit(X_train, y_train)


# User input
year = st.number_input("Year of Purchase", min_value=1990, max_value=2025, value=2015)
present_price = st.number_input("Present Price (in lakhs)", min_value=0.0, value=5.0, step=0.1)
kms_driven = st.number_input("Kilometers Driven", min_value=0, value=30000, step=100)

fuel_type = st.selectbox("Fuel Type", ['Petrol', 'Diesel', 'CNG'])
seller_type = st.selectbox("Seller Type", ['Dealer', 'Individual'])
transmission = st.selectbox("Transmission", ['Manual', 'Automatic'])
owner = st.selectbox("Owner (0 = First, 1 = Second, etc.)", [0, 1, 2, 3])

# Encoding (manual mapping must match training)
fuel_map = {'Petrol': 2, 'Diesel': 0, 'CNG': 1}
seller_map = {'Dealer': 0, 'Individual': 1}
trans_map = {'Manual': 1, 'Automatic': 0}

if st.button("Predict Selling Price"):
    input_data = np.array([[year,
                            present_price,
                            kms_driven,
                            fuel_map[fuel_type],
                            seller_map[seller_type],
                            trans_map[transmission],
                            owner]])
    
    prediction = model.predict(input_data)
    st.success(f"Estimated Selling Price: ₹ {prediction[0]:.2f} lakhs")

# Optional: Show model accuracy
if st.checkbox("Show model R² score"):
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    st.write(f"Model R² Score: {r2:.4f}")
