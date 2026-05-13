from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import os

app = Flask(__name__)

from flask_cors import CORS
CORS(app)

from flask import send_from_directory

@app.route("/")
def home():
    return send_from_directory("static", "index.html")

# ===== TRAIN MODEL ON START =====
df = pd.read_csv("data/retail_sales_dataset.csv")

df["Date"] = pd.to_datetime(df["Date"])
df["month"] = df["Date"].dt.month
df["day"] = df["Date"].dt.day

# Keep original category for logic
df_original = df.copy()

# Apply encoding
df = pd.get_dummies(df, columns=["Product Category"], drop_first=True)

X = df.drop(columns=["Quantity", "Total Amount", "Date", "Customer ID", "Gender"])

# ===== NON-LINEAR DEMAND LOGIC (FIX) =====

price = df["Price per Unit"]

# Default (for dropped category)
df["adjusted_quantity"] = df["Quantity"] * np.exp(-0.02 * price)

# Electronics → very price sensitive
if "Product Category_Electronics" in df.columns:
    df.loc[df["Product Category_Electronics"] == 1, "adjusted_quantity"] = (
        df["Quantity"] * np.exp(-0.03 * price)
    )

# Clothing → less sensitive
if "Product Category_Clothing" in df.columns:
    df.loc[df["Product Category_Clothing"] == 1, "adjusted_quantity"] = (
        df["Quantity"] * np.exp(-0.015 * price)
    )

# Beauty → medium sensitivity
if "Product Category_Beauty" in df.columns:
    df.loc[df["Product Category_Beauty"] == 1, "adjusted_quantity"] = (
        df["Quantity"] * np.exp(-0.02 * price)
    )

# Add randomness
df["adjusted_quantity"] += np.random.normal(0, 2, size=len(df))

# Avoid negative values
df["adjusted_quantity"] = df["adjusted_quantity"].clip(lower=0)

y = df["adjusted_quantity"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Save column structure
columns = X.columns


# ===== API ROUTE =====
@app.route("/predict-price", methods=["POST"])
def predict_price():
    data = request.json

    # Create input row
    sample = pd.DataFrame(columns=columns)
    sample.loc[0] = 0
    
    # Fill user inputs
    sample["month"] = data["month"]
    sample["day"] = data["day"]
    
    # Set category properly
    for col in columns:
        if col.startswith("Product Category_"):
            sample[col] = 0
    
    category_col = f"Product Category_{data['category']}"
    if category_col in sample.columns:
        sample[category_col] = 1

    best_price = 0
    max_revenue = 0

    for price in range(10, 500, 10):
        sample["Price per Unit"] = price

        predicted_demand = model.predict(sample)[0]
        predicted_demand = max(predicted_demand, 0)

        revenue = price * predicted_demand

        if revenue > max_revenue:
            max_revenue = revenue
            best_price = price

    return jsonify({
        "best_price": int(best_price),
        "max_revenue": float(max_revenue)
    })


# ===== RUN SERVER =====
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))  # Render uses PORT env variable
    app.run(host="0.0.0.0", port=port)