import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================================
# 1. LOAD DATASET
# ==========================================================

data_path = "data/digital_sales_dataset.csv"

df = pd.read_csv(data_path)

print("\nDataset loaded successfully!")
print("Shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

# ==========================================================
# 2. BASIC DATA CHECK
# ==========================================================

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset information:")
df.info()

# Remove duplicate rows
df = df.drop_duplicates()

print("\nShape after removing duplicates:", df.shape)

# Fill missing previous vehicle values
df["previous_vehicle"] = df["previous_vehicle"].fillna("None")

# ==========================================================
# 3. CREATE MODELS FOLDER
# ==========================================================

os.makedirs("models", exist_ok=True)

# ==========================================================
# 4. FEATURES
# ==========================================================

features = [
    "customer_age",
    "location",
    "budget",
    "vehicle_model",
    "fuel_type",
    "previous_vehicle",
    "loan_required",
    "usage_type",
    "monthly_income",
    "lead_source",
    "month"
]

categorical_features = [
    "location",
    "vehicle_model",
    "fuel_type",
    "previous_vehicle",
    "loan_required",
    "usage_type",
    "lead_source"
]

numeric_features = [
    "customer_age",
    "budget",
    "monthly_income",
    "month"
]

# ==========================================================
# 5. PREPROCESSING
# ==========================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            "passthrough",
            numeric_features
        )
    ]
)

# ==========================================================
# MODEL 1: SALES PREDICTION
# ==========================================================

print("\n" + "=" * 60)
print("SALES PREDICTION MODEL")
print("=" * 60)

X_sales = df[features]
y_sales = df["sales_units"]

X_train, X_test, y_train, y_test = train_test_split(
    X_sales,
    y_sales,
    test_size=0.20,
    random_state=42
)

sales_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42
            )
        )
    ]
)

print("\nTraining Sales Prediction Model...")

sales_model.fit(X_train, y_train)

y_pred_sales = sales_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred_sales)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_sales))
r2 = r2_score(y_test, y_pred_sales)

print("\nSales Model Results:")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 3))

joblib.dump(
    sales_model,
    "models/sales_prediction_model.pkl"
)

print("\nSales model saved successfully!")

# ==========================================================
# MODEL 2: LEAD CONVERSION PREDICTION
# ==========================================================

print("\n" + "=" * 60)
print("LEAD CONVERSION MODEL")
print("=" * 60)

X_lead = df[features]
y_lead = df["lead_converted"]

X_train, X_test, y_train, y_test = train_test_split(
    X_lead,
    y_lead,
    test_size=0.20,
    random_state=42,
    stratify=y_lead
)

lead_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced"
            )
        )
    ]
)

print("\nTraining Lead Conversion Model...")

lead_model.fit(X_train, y_train)

y_pred_lead = lead_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred_lead)

print("\nLead Conversion Model Results:")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred_lead,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_lead))

joblib.dump(
    lead_model,
    "models/lead_conversion_model.pkl"
)

print("\nLead conversion model saved successfully!")

# ==========================================================
# FINAL MESSAGE
# ==========================================================

print("\n" + "=" * 60)
print("ALL MODELS TRAINED SUCCESSFULLY!")
print("=" * 60)

print("\nCreated files:")
print("1. models/sales_prediction_model.pkl")
print("2. models/lead_conversion_model.pkl")

print("\nNext step:")
print("Connect these models to our Flask website.")