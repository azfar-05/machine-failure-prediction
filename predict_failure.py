import pickle
import pandas as pd
from pathlib import Path

# -----------------------------------
# Load files
# -----------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

scaler = pickle.load(open(MODEL_DIR / "scaler.pkl", "rb"))
model = pickle.load(open(MODEL_DIR / "xgboost.pkl", "rb"))
feature_names = pickle.load(open(DATA_DIR / "feature_names.pkl", "rb"))

# Load the median threshold for tool_wear_high (saved during preprocessing)
tool_wear_median = 108.0   # hardcoded from your dataset


# -----------------------------------
# Preprocessing for a single input
# -----------------------------------
def preprocess_input(sample):
    df = pd.DataFrame([sample])

    # Feature engineering
    df["temp_diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["mechanical_load"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"]
    df["tool_wear_high"] = (df["Tool wear [min]"] > tool_wear_median).astype(int)

    # One-hot for Type
    df = pd.get_dummies(df, columns=["Type"], prefix="Type")

    # Ensure the expected dummy columns exist
    for col in ["Type_L", "Type_M"]:
        if col not in df.columns:
            df[col] = 0

    # Align columns
    df = df.reindex(columns=feature_names, fill_value=0)

    # Scale
    df_scaled = scaler.transform(df)
    return df_scaled


# -----------------------------------
# Prediction
# -----------------------------------
def predict_failure(sample):
    X = preprocess_input(sample)
    prob = model.predict_proba(X)[0][1]
    pred = model.predict(X)[0]

    print("\n=== RESULT ===")
    print(f"Failure Probability: {prob:.3f}")
    print(f"Prediction: {'FAILURE' if pred == 1 else 'NO FAILURE'}")
    print("==============\n")


# -----------------------------------
# Example run
# -----------------------------------
if __name__ == "__main__":
    sample_input = {
        "Type": "L",
        "Air temperature [K]": 300,
        "Process temperature [K]": 310,
        "Rotational speed [rpm]": 1400,
        "Torque [Nm]": 40,
        "Tool wear [min]": 150
    }

    predict_failure(sample_input)
