import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -----------------------------------
# Predefined demo samples for presentation
# -----------------------------------
DEMO_SAMPLES = {
    "Safe Machine (Low Risk)": {
        "Type": "L",
        "Air temperature [K]": 295,
        "Process temperature [K]": 305,
        "Rotational speed [rpm]": 1200,
        "Torque [Nm]": 30,
        "Tool wear [min]": 60
    },
    "Failure Likely (High Risk)": {
        "Type": "H",
        "Air temperature [K]": 330,
        "Process temperature [K]": 380,
        "Rotational speed [rpm]": 2800,
        "Torque [Nm]": 85,
        "Tool wear [min]": 250
    },
    "Disagreement Case": {
        "Type": "M",
        "Air temperature [K]": 310,
        "Process temperature [K]": 330,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 45,
        "Tool wear [min]": 110
    },
    "All Models Agree (Very Safe)": {
        "Type": "L",
        "Air temperature [K]": 290,
        "Process temperature [K]": 300,
        "Rotational speed [rpm]": 1000,
        "Torque [Nm]": 20,
        "Tool wear [min]": 40
    },
    "Borderline Case (50-60%)": {
        "Type": "H",
        "Air temperature [K]": 315,
        "Process temperature [K]": 350,
        "Rotational speed [rpm]": 2000,
        "Torque [Nm]": 60,
        "Tool wear [min]": 180
    }
}

# -----------------------------------
# Load required files
# -----------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

scaler = pickle.load(open(MODEL_DIR / "scaler.pkl", "rb"))
feature_names = pickle.load(open(DATA_DIR / "feature_names.pkl", "rb"))

# Load all models
models = {
    "XGBoost": pickle.load(open(MODEL_DIR / "xgboost.pkl", "rb")),
    "Random Forest": pickle.load(open(MODEL_DIR / "random_forest.pkl", "rb")),
    "Gradient Boosting": pickle.load(open(MODEL_DIR / "gradboost.pkl", "rb")),
    "SVM (RBF)": pickle.load(open(MODEL_DIR / "svm_rbf.pkl", "rb")),
    "Logistic Regression": pickle.load(open(MODEL_DIR / "logreg.pkl", "rb")),
    "KNN": pickle.load(open(MODEL_DIR / "knn.pkl", "rb")),
    "Naive Bayes": pickle.load(open(MODEL_DIR / "naive_bayes.pkl", "rb")),
    "Decision Tree": pickle.load(open(MODEL_DIR / "decision_tree.pkl", "rb"))
}

# Load test data for comparisons
X_test = pickle.load(open(DATA_DIR / "X_test.pkl", "rb"))
y_test = pickle.load(open(DATA_DIR / "y_test.pkl", "rb"))

tool_wear_median = 108.0  # from your dataset


# -----------------------------------
# Preprocessing for prediction
# -----------------------------------
def preprocess_input(sample):
    df = pd.DataFrame([sample])
    df["temp_diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["mechanical_load"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"]
    df["tool_wear_high"] = (df["Tool wear [min]"] > tool_wear_median).astype(int)
    df = pd.get_dummies(df, columns=["Type"], prefix="Type")

    for col in ["Type_L", "Type_M"]:
        if col not in df.columns:
            df[col] = 0

    df = df.reindex(columns=feature_names, fill_value=0)
    df_scaled = scaler.transform(df)
    return df_scaled


# -----------------------------------
# Streamlit Page Layout (TABS)
# -----------------------------------
st.set_page_config(page_title="Machine Failure Prediction Dashboard", layout="centered")

st.title("⚙️ Machine Failure Prediction Dashboard")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🔮 Predict", "📊 Compare Models", "📈 ROC Curves", "🧠 Feature Importance", "📊 Confusion Matrix"]
)


# -----------------------------------
# 🔮 TAB 1 — Prediction
# -----------------------------------
with tab1:
    st.header("Predict Machine Failure")

    # -----------------------------------
    # PRESET DEMO BUTTONS
    # -----------------------------------
    st.subheader("Load Demo Input")
    preset_choice = st.selectbox(
        "Choose a predefined example",
        ["(None)"] + list(DEMO_SAMPLES.keys())
    )

    if preset_choice != "(None)":
        sample_loaded = DEMO_SAMPLES[preset_choice]
        st.success(f"Loaded: {preset_choice}")
    else:
        sample_loaded = None

    st.write("---")

    col1, col2 = st.columns(2)

    # If a preset was selected, fill values from it
    def get_value(key, default):
        return sample_loaded[key] if sample_loaded else default

    with col1:
        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"],
            index=["L", "M", "H"].index(get_value("Type", "L"))
        )
        air_temp = st.number_input(
            "Air temperature [K]",
            250, 400,
            get_value("Air temperature [K]", 300)
        )
        process_temp = st.number_input(
            "Process temperature [K]",
            250, 500,
            get_value("Process temperature [K]", 310)
        )

    with col2:
        rpm = st.number_input(
            "Rotational speed [rpm]",
            500, 3000,
            get_value("Rotational speed [rpm]", 1400)
        )
        torque = st.number_input(
            "Torque [Nm]",
            10, 100,
            get_value("Torque [Nm]", 40)
        )
        tool_wear = st.number_input(
            "Tool wear [min]",
            0, 500,
            get_value("Tool wear [min]", 150)
        )

    # -----------------------------------
    # PREDICTION
    # -----------------------------------
    if st.button("Predict Failure"):
        sample = {
            "Type": machine_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear
        }

        X_in = preprocess_input(sample)
        model = models["XGBoost"]
        prob = float(model.predict_proba(X_in)[0][1])
        pred = model.predict(X_in)[0]

        st.subheader("Prediction Result")
        st.progress(prob)
        st.write(f"**Failure Probability:** {prob:.3f}")

        if pred == 1:
            st.error("⚠️ MACHINE FAILURE LIKELY")
        else:
            st.success("✅ No Failure Predicted")

        # --- BEST MODEL RANKING ---
        best_name = None
        best_prob = -1
        probabilities = {}

        for name, m in models.items():
            if hasattr(m, "predict_proba"):
                p = float(m.predict_proba(X_in)[0][1])
            else:
                p = 0.0
            probabilities[name] = p
            if p > best_prob:
                best_prob = p
                best_name = name

        st.write("---")

        st.write("### All Model Probabilities")
        st.dataframe(
            pd.DataFrame({
                "Model": probabilities.keys(),
                "Failure Probability": probabilities.values()
            }).sort_values("Failure Probability", ascending=False)
        )
                # ----------------------------------------
        # ⚠️ Warning about unreliable probability models
        # ----------------------------------------
        st.warning(
            "Note: Some models such as **SVM (RBF)**, **Naive Bayes**, and **Decision Tree** may "
            "produce **poorly calibrated probability scores**, especially on borderline cases. "
            "Tree-based ensemble models like **XGBoost**, **Random Forest**, and "
            "**Gradient Boosting** provide more stable and trustworthy probabilities."
        )


# -----------------------------------
# 📊 TAB 2 — Model Comparison Table
# -----------------------------------
with tab2:
    st.header("Model Performance Comparison")

    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score

    rows = []

    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)[:, 1]
        else:
            probs = model.predict(X_test)

        preds = model.predict(X_test)

        rows.append([
            name,
            accuracy_score(y_test, preds),
            recall_score(y_test, preds),
            f1_score(y_test, preds),
            roc_auc_score(y_test, probs)
        ])

    df_results = pd.DataFrame(rows, columns=["Model", "Accuracy", "Recall", "F1 Score", "ROC-AUC"])
    st.dataframe(df_results.sort_values(by="Recall", ascending=False))


# -----------------------------------
# 📈 TAB 3 — ROC Curves
# -----------------------------------
with tab3:
    st.header("ROC Curves for All Models")
    from sklearn.metrics import RocCurveDisplay

    fig, ax = plt.subplots(figsize=(7, 6))

    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            RocCurveDisplay.from_predictions(y_test, model.predict_proba(X_test)[:, 1],
                                             name=name, ax=ax)
        else:
            continue

    plt.plot([0, 1], [0, 1], "k--")
    plt.title("ROC Curves")
    st.pyplot(fig)


# -----------------------------------
# 🧠 TAB 4 — Feature Importance
# -----------------------------------
with tab4:
    st.header("Feature Importance (Tree-Based Models Only)")

    tree_models = ["XGBoost", "Random Forest", "Gradient Boosting"]

    selected = st.selectbox("Select Model", tree_models)

    model = models[selected]
    importances = model.feature_importances_

    fig, ax = plt.subplots(figsize=(8, 6))
    sorted_idx = importances.argsort()
    ax.barh([feature_names[i] for i in sorted_idx], importances[sorted_idx])
    ax.set_title(f"{selected} Feature Importances")
    st.pyplot(fig)
# -----------------------------------
# 📊 TAB 5 — Confusion Matrix Viewer
# -----------------------------------
with tab5:
    st.header("Confusion Matrix Viewer")

    selected_model = st.selectbox("Select a Model", list(models.keys()))

    model = models[selected_model]
    preds = model.predict(X_test)

    # confusion matrix
    from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, f1_score, roc_auc_score

    cm = confusion_matrix(y_test, preds)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"{selected_model} — Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)

    # metrics
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probs)
    else:
        auc = None

    st.write("### Performance Metrics")
    st.write(f"**Accuracy:** {accuracy_score(y_test, preds):.3f}")
    st.write(f"**Recall:** {recall_score(y_test, preds):.3f}")
    st.write(f"**F1 Score:** {f1_score(y_test, preds):.3f}")
    if auc is not None:
        st.write(f"**ROC-AUC:** {auc:.3f}")
