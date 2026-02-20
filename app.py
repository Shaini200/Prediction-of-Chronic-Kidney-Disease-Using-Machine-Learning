import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="CKD Predictor",
    layout="wide"
)

# --------------------------------------------------
# DATA LOADING, PREPROCESSING & MODEL TRAINING
# --------------------------------------------------
@st.cache_resource
def load_and_train_model():
    try:
        # Load dataset
        df = pd.read_csv("kidney_disease.csv")
    except FileNotFoundError:
        st.error("Dataset file 'Sri Lankan CKD.csv' not found. Please upload the dataset.")
        st.stop()

    # Remove hidden tabs and clean strings
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.replace("\t", "").str.strip()

    # Convert numeric columns
    for col in ["pcv", "wc", "rc"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Detect target column safely
    if "classification" in df.columns:
        target = "classification"
    elif "class" in df.columns:
        target = "class"
    else:
        st.error("Target column not found in dataset!")
        st.stop()

    # Separate features and target before encoding
    X = df.drop([target, "id"], axis=1, errors="ignore")
    y = df[target]

    # Handle missing values in features
    # Fill numeric columns with median
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        X[col] = X[col].fillna(X[col].median())
    
    # Fill categorical columns with mode
    categorical_cols = X.select_dtypes(include="object").columns
    for col in categorical_cols:
        X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else "unknown")

    # Store label encoders for each categorical feature
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le

    # Encode target variable
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model training (Random Forest)
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=10,
        min_samples_split=5
    )
    model.fit(X_train_scaled, y_train)

    # Evaluation
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    return model, scaler, X.columns.tolist(), accuracy, cm, target_encoder, label_encoders


model, scaler, feature_names, accuracy, conf_matrix, target_encoder, label_encoders = load_and_train_model()

# --------------------------------------------------
# STREAMLIT USER INTERFACE
# --------------------------------------------------
st.title("Chronic Kidney Disease (CKD) Prediction System")

st.write(
    "This system uses **Machine Learning (Random Forest)** to predict the risk "
    "of **Chronic Kidney Disease** using patient clinical data."
)

st.markdown("---")

# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------
st.subheader("🧾 Patient Clinical Data")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=1, max_value=100, value=45)
    bp = st.number_input("Blood Pressure (mm/Hg)", min_value=50, max_value=200, value=80)

with col2:
    al = st.slider("Albumin (0–5)", min_value=0, max_value=5, value=0)
    hemo = st.number_input("Hemoglobin (g/dL)", min_value=3.0, max_value=18.0, value=12.0, step=0.1)

with col3:
    pcv = st.number_input("PCV (%)", min_value=10, max_value=60, value=40)
    sc = st.number_input("Serum Creatinine (mg/dL)", min_value=0.1, max_value=15.0, value=1.2, step=0.1)

# Additional inputs for better prediction
st.markdown("#### Additional Clinical Parameters (Optional)")
col4, col5, col6 = st.columns(3)

with col4:
    sg = st.selectbox("Specific Gravity", [1.005, 1.010, 1.015, 1.020, 1.025], index=2)
    su = st.slider("Sugar", min_value=0, max_value=5, value=0)

with col5:
    bgr = st.number_input("Blood Glucose Random (mg/dL)", min_value=50, max_value=500, value=120)
    bu = st.number_input("Blood Urea (mg/dL)", min_value=10, max_value=200, value=40)

with col6:
    sod = st.number_input("Sodium (mEq/L)", min_value=100, max_value=200, value=140)
    pot = st.number_input("Potassium (mEq/L)", min_value=2.0, max_value=8.0, value=4.5, step=0.1)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------
if st.button("🔍 Run Diagnostic Analysis"):

    # Prepare input row with zeros
    input_data = pd.DataFrame(
        [np.zeros(len(feature_names))],
        columns=feature_names
    )

    # Map of input values
    input_values = {
        "age": age,
        "bp": bp,
        "al": al,
        "hemo": hemo,
        "pcv": pcv,
        "sc": sc,
        "sg": sg,
        "su": su,
        "bgr": bgr,
        "bu": bu,
        "sod": sod,
        "pot": pot
    }

    # Assign known inputs to the dataframe
    for col, val in input_values.items():
        if col in input_data.columns:
            input_data[col] = val

    # Scale input
    scaled_input = scaler.transform(input_data)

    # Predict
    prediction = model.predict(scaled_input)
    prediction_proba = model.predict_proba(scaled_input)

    st.markdown("---")
    st.subheader("🔬 Diagnosis Results")

    # Get the predicted class label
    predicted_label = target_encoder.inverse_transform(prediction)[0]

    # Display result with confidence
    confidence = np.max(prediction_proba) * 100

    if predicted_label in ['ckd', 'CKD', '1', 1]:
        st.error(f"🚨 **High Risk of Chronic Kidney Disease**")
        st.warning(f"Confidence: {confidence:.2f}%")
        
    else:
        st.success(f"✅ **Low Risk of Chronic Kidney Disease**")
        st.info(f"Confidence: {confidence:.2f}%")
        st.balloons()

    # Show probability distribution
    st.markdown("#### Prediction Probabilities")
    prob_df = pd.DataFrame({
        'Class': target_encoder.inverse_transform([0, 1]),
        'Probability': prediction_proba[0]
    })
    st.bar_chart(prob_df.set_index('Class'))

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------
st.markdown("---")
#st.subheader("📊 Model Performance Metrics")

col_perf1, col_perf2 = st.columns(2)

with col_perf1:
    #st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
    
    # Calculate additional metrics
    tn, fp, fn, tp = conf_matrix.ravel() if conf_matrix.size == 4 else (0, 0, 0, 0)
    
    if (tp + fn) > 0:
        sensitivity = tp / (tp + fn)
        #st.metric("Sensitivity (Recall)", f"{sensitivity * 100:.2f}%")
    
    if (tn + fp) > 0:
        specificity = tn / (tn + fp)
        #st.metric("Specificity", f"{specificity * 100:.2f}%")

with col_perf2:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        cbar_kws={'label': 'Count'}
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    
    
 

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
