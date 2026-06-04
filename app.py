import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


st.layout = "wide"

st.image("header.png")

model = joblib.load("best_model.pkl")

def predict_charges(model, input_data):
    log_pred = model.predict(input_data)      # model predicts log1p(charges)
    final_pred = np.expm1(log_pred)           # reverse log1p
    return final_pred[0]

def plot_actual_vs_predicted(model, X_test, y_test):
    y_pred_log = model.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    y_actual = np.expm1(y_test)

    df_results = pd.DataFrame({
    "Actual": y_actual,
    "Predicted": y_pred
    })

    st.write(df_results)
    

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=y_actual, y=y_pred, alpha=0.6, ax=ax)

    max_val = max(y_actual.max(), y_pred.max())
    ax.plot([0, max_val], [0, max_val], 'r--', label="Perfect Fit")

    ax.set_xlabel("Actual Charges")
    ax.set_ylabel("Predicted Charges")
    ax.set_title("Actual vs Predicted Medical Charges")
    ax.legend()

    st.pyplot(fig)
def plot_residuals(model, X_test, y_test):
    # Reverse log1p
    y_pred = np.expm1(model.predict(X_test))
    y_actual = np.expm1(y_test)

    residuals = y_actual - y_pred

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=y_pred, y=residuals, alpha=0.6, ax=ax)

    ax.axhline(0, color='red', linestyle='--')
    ax.set_xlabel("Predicted Charges")
    ax.set_ylabel("Residuals (Actual - Predicted)")
    ax.set_title("Residuals Plot")

    st.pyplot(fig)

def show_model_metrics(model, X_test, y_test):
    y_pred = np.expm1(model.predict(X_test))
    y_actual = np.expm1(y_test)

    mae = mean_absolute_error(y_actual, y_pred)
    rmse = root_mean_squared_error(y_actual, y_pred)
    r2 = r2_score(y_actual, y_pred)

    st.subheader("📊 Model Performance Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"₹{mae:,.2f}")
    col2.metric("RMSE", f"₹{rmse:,.2f}")
    col3.metric("R² Score", f"{r2:.4f}")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Prediction", "Prediction Visualization"])

if page == "Prediction":

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 18, 100, 30)
        bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
        children = st.selectbox("Number of Children", [0,1,2,3,4,5])

    with col2:
        sex = st.radio("Sex", ["male", "female"],horizontal=True)
        smoker = st.radio("Smoker", ["no", "yes"], horizontal = True)
        region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

    # Encoding
    sex = 1 if sex == "male" else 0
    smoker = 1 if smoker == "yes" else 0
    region_map = {"northeast": 0, "northwest": 1, "southeast": 2, "southwest": 3}
    region = region_map[region]

    input_data = np.array([[age, bmi, children, sex, smoker, region]])

    if st.button("Predict Charges"):
        result = predict_charges(model,input_data)
        st.success(f"Predicted Medical Charges: ₹{result:,.2f}")


elif page == "Prediction Visualization":
    
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})
        df['sex'] = df['sex'].map({'male': 1, 'female': 0})

        df['region'] = df['region'].map({'northeast': 0, 'northwest': 1, 'southeast': 2, 'southwest': 3})
       
        y_test = np.log1p(df["charges"])

        X_test = df.drop(columns=["charges"], errors="ignore")

        st.write("### 📈 Actual vs Predicted")
        plot_actual_vs_predicted(model, X_test,y_test)

    
        st.write("### 📉 Residuals Plot")
        plot_residuals(model, X_test, y_test)

        st.write("### 📊 Model Metrics Dashboard")
        show_model_metrics(model,X_test, y_test)
