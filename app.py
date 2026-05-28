import streamlit as st
import pandas as pd
import joblib
import os

from src.data_preprocessing import preprocess_data
from src.evaluation import evaluate_model
from src.prediction import make_prediction
from src.visualization import (
    plot_tenure_distribution,
    plot_monthly_charges_distribution,
    plot_churn_distribution,
    plot_contract_distribution,
    plot_heatmap,
    plot_predictions_vs_actual,
    plot_residuals
)

# PAGE CONFIG
st.set_page_config(
    page_title='Customer Tenure Stacking Regressor',
    layout='wide'
)

st.title('📈 Customer Tenure Stacking Regressor Dashboard')
st.markdown("---")

# SMART PATH RESOLUTION
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'model.pkl')

target_data_path = None
if os.path.exists(DATA_DIR):
    for file in os.listdir(DATA_DIR):
        if 'churn' in file.lower() and file.endswith('.csv'):
            target_data_path = os.path.join(DATA_DIR, file)
            break

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not target_data_path or not os.path.exists(MODEL_PATH):
    st.error("⚠️ Setup Incomplete! Missing required assets.")
    st.info("Please make sure you drop the dataset into the folder and run `python -m src.model_training` first.")
    st.stop()
else:
    df = load_data(target_data_path)
    model = load_model(MODEL_PATH)

# SIDEBAR NAVIGATION CONTROLS
st.sidebar.header('🎯 Pipeline Navigation')
page = st.sidebar.radio(
    'Go To:',
    ['Dataset Summary', 'Exploratory Data Analysis', 'Model Performance Evaluation', 'Predictive Account Lifespan']
)

# 1. DATASET SUMMARY PAGE
if page == 'Dataset Summary':
    st.header('🗃️ Dataset Overview')
    st.dataframe(df, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader('Dataset Dimensions')
        st.info(f"Records: **{df.shape[0]}** | Features: **{df.shape[1]}**")
    with col2:
        st.subheader('Missing Value Check')
        st.write(df.isnull().sum())

    st.subheader('Statistical Profiles')
    st.dataframe(df.describe(), use_container_width=True)

# 2. EXPLORATORY DATA ANALYSIS
elif page == 'Exploratory Data Analysis':
    st.header('📊 Interactive Regression EDA')
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_tenure_distribution(df), use_container_width=True)
        st.plotly_chart(plot_churn_distribution(df), use_container_width=True)
    with col2:
        st.plotly_chart(plot_monthly_charges_distribution(df), use_container_width=True)
        st.plotly_chart(plot_contract_distribution(df), use_container_width=True)
        
    st.markdown("---")
    st.plotly_chart(plot_heatmap(df), use_container_width=True)

# 3. MODEL PERFORMANCE EVALUATION
elif page == 'Model Performance Evaluation':
    st.header('⚡ Stacking Regressor Performance Metrics')

    _, X_test, _, y_test, _ = preprocess_data(df)
    metrics, y_test_vec, y_pred_vec = evaluate_model(model, X_test, y_test)

    # Core Metrics Cards Setup
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="📊 R-squared ($R^2$ Score)", value=f"{round(metrics['r2'], 4)}")
        st.caption("Proportion of variance explained by the model (closer to 1.0 is ideal).")
    with col2:
        st.metric(label="🎯 Mean Absolute Error (MAE)", value=f"{round(metrics['mae'], 2)} Months")
        st.caption("Average absolute distance between predictions and actual months.")
    with col3:
        st.metric(label="📉 Root Mean Squared Error (RMSE)", value=f"{round(metrics['rmse'], 2)} Months")
        st.caption("Penalizes larger estimation anomalies heavily.")

    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_predictions_vs_actual(y_test_vec, y_pred_vec), use_container_width=True)
    with col2:
        st.plotly_chart(plot_residuals(y_test_vec, y_pred_vec), use_container_width=True)

# 4. INTERACTIVE PREDICTION PAGE
elif page == 'Predictive Account Lifespan':
    st.header('🔮 Customer Lifespan Predictor Engine')
    st.write("Input prospective contract criteria to predict how many months this profile will remain active.")

    col1, col2 = st.columns(2)
    with col1:
        MonthlyCharges = st.slider('Monthly Billing Rate ($)', 10.0, 150.0, 65.0)
        TotalCharges = st.number_input('Total Accrued Revenue ($)', min_value=0.0, value=1200.0)
        Contract = st.selectbox('Contract Type', ['Month-to-month', 'One year', 'Two year'])
        Churn = st.selectbox('Has Account Logged Active Churn History Status?', ['No', 'Yes'])
    with col2:
        InternetService = st.selectbox('Internet Backbone Type', ['DSL', 'Fiber optic', 'No'])
        TechSupport = st.selectbox('Has Dedicated Technical Support Access', ['Yes', 'No', 'No internet service'])
        PaperlessBilling = st.selectbox('Paperless Billing Registered', ['Yes', 'No'])

    st.markdown("---")
    if st.button('Compute Expected Customer Lifespan', use_container_width=True):
        predicted_months = make_prediction(
            model, MonthlyCharges, TotalCharges, Contract, InternetService, TechSupport, PaperlessBilling, Churn
        )
        
        st.subheader('Regression Modeling Result')
        st.success(f"🗓️ Predicted Expected Account Lifespan: **{round(predicted_months, 1)} Months**")