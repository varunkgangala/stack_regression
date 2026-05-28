# Customer Churn Stacking Classifier Dashboard 📉

An end-to-end Machine Learning pipeline and interactive web dashboard built with **Streamlit** and **Plotly** to predict customer churn using a robust **Stacking Classifier** architecture.

This application implements the complete data science lifecycle—from data preprocessing and engineering to multi-stage model evaluation and live interface inference—entirely within a clean, decoupled modular codebase.

---

## 🏢 Project Directory Structure

```text
stack_class/
│
├── app.py                  # Main Streamlit Dashboard UI
├── requirements.txt        # Python Dependencies
├── README.md               # Project Documentation
│
├── data/
│   └── customer_churn.csv  # Customer Churn Dataset (Drop file here)
│
├── models/
│   └── model.pkl           # Trained Stacking Classifier Pipeline Artifact
│
└── src/
    ├── __init__.py         # Package Initializer
    ├── data_preprocessing.py   # Data cleansing, missing values, & pipeline transforms
    ├── model_training.py       # Stacking model configuration & training loop
    ├── evaluation.py           # Classification metrics computer engine
    ├── visualization.py        # Interactive Plotly chart builders (No popups)
    └── prediction.py           # Live UI inference data handler