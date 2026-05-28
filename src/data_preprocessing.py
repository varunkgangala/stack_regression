import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def preprocess_data(df):
    df = df.copy()
    
    # Drop unique identifier if present
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        
    # Safely convert TotalCharges to numeric, filling blank spaces with the median
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
        
    # TARGET DEFINITION FOR REGRESSION: Predicting 'tenure' (continuous months)
    if 'tenure' in df.columns:
        X = df.drop(columns=['tenure'])
        y = df['tenure'].astype(float)
    else:
        raise KeyError("The dataset must contain a 'tenure' target column for regression analysis.")
    
    # Identify feature types dynamically
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Preprocessing Pipeline setup
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols)
        ]
    )
    
    # Split without stratification since target is continuous numerical
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test, preprocessor