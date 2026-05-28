import joblib
import pandas as pd
import os
from sklearn.ensemble import StackingRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from src.data_preprocessing import preprocess_data

def train_stacking_model():
    print("⏳ Resolving file paths...")
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    MODEL_DIR = os.path.join(BASE_DIR, 'models')
    MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')
    
    # Dynamic file resolution matching your directory structure
    target_file = None
    if os.path.exists(DATA_DIR):
        for file in os.listdir(DATA_DIR):
            if 'churn' in file.lower() and file.endswith('.csv'):
                target_file = os.path.join(DATA_DIR, file)
                break

    if not target_file:
        raise FileNotFoundError(f"❌ No churn CSV found inside: {DATA_DIR}")

    print(f"✅ Found data file! Loading from: {target_file}")
    df = pd.read_csv(target_file)
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)
    
    # Define Regressors for stacking pool
    base_regressors = [
        ('rf', RandomForestRegressor(n_estimators=100, random_state=42, max_depth=6, n_jobs=-1)),
        ('gb', GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=4))
    ]
    
    # Define Stacking Regressor with Ridge as meta-regressor
    stacking_model = StackingRegressor(
        estimators=base_regregressors if 'base_regregressors' in locals() else base_regressors,
        final_estimator=Ridge(),
        cv=5,
        n_jobs=-1
    )
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', stacking_model)
    ])
    
    print("🚀 Training Stacking Regressor pipeline (Cross-Validating continuous targets)...")
    pipeline.fit(X_train, y_train)
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"🎉 Stacking Regression Model successfully trained and saved to: {MODEL_PATH}")

if __name__ == "__main__":
    train_stacking_model()