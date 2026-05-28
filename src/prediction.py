import pandas as pd

def make_prediction(model, MonthlyCharges, TotalCharges, Contract, InternetService, TechSupport, PaperlessBilling, Churn):
    # Pack elements tightly to simulate an incoming input schema minus the target column (tenure)
    input_data = pd.DataFrame([{
        'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges,
        'Contract': Contract,
        'InternetService': InternetService,
        'TechSupport': TechSupport,
        'PaperlessBilling': PaperlessBilling,
        'Churn': Churn
    }])
    
    # Run continuous numerical inference
    predicted_tenure = model.predict(input_data)[0]
    
    # Cap lower bound value boundaries safely at zero months
    return max(0.0, float(predicted_tenure))