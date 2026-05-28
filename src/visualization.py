import plotly.express as px
import pandas as pd
import numpy as np

def plot_tenure_distribution(df):
    return px.histogram(df, x='tenure', nbins=30, title='Target: Account Tenure Distribution (Months)', color_discrete_sequence=['#636EFA'])

def plot_monthly_charges_distribution(df):
    return px.box(df, y='MonthlyCharges', title='Monthly Charges Distribution', color_discrete_sequence=['#EF553B'])

def plot_churn_distribution(df):
    return px.histogram(df, x='Churn', title='Strategic Breakdown: Churn Categories', color='Churn')

def plot_contract_distribution(df):
    return px.pie(df, names='Contract', title='Contract Distribution', hole=0.3)

def plot_heatmap(df):
    numeric_df = df.select_dtypes(include=['int64', 'float64'])
    corr = numeric_df.corr()
    return px.imshow(corr, text_auto=".2f", title="Correlation Matrix", color_continuous_scale='RdBu_r')

def plot_predictions_vs_actual(y_test, y_pred):
    """Generates an interactive scatter plot comparing actual vs predicted numeric values."""
    plot_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
    fig = px.scatter(
        plot_df, x='Actual', y='Predicted', 
        opacity=0.5, title='Predicted vs. Actual Lifespan Tenure (Months)',
        labels={'Actual': 'Actual Tenure (Months)', 'Predicted': 'Predicted Tenure (Months)'}
    )
    # Add an ideal reference 45-degree identity line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    fig.add_shape(
        type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val,
        line=dict(color="Red", dash="dash")
    )
    return fig

def plot_residuals(y_test, y_pred):
    """Generates a residual plot to diagnose model variance performance errors."""
    residuals = y_test - y_pred
    plot_df = pd.DataFrame({'Predicted': y_pred, 'Residuals': residuals})
    fig = px.scatter(
        plot_df, x='Predicted', y='Residuals', opacity=0.5,
        title='Model Residual Error Analysis Plot',
        labels={'Predicted': 'Predicted Values', 'Residuals': 'Residual Error'}
    )
    fig.add_shape(type="line", x0=y_pred.min(), y0=0, x1=y_pred.max(), y1=0, line=dict(color="black", dash="dash"))
    return fig