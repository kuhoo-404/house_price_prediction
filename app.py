# streamlit_house_price_multireg.py
# Streamlit app for Assignment 2: Multiple Regression - House Price Prediction
# Uses California Housing dataset from scikit-learn

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Multiple Regression: House Price Prediction", layout="wide")

st.title("Assignment 2: Multiple Regression — House Price Prediction")
st.markdown(
    "This Streamlit app demonstrates a multiple linear regression workflow (≥5 features) using the California Housing dataset.\n"
    "It walks through dataset description, feature selection, preprocessing (encoding, scaling, missing values), correlation & collinearity checks, model fitting, evaluation, and limitations + improvements."
)

# ---------------------------
# Load dataset
# ---------------------------
raw = fetch_california_housing(as_frame=True)
df = raw.frame.copy()
# rename target for clarity
df = df.rename(columns={raw.target.name: 'MedHouseVal'})

# Dataset description
with st.expander("Dataset description (click to expand)", expanded=False):
    st.write("Source: scikit-learn California Housing dataset (derived from 1990 Census data).")
    st.write(f"Number of rows: {df.shape[0]}, Number of columns: {df.shape[1]}")
    st.write("Features:")
    st.write(list(df.columns))
    st.write("Target: MedHouseVal — median house value for California districts (in 100,000s).")

# ---------------------------
# Feature selection UI
# ---------------------------
st.sidebar.header("Feature selection & preprocessing options")
all_features = [c for c in df.columns if c != 'MedHouseVal']
default_features = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population']
selected_features = st.sidebar.multiselect("Choose features (select >=5)", options=all_features, default=default_features)

if len(selected_features) < 5:
    st.sidebar.warning("Please select at least 5 features for the assignment. Using defaults for now.")
    selected_features = default_features

# Train/test split
test_size = st.sidebar.slider("Test set fraction", min_value=0.1, max_value=0.5, value=0.2, step=0.05)
random_state = st.sidebar.number_input("Random state (int)", min_value=0, max_value=9999, value=42)
scale_features = st.sidebar.checkbox("Scale numerical features (StandardScaler)", value=True)
show_vif = st.sidebar.checkbox("Compute VIF (collinearity check)", value=True)
show_corr = st.sidebar.checkbox("Show correlation matrix", value=True)

st.subheader("Selected features and rationale")
# Provide a simple rationale automatically (brief) for each chosen feature
rationale = {
    'MedInc': 'Median income of block — strong indicator of housing prices (ability to pay).',
    'HouseAge': 'Average house age — newer houses often cost more, but can vary by area.',
    'AveRooms': 'Average number of rooms per household — proxy for house size.',
    'AveBedrms': 'Average bedrooms — relates to house size and suitability for families.',
    'Population': 'Population of the block — high population can indicate demand or density effects.',
    'AveOccup': 'Average occupants per household — gives household size context.',
    'Latitude': 'Geographic location — prices vary by location (latitude).',
    'Longitude': 'Geographic location — prices vary by location (longitude).'
}

for f in selected_features:
    st.write(f"- **{f}**: {rationale.get(f, 'Feature selected by user.')}")

# ---------------------------
# Preprocessing
# ---------------------------
st.markdown("---")
st.header("Preprocessing")
X = df[selected_features].copy()
y = df['MedHouseVal'].copy()

# Missing values
missing_summary = X.isna().sum()
if missing_summary.sum() == 0:
    st.write("No missing values detected in selected features.")
else:
    st.write("Missing values summary:")
    st.write(missing_summary[missing_summary>0])
    imputer_method = st.selectbox("Choose missing value strategy","drop,mean,median".split(','))
    if imputer_method == 'drop':
        keep_idx = X.dropna().index
        X = X.loc[keep_idx]
        y = y.loc[keep_idx]
    elif imputer_method == 'mean':
        X = X.fillna(X.mean())
    else:
        X = X.fillna(X.median())

# Encoding: none needed (all numerical). If there were categorical features, we'd encode here.
st.write("Encoding: No categorical features selected; encoding not required.")

# Scaling
if scale_features:
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)
    st.write("Features scaled with StandardScaler (mean=0, std=1).")
else:
    X_scaled = X.copy()

# Correlation matrix
if show_corr:
    st.subheader("Feature correlation matrix")
    corr = X_scaled.corr()
    fig_corr, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    st.pyplot(fig_corr)

# VIF calculation
if show_vif:
    st.subheader("Multicollinearity check — Variance Inflation Factor (VIF)")
    X_for_vif = X_scaled.copy()
    # add constant for VIF if needed
    vif_data = pd.DataFrame()
    vif_data['feature'] = X_for_vif.columns
    vif_data['VIF'] = [variance_inflation_factor(X_for_vif.values, i) for i in range(X_for_vif.shape[1])]
    st.dataframe(vif_data)
    st.write("Rule of thumb: VIF > 5 (or >10) indicates problematic multicollinearity.")

# ---------------------------
# Train/test split and model
# ---------------------------
st.markdown("---")
st.header("Modeling — Multiple Linear Regression")

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=test_size, random_state=int(random_state))

# Fit sklearn LinearRegression
lr = LinearRegression()
lr.fit(X_train, y_train)

# Predictions & Metrics
y_train_pred = lr.predict(X_train)
y_test_pred = lr.predict(X_test)

mse_train = mean_squared_error(y_train, y_train_pred)
mse_test = mean_squared_error(y_test, y_test_pred)

st.write(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
st.write(f"Mean Squared Error (Train): {mse_train:.4f}")
st.write(f"Mean Squared Error (Test): {mse_test:.4f}")

# Coefficients display
coefs = pd.DataFrame({'feature': X_train.columns, 'coefficient': lr.coef_})
coefs = coefs.sort_values(by='coefficient', key=abs, ascending=False)
st.subheader("Model coefficients (sklearn LinearRegression)")
st.dataframe(coefs.set_index('feature'))

# Present model equation (linear form)
intercept = lr.intercept_
terms = [f"({coef:.4f} * {feat})" for feat, coef in zip(X_train.columns, lr.coef_)]
equation = f"MedHouseVal = {intercept:.4f} + " + " + ".join(terms)
with st.expander("Show model equation"):
    st.code(equation)

# Use statsmodels OLS to get p-values and summary
st.subheader("Statistical summary (statsmodels OLS)")
X_train_sm = sm.add_constant(X_train)
model_sm = sm.OLS(y_train, X_train_sm).fit()
st.text(model_sm.summary().as_text())

# Identify most influential features by absolute coefficient magnitude
st.subheader("Which features most influence price?")
most_influential = coefs.copy()
most_influential['abs_coef'] = most_influential['coefficient'].abs()
most_influential = most_influential.sort_values('abs_coef', ascending=False)
st.write("Top features by absolute coefficient magnitude:")
st.write(most_influential[['feature','coefficient']].head(10).set_index('feature'))

# ---------------------------
# Plot predicted vs actual
# ---------------------------
st.markdown("---")
st.header("Predicted vs Actual prices")
fig, ax = plt.subplots(figsize=(8,6))
ax.scatter(y_test, y_test_pred, alpha=0.4)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--', linewidth=2)
ax.set_xlabel('Actual MedHouseVal')
ax.set_ylabel('Predicted MedHouseVal')
ax.set_title('Predicted vs Actual (Test set)')
st.pyplot(fig)

# Also show a dataframe with a sample of predictions
out_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_test_pred, 'Error': y_test - y_test_pred})
st.subheader('Sample of predictions (test set)')
st.dataframe(out_df.sample(10))

# ---------------------------
# Discussion, limitations, improvements
# ---------------------------
st.markdown("---")
st.header("Discussion: Limitations & Suggestions for improvement")
st.markdown(
    "**Limitations of this linear model:**\n"
    "- Assumes linear relationships between features and target; real housing prices may be nonlinear.\n"
    "- Multicollinearity (if VIFs are high) can make coefficient estimates unstable.\n"
    "- Dataset is aggregated at block/district level and may not include important features (e.g., crime rate, school quality, proximity to amenities).\n"
    "- Model may underfit if relationships are complex.\n"
)

st.markdown("**Suggested improvements:**\n"
            "1. Regularization: Ridge or Lasso to reduce overfitting and deal with multicollinearity.\n"
            "2. Feature engineering: create interaction terms (e.g., MedInc * AveRooms), polynomial features, or spatial features (distance to coast).\n"
            "3. Nonlinear models: tree-based models (Random Forest, Gradient Boosting) or ensemble methods often improve predictive performance.\n"
            "4. Add external datasets: crime statistics, school ratings, transit accessibility, local zoning/prices.\n"
            "5. Cross-validation: use k-fold CV for more robust estimation of generalization error.\n"
            "6. Outlier detection: remove or robustly model extreme values.\n"
)

st.markdown("---")
st.write("**How to run:** save this file and run `streamlit run streamlit_house_price_multireg.py` in a Python environment with required packages installed.")
st.write("**Required packages:** scikit-learn, statsmodels, pandas, numpy, matplotlib, seaborn, streamlit")

# End of app
