
# STEP 1: IMPORT LIBRARIES

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

# Load original raw dataset
df=pd.read_csv("AirQualityUCI.csv",  sep=";", decimal=",")
# print(df.head())

#Remove Missing Value
df=df.dropna(axis=1,how="all")
# print(df.head())
#Remove The Row that is completely Empty
df=df.dropna(axis=0,how="all")

#Remove Extra Space From Columns 
df.columns=df.columns.str.strip()
print("\nShape after removing completely empty rows/columns:",df.shape)
print("\n Column Names:")
print(df.columns.tolist()) 


# STEP 3: DATA TYPE CHECK

print("\n========== DATA INFORMATION ==========")
df.info()

print("\n========== RAW STATISTICAL SUMMARY ==========")
print(df.describe())

#STEP 4: CONVERT -200 INTO MISSING VALUES
# In this dataset, -200 is the code used for a missing measurment
df= df.replace(-200,np.nan)

print("\n========== MISSING VALUES AFTER REPLACING -200 ==========")
print(df.isnull().sum())
print(df.head(5))

# STEP 6: CREATE DATETIME COLUMN

df["DateTime"] = pd.to_datetime(
    df["Date"].astype(str).str.strip() + " " +
    df["Time"].astype(str).str.strip(),
    format="%d/%m/%Y %H.%M.%S",
    errors="coerce"
)

df=df.dropna(subset=["DateTime"])

df=df.sort_values("DateTime")

df=df.drop_duplicates(subset=["DateTime"]).reset_index(drop=True)

#Step 7:  SAVE CLEANED DATA
# df.to_csv("Cleaned_air_quality_data.csv",index=False)

# 8.1 Missing Values Graph

missing_values = df.isnull().sum()
missing_values = missing_values[
    missing_values > 0
].sort_values(ascending=False)

if len(missing_values) > 0:

    plt.figure(figsize=(12, 6))

    missing_values.plot(kind="bar")

    plt.title("Missing Values in Air Quality Dataset")
    plt.xlabel("Columns")
    plt.ylabel("Missing Values")

    plt.xticks(rotation=45)
    plt.tight_layout()

    # plt.savefig("missing_values.png") 
    plt.show()

# 8.2 CO Distribution

target_column = "CO(GT)"

plt.figure(figsize=(8, 5))

plt.hist(
    df[target_column].dropna(),
    bins=30,
    edgecolor="black"
)

plt.title("CO Distribution")
plt.xlabel("CO Concentration")
plt.ylabel("Frequency")

plt.tight_layout()
# plt.savefig("co_distribution.png")
plt.show()


# 8.4 CORRELATION HEATMAP
numeric_data = df.select_dtypes(
    include=np.number
)
correlation_matrix= numeric_data.corr()

plt.figure(figsize=(13, 9))

plt.imshow(
    correlation_matrix,
    aspect="auto",
    interpolation="nearest"
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.title("Correlation Heatmap")

plt.tight_layout()
# plt.savefig("correlation_heatmap.png")
plt.show()

#STEP 9 : FEATURE SELECTION
#Target Variable
target_column= "CO(GT)"

#Input Feature
feature_columns= [
    col for col in df.select_dtypes(
        include=np.number
    ).columns
    if col!=target_column
]

#Remove completely missing Features
feature_columns= [
    col for col in feature_columns
    if df[col].notna().any()
]
#Remove rows where target is missing
model_data= df.dropna(
    subset=[target_column]
).copy()

X = model_data[feature_columns]
y = model_data[target_column]

print("\nFEATURES: ")
print(feature_columns)

print("\n TARGET: ")
print(target_column)


# STEP 10: TRAIN-TEST SPLIT

# First 80% for training
# Last 20% for testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    shuffle=False
)

print("\nTraining Records", len(X_train))
print("Testing Records:", len(X_test))

# STEP 11: Handle missing values with Median imputation 

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)

X_test = imputer.transform(X_test)

#STEP 12:  feature scaling using StandardScaler
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# STEP 13: Linear Regression model
# Initialize Linear Regression
lr = LinearRegression()

# Train model
lr.fit(X_train_scaled, y_train)

# Predict CO concentration
y_pred_lr = lr.predict(X_test_scaled)

# Model evaluation
mae_lr = mean_absolute_error(y_test, y_pred_lr)

rmse_lr = np.sqrt(
    mean_squared_error(y_test, y_pred_lr)
)

r2_lr = r2_score(y_test, y_pred_lr)

# Display results
print("\nLinear Regression Results")

print("MAE:", round(mae_lr, 4))
print("RMSE:", round(rmse_lr, 4))
print("R2 Score:", round(r2_lr, 4))

# STEP 14: Random Forest model
# Initialize Random Forest
rf = RandomForestRegressor(random_state=42)

# Train model
rf.fit(X_train, y_train)

# Predict CO concentration
y_pred_rf = rf.predict(X_test)

# Model evaluation
mae_rf = mean_absolute_error(y_test, y_pred_rf)

rmse_rf = np.sqrt(
    mean_squared_error(y_test, y_pred_rf)
)

r2_rf = r2_score(y_test, y_pred_rf)

# Display results
print("\nRandom Forest Results")

print("MAE:", round(mae_rf, 4))
print("RMSE:", round(rmse_rf, 4))
print("R2 Score:", round(r2_rf, 4))

# STEP 15: Model comparison
results = {
    "Model": [
        "Linear Regression",
        "Random Forest"
    ],

    "MAE": [
        mae_lr,
        mae_rf
    ],

    "RMSE": [
        rmse_lr,
        rmse_rf
    ],

    "R2 Score": [
        r2_lr,
        r2_rf
    ]
}

results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df)

# Save model comparison
results_df.to_csv(
    "model_comparison.csv",
    index=False
)

# STEP 16: Select the best model
best_model = results_df.loc[
    results_df["RMSE"].idxmin()
]

print("\nBest Model:")
print(best_model)

# STEP 17: Actual vs predicted CO concentration

plt.figure(figsize=(14, 6))

plt.plot(
    y_test.values,
    label="Actual CO",
    color="black"
)

plt.plot(
    y_pred_lr,
    label="Linear Regression",
    color="blue"
)

plt.plot(
    y_pred_rf,
    label="Random Forest",
    color="green"
)

plt.title("Actual vs Predicted CO Concentration")
plt.xlabel("Testing Records")
plt.ylabel("CO Concentration")

plt.legend()

plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()

# STEP 18: Model performance visualization
results_df.plot(
    x="Model",
    y=["MAE", "RMSE"],
    kind="bar",
    figsize=(8, 5)
)

plt.title("Model Performance Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Error")

plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("model_performance.png")
plt.show()

# STEP 19: EXPORT TESTING DATA FOR POWER BI
.
# Select all 12 features from testing data
power_bi_data = model_data.loc[
    y_test.index, feature_columns
].copy()

# Add Date and Time
power_bi_data["DateTime"] = model_data.loc[
    y_test.index, "DateTime"
]

# Add actual CO concentration
power_bi_data["Actual_CO"] = y_test.values

# Add Linear Regression predictions
power_bi_data["Linear_Regression_CO"] = y_pred_lr

# Add Random Forest predictions
power_bi_data["Random_Forest_CO"] = y_pred_rf

# Select best model predictions
if best_model["Model"] == "Linear Regression":
    power_bi_data["Predicted_CO"] = y_pred_lr
else:
    power_bi_data["Predicted_CO"] = y_pred_rf

# Classify predicted CO concentration
def co_status(co):
    if not np.isfinite(co) or co < 0:
        return "Invalid"
    elif co <= 2:
        return "Low"
    elif co <= 4:
        return "Moderate"
    else:
        return "High"

power_bi_data["CO_Level"] = power_bi_data[
    "Predicted_CO"
].apply(co_status)

# Save data for Power BI
power_bi_data.to_csv(
    "air_quality_power_bi_data.csv",
    index=False
)

print("Power BI data saved successfully!")

# STEP 20: PREDICT CO USING USER INPUT

print("\nEnter Air Quality Measurements:")

user_data = {}

for col in feature_columns:
    user_data[col] = float(input(f"Enter {col}: "))

# Convert input into DataFrame
new_data = pd.DataFrame([user_data])

# Median Imputation
new_data = imputer.transform(new_data)

# Feature Scaling
new_data_scaled = scaler.transform(new_data)

# Linear Regression Prediction
predicted_co_lr = lr.predict(new_data_scaled)

# Random Forest Prediction
predicted_co_rf = rf.predict(new_data)

# Display Results
print("\nPredicted CO Concentration:")

print("Linear Regression:",
      round(predicted_co_lr[0], 4), "mg/m³")

print("Random Forest:",
      round(predicted_co_rf[0], 4), "mg/m³")

# STEP 20: CO CONCENTRATION CLASSIFICATION

# Select prediction from the best model
if best_model["Model"] == "Linear Regression":
    co = predicted_co_lr[0]
else:
    co = predicted_co_rf[0]

print("\n========== ENVIRONMENT STATUS ==========")

print("Best Model:", best_model["Model"])
print("CO Concentration:", round(co, 4), "mg/m³")

if not np.isfinite(co) or co < 0:
    print("Invalid Prediction!")
    print("Please enter valid input measurements.")

elif co <= 2:
    print("CO Level: Low")
    print("Your environment has low estimated CO pollution.")

elif co <= 4:
    print("CO Level: Moderate")
    print("Your environment has moderate estimated CO pollution.")

else:
    print("CO Level: High")
    print("Warning! Your environment may have elevated CO pollution.")

