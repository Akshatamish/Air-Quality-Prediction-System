# Air Quality Prediction System

## Project Overview

The Air Quality Prediction System is a machine learning-based project designed to estimate Carbon Monoxide (CO) concentration using historical air quality and weather measurements.

The project includes data preprocessing, exploratory data analysis, machine learning, model evaluation, and an interactive Power BI dashboard for testing data analysis.

## Project Objectives

- Analyze historical air pollution data.
- Handle missing values and clean the dataset.
- Predict CO concentration using 12 input features.
- Compare Linear Regression and Random Forest models.
- Classify predicted CO levels as Low, Moderate, or High.
- Visualize testing results using Power BI.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Microsoft Power BI
- VS Code

## Dataset

The project uses the UCI Air Quality Dataset, containing hourly air quality measurements collected in Italy between March 2004 and April 2005.

- Cleaned records: 9,357
- Modeling records: 7,674
- Training records: 6,139
- Testing records: 1,535
- Input features: 12
- Target variable: CO(GT)
- Measurement unit: mg/m³

Dataset Source: [UCI Air Quality Dataset](https://archive.ics.uci.edu/dataset/360/air+quality)

## Project Methodology

1. Data collection
2. Data cleaning and preprocessing
3. Exploratory data analysis
4. Feature selection
5. Chronological train-test split (80:20)
6. Median imputation
7. Feature scaling for Linear Regression
8. Machine learning model training
9. Model evaluation and comparison
10. CO prediction and classification
11. Power BI dashboard development

## Exploratory Data Analysis

### Missing Values Analysis

![Missing Values](missing_values.png)

### CO Concentration Distribution

![CO Distribution](co_distribution.png)

### Correlation Heatmap

![Correlation Heatmap](correlation_heatmap.png)

## Machine Learning Models

Two regression models were implemented:

- Linear Regression
- Random Forest Regressor

## Model Evaluation Results

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 0.3141 | 0.4959 | 0.8640 |
| Random Forest | 0.3900 | 0.5740 | 0.8177 |

Linear Regression was selected as the best-performing model because it achieved lower MAE and RMSE and a higher R² score.

### Model Performance Comparison

![Model Performance](model_performance.png)

### Actual vs Predicted CO

![Actual vs Predicted](actual_vs_predicted.png)

## CO Concentration Classification

| CO Level | Concentration |
|---|---|
| Low | 0–2 mg/m³ |
| Moderate | Above 2 and up to 4 mg/m³ |
| High | Above 4 mg/m³ |

These are custom project classifications, not official AQI categories.

## Power BI Dashboard

An interactive Power BI dashboard was developed using historical testing data.

### Dashboard Features

- Average actual CO concentration
- Average predicted CO concentration
- Total testing records
- Actual vs predicted CO concentration
- Predicted CO level distribution
- Model error comparison
- Model evaluation results
- Air quality testing records
- Interactive date range filter

![Power BI Dashboard](dashboard.png)

[Download Power BI Dashboard](powerbi.pbix)

## Project Files

| File | Description |
|---|---|
| Main.py | Python source code |
| AirQualityUCI.csv | Original dataset |
| Cleaned_air_quality_data.csv | Cleaned dataset |
| air_quality_power_bi_data.csv | Power BI testing dataset |
| model_comparison.csv | Model evaluation results |
| missing_values.png | Missing values analysis |
| correlation_heatmap.png | Feature correlation analysis |
| co_distribution.png | CO concentration distribution |
| actual_vs_predicted.png | Actual and predicted CO comparison |
| model_performance.png | Model performance visualization |
| powerbi.pbix | Interactive Power BI dashboard |

## How to Run the Project

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib scikit-learn
```

Run the Python program:

```bash
python Main.py
```

Enter the 12 air quality measurements when prompted to obtain the estimated CO concentration.

To explore the dashboard, open powerbi.pbix using Microsoft Power BI Desktop.

## Project Limitations

- The model is trained on historical air quality data.
- It does not automatically collect real-time measurements.
- It estimates CO concentration rather than forecasting future pollution levels.
- The CO classification is not an official AQI assessment.

## Conclusion

The project demonstrates how machine learning and data analytics can be used to estimate carbon monoxide concentration. Linear Regression achieved better performance than Random Forest on the testing dataset.

The Power BI dashboard provides an interactive and understandable representation of the air quality measurements and model evaluation results.

## Author

**Amish Kumar**

B.Sc. Computer Science and Data Analytics  
Indian Institute of Technology Patna

Developed as part of an academic group project.
