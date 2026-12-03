# Environmental Performance Analysis

A cross-country data science project exploring the relationship between socioeconomic development and environmental performance using Yale EPI and World Bank data.

The project combines exploratory data analysis, statistical analysis, machine learning, predictive modeling, and an interactive Streamlit dashboard.

## Live Dashboard

[Open the interactive Streamlit dashboard](https://global-epi-insights.streamlit.app)

## Project Overview

This project investigates how socioeconomic development is associated with environmental performance across countries.

Using environmental indicators from the Yale Environmental Performance Index (EPI) and socioeconomic indicators from the World Bank, the analysis examines relationships involving economic prosperity, education, urbanization, and employment.

In addition to exploratory analysis, multiple regression models are evaluated to predict countries' environmental performance based on socioeconomic indicators.

## Research Questions

The analysis is guided by the following questions:

1. Is economic prosperity associated with environmental performance?
2. Do countries with higher educational participation show higher environmental performance?
3. How is urbanization associated with environmental performance, and does this relationship differ across environmental dimensions such as air quality, waste management, and environmental health?
4. Are employment and unemployment rates associated with environmental performance?
5. Which countries perform substantially better or worse environmentally than their economic prosperity might suggest?
6. Which socioeconomic indicators show the strongest relationships with environmental performance?

### Predictive Questions

1. Can socioeconomic indicators be used to predict a country's environmental performance?
2. How do different regression models compare in predicting environmental performance?

## Data Sources

The project combines data from two primary sources:

- **Yale Environmental Performance Index (EPI):** Environmental performance indicators, including the overall EPI score, air quality, waste management, and environmental health.
- **World Bank:** Socioeconomic indicators including GDP per capita, secondary school enrollment, urban population, employment rate, and unemployment rate.

The datasets were cleaned, transformed, and merged at the country level to create the final dataset used for analysis and modeling.

## Key Findings

- Economic prosperity showed the strongest relationship with environmental performance, with log GDP per capita having a correlation of approximately **0.78** with EPI.
- Secondary school enrollment and urbanization also showed positive relationships with environmental performance.
- Urbanization was moderately associated with air quality, waste management, and environmental health.
- Employment and unemployment rates showed very weak direct relationships with overall EPI.
- Some countries performed substantially better or worse environmentally than expected based on their economic prosperity alone.
- Among the evaluated models, **Random Forest** achieved the best predictive performance.

## Machine Learning

The dashboard trains and compares six regression models:

- Linear Regression
- Ridge Regression
- Support Vector Regression (RBF kernel)
- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor

Missing feature values are handled with median imputation inside each model pipeline. Ridge Regression and Support Vector Regression also use feature scaling. Every model is evaluated on the same 80/20 train-test split and with five-fold cross-validation. The dashboard ranks models by mean cross-validation R² and lets users select any trained model for country predictions and what-if scenarios. Model scores are calculated from the current dataset when the app starts rather than stored as hard-coded values.

The top-ranked model is selected from the calculated cross-validation results, so the best model can change when the data or model results change.

## Interactive Dashboard

An interactive Streamlit dashboard was developed to make the analysis and predictive model easier to explore.

The dashboard includes:

- **Overview:** Summary metrics and key findings from the analysis.
- **Country Explorer:** Country-level socioeconomic and environmental indicators alongside actual and predicted EPI scores.
- **World Map:** An interactive global visualization of EPI, air quality, waste management, and environmental health.
- **Model Performance:** Comparison of the evaluated regression models and their performance metrics.
- **What-if Simulator:** Allows users to modify socioeconomic indicators and explore predictions from their selected trained model.

> The simulator reflects patterns learned from the dataset and should not be interpreted as estimating causal effects.

## Project Structure

```text
environmental-performance-analysis/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── epi/
│   ├── raw_indicators/
│   ├── world_bank/
│   └── merged_data.csv
├── models/
│   └── rf_pipeline.joblib
├── model_training.py
├── app.py
├── environmental_analysis.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

- **environmental_analysis.ipynb:** Data preparation, exploratory analysis, statistical analysis, and the original three-model comparison.
- **app.py:** Streamlit dashboard application.
- **model_training.py:** Shared model pipelines, training, and evaluation logic for the dashboard.
- **data/:** Environmental and socioeconomic datasets used in the project.
- **models/:** Previously exported Random Forest pipeline; the dashboard now trains and selects among the six models in `model_training.py`.
- **requirements.txt:** Python dependencies required to run the application.
- **.streamlit/config.toml:** Streamlit theme configuration.

## Run Locally

1. Clone the repository:

```bash
git clone https://github.com/Adapala4/environmental-performance-analysis.git
```

2. Navigate to the project directory:

```bash
cd environmental-performance-analysis
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## Limitations

- The analysis is based on cross-sectional country-level data and should not be interpreted as evidence of causal relationships.
- Missing values in the socioeconomic indicators may limit the amount of information available for some countries.
- The dataset is relatively small for machine learning, with 176 countries included in the analysis.
- Model predictions reflect patterns present in the available data and may not generalize to different time periods or unseen conditions.
