# solar-power-forecasting
Solar power generation and sensor data analysis for two PV plants.



# Solar Power Generation Forecasting (`AC` & `DC`)

Data preprocessing, exploratory data analysis (EDA), correlation analysis, and machine learning forecasting of **AC** and **DC** solar power generation from irradiance and temperature sensor readings across two solar power plants.

## Dataset

This project uses the **Solar Power Generation Data** dataset by **Ani Kannal** on Kaggle, collected over a 34-day period across two solar power plants in India using 15-minute intervals[cite: 7]:

- **Kaggle Link:** [Solar Power Generation Data](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data)[cite: 7]
- **Structure:** Two plant-level pairs of CSV files—inverter-level **Power Generation** data (`DATE_TIME`, `PLANT_ID`, `SOURCE_KEY`, `DC_POWER`, `AC_POWER`, `DAILY_YIELD`, `TOTAL_YIELD`) and plant-level **Weather / Sensor** data (`DATE_TIME`, `PLANT_ID`, `SOURCE_KEY`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `IRRADIATION`)[cite: 7].
- **Initial Sizes:**
  - Plant 1 Generation: `68,778` rows × `7` columns[cite: 7]
  - Plant 1 Weather: `3,182` rows × `6` columns[cite: 7]
  - Plant 2 Generation: `67,698` rows × `7` columns[cite: 7]
  - Plant 2 Weather: `3,259` rows × `6` columns[cite: 7]

> **Note:** Raw and processed `.csv` files are excluded from version control via `.gitignore` to keep the repository lightweight. Download the original dataset from Kaggle and place the CSV files in the project working directory before running the notebook[cite: 7].

## Project Workflow & Methodology

1. **Data Integration:**
   - Standardized differing timestamp formats across the generation and weather datasets before merging on `DATE_TIME` and `PLANT_ID`[cite: 7].
   - Built plant-level merged tables (`68,774 × 11` for Plant 1 and `67,698 × 11` for Plant 2) and a combined dataset of **136,472 rows** with zero missing values (`isnull().sum() == 0`)[cite: 7].
2. **Exploratory Data Analysis & Cleaning:**
   - Inspected distributions in Weka and Python, observing heavy zero-inflation during nighttime/low-light hours, strong positive skewness (`DC_POWER` skewness ≈ `2.00`, `AC_POWER` skewness ≈ `1.15`), and higher panel temperatures (`MODULE_TEMPERATURE` up to `66.64 °C`) compared to ambient air (`AMBIENT_TEMPERATURE` up to `39.18 °C`)[cite: 7].
   - Filtered out zero-irradiance / nighttime noise and anomalous readings (such as high power under very low irradiation or inverter anomalies in Plant 2), resulting in a cleaned dataset of **77,098 rows × 8 columns**[cite: 7].
3. **Feature Selection & Scenario Design:**
   - Removed time columns (`DATE_TIME`, `HOUR`) to prevent data leakage and time-memorization overfitting, cumulative columns (`DAILY_YIELD`, `TOTAL_YIELD`) to avoid circular logic, and redundant/constant identifiers (`PLANT_ID`, `SOURCE_KEY_y`)[cite: 7].
   - Created two separate modeling scenarios:
     - **Scenario 1 (AC Power):** Predicts `AC_POWER` without `DC_POWER`[cite: 7].
     - **Scenario 2 (DC Power):** Predicts `DC_POWER` without `AC_POWER`[cite: 7].
4. **Correlation & Modeling:**
   - Analyzed feature correlations via heatmaps: in the AC scenario, `IRRADIATION` (`0.80`) and `MODULE_TEMPERATURE` (`0.76`) showed strong positive linear correlation with `AC_POWER`, while `AMBIENT_TEMPERATURE` had a weaker direct linear link (`0.40`). In the DC scenario, linear correlation with `IRRADIATION` was lower (`0.54`) and with `AMBIENT_TEMPERATURE` near zero (`0.05`) due to nonlinear inverter/panel behavior and anomalies[cite: 7].
   - Compared **Linear Regression** and **Random Forest** in Weka and evaluated tree counts (`n_estimators` from `20` to `140`) in Python, selecting **`100` trees** as a strong balance between accuracy and compute/memory cost[cite: 7].

## Key Results

- **Weka Model Comparison (77,098 instances):**
  - **Linear Regression:** Correlation `0.8092`, `MAE = 131.3134`, `RMSE = 229.7511`, `RAE = 38.6486%`[cite: 7]
  - **Random Forest (100 iterations):** Correlation `0.8839`, `MAE = 78.229`, `RMSE = 182.9365`, `RAE = 23.0246%`[cite: 7]
- **Python Random Forest (`n_estimators = 100`):**
  - **DC Power:** `R² = 0.981`[cite: 7]
  - **AC Power:** `R² = 0.782`[cite: 7]

*(Note on metrics across steps: Weka cross-validation metrics and the Python hold-out scatter/R² evaluation reflect different evaluation setups/target views in the workflow—keep the exact metrics you reported in your notebook/slides consistent).*

## Limitations & Future Work

- **Environmental & Weather Factors:** The dataset does not include wind speed, humidity, or cloud cover. Because wind cooling and humidity strongly affect panel thermal behavior, applying this dataset directly to hot and humid coastal/southern regions without additional meteorological features has limitations[cite: 7].
- **Hardware & Nonlinearity:** Inverter anomalies and nonlinear relationships in DC/AC conversion warrant further domain-aware feature engineering and model validation[cite: 7].

## How to Run

```bash
pip install -r requirements.txt
