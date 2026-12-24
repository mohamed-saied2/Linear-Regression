# Linear Regression Projects

Two independent supervised learning projects in this repository, each with its own dataset and Jupyter Notebook.

## Project Overview

| Project | Notebook | Dataset | Task |
| --- | --- | --- | --- |
| Student Performance Prediction | `student_performance.ipynb` | `Expanded_data_with_more_features.csv` | **Multi-output** regression: predicts `MathScore`, `ReadingScore`, and `WritingScore` |
| House Price Prediction | `house_prices.ipynb` | `house_data.csv` | Single-output regression: predicts `price` |

Both notebooks follow the same workflow: **Load → EDA → Data Cleaning → Train-Test Split → Preprocessing → Linear Regression → Evaluation → Visualization**. Their datasets, preprocessing, models, and results are independent.

## Technologies and Libraries

- **Python 3.14.6**, **Jupyter Notebook**
- **pandas**, **numpy** — data handling and transformations
- **matplotlib**, **seaborn** — distributions, correlations, boxplots, and prediction plots
- **scikit-learn** — `train_test_split`, `LinearRegression`, `OneHotEncoder`, `OrdinalEncoder`, `StandardScaler`, `mean_absolute_error`, `mean_squared_error`, `root_mean_squared_error`, `r2_score`

## Student Performance Prediction

### Dataset

- `Expanded_data_with_more_features.csv`: **30,641 rows × 15 columns**, no duplicate rows.
- **Three target variables:** `MathScore`, `ReadingScore`, `WritingScore` (integer scores, 0–100).
- **11 input features:** `Gender`, `EthnicGroup`, `ParentEduc`, `LunchType`, `TestPrep`, `ParentMaritalStatus`, `PracticeSport`, `IsFirstChild`, `NrSiblings`, `TransportMeans`, `WklyStudyHours` (the unnamed index column `Unnamed: 0` is dropped).
- Missing values occur in 9 feature columns; the three target columns are complete.

### Preprocessing and Visualization

- **Split:** 80/20 (`random_state=42`) → 24,512 training rows and 6,129 test rows.
- **Imputation:** categorical features filled with their training-set mode; `NrSiblings` filled with its training-set median (`2.0`). No missing values remain.
- **Encoding:** one-hot encoding for 5 nominal columns (10 dummy features), ordinal encoding for `ParentEduc`, `PracticeSport`, and `WklyStudyHours`, and binary mapping for `TestPrep` and `IsFirstChild` → **16 features**.
- **Scaling:** `StandardScaler` applied to `NrSiblings` only.
- **Outliers:** inspected with boxplots; none removed.
- **Visualizations:** score histograms with KDE, score correlation heatmap, categorical bar charts, boxplots, and actual-vs-predicted scatter plots with a `y = x` reference line.

### Model

- A single **multi-output `LinearRegression`** model trained on `x_train` and the three-column target matrix `y_train`, producing predictions for all three scores at once.
- Predictions are assembled into a DataFrame matching `y_test` columns and index, alongside an actual-vs-predicted comparison table.

### Evaluation Results

Metrics computed per target with `multioutput="raw_values"` on the 6,129 test rows:

| Target | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| `MathScore` | 10.383276 | 12.842586 | 0.289178 |
| `ReadingScore` | 10.413356 | 12.860380 | 0.231290 |
| `WritingScore` | 10.171467 | 12.561977 | 0.331886 |

## House Price Prediction

### Dataset

- `house_data.csv`: **21,613 rows × 21 columns**, 0 missing values, 0 duplicate rows.
- **Target:** `price`. **Features:** property size, rooms, condition/grade, build and renovation years, location (`zipcode`, `lat`, `long`), nearby square footage, and sale `date`.
- 17 rows with `bedrooms == 0`, `bathrooms == 0`, or `bedrooms == 33` were removed → **21,596 rows**.

### Preprocessing and Visualization

- **Cleaning & features:** dropped `id`; parsed `date` into `sale_year` and `sale_month`, then dropped `date`.
- **Split:** 80/20 (`random_state=42`) → 17,276 training rows and 4,320 test rows.
- **Encoding & scaling:** one-hot encoded `zipcode` (69 dummy columns), dropped `sqft_above`, and standardized 17 numeric columns with `StandardScaler` → **87 features**.
- **Outliers:** IQR counts computed for six square-footage columns on the training set; detected but not removed.
- **Visualizations:** price distribution histogram with KDE, numeric correlation heatmap, `sqft_living` vs. `price` scatter, boxplots of price by `grade` and `bedrooms`, training-feature boxplots, and actual-vs-predicted price scatter plot.

### Model

- `LinearRegression` fitted on `x_train` and `y_train`, then evaluated on `x_test` with an actual-vs-predicted price comparison DataFrame.

### Evaluation Results

| Target | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| `price` | 96,499.132189 | 161,477.853359 | 0.80077 |

## Conclusion

- **Student Performance Prediction:** the multi-output linear model explains **23.13%–33.19%** of the variance across the three scores, with MAE of about **10.2–10.4 score points**.
- **House Price Prediction:** the linear model achieves **R² = 0.80077 (80.08%)** with **MAE ≈ 96,499** and **RMSE ≈ 161,478** on held-out prices.
- In both projects, outliers were inspected but not removed, and no cross-validation or hyperparameter tuning was performed. Metrics from the two projects are on different scales and should be read independently.

## How to Run

1. Install dependencies from the repository root:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

2. Launch Jupyter Notebook **from the repository root** (both notebooks load their CSVs via relative paths):

   ```bash
   jupyter notebook
   ```

3. Open `student_performance.ipynb` or `house_prices.ipynb` and run **Kernel → Restart & Run All** to reproduce the preprocessing, model training, metrics, and plots.
