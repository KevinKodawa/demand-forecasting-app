# Retail Demand Forecasting App

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://demand-forecasting-app-vytvzu6gjglggcetwhxikp.streamlit.app/)

**Try the live app:** https://demand-forecasting-app-vytvzu6gjglggcetwhxikp.streamlit.app/

Predicts daily product demand for retail stores using an **XGBoost** regression model, and serves the predictions through an interactive **Streamlit** dashboard.

Given a product's price, discount, inventory level, promotion status, competitor price and category, the app returns the expected number of units demanded.

![App screenshot](images/app_screenshot.png)

---

## Workflow

1. **Excel → CSV**: started from the raw Excel workbook (`data/inventory_demand_data.xlsx`) and converted it to CSV (`data/demand_forecasting.csv`) for analysis in Python.
2. **Data audit and cleaning**: checked data types, missing values, duplicates and value ranges, and converted dates (`notebooks/01_eda.ipynb`).
3. **Exploratory analysis**: charts of demand by category, weather, season, promotion and epidemic status.
4. **Modeling**: a 6-feature baseline XGBoost model, then a tuned 14-feature model (`train_model.py`).
5. **Deployment**: an interactive Streamlit app for predictions (`app1.py`), deployed on Streamlit Community Cloud.

## Highlights

- **76,000 daily records** (synthetic Kaggle dataset) across 5 stores, 20 products and 5 categories (Jan 2022 – Jan 2024)
- **Feature engineering**: discounted price, price gap vs. competitor, month and weekday
- **Leakage check**: `Units Sold` and `Units Ordered` correlate with demand (r = 0.83 and 0.51) but aren't known in advance, so they're excluded from training
- **Hyperparameter tuning** with `RandomizedSearchCV` (3-fold CV, optimizing MAE)
- **Deployed model** in a Streamlit app that reuses the saved model and label encoders from training

## Results

Evaluated on a held-out test set of 15,200 rows:

| Model | Features | MAE | RMSE | R² |
|---|---|---|---|---|
| Baseline (`notebooks/02_baseline_model.ipynb`) | 6 | – | 35.30 | – |
| **Final (`train_model.py`)** | **14** | **20.72** | **28.46** | **0.633** |

Adding the engineered, calendar, weather, region and epidemic features cut RMSE by about 19% versus the baseline. With average demand around 104 units, the final model's typical error is about 21 units.

![Actual vs predicted](images/actual_vs_predicted.png)

## What drives demand

![Demand drivers](images/demand_drivers.png)

![Feature importance](images/feature_importance.png)

- **Epidemic periods** are the strongest signal: average demand falls from 113 to 70 units (–38%).
- **Promotions** are the biggest lever a business controls: they lift average demand from 95 to 123 units (+30%).
- **Category** matters next: groceries average 121 units, furniture 74.
- Price, discount and competitor pricing each matter much less on their own than whether a promotion is running.

## Project structure

```
├── app1.py                     # Streamlit app (entry point for deployment)
├── xgboost_demand_model.pkl    # Trained model loaded by app1.py
├── label_encoders.pkl          # Category encoder loaded by app1.py
├── app.py                      # Extended app for the 14-feature model
├── train_model.py              # 14-feature training pipeline → saves to models/
├── requirements.txt            # Pinned versions the model was saved with
├── data/
│   ├── inventory_demand_data.xlsx  # Original Excel workbook
│   └── demand_forecasting.csv      # CSV version used for analysis (76,000 rows)
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory data analysis and charts
│   └── 02_baseline_model.ipynb # First 6-feature XGBoost model
├── docs/
│   └── pipeline_walkthrough.md # Step-by-step explanation of the pipeline
├── images/                     # Charts and screenshot used in this README
└── models/                     # Created by train_model.py
```

## Run it locally

```bash
git clone https://github.com/KevinKodawa/demand-forecasting-app.git
cd demand-forecasting-app

python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt

streamlit run app1.py      # opens the app in your browser
```

To try the 14-feature model instead, run `python train_model.py` (a few minutes) and then `streamlit run app.py`.

## Dataset

**Source:** [Retail Store Inventory and Demand Forecasting](https://www.kaggle.com/datasets/atomicd/retail-store-inventory-and-demand-forecasting) on Kaggle. It's a synthetic dataset that simulates daily store operations, including an epidemic flag modeled on the COVID-19 period.

The data came as an Excel workbook (`data/inventory_demand_data.xlsx`), which was converted to `data/demand_forecasting.csv`. It has 16 columns: `Date`, `Store ID`, `Product ID`, `Category`, `Region`, `Inventory Level`, `Units Sold`, `Units Ordered`, `Price`, `Discount`, `Weather Condition`, `Promotion`, `Competitor Pricing`, `Seasonality`, `Epidemic` and the target, `Demand`. It has no missing values and no duplicate rows.

## Next steps

- **Time-based split**: train on earlier dates and test on later ones, for a more honest forecast evaluation than a random split.
- **Lag features**: rolling averages of past demand per store and product.
- **Prediction ranges**: quantile regression so the app shows a demand range, not just a single number.
- **Upgrade the live app** to the 14-feature model from `train_model.py`.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Seaborn · Streamlit
