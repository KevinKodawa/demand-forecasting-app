# Building a Product Demand Forecasting Pipeline (XGBoost + Streamlit)

A step-by-step walkthrough of the pipeline in `train_model.py` and `app.py`,
run against `data/demand_forecasting.csv` (76,000 rows, 16 columns, no missing
values, no duplicates). Every number below comes from running the pipeline.

---

## Step 1 — Environment Setup

Install the required libraries:

```bash
pip install -r requirements.txt
```

Set consistent plotting defaults for any diagnostic charts:

```python
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['figure.figsize'] = (10, 6)
sns.set(style='whitegrid')
```

---

## Step 2 — Load and Audit the Data

```python
import pandas as pd
df = pd.read_csv('data/demand_forecasting.csv')

print(df.shape)                      # (76000, 16)
print(df.isna().sum())               # 0 missing values across all columns
print(df.duplicated().sum())         # 0 duplicate rows
print(df.dtypes)
```

**What the audit found:**
- 16 columns: `Date, Store ID, Product ID, Category, Region, Inventory Level,
  Units Sold, Units Ordered, Price, Discount, Weather Condition, Promotion,
  Competitor Pricing, Seasonality, Epidemic, Demand`
- Clean data: zero nulls, zero duplicate rows — no imputation needed.
- `Category` has 5 levels (Groceries dominates at 30,400 rows / 40%), `Region`
  has 4 levels, `Weather Condition` has 4, `Seasonality` has 4.
- `Demand` ranges roughly 4–430 units with a mean of ~104.

Always eyeball ranges with `df.describe().T` — this is what catches a
negative price or an inventory level of 0 before it corrupts training.

---

## Step 3 — Feature Engineering

```python
df['Date'] = pd.to_datetime(df['Date'])
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['Weekday'] = df['Date'].dt.dayofweek

df['Discounted Price'] = df['Price'] * (1 - df['Discount'] / 100)
df['Price Gap vs Competitor'] = df['Price'] - df['Competitor Pricing']
df['Sell Through Rate'] = df['Units Sold'] / df['Inventory Level'].replace(0, 1)
```

**Why each feature earns its place:**
- `Discounted Price` — lets the model learn elasticity against the price a
  customer actually pays, not the list price.
- `Price Gap vs Competitor` — relative pricing is often more predictive than
  absolute price; a $65 item can be cheap or expensive depending on context.
- `Weekday` / `Month` — captures weekly and seasonal rhythm beyond the
  `Seasonality` label already in the data.
- `Sell Through Rate` — useful for EDA (stock velocity) but **excluded from
  training**, see the leakage note below.

### Leakage check (important)

`Units Sold` correlates with `Demand` at **r = 0.83**, and `Units Ordered`
at **r = 0.51**, in this dataset. Both are downstream of/entangled with the
target. If you feed either into the model, you'll get an artificially low
error at training time that won't hold up on truly unseen, future data
(where you don't yet know units sold). **Exclude `Units Sold`, `Units
Ordered`, and `Sell Through Rate` from the feature set.**

---

## Step 4 — Exploratory Data Analysis

A few real patterns confirmed in the data:

| Dimension | Finding |
|---|---|
| Promotion | Mean demand jumps from **95.0** (no promo) to **123.3** (promo active) |
| Epidemic | Mean demand drops from **112.9** (normal) to **70.2** (epidemic) |
| Category | Groceries highest (**121.0** avg), Furniture lowest (**73.6** avg) |

```python
sns.histplot(df['Demand'], bins=20, kde=True)
sns.boxplot(data=df, x='Category', y='Demand', hue='Weather Condition')
sns.barplot(data=df, x='Promotion', y='Demand')
```

Use these charts to sanity-check that engineered features and raw
categoricals actually separate high- and low-demand periods before you
spend compute on hyperparameter search.

---

## Step 5 — Encode Categoricals and Split

```python
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

FEATURES_NUM = ['Inventory Level', 'Price', 'Discount', 'Discounted Price',
                 'Competitor Pricing', 'Price Gap vs Competitor',
                 'Promotion', 'Epidemic', 'Month', 'Weekday']
FEATURES_CAT = ['Category', 'Region', 'Weather Condition', 'Seasonality']

X = df[FEATURES_NUM + FEATURES_CAT].copy()
y = df['Demand']

label_encoders = {}
for col in FEATURES_CAT:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le   # save — you'll need these at inference time

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

XGBoost is tree-based, so no feature scaling is required — one less
artifact to serialize and keep in sync at deployment time.

---

## Step 6 — Hyperparameter Search

```python
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBRegressor

param_grid = {
    'n_estimators': [200, 300, 500],
    'max_depth': [3, 4, 6, 8],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 1.0],
    'colsample_bytree': [0.7, 0.8, 1.0],
    'min_child_weight': [1, 3, 5],
}

search = RandomizedSearchCV(
    XGBRegressor(random_state=42, n_jobs=-1),
    param_distributions=param_grid,
    n_iter=25, cv=3,
    scoring='neg_mean_absolute_error',
    random_state=42, n_jobs=-1,
)
search.fit(X_train, y_train)
best_model = search.best_estimator_
```

**Best parameters found:** `subsample=1.0, n_estimators=300,
min_child_weight=5, max_depth=8, learning_rate=0.1, colsample_bytree=0.8`

---

## Step 7 — Evaluate

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

preds = best_model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)
```

**Actual held-out performance (15,200 test rows):**

| Metric | Value |
|---|---|
| MAE | 20.72 units |
| RMSE | 28.46 units |
| R² | 0.633 |

Against a mean demand of ~104 units, an MAE of ~21 units is roughly 20%
relative error — a reasonable baseline, with headroom for improvement
(see "Next Steps" below).

**Feature importance, ranked (from the trained model):**

1. `Epidemic` — 0.345
2. `Promotion` — 0.248
3. `Category` — 0.168
4. `Discount` — 0.044
5. `Price` — 0.038
6. `Weather Condition` — 0.034
7. `Region` — 0.027
8. `Competitor Pricing` — 0.019
9. `Seasonality` — 0.019
10. `Discounted Price` — 0.018
11. `Month` — 0.017
12. `Inventory Level` — 0.010
13. `Price Gap vs Competitor` — 0.007
14. `Weekday` — 0.006

Two takeaways worth flagging to stakeholders: (1) `Epidemic` status swamps
everything else — demand planning during disruption events should treat
that flag as the dominant signal, not a footnote; (2) `Promotion` is the
second-largest lever and clearly actionable, while raw `Price` and
`Discount` individually matter much less than whether a promotion is
active at all.

---

## Step 8 — Serialize the Artifacts

```python
import pickle

with open('models/XGBoost_demand_model.pickle', 'wb') as f:
    pickle.dump(best_model, f)
with open('models/label_encoders.pickle', 'wb') as f:
    pickle.dump(label_encoders, f)
with open('models/feature_columns.pickle', 'wb') as f:
    pickle.dump(list(X.columns), f)   # locks in column order for inference
```

Saving the exact feature column order matters — XGBoost will happily
predict on a misordered DataFrame and give you a silently wrong number.

---

## Step 9 — Deploy with Streamlit

Key implementation points for `app.py`:

- `@st.cache_resource` on the loader function so the ~MB-scale pickle
  files load once per session, not on every widget interaction.
- Rebuild the *exact same* engineered features (`Discounted Price`,
  `Price Gap vs Competitor`) inside the app before calling `.predict()`.
- Reuse the saved `LabelEncoder` objects — don't refit them on new input,
  or the category-to-integer mapping will drift from what the model
  learned.
- Reindex the input DataFrame to `feature_columns.pickle` right before
  prediction, to guarantee column order matches training.

Run it with:

```bash
streamlit run app.py
```

---

## Next Steps to Improve Accuracy

- **Time-based split instead of random split** — with a `Date` column this
  granular, a random 80/20 split lets the model "see the future" during
  training. A chronological split (train on earlier dates, test on later
  ones) gives a more honest read on forecasting performance.
- **Store/Product-level lag features** — rolling averages of past demand
  per `Store ID` + `Product ID` are typically the single biggest lift in
  retail demand models, and this dataset has the granularity to support it.
- **Interaction terms** — `Promotion × Category` or `Epidemic × Category`,
  given how much those two features already dominate importance.
- **Confidence intervals** — swap the point-estimate model for XGBoost's
  quantile regression (or a wrapper like `mapie`) so the dashboard can show
  a demand *range* rather than a single number, which is usually more
  useful for inventory buffer decisions.
