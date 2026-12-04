# %% [markdown]
# # Demand Forecasting - Training Pipeline
#
# Trains an XGBoost regressor on `data/demand_forecasting.csv` and saves
# the model + encoders to `models/` for use in the Streamlit app.
#
# Run cell-by-cell with the VS Code Jupyter extension (Shift+Enter on each
# `# %%` block), or run the whole file top-to-bottom as a normal script.

# %%
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['figure.figsize'] = (10, 6)
sns.set(style='whitegrid')

RANDOM_STATE = 42

# Resolve paths relative to THIS file's location, not VS Code's current
# working directory (which changes depending on how you hit Run).
# Falls back to cwd when running interactively cell-by-cell, where
# __file__ isn't always defined.
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

DATA_PATH = BASE_DIR / 'data' / 'demand_forecasting.csv'
MODEL_DIR = BASE_DIR / 'models'
MODEL_DIR.mkdir(exist_ok=True)

# %% [markdown]
# ## 1. Load & Audit

# %%
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print("\nMissing values:\n", df.isna().sum().sum(), "total")
print("\nDuplicate rows:", df.duplicated().sum())
print("\nDtypes:\n", df.dtypes)

# %%
df.describe().T

# %% [markdown]
# ## 2. Feature Engineering

# %%
df['Date'] = pd.to_datetime(df['Date'])
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['Weekday'] = df['Date'].dt.dayofweek  # 0=Mon

df['Discounted Price'] = df['Price'] * (1 - df['Discount'] / 100)
df['Price Gap vs Competitor'] = df['Price'] - df['Competitor Pricing']
df['Sell Through Rate'] = df['Units Sold'] / df['Inventory Level'].replace(0, np.nan)
df['Sell Through Rate'] = df['Sell Through Rate'].fillna(0)

print("Correlation of Demand with Units Sold:", df['Demand'].corr(df['Units Sold']))
print("Correlation of Demand with Units Ordered:", df['Demand'].corr(df['Units Ordered']))

# %% [markdown]
# ## 3. Leakage Check
#
# `Units Sold` / `Sell Through Rate` are computed FROM realized sales,
# which is downstream of / entangled with `Demand` -> excluded from X.

# %%
FEATURES_NUM = [
    'Inventory Level', 'Price', 'Discount', 'Discounted Price',
    'Competitor Pricing', 'Price Gap vs Competitor',
    'Promotion', 'Epidemic', 'Month', 'Weekday'
]
FEATURES_CAT = ['Category', 'Region', 'Weather Condition', 'Seasonality']

X = df[FEATURES_NUM + FEATURES_CAT].copy()
y = df['Demand']

label_encoders = {}
for col in FEATURES_CAT:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

# %% [markdown]
# ## 4. Quick EDA
#
# Run these individually to view each chart in VS Code's Jupyter panel.

# %%
sns.histplot(df['Demand'], bins=20, kde=True)
plt.title('Demand Distribution')
plt.show()

# %%
sns.boxplot(data=df, x='Category', y='Demand', hue='Weather Condition')
plt.title('Demand by Category and Weather')
plt.xticks(rotation=45)
plt.show()

# %%
sns.barplot(data=df, x='Promotion', y='Demand')
plt.title('Impact of Promotion on Mean Demand')
plt.show()

# %% [markdown]
# ## 5. Hyperparameter Search

# %%
param_grid = {
    'n_estimators': [200, 300, 500],
    'max_depth': [3, 4, 6, 8],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 1.0],
    'colsample_bytree': [0.7, 0.8, 1.0],
    'min_child_weight': [1, 3, 5],
}

base_model = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1)

search = RandomizedSearchCV(
    base_model,
    param_distributions=param_grid,
    n_iter=15,          # reduced for runtime; raise to 25+ for production
    cv=3,
    scoring='neg_mean_absolute_error',
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
)
search.fit(X_train, y_train)

print("Best params:", search.best_params_)
best_model = search.best_estimator_

# %% [markdown]
# ## 6. Evaluation

# %%
preds = best_model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2:   {r2:.4f}")

# %%
importances = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False)
importances.plot(kind='barh')
plt.title('Feature Importance')
plt.gca().invert_yaxis()
plt.show()
print(importances)

# %% [markdown]
# ## 7. Serialize Artifacts

# %%
with open(MODEL_DIR / 'XGBoost_demand_model.pickle', 'wb') as f:
    pickle.dump(best_model, f)
with open(MODEL_DIR / 'label_encoders.pickle', 'wb') as f:
    pickle.dump(label_encoders, f)
with open(MODEL_DIR / 'feature_columns.pickle', 'wb') as f:
    pickle.dump(list(X.columns), f)

print("Saved model, encoders, and feature column order.")
