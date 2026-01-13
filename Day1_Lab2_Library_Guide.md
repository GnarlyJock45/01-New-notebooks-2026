# Machine Learning Lab: Library Deep Dive

This guide explains all external libraries and their functions used in the **"Predicting Used Cars Prices"** lab notebook.

---

## Table of Contents

1. [NumPy](#1-numpy-numpy)
2. [Pandas](#2-pandas-pandas)
3. [Matplotlib](#3-matplotlib-matplotlibpyplot)
4. [Scikit-Learn](#4-scikit-learn-sklearn)
   - [Train-Test Split](#41-train-test-split)
   - [K-Fold Cross-Validation](#42-k-fold-cross-validation)
   - [StandardScaler](#43-standardscaler-feature-scaling)
   - [LabelEncoder](#44-labelencoder-categorical--numeric)
   - [RandomForestRegressor](#45-randomforestregressor)
   - [Evaluation Metrics](#46-evaluation-metrics)
5. [KaggleHub](#5-kagglehub-kagglehub)
6. [OS Module](#6-os-module-os)
7. [Warnings Module](#7-warnings-module)
8. [Quick Reference: The ML Pipeline](#quick-reference-the-ml-pipeline)
9. [Common Patterns to Remember](#common-patterns-to-remember)

---

## 1. NumPy (`numpy`)

**Purpose:** Numerical computing library for working with arrays and mathematical operations.

```python
import numpy as np
```

### Functions Used

| Function | Syntax | What It Does |
|----------|--------|--------------|
| `np.sqrt()` | `np.sqrt(value)` | Computes square root. Used for RMSE: `np.sqrt(mean_squared_error(...))` |
| `np.array()` | `np.array(list)` | Converts lists to NumPy arrays for efficient numerical operations |

### Why NumPy?

- Pandas and sklearn return NumPy arrays
- NumPy operations are **vectorized** (fast) compared to Python loops
- Foundation for scientific computing in Python

### Example

```python
# Calculate RMSE from MSE
mse = 100
rmse = np.sqrt(mse)  # Returns 10.0

# Convert list to array
scores = np.array([0.85, 0.87, 0.82])
print(scores.mean())  # 0.8466...
```

---

## 2. Pandas (`pandas`)

**Purpose:** Data manipulation and analysis library. Think of it as "Excel for Python."

```python
import pandas as pd
```

### Core Data Structures

| Structure | Description | Example |
|-----------|-------------|---------|
| `DataFrame` | 2D table with rows and columns (like a spreadsheet) | `pd.DataFrame({'col1': [1,2], 'col2': [3,4]})` |
| `Series` | 1D array with labels (single column) | `df['price']` |

### Reading Data

```python
df_cars = pd.read_csv(cars_path)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `filepath` | required | Path to CSV file |
| `sep` | `','` | Column delimiter |
| `header` | `0` | Row number for column names |
| `index_col` | `None` | Column to use as index |

### Inspecting Data

```python
df_cars.head()        # First 5 rows (use head(10) for 10 rows)
df_cars.tail()        # Last 5 rows
df_cars.info()        # Column names, types, non-null counts, memory usage
df_cars.describe()    # Statistics: count, mean, std, min, 25%, 50%, 75%, max
df_cars.shape         # (rows, columns) tuple
df_cars.columns       # List of column names
df_cars.dtypes        # Data type of each column
```

### Missing Values

```python
# Detect missing values
df_cars.isnull().sum()              # Count NaN per column
df_cars.isnull().sum().sum()        # Total NaN in entire DataFrame

# Remove missing values
df_cars.dropna()                     # Drop ALL rows with ANY NaN
df_cars.dropna(subset=['price'])     # Drop rows where 'price' is NaN

# Fill missing values
df_clean[col].fillna('unknown')           # Replace NaN with string
df_clean[col].fillna(0)                   # Replace NaN with number
df_clean[col].fillna(df[col].mean())      # Replace with column mean
df_clean[col].fillna(df[col].median())    # Replace with column median
df_clean[col].fillna(df[col].mode()[0])   # Replace with most frequent value
```

| Method | Syntax | Behavior |
|--------|--------|----------|
| `dropna()` | `df.dropna(subset=['col'])` | Removes rows with NaN in specified columns |
| `fillna()` | `df['col'].fillna(value)` | Replaces NaN with given value |
| `isnull()` | `df.isnull()` | Returns boolean DataFrame (True = NaN) |
| `mode()` | `df['col'].mode()[0]` | Returns most frequent value (use `[0]` because it returns a Series) |

### Selecting & Copying Data

```python
# Select single column (returns Series)
prices = df_cars['price']

# Select multiple columns (returns DataFrame)
subset = df_cars[['price', 'year', 'odometer']]

# Select and copy (IMPORTANT!)
df_clean = df_cars[cols].copy()
```

> **Why `.copy()`?** Without it, `df_clean` would be a "view" of `df_cars`, and changes would affect both DataFrames.

### Value Counts

```python
df_cars['condition'].value_counts()
```

**Returns:** Series with unique values as index and their counts as values (sorted descending by default)

```
excellent    70000
good         50000
fair         30000
...
```

### Creating New Columns (Feature Engineering)

```python
# Simple calculation
df_clean['age'] = 2026 - df_clean['year']

# Column arithmetic
df_clean['miles_per_year'] = df_clean['odometer'] / df_clean['age']

# Interaction features
df_clean['age_x_miles'] = df_clean['age'] * df_clean['miles_per_year']
```

> These are **vectorized operations**: they apply to the entire column at once (no loops needed).

### Type Conversion

```python
df_clean[col].astype(str)    # Convert to string
df_clean[col].astype(int)    # Convert to integer
df_clean[col].astype(float)  # Convert to float
```

---

## 3. Matplotlib (`matplotlib.pyplot`)

**Purpose:** Visualization library for creating charts and plots.

```python
import matplotlib.pyplot as plt
```

### The Basic Pattern: Create → Customize → Show

```python
plt.figure(figsize=(10, 5))   # 1. Create canvas (width, height in inches)
plt.hist(data, bins=50)       # 2. Draw the plot
plt.title('My Title')         # 3. Add title
plt.xlabel('X Label')         # 4. Add x-axis label
plt.ylabel('Y Label')         # 5. Add y-axis label
plt.show()                    # 6. Display the plot
```

### Plot Types Used

| Function | Syntax | Use Case |
|----------|--------|----------|
| `plt.hist()` | `plt.hist(data, bins=50, edgecolor='black')` | Histograms for continuous distributions |
| `plt.bar()` | `plt.bar(x, height, color='coral')` | Vertical bar charts for categories |
| `plt.barh()` | `plt.barh(y, width, color='purple')` | Horizontal bar charts |

### Histogram Parameters

```python
plt.hist(
    df['price'].dropna(),  # Data (drop NaN first!)
    bins=50,               # Number of bars/buckets
    edgecolor='black',     # Border color of bars
    color='green'          # Fill color of bars
)
```

### Bar Chart Parameters

```python
plt.bar(
    condition_counts.index,   # X-axis categories
    condition_counts.values,  # Heights
    color='coral'             # Bar color
)
```

### Customization Functions

```python
plt.figure(figsize=(10, 5))      # Set figure size (width, height)
plt.title('Chart Title')          # Add title
plt.xlabel('X Axis Label')        # X-axis label
plt.ylabel('Y Axis Label')        # Y-axis label
plt.xticks(rotation=45)           # Rotate x-axis labels 45 degrees
plt.gca().invert_yaxis()          # Flip y-axis (for horizontal bar charts)
plt.show()                        # Display the plot
```

### Complete Example

```python
# Histogram of price distribution
plt.figure(figsize=(10, 5))
plt.hist(df_cars['price'].dropna(), bins=50, edgecolor='black', color='steelblue')
plt.title('Price Distribution')
plt.xlabel('Price ($)')
plt.ylabel('Frequency')
plt.show()
```

---

## 4. Scikit-Learn (`sklearn`)

**Purpose:** Machine learning library with preprocessing, models, and evaluation tools.

### 4.1 Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,              # Features (DataFrame or array)
    y,              # Target variable
    test_size=0.2,  # 20% for testing, 80% for training
    random_state=42 # Seed for reproducibility
)
```

| Parameter | Description |
|-----------|-------------|
| `X` | Feature matrix (independent variables) |
| `y` | Target vector (dependent variable) |
| `test_size` | Fraction for test set (0.2 = 20%) |
| `random_state` | Random seed for reproducible splits |

**Why split?** Train on one portion, test on unseen data to check if model generalizes.

```
Original Data (100%)
├── Training Set (80%) → Used to train the model
└── Test Set (20%)     → Used to evaluate performance
```

---

### 4.2 K-Fold Cross-Validation

```python
from sklearn.model_selection import KFold

kfold = KFold(
    n_splits=5,      # Divide data into 5 equal parts
    shuffle=True,    # Shuffle before splitting
    random_state=42  # Reproducibility
)

for train_idx, val_idx in kfold.split(X_train_scaled):
    X_fold_train = X_train_scaled[train_idx]  # 4/5 of data (training)
    X_fold_val = X_train_scaled[val_idx]      # 1/5 of data (validation)

    # Train and evaluate on each fold
    model.fit(X_fold_train, y_fold_train)
    y_pred = model.predict(X_fold_val)
```

**How it works (5-Fold example):**

```
Fold 1: [VAL ][TRAIN][TRAIN][TRAIN][TRAIN]  → Evaluate
Fold 2: [TRAIN][VAL ][TRAIN][TRAIN][TRAIN]  → Evaluate
Fold 3: [TRAIN][TRAIN][VAL ][TRAIN][TRAIN]  → Evaluate
Fold 4: [TRAIN][TRAIN][TRAIN][VAL ][TRAIN]  → Evaluate
Fold 5: [TRAIN][TRAIN][TRAIN][TRAIN][VAL ]  → Evaluate
                                              ↓
                                        Average scores
```

**Why K-Fold?** More robust performance estimate than a single train-test split.

---

### 4.3 StandardScaler (Feature Scaling)

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # Fit + Transform
X_test_scaled = scaler.transform(X_test)        # Transform only!
```

**Formula:** `z = (x - mean) / std`

This converts features to have **mean = 0** and **standard deviation = 1**.

| Method | What It Does |
|--------|--------------|
| `fit()` | Calculate mean and std from data |
| `transform()` | Apply the formula using stored mean/std |
| `fit_transform()` | Do both in one step |

**Before Scaling:**
```
odometer:  [50000, 100000, 150000]  (range: 50k-150k)
year:      [2010, 2015, 2020]       (range: 2010-2020)
```

**After Scaling:**
```
odometer:  [-1.22, 0.0, 1.22]       (mean=0, std=1)
year:      [-1.22, 0.0, 1.22]       (mean=0, std=1)
```

> ⚠️ **Critical Rule:** Only `fit` on training data! Using `fit` on test data causes **data leakage**.

```python
# CORRECT
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# WRONG - Data leakage!
scaler.fit(X_test)  # Never do this!
```

---

### 4.4 LabelEncoder (Categorical → Numeric)

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df_clean['manufacturer'] = le.fit_transform(df_clean['manufacturer'].astype(str))
```

**What it does:** Converts text categories to integers.

```
Before: ['ford', 'toyota', 'honda', 'ford', 'toyota']
After:  [0, 2, 1, 0, 2]  (alphabetical order: ford=0, honda=1, toyota=2)
```

| Method | Description |
|--------|-------------|
| `fit()` | Learn the unique categories |
| `transform()` | Convert categories to integers |
| `fit_transform()` | Do both in one step |
| `inverse_transform()` | Convert integers back to categories |

**When to use:**
- ✅ Tree-based models (Random Forest, XGBoost) - LabelEncoder works fine
- ⚠️ Linear models - Use `OneHotEncoder` instead (creates binary columns)

---

### 4.5 RandomForestRegressor

```python
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=100,  # Number of trees in the forest
    max_depth=20,      # Maximum depth of each tree
    random_state=42,   # Reproducibility
    n_jobs=-1          # Use all CPU cores
)

model.fit(X_train_scaled, y_train)     # Train
y_pred = model.predict(X_test_scaled)  # Predict
```

**Key Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_estimators` | 100 | Number of trees. More = better accuracy but slower |
| `max_depth` | None | Max tree depth. Limits complexity to prevent overfitting |
| `min_samples_split` | 2 | Min samples to split a node |
| `min_samples_leaf` | 1 | Min samples in a leaf node |
| `random_state` | None | Random seed for reproducibility |
| `n_jobs` | None | CPU cores to use (-1 = all cores) |

**How Random Forest Works:**
1. Create many decision trees (each trained on random subset of data)
2. Each tree makes a prediction
3. Average all predictions (regression) or vote (classification)

**Feature Importance:**

```python
importances = model.feature_importances_  # Array of importance scores
# Scores sum to 1.0, higher = more important
```

---

### 4.6 Evaluation Metrics

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
```

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **MAE** | `mean(\|actual - predicted\|)` | Average error in original units (dollars) |
| **MSE** | `mean((actual - predicted)²)` | Penalizes large errors more heavily |
| **RMSE** | `sqrt(MSE)` | Same unit as target, sensitive to outliers |

**Example:**
```
Actual:    [100, 200, 300]
Predicted: [110, 190, 320]
Errors:    [10, 10, 20]

MAE  = (10 + 10 + 20) / 3 = 13.33
MSE  = (100 + 100 + 400) / 3 = 200
RMSE = sqrt(200) = 14.14
```

**Which to use?**
- **MAE**: When all errors are equally bad
- **RMSE**: When large errors are particularly bad (penalizes outliers)

---

## 5. KaggleHub (`kagglehub`)

**Purpose:** Download Kaggle datasets directly in Python code.

```python
import kagglehub

path = kagglehub.dataset_download("austinreese/craigslist-carstrucks-data")
print(path)  # Local path to downloaded files
```

**Syntax:** `kagglehub.dataset_download("username/dataset-name")`

**Requirements:**
- Kaggle API credentials configured (`~/.kaggle/kaggle.json`)
- Or running in Kaggle/Colab environment

---

## 6. OS Module (`os`)

**Purpose:** Operating system interactions (paths, files, directories).

```python
import os

# Join path components safely (handles / vs \ across OS)
cars_path = os.path.join(path, 'vehicles.csv')

# Other useful functions
os.getcwd()              # Get current working directory
os.listdir(path)         # List files in directory
os.path.exists(path)     # Check if path exists
os.path.isfile(path)     # Check if it's a file
os.path.isdir(path)      # Check if it's a directory
```

**Why `os.path.join()`?**
- Windows uses `\` as separator
- Linux/Mac use `/` as separator
- `os.path.join()` automatically uses the correct one

---

## 7. Warnings Module

```python
import warnings
warnings.filterwarnings('ignore')
```

**Purpose:** Suppress warning messages during execution.

> ⚠️ Use cautiously—warnings often indicate real issues that should be addressed.

---

## Quick Reference: The ML Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│  1. LOAD DATA                                               │
│     pd.read_csv() → DataFrame                               │
├─────────────────────────────────────────────────────────────┤
│  2. EXPLORE (EDA)                                           │
│     .info(), .describe(), .value_counts()                   │
│     plt.hist(), plt.bar()                                   │
├─────────────────────────────────────────────────────────────┤
│  3. CLEAN                                                   │
│     .dropna(), .fillna()                                    │
├─────────────────────────────────────────────────────────────┤
│  4. ENCODE                                                  │
│     LabelEncoder().fit_transform()                          │
├─────────────────────────────────────────────────────────────┤
│  5. ENGINEER FEATURES                                       │
│     df['new_col'] = df['col1'] / df['col2']                │
├─────────────────────────────────────────────────────────────┤
│  6. SPLIT                                                   │
│     train_test_split(X, y, test_size=0.2)                  │
├─────────────────────────────────────────────────────────────┤
│  7. SCALE                                                   │
│     StandardScaler().fit_transform() / .transform()         │
├─────────────────────────────────────────────────────────────┤
│  8. TRAIN                                                   │
│     model.fit(X_train, y_train)                            │
├─────────────────────────────────────────────────────────────┤
│  9. PREDICT                                                 │
│     model.predict(X_test)                                   │
├─────────────────────────────────────────────────────────────┤
│  10. EVALUATE                                               │
│      mean_absolute_error(), mean_squared_error()            │
│      KFold cross-validation                                 │
└─────────────────────────────────────────────────────────────┘
```

---

## Common Patterns to Remember

### Pattern 1: Fit on Train, Transform on Both

```python
# StandardScaler
scaler = StandardScaler()
scaler.fit(X_train)                    # Learn from training data ONLY
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Apply same transformation
```

### Pattern 2: Pandas Chaining

```python
# Calculate missing percentage, sorted
missing_pct = (
    df.isnull().sum() / len(df) * 100
).sort_values(ascending=False)
```

### Pattern 3: Loop Through Columns

```python
# Fill missing values in multiple columns
categorical_cols = ['manufacturer', 'condition', 'fuel', 'transmission']
for col in categorical_cols:
    df[col] = df[col].fillna('unknown')
```

### Pattern 4: Encode Multiple Columns

```python
# Label encode multiple categorical columns
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
```

### Pattern 5: K-Fold with Metric Collection

```python
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
scores = []

for train_idx, val_idx in kfold.split(X):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    scores.append(mean_absolute_error(y_val, y_pred))

print(f"Average MAE: {np.mean(scores):.2f}")
```

---

## Summary Table: All Imports

| Library | Import | Primary Use |
|---------|--------|-------------|
| NumPy | `import numpy as np` | Numerical operations, arrays |
| Pandas | `import pandas as pd` | Data manipulation, DataFrames |
| Matplotlib | `import matplotlib.pyplot as plt` | Visualization |
| train_test_split | `from sklearn.model_selection import train_test_split` | Split data |
| KFold | `from sklearn.model_selection import KFold` | Cross-validation |
| StandardScaler | `from sklearn.preprocessing import StandardScaler` | Feature scaling |
| LabelEncoder | `from sklearn.preprocessing import LabelEncoder` | Encode categories |
| RandomForestRegressor | `from sklearn.ensemble import RandomForestRegressor` | ML model |
| Metrics | `from sklearn.metrics import mean_absolute_error, mean_squared_error` | Evaluation |
| KaggleHub | `import kagglehub` | Download datasets |
| OS | `import os` | File paths |

---

*Guide generated for Day 1 Lab 2: EDA & Data Preprocessing*
