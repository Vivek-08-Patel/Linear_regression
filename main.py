# Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("insurance_wo_preprocessing.csv")

# Show missing values
print("Missing values in each column:\n", df.isnull().sum())

# Handle missing values
df['age'] = df['age'].fillna(df['age'].mean())
df['bmi'] = df['bmi'].fillna(df['bmi'].mean())
df['smoker'] = df['smoker'].fillna(df['smoker'].mode()[0])

# Encode categorical variables
df = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)

# --------------------------------
# Exploratory Data Analysis (EDA)
# --------------------------------

cols = ['age','bmi','children','expenses']

for col in cols:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()

# --------------------------------
# Boxplot with IQR bounds
# --------------------------------

for col in cols:
    plt.figure()
    sns.boxplot(x=df[col], color='lightblue')

    mean_val = df[col].mean()
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)

    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    plt.axvline(mean_val, color='blue', linestyle='--', label="Mean")
    plt.axvline(lower, color='green', linestyle='--', label="Lower Bound")
    plt.axvline(upper, color='red', linestyle='--', label="Upper Bound")

    plt.title(f"Boxplot of {col}")
    plt.legend()
    plt.show()

# --------------------------------
# Correlation Matrix
# --------------------------------

correlation_matrix = df.corr()

fig = px.imshow(
    correlation_matrix,
    text_auto=True,
    title="Correlation Matrix",
    color_continuous_scale="RdBu"
)

fig.show()

# --------------------------------
# Model Training
# --------------------------------

X = df.drop('expenses', axis=1)
y = df['expenses']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation metrics
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("R2 Score:", r2)
print("RMSE:", rmse)

# --------------------------------
# Actual vs Predicted Plot
# --------------------------------

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Expenses")
plt.ylabel("Predicted Expenses")
plt.title("Actual vs Predicted Medical Expenses")

plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color='red', linestyle='--')

plt.show()

# --------------------------------
# Residual Plot
# --------------------------------

residuals = y_test - y_pred

plt.scatter(y_pred, residuals, color='orange')
plt.axhline(0, color='red', linestyle='--')
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

# --------------------------------
# Histogram of Residuals
# --------------------------------

plt.hist(residuals, bins=30, color='purple')
plt.title("Histogram of Residuals")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.show()