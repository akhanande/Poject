# ============================================
# TASK 4: Sales Prediction using Python
# ============================================

print("Program started successfully...\n")

# STEP 1: Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# STEP 2: Load the dataset
data = pd.read_csv("advertising.csv")

# STEP 3: Remove unnecessary index column
if 'Unnamed: 0' in data.columns:
    data = data.drop(columns=['Unnamed: 0'])

print("First 5 rows of dataset:")
print(data.head())


# STEP 4: Dataset information
print("\nDataset Information:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())


# STEP 5: Data Visualization
print("\nShowing data relationship graphs...")
sns.pairplot(data)
plt.show()


# STEP 6: Feature selection
X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']


# STEP 7: Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# STEP 8: Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)


# STEP 9: Predict sales
y_pred = model.predict(X_test)


# STEP 10: Model evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("Mean Squared Error (MSE):", mse)
print("R2 Score:", r2)


# STEP 11: Advertising impact analysis
impact = pd.DataFrame({
    'Advertising Platform': X.columns,
    'Impact on Sales': model.coef_
})

print("\nImpact of Advertising on Sales:")
print(impact)


# STEP 12: Predict future sales
future_ads = pd.DataFrame({
    'TV': [200],
    'Radio': [40],
    'Newspaper': [30]
})

future_sales = model.predict(future_ads)

print("\nFuture Sales Prediction:")
print("Predicted Sales:", future_sales)


# STEP 13: Visualization - Actual vs Predicted Sales
print("\nShowing Actual vs Predicted Sales graph...")
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabe
