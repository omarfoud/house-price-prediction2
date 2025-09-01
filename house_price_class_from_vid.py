import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn import metrics

housing = pd.read_csv("housing.csv")
column_names = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS',
    'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV'
]
housing = pd.read_csv(
    "housing.csv",
    delim_whitespace=True,
    names=column_names,     
)  
print(housing.head())
print(housing.isnull().sum())
print(housing.shape)
corr = housing.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(
    corr,
    cbar=True,
    square=True,
    fmt=".1f",
    annot=True,
    annot_kws={"size": 8},
    cmap="Blues"
)   
plt.show()

X = housing.drop("MEDV", axis=1)
y = housing["MEDV"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)
model = XGBRegressor()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


print("\n=== Model Evaluation ===")
print(f"RMSE: {np.sqrt(metrics.mean_squared_error(y_test, y_pred)):.2f}")
print(f"MAE: {metrics.mean_absolute_error(y_test, y_pred):.2f}")
print(f"R2 Score: {metrics.r2_score(y_test, y_pred):.2f}")

