# Step 1: Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

import pickle

# Step 2: Load dataset
df = pd.read_csv("StudentsPerformance.csv")

print("First 5 rows:")
print(df.head())

# Step 3: Preprocessing (convert text to numbers)
df = pd.get_dummies(df, drop_first=True)

print("\nAfter encoding:")
print(df.head())

# Step 4: Define input (X) and output (y)
X = df.drop("math score", axis=1)
y = df["math score"]

# Step 5: Split data (Train & Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Predict
y_pred = model.predict(X_test)

# Step 8: Evaluate
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("MAE:", mae)
print("R2 Score:", r2)

# Step 9: Save model
with open("student_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\nModel saved successfully!")

# Step 10: Test with custom input
# (IMPORTANT: order should match X columns)

sample_input = X.iloc[0].values.reshape(1, -1)
prediction = model.predict(sample_input)

print("\nSample Prediction:", prediction[0])
