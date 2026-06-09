

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
# reading
df= pd.read_csv("student_data.csv")
print(df)
# preprocessing
df = pd.get_dummies(df, drop_first=True)
# separating input and output
# X=df.drop("G1",axis=1)
# X=X.drop("G2",axis=1)
X=df.drop("G3",axis=1)
Y=df["G3"]


x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

model=LinearRegression()
model.fit(x_train,y_train)

y_prediction=model.predict(x_test)

mae=mean_absolute_error(y_test,y_prediction)
r2=r2_score(y_test,y_prediction)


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






