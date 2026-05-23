import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

data = pd.read_csv("data/sales_data.csv")

print("========== DATASET ==========")
print(data)

X = data[['Month']]
y = data['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")
print(f"Mean Absolute Error : {mae:.2f}")
print(f"R2 Score            : {r2:.2f}")

future_months = np.array([[13], [14], [15], [16]])

future_predictions = model.predict(future_months)

print("\n========== FUTURE SALES PREDICTIONS ==========")

for month, prediction in zip(future_months, future_predictions):
    print(f"Month {month[0]} --> Predicted Sales = {prediction:.2f}")

plt.figure(figsize=(10, 6))

plt.scatter(
    X,
    y,
    label="Actual Sales"
)

plt.plot(
    X,
    model.predict(X),
    linewidth=2,
    label="Regression Line"
)

plt.scatter(
    future_months,
    future_predictions,
    label="Future Predictions"
)

plt.title("Predictive Analytics Using Historical Data")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()

plt.savefig("outputs/prediction_graph.png")

plt.show()

forecast_df = pd.DataFrame({
    'Future Month': future_months.flatten(),
    'Predicted Sales': future_predictions
})

forecast_df.to_csv(
    "outputs/forecast_results.csv",
    index=False
)

print("\nPrediction graph saved successfully.")
print("Forecast results CSV saved successfully.")