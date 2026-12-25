
import pandas as pd
import joblib
import os
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load the pump sensor dataset
df = pd.read_csv("pump_data.csv")

# Input sensor parameters
features = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Flow_Rate",
    "Current",
    "RPM"
]

X = df[features]

# Target output
y = df["Condition"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("INDUSTRIAL PUMP MACHINE LEARNING SYSTEM")
print("---------------------------------------")
print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
print("\nTraining machine learning model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:",
      round(accuracy * 100, 2), "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save trained model
joblib.dump(model, "pump_model.pkl")

print("Model saved as pump_model.pkl")

# Create graphs folder
os.makedirs("graphs", exist_ok=True)

# Generate confusion matrix
labels = model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

fig = px.imshow(
    cm,
    x=labels,
    y=labels,
    text_auto=True,
    color_continuous_scale="Blues",
    labels={
        "x": "Predicted Condition",
        "y": "Actual Condition",
        "color": "Samples"
    },
    title="Pump Fault Classification - Confusion Matrix",
    template="plotly_dark"
)

fig.write_html("graphs/Confusion_Matrix.html")

# Calculate feature importance
importance = pd.DataFrame({
    "Sensor": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=True
)

# Generate feature importance graph
fig2 = px.bar(
    importance,
    x="Importance",
    y="Sensor",
    orientation="h",
    title="Sensor Importance in Pump Fault Detection",
    template="plotly_dark",
    color="Importance",
    color_continuous_scale="Viridis"
)

fig2.write_html("graphs/Feature_Importance.html")

print("\nMachine learning analysis completed!")

# Display both graphs
fig.show()
fig2.show()
