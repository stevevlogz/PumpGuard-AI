
import pandas as pd
import joblib
import math

# Load trained machine learning model
model = joblib.load("pump_model.pkl")

# Sensor parameters
features = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Flow_Rate",
    "Current",
    "RPM"
]

# Maintenance recommendations
recommendations = {
    "Normal": "Continue routine monitoring.",
    "Bearing Wear": "Inspect bearings and lubrication.",
    "Cavitation": "Inspect suction pressure and inlet conditions.",
    "Blockage": "Inspect discharge piping and valves."
}

print("=" * 55)
print("INDUSTRIAL PUMP FAULT DETECTION SYSTEM")
print("=" * 55)

while True:

    print("\nEnter pump sensor readings:")

    try:
        temperature = float(input("Temperature (C): "))
        vibration = float(input("Vibration (mm/s): "))
        pressure = float(input("Pressure (bar): "))
        flow = float(input("Flow Rate (L/min): "))
        current = float(input("Motor Current (A): "))
        rpm = float(input("Motor Speed (RPM): "))

        readings = [
            temperature,
            vibration,
            pressure,
            flow,
            current,
            rpm
        ]

        if not all(math.isfinite(v) and v >= 0
                   for v in readings):
            print("Enter valid non-negative readings.")
            continue

    except ValueError:
        print("Please enter valid numerical values.")
        continue

    # Prepare input data
    sensor_data = pd.DataFrame(
        [readings],
        columns=features
    )

    # Predict pump condition
    prediction = model.predict(sensor_data)[0]

    # Calculate classification confidence
    probabilities = model.predict_proba(sensor_data)[0]
    confidence = max(probabilities) * 100

    # Display diagnostic report
    print("\n" + "=" * 55)
    print("PUMP DIAGNOSTIC REPORT")
    print("=" * 55)

    print("Predicted Condition:", prediction)
    print("Model Confidence:", round(confidence, 2), "%")

    if prediction == "Normal":
        print("Status: HEALTHY")
    else:
        print("Status: FAULT SUSPECTED")

    print("Recommendation:",
          recommendations[prediction])

    print("\nClassification probabilities:")

    for condition, probability in zip(
        model.classes_, probabilities
    ):
        print(condition, ":",
              round(probability * 100, 2), "%")

    print("\nSimulation only - not a validated diagnosis.")

    again = input("\nTest another reading? (y/n): ")

    if again.lower() != "y":
        print("Monitoring system stopped.")
        break