
import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)

# Number of samples per operating condition
samples = 600

# Store all sensor readings
data = []

# Simulated pump operating conditions
conditions = {
    "Normal": [48, 1.8, 4.5, 120, 5.2, 1450],
    "Bearing Wear": [82, 7.8, 4.2, 112, 7.8, 1420],
    "Cavitation": [61, 5.6, 2.1, 72, 4.8, 1440],
    "Blockage": [74, 3.9, 6.8, 35, 8.2, 1410]
}

# Generate simulated sensor readings
for condition, values in conditions.items():

    for i in range(samples):

        temperature = np.random.normal(values[0], 4)
        vibration = np.random.normal(values[1], 0.6)
        pressure = np.random.normal(values[2], 0.4)
        flow_rate = np.random.normal(values[3], 8)
        current = np.random.normal(values[4], 0.5)
        rpm = np.random.normal(values[5], 15)

        data.append([
            round(temperature, 2),
            round(max(0, vibration), 2),
            round(max(0, pressure), 2),
            round(max(0, flow_rate), 2),
            round(max(0, current), 2),
            round(rpm, 2),
            condition
        ])

# Create the dataset
df = pd.DataFrame(data, columns=[
    "Temperature",
    "Vibration",
    "Pressure",
    "Flow_Rate",
    "Current",
    "RPM",
    "Condition"
])

# Shuffle the dataset
df = df.sample(frac=1, random_state=42)
df = df.reset_index(drop=True)

# Save the dataset as a CSV file
df.to_csv("pump_data.csv", index=False)

# Display results
print("Industrial Pump Predictive Maintenance System")
print("---------------------------------------------")
print("Dataset generated successfully!")
print("Total sensor records:", len(df))

print("\nOperating conditions:")
print(df["Condition"].value_counts())

print("\nFirst 5 sensor readings:")
print(df.head())