
import pandas as pd
import plotly.express as px
import os

# Load the pump sensor dataset
df = pd.read_csv("pump_data.csv")

# Create a folder to store graphs
os.makedirs("graphs", exist_ok=True)

print("INDUSTRIAL PUMP DATA ANALYSIS")
print("--------------------------------")

# Display dataset information
print("\nTotal records:", len(df))

# Calculate average sensor readings
print("\nAverage readings for each condition:")

summary = df.groupby("Condition").mean(numeric_only=True)
print(summary.round(2))

# Sensor parameters and their units
sensors = {
    "Temperature": "Temperature (°C)",
    "Vibration": "Vibration (mm/s)",
    "Pressure": "Pressure (bar)",
    "Flow_Rate": "Flow Rate (L/min)",
    "Current": "Motor Current (A)",
    "RPM": "Motor Speed (RPM)"
}

# Colours for each operating condition
colours = {
    "Normal": "#22c55e",
    "Bearing Wear": "#ef4444",
    "Cavitation": "#f59e0b",
    "Blockage": "#3b82f6"
}

# Generate a graph for each sensor
for sensor, label in sensors.items():

    fig = px.box(
        df,
        x="Condition",
        y=sensor,
        color="Condition",
        color_discrete_map=colours,
        title=label + " vs Pump Condition",
        labels={sensor: label},
        template="plotly_dark"
    )

    fig.write_html("graphs/" + sensor + ".html")

# Compare temperature and vibration
fig = px.scatter(
    df,
    x="Temperature",
    y="Vibration",
    color="Condition",
    color_discrete_map=colours,
    title="Pump Fault Analysis: Temperature vs Vibration",
    labels={
        "Temperature": "Temperature (°C)",
        "Vibration": "Vibration (mm/s)"
    },
    template="plotly_dark"
)

fig.write_html("graphs/Fault_Analysis.html")

# Open the fault analysis graph
fig.show()

print("\nAll 7 graphs generated successfully!")
print("Graphs saved inside the graphs folder.")