
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Industrial Pump Monitoring",
    page_icon="⚙️",
    layout="wide"
)

# Load trained AI model
@st.cache_resource
def load_model():
    return joblib.load("pump_model.pkl")

model = load_model()

# Dashboard styling
st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
}
[data-testid="stMetricValue"] {
    color: #38bdf8;
}
</style>
""", unsafe_allow_html=True)

# Dashboard heading
st.title("⚙️ Industrial Pump Predictive Maintenance")
st.caption(
    "AI-Based Condition Monitoring | "
    "Centrifugal Pump | PUMP-001"
)

st.info(
    "Engineering simulation prototype — "
    "Developed by Stephen | Mechatronics Engineering"
)

# Sensor parameters
features = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Flow_Rate",
    "Current",
    "RPM"
]

# Simulated operating conditions
conditions = {
    "Normal": [48, 1.8, 4.5, 120, 5.2, 1450],
    "Bearing Wear": [82, 7.8, 4.2, 112, 7.8, 1420],
    "Cavitation": [61, 5.6, 2.1, 72, 4.8, 1440],
    "Blockage": [74, 3.9, 6.8, 35, 8.2, 1410]
}

recommendations = {
    "Normal": "Continue routine monitoring.",
    "Bearing Wear": "Inspect bearings and lubrication.",
    "Cavitation": "Inspect suction pressure and inlet conditions.",
    "Blockage": "Inspect discharge piping and valves."
}

colours = {
    "Normal": "#22c55e",
    "Bearing Wear": "#ef4444",
    "Cavitation": "#f59e0b",
    "Blockage": "#3b82f6"
}

# Sidebar controls
st.sidebar.title("Control Panel")

mode = st.sidebar.radio(
    "Operating Mode",
    ["Fault Simulation", "Manual Sensor Input"]
)

if mode == "Fault Simulation":

    condition = st.sidebar.selectbox(
        "Simulate Pump Condition",
        list(conditions.keys())
    )

    readings = conditions[condition].copy()

    if st.sidebar.checkbox("Add sensor noise"):
        rng = np.random.default_rng(42)
        noise = rng.normal(
            0, [2, 0.3, 0.2, 4, 0.3, 8]
        )
        readings = np.maximum(
            0, np.array(readings) + noise
        ).tolist()

else:

    condition = None

    readings = [
        st.sidebar.slider(
            "Temperature (°C)", 20.0, 120.0, 48.0
        ),
        st.sidebar.slider(
            "Vibration (mm/s)", 0.0, 15.0, 1.8
        ),
        st.sidebar.slider(
            "Pressure (bar)", 0.0, 10.0, 4.5
        ),
        st.sidebar.slider(
            "Flow Rate (L/min)", 0.0, 200.0, 120.0
        ),
        st.sidebar.slider(
            "Motor Current (A)", 0.0, 15.0, 5.2
        ),
        st.sidebar.slider(
            "Motor Speed (RPM)", 0, 1800, 1450
        )
    ]

# Prepare input for machine learning
sensor_data = pd.DataFrame(
    [readings],
    columns=features
)

prediction = model.predict(sensor_data)[0]
probabilities = model.predict_proba(sensor_data)[0]
confidence = max(probabilities) * 100

# Sensor monitoring panels
st.subheader("Sensor Monitoring")

c1, c2, c3 = st.columns(3)

c1.metric("Temperature", f"{readings[0]:.1f} °C")
c2.metric("Vibration", f"{readings[1]:.2f} mm/s")
c3.metric("Pressure", f"{readings[2]:.2f} bar")

c4, c5, c6 = st.columns(3)

c4.metric("Flow Rate", f"{readings[3]:.1f} L/min")
c5.metric("Motor Current", f"{readings[4]:.2f} A")
c6.metric("Motor Speed", f"{readings[5]:.0f} RPM")

st.divider()

# AI diagnostic results
st.subheader("AI Diagnostic System")

left, right = st.columns(2)

with left:

    if prediction == "Normal":
        st.success("PUMP STATUS: HEALTHY")
    else:
        st.error("PUMP STATUS: FAULT SUSPECTED")

    st.metric("Predicted Condition", prediction)

    st.metric(
        "Model Confidence",
        f"{confidence:.1f}%"
    )

    st.progress(float(confidence / 100))

    st.warning(
        "Maintenance Recommendation: "
        + recommendations[prediction]
    )

with right:

    probability_df = pd.DataFrame({
        "Condition": model.classes_,
        "Probability": probabilities * 100
    })

    fig = px.bar(
        probability_df,
        x="Condition",
        y="Probability",
        color="Condition",
        color_discrete_map=colours,
        template="plotly_dark",
        title="AI Classification Probabilities"
    )

    fig.update_layout(
        showlegend=False,
        yaxis_range=[0, 100],
        height=350
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

# Vibration signal simulation
st.subheader("Vibration & FFT Analysis")

fs = 2000
duration = 2
N = fs * duration

t = np.arange(N) / fs

rotation_frequency = readings[5] / 60

rng = np.random.default_rng(42)

# Use selected scenario for illustrative waveform
signal_condition = (
    condition if condition is not None else prediction
)

signal = (
    1.8 * np.sin(
        2 * np.pi * rotation_frequency * t
    )
)

if signal_condition == "Bearing Wear":

    signal += (
        4.5 * np.sin(2 * np.pi * 120 * t)
        + 0.4 * rng.standard_normal(N)
    )

elif signal_condition == "Cavitation":

    signal += 2.5 * rng.standard_normal(N)

elif signal_condition == "Blockage":

    signal += (
        2.5 * np.sin(
            2 * np.pi * 2 * rotation_frequency * t
        )
        + 0.3 * rng.standard_normal(N)
    )

else:

    signal += 0.15 * rng.standard_normal(N)

# Scale waveform to selected RMS vibration
rms = np.sqrt(np.mean(signal ** 2))

if rms > 0:
    signal = signal * readings[1] / rms

# FFT calculation
window = np.hanning(N)

frequencies = np.fft.rfftfreq(N, 1 / fs)

amplitude = (
    np.abs(np.fft.rfft(signal * window))
    / np.sum(window)
)

amplitude[1:-1] *= 2

dominant_frequency = frequencies[
    np.argmax(amplitude[1:]) + 1
]

# Vibration metrics
v1, v2, v3 = st.columns(3)

v1.metric(
    "Rotational Frequency",
    f"{rotation_frequency:.2f} Hz"
)

v2.metric(
    "Dominant Frequency",
    f"{dominant_frequency:.2f} Hz"
    if readings[1] > 0 else "N/A"
)

v3.metric(
    "RMS Vibration",
    f"{np.sqrt(np.mean(signal ** 2)):.2f} mm/s"
)

# Time domain graph
fig_time = go.Figure()

fig_time.add_trace(
    go.Scatter(
        x=t,
        y=signal,
        mode="lines",
        line=dict(
            color=colours[signal_condition]
        )
    )
)

fig_time.update_layout(
    title="Time Domain Vibration Signal",
    xaxis_title="Time (s)",
    yaxis_title="Velocity (mm/s)",
    template="plotly_dark",
    height=350
)

fig_time.update_xaxes(range=[0, 0.25])

# Frequency domain graph
fig_fft = go.Figure()

fig_fft.add_trace(
    go.Scatter(
        x=frequencies,
        y=amplitude,
        mode="lines",
        line=dict(
            color=colours[signal_condition]
        )
    )
)

fig_fft.update_layout(
    title="Frequency Domain - FFT Spectrum",
    xaxis_title="Frequency (Hz)",
    yaxis_title="Amplitude (mm/s)",
    template="plotly_dark",
    height=350
)

fig_fft.update_xaxes(range=[0, 300])

g1, g2 = st.columns(2)

with g1:
    st.plotly_chart(
        fig_time, use_container_width=True
    )

with g2:
    st.plotly_chart(
        fig_fft, use_container_width=True
    )

st.caption(
    "Illustrative simulated waveform. "
    "FFT features are not inputs to the current AI model."
)

st.divider()

# Sensor importance
st.subheader("Machine Learning - Sensor Importance")

importance = pd.DataFrame({
    "Sensor": features,
    "Importance": model.feature_importances_ * 100
})

importance = importance.sort_values("Importance")

fig_importance = px.bar(
    importance,
    x="Importance",
    y="Sensor",
    orientation="h",
    color="Importance",
    color_continuous_scale="Viridis",
    template="plotly_dark",
    title="Sensor Contribution to Fault Classification"
)

fig_importance.update_layout(height=350)

st.plotly_chart(
    fig_importance,
    use_container_width=True
)

# Download diagnostic report
st.divider()
st.subheader("Maintenance Report")

report = sensor_data.copy()

report["Timestamp"] = datetime.now().isoformat()
report["Predicted_Condition"] = prediction
report["Model_Confidence_Percent"] = confidence
report["Recommendation"] = recommendations[prediction]
report["Data_Source"] = "Simulation"

st.dataframe(report, use_container_width=True)

st.download_button(
    label="Download Diagnostic Report",
    data=report.to_csv(index=False),
    file_name="pump_diagnostic_report.csv",
    mime="text/csv"
)

st.caption(
    "Educational simulation only. "
    "Not validated for industrial safety decisions "
    "or prediction of remaining equipment life."
)