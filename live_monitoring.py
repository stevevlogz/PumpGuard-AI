
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Live Pump Monitoring",
    page_icon="⚙️",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("pump_model.pkl")

model = load_model()

st.title("Industrial Pump - Live Monitoring")
st.caption("PUMP-001 | Simulated Sensor Monitoring")

features = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Flow_Rate",
    "Current",
    "RPM"
]

conditions = {
    "Normal": [48, 1.8, 4.5, 120, 5.2, 1450],
    "Bearing Wear": [82, 7.8, 4.2, 112, 7.8, 1420],
    "Cavitation": [61, 5.6, 2.1, 72, 4.8, 1440],
    "Blockage": [74, 3.9, 6.8, 35, 8.2, 1410]
}

# Sidebar controls
st.sidebar.header("Monitoring Controls")

fault = st.sidebar.selectbox(
    "Simulated Fault",
    ["Bearing Wear", "Cavitation", "Blockage"]
)

severity = st.sidebar.slider(
    "Fault Severity (%)",
    0, 100, 0
)

running = st.sidebar.toggle(
    "Start Live Monitoring",
    value=False
)

# Store historical sensor readings
if "history" not in st.session_state:
    st.session_state.history = []

if st.sidebar.button("Clear History"):
    st.session_state.history = []

@st.fragment(run_every=1 if running else None)
def monitor():

    # Generate gradual deterioration
    normal = np.array(conditions["Normal"])
    faulty = np.array(conditions[fault])

    readings = normal + (
        faulty - normal
    ) * severity / 100

    # Add random sensor fluctuations
    noise = np.random.normal(
        0, [0.8, 0.15, 0.1, 2, 0.1, 3]
    )

    readings = np.maximum(0, readings + noise)

    sensor_data = pd.DataFrame(
        [readings],
        columns=features
    )

    # AI fault classification
    prediction = model.predict(sensor_data)[0]

    confidence = (
        max(model.predict_proba(sensor_data)[0])
        * 100
    )

    # Record historical data
    if running:

        record = dict(zip(features, readings))

        record["Time"] = datetime.now()
        record["Prediction"] = prediction
        record["Confidence"] = confidence
        record["Simulated_Severity"] = severity

        st.session_state.history.append(record)

        # Retain latest 300 readings
        st.session_state.history = (
            st.session_state.history[-300:]
        )

    # Monitoring status
    if running:
        st.success("LIVE SIMULATION ACTIVE")
    else:
        st.info("MONITORING PAUSED - Preview reading")

    # Sensor readings
    cols = st.columns(3)

    cols[0].metric(
        "Temperature", f"{readings[0]:.1f} °C"
    )

    cols[1].metric(
        "Vibration", f"{readings[1]:.2f} mm/s"
    )

    cols[2].metric(
        "Pressure", f"{readings[2]:.2f} bar"
    )

    cols = st.columns(3)

    cols[0].metric(
        "Flow Rate", f"{readings[3]:.1f} L/min"
    )

    cols[1].metric(
        "Motor Current", f"{readings[4]:.2f} A"
    )

    cols[2].metric(
        "Motor Speed", f"{readings[5]:.0f} RPM"
    )

    st.divider()

    # Diagnostic results
    st.subheader("AI Diagnostic Results")

    a, b = st.columns(2)

    a.metric("Predicted Condition", prediction)
    b.metric("Model Confidence", f"{confidence:.1f}%")

    # Illustrative early warning logic
    if readings[1] >= 7 or readings[0] >= 80:

        st.error(
            "CRITICAL: Simulated vibration or "
            "temperature limit exceeded."
        )

    elif readings[1] >= 4 or readings[0] >= 60:

        st.warning(
            "EARLY WARNING: Abnormal sensor trend."
        )

    elif prediction != "Normal":

        st.warning("AI model detected a possible fault.")

    else:

        st.success("Normal simulated operation.")

    st.caption(
        "Demonstration alarm limits only. "
        "Not validated industrial safety thresholds."
    )

    # Historical trends
    st.divider()
    st.subheader("Historical Sensor Trends")

    history = pd.DataFrame(
        st.session_state.history
    )

    if not history.empty:

        units = {
            "Temperature": "Temperature (°C)",
            "Vibration": "Vibration (mm/s)",
            "Pressure": "Pressure (bar)",
            "Flow_Rate": "Flow Rate (L/min)",
            "Current": "Motor Current (A)",
            "RPM": "Motor Speed (RPM)"
        }

        for sensor in features:

            fig = px.line(
                history,
                x="Time",
                y=sensor,
                title=units[sensor],
                template="plotly_dark"
            )

            fig.update_layout(height=280)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Sensor History")

        st.dataframe(
            history.tail(10),
            use_container_width=True
        )

        st.download_button(
            "Download Monitoring History",
            data=history.to_csv(index=False),
            file_name="pump_monitoring_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "Start live monitoring to record sensor data."
        )

    st.caption(
        "Educational simulation. Fault severity is "
        "manually controlled, not predicted equipment life."
    )

monitor()