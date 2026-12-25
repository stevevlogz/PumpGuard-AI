
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE = Path(__file__).resolve().parent

# System overview page
def overview():

    st.title("⚙️ PumpGuard AI")

    st.subheader(
        "Industrial Predictive Maintenance System"
    )

    st.caption(
        "Developed by Stephen | Mechatronics Engineering"
    )

    st.info(
        "AI-powered industrial pump condition "
        "monitoring and fault detection prototype."
    )

    st.divider()

    df = pd.read_csv(BASE / "pump_data.csv")
    model = joblib.load(BASE / "pump_model.pkl")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Equipment", "PUMP-001")
    c2.metric("Sensor Records", len(df))
    c3.metric("Sensor Parameters", 6)
    c4.metric("Operating Conditions", len(model.classes_))

    st.divider()

    st.subheader("System Architecture")

    st.graphviz_chart("""
    digraph {
        rankdir=TB
        node [shape=box style=filled
              fillcolor="#172033"
              fontcolor=white
              color="#38bdf8"]
        edge [color="#38bdf8"]

        A [label="Simulated Pump Sensors"]
        B [label="Sensor Data Processing"]
        C [label="Random Forest Model"]
        D [label="Fault Classification"]
        E [label="Maintenance Recommendations"]
        F [label="FFT Vibration Analysis"]
        G [label="Monitoring Dashboard"]

        A -> B
        B -> C
        C -> D
        D -> E
        B -> F
        E -> G
        F -> G
    }
    """)

    st.divider()

    st.subheader("Supported Operating Conditions")

    a, b = st.columns(2)

    with a:
        st.success("NORMAL OPERATION")
        st.write("Healthy simulated pump operation.")

        st.error("BEARING WEAR")
        st.write("Elevated temperature and vibration.")

    with b:
        st.warning("CAVITATION")
        st.write("Irregular vibration and reduced flow.")

        st.info("BLOCKAGE")
        st.write("Abnormal pressure and reduced flow.")

    st.divider()

    st.subheader("Project Technologies")

    st.markdown("""
    - Python
    - Random Forest Machine Learning
    - NumPy and Pandas
    - Fast Fourier Transform (FFT)
    - Streamlit
    - Plotly
    - Industrial Sensor Simulation
    - Condition Monitoring
    """)

    st.caption(
        "Educational simulation prototype. "
        "Not validated using physical pump measurements."
    )

# Model performance page
def performance():

    st.title("Machine Learning Performance")

    st.caption(
        "Random Forest Classification Results"
    )

    a, b, c = st.columns(3)

    a.metric("Reported Test Accuracy", "100%")
    b.metric("Test Samples", "480")
    c.metric("Decision Trees", "100")

    st.warning(
        "Accuracy was measured using synthetic data. "
        "Real-world performance has not been established."
    )

    st.subheader("Confusion Matrix")

    path = BASE / "graphs" / "Confusion_Matrix.html"

    if path.exists():
        st.components.v1.html(
            path.read_text(encoding="utf-8"),
            height=600,
            scrolling=True
        )

    st.subheader("Sensor Feature Importance")

    path = BASE / "graphs" / "Feature_Importance.html"

    if path.exists():
        st.components.v1.html(
            path.read_text(encoding="utf-8"),
            height=500,
            scrolling=True
        )

# FFT analysis page
def vibration():

    st.title("FFT Vibration Analysis")

    st.caption(
        "Time Domain and Frequency Domain Analysis"
    )

    a, b, c = st.columns(3)

    a.metric("Nominal Speed", "1450 RPM")
    b.metric("Sampling Frequency", "2000 Hz")
    c.metric("Frequency Resolution", "0.5 Hz")

    path = BASE / "graphs" / "Vibration_FFT.html"

    if path.exists():
        st.components.v1.html(
            path.read_text(encoding="utf-8"),
            height=1250,
            scrolling=True
        )
    else:
        st.warning("Run vibration_analysis.py first.")

    st.caption(
        "Fault frequencies are illustrative "
        "simulation assumptions."
    )

# Application navigation
pages = {
    "PumpGuard AI": [
        st.Page(
            overview,
            title="System Overview",
            icon="🏠",
            default=True
        ),
        st.Page(
            "dashboard.py",
            title="AI Fault Diagnosis",
            icon="🧠"
        ),
        st.Page(
            "live_monitoring.py",
            title="Live Monitoring",
            icon="📡"
        ),
        st.Page(
            vibration,
            title="FFT Vibration Analysis",
            icon="📈"
        ),
        st.Page(
            performance,
            title="Model Performance",
            icon="📊"
        )
    ]
}

navigation = st.navigation(pages)

st.set_page_config(
    page_title="PumpGuard AI",
    page_icon="⚙️",
    layout="wide"
)

navigation.run()