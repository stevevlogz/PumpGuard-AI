# ⚙️ PumpGuard AI

### Industrial Predictive Maintenance System

PumpGuard AI is an AI-powered industrial pump condition monitoring and fault detection prototype developed to demonstrate the integration of machine learning, industrial sensor monitoring, and digital signal processing.

## 🌐 Live Application

[Launch PumpGuard AI](https://pumpguard-ai-stephen.streamlit.app/)

## Project Objectives

- Monitor industrial pump operating parameters.
- Detect and classify simulated equipment faults using machine learning.
- Analyse vibration signals using Fast Fourier Transform (FFT).
- Provide condition-based maintenance recommendations.
- Demonstrate industrial predictive maintenance concepts through an interactive dashboard.

## Key Features

- AI-based fault diagnosis
- Simulated real-time sensor monitoring
- Adjustable fault severity
- Historical sensor trends
- FFT vibration analysis
- Machine learning classification probabilities
- Confusion matrix and feature importance analysis
- Maintenance recommendations

## Monitored Sensor Parameters

| Parameter | Unit |
|---|---|
| Temperature | °C |
| Vibration | mm/s |
| Pressure | bar |
| Flow Rate | L/min |
| Motor Current | A |
| Motor Speed | RPM |

## Supported Operating Conditions

- Normal Operation
- Bearing Wear
- Cavitation
- Blockage

## Machine Learning Model

The system uses a Random Forest classifier to identify pump operating conditions from six simulated sensor parameters.

- Dataset: 2,400 synthetic sensor records
- Testing samples: 480
- Decision trees: 100
- Operating conditions: 4
- Reported test accuracy: 100% on synthetic data

Real-world classification performance has not yet been established.

## Technologies Used

- Python
- Scikit-learn
- NumPy
- Pandas
- SciPy
- Plotly
- Streamlit
- Fast Fourier Transform (FFT)
- Random Forest Machine Learning
- GitHub

## System Architecture

Simulated Sensors → Data Processing → Machine Learning Classification → Fault Diagnosis → Maintenance Recommendations → Monitoring Dashboard

FFT vibration analysis provides additional illustrative signal analysis.

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/stevevlogz/PumpGuard-AI.git
cd PumpGuard-AI
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

## Industrial Applications

This prototype explores concepts relevant to:

- Industrial automation
- Oil and gas facilities
- Manufacturing plants
- Rotating machinery monitoring
- Condition-based maintenance
- Industrial IoT

## Future Improvements

- Integration with physical industrial sensors
- Real-world pump data collection and validation
- IoT-based remote monitoring
- PLC and SCADA integration
- Remaining useful life estimation

## Disclaimer

This project is an educational engineering prototype developed using simulated sensor data. It has not been validated using physical industrial pumps and is not intended for safety-critical industrial decisiorns.

## Developer

**Stephen Abraham**

Mechatronics Engineering Student  
University of Wollongong in Dubai (UOWD)

[LinkedIn](https://www.linkedin.com/in/stephen-abraham-5a727b312/)
