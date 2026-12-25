
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# Reproducible simulation
np.random.seed(42)

# Pump specifications
rpm = 1450
rotation_frequency = rpm / 60

# Sampling parameters
fs = 2000
duration = 2
N = fs * duration

# Time axis
t = np.arange(N) / fs

# Normal pump vibration
normal = (
    1.8 * np.sin(2 * np.pi * rotation_frequency * t)
    + 0.15 * np.random.randn(N)
)

# Simulated bearing wear
bearing = (
    1.8 * np.sin(2 * np.pi * rotation_frequency * t)
    + 4.5 * np.sin(2 * np.pi * 120 * t)
    + 0.4 * np.random.randn(N)
)

# Simulated cavitation
cavitation = (
    1.8 * np.sin(2 * np.pi * rotation_frequency * t)
    + 2.5 * np.random.randn(N)
)

# Simulated discharge blockage
blockage = (
    1.8 * np.sin(2 * np.pi * rotation_frequency * t)
    + 2.5 * np.sin(2 * np.pi * 2 * rotation_frequency * t)
    + 0.3 * np.random.randn(N)
)

# Store vibration signals
signals = {
    "Normal": normal,
    "Bearing Wear": bearing,
    "Cavitation": cavitation,
    "Blockage": blockage
}

colours = {
    "Normal": "#22c55e",
    "Bearing Wear": "#ef4444",
    "Cavitation": "#f59e0b",
    "Blockage": "#3b82f6"
}

# Create graphs
fig = make_subplots(
    rows=4,
    cols=2,
    subplot_titles=[
        "Normal - Time Domain",
        "Normal - Frequency Domain",
        "Bearing Wear - Time Domain",
        "Bearing Wear - Frequency Domain",
        "Cavitation - Time Domain",
        "Cavitation - Frequency Domain",
        "Blockage - Time Domain",
        "Blockage - Frequency Domain"
    ],
    vertical_spacing=0.08
)

print("INDUSTRIAL PUMP VIBRATION ANALYSIS")
print("---------------------------------")
print("Pump speed:", rpm, "RPM")
print("Rotational frequency:",
      round(rotation_frequency, 2), "Hz")
print("Sampling frequency:", fs, "Hz")
print("Frequency resolution:", fs / N, "Hz")

# Perform FFT for each condition
for row, (condition, signal) in enumerate(
    signals.items(), start=1
):

    # Apply Hann window to reduce spectral leakage
    window = np.hanning(N)

    # Calculate FFT
    fft_values = np.fft.rfft(signal * window)

    # Calculate frequency axis
    frequencies = np.fft.rfftfreq(N, 1 / fs)

    # Calculate single-sided amplitude spectrum
    amplitude = np.abs(fft_values) / np.sum(window)
    amplitude[1:-1] *= 2

    # Find dominant frequency, excluding DC
    peak_index = np.argmax(amplitude[1:]) + 1
    dominant_frequency = frequencies[peak_index]

    # Calculate RMS vibration
    rms = np.sqrt(np.mean(signal ** 2))

    print("\nCondition:", condition)
    print("Dominant frequency:",
          round(dominant_frequency, 2), "Hz")
    print("RMS vibration:",
          round(rms, 2), "mm/s")

    # Time domain graph
    fig.add_trace(
        go.Scatter(
            x=t,
            y=signal,
            mode="lines",
            line=dict(color=colours[condition]),
            showlegend=False
        ),
        row=row,
        col=1
    )

    # Frequency domain graph
    fig.add_trace(
        go.Scatter(
            x=frequencies,
            y=amplitude,
            mode="lines",
            line=dict(color=colours[condition]),
            showlegend=False
        ),
        row=row,
        col=2
    )

    fig.update_xaxes(
        title_text="Time (s)",
        range=[0, 0.25],
        row=row,
        col=1
    )

    fig.update_xaxes(
        title_text="Frequency (Hz)",
        range=[0, 300],
        row=row,
        col=2
    )

    fig.update_yaxes(
        title_text="Velocity (mm/s)",
        row=row,
        col=1
    )

    fig.update_yaxes(
        title_text="Amplitude (mm/s)",
        row=row,
        col=2
    )

# Dashboard appearance
fig.update_layout(
    title="Industrial Pump - FFT Vibration Analysis",
    template="plotly_dark",
    height=1200
)

# Save graph
os.makedirs("graphs", exist_ok=True)

fig.write_html("graphs/Vibration_FFT.html")

print("\nFFT analysis completed successfully!")

# Display graphs
fig.show()
