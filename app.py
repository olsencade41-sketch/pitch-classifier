import joblib
import pandas as pd
import streamlit as st

saved = joblib.load("pitch_model.joblib")
model, features = saved["model"], saved["features"]

NAMES = {"FF": "Four-seam", "SI": "Sinker", "FC": "Cutter",
         "SL": "Slider", "ST": "Sweeper", "CU": "Curveball",
         "CH": "Changeup", "FS": "Splitter"}

# label and starting value (typical righty fastball)
INPUTS = {
    "release_speed": ("Velocity (mph)", 94.0),
    "release_spin_rate": ("Spin rate (rpm)", 2300.0),
    "spin_axis": ("Spin axis (degrees)", 210.0),
    "pfx_x": ("Horizontal movement (feet)", -0.6),
    "pfx_z": ("Vertical movement (feet)", 1.3),
    "release_pos_x": ("Release side (feet)", -2.0),
    "release_pos_z": ("Release height (feet)", 5.8),
    "release_extension": ("Extension (feet)", 6.4),
}

def mirror(name, value):
    if name in ("pfx_x", "release_pos_x"):
        return -value
    if name == "spin_axis":
        return 360 - value
    return value

st.title("Pitch Classifier")
lefty = st.radio("Pitcher throws", ["Right", "Left"]) == "Left"

row = {}
for f in features:
    label, start = INPUTS.get(f, (f, 0.0))
    if lefty:
        start = mirror(f, start)
    value = st.number_input(label, value=start, key=f"{f}_{lefty}")
    row[f] = mirror(f, value) if lefty else value

probs = model.predict_proba(pd.DataFrame([row])[features])[0]
result = pd.Series(probs, index=[NAMES.get(c, c) for c in model.classes_])

st.header(f"{result.idxmax()} ({result.max():.0%})")
for name, p in result.sort_values(ascending=False).items():
    st.progress(min(float(p), 1.0), text=f"{name}: {p:.1%}")
