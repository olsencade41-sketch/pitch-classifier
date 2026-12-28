import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
features = ["release_speed", "release_spin_rate", "spin_axis", "pfx_x", "pfx_z", "release_pos_x", "release_pos_z", "release_extension"]
df = pd.read_parquet("pitches.parquet")
df["pitch_type"] = df["pitch_type"].replace({"KC": "CU"})
df = df.dropna(subset = ["pitch_type", "release_speed", "pfx_x", "pfx_z"])
counts = df["pitch_type"].value_counts()
df = df[df["pitch_type"].isin(counts[counts > 1000].index)]

X = df[features].astype("float64").reset_index(drop=True)
y = df["pitch_type"].astype(str).to_numpy()
pitchers = df["pitcher"].to_numpy()
lefty = (df["p_throws"] == "L").to_numpy()


X.loc[lefty, ["pfx_x", "release_pos_x"]] *= -1
X.loc[lefty, "spin_axis"] = 360 - X.loc[lefty, "spin_axis"]


split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train, test = next(split.split(X, y, groups=pitchers))

model = HistGradientBoostingClassifier(random_state=42)
model.fit(X.iloc[train], y[train])

preds = model.predict(X.iloc[test])
print(classification_report(y[test], preds))
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
ConfusionMatrixDisplay.from_predictions(
    y[test], preds, normalize="true", values_format = ".2f", cmap="Blues")
plt.title("Pitch Classifier: Actual vs Predicted")
plt.savefig("confusion_matrix.png", dpi=150)
import joblib
joblib.dump({"model":model, "features": list(X.columns)}, "pitch_model.joblib")
plt.show()

