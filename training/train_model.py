import json
import joblib
import pandas as pd

from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
)

df = pd.read_excel("training/dataset.xlsx")

required_columns = [
    "Berat Jenis g/ml",
    "Panjang Benih (mm)",
    "Usia Penyimpanan (Bulan)",
    "Label",
]

missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(f"Kolom dataset kurang: {missing_columns}")

df["Label"] = df["Label"].map({
    "Tidak Unggul": 0,
    "Unggul": 1,
})

if df["Label"].isnull().any():
    raise ValueError("Label hanya boleh berisi 'Unggul' atau 'Tidak Unggul'.")

X = df[
    [
        "Berat Jenis g/ml",
        "Panjang Benih (mm)",
        "Usia Penyimpanan (Bulan)",
    ]
]
PERCEPTRON_MAX_ITER = 1000

y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("perceptron", Perceptron(max_iter=PERCEPTRON_MAX_ITER, random_state=42)),
])

model.fit(X_train, y_train)

epoch_dilakukan = int(model.named_steps["perceptron"].n_iter_)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
error_rate = 1 - accuracy
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Tidak Unggul", "Unggul"],
    output_dict=True,
    zero_division=0,
)

metrics = {
    "training": {
        "model": "Perceptron",
        "epoch_dilakukan": epoch_dilakukan,
        "maksimal_epoch": PERCEPTRON_MAX_ITER,
        "testing_setelah_training": True,
    },
    "dataset": {
        "total_data": len(df),
        "data_training": len(X_train),
        "data_testing": len(X_test),
        "test_size": 0.2,
    },
    "evaluation": {
        "accuracy": round(accuracy * 100, 2),
        "error_rate": round(error_rate * 100, 2),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "confusion_matrix": {
            "labels": ["Tidak Unggul", "Unggul"],
            "matrix": cm.tolist(),
            "description": {
                "tn": int(cm[0][0]),
                "fp": int(cm[0][1]),
                "fn": int(cm[1][0]),
                "tp": int(cm[1][1]),
            },
        },
        "classification_report": {
            "Tidak Unggul": {
                "precision": round(report["Tidak Unggul"]["precision"], 2),
                "recall": round(report["Tidak Unggul"]["recall"], 2),
                "f1_score": round(report["Tidak Unggul"]["f1-score"], 2),
            },
            "Unggul": {
                "precision": round(report["Unggul"]["precision"], 2),
                "recall": round(report["Unggul"]["recall"], 2),
                "f1_score": round(report["Unggul"]["f1-score"], 2),
            },
        },
    },
}

joblib.dump(model, "model.pkl")

with open("metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Model berhasil disimpan ke model.pkl")
print("Metrics berhasil disimpan ke metrics.json")
print(f"Training selesai dalam {epoch_dilakukan} epoch dari maksimal {PERCEPTRON_MAX_ITER} epoch")
