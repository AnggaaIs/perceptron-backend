import os
import joblib
import pandas as pd

MODEL_PATH = "model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "File model.pkl tidak ditemukan. Jalankan: python training/train_model.py"
    )

model = joblib.load(MODEL_PATH)


def prediksi_bibit(berat_jenis: float, panjang_benih: float, usia_simpan: float):
    data = pd.DataFrame([{
        "Berat Jenis g/ml": berat_jenis,
        "Panjang Benih (mm)": panjang_benih,
        "Usia Penyimpanan (Bulan)": usia_simpan,
    }])

    hasil = model.predict(data)[0]

    return {
        "status": "Unggul" if hasil == 1 else "Tidak Unggul",
        "label_code": int(hasil),
    }
