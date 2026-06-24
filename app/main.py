import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import BibitRequest
from app.predictor import prediksi_bibit
from app.responses import success_response, error_response

app = FastAPI(title="API Kelayakan Bibit Padi")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://perceptron.kisara.my.id"],
    allow_methods=["*"],
    allow_headers=["*"],
)

METRICS_PATH = "metrics.json"


@app.get("/")
def home():
    return success_response(
        message="API Kelayakan Bibit Padi aktif",
        data={
            "service": "Perceptron Bibit Padi",
            "version": "1.0.0",
        },
    )


@app.get("/health")
def health_check():
    return success_response(
        message="Server berjalan normal",
        data={
            "status": "healthy",
            "model_loaded": os.path.exists("model.pkl"),
            "metrics_available": os.path.exists(METRICS_PATH),
        },
    )


@app.post("/predict")
def predict(data: BibitRequest):
    try:
        hasil = prediksi_bibit(
            data.berat_jenis,
            data.panjang_benih,
            data.usia_simpan,
        )

        return success_response(
            message="Prediksi berhasil dilakukan",
            data={
                "input": {
                    "berat_jenis": data.berat_jenis,
                    "panjang_benih": data.panjang_benih,
                    "usia_simpan": data.usia_simpan,
                },
                "prediction": hasil,
            },
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=error_response(
                message="Prediksi gagal dilakukan",
                errors=str(e),
                status_code=500,
            ),
        )


@app.get("/metrics")
def get_metrics():
    if not os.path.exists(METRICS_PATH):
        raise HTTPException(
            status_code=404,
            detail=error_response(
                message="Metrics belum tersedia. Jalankan training model terlebih dahulu.",
                status_code=404,
            ),
        )

    with open(METRICS_PATH, "r") as file:
        metrics = json.load(file)

    return success_response(
        message="Metrics model berhasil diambil",
        data=metrics,
    )