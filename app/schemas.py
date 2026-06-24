from pydantic import BaseModel, Field


class BibitRequest(BaseModel):
    berat_jenis: float = Field(..., gt=0, example=1.25)
    panjang_benih: float = Field(..., gt=0, example=8.2)
    usia_simpan: float = Field(..., ge=0, example=3)