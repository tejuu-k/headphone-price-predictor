"""Pydantic schemas for the FastAPI backend."""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


VALID_CONNECTIVITY = {"bluetooth", "wired", "both"}
VALID_FORM_FACTOR = {"in-ear", "on-ear", "over-ear"}
VALID_NOISE = {"anc", "enc", "none"}
VALID_CHARGING = {"usb-c", "micro-usb", "3.5mm", "usb-a", "lightning"}


class HeadphoneInput(BaseModel):
    brand: str = Field(..., example="Sony")
    rating: float = Field(..., ge=1.0, le=5.0, example=4.3)
    num_reviews: int = Field(..., ge=0, example=15000)
    battery_hours: int = Field(..., ge=0, le=500, example=30)
    connectivity: str = Field(..., example="Bluetooth")
    form_factor: str = Field(..., example="Over-ear")
    noise_cancellation: str = Field(..., example="ANC")
    has_mic: bool = Field(..., example=True)
    bluetooth_version: float = Field(..., ge=0.0, le=6.0, example=5.0)
    water_resistant: bool = Field(..., example=False)
    driver_size_mm: float = Field(..., ge=0.0, le=100.0, example=40.0)
    charging_type: str = Field(..., example="USB-C")
    warranty_years: int = Field(..., ge=0, le=5, example=1)

    @field_validator("connectivity")
    @classmethod
    def validate_connectivity(cls, v):
        norm = v.strip().title()
        if norm.lower() not in VALID_CONNECTIVITY:
            raise ValueError(f"connectivity must be one of: Bluetooth, Wired, Both")
        return norm

    @field_validator("form_factor")
    @classmethod
    def validate_form_factor(cls, v):
        norm = v.strip()
        # Accept both "In-ear" and "In-Ear"
        mapping = {"in-ear": "In-ear", "on-ear": "On-ear", "over-ear": "Over-ear",
                   "in ear": "In-ear", "on ear": "On-ear", "over ear": "Over-ear"}
        result = mapping.get(norm.lower())
        if result is None:
            raise ValueError("form_factor must be one of: In-ear, On-ear, Over-ear")
        return result

    @field_validator("noise_cancellation")
    @classmethod
    def validate_noise(cls, v):
        norm = v.strip().upper()
        if norm not in {"ANC", "ENC", "NONE"}:
            raise ValueError("noise_cancellation must be one of: ANC, ENC, None")
        return norm if norm != "NONE" else "None"

    @field_validator("charging_type")
    @classmethod
    def validate_charging(cls, v):
        norm = v.strip()
        mapping = {
            "usb-c": "USB-C", "usb c": "USB-C",
            "micro-usb": "Micro-USB", "microusb": "Micro-USB",
            "3.5mm": "3.5mm", "3.5 mm": "3.5mm",
            "usb-a": "USB-A", "usb a": "USB-A",
            "lightning": "Lightning",
        }
        result = mapping.get(norm.lower())
        if result is None:
            raise ValueError("Invalid charging_type")
        return result

    model_config = {"json_schema_extra": {"example": {
        "brand": "Sony",
        "rating": 4.3,
        "num_reviews": 15000,
        "battery_hours": 30,
        "connectivity": "Bluetooth",
        "form_factor": "Over-ear",
        "noise_cancellation": "ANC",
        "has_mic": True,
        "bluetooth_version": 5.0,
        "water_resistant": False,
        "driver_size_mm": 40.0,
        "charging_type": "USB-C",
        "warranty_years": 1,
    }}}


class PredictionResponse(BaseModel):
    predicted_price: float
    price_range_low: float
    price_range_high: float
    price_category: str
    confidence: str
    uncertainty_pct: float
    top_features: list


class BatchPredictionRequest(BaseModel):
    records: List[HeadphoneInput]


class BatchPredictionResponse(BaseModel):
    total: int
    successful: int
    failed: int
    results: List[dict]


class ModelInfo(BaseModel):
    model_name: str
    mae: float
    mse: Optional[float] = None
    rmse: float
    r2: float
    mape: Optional[float] = None
    feature_count: Optional[int] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str
    version: str = "1.0.0"
