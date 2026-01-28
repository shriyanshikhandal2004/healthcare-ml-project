from pydantic import BaseModel
from typing import Optional


class Patient(BaseModel):
    patient_id: int
    name: str
    age: int
    gender: str
    glucose_level: Optional[float] = None
    blood_pressure: Optional[float] = None
    bmi: Optional[float] = None
    prediction: Optional[str] = None
