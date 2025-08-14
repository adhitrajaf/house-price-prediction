"""FastAPI web service for house price prediction"""

from .main import app
from .schema import (
    PredictionRequest, 
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ErrorResponse
)

__all__ = [
    "app", 
    "PredictionRequest", 
    "PredictionResponse",
    "BatchPredictionRequest",
    "BatchPredictionResponse", 
    "HealthResponse",
    "ErrorResponse"
]